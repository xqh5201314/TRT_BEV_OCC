#include "panoptic_postprocess.h"
#include "common.h"
#include <cuda_fp16.h>
#include <cmath>

namespace {

template <typename T>
__device__ __forceinline__ float load_as_f32(const T *ptr, size_t idx);

template <>
__device__ __forceinline__ float load_as_f32<float>(const float *ptr, size_t idx) {
    return __ldg(ptr + idx);
}

template <>
__device__ __forceinline__ float load_as_f32<__half>(const __half *ptr, size_t idx) {
    return __half2float(__ldg(ptr + idx));
}

// 3x3 local peak NMS on BEV center heatmap [C_ctr, H, W] (takes max across C_ctr)
template <typename T>
__global__ void panoptic_find_centers_kernel(const T *__restrict__ center,
                                             int C_ctr, int H, int W,
                                             float thresh, int max_inst,
                                             float *__restrict__ centers_xy,
                                             int *__restrict__ inst_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * W;
    if (idx >= total) return;

    int y = idx / W;
    int x = idx - y * W;
    const size_t hw = static_cast<size_t>(H) * W;

    // Max score across center channels at (y, x)
    float score = load_as_f32(center, static_cast<size_t>(idx));
    for (int c = 1; c < C_ctr; ++c) {
        float v = load_as_f32(center, static_cast<size_t>(c) * hw + idx);
        if (v > score) score = v;
    }
    if (score < thresh) return;

    // 3x3 neighborhood NMS
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = y + dy;
        if (ny < 0 || ny >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx;
            if (nx < 0 || nx >= W) continue;
            int nidx = ny * W + nx;
            float ns = load_as_f32(center, static_cast<size_t>(nidx));
            for (int c = 1; c < C_ctr; ++c) {
                float v = load_as_f32(center, static_cast<size_t>(c) * hw + nidx);
                if (v > ns) ns = v;
            }
            if (ns > score || (ns == score && nidx < idx)) {
                return;
            }
        }
    }

    int slot = atomicAdd(inst_count, 1);
    if (slot < max_inst) {
        centers_xy[slot * 2 + 0] = static_cast<float>(x);
        centers_xy[slot * 2 + 1] = static_cast<float>(y);
    }
}

// Assign each occupied thing-class voxel [W, H, Z] to nearest detected instance center
// using BEV offset field [2, H, W] (offset[0]=dx, offset[1]=dy).
template <typename T>
__global__ void panoptic_assign_voxels_kernel(const uint8_t *__restrict__ sem_u8,
                                              const T *__restrict__ offset,
                                              int H, int W, int Z,
                                              uint32_t thing_mask,
                                              const float *__restrict__ centers_xy,
                                              const int *__restrict__ inst_count_ptr,
                                              int max_inst,
                                              float max_dist_sq,
                                              int32_t *__restrict__ inst_id_out) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    int total_xy = W * H;
    if (pixel >= total_xy) return;

    // FlashOCC cls_occ_label layout is [W, H, Z] (x=w, y=h)
    int w = pixel / H;
    int h = pixel - w * H;

    int n_inst = *inst_count_ptr;
    if (n_inst > max_inst) n_inst = max_inst;

    int best_id = 0;
    if (n_inst > 0) {
        const size_t hw = static_cast<size_t>(H) * W;
        const size_t off_idx = static_cast<size_t>(h) * W + w;
        float ox = load_as_f32(offset, off_idx);
        float oy = load_as_f32(offset, hw + off_idx);
        float px = static_cast<float>(w) + ox;
        float py = static_cast<float>(h) + oy;

        float best_d2 = max_dist_sq;
        for (int i = 0; i < n_inst; ++i) {
            float dx = px - centers_xy[i * 2 + 0];
            float dy = py - centers_xy[i * 2 + 1];
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_id = i + 1;
            }
        }
    }

    const size_t base = static_cast<size_t>(pixel) * Z;
    for (int z = 0; z < Z; ++z) {
        uint8_t cls = sem_u8[base + z];
        bool is_thing = (cls < 32) && (((thing_mask >> cls) & 1u) != 0u);
        inst_id_out[base + z] = is_thing ? best_id : 0;
    }
}

} // namespace

PanopticPostprocessGPU::PanopticPostprocessGPU(int bev_h, int bev_w, int occ_z,
                                               const std::vector<int> &thing_classes,
                                               float center_thresh,
                                               int max_instances,
                                               float max_assign_dist)
    : bev_h_(bev_h),
      bev_w_(bev_w),
      occ_z_(occ_z),
      center_thresh_(center_thresh),
      max_instances_(max_instances),
      max_assign_dist_sq_(max_assign_dist * max_assign_dist) {
    thing_mask_ = 0u;
    for (int cls : thing_classes) {
        if (cls >= 0 && cls < 32) {
            thing_mask_ |= (1u << cls);
        }
    }
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&centers_xy_dev_),
                          static_cast<size_t>(max_instances_) * 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&inst_count_dev_), sizeof(int)));
}

PanopticPostprocessGPU::~PanopticPostprocessGPU() {
    if (centers_xy_dev_) CHECK_CUDA(cudaFree(centers_xy_dev_));
    if (inst_count_dev_) CHECK_CUDA(cudaFree(inst_count_dev_));
}

void PanopticPostprocessGPU::Run(const uint8_t *sem_label_u8_dev,
                                 const void *center_dev, bool center_is_fp16, int center_channels,
                                 const void *offset_dev, bool offset_is_fp16,
                                 int32_t *inst_id_dev,
                                 cudaStream_t stream) {
    CHECK_CUDA(cudaMemsetAsync(inst_count_dev_, 0, sizeof(int), stream));

    const int total_xy = bev_h_ * bev_w_;
    const int threads = 256;
    const int blocks = (total_xy + threads - 1) / threads;

    if (center_is_fp16) {
        panoptic_find_centers_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __half *>(center_dev),
            center_channels, bev_h_, bev_w_,
            center_thresh_, max_instances_,
            centers_xy_dev_, inst_count_dev_);
    } else {
        panoptic_find_centers_kernel<float><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float *>(center_dev),
            center_channels, bev_h_, bev_w_,
            center_thresh_, max_instances_,
            centers_xy_dev_, inst_count_dev_);
    }

    if (offset_is_fp16) {
        panoptic_assign_voxels_kernel<__half><<<blocks, threads, 0, stream>>>(
            sem_label_u8_dev,
            reinterpret_cast<const __half *>(offset_dev),
            bev_h_, bev_w_, occ_z_,
            thing_mask_,
            centers_xy_dev_, inst_count_dev_, max_instances_,
            max_assign_dist_sq_, inst_id_dev);
    } else {
        panoptic_assign_voxels_kernel<float><<<blocks, threads, 0, stream>>>(
            sem_label_u8_dev,
            reinterpret_cast<const float *>(offset_dev),
            bev_h_, bev_w_, occ_z_,
            thing_mask_,
            centers_xy_dev_, inst_count_dev_, max_instances_,
            max_assign_dist_sq_, inst_id_dev);
    }

    int count_host = 0;
    CHECK_CUDA(cudaMemcpyAsync(&count_host, inst_count_dev_, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    last_inst_count_ = (count_host > max_instances_) ? max_instances_ : count_host;
}
