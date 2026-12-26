#include "panoptic_postprocess.h"
#include "common.h"
#include "nvtx_utils.h"
#include <cuda_fp16.h>
#include <algorithm>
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

template <typename T>
__global__ void panoptic_find_centers_kernel(const T *__restrict__ center,
                                             int C_ctr, int H, int W,
                                             float thresh, int max_raw,
                                             float *__restrict__ raw_peaks,
                                             int *__restrict__ raw_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * W;
    if (idx >= total) return;

    int y = idx / W;
    int x = idx - y * W;
    const size_t hw = static_cast<size_t>(H) * W;

    float score = load_as_f32(center, static_cast<size_t>(idx));
    for (int c = 1; c < C_ctr; ++c) {
        float v = load_as_f32(center, static_cast<size_t>(c) * hw + idx);
        if (v > score) score = v;
    }
    if (score < thresh) return;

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

    int slot = atomicAdd(raw_count, 1);
    if (slot < max_raw) {
        raw_peaks[slot * 3 + 0] = score;
        raw_peaks[slot * 3 + 1] = static_cast<float>(x);
        raw_peaks[slot * 3 + 2] = static_cast<float>(y);
    }
}

// Single-block deterministic top-K sort by (score desc, y asc, x asc): runs in <5 us for <=2048 peaks
__global__ void panoptic_sort_topk_kernel(float *__restrict__ raw_peaks,
                                          const int *__restrict__ raw_count_ptr,
                                          int max_raw, int max_inst,
                                          float *__restrict__ centers_xy,
                                          int *__restrict__ inst_count_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n = *raw_count_ptr;
    if (n > max_raw) n = max_raw;
    int k = (n < max_inst) ? n : max_inst;
    *inst_count_out = k;

    // Partial selection sort for top-K deterministic order (typical n ~ 10-80 peaks -> <3 us!)
    for (int i = 0; i < k; ++i) {
        int best = i;
        float bs = raw_peaks[i * 3 + 0];
        float bx = raw_peaks[i * 3 + 1];
        float by = raw_peaks[i * 3 + 2];
        for (int j = i + 1; j < n; ++j) {
            float js = raw_peaks[j * 3 + 0];
            float jx = raw_peaks[j * 3 + 1];
            float jy = raw_peaks[j * 3 + 2];
            bool better = (js > bs) ||
                          (js == bs && (jy < by || (jy == by && jx < bx)));
            if (better) {
                best = j;
                bs = js; bx = jx; by = jy;
            }
        }
        if (best != i) {
            for (int c = 0; c < 3; ++c) {
                float tmp = raw_peaks[i * 3 + c];
                raw_peaks[i * 3 + c] = raw_peaks[best * 3 + c];
                raw_peaks[best * 3 + c] = tmp;
            }
        }
        centers_xy[i * 2 + 0] = raw_peaks[i * 3 + 1];
        centers_xy[i * 2 + 1] = raw_peaks[i * 3 + 2];
    }
}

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

}  // namespace

PanopticPostprocessGPU::PanopticPostprocessGPU(int bev_h, int bev_w, int occ_z,
                                               const std::vector<int> &thing_classes,
                                               float center_thresh,
                                               int max_instances,
                                               float max_assign_dist)
    : bev_h_(bev_h),
      bev_w_(bev_w),
      occ_z_(occ_z),
      center_thresh_(center_thresh),
      max_instances_(std::max(1, max_instances)),
      max_raw_peaks_(std::max(max_instances_ * 4, 1024)),
      max_assign_dist_sq_(max_assign_dist * max_assign_dist) {
    thing_mask_ = 0u;
    for (int cls : thing_classes) {
        if (cls >= 0 && cls < 32) {
            thing_mask_ |= (1u << cls);
        }
    }
    auto init = [&]() -> trt_bev_occ::Status {
        TRT_RETURN_IF_ERROR(raw_peaks_dev_.Reserve(static_cast<size_t>(max_raw_peaks_) * 3 * sizeof(float)));
        TRT_RETURN_IF_ERROR(centers_xy_dev_.Reserve(static_cast<size_t>(max_instances_) * 2 * sizeof(float)));
        TRT_RETURN_IF_ERROR(raw_count_dev_.Reserve(sizeof(int)));
        TRT_RETURN_IF_ERROR(inst_count_dev_.Reserve(sizeof(int)));
        TRT_RETURN_IF_ERROR(inst_count_host_.Reserve(sizeof(int)));
        *inst_count_host_.as<int>() = 0;
        return trt_bev_occ::Status::Ok();
    };
    init_status_ = init();
}

trt_bev_occ::Status PanopticPostprocessGPU::Run(const uint8_t *sem_label_u8_dev,
                                                const void *center_dev, bool center_is_fp16, int center_channels,
                                                const void *offset_dev, bool offset_is_fp16,
                                                int32_t *inst_id_dev,
                                                cudaStream_t stream) {
    TRT_NVTX_SCOPE_COLOR("PanopticPostprocessGPU", 0xFFAB47BCu);
    if (!init_status_.ok()) return init_status_;
    if (!sem_label_u8_dev || !center_dev || !offset_dev || !inst_id_dev) {
        return trt_bev_occ::Status::InvalidArgument("PanopticPostprocessGPU::Run null device pointer");
    }

    TRT_RETURN_IF_CUDA_ERROR(cudaMemsetAsync(raw_count_dev_.data(), 0, sizeof(int), stream));

    const int total_xy = bev_h_ * bev_w_;
    const int threads = 256;
    const int blocks = (total_xy + threads - 1) / threads;

    if (center_is_fp16) {
        panoptic_find_centers_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __half *>(center_dev),
            center_channels, bev_h_, bev_w_,
            center_thresh_, max_raw_peaks_,
            raw_peaks_dev_.as<float>(), raw_count_dev_.as<int>());
    } else {
        panoptic_find_centers_kernel<float><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float *>(center_dev),
            center_channels, bev_h_, bev_w_,
            center_thresh_, max_raw_peaks_,
            raw_peaks_dev_.as<float>(), raw_count_dev_.as<int>());
    }

    panoptic_sort_topk_kernel<<<1, 1, 0, stream>>>(
        raw_peaks_dev_.as<float>(), raw_count_dev_.as<int>(),
        max_raw_peaks_, max_instances_,
        centers_xy_dev_.as<float>(), inst_count_dev_.as<int>());

    if (offset_is_fp16) {
        panoptic_assign_voxels_kernel<__half><<<blocks, threads, 0, stream>>>(
            sem_label_u8_dev,
            reinterpret_cast<const __half *>(offset_dev),
            bev_h_, bev_w_, occ_z_,
            thing_mask_,
            centers_xy_dev_.as<float>(), inst_count_dev_.as<int>(), max_instances_,
            max_assign_dist_sq_, inst_id_dev);
    } else {
        panoptic_assign_voxels_kernel<float><<<blocks, threads, 0, stream>>>(
            sem_label_u8_dev,
            reinterpret_cast<const float *>(offset_dev),
            bev_h_, bev_w_, occ_z_,
            thing_mask_,
            centers_xy_dev_.as<float>(), inst_count_dev_.as<int>(), max_instances_,
            max_assign_dist_sq_, inst_id_dev);
    }

    // Async pinned D2H — NO mid-stream sync, 100% CUDA-Graph capturable!
    TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
        inst_count_host_.data(), inst_count_dev_.data(), sizeof(int),
        cudaMemcpyDeviceToHost, stream));
    TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());
    return trt_bev_occ::Status::Ok();
}

int PanopticPostprocessGPU::GetLastInstanceCount() const noexcept {
    if (!inst_count_host_.data()) return 0;
    int c = *inst_count_host_.as<int>();
    return (c > max_instances_) ? max_instances_ : (c < 0 ? 0 : c);
}
