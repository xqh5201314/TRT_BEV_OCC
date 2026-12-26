#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

#include <cuda_fp16.h>
#include "postprocess.h"
#include "nvtx_utils.h"

namespace {
template <typename T>
__device__ __forceinline__ float load_det_f32(const T *ptr, int idx);

template <>
__device__ __forceinline__ float load_det_f32<float>(const float *ptr, int idx) {
    return __ldg(ptr + idx);
}

template <>
__device__ __forceinline__ float load_det_f32<__half>(const __half *ptr, int idx) {
    return __half2float(__ldg(ptr + idx));
}
} // namespace

__device__ float sigmoid_gpu(const float x) { return 1.0f / (1.0f + expf(-x)); }

template <typename T>
__global__ void BEVDecodeObjectKernel(const int map_size,
                                      const float score_thresh,
                                      const float x_start,
                                      const float y_start,
                                      const float x_step,
                                      const float y_step,
                                      const int output_h,
                                      const int output_w,
                                      const int downsample_size,
                                      const int num_class_in_task,
                                      const int cls_range,
                                      const T* reg,
                                      const T* hei,
                                      const T* dim,
                                      const T* rot,
                                      const T* vel,
                                      const T* cls,
                                      float* res_box,
                                      float* res_conf,
                                      int* res_cls,
                                      int* res_box_num,
                                      const float* rescale_factor) {
    (void)output_h;
    (void)downsample_size;
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx >= map_size) return;

    float max_score = load_det_f32(cls, idx);
    int label = cls_range;
    for (int i = 1; i < num_class_in_task; ++i) {
        float cur_score = load_det_f32(cls, idx + i * map_size);
        if (cur_score > max_score) {
            max_score = cur_score;
            label = i + cls_range;
        }
    }

    int coor_x = idx % output_w;
    int coor_y = idx / output_w;

    float conf = sigmoid_gpu(max_score);
    if (conf > score_thresh) {
        int cur_valid_box_id = atomicAdd(res_box_num, 1);
        if (cur_valid_box_id >= map_size) return;
        float rs = rescale_factor[label];
        res_box[cur_valid_box_id * kBoxBlockSize + 0] =
            (load_det_f32(reg, idx + 0 * map_size) + coor_x) * x_step + x_start;
        res_box[cur_valid_box_id * kBoxBlockSize + 1] =
            (load_det_f32(reg, idx + 1 * map_size) + coor_y) * y_step + y_start;
        res_box[cur_valid_box_id * kBoxBlockSize + 2] = load_det_f32(hei, idx);
        res_box[cur_valid_box_id * kBoxBlockSize + 3] =
            expf(load_det_f32(dim, idx + 0 * map_size)) * rs;
        res_box[cur_valid_box_id * kBoxBlockSize + 4] =
            expf(load_det_f32(dim, idx + 1 * map_size)) * rs;
        res_box[cur_valid_box_id * kBoxBlockSize + 5] =
            expf(load_det_f32(dim, idx + 2 * map_size)) * rs;
        res_box[cur_valid_box_id * kBoxBlockSize + 6] =
            atan2f(load_det_f32(rot, idx), load_det_f32(rot, idx + map_size));
        res_box[cur_valid_box_id * kBoxBlockSize + 7] = vel ? load_det_f32(vel, idx) : 0.0f;
        res_box[cur_valid_box_id * kBoxBlockSize + 8] = vel ? load_det_f32(vel, idx + map_size) : 0.0f;

        res_conf[cur_valid_box_id] = conf;
        res_cls[cur_valid_box_id] = label;
    }
}

PostprocessGPU::PostprocessGPU(const int _class_num,
                               const float _score_thresh,
                               const float _nms_thresh,
                               const int _nms_pre_maxnum,
                               const int _nms_post_maxnum,
                               const int _down_sample,
                               const int _output_h,
                               const int _output_w,
                               const float _x_step,
                               const float _y_step,
                               const float _x_start,
                               const float _y_start,
                               const std::vector<int>& _class_num_pre_task,
                               const std::vector<float>& _nms_rescale_factor,
                               const std::vector<float>& _nms_thr_per_task)
    : class_num(_class_num),
      score_thresh(_score_thresh),
      nms_thresh(_nms_thresh),
      nms_pre_maxnum(_nms_pre_maxnum),
      nms_post_maxnum(_nms_post_maxnum),
      down_sample(_down_sample),
      output_h(_output_h),
      output_w(_output_w),
      x_step(_x_step),
      y_step(_y_step),
      x_start(_x_start),
      y_start(_y_start),
      map_size(output_h * output_w),
      task_num(static_cast<int>(_class_num_pre_task.size())),
      class_num_pre_task(_class_num_pre_task),
      nms_rescale_factor(_nms_rescale_factor),
      nms_thr_per_task(_nms_thr_per_task) {

    if (static_cast<int>(nms_rescale_factor.size()) < class_num) {
        nms_rescale_factor.resize(class_num, 1.0f);
    }

    CHECK_CUDA(cudaMalloc((void**)&boxes_dev, kBoxBlockSize * map_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&score_dev, map_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&cls_dev, map_size * sizeof(int)));
    CHECK_CUDA(cudaMalloc((void**)&sorted_indices_dev, map_size * sizeof(int)));
    CHECK_CUDA(cudaMalloc((void**)&valid_box_num, sizeof(int)));
    CHECK_CUDA(cudaMalloc((void**)&nms_rescale_factor_dev, class_num * sizeof(float)));

    CHECK_CUDA(cudaMallocHost((void**)&valid_box_num_host, sizeof(int)));
    CHECK_CUDA(cudaMallocHost((void**)&boxes_host, kBoxBlockSize * map_size * sizeof(float)));
    CHECK_CUDA(cudaMallocHost((void**)&score_host, nms_pre_maxnum * sizeof(float)));
    CHECK_CUDA(cudaMallocHost((void**)&cls_host, map_size * sizeof(int)));
    CHECK_CUDA(cudaMallocHost((void**)&sorted_indices_host, nms_pre_maxnum * sizeof(int)));
    CHECK_CUDA(cudaMallocHost((void**)&keep_data_host, nms_pre_maxnum * sizeof(long)));

    CHECK_CUDA(cudaMemcpy(nms_rescale_factor_dev, nms_rescale_factor.data(),
                          class_num * sizeof(float), cudaMemcpyHostToDevice));

    iou3d_nms.reset(new Iou3dNmsCuda(output_h, output_w, nms_thresh));
}

PostprocessGPU::~PostprocessGPU() {
    if (boxes_dev) cudaFree(boxes_dev);
    if (score_dev) cudaFree(score_dev);
    if (cls_dev) cudaFree(cls_dev);
    if (sorted_indices_dev) cudaFree(sorted_indices_dev);
    if (valid_box_num) cudaFree(valid_box_num);
    if (nms_rescale_factor_dev) cudaFree(nms_rescale_factor_dev);

    if (valid_box_num_host) cudaFreeHost(valid_box_num_host);
    if (boxes_host) cudaFreeHost(boxes_host);
    if (score_host) cudaFreeHost(score_host);
    if (cls_host) cudaFreeHost(cls_host);
    if (sorted_indices_host) cudaFreeHost(sorted_indices_host);
    if (keep_data_host) cudaFreeHost(keep_data_host);
}

void PostprocessGPU::DoPostprocess(void ** const bev_buffer, std::vector<Box>& out_detections,
                                   bool is_fp16, cudaStream_t stream) {
    TRT_NVTX_SCOPE_COLOR("PostprocessGPU::Det3D", 0xFFFBBC04u);
    if (!bev_buffer || map_size <= 0) return;

    const int num_tasks = static_cast<int>(class_num_pre_task.size());
    int cur_start_label = 0;
    auto policy = thrust::cuda::par.on(stream);

    for (int i = 0; i < num_tasks; i++) {
        // Guard against missing head bindings (never dereference nullptr on GPU)
        if (!bev_buffer[i * 6 + 0] || !bev_buffer[i * 6 + 1] || !bev_buffer[i * 6 + 2] ||
            !bev_buffer[i * 6 + 3] || !bev_buffer[i * 6 + 5]) {
            cur_start_label += class_num_pre_task[i];
            continue;
        }

        dim3 grid(DIVUP(map_size, NUM_THREADS));
        CHECK_CUDA(cudaMemsetAsync(valid_box_num, 0, sizeof(int), stream));
        if (is_fp16) {
            BEVDecodeObjectKernel<__half><<<grid, NUM_THREADS, 0, stream>>>(
                map_size, score_thresh,
                x_start, y_start, x_step, y_step, output_h,
                output_w, down_sample, class_num_pre_task[i],
                cur_start_label,
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 0]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 1]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 2]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 3]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 4]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 5]),
                boxes_dev, score_dev, cls_dev, valid_box_num,
                nms_rescale_factor_dev);
        } else {
            BEVDecodeObjectKernel<float><<<grid, NUM_THREADS, 0, stream>>>(
                map_size, score_thresh,
                x_start, y_start, x_step, y_step, output_h,
                output_w, down_sample, class_num_pre_task[i],
                cur_start_label,
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 0]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 1]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 2]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 3]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 4]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 5]),
                boxes_dev, score_dev, cls_dev, valid_box_num,
                nms_rescale_factor_dev);
        }

        CHECK_CUDA(cudaMemcpyAsync(valid_box_num_host, valid_box_num, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int box_num_pre = *valid_box_num_host;
        if (box_num_pre <= 0) {
            cur_start_label += class_num_pre_task[i];
            continue;
        }
        if (box_num_pre > map_size) box_num_pre = map_size;

        thrust::sequence(policy, sorted_indices_dev, sorted_indices_dev + box_num_pre);
        thrust::sort_by_key(policy, score_dev, score_dev + box_num_pre,
                            sorted_indices_dev, thrust::greater<float>());

        const int valid_total = box_num_pre;
        box_num_pre = std::min(box_num_pre, nms_pre_maxnum);

        float task_nms_thr = (i < static_cast<int>(nms_thr_per_task.size()))
                                 ? nms_thr_per_task[i]
                                 : nms_thresh;
        // Stage D2H copies asynchronously alongside/after NMS on the same stream
        CHECK_CUDA(cudaMemcpyAsync(sorted_indices_host, sorted_indices_dev, box_num_pre * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(boxes_host, boxes_dev, kBoxBlockSize * valid_total * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(score_host, score_dev, box_num_pre * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(cls_host, cls_dev, valid_total * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));

        int box_num_post = iou3d_nms->DoIou3dNms(box_num_pre, boxes_dev,
                                                 sorted_indices_dev, keep_data_host,
                                                 task_nms_thr, stream);
        box_num_post = std::min(box_num_post, nms_post_maxnum);

        for (int j = 0; j < box_num_post; j++) {
            int k = static_cast<int>(keep_data_host[j]);
            int idx = sorted_indices_host[k];
            Box box;
            box.x = boxes_host[idx * kBoxBlockSize + 0];
            box.y = boxes_host[idx * kBoxBlockSize + 1];
            box.z = boxes_host[idx * kBoxBlockSize + 2];
            float rs = nms_rescale_factor[cls_host[idx]];
            box.l = boxes_host[idx * kBoxBlockSize + 3] / rs;
            box.w = boxes_host[idx * kBoxBlockSize + 4] / rs;
            box.h = boxes_host[idx * kBoxBlockSize + 5] / rs;
            box.r = boxes_host[idx * kBoxBlockSize + 6];
            box.vx = boxes_host[idx * kBoxBlockSize + 7];
            box.vy = boxes_host[idx * kBoxBlockSize + 8];
            box.label = cls_host[idx];
            box.score = score_host[k];
            box.z -= box.h * 0.5f;  // bottom height
            box.is_drop = false;
            out_detections.push_back(box);
        }
        cur_start_label += class_num_pre_task[i];
    }
}
