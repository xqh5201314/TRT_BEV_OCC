#include <cub/device/device_radix_sort.cuh>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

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

__device__ __forceinline__ float sigmoid_gpu(const float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void fill_sequence_kernel(int* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

template <typename T>
__global__ void BEVDecodeObjectKernel(const int map_size,
                                      const float score_thresh,
                                      const float x_start,
                                      const float y_start,
                                      const float x_step,
                                      const float y_step,
                                      const int output_w,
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

}  // namespace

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
      output_h(_output_h),
      output_w(_output_w),
      x_step(_x_step),
      y_step(_y_step),
      x_start(_x_start),
      y_start(_y_start),
      map_size(output_h * output_w),
      class_num_pre_task(_class_num_pre_task),
      nms_rescale_factor(_nms_rescale_factor),
      nms_thr_per_task(_nms_thr_per_task) {
    (void)_down_sample;
    if (static_cast<int>(nms_rescale_factor.size()) < class_num) {
        nms_rescale_factor.resize(class_num, 1.0f);
    }
    for (float& rs : nms_rescale_factor) {
        if (!(rs > 0.0f) || !std::isfinite(rs)) rs = 1.0f;
    }

    auto init = [&]() -> trt_bev_occ::Status {
        TRT_RETURN_IF_ERROR(boxes_dev_.Reserve(static_cast<size_t>(kBoxBlockSize) * map_size * sizeof(float)));
        TRT_RETURN_IF_ERROR(score_in_dev_.Reserve(static_cast<size_t>(map_size) * sizeof(float)));
        TRT_RETURN_IF_ERROR(score_out_dev_.Reserve(static_cast<size_t>(map_size) * sizeof(float)));
        TRT_RETURN_IF_ERROR(cls_dev_.Reserve(static_cast<size_t>(map_size) * sizeof(int)));
        TRT_RETURN_IF_ERROR(indices_in_dev_.Reserve(static_cast<size_t>(map_size) * sizeof(int)));
        TRT_RETURN_IF_ERROR(indices_out_dev_.Reserve(static_cast<size_t>(map_size) * sizeof(int)));
        TRT_RETURN_IF_ERROR(valid_box_num_dev_.Reserve(sizeof(int)));
        TRT_RETURN_IF_ERROR(nms_rescale_factor_dev_.Reserve(static_cast<size_t>(std::max(1, class_num)) * sizeof(float)));

        // Query & pre-allocate CUB DeviceRadixSort temporary storage ONCE (zero per-frame cudaMalloc/Free!)
        size_t temp_bytes = 0;
        TRT_RETURN_IF_CUDA_ERROR(cub::DeviceRadixSort::SortPairsDescending(
            nullptr, temp_bytes,
            score_in_dev_.as<float>(), score_out_dev_.as<float>(),
            indices_in_dev_.as<int>(), indices_out_dev_.as<int>(),
            map_size));
        TRT_RETURN_IF_ERROR(cub_temp_dev_.Reserve(std::max<size_t>(temp_bytes, 256)));

        TRT_RETURN_IF_ERROR(valid_box_num_host_.Reserve(sizeof(int)));
        TRT_RETURN_IF_ERROR(boxes_host_.Reserve(static_cast<size_t>(kBoxBlockSize) * map_size * sizeof(float)));
        TRT_RETURN_IF_ERROR(score_host_.Reserve(static_cast<size_t>(nms_pre_maxnum) * sizeof(float)));
        TRT_RETURN_IF_ERROR(cls_host_.Reserve(static_cast<size_t>(map_size) * sizeof(int)));
        TRT_RETURN_IF_ERROR(sorted_indices_host_.Reserve(static_cast<size_t>(nms_pre_maxnum) * sizeof(int)));
        TRT_RETURN_IF_ERROR(keep_data_host_.Reserve(static_cast<size_t>(nms_pre_maxnum) * sizeof(long)));

        if (class_num > 0) {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpy(
                nms_rescale_factor_dev_.data(), nms_rescale_factor.data(),
                static_cast<size_t>(class_num) * sizeof(float), cudaMemcpyHostToDevice));
        }

        TRT_RETURN_IF_CUDA_ERROR(cudaEventCreateWithFlags(
            &sync_ev_, cudaEventDisableTiming | cudaEventBlockingSync));
        iou3d_nms.reset(new Iou3dNmsCuda(output_h, output_w, nms_thresh));
        return iou3d_nms->InitStatus();
    };
    init_status_ = init();
}

PostprocessGPU::~PostprocessGPU() {
    if (sync_ev_) {
        cudaEventDestroy(sync_ev_);
        sync_ev_ = nullptr;
    }
}

trt_bev_occ::Status PostprocessGPU::DoPostprocess(void ** const bev_buffer,
                                                  std::vector<Box>& out_detections,
                                                  bool is_fp16,
                                                  cudaStream_t stream) {
    TRT_NVTX_SCOPE_COLOR("PostprocessGPU::Det3D", 0xFFFBBC04u);
    out_detections.clear();
    if (!init_status_.ok()) return init_status_;
    if (!bev_buffer || map_size <= 0) return trt_bev_occ::Status::Ok();

    const int num_tasks = static_cast<int>(class_num_pre_task.size());
    int cur_start_label = 0;

    for (int i = 0; i < num_tasks; ++i) {
        if (!bev_buffer[i * 6 + 0] || !bev_buffer[i * 6 + 1] || !bev_buffer[i * 6 + 2] ||
            !bev_buffer[i * 6 + 3] || !bev_buffer[i * 6 + 5]) {
            cur_start_label += class_num_pre_task[i];
            continue;
        }

        dim3 grid(DIVUP(map_size, NUM_THREADS));
        TRT_RETURN_IF_CUDA_ERROR(cudaMemsetAsync(valid_box_num_dev_.data(), 0, sizeof(int), stream));
        if (is_fp16) {
            BEVDecodeObjectKernel<__half><<<grid, NUM_THREADS, 0, stream>>>(
                map_size, score_thresh, x_start, y_start, x_step, y_step,
                output_w, class_num_pre_task[i], cur_start_label,
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 0]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 1]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 2]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 3]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 4]),
                reinterpret_cast<const __half*>(bev_buffer[i * 6 + 5]),
                boxes_dev_.as<float>(), score_in_dev_.as<float>(),
                cls_dev_.as<int>(), valid_box_num_dev_.as<int>(),
                nms_rescale_factor_dev_.as<float>());
        } else {
            BEVDecodeObjectKernel<float><<<grid, NUM_THREADS, 0, stream>>>(
                map_size, score_thresh, x_start, y_start, x_step, y_step,
                output_w, class_num_pre_task[i], cur_start_label,
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 0]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 1]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 2]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 3]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 4]),
                reinterpret_cast<const float*>(bev_buffer[i * 6 + 5]),
                boxes_dev_.as<float>(), score_in_dev_.as<float>(),
                cls_dev_.as<int>(), valid_box_num_dev_.as<int>(),
                nms_rescale_factor_dev_.as<float>());
        }
        TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());

        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            valid_box_num_host_.data(), valid_box_num_dev_.data(), sizeof(int),
            cudaMemcpyDeviceToHost, stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(sync_ev_, stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(sync_ev_));

        int valid_total = *valid_box_num_host_.as<int>();
        if (valid_total <= 0) {
            cur_start_label += class_num_pre_task[i];
            continue;
        }
        if (valid_total > map_size) valid_total = map_size;

        // Zero-allocation GPU sequence + CUB DeviceRadixSort descending
        fill_sequence_kernel<<<DIVUP(valid_total, NUM_THREADS), NUM_THREADS, 0, stream>>>(
            indices_in_dev_.as<int>(), valid_total);
        size_t temp_bytes = cub_temp_dev_.capacity();
        TRT_RETURN_IF_CUDA_ERROR(cub::DeviceRadixSort::SortPairsDescending(
            cub_temp_dev_.data(), temp_bytes,
            score_in_dev_.as<float>(), score_out_dev_.as<float>(),
            indices_in_dev_.as<int>(), indices_out_dev_.as<int>(),
            valid_total, 0, sizeof(float) * 8, stream));

        const int box_num_pre = std::min(valid_total, nms_pre_maxnum);
        float task_nms_thr = (i < static_cast<int>(nms_thr_per_task.size()))
                                 ? nms_thr_per_task[i]
                                 : nms_thresh;

        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            sorted_indices_host_.data(), indices_out_dev_.data(),
            static_cast<size_t>(box_num_pre) * sizeof(int), cudaMemcpyDeviceToHost, stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            boxes_host_.data(), boxes_dev_.data(),
            static_cast<size_t>(kBoxBlockSize) * valid_total * sizeof(float), cudaMemcpyDeviceToHost, stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            score_host_.data(), score_out_dev_.data(),
            static_cast<size_t>(box_num_pre) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            cls_host_.data(), cls_dev_.data(),
            static_cast<size_t>(valid_total) * sizeof(int), cudaMemcpyDeviceToHost, stream));

        int box_num_post = 0;
        TRT_RETURN_IF_ERROR(iou3d_nms->DoIou3dNms(
            box_num_pre, boxes_dev_.as<float>(), indices_out_dev_.as<int>(),
            keep_data_host_.as<long>(), box_num_post, task_nms_thr, stream));
        box_num_post = std::min(box_num_post, nms_post_maxnum);

        const auto* h_keep = keep_data_host_.as<long>();
        const auto* h_idx = sorted_indices_host_.as<int>();
        const auto* h_boxes = boxes_host_.as<float>();
        const auto* h_score = score_host_.as<float>();
        const auto* h_cls = cls_host_.as<int>();

        for (int j = 0; j < box_num_post; ++j) {
            int k = static_cast<int>(h_keep[j]);
            int idx = h_idx[k];
            int lbl = h_cls[idx];
            float rs = (lbl >= 0 && lbl < static_cast<int>(nms_rescale_factor.size()) && nms_rescale_factor[lbl] > 0.0f)
                           ? nms_rescale_factor[lbl]
                           : 1.0f;
            Box box;
            box.x = h_boxes[idx * kBoxBlockSize + 0];
            box.y = h_boxes[idx * kBoxBlockSize + 1];
            box.z = h_boxes[idx * kBoxBlockSize + 2];
            box.l = h_boxes[idx * kBoxBlockSize + 3] / rs;
            box.w = h_boxes[idx * kBoxBlockSize + 4] / rs;
            box.h = h_boxes[idx * kBoxBlockSize + 5] / rs;
            box.r = h_boxes[idx * kBoxBlockSize + 6];
            box.vx = h_boxes[idx * kBoxBlockSize + 7];
            box.vy = h_boxes[idx * kBoxBlockSize + 8];
            box.label = lbl;
            box.score = h_score[k];
            box.z -= box.h * 0.5f;

            // Never leak NaN/Inf boxes into vehicle planning!
            if (!std::isfinite(box.x) || !std::isfinite(box.y) || !std::isfinite(box.z) ||
                !std::isfinite(box.l) || !std::isfinite(box.w) || !std::isfinite(box.h) ||
                !std::isfinite(box.r) || !std::isfinite(box.vx) || !std::isfinite(box.vy) ||
                !std::isfinite(box.score) || box.l <= 0.0f || box.w <= 0.0f || box.h <= 0.0f) {
                continue;
            }
            out_detections.push_back(box);
        }
        cur_start_label += class_num_pre_task[i];
    }
    return trt_bev_occ::Status::Ok();
}
