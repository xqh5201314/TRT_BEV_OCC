#pragma once

#include <cstdint>
#include <vector>
#include "common.h"

constexpr int THREADS_PER_BLOCK = 16;
constexpr int THREADS_PER_BLOCK_NMS = sizeof(unsigned long long) * 8;
constexpr float EPS = 1e-8f;
constexpr int kBoxBlockSize = 9;

struct Box {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float l = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float r = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float score = 0.0f;
    int label = 0;
    int32_t track_id = -1;
};

class Iou3dNmsCuda {
public:
    Iou3dNmsCuda(const int head_x_size,
                 const int head_y_size,
                 const float nms_overlap_thresh);
    ~Iou3dNmsCuda();

    Iou3dNmsCuda(const Iou3dNmsCuda&) = delete;
    Iou3dNmsCuda& operator=(const Iou3dNmsCuda&) = delete;

    const trt_bev_occ::Status& InitStatus() const noexcept { return init_status_; }

    trt_bev_occ::Status DoIou3dNms(const int box_num_pre,
                                   const float* res_box,
                                   const int* res_sorted_indices,
                                   long* host_keep_data,
                                   int& out_num_keep,
                                   float nms_thresh_override = -1.0f,
                                   cudaStream_t stream = 0);

private:
    trt_bev_occ::Status EnsureMaskCapacity(size_t elements);

    const float nms_overlap_thresh_;
    trt_bev_occ::Status init_status_ = trt_bev_occ::Status::Ok();
    trt_bev_occ::CudaDeviceBuffer dev_mask_;
    trt_bev_occ::CudaPinnedBuffer host_mask_;
    size_t mask_cap_ = 0;
    cudaEvent_t sync_ev_ = nullptr;
};
