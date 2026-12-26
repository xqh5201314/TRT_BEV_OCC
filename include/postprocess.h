#pragma once

#include <memory>
#include <vector>

#include "iou3d_nms.h"
#include "common.h"

class PostprocessGPU {
public:
    PostprocessGPU() = default;
    PostprocessGPU(const int _class_num,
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
                   const std::vector<float>& _nms_thr_per_task = {});

    ~PostprocessGPU();

    PostprocessGPU(const PostprocessGPU&) = delete;
    PostprocessGPU& operator=(const PostprocessGPU&) = delete;

    const trt_bev_occ::Status& InitStatus() const noexcept { return init_status_; }

    trt_bev_occ::Status DoPostprocess(void ** const bev_buffer, std::vector<Box>& out_detections,
                                      bool is_fp16 = false, cudaStream_t stream = 0);

private:
    trt_bev_occ::Status init_status_ = trt_bev_occ::Status::Ok();
    int class_num = 0;
    float score_thresh = 0.1f;
    float nms_thresh = 0.2f;
    int nms_pre_maxnum = 1000;
    int nms_post_maxnum = 500;
    int output_h = 0;
    int output_w = 0;
    float x_step = 0.0f;
    float y_step = 0.0f;
    float x_start = 0.0f;
    float y_start = 0.0f;
    int map_size = 0;

    std::vector<int> class_num_pre_task;
    std::vector<float> nms_rescale_factor;
    std::vector<float> nms_thr_per_task;

    std::unique_ptr<Iou3dNmsCuda> iou3d_nms;

    trt_bev_occ::CudaDeviceBuffer boxes_dev_;
    trt_bev_occ::CudaDeviceBuffer score_in_dev_;
    trt_bev_occ::CudaDeviceBuffer score_out_dev_;
    trt_bev_occ::CudaDeviceBuffer cls_dev_;
    trt_bev_occ::CudaDeviceBuffer indices_in_dev_;
    trt_bev_occ::CudaDeviceBuffer indices_out_dev_;
    trt_bev_occ::CudaDeviceBuffer cub_temp_dev_;
    trt_bev_occ::CudaDeviceBuffer valid_box_num_dev_;
    trt_bev_occ::CudaDeviceBuffer nms_rescale_factor_dev_;

    trt_bev_occ::CudaPinnedBuffer valid_box_num_host_;
    trt_bev_occ::CudaPinnedBuffer boxes_host_;
    trt_bev_occ::CudaPinnedBuffer score_host_;
    trt_bev_occ::CudaPinnedBuffer cls_host_;
    trt_bev_occ::CudaPinnedBuffer sorted_indices_host_;
    trt_bev_occ::CudaPinnedBuffer keep_data_host_;
    cudaEvent_t sync_ev_ = nullptr;
};
