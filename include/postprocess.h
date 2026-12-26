#ifndef __POSTPROCESS_H__
#define __POSTPROCESS_H__

#include <vector>

#include "iou3d_nms.h"
#include "common.h"


class PostprocessGPU{
public:
    PostprocessGPU(){};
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

    void DoPostprocess(void ** const bev_buffer, std::vector<Box>& out_detections,
                       bool is_fp16 = false, cudaStream_t stream = 0);
    ~PostprocessGPU();

    PostprocessGPU(const PostprocessGPU&) = delete;
    PostprocessGPU& operator=(const PostprocessGPU&) = delete;


private:
    int class_num = 0;
    float score_thresh = 0.1f;
    float nms_thresh = 0.2f;
    int nms_pre_maxnum = 1000;
    int nms_post_maxnum = 500;
    int down_sample = 16;
    int output_h = 0;
    int output_w = 0;
    float x_step = 0.0f;
    float y_step = 0.0f;
    float x_start = 0.0f;
    float y_start = 0.0f;
    int map_size = 0;
    int task_num = 0;

    std::vector<int> class_num_pre_task;
    std::vector<float> nms_rescale_factor;
    std::vector<float> nms_thr_per_task;

    std::unique_ptr<Iou3dNmsCuda> iou3d_nms;

    float* boxes_dev = nullptr;
    float* score_dev = nullptr;
    int* cls_dev = nullptr;
    int* valid_box_num = nullptr;
    int* valid_box_num_host = nullptr;
    int* sorted_indices_dev = nullptr;
    long* keep_data_host = nullptr;
    int* sorted_indices_host = nullptr;
    float* boxes_host = nullptr;
    float* score_host = nullptr;
    int* cls_host = nullptr;

    float* nms_rescale_factor_dev = nullptr;

};

#endif