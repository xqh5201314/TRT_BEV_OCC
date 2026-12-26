#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include "cuda_utils.h"

// GPU Panoptic-FlashOCC Instance Clustering Postprocessor (CUDA-Graph safe & deterministic top-K):
// 1. 3x3 max-pool NMS + score thresholding on center heatmap
// 2. Deterministic GPU top-K sort by (score desc, y asc, x asc) -> reproducible IDs 1..K
// 3. Per-voxel nearest-center assignment for thing classes -> panoptic instance IDs [W, H, Z] (int32)
class PanopticPostprocessGPU {
public:
    PanopticPostprocessGPU(int bev_h, int bev_w, int occ_z,
                           const std::vector<int> &thing_classes,
                           float center_thresh = 0.1f,
                           int max_instances = 256,
                           float max_assign_dist = 20.0f);
    ~PanopticPostprocessGPU() = default;

    PanopticPostprocessGPU(const PanopticPostprocessGPU&) = delete;
    PanopticPostprocessGPU& operator=(const PanopticPostprocessGPU&) = delete;

    const trt_bev_occ::Status& InitStatus() const noexcept { return init_status_; }

    // Async CUDA-Graph-safe launch (NO internal cudaStreamSynchronize!)
    trt_bev_occ::Status Run(const uint8_t *sem_label_u8_dev,
                            const void *center_dev, bool center_is_fp16, int center_channels,
                            const void *offset_dev, bool offset_is_fp16,
                            int32_t *inst_id_dev,
                            cudaStream_t stream);

    // Valid after the stream passed to Run() has been synchronized
    int GetLastInstanceCount() const noexcept;

private:
    trt_bev_occ::Status init_status_ = trt_bev_occ::Status::Ok();
    int bev_h_;
    int bev_w_;
    int occ_z_;
    float center_thresh_;
    int max_instances_;
    int max_raw_peaks_;
    float max_assign_dist_sq_;
    uint32_t thing_mask_ = 0u;

    trt_bev_occ::CudaDeviceBuffer raw_peaks_dev_;     // [max_raw_peaks * 3] (score, x, y)
    trt_bev_occ::CudaDeviceBuffer centers_xy_dev_;    // [max_instances * 2] sorted top-K (x, y)
    trt_bev_occ::CudaDeviceBuffer raw_count_dev_;
    trt_bev_occ::CudaDeviceBuffer inst_count_dev_;
    trt_bev_occ::CudaPinnedBuffer inst_count_host_;
};
