#ifndef __PANOPTIC_POSTPROCESS_H__
#define __PANOPTIC_POSTPROCESS_H__

#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

// GPU Panoptic-FlashOCC Instance Clustering Postprocessor:
// Given semantic occupancy labels [W, H, Z] (uint8), BEV instance center heatmap [1, C_ctr, H, W],
// and BEV center offset field [1, 2, H, W], performs:
//   1. 3x3 max-pool NMS + score thresholding on center heatmap -> top-K instance centers
//   2. Per-voxel nearest-center assignment for thing classes -> panoptic instance IDs [W, H, Z] (int32)
class PanopticPostprocessGPU {
public:
    PanopticPostprocessGPU(int bev_h, int bev_w, int occ_z,
                           const std::vector<int> &thing_classes,
                           float center_thresh = 0.1f,
                           int max_instances = 256,
                           float max_assign_dist = 20.0f);
    ~PanopticPostprocessGPU();

    void Run(const uint8_t *sem_label_u8_dev,
             const void *center_dev, bool center_is_fp16, int center_channels,
             const void *offset_dev, bool offset_is_fp16,
             int32_t *inst_id_dev,
             cudaStream_t stream);

    int GetLastInstanceCount() const { return last_inst_count_; }

private:
    int bev_h_;
    int bev_w_;
    int occ_z_;
    float center_thresh_;
    int max_instances_;
    float max_assign_dist_sq_;
    uint32_t thing_mask_ = 0u;

    float *centers_xy_dev_ = nullptr; // [max_instances * 2] (x, y)
    int *inst_count_dev_ = nullptr;
    int last_inst_count_ = 0;
};

#endif
