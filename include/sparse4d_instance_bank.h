#ifndef __SPARSE4D_INSTANCE_BANK_H__
#define __SPARSE4D_INSTANCE_BANK_H__

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <string>
#include <vector>

#include "iou3d_nms.h"
#include "status.h"

namespace trt_bev_occ {

struct Sparse4DConfig {
    int num_anchor = 900;
    int num_temp_instances = 600;       // 0 = single-frame (Sparse4D v1 / non-temporal)
    int embed_dims = 256;
    int anchor_dims = 11;               // [X, Y, Z, ln(L), ln(W), ln(H), SIN_YAW, COS_YAW, VX, VY, VZ]
    int num_classes = 10;
    int max_output_boxes = 300;
    float confidence_decay = 0.6f;
    float max_time_interval = 2.0f;     // seconds
    float default_time_interval = 0.5f; // seconds
    float score_threshold = 0.0f;       // applied to cls_score_origin when > 0
    float track_threshold = -1.0f;      // < 0 = None (matches default Sparse4DHead)
    bool enable_tracking = true;
    bool legacy_yaw_projection = true;  // true = exact Horizon/SparseEnd2End pretrained weight parity
    bool convert_lidar_to_ego = true;   // true = convert decoded boxes to unified Ego frame (bottom-center z)
    float max_det_radius = 0.0f;        // <= 0 = disabled
    int max_queue_length = -1;          // Sparse4D v1 H=4 feature queue cap (-1 = engine default, 0 = force H=1)
};

struct Sparse4DTemporalInputs {
    const float* temp_instance_feature = nullptr;  // [num_temp_instances * embed_dims]
    const float* temp_anchor = nullptr;            // [num_temp_instances * anchor_dims]
    const int32_t* track_ids = nullptr;            // [num_anchor]
    float time_interval = 0.5f;
    int32_t mask = 0;                              // 0 = frame0/reset, 1 = temporal active
    bool was_reset = false;
};

// Pure-C++17 Sparse4D Temporal Instance Bank + End-to-End 3D MOT Tracker + Box Decoder.
// Supports Sparse4D v1 (single-frame), v2 (temporal without quality head), and v3 (temporal + quality head).
class SparseInstanceBank {
public:
    explicit SparseInstanceBank(const Sparse4DConfig& cfg);
    ~SparseInstanceBank() = default;

    const Sparse4DConfig& Config() const noexcept { return cfg_; }
    bool IsWarm() const noexcept { return has_history_; }
    int32_t PrevTrackId() const noexcept { return prev_id_; }

    void Reset();

    // Prepare temporal inputs for the current frame (projects cached anchors with ego-motion + velocity).
    // lidar2global: 4x4 homogeneous transform from current LiDAR frame to Global frame.
    // timestamp_sec: frame timestamp in seconds (0.0 if unknown / constant).
    Sparse4DTemporalInputs PrepareFrame(const std::string& scene_token,
                                        double timestamp_sec,
                                        const Eigen::Matrix4d& lidar2global);

    // Cache top-K temporal queries, propagate/assign persistent track IDs, and decode 3D boxes.
    // pred_quality: optional [num_anchor * 2] (Sparse4D v3); pass nullptr for Sparse4D v2.
    // pred_track_id: optional [num_anchor] int32 output from TRT head; nullptr falls back to bank state.
    Status UpdateAndDecode(const float* pred_instance_feature,
                           const float* pred_anchor,
                           const float* pred_cls_logits,
                           const float* pred_quality,
                           const int32_t* pred_track_id,
                           const Eigen::Quaternion<float>& lidar2ego_rot,
                           const Eigen::Translation3f& lidar2ego_trans,
                           std::vector<Box>& out_boxes);

    // Pure anchor projection utility (exposed for unit testing & parity checks).
    static void AnchorProjection(float* anchors,
                                 int num_anchors,
                                 int anchor_dims,
                                 const Eigen::Matrix4f& T_temp2cur,
                                 float dt_sec,
                                 bool legacy_yaw_projection = true);

private:
    static inline float Sigmoid(float x) noexcept;

    Sparse4DConfig cfg_;
    bool has_history_ = false;
    int32_t last_mask_ = 0;
    int32_t prev_id_ = 0;

    std::string last_scene_token_;
    double last_timestamp_sec_ = 0.0;
    bool has_last_timestamp_ = false;
    Eigen::Matrix4d last_lidar2global_ = Eigen::Matrix4d::Identity();

    std::vector<float> cached_feature_;     // [K * C]
    std::vector<float> cached_anchor_;      // [K * anchor_dims]
    std::vector<float> cached_confidence_;  // [K]
    std::vector<int32_t> cached_track_ids_; // [Q]
    std::vector<int32_t> temp_topk_idx_;    // [K]

    // Scratch buffers (zero per-frame heap allocations on hot path!)
    std::vector<float> scratch_conf_raw_;
    std::vector<float> scratch_conf_fused_;
    std::vector<float> scratch_next_feature_;
    std::vector<float> scratch_next_anchor_;
    std::vector<float> scratch_next_conf_;
    std::vector<int32_t> scratch_cur_track_ids_;
    std::vector<int32_t> scratch_next_track_ids_;
    std::vector<int32_t> scratch_order_;
};

}  // namespace trt_bev_occ

#endif  // __SPARSE4D_INSTANCE_BANK_H__
