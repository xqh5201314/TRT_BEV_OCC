#include "sparse4d_instance_bank.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace trt_bev_occ {

namespace {

constexpr int kIdxX = 0;
constexpr int kIdxY = 1;
constexpr int kIdxZ = 2;
constexpr int kIdxL = 3;  // x_size (length) in Sparse4D/nuScenes LiDAR convention
constexpr int kIdxW = 4;  // y_size (width)
constexpr int kIdxH = 5;  // z_size (height)
constexpr int kIdxSinYaw = 6;
constexpr int kIdxCosYaw = 7;
constexpr int kIdxVx = 8;
constexpr int kIdxVy = 9;
constexpr int kIdxVz = 10;

struct DecodeCand {
    int32_t query_idx = 0;
    int32_t cls_id = 0;
    float cls_score_origin = 0.0f;
    float final_score = 0.0f;
};

}  // namespace

inline float SparseInstanceBank::Sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        float ez = std::exp(-x);
        return 1.0f / (1.0f + ez);
    } else {
        float ez = std::exp(x);
        return ez / (1.0f + ez);
    }
}

SparseInstanceBank::SparseInstanceBank(const Sparse4DConfig& cfg) : cfg_(cfg) {
    const int Q = std::max(1, cfg_.num_anchor);
    const int K = std::max(0, std::min(cfg_.num_temp_instances, Q));
    const int C = std::max(1, cfg_.embed_dims);
    const int D = std::max(8, cfg_.anchor_dims);
    cfg_.num_anchor = Q;
    cfg_.num_temp_instances = K;
    cfg_.embed_dims = C;
    cfg_.anchor_dims = D;

    cached_feature_.assign(static_cast<size_t>(K) * C, 0.0f);
    cached_anchor_.assign(static_cast<size_t>(K) * D, 0.0f);
    cached_confidence_.assign(static_cast<size_t>(K), 0.0f);
    cached_track_ids_.assign(static_cast<size_t>(Q), -1);
    temp_topk_idx_.assign(static_cast<size_t>(K), 0);

    scratch_conf_raw_.resize(static_cast<size_t>(Q), 0.0f);
    scratch_conf_fused_.resize(static_cast<size_t>(Q), 0.0f);
    scratch_next_feature_.resize(static_cast<size_t>(K) * C, 0.0f);
    scratch_next_anchor_.resize(static_cast<size_t>(K) * D, 0.0f);
    scratch_next_conf_.resize(static_cast<size_t>(K), 0.0f);
    scratch_cur_track_ids_.resize(static_cast<size_t>(Q), -1);
    scratch_next_track_ids_.resize(static_cast<size_t>(Q), -1);
    scratch_order_.resize(static_cast<size_t>(Q), 0);

    Reset();
}

void SparseInstanceBank::Reset() {
    has_history_ = false;
    last_mask_ = 0;
    prev_id_ = 0;
    last_scene_token_.clear();
    last_timestamp_sec_ = 0.0;
    has_last_timestamp_ = false;
    last_lidar2global_ = Eigen::Matrix4d::Identity();

    std::fill(cached_feature_.begin(), cached_feature_.end(), 0.0f);
    std::fill(cached_anchor_.begin(), cached_anchor_.end(), 0.0f);
    std::fill(cached_confidence_.begin(), cached_confidence_.end(), 0.0f);
    std::fill(cached_track_ids_.begin(), cached_track_ids_.end(), -1);
}

void SparseInstanceBank::AnchorProjection(float* anchors,
                                          int num_anchors,
                                          int anchor_dims,
                                          const Eigen::Matrix4f& T_temp2cur,
                                          float dt_sec,
                                          bool legacy_yaw_projection) {
    if (!anchors || num_anchors <= 0 || anchor_dims < 8) return;

    const float r00 = T_temp2cur(0, 0), r01 = T_temp2cur(0, 1), r02 = T_temp2cur(0, 2), tx = T_temp2cur(0, 3);
    const float r10 = T_temp2cur(1, 0), r11 = T_temp2cur(1, 1), r12 = T_temp2cur(1, 2), ty = T_temp2cur(1, 3);
    const float r20 = T_temp2cur(2, 0), r21 = T_temp2cur(2, 1), r22 = T_temp2cur(2, 2), tz = T_temp2cur(2, 3);

    const bool has_vel = (anchor_dims >= 11);
    const bool has_vel2 = (anchor_dims >= 10);

    for (int i = 0; i < num_anchors; ++i) {
        float* a = anchors + static_cast<size_t>(i) * anchor_dims;
        float vx = has_vel2 ? a[kIdxVx] : 0.0f;
        float vy = has_vel2 ? a[kIdxVy] : 0.0f;
        float vz = has_vel  ? a[kIdxVz] : 0.0f;

        // Constant-velocity motion compensation: center_t = center_{t-1} + vel * dt
        float cx = a[kIdxX] + vx * dt_sec;
        float cy = a[kIdxY] + vy * dt_sec;
        float cz = a[kIdxZ] + vz * dt_sec;

        // Transform center from prev LiDAR frame to current LiDAR frame
        a[kIdxX] = r00 * cx + r01 * cy + r02 * cz + tx;
        a[kIdxY] = r10 * cx + r11 * cy + r12 * cz + ty;
        a[kIdxZ] = r20 * cx + r21 * cy + r22 * cz + tz;

        // Rotate heading vector [cos_yaw, sin_yaw]^T by R[:2,:2]
        // Note: official Horizon Sparse4D v2/v3 & SparseEnd2End weights were trained with
        // yaw_new = R[:2,:2] @ [COS_YAW, SIN_YAW] written directly into slots [6, 7] without swapping back!
        const float sin_y = a[kIdxSinYaw];
        const float cos_y = a[kIdxCosYaw];
        const float rot_cos = r00 * cos_y + r01 * sin_y;
        const float rot_sin = r10 * cos_y + r11 * sin_y;
        if (legacy_yaw_projection) {
            a[kIdxSinYaw] = rot_cos;
            a[kIdxCosYaw] = rot_sin;
        } else {
            a[kIdxSinYaw] = rot_sin;
            a[kIdxCosYaw] = rot_cos;
        }

        // Rotate velocity vector into current LiDAR frame
        if (has_vel) {
            a[kIdxVx] = r00 * vx + r01 * vy + r02 * vz;
            a[kIdxVy] = r10 * vx + r11 * vy + r12 * vz;
            a[kIdxVz] = r20 * vx + r21 * vy + r22 * vz;
        } else if (has_vel2) {
            a[kIdxVx] = r00 * vx + r01 * vy;
            a[kIdxVy] = r10 * vx + r11 * vy;
        }
    }
}

Sparse4DTemporalInputs SparseInstanceBank::PrepareFrame(const std::string& scene_token,
                                                        double timestamp_sec,
                                                        const Eigen::Matrix4d& lidar2global) {
    Sparse4DTemporalInputs out;
    out.time_interval = cfg_.default_time_interval;
    out.mask = 0;
    out.was_reset = false;

    if (cfg_.num_temp_instances <= 0) {
        last_mask_ = 0;
        return out;
    }

    bool can_use_history = has_history_;
    double raw_dt = 0.0;
    if (can_use_history) {
        const bool scene_changed =
            (!scene_token.empty() && !last_scene_token_.empty() && scene_token != last_scene_token_);
        if (scene_changed) {
            can_use_history = false;
            out.was_reset = true;
        } else if (has_last_timestamp_ && timestamp_sec > 0.0 && last_timestamp_sec_ > 0.0) {
            raw_dt = timestamp_sec - last_timestamp_sec_;
            const double eps = 1e-6;
            if (raw_dt < -eps || std::fabs(raw_dt) > static_cast<double>(cfg_.max_time_interval) + eps) {
                can_use_history = false;
                out.was_reset = true;
            }
        }
    }

    if (can_use_history) {
        // Compute relative transform in double precision to avoid catastrophic cancellation in global coords
        Eigen::Matrix4d T_temp2cur_d = lidar2global.inverse() * last_lidar2global_;
        Eigen::Matrix4f T_temp2cur_f = T_temp2cur_d.cast<float>();

        // Matches PyTorch InstanceBank::get: projection uses exact raw_dt (0 if identical timestamp),
        // while the head refine layer receives default_time_interval when raw_dt == 0.
        const float proj_dt = static_cast<float>(raw_dt);
        const float head_dt = (std::fabs(raw_dt) > 1e-6)
                                  ? static_cast<float>(raw_dt)
                                  : cfg_.default_time_interval;
        AnchorProjection(cached_anchor_.data(),
                         cfg_.num_temp_instances,
                         cfg_.anchor_dims,
                         T_temp2cur_f,
                         proj_dt,
                         cfg_.legacy_yaw_projection);
        out.mask = 1;
        out.time_interval = head_dt;
    } else {
        if (has_history_) {
            Reset();
            out.was_reset = true;
        }
        out.mask = 0;
        out.time_interval = cfg_.default_time_interval;
    }

    last_mask_ = out.mask;
    last_scene_token_ = scene_token;
    last_lidar2global_ = lidar2global;
    if (timestamp_sec > 0.0) {
        last_timestamp_sec_ = timestamp_sec;
        has_last_timestamp_ = true;
    }

    out.temp_instance_feature = cached_feature_.data();
    out.temp_anchor = cached_anchor_.data();
    out.track_ids = cached_track_ids_.data();
    return out;
}

Status SparseInstanceBank::UpdateAndDecode(const float* pred_instance_feature,
                                           const float* pred_anchor,
                                           const float* pred_cls_logits,
                                           const float* pred_quality,
                                           const int32_t* pred_track_id,
                                           const Eigen::Quaternion<float>& lidar2ego_rot,
                                           const Eigen::Translation3f& lidar2ego_trans,
                                           std::vector<Box>& out_boxes) {
    out_boxes.clear();
    if (!pred_anchor || !pred_cls_logits) {
        return Status::InvalidArgument("SparseInstanceBank::UpdateAndDecode null anchor/cls pointer");
    }

    const int Q = cfg_.num_anchor;
    const int K = cfg_.num_temp_instances;
    const int C = cfg_.embed_dims;
    const int D = cfg_.anchor_dims;
    const int num_cls = cfg_.num_classes;

    if (K > 0 && !pred_instance_feature) {
        return Status::InvalidArgument("SparseInstanceBank::UpdateAndDecode null instance_feature in temporal mode");
    }

    // 1. Per-query max sigmoid confidence (for temporal cache & track ID assignment)
    for (int q = 0; q < Q; ++q) {
        const float* row = pred_cls_logits + static_cast<size_t>(q) * num_cls;
        float max_logit = row[0];
        for (int c = 1; c < num_cls; ++c) {
            if (row[c] > max_logit) max_logit = row[c];
        }
        float s = Sigmoid(max_logit);
        scratch_conf_raw_[q] = s;
        scratch_conf_fused_[q] = s;
    }

    // 2. Temporal confidence decay fusion + Top-K instance caching
    if (K > 0) {
        if (has_history_ && last_mask_ == 1) {
            for (int q = 0; q < K; ++q) {
                float decayed = cached_confidence_[q] * cfg_.confidence_decay;
                if (decayed > scratch_conf_fused_[q]) {
                    scratch_conf_fused_[q] = decayed;
                }
            }
        }

        std::iota(scratch_order_.begin(), scratch_order_.end(), 0);
        std::partial_sort(
            scratch_order_.begin(),
            scratch_order_.begin() + K,
            scratch_order_.end(),
            [&](int32_t a, int32_t b) {
                if (scratch_conf_fused_[a] != scratch_conf_fused_[b]) {
                    return scratch_conf_fused_[a] > scratch_conf_fused_[b];
                }
                return a < b;
            });

        for (int i = 0; i < K; ++i) {
            const int32_t qi = scratch_order_[i];
            temp_topk_idx_[i] = qi;
            scratch_next_conf_[i] = scratch_conf_fused_[qi];
            std::memcpy(scratch_next_feature_.data() + static_cast<size_t>(i) * C,
                        pred_instance_feature + static_cast<size_t>(qi) * C,
                        static_cast<size_t>(C) * sizeof(float));
            std::memcpy(scratch_next_anchor_.data() + static_cast<size_t>(i) * D,
                        pred_anchor + static_cast<size_t>(qi) * D,
                        static_cast<size_t>(D) * sizeof(float));
        }
        cached_confidence_.swap(scratch_next_conf_);
        cached_feature_.swap(scratch_next_feature_);
        cached_anchor_.swap(scratch_next_anchor_);
        has_history_ = true;
    }

    // 3. End-to-End 3D MOT Track ID assignment & propagation (exact PyTorch InstanceBank::get_track_id)
    const bool use_tracking = cfg_.enable_tracking && (K > 0);
    if (use_tracking) {
        if (pred_track_id) {
            std::memcpy(scratch_cur_track_ids_.data(), pred_track_id, static_cast<size_t>(Q) * sizeof(int32_t));
        } else if (last_mask_ == 1) {
            std::memcpy(scratch_cur_track_ids_.data(), cached_track_ids_.data(), static_cast<size_t>(Q) * sizeof(int32_t));
        } else {
            std::fill(scratch_cur_track_ids_.begin(), scratch_cur_track_ids_.end(), -1);
        }

        for (int q = 0; q < Q; ++q) {
            if (scratch_cur_track_ids_[q] < 0) {
                if (cfg_.track_threshold < 0.0f || scratch_conf_raw_[q] >= cfg_.track_threshold) {
                    scratch_cur_track_ids_[q] = prev_id_++;
                }
            }
        }

        // Propagate top-K track IDs into next frame's [0..K-1], pad [K..Q-1] with -1
        std::fill(scratch_next_track_ids_.begin(), scratch_next_track_ids_.end(), -1);
        for (int i = 0; i < K; ++i) {
            scratch_next_track_ids_[i] = scratch_cur_track_ids_[temp_topk_idx_[i]];
        }
        cached_track_ids_.swap(scratch_next_track_ids_);
    }

    // 4. SparseBox3DDecoder (supports BOTH v3 with pred_quality and v2 without pred_quality!)
    std::vector<DecodeCand> cands;
    if (use_tracking) {
        // squeeze_cls = true: 1 best class per query (matches decoder.py when track_id is not None)
        cands.resize(static_cast<size_t>(Q));
        for (int q = 0; q < Q; ++q) {
            const float* row = pred_cls_logits + static_cast<size_t>(q) * num_cls;
            int best_c = 0;
            float best_logit = row[0];
            for (int c = 1; c < num_cls; ++c) {
                if (row[c] > best_logit) {
                    best_logit = row[c];
                    best_c = c;
                }
            }
            float s = Sigmoid(best_logit);
            cands[q] = DecodeCand{q, best_c, s, s};
        }
    } else {
        // squeeze_cls = false: flatten [Q * num_cls] multi-class top-K
        cands.resize(static_cast<size_t>(Q) * num_cls);
        for (int q = 0; q < Q; ++q) {
            const float* row = pred_cls_logits + static_cast<size_t>(q) * num_cls;
            for (int c = 0; c < num_cls; ++c) {
                float s = Sigmoid(row[c]);
                cands[static_cast<size_t>(q) * num_cls + c] = DecodeCand{q, c, s, s};
            }
        }
    }

    const int max_out = std::min<int>(std::max(1, cfg_.max_output_boxes), static_cast<int>(cands.size()));
    std::partial_sort(
        cands.begin(),
        cands.begin() + max_out,
        cands.end(),
        [](const DecodeCand& a, const DecodeCand& b) {
            if (a.cls_score_origin != b.cls_score_origin) return a.cls_score_origin > b.cls_score_origin;
            if (a.query_idx != b.query_idx) return a.query_idx < b.query_idx;
            return a.cls_id < b.cls_id;
        });
    cands.resize(static_cast<size_t>(max_out));

    // Sparse4D v3 quality centerness re-scoring: final_score = cls_score * sigmoid(quality[q, CNS=0])
    if (pred_quality != nullptr) {
        for (auto& cd : cands) {
            float cns = Sigmoid(pred_quality[static_cast<size_t>(cd.query_idx) * 2 + 0]);
            cd.final_score = cd.cls_score_origin * cns;
        }
        std::stable_sort(
            cands.begin(), cands.end(),
            [](const DecodeCand& a, const DecodeCand& b) { return a.final_score > b.final_score; });
    }

    // Prepare LiDAR -> Ego rotation & translation
    Eigen::Quaternion<float> q_l2e = lidar2ego_rot;
    if (q_l2e.norm() > 1e-6f) q_l2e.normalize();
    else q_l2e = Eigen::Quaternion<float>::Identity();
    const Eigen::Matrix3f R_l2e = q_l2e.matrix();
    const Eigen::Vector3f t_l2e = lidar2ego_trans.translation();

    out_boxes.reserve(cands.size());
    for (const auto& cd : cands) {
        if (cfg_.score_threshold > 0.0f && cd.cls_score_origin < cfg_.score_threshold) {
            continue;
        }
        const float* a = pred_anchor + static_cast<size_t>(cd.query_idx) * D;
        if (!std::isfinite(a[kIdxX]) || !std::isfinite(a[kIdxY]) || !std::isfinite(a[kIdxZ])) {
            continue;
        }

        // Clamp log-dimensions before exp() to guard against inf/NaN on untrained/synthetic weights
        const float log_l = std::max(-10.0f, std::min(10.0f, a[kIdxL]));
        const float log_w = std::max(-10.0f, std::min(10.0f, a[kIdxW]));
        const float log_h = std::max(-10.0f, std::min(10.0f, a[kIdxH]));
        const float l = std::exp(log_l);
        const float w = std::exp(log_w);
        const float h = std::exp(log_h);
        const float yaw_l = std::atan2(a[kIdxSinYaw], a[kIdxCosYaw]);
        const float vx_l = (D >= 10) ? a[kIdxVx] : 0.0f;
        const float vy_l = (D >= 10) ? a[kIdxVy] : 0.0f;
        const float vz_l = (D >= 11) ? a[kIdxVz] : 0.0f;

        Box b;
        if (cfg_.convert_lidar_to_ego) {
            Eigen::Vector3f c_ego = R_l2e * Eigen::Vector3f(a[kIdxX], a[kIdxY], a[kIdxZ]) + t_l2e;
            Eigen::Vector3f h_ego = R_l2e * Eigen::Vector3f(std::cos(yaw_l), std::sin(yaw_l), 0.0f);
            Eigen::Vector3f v_ego = R_l2e * Eigen::Vector3f(vx_l, vy_l, vz_l);
            b.x = c_ego.x();
            b.y = c_ego.y();
            b.z = c_ego.z() - 0.5f * h;  // Unified bottom-center Z in ego frame
            b.r = std::atan2(h_ego.y(), h_ego.x());
            b.vx = v_ego.x();
            b.vy = v_ego.y();
        } else {
            b.x = a[kIdxX];
            b.y = a[kIdxY];
            b.z = a[kIdxZ] - 0.5f * h;
            b.r = yaw_l;
            b.vx = vx_l;
            b.vy = vy_l;
        }
        if (cfg_.max_det_radius > 0.0f && std::hypot(b.x, b.y) > cfg_.max_det_radius) {
            continue;
        }
        b.l = l;
        b.w = w;
        b.h = h;
        b.score = cd.final_score;
        b.label = cd.cls_id;
        b.track_id = use_tracking ? scratch_cur_track_ids_[cd.query_idx] : -1;
        out_boxes.push_back(b);
    }

    return Status::Ok();
}

}  // namespace trt_bev_occ
