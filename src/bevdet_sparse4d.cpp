#include "bevdet.h"
#include "nvtx_utils.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>

using trt_bev_occ::Status;
using trt_bev_occ::detail::IsFiniteVec3f;
using trt_bev_occ::detail::ValidateAndNormalizeQuat;

namespace {

inline void CopyFloatToPinnedBuf(const float* src, void* dst, nvinfer1::DataType dt, size_t count) {
    if (!src || !dst || count == 0) return;
    if (dt == nvinfer1::DataType::kHALF) {
        auto* out = reinterpret_cast<__half*>(dst);
        for (size_t i = 0; i < count; ++i) out[i] = __float2half_rn(src[i]);
    } else {
        std::memcpy(dst, src, count * sizeof(float));
    }
}

inline const float* ConvertPinnedBufToFloat(const void* src, nvinfer1::DataType dt, size_t count,
                                            std::vector<float>& scratch) {
    if (!src || count == 0) return nullptr;
    if (dt == nvinfer1::DataType::kHALF) {
        scratch.resize(count);
        const auto* in = reinterpret_cast<const __half*>(src);
        for (size_t i = 0; i < count; ++i) scratch[i] = __half2float(in[i]);
        return scratch.data();
    }
    return reinterpret_cast<const float*>(src);
}

}  // namespace

Status BEVDet::InitSparse4DState() {
    if (!buffer_map.count("pred_anchor") || !buffer_map.count("pred_class_score")) {
        return Status::IncompatibleEngine(
            "Sparse4D engine missing required output tensors 'pred_anchor' / 'pred_class_score'");
    }
    const nvinfer1::Dims a_dim = trt_context->getTensorShape("pred_anchor");
    const nvinfer1::Dims c_dim = trt_context->getTensorShape("pred_class_score");
    if (a_dim.nbDims == 3 && a_dim.d[1] > 0 && a_dim.d[2] >= 8) {
        s4d_.cfg.num_anchor = static_cast<int>(a_dim.d[1]);
        s4d_.cfg.anchor_dims = static_cast<int>(a_dim.d[2]);
    }
    if (c_dim.nbDims == 3 && c_dim.d[2] > 0) {
        s4d_.cfg.num_classes = static_cast<int>(c_dim.d[2]);
    }
    if (buffer_map.count("pred_instance_feature")) {
        const nvinfer1::Dims f_dim = trt_context->getTensorShape("pred_instance_feature");
        if (f_dim.nbDims == 3 && f_dim.d[2] > 0) s4d_.cfg.embed_dims = static_cast<int>(f_dim.d[2]);
    }
    if (buffer_map.count("temp_anchor")) {
        const nvinfer1::Dims ta_dim = trt_context->getTensorShape("temp_anchor");
        if (ta_dim.nbDims == 3 && ta_dim.d[1] > 0) s4d_.cfg.num_temp_instances = static_cast<int>(ta_dim.d[1]);
    } else {
        s4d_.cfg.num_temp_instances = 0;
    }

    s4d_.bank = std::make_unique<trt_bev_occ::SparseInstanceBank>(s4d_.cfg);
    const bool has_quality = buffer_map.count("pred_quality_score") > 0;
    const bool has_v1_hist = buffer_map.count("hist_feats") > 0 && buffer_map.count("curr_mc_ms_feat") > 0;

    auto reserve_if_present = [&](const char* name, trt_bev_occ::CudaPinnedBuffer& buf) -> Status {
        if (!buffer_map.count(name)) return Status::Ok();
        return buf.Reserve(trt_buffers_[buffer_map[name]].size());
    };

    s4d_.v1_engine_queue_len = 0;
    s4d_.v1_active_queue_cap = 0;
    s4d_.v1_feat_bytes = 0;
    s4d_.v1_queue.clear();
    s4d_.v1_pool.clear();

    if (has_v1_hist) {
        const nvinfer1::Dims hf_dim = trt_context->getTensorShape("hist_feats");
        const int qlen = (hf_dim.nbDims >= 1 && hf_dim.d[0] > 0) ? static_cast<int>(hf_dim.d[0]) : 0;
        const size_t curr_bytes = trt_buffers_[buffer_map["curr_mc_ms_feat"]].size();
        const size_t hist_bytes = trt_buffers_[buffer_map["hist_feats"]].size();
        if (qlen <= 0 || curr_bytes == 0 || hist_bytes != curr_bytes * static_cast<size_t>(qlen)) {
            return Status::IncompatibleEngine(
                "Sparse4D v1 hist_feats/curr_mc_ms_feat size mismatch: hist=" +
                std::to_string(hist_bytes) + ", curr=" + std::to_string(curr_bytes) +
                ", qlen=" + std::to_string(qlen));
        }
        s4d_.v1_engine_queue_len = qlen;
        s4d_.v1_active_queue_cap = (s4d_.cfg.max_queue_length >= 0)
                                       ? std::min(qlen, s4d_.cfg.max_queue_length)
                                       : qlen;
        s4d_.v1_feat_bytes = curr_bytes;
        s4d_.v1_pool.resize(static_cast<size_t>(s4d_.v1_active_queue_cap));
        for (int q = 0; q < s4d_.v1_active_queue_cap; ++q) {
            TRT_RETURN_IF_ERROR(s4d_.v1_pool[q].feat_dev.Reserve(curr_bytes, true));
        }
        for (int s = 0; s < 2; ++s) {
            TRT_RETURN_IF_ERROR(reserve_if_present("hist_lidar2img", s4d_.v1_hl2i_pinned[s]));
            TRT_RETURN_IF_ERROR(reserve_if_present("hist_T_cur2temp", s4d_.v1_hT_pinned[s]));
            TRT_RETURN_IF_ERROR(reserve_if_present("hist_time_intervals", s4d_.v1_hdt_pinned[s]));
            TRT_RETURN_IF_ERROR(reserve_if_present("hist_valid_mask", s4d_.v1_hmask_pinned[s]));
        }
        if (buffer_map.count("hist_valid_mask")) {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemset(trt_buffers_[buffer_map["hist_valid_mask"]].data(), 0,
                                                trt_buffers_[buffer_map["hist_valid_mask"]].size()));
        }
    }

    const char* ver_tag = has_quality ? "v3(quality)"
                        : (has_v1_hist ? "v1(H=4 queue)"
                        : (s4d_.cfg.num_temp_instances > 0 ? "v2(bank)" : "v1(H=1)"));
    TRT_LOG_INFO("BEVDet",
                 "Sparse4D Head: %s | Q=%d, K_temp=%d, V1_Q=%d/%d (%.1f MB/f), C=%d, D=%d, cls=%d, tracking=%s",
                 ver_tag, s4d_.cfg.num_anchor, s4d_.cfg.num_temp_instances,
                 s4d_.v1_active_queue_cap, s4d_.v1_engine_queue_len,
                 s4d_.v1_feat_bytes / (1024.0 * 1024.0),
                 s4d_.cfg.embed_dims, s4d_.cfg.anchor_dims, s4d_.cfg.num_classes,
                 IsPredTracking() ? "ON" : "OFF");

    for (int s = 0; s < 2; ++s) {
        TRT_RETURN_IF_ERROR(reserve_if_present("lidar2img", s4d_.lidar2img_pinned[s]));
        TRT_RETURN_IF_ERROR(reserve_if_present("image_wh", s4d_.image_wh_pinned[s]));
        TRT_RETURN_IF_ERROR(reserve_if_present("time_interval", s4d_.time_interval_pinned[s]));
        TRT_RETURN_IF_ERROR(reserve_if_present("mask", s4d_.mask_pinned[s]));
        TRT_RETURN_IF_ERROR(reserve_if_present("temp_instance_feature", s4d_.temp_feat_pinned[s]));
        TRT_RETURN_IF_ERROR(reserve_if_present("temp_anchor", s4d_.temp_anchor_pinned[s]));
        TRT_RETURN_IF_ERROR(reserve_if_present("track_id", s4d_.track_id_pinned[s]));
    }
    TRT_RETURN_IF_ERROR(reserve_if_present("pred_instance_feature", s4d_.pred_feat_pinned));
    TRT_RETURN_IF_ERROR(reserve_if_present("pred_anchor", s4d_.pred_anchor_pinned));
    TRT_RETURN_IF_ERROR(reserve_if_present("pred_class_score", s4d_.pred_cls_pinned));
    TRT_RETURN_IF_ERROR(reserve_if_present("pred_quality_score", s4d_.pred_quality_pinned));
    TRT_RETURN_IF_ERROR(reserve_if_present("pred_track_id", s4d_.pred_track_id_pinned));

    // Prime non-zero default time_interval & image_wh on device so early graph warmup stays finite
    if (buffer_map.count("time_interval")) {
        const int idx = buffer_map["time_interval"];
        const float def_dt = s4d_.cfg.default_time_interval;
        CopyFloatToPinnedBuf(&def_dt, s4d_.time_interval_pinned[0].data(),
                             trt_engine->getTensorDataType("time_interval"), 1);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpy(trt_buffers_[idx].data(), s4d_.time_interval_pinned[0].data(),
                                            trt_buffers_[idx].size(), cudaMemcpyHostToDevice));
    }
    if (buffer_map.count("image_wh")) {
        const int idx = buffer_map["image_wh"];
        std::vector<float> wh_init(static_cast<size_t>(N_img) * 2);
        for (int c = 0; c < N_img; ++c) {
            wh_init[c * 2 + 0] = static_cast<float>(input_img_w);
            wh_init[c * 2 + 1] = static_cast<float>(input_img_h);
        }
        CopyFloatToPinnedBuf(wh_init.data(), s4d_.image_wh_pinned[0].data(),
                             trt_engine->getTensorDataType("image_wh"), wh_init.size());
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpy(trt_buffers_[idx].data(), s4d_.image_wh_pinned[0].data(),
                                            trt_buffers_[idx].size(), cudaMemcpyHostToDevice));
    }
    return Status::Ok();
}

void BEVDet::ResetSparse4DStateLocked() {
    if (s4d_.bank) s4d_.bank->Reset();
    while (!s4d_.v1_queue.empty()) {
        s4d_.v1_pool.push_back(std::move(s4d_.v1_queue.back()));
        s4d_.v1_queue.pop_back();
    }
    s4d_.v1_last_scene.clear();
    s4d_.v1_last_ts_sec = 0.0;
    s4d_.v1_has_last_ts = false;
}

Status BEVDet::PrepareSparse4DInputs(const camParams& param,
                                     const Eigen::Quaternion<float>& ego_rot_norm,
                                     cudaStream_t stream, int staging_slot,
                                     bool& out_was_reset) {
    out_was_reset = false;
    if (!use_sparse4d || !s4d_.bank) return Status::Ok();
    TRT_NVTX_SCOPE_COLOR("BEVDet::PrepareSparse4DInputs", 0xFF00ACC1u);

    const int slot = staging_slot & 1;
    if (staging_done_ev_[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(staging_done_ev_[slot]));
    }

    Eigen::Quaternion<float> l2e_rot = param.lidar2ego_rot;
    if (!ValidateAndNormalizeQuat(l2e_rot, l2e_rot)) l2e_rot = Eigen::Quaternion<float>::Identity();
    const Eigen::Vector3f l2e_trans = IsFiniteVec3f(param.lidar2ego_trans.translation())
                                          ? param.lidar2ego_trans.translation()
                                          : Eigen::Vector3f::Zero();

    Eigen::Matrix4d T_l2e_d = Eigen::Matrix4d::Identity();
    T_l2e_d.block<3, 3>(0, 0) = l2e_rot.cast<double>().matrix();
    T_l2e_d.block<3, 1>(0, 3) = l2e_trans.cast<double>();

    Eigen::Matrix4d T_e2g_d = Eigen::Matrix4d::Identity();
    T_e2g_d.block<3, 3>(0, 0) = ego_rot_norm.cast<double>().matrix();
    T_e2g_d.block<3, 1>(0, 3) = param.ego2global_trans.translation().cast<double>();
    const Eigen::Matrix4d T_l2g_d = T_e2g_d * T_l2e_d;

    const double timestamp_sec = (param.timestamp > 0ULL) ? (static_cast<double>(param.timestamp) * 1e-6) : 0.0;
    auto temp_in = s4d_.bank->PrepareFrame(param.scene_token, timestamp_sec, T_l2g_d);
    out_was_reset = temp_in.was_reset;

    float effective_time_interval = temp_in.time_interval;
    if (s4d_.v1_engine_queue_len > 0) {
        bool v1_reset = false;
        if (!s4d_.v1_queue.empty()) {
            const bool scene_changed =
                (!param.scene_token.empty() && !s4d_.v1_last_scene.empty() && param.scene_token != s4d_.v1_last_scene);
            if (scene_changed) {
                v1_reset = true;
            } else if (s4d_.v1_has_last_ts && timestamp_sec > 0.0 && s4d_.v1_last_ts_sec > 0.0) {
                const double raw_dt = timestamp_sec - s4d_.v1_last_ts_sec;
                if (raw_dt < -1e-6 || std::fabs(raw_dt) > static_cast<double>(s4d_.cfg.max_time_interval) + 1e-6) {
                    v1_reset = true;
                }
            }
        }
        if (v1_reset) {
            while (!s4d_.v1_queue.empty()) {
                s4d_.v1_pool.push_back(std::move(s4d_.v1_queue.back()));
                s4d_.v1_queue.pop_back();
            }
            out_was_reset = true;
        }
        if (!s4d_.v1_queue.empty() && timestamp_sec > 0.0 && s4d_.v1_queue.front().timestamp_sec > 0.0) {
            const double dt0 = timestamp_sec - s4d_.v1_queue.front().timestamp_sec;
            effective_time_interval = (std::fabs(dt0) > 1e-6) ? static_cast<float>(dt0)
                                                              : s4d_.cfg.default_time_interval;
        } else {
            effective_time_interval = s4d_.cfg.default_time_interval;
        }
        s4d_.v1_cur_l2g = T_l2g_d;
        s4d_.v1_cur_ts_sec = timestamp_sec;
        s4d_.v1_cur_scene = param.scene_token;
    }

    auto upload_float_tensor = [&](const char* name, const float* src, size_t count,
                                   trt_bev_occ::CudaPinnedBuffer& pinned) -> Status {
        if (!buffer_map.count(name) || !src) return Status::Ok();
        const int idx = buffer_map[name];
        CopyFloatToPinnedBuf(src, pinned.data(), trt_engine->getTensorDataType(name), count);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), pinned.data(), trt_buffers_[idx].size(),
            cudaMemcpyHostToDevice, stream));
        return Status::Ok();
    };

    std::vector<float> cur_l2i_buf(static_cast<size_t>(N_img) * 16, 0.0f);
    if (buffer_map.count("lidar2img")) {
        Eigen::Matrix4f P_aug = Eigen::Matrix4f::Identity();
        P_aug(0, 0) = resize_radio;
        P_aug(0, 2) = -static_cast<float>(crop_w);
        P_aug(1, 1) = resize_radio;
        P_aug(1, 2) = -static_cast<float>(crop_h);

        const Eigen::Matrix4f T_l2e_f = T_l2e_d.cast<float>();
        const bool use_frame_cams =
            (static_cast<int>(param.cams_intrin.size()) == N_img &&
             static_cast<int>(param.cams2ego_rot.size()) == N_img &&
             static_cast<int>(param.cams2ego_trans.size()) == N_img);
        for (int c = 0; c < N_img; ++c) {
            Eigen::Matrix4f K4 = Eigen::Matrix4f::Identity();
            K4.block<3, 3>(0, 0) = use_frame_cams ? param.cams_intrin[c] : cams_intrin[c];
            Eigen::Quaternion<float> c2e_q = use_frame_cams ? param.cams2ego_rot[c] : cams2ego_rot[c];
            if (!ValidateAndNormalizeQuat(c2e_q, c2e_q)) c2e_q = cams2ego_rot[c];
            const Eigen::Vector3f c2e_t = use_frame_cams ? param.cams2ego_trans[c].translation()
                                                         : cams2ego_trans[c].translation();
            Eigen::Matrix4f T_c2e = Eigen::Matrix4f::Identity();
            T_c2e.block<3, 3>(0, 0) = c2e_q.matrix();
            T_c2e.block<3, 1>(0, 3) = c2e_t;
            const Eigen::Matrix4f L2I = P_aug * K4 * T_c2e.inverse() * T_l2e_f;
            float* dst = cur_l2i_buf.data() + static_cast<size_t>(c) * 16;
            for (int r = 0; r < 4; ++r)
                for (int k = 0; k < 4; ++k)
                    dst[r * 4 + k] = L2I(r, k);
        }
        s4d_.v1_cur_l2i = cur_l2i_buf;
        TRT_RETURN_IF_ERROR(upload_float_tensor("lidar2img", cur_l2i_buf.data(), cur_l2i_buf.size(),
                                                s4d_.lidar2img_pinned[slot]));
    }

    if (buffer_map.count("image_wh")) {
        std::vector<float> wh_buf(static_cast<size_t>(N_img) * 2);
        for (int c = 0; c < N_img; ++c) {
            wh_buf[c * 2 + 0] = static_cast<float>(input_img_w);
            wh_buf[c * 2 + 1] = static_cast<float>(input_img_h);
        }
        TRT_RETURN_IF_ERROR(upload_float_tensor("image_wh", wh_buf.data(), wh_buf.size(),
                                                s4d_.image_wh_pinned[slot]));
    }

    TRT_RETURN_IF_ERROR(upload_float_tensor("time_interval", &effective_time_interval, 1,
                                            s4d_.time_interval_pinned[slot]));

    // Populate Sparse4D v1 H=4 historical feature queue inputs (right-aligned oldest -> newest)
    if (s4d_.v1_engine_queue_len > 0) {
        const int Q_len = s4d_.v1_engine_queue_len;
        const int n_hist = std::min<int>(static_cast<int>(s4d_.v1_queue.size()), s4d_.v1_active_queue_cap);
        std::vector<float> hl2i_buf(static_cast<size_t>(Q_len) * N_img * 16, 0.0f);
        std::vector<float> hT_buf(static_cast<size_t>(Q_len) * 16, 0.0f);
        std::vector<float> hdt_buf(static_cast<size_t>(Q_len), s4d_.cfg.default_time_interval);
        std::vector<int32_t> hmask_buf(static_cast<size_t>(Q_len), 0);

        auto* hist_feat_base = static_cast<char*>(trt_buffers_[buffer_map["hist_feats"]].data());
        for (int s = 0; s < Q_len; ++s) {
            const int k = s - (Q_len - n_hist);
            float* dst_l2i = hl2i_buf.data() + static_cast<size_t>(s) * N_img * 16;
            float* dst_T = hT_buf.data() + static_cast<size_t>(s) * 16;
            if (k < 0) {
                hmask_buf[s] = 0;
                std::memcpy(dst_l2i, cur_l2i_buf.data(), cur_l2i_buf.size() * sizeof(float));
                dst_T[0] = 1.f; dst_T[5] = 1.f; dst_T[10] = 1.f; dst_T[15] = 1.f;
            } else {
                const auto& entry = s4d_.v1_queue[static_cast<size_t>(n_hist - 1 - k)];
                hmask_buf[s] = 1;
                const double dt_s = (timestamp_sec > 0.0 && entry.timestamp_sec > 0.0)
                                        ? std::max(0.0, timestamp_sec - entry.timestamp_sec)
                                        : static_cast<double>(s4d_.cfg.default_time_interval) * (n_hist - k);
                hdt_buf[s] = static_cast<float>(dt_s);
                const float* src_l2i = (entry.lidar2img.size() == cur_l2i_buf.size())
                                           ? entry.lidar2img.data() : cur_l2i_buf.data();
                std::memcpy(dst_l2i, src_l2i, cur_l2i_buf.size() * sizeof(float));
                const Eigen::Matrix4f T_cur2temp = (entry.lidar2global.inverse() * T_l2g_d).cast<float>();
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        dst_T[r * 4 + c] = T_cur2temp(r, c);
                TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                    hist_feat_base + static_cast<size_t>(s) * s4d_.v1_feat_bytes,
                    entry.feat_dev.data(), s4d_.v1_feat_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
        TRT_RETURN_IF_ERROR(upload_float_tensor("hist_lidar2img", hl2i_buf.data(), hl2i_buf.size(),
                                                s4d_.v1_hl2i_pinned[slot]));
        TRT_RETURN_IF_ERROR(upload_float_tensor("hist_T_cur2temp", hT_buf.data(), hT_buf.size(),
                                                s4d_.v1_hT_pinned[slot]));
        TRT_RETURN_IF_ERROR(upload_float_tensor("hist_time_intervals", hdt_buf.data(), hdt_buf.size(),
                                                s4d_.v1_hdt_pinned[slot]));
        if (buffer_map.count("hist_valid_mask")) {
            const int idx = buffer_map["hist_valid_mask"];
            const size_t bytes = hmask_buf.size() * sizeof(int32_t);
            std::memcpy(s4d_.v1_hmask_pinned[slot].data(), hmask_buf.data(), bytes);
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                trt_buffers_[idx].data(), s4d_.v1_hmask_pinned[slot].data(),
                std::min(trt_buffers_[idx].size(), bytes), cudaMemcpyHostToDevice, stream));
        }
    }

    if (buffer_map.count("mask")) {
        const int idx = buffer_map["mask"];
        *s4d_.mask_pinned[slot].as<int32_t>() = temp_in.mask;
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_.mask_pinned[slot].data(),
            std::min(trt_buffers_[idx].size(), sizeof(int32_t)), cudaMemcpyHostToDevice, stream));
    }
    TRT_RETURN_IF_ERROR(upload_float_tensor(
        "temp_instance_feature", temp_in.temp_instance_feature,
        static_cast<size_t>(s4d_.cfg.num_temp_instances) * s4d_.cfg.embed_dims,
        s4d_.temp_feat_pinned[slot]));
    TRT_RETURN_IF_ERROR(upload_float_tensor(
        "temp_anchor", temp_in.temp_anchor,
        static_cast<size_t>(s4d_.cfg.num_temp_instances) * s4d_.cfg.anchor_dims,
        s4d_.temp_anchor_pinned[slot]));
    if (buffer_map.count("track_id") && temp_in.track_ids) {
        const int idx = buffer_map["track_id"];
        const size_t bytes = static_cast<size_t>(s4d_.cfg.num_anchor) * sizeof(int32_t);
        std::memcpy(s4d_.track_id_pinned[slot].data(), temp_in.track_ids, bytes);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_.track_id_pinned[slot].data(),
            std::min(trt_buffers_[idx].size(), bytes), cudaMemcpyHostToDevice, stream));
    }

    if (staging_done_ev_[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(staging_done_ev_[slot], stream));
    }
    return Status::Ok();
}

Status BEVDet::DecodeSparse4DOutputs(const camParams& param, cudaStream_t stream,
                                     std::vector<Box>& out_boxes) {
    if (!use_sparse4d || !s4d_.bank) return Status::Ok();
    TRT_NVTX_SCOPE_COLOR("BEVDet::DecodeSparse4DOutputs", 0xFFFB8C00u);

    auto download_if_present = [&](const char* name, trt_bev_occ::CudaPinnedBuffer& dst) -> Status {
        if (!buffer_map.count(name)) return Status::Ok();
        const int idx = buffer_map[name];
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            dst.data(), trt_buffers_[idx].data(), trt_buffers_[idx].size(),
            cudaMemcpyDeviceToHost, stream));
        return Status::Ok();
    };

    const bool has_feat = buffer_map.count("pred_instance_feature") > 0;
    const bool has_qual = buffer_map.count("pred_quality_score") > 0;
    const bool has_tid = buffer_map.count("pred_track_id") > 0;

    TRT_RETURN_IF_ERROR(download_if_present("pred_instance_feature", s4d_.pred_feat_pinned));
    TRT_RETURN_IF_ERROR(download_if_present("pred_anchor", s4d_.pred_anchor_pinned));
    TRT_RETURN_IF_ERROR(download_if_present("pred_class_score", s4d_.pred_cls_pinned));
    TRT_RETURN_IF_ERROR(download_if_present("pred_quality_score", s4d_.pred_quality_pinned));
    TRT_RETURN_IF_ERROR(download_if_present("pred_track_id", s4d_.pred_track_id_pinned));

    // Sparse4D v1 H=4: asynchronously cache current frame's flattened FP16 FPN features into GPU ring buffer
    if (s4d_.v1_active_queue_cap > 0 && buffer_map.count("curr_mc_ms_feat")) {
        Sparse4DRuntimeState::V1HistEntry next_entry;
        if (static_cast<int>(s4d_.v1_queue.size()) >= s4d_.v1_active_queue_cap) {
            next_entry = std::move(s4d_.v1_queue.back());
            s4d_.v1_queue.pop_back();
        } else if (!s4d_.v1_pool.empty()) {
            next_entry = std::move(s4d_.v1_pool.back());
            s4d_.v1_pool.pop_back();
        } else {
            TRT_RETURN_IF_ERROR(next_entry.feat_dev.Reserve(s4d_.v1_feat_bytes, true));
        }
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            next_entry.feat_dev.data(), trt_buffers_[buffer_map["curr_mc_ms_feat"]].data(),
            s4d_.v1_feat_bytes, cudaMemcpyDeviceToDevice, stream));
        next_entry.lidar2img = s4d_.v1_cur_l2i;
        next_entry.lidar2global = s4d_.v1_cur_l2g;
        next_entry.timestamp_sec = s4d_.v1_cur_ts_sec;
        s4d_.v1_queue.push_front(std::move(next_entry));
        s4d_.v1_last_scene = s4d_.v1_cur_scene;
        if (s4d_.v1_cur_ts_sec > 0.0) {
            s4d_.v1_last_ts_sec = s4d_.v1_cur_ts_sec;
            s4d_.v1_has_last_ts = true;
        }
    }

    TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_sync_, stream));
    TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(ev_sync_));

    const int Q = s4d_.cfg.num_anchor;
    const float* feat_f32 = has_feat
        ? ConvertPinnedBufToFloat(s4d_.pred_feat_pinned.data(),
                                  trt_engine->getTensorDataType("pred_instance_feature"),
                                  static_cast<size_t>(Q) * s4d_.cfg.embed_dims, s4d_.fp32_feat_tmp)
        : nullptr;
    const float* anchor_f32 = ConvertPinnedBufToFloat(
        s4d_.pred_anchor_pinned.data(), trt_engine->getTensorDataType("pred_anchor"),
        static_cast<size_t>(Q) * s4d_.cfg.anchor_dims, s4d_.fp32_anchor_tmp);
    const float* cls_f32 = ConvertPinnedBufToFloat(
        s4d_.pred_cls_pinned.data(), trt_engine->getTensorDataType("pred_class_score"),
        static_cast<size_t>(Q) * s4d_.cfg.num_classes, s4d_.fp32_cls_tmp);
    const float* qual_f32 = has_qual
        ? ConvertPinnedBufToFloat(s4d_.pred_quality_pinned.data(),
                                  trt_engine->getTensorDataType("pred_quality_score"),
                                  static_cast<size_t>(Q) * 2, s4d_.fp32_quality_tmp)
        : nullptr;
    const int32_t* tid_i32 = has_tid ? s4d_.pred_track_id_pinned.as<int32_t>() : nullptr;

    return s4d_.bank->UpdateAndDecode(
        feat_f32, anchor_f32, cls_f32, qual_f32, tid_i32,
        param.lidar2ego_rot, param.lidar2ego_trans, out_boxes);
}
