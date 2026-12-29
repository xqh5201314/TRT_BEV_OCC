#include "bevdet.h"
#include "nvtx_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using trt_bev_occ::ScopedCudaDevice;
using trt_bev_occ::Status;
using trt_bev_occ::detail::IsFiniteMatrix3f;
using trt_bev_occ::detail::IsFiniteVec3f;
using trt_bev_occ::detail::ValidateAndNormalizeQuat;

Status ComputeLSSGeometry(
    const LSSGeometryConfig& cfg,
    const std::vector<Eigen::Matrix3f>& cams_intrin,
    const std::vector<Eigen::Quaternion<float>>& cams2ego_rot,
    const std::vector<Eigen::Translation3f>& cams2ego_trans,
    LSSGeometryResult& out) {
    TRT_NVTX_SCOPE("ComputeLSSGeometry");
    if (std::fabs(cfg.post_rot.determinant()) <= 1e-8f) {
        return Status::InvalidArgument("Singular post_rot matrix in view transformer");
    }
    if (static_cast<int>(cams_intrin.size()) < cfg.n_img ||
        static_cast<int>(cams2ego_rot.size()) < cfg.n_img ||
        static_cast<int>(cams2ego_trans.size()) < cfg.n_img) {
        return Status::InvalidArgument("Insufficient camera calibrations for LSS geometry");
    }

    const int num_points = cfg.n_img * cfg.depth_num * cfg.feat_h * cfg.feat_w;
    std::vector<Eigen::Vector3f> frustum(num_points);
    const Eigen::Matrix3f inv_post = cfg.post_rot.inverse();

    for (int i = 0; i < cfg.n_img; ++i) {
        if (!IsFiniteMatrix3f(cams_intrin[i]) || std::fabs(cams_intrin[i].determinant()) <= 1e-6f) {
            return Status::InvalidArgument(
                "Singular or non-finite camera intrinsic matrix for cam " + std::to_string(i));
        }
        const Eigen::Matrix3f inv_intrin = cams_intrin[i].inverse();
        for (int d = 0; d < cfg.depth_num; ++d) {
            const float depth_val = cfg.use_sid
                ? std::exp(std::log(cfg.depth_start) +
                           static_cast<float>(d) / static_cast<float>(cfg.depth_num - 1) *
                           std::log((cfg.depth_end - 1.0f) / cfg.depth_start))
                : (static_cast<float>(d) * cfg.depth_step + cfg.depth_start);
            for (int h = 0; h < cfg.feat_h; ++h) {
                const float py = static_cast<float>(h) * (cfg.input_h - 1) / (cfg.feat_h - 1);
                for (int w = 0; w < cfg.feat_w; ++w) {
                    const int off = ((i * cfg.depth_num + d) * cfg.feat_h + h) * cfg.feat_w + w;
                    Eigen::Vector3f pt(static_cast<float>(w) * (cfg.input_w - 1) / (cfg.feat_w - 1), py, depth_val);
                    pt -= cfg.post_trans.translation();
                    pt = inv_post * pt;
                    pt.x() *= pt.z();
                    pt.y() *= pt.z();
                    pt = cams2ego_rot[i] * (inv_intrin * pt) + cams2ego_trans[i].translation();
                    pt -= Eigen::Vector3f(cfg.x_start, cfg.y_start, cfg.z_start);
                    pt.x() = static_cast<float>(static_cast<int>(pt.x() / cfg.x_step));
                    pt.y() = static_cast<float>(static_cast<int>(pt.y() / cfg.y_step));
                    pt.z() = static_cast<float>(static_cast<int>(pt.z() / cfg.z_step));
                    frustum[off] = pt;
                }
            }
        }
    }

    std::vector<int> kept;
    kept.reserve(num_points);
    for (int i = 0; i < num_points; ++i) {
        const int gx = static_cast<int>(frustum[i].x());
        const int gy = static_cast<int>(frustum[i].y());
        const int gz = static_cast<int>(frustum[i].z());
        if (gx >= 0 && gx < cfg.xgrid_num && gy >= 0 && gy < cfg.ygrid_num && gz >= 0 && gz < cfg.zgrid_num) {
            kept.push_back(i);
        }
    }

    const int valid_n = static_cast<int>(kept.size());
    std::vector<int> raw_bev(valid_n);
    std::vector<int> order(valid_n);
    for (int i = 0; i < valid_n; ++i) {
        const Eigen::Vector3f& p = frustum[kept[i]];
        raw_bev[i] = static_cast<int>(p.z()) * cfg.xgrid_num * cfg.ygrid_num +
                     static_cast<int>(p.y()) * cfg.xgrid_num + static_cast<int>(p.x());
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return (raw_bev[a] != raw_bev[b]) ? (raw_bev[a] < raw_bev[b]) : (a < b);
    });

    out.ranks_bev.resize(valid_n);
    out.ranks_depth.resize(valid_n);
    out.ranks_feat.resize(valid_n);
    const int hw = cfg.feat_h * cfg.feat_w;
    const int dhw = cfg.depth_num * hw;
    for (int i = 0; i < valid_n; ++i) {
        const int oi = order[i];
        const int orig_idx = kept[oi];
        out.ranks_bev[i] = raw_bev[oi];
        out.ranks_depth[i] = orig_idx;
        out.ranks_feat[i] = (orig_idx / dhw) * hw + (orig_idx % hw);
    }

    out.interval_starts.clear();
    out.interval_lengths.clear();
    if (valid_n > 0) {
        out.interval_starts.push_back(0);
        int len = 1;
        for (int i = 1; i < valid_n; ++i) {
            if (out.ranks_bev[i] != out.ranks_bev[i - 1]) {
                out.interval_starts.push_back(i);
                out.interval_lengths.push_back(len);
                len = 1;
            } else {
                len++;
            }
        }
        out.interval_lengths.push_back(len);
    }
    return Status::Ok();
}

void FillCamParamsMatrix(
    int n_img, int cam_params_size,
    const Eigen::Matrix3f& post_rot,
    const Eigen::Translation3f& post_trans,
    const std::vector<Eigen::Matrix3f>& cams_intrin,
    const std::vector<Eigen::Quaternion<float>>& cams2ego_rot,
    const std::vector<Eigen::Translation3f>& cams2ego_trans,
    float* dst) {
    if (!dst || cam_params_size < 27) return;
    for (int i = 0; i < n_img; ++i) {
        float* row = dst + i * cam_params_size;
        row[0] = cams_intrin[i](0, 0);
        row[1] = cams_intrin[i](1, 1);
        row[2] = cams_intrin[i](0, 2);
        row[3] = cams_intrin[i](1, 2);
        row[4] = post_rot(0, 0);
        row[5] = post_rot(0, 1);
        row[6] = post_trans.translation()(0);
        row[7] = post_rot(1, 0);
        row[8] = post_rot(1, 1);
        row[9] = post_trans.translation()(1);
        row[10] = 1.f; row[11] = 0.f; row[12] = 0.f; row[13] = 1.f; row[14] = 1.f;
        const Eigen::Matrix3f R = cams2ego_rot[i].matrix();
        const Eigen::Vector3f T = cams2ego_trans[i].translation();
        row[15] = R(0, 0); row[16] = R(0, 1); row[17] = R(0, 2); row[18] = T(0);
        row[19] = R(1, 0); row[20] = R(1, 1); row[21] = R(1, 2); row[22] = T(1);
        row[23] = R(2, 0); row[24] = R(2, 1); row[25] = R(2, 2); row[26] = T(2);
    }
}

LSSGeometryConfig BEVDet::BuildLSSConfig() const {
    LSSGeometryConfig cfg;
    cfg.n_img = N_img;
    cfg.input_h = input_img_h;
    cfg.input_w = input_img_w;
    cfg.feat_h = feat_h;
    cfg.feat_w = feat_w;
    cfg.depth_start = depth_start;
    cfg.depth_end = depth_end;
    cfg.depth_step = depth_step;
    cfg.depth_num = depth_num;
    cfg.use_sid = use_sid;
    cfg.x_start = x_start;
    cfg.x_step = x_step;
    cfg.y_start = y_start;
    cfg.y_step = y_step;
    cfg.z_start = z_start;
    cfg.z_step = z_step;
    cfg.xgrid_num = xgrid_num;
    cfg.ygrid_num = ygrid_num;
    cfg.zgrid_num = zgrid_num;
    cfg.post_rot = post_rot;
    cfg.post_trans = post_trans;
    return cfg;
}

Status BEVDet::ComputeViewTransformer(
    const std::vector<Eigen::Matrix3f>& in_intrin,
    const std::vector<Eigen::Quaternion<float>>& in_rot,
    const std::vector<Eigen::Translation3f>& in_trans,
    LSSGeometryResult& out) const {
    return ComputeLSSGeometry(BuildLSSConfig(), in_intrin, in_rot, in_trans, out);
}

void BEVDet::InitCamParams(const std::vector<Eigen::Quaternion<float>>& curr_cams2ego_rot,
                           const std::vector<Eigen::Translation3f>& curr_cams2ego_trans,
                           const std::vector<Eigen::Matrix3f>& curr_cams_intrin) {
    FillCamParamsMatrix(N_img, cam_params_size, post_rot, post_trans,
                        curr_cams_intrin, curr_cams2ego_rot, curr_cams2ego_trans,
                        cam_params_pinned_.as<float>());
}

void BEVDet::ComputeCurr2AdjTransformHost(const Eigen::Quaternion<float>& curr_ego2global_rot,
                                          const Eigen::Quaternion<float>& adj_ego2global_rot,
                                          const Eigen::Translation3f& curr_ego2global_trans,
                                          const Eigen::Translation3f& adj_ego2global_trans,
                                          float* transform_host) const {
    Eigen::Matrix4f curr_e2g = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f adj_e2g = Eigen::Matrix4f::Identity();
    curr_e2g.block<3, 3>(0, 0) = curr_ego2global_rot.matrix();
    curr_e2g.block<3, 1>(0, 3) = curr_ego2global_trans.vector();
    adj_e2g.block<3, 3>(0, 0) = adj_ego2global_rot.matrix();
    adj_e2g.block<3, 1>(0, 3) = adj_ego2global_trans.vector();

    Eigen::Matrix4f currEgo2adjEgo = adj_e2g.inverse() * curr_e2g;
    Eigen::Matrix3f currEgo2adjEgo_2d = Eigen::Matrix3f::Identity();
    currEgo2adjEgo_2d.block<2, 2>(0, 0) = currEgo2adjEgo.block<2, 2>(0, 0);
    currEgo2adjEgo_2d(0, 2) = currEgo2adjEgo(0, 3);
    currEgo2adjEgo_2d(1, 2) = currEgo2adjEgo(1, 3);

    Eigen::Matrix3f gridbev2egobev = Eigen::Matrix3f::Identity();
    gridbev2egobev(0, 0) = x_step;
    gridbev2egobev(1, 1) = y_step;
    gridbev2egobev(0, 2) = x_start;
    gridbev2egobev(1, 2) = y_start;

    Eigen::Matrix3f row_major = (gridbev2egobev.inverse() * currEgo2adjEgo_2d * gridbev2egobev).transpose();
    std::memcpy(transform_host, row_major.data(), static_cast<size_t>(transform_size) * sizeof(float));
}

Status BEVDet::GetAdjBEVFeature(const std::string& curr_scene_token,
                                const Eigen::Quaternion<float>& ego2global_rot,
                                const Eigen::Translation3f& ego2global_trans,
                                cudaStream_t stream, int staging_slot) {
    if (!adj_frame_ptr || !buffer_map.count("adj_feats") ||
        !buffer_map.count("transforms") || !buffer_map.count("flag")) {
        return Status::Ok();
    }
    TRT_NVTX_SCOPE_COLOR("BEVDet::GetAdjBEVFeature", 0xFFEA4335u);

    const int slot = staging_slot & 1;
    if (staging_done_ev_[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(staging_done_ev_[slot]));
    }

    int32_t flag = 1;
    if (!adj_frame_ptr->isInit() || adj_frame_ptr->lastScenesToken() != curr_scene_token) {
        adj_frame_ptr->reset();
        flag = 0;
    }

    float* tf_host = transforms_pinned_[slot].as<float>();
    const int adj_idx = buffer_map["adj_feats"];
    const size_t buf_size = trt_buffers_[adj_idx].size() / static_cast<size_t>(adj_num);

    for (int i = 0; i < adj_num; ++i) {
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            static_cast<char*>(trt_buffers_[adj_idx].data()) + static_cast<size_t>(i) * buf_size,
            adj_frame_ptr->getFrameBuffer(i), buf_size, cudaMemcpyDeviceToDevice, stream));
        float* row = tf_host + i * transform_size;
        if (flag == 0) {
            row[0] = 1.f; row[1] = 0.f; row[2] = 0.f;
            row[3] = 0.f; row[4] = 1.f; row[5] = 0.f;
        } else {
            Eigen::Quaternion<float> adj_rot;
            Eigen::Translation3f adj_trans;
            adj_frame_ptr->getEgo2Global(i, adj_rot, adj_trans);
            ComputeCurr2AdjTransformHost(ego2global_rot, adj_rot, ego2global_trans, adj_trans, row);
        }
    }

    TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
        trt_buffers_[buffer_map["transforms"]].data(), tf_host,
        static_cast<size_t>(adj_num * transform_size) * sizeof(float),
        cudaMemcpyHostToDevice, stream));

    *flag_pinned_[slot].as<int32_t>() = flag;
    const int fl_idx = buffer_map["flag"];
    TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
        trt_buffers_[fl_idx].data(), flag_pinned_[slot].data(),
        std::min(trt_buffers_[fl_idx].size(), sizeof(int32_t)),
        cudaMemcpyHostToDevice, stream));

    if (staging_done_ev_[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(staging_done_ev_[slot], stream));
    }
    return Status::Ok();
}

Status BEVDet::GetStereoInputs(const std::string& curr_scene_token,
                               const Eigen::Quaternion<float>& ego2global_rot,
                               const Eigen::Translation3f& ego2global_trans,
                               cudaStream_t stream, int staging_slot) {
    if (!stereo_frame_ptr) return Status::Ok();
    TRT_NVTX_SCOPE_COLOR("BEVDet::GetStereoInputs", 0xFF9C27B0u);

    const int slot = staging_slot & 1;
    const int prev_idx = buffer_map.count("prev_stereo_feat") ? buffer_map["prev_stereo_feat"]
                       : (buffer_map.count("adj_stereo_feat") ? buffer_map["adj_stereo_feat"] : -1);
    const int trans_idx = buffer_map.count("curr2adjsensor") ? buffer_map["curr2adjsensor"]
                        : (buffer_map.count("stereo_trans") ? buffer_map["stereo_trans"] : -1);

    const bool valid_prev = stereo_frame_ptr->isInit() && (stereo_frame_ptr->lastScenesToken() == curr_scene_token);
    if (!valid_prev) stereo_frame_ptr->reset();

    if (prev_idx >= 0) {
        if (valid_prev) {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                trt_buffers_[prev_idx].data(), stereo_frame_ptr->getFrameBuffer(0),
                trt_buffers_[prev_idx].size(), cudaMemcpyDeviceToDevice, stream));
        } else {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemsetAsync(
                trt_buffers_[prev_idx].data(), 0, trt_buffers_[prev_idx].size(), stream));
        }
    }

    if (trans_idx >= 0 && stereo_trans_pinned_[slot].data()) {
        if (staging_done_ev_[slot] && !use_adj) {
            TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(staging_done_ev_[slot]));
        }
        float* mats = stereo_trans_pinned_[slot].as<float>();
        Eigen::Matrix4f currEgo2adjEgo = Eigen::Matrix4f::Identity();
        if (valid_prev) {
            Eigen::Quaternion<float> adj_rot;
            Eigen::Translation3f adj_trans;
            stereo_frame_ptr->getEgo2Global(0, adj_rot, adj_trans);
            Eigen::Matrix4f curr_e2g = Eigen::Matrix4f::Identity();
            Eigen::Matrix4f adj_e2g = Eigen::Matrix4f::Identity();
            curr_e2g.block<3, 3>(0, 0) = ego2global_rot.matrix();
            curr_e2g.block<3, 1>(0, 3) = ego2global_trans.vector();
            adj_e2g.block<3, 3>(0, 0) = adj_rot.matrix();
            adj_e2g.block<3, 1>(0, 3) = adj_trans.vector();
            currEgo2adjEgo = adj_e2g.inverse() * curr_e2g;
        }
        for (int c = 0; c < N_img; ++c) {
            Eigen::Matrix4f cam2ego = Eigen::Matrix4f::Identity();
            cam2ego.block<3, 3>(0, 0) = cams2ego_rot[c].matrix();
            cam2ego.block<3, 1>(0, 3) = cams2ego_trans[c].vector();
            const Eigen::Matrix4f c2a = cam2ego.inverse() * currEgo2adjEgo * cam2ego;
            for (int r = 0; r < 4; ++r)
                for (int k = 0; k < 4; ++k)
                    mats[c * 16 + r * 4 + k] = c2a(r, k);
        }
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[trans_idx].data(), mats,
            std::min(trt_buffers_[trans_idx].size(), stereo_trans_pinned_[slot].size()),
            cudaMemcpyHostToDevice, stream));
        if (staging_done_ev_[slot]) {
            TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(staging_done_ev_[slot], stream));
        }
    }
    return Status::Ok();
}

Status BEVDet::UpdateSceneCalibration(const camParams& param) {
    if (param.cams_intrin.empty() && param.cams2ego_rot.empty() && param.cams2ego_trans.empty()) {
        return Status::Ok();
    }
    if (static_cast<int>(param.cams_intrin.size()) != N_img ||
        static_cast<int>(param.cams2ego_rot.size()) != N_img ||
        static_cast<int>(param.cams2ego_trans.size()) != N_img) {
        return Status::InvalidArgument(
            "Calibration count mismatch: expected " + std::to_string(N_img) + " cameras");
    }

    std::vector<Eigen::Quaternion<float>> norm_rots(N_img);
    for (int i = 0; i < N_img; ++i) {
        if (!IsFiniteMatrix3f(param.cams_intrin[i]) ||
            std::fabs(param.cams_intrin[i].determinant()) <= 1e-6f ||
            !ValidateAndNormalizeQuat(param.cams2ego_rot[i], norm_rots[i]) ||
            !IsFiniteVec3f(param.cams2ego_trans[i].translation())) {
            return Status::InvalidArgument(
                "Invalid or non-finite camera calibration for cam " + std::to_string(i));
        }
    }

    bool changed = !calib_initialized_;
    for (int i = 0; !changed && i < N_img; ++i) {
        if ((cams_intrin[i] - param.cams_intrin[i]).cwiseAbs().maxCoeff() > 1e-4f ||
            (cams2ego_rot[i].matrix() - norm_rots[i].matrix()).cwiseAbs().maxCoeff() > 1e-4f ||
            (cams2ego_trans[i].translation() - param.cams2ego_trans[i].translation()).cwiseAbs().maxCoeff() > 1e-4f) {
            changed = true;
        }
    }
    if (!changed) return Status::Ok();

    if (use_sparse4d) {
        cams_intrin = param.cams_intrin;
        cams2ego_rot = std::move(norm_rots);
        cams2ego_trans = param.cams2ego_trans;
        calib_initialized_ = true;
        return Status::Ok();
    }

    TRT_NVTX_SCOPE("BEVDet::UpdateSceneCalibration");
    LSSGeometryResult geom;
    TRT_RETURN_IF_ERROR(ComputeViewTransformer(param.cams_intrin, norm_rots, param.cams2ego_trans, geom));

    const int new_valid_feat = static_cast<int>(geom.ranks_bev.size());
    const int new_unique_bev = static_cast<int>(geom.interval_lengths.size());
    auto check_1d_profile = [&](const std::string& name, int64_t len) -> Status {
        if (!buffer_map.count(name) || trt_engine->getNbOptimizationProfiles() <= 0) return Status::Ok();
        nvinfer1::Dims dmin = trt_engine->getProfileShape(name.c_str(), 0, nvinfer1::OptProfileSelector::kMIN);
        nvinfer1::Dims dmax = trt_engine->getProfileShape(name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
        if (dmin.nbDims >= 1 && dmax.nbDims >= 1 && (len < dmin.d[0] || len > dmax.d[0])) {
            return Status::OutOfRange(
                "Calibration tensor '" + name + "' length " + std::to_string(len) +
                " outside TRT optimization profile [" + std::to_string(dmin.d[0]) + ", " +
                std::to_string(dmax.d[0]) + "]");
        }
        return Status::Ok();
    };
    TRT_RETURN_IF_ERROR(check_1d_profile("ranks_bev", new_valid_feat));
    TRT_RETURN_IF_ERROR(check_1d_profile("ranks_depth", new_valid_feat));
    TRT_RETURN_IF_ERROR(check_1d_profile("ranks_feat", new_valid_feat));
    TRT_RETURN_IF_ERROR(check_1d_profile("interval_starts", new_unique_bev));
    TRT_RETURN_IF_ERROR(check_1d_profile("interval_lengths", new_unique_bev));

    InvalidateGraphsLocked();

    auto update_1d_int = [&](const std::string& name, const std::vector<int>& vec) -> Status {
        if (!buffer_map.count(name)) return Status::Ok();
        const int idx = buffer_map[name];
        const size_t bytes = vec.size() * sizeof(int);
        TRT_RETURN_IF_ERROR(trt_buffers_[idx].Reserve(bytes, false));
        nvinfer1::Dims d1{};
        d1.nbDims = 1;
        d1.d[0] = static_cast<int32_t>(vec.size());
        if (!trt_context->setInputShape(name.c_str(), d1)) {
            return Status::IncompatibleEngine("setInputShape failed during calibration update for '" + name + "'");
        }
        if (!trt_context->setTensorAddress(name.c_str(), trt_buffers_[idx].data())) {
            return Status::TensorRtError("setTensorAddress failed during calibration update for '" + name + "'");
        }
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(trt_buffers_[idx].data(), vec.data(), bytes,
                                                 cudaMemcpyHostToDevice, infer_stream));
        return Status::Ok();
    };

    TRT_RETURN_IF_ERROR(update_1d_int("ranks_bev", geom.ranks_bev));
    TRT_RETURN_IF_ERROR(update_1d_int("ranks_depth", geom.ranks_depth));
    TRT_RETURN_IF_ERROR(update_1d_int("ranks_feat", geom.ranks_feat));
    TRT_RETURN_IF_ERROR(update_1d_int("interval_starts", geom.interval_starts));
    TRT_RETURN_IF_ERROR(update_1d_int("interval_lengths", geom.interval_lengths));

    cams_intrin = param.cams_intrin;
    cams2ego_rot = std::move(norm_rots);
    cams2ego_trans = param.cams2ego_trans;
    valid_feat_num = new_valid_feat;
    unique_bev_num = new_unique_bev;
    calib_initialized_ = true;

    if (buffer_map.count("cam_params") || buffer_map.count("mlp_input")) {
        const int cp_idx = buffer_map.count("cam_params") ? buffer_map["cam_params"] : buffer_map["mlp_input"];
        TRT_RETURN_IF_ERROR(cam_params_pinned_.Reserve(static_cast<size_t>(N_img * cam_params_size) * sizeof(float)));
        InitCamParams(cams2ego_rot, cams2ego_trans, cams_intrin);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[cp_idx].data(), cam_params_pinned_.data(),
            std::min(trt_buffers_[cp_idx].size(), cam_params_pinned_.size()),
            cudaMemcpyHostToDevice, infer_stream));
    }

    if (adj_frame_ptr) adj_frame_ptr->reset();
    if (stereo_frame_ptr) stereo_frame_ptr->reset();
    has_last_timestamp_ = false;
    last_timestamp_us_ = 0;

    TRT_LOG_INFO("BEVDet", "Updated calibration for scene '%s' (valid_feat=%d, unique_bev=%d)",
                 param.scene_token.c_str(), valid_feat_num, unique_bev_num);
    return Status::Ok();
}

Status BEVDet::UpdateCalibration(const std::vector<trt_bev_occ::CameraCalib>& calibs) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (!init_status_.ok()) return init_status_;
    ScopedCudaDevice dev_guard(device_id_);
    TRT_RETURN_IF_ERROR(dev_guard.status());

    if (static_cast<int>(calibs.size()) != N_img) {
        return Status::InvalidArgument(
            "UpdateCalibration expects " + std::to_string(N_img) + " cameras, got " + std::to_string(calibs.size()));
    }
    camParams param;
    param.N_img = N_img;
    param.scene_token = "calib_update";
    param.cams_intrin.resize(N_img);
    param.cams2ego_rot.resize(N_img);
    param.cams2ego_trans.resize(N_img);
    for (int i = 0; i < N_img; ++i) {
        const auto& c = calibs[i];
        Eigen::Matrix3f K;
        K << c.intrin[0], c.intrin[1], c.intrin[2],
             c.intrin[3], c.intrin[4], c.intrin[5],
             c.intrin[6], c.intrin[7], c.intrin[8];
        param.cams_intrin[i] = K;
        param.cams2ego_rot[i] = Eigen::Quaternion<float>(
            c.sensor2ego_quat[0], c.sensor2ego_quat[1], c.sensor2ego_quat[2], c.sensor2ego_quat[3]);
        param.cams2ego_trans[i] = Eigen::Translation3f(
            c.sensor2ego_trans[0], c.sensor2ego_trans[1], c.sensor2ego_trans[2]);
    }
    TRT_RETURN_IF_ERROR(UpdateSceneCalibration(param));
    TRT_RETURN_IF_CUDA_ERROR(cudaStreamSynchronize(infer_stream));
    return Status::Ok();
}
