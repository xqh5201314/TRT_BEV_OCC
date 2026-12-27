#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <cuda_fp16.h>

#include "bevdet.h"
#include "nvtx_utils.h"

#include "alignbev_plugin.h"
#include "bevpoolv2_plugin.h"
#include "dfa_plugin.h"
#include "gatherbev_plugin.h"
#include "occhead_plugin.h"
#include "stereo_cost_volume_plugin.h"

using std::chrono::duration;
using std::chrono::steady_clock;
using trt_bev_occ::EngineManifest;
using trt_bev_occ::ManifestPolicy;
using trt_bev_occ::ScopedCudaDevice;
using trt_bev_occ::SdkSamplingMode;
using trt_bev_occ::Status;
using trt_bev_occ::StatusFromCuda;
using trt_bev_occ::TrtUniquePtr;

namespace {

size_t DimsVolume(const nvinfer1::Dims& d) {
    if (d.nbDims <= 0) return 0;
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] <= 0) return 0;
        v *= static_cast<size_t>(d.d[i]);
    }
    return v;
}

bool HasDynamicDim(const nvinfer1::Dims& d) {
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] < 0) return true;
    }
    return false;
}

void PrintDim(const nvinfer1::Dims& dim) {
    for (int i = 0; i < dim.nbDims; ++i) {
        printf("%lld%c", static_cast<long long>(dim.d[i]), i == dim.nbDims - 1 ? '\n' : ' ');
    }
}

bool IsFiniteMatrix3f(const Eigen::Matrix3f& m) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            if (!std::isfinite(m(r, c))) return false;
    return true;
}

bool IsFiniteVec3f(const Eigen::Vector3f& v) {
    return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

bool ValidateAndNormalizeQuat(const Eigen::Quaternion<float>& q_in, Eigen::Quaternion<float>& q_out) {
    if (!std::isfinite(q_in.w()) || !std::isfinite(q_in.x()) ||
        !std::isfinite(q_in.y()) || !std::isfinite(q_in.z())) {
        return false;
    }
    float n = q_in.norm();
    if (!(n > 1e-6f)) return false;
    q_out = Eigen::Quaternion<float>(q_in.w() / n, q_in.x() / n, q_in.y() / n, q_in.z() / n);
    return true;
}

template <typename T>
void SaveArrayTxt(const std::string& path, const T* data, size_t n) {
    if (!data || n == 0) return;
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        TRT_LOG_WARN("BEVDet", "Cannot open output txt file: %s", path.c_str());
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        out << static_cast<long long>(data[i]) << '\n';
    }
}

BEVDetRuntimeOptions OptionsFromLegacyYaml(YAML::Node& config, int device_id, bool verify_manifest) {
    BEVDetRuntimeOptions opts;
    opts.device_id = device_id;
    opts.manifest_policy = verify_manifest ? ManifestPolicy::kWarnIfMissing : ManifestPolicy::kDisabled;
    opts.has_initial_calibs = true;
    opts.is_result_save = config["is_result_save"] ? config["is_result_save"].as<bool>() : false;
    opts.debug_file_save_path = config["debug_file_save_path"]
                                    ? config["debug_file_save_path"].as<std::string>()
                                    : "c++_output/";
    return opts;
}

inline void CopyFloatToPinnedBuf(const float* src, void* dst, nvinfer1::DataType dt, size_t count) {
    if (!src || !dst || count == 0) return;
    if (dt == nvinfer1::DataType::kHALF) {
        __half* out = reinterpret_cast<__half*>(dst);
        for (size_t i = 0; i < count; ++i) {
            out[i] = __float2half_rn(src[i]);
        }
    } else {
        std::memcpy(dst, src, count * sizeof(float));
    }
}

inline const float* ConvertPinnedBufToFloat(const void* src, nvinfer1::DataType dt, size_t count,
                                            std::vector<float>& scratch) {
    if (!src || count == 0) return nullptr;
    if (dt == nvinfer1::DataType::kHALF) {
        scratch.resize(count);
        const __half* in = reinterpret_cast<const __half*>(src);
        for (size_t i = 0; i < count; ++i) {
            scratch[i] = __half2float(in[i]);
        }
        return scratch.data();
    }
    return reinterpret_cast<const float*>(src);
}

struct LayerProfiler : public nvinfer1::IProfiler {
    struct Entry {
        float total_ms = 0.0f;
        int count = 0;
    };
    std::map<std::string, Entry> records;
    std::vector<std::string> order;
    bool enabled = false;

    void reportLayerTime(const char* layerName, float ms) noexcept override {
        if (!enabled || !layerName) return;
        auto it = records.find(layerName);
        if (it == records.end()) {
            order.push_back(layerName);
            records[layerName] = Entry{ms, 1};
        } else {
            it->second.total_ms += ms;
            it->second.count += 1;
        }
    }
};

}  // namespace

BEVDet::BEVDet(const std::string &config_file, int n_img,
               std::vector<Eigen::Matrix3f> _cams_intrin,
               std::vector<Eigen::Quaternion<float>> _cams2ego_rot,
               std::vector<Eigen::Translation3f> _cams2ego_trans,
               const std::string &engine_file,
               const BEVDetRuntimeOptions &opts)
    : opts_(opts),
      device_id_(opts.device_id),
      is_result_save(opts.is_result_save),
      debug_file_save_path(opts.debug_file_save_path),
      cams_intrin(std::move(_cams_intrin)),
      cams2ego_rot(std::move(_cams2ego_rot)),
      cams2ego_trans(std::move(_cams2ego_trans)) {
    InitializeInternal(config_file, n_img, engine_file);
}

BEVDet::BEVDet(const std::string &config_file, int n_img,
               std::vector<Eigen::Matrix3f> _cams_intrin,
               std::vector<Eigen::Quaternion<float>> _cams2ego_rot,
               std::vector<Eigen::Translation3f> _cams2ego_trans,
               const std::string &engine_file,
               YAML::Node &config,
               int device_id,
               bool verify_manifest)
    : BEVDet(config_file, n_img,
             std::move(_cams_intrin), std::move(_cams2ego_rot), std::move(_cams2ego_trans),
             engine_file, OptionsFromLegacyYaml(config, device_id, verify_manifest)) {}

void BEVDet::InitializeInternal(const std::string &config_file, int n_img,
                                const std::string &engine_file) {
    TRT_NVTX_SCOPE("BEVDet::Init");

    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) {
        init_status_ = dev_guard.status();
        return;
    }

    init_status_ = InitParams(config_file);
    if (!init_status_.ok()) return;

    if (n_img != N_img) {
        init_status_ = Status::InvalidArgument(
            "Camera count mismatch: model expects " + std::to_string(N_img) +
            " cameras, got " + std::to_string(n_img));
        return;
    }

    std::vector<int> ranks_bev_vec, ranks_depth_vec, ranks_feat_vec;
    std::vector<int> interval_starts_vec, interval_lengths_vec;

    if (opts_.has_initial_calibs) {
        if (static_cast<int>(cams_intrin.size()) != N_img ||
            static_cast<int>(cams2ego_rot.size()) != N_img ||
            static_cast<int>(cams2ego_trans.size()) != N_img) {
            init_status_ = Status::InvalidArgument(
                "Initial calibration vector size mismatch: expected " + std::to_string(N_img));
            return;
        }
        for (int i = 0; i < N_img; ++i) {
            Eigen::Quaternion<float> qn;
            if (!IsFiniteMatrix3f(cams_intrin[i]) ||
                std::fabs(cams_intrin[i].determinant()) <= 1e-6f ||
                !ValidateAndNormalizeQuat(cams2ego_rot[i], qn) ||
                !IsFiniteVec3f(cams2ego_trans[i].translation())) {
                init_status_ = Status::InvalidArgument(
                    "Invalid initial camera calibration for cam " + std::to_string(i));
                return;
            }
            cams2ego_rot[i] = qn;
        }
        if (!use_sparse4d) {
            auto t0 = steady_clock::now();
            init_status_ = ComputeViewTransformer(
                cams_intrin, cams2ego_rot, cams2ego_trans,
                ranks_bev_vec, ranks_depth_vec, ranks_feat_vec,
                interval_starts_vec, interval_lengths_vec,
                valid_feat_num, unique_bev_num);
            if (!init_status_.ok()) return;
            auto t1 = steady_clock::now();
            TRT_LOG_INFO("BEVDet", "InitViewTransformer: %.3f ms (valid_feat=%d, unique_bev=%d)",
                         duration<double, std::milli>(t1 - t0).count(), valid_feat_num, unique_bev_num);
        } else {
            TRT_LOG_INFO("BEVDet", "Sparse4D mode: skipping dense LSS ViewTransformer (direct lidar2img projection)");
        }
        calib_initialized_ = true;
    } else {
        cams_intrin.assign(N_img, Eigen::Matrix3f::Identity());
        cams2ego_rot.assign(N_img, Eigen::Quaternion<float>::Identity());
        cams2ego_trans.assign(N_img, Eigen::Translation3f(0.f, 0.f, 0.f));
        calib_initialized_ = false;
    }

    init_status_ = InitEngine(engine_file);
    if (!init_status_.ok()) return;

    init_status_ = MallocDeviceMemory();
    if (!init_status_.ok()) return;

    init_status_ = BindAllTensorAddresses();
    if (!init_status_.ok()) return;

    if (use_sparse4d) {
        if (!buffer_map.count("pred_anchor") || !buffer_map.count("pred_class_score")) {
            init_status_ = Status::IncompatibleEngine(
                "Sparse4D engine missing required output tensors 'pred_anchor' / 'pred_class_score'");
            return;
        }
        nvinfer1::Dims a_dim = trt_context->getTensorShape("pred_anchor");
        nvinfer1::Dims c_dim = trt_context->getTensorShape("pred_class_score");
        if (a_dim.nbDims == 3 && a_dim.d[1] > 0 && a_dim.d[2] >= 8) {
            sparse4d_cfg_.num_anchor = static_cast<int>(a_dim.d[1]);
            sparse4d_cfg_.anchor_dims = static_cast<int>(a_dim.d[2]);
        }
        if (c_dim.nbDims == 3 && c_dim.d[2] > 0) {
            sparse4d_cfg_.num_classes = static_cast<int>(c_dim.d[2]);
        }
        if (buffer_map.count("pred_instance_feature")) {
            nvinfer1::Dims f_dim = trt_context->getTensorShape("pred_instance_feature");
            if (f_dim.nbDims == 3 && f_dim.d[2] > 0) {
                sparse4d_cfg_.embed_dims = static_cast<int>(f_dim.d[2]);
            }
        }
        if (buffer_map.count("temp_anchor")) {
            nvinfer1::Dims ta_dim = trt_context->getTensorShape("temp_anchor");
            if (ta_dim.nbDims == 3 && ta_dim.d[1] > 0) {
                sparse4d_cfg_.num_temp_instances = static_cast<int>(ta_dim.d[1]);
            }
        } else {
            sparse4d_cfg_.num_temp_instances = 0;
        }
        sparse4d_bank_ = std::make_unique<trt_bev_occ::SparseInstanceBank>(sparse4d_cfg_);
        const bool has_quality = buffer_map.count("pred_quality_score") > 0;
        const bool has_v1_hist = buffer_map.count("hist_feats") > 0 && buffer_map.count("curr_mc_ms_feat") > 0;
        s4d_v1_engine_queue_len_ = 0;
        s4d_v1_active_queue_cap_ = 0;
        s4d_v1_feat_bytes_ = 0;
        s4d_v1_queue_.clear();
        s4d_v1_pool_.clear();
        if (has_v1_hist) {
            nvinfer1::Dims hf_dim = trt_context->getTensorShape("hist_feats");
            int qlen = (hf_dim.nbDims >= 1 && hf_dim.d[0] > 0) ? static_cast<int>(hf_dim.d[0]) : 0;
            size_t curr_bytes = trt_buffers_[buffer_map["curr_mc_ms_feat"]].size();
            size_t hist_bytes = trt_buffers_[buffer_map["hist_feats"]].size();
            if (qlen <= 0 || curr_bytes == 0 || hist_bytes != curr_bytes * static_cast<size_t>(qlen)) {
                init_status_ = Status::IncompatibleEngine(
                    "Sparse4D v1 hist_feats/curr_mc_ms_feat size mismatch: hist=" +
                    std::to_string(hist_bytes) + ", curr=" + std::to_string(curr_bytes) +
                    ", qlen=" + std::to_string(qlen));
                return;
            }
            s4d_v1_engine_queue_len_ = qlen;
            s4d_v1_active_queue_cap_ = (sparse4d_cfg_.max_queue_length >= 0)
                                           ? std::min(qlen, sparse4d_cfg_.max_queue_length)
                                           : qlen;
            s4d_v1_feat_bytes_ = curr_bytes;
            s4d_v1_pool_.resize(static_cast<size_t>(s4d_v1_active_queue_cap_));
            for (int q = 0; q < s4d_v1_active_queue_cap_; ++q) {
                init_status_ = s4d_v1_pool_[q].feat_dev.Reserve(curr_bytes, true);
                if (!init_status_.ok()) return;
            }
            for (int s = 0; s < 2; ++s) {
                if (buffer_map.count("hist_lidar2img")) {
                    init_status_ = s4d_v1_hl2i_pinned_[s].Reserve(trt_buffers_[buffer_map["hist_lidar2img"]].size());
                    if (!init_status_.ok()) return;
                }
                if (buffer_map.count("hist_T_cur2temp")) {
                    init_status_ = s4d_v1_hT_pinned_[s].Reserve(trt_buffers_[buffer_map["hist_T_cur2temp"]].size());
                    if (!init_status_.ok()) return;
                }
                if (buffer_map.count("hist_time_intervals")) {
                    init_status_ = s4d_v1_hdt_pinned_[s].Reserve(trt_buffers_[buffer_map["hist_time_intervals"]].size());
                    if (!init_status_.ok()) return;
                }
                if (buffer_map.count("hist_valid_mask")) {
                    init_status_ = s4d_v1_hmask_pinned_[s].Reserve(trt_buffers_[buffer_map["hist_valid_mask"]].size());
                    if (!init_status_.ok()) return;
                }
            }
            // Zero-init hist_valid_mask on device so early graph warmup stays cleanly in H=1 mode
            if (buffer_map.count("hist_valid_mask")) {
                cudaMemset(trt_buffers_[buffer_map["hist_valid_mask"]].data(), 0,
                           trt_buffers_[buffer_map["hist_valid_mask"]].size());
            }
        }
        const char* ver_tag = has_quality ? "v3(quality)" : (has_v1_hist ? "v1(H=4 queue)" : (sparse4d_cfg_.num_temp_instances > 0 ? "v2(bank)" : "v1(H=1)"));
        TRT_LOG_INFO("BEVDet", "Sparse4D Head: %s | Q=%d, K_temp=%d, V1_Q=%d/%d (%.1f MB/f), C=%d, D=%d, cls=%d, tracking=%s",
                     ver_tag, sparse4d_cfg_.num_anchor, sparse4d_cfg_.num_temp_instances,
                     s4d_v1_active_queue_cap_, s4d_v1_engine_queue_len_,
                     s4d_v1_feat_bytes_ / (1024.0 * 1024.0),
                     sparse4d_cfg_.embed_dims, sparse4d_cfg_.anchor_dims,
                     sparse4d_cfg_.num_classes, IsPredTracking() ? "ON" : "OFF");

        for (int s = 0; s < 2; ++s) {
            if (buffer_map.count("lidar2img")) {
                init_status_ = s4d_lidar2img_pinned_[s].Reserve(trt_buffers_[buffer_map["lidar2img"]].size());
                if (!init_status_.ok()) return;
            }
            if (buffer_map.count("image_wh")) {
                init_status_ = s4d_image_wh_pinned_[s].Reserve(trt_buffers_[buffer_map["image_wh"]].size());
                if (!init_status_.ok()) return;
            }
            if (buffer_map.count("time_interval")) {
                init_status_ = s4d_time_interval_pinned_[s].Reserve(trt_buffers_[buffer_map["time_interval"]].size());
                if (!init_status_.ok()) return;
            }
            if (buffer_map.count("mask")) {
                init_status_ = s4d_mask_pinned_[s].Reserve(trt_buffers_[buffer_map["mask"]].size());
                if (!init_status_.ok()) return;
            }
            if (buffer_map.count("temp_instance_feature")) {
                init_status_ = s4d_temp_feat_pinned_[s].Reserve(trt_buffers_[buffer_map["temp_instance_feature"]].size());
                if (!init_status_.ok()) return;
            }
            if (buffer_map.count("temp_anchor")) {
                init_status_ = s4d_temp_anchor_pinned_[s].Reserve(trt_buffers_[buffer_map["temp_anchor"]].size());
                if (!init_status_.ok()) return;
            }
            if (buffer_map.count("track_id")) {
                init_status_ = s4d_track_id_pinned_[s].Reserve(trt_buffers_[buffer_map["track_id"]].size());
                if (!init_status_.ok()) return;
            }
        }
        if (buffer_map.count("pred_instance_feature")) {
            init_status_ = s4d_pred_feat_pinned_.Reserve(trt_buffers_[buffer_map["pred_instance_feature"]].size());
            if (!init_status_.ok()) return;
        }
        init_status_ = s4d_pred_anchor_pinned_.Reserve(trt_buffers_[buffer_map["pred_anchor"]].size());
        if (!init_status_.ok()) return;
        init_status_ = s4d_pred_cls_pinned_.Reserve(trt_buffers_[buffer_map["pred_class_score"]].size());
        if (!init_status_.ok()) return;
        if (buffer_map.count("pred_quality_score")) {
            init_status_ = s4d_pred_quality_pinned_.Reserve(trt_buffers_[buffer_map["pred_quality_score"]].size());
            if (!init_status_.ok()) return;
        }
        if (buffer_map.count("pred_track_id")) {
            init_status_ = s4d_pred_track_id_pinned_.Reserve(trt_buffers_[buffer_map["pred_track_id"]].size());
            if (!init_status_.ok()) return;
        }
        // Prime non-zero default time_interval & image_wh on device so early graph warmup stays finite
        if (buffer_map.count("time_interval")) {
            int ti_idx = buffer_map["time_interval"];
            float def_dt = sparse4d_cfg_.default_time_interval;
            CopyFloatToPinnedBuf(&def_dt, s4d_time_interval_pinned_[0].data(),
                                 trt_engine->getTensorDataType("time_interval"), 1);
            cudaMemcpy(trt_buffers_[ti_idx].data(), s4d_time_interval_pinned_[0].data(),
                       trt_buffers_[ti_idx].size(), cudaMemcpyHostToDevice);
        }
        if (buffer_map.count("image_wh")) {
            int wh_idx = buffer_map["image_wh"];
            std::vector<float> wh_init(static_cast<size_t>(N_img) * 2);
            for (int c = 0; c < N_img; ++c) {
                wh_init[c * 2 + 0] = static_cast<float>(input_img_w);
                wh_init[c * 2 + 1] = static_cast<float>(input_img_h);
            }
            CopyFloatToPinnedBuf(wh_init.data(), s4d_image_wh_pinned_[0].data(),
                                 trt_engine->getTensorDataType("image_wh"), wh_init.size());
            cudaMemcpy(trt_buffers_[wh_idx].data(), s4d_image_wh_pinned_[0].data(),
                       trt_buffers_[wh_idx].size(), cudaMemcpyHostToDevice);
        }
    } else if (pred_det3d) {
        int det_h = bev_h;
        int det_w = bev_w;
        int reg_idx = buffer_map.count("reg_0") ? buffer_map["reg_0"]
                    : (buffer_map.count("reg") ? buffer_map["reg"] : -1);
        if (reg_idx >= 0) {
            nvinfer1::Dims rdim = trt_context->getTensorShape(tensor_names_[reg_idx].c_str());
            if (rdim.nbDims >= 4 && rdim.d[2] > 0 && rdim.d[3] > 0) {
                det_h = static_cast<int>(rdim.d[2]);
                det_w = static_cast<int>(rdim.d[3]);
            }
        }
        float det_x_step = (x_end - x_start) / static_cast<float>(det_w);
        float det_y_step = (y_end - y_start) / static_cast<float>(det_h);
        TRT_LOG_INFO("BEVDet", "Det3D Head: %zu tasks, %d classes, grid=%dx%d (step=%.3f,%.3f), dtype=%s",
                     class_num_pre_task.size(), class_num, det_h, det_w, det_x_step, det_y_step,
                     det3d_output_fp16 ? "FP16" : "FP32");
        postprocess_ptr = std::make_unique<PostprocessGPU>(
            class_num, score_thresh, nms_overlap_thresh,
            nms_pre_maxnum, nms_post_maxnum, down_sample,
            det_h, det_w, det_x_step, det_y_step, x_start,
            y_start, class_num_pre_task, nms_rescale_factor,
            nms_thr_per_task);
        if (!postprocess_ptr->InitStatus().ok()) {
            init_status_ = postprocess_ptr->InitStatus();
            return;
        }
    }

    if (buffer_map.count("img")) {
        img_binding_idx = buffer_map["img"];
        img_tensor_name_ = "img";
    } else if (buffer_map.count("images")) {
        img_binding_idx = buffer_map["images"];
        img_tensor_name_ = "images";
    } else {
        init_status_ = Status::IncompatibleEngine("Engine missing input tensor 'img' or 'images'");
        return;
    }

    preprocess_ptr->type_int = static_cast<int>(trt_engine->getTensorDataType(img_tensor_name_.c_str()));

    auto create_cuda_objs = [&]() -> Status {
        TRT_RETURN_IF_CUDA_ERROR(cudaStreamCreateWithFlags(&infer_stream, cudaStreamNonBlocking));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventCreate(&ev_pre0_));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventCreate(&ev_pre1_));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventCreate(&ev_trt1_));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventCreate(&ev_post1_));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventCreateWithFlags(&ev_sync_, cudaEventDisableTiming | cudaEventBlockingSync));
        for (int s = 0; s < 2; ++s) {
            TRT_RETURN_IF_CUDA_ERROR(cudaEventCreateWithFlags(&staging_done_ev_[s], cudaEventDisableTiming | cudaEventBlockingSync));
        }
        return Status::Ok();
    };
    init_status_ = create_cuda_objs();
    if (!init_status_.ok()) return;

    if (pred_occ) {
        if (buffer_map.count("cls_occ_label")) {
            nvinfer1::Dims occ_dim = trt_context->getTensorShape("cls_occ_label");
            size_t total_vox = 1;
            for (int d = 0; d < occ_dim.nbDims; ++d) {
                total_vox *= static_cast<size_t>(std::max<int64_t>(1, occ_dim.d[d]));
            }
            if (occ_dim.nbDims >= 4 && occ_dim.d[3] > 0) {
                occ_z = static_cast<int>(occ_dim.d[3]);
            }
            occ_voxel_num = total_vox;
        } else {
            occ_voxel_num = static_cast<size_t>(bev_h) * static_cast<size_t>(bev_w) * static_cast<size_t>(occ_z);
        }
        init_status_ = occ_label_u8_dev_.Reserve(occ_voxel_num * sizeof(uint8_t), true);
        if (!init_status_.ok()) return;
        init_status_ = occ_label_u8_host_.Reserve(occ_voxel_num * sizeof(uint8_t));
        if (!init_status_.ok()) return;
    }

    if (pred_panoptic && pred_occ && buffer_map.count("inst_center") && buffer_map.count("inst_offset")) {
        panoptic_post_ptr = std::make_unique<PanopticPostprocessGPU>(
            bev_h, bev_w, occ_z,
            panoptic_thing_classes,
            panoptic_center_thresh,
            panoptic_max_instances,
            panoptic_max_assign_dist);
        if (!panoptic_post_ptr->InitStatus().ok()) {
            init_status_ = panoptic_post_ptr->InitStatus();
            return;
        }
        init_status_ = occ_inst_id_dev_.Reserve(occ_voxel_num * sizeof(int32_t), true);
        if (!init_status_.ok()) return;
        init_status_ = occ_inst_id_host_.Reserve(occ_voxel_num * sizeof(int32_t));
        if (!init_status_.ok()) return;
    }

    if (use_adj && buffer_map.count("curr_bevfeat")) {
        adj_frame_ptr = std::make_unique<adjFrame>(
            adj_num, trt_buffers_[buffer_map["curr_bevfeat"]].size());
        if (!adj_frame_ptr->InitStatus().ok()) {
            init_status_ = adj_frame_ptr->InitStatus();
            return;
        }
        for (int s = 0; s < 2; ++s) {
            init_status_ = transforms_pinned_[s].Reserve(
                static_cast<size_t>(std::max(1, adj_num)) * transform_size * sizeof(float));
            if (!init_status_.ok()) return;
            init_status_ = flag_pinned_[s].Reserve(sizeof(int32_t));
            if (!init_status_.ok()) return;
        }
    }
    if (use_stereo && buffer_map.count("curr_stereo_feat")) {
        stereo_frame_ptr = std::make_unique<adjFrame>(
            1, trt_buffers_[buffer_map["curr_stereo_feat"]].size());
        if (!stereo_frame_ptr->InitStatus().ok()) {
            init_status_ = stereo_frame_ptr->InitStatus();
            return;
        }
        for (int s = 0; s < 2; ++s) {
            init_status_ = stereo_trans_pinned_[s].Reserve(static_cast<size_t>(N_img) * 16 * sizeof(float));
            if (!init_status_.ok()) return;
        }
    }

    if (buffer_map.count("cam_params") || buffer_map.count("mlp_input")) {
        init_status_ = cam_params_pinned_.Reserve(static_cast<size_t>(N_img * cam_params_size) * sizeof(float));
        if (!init_status_.ok()) return;
        if (calib_initialized_) {
            int cp_idx = buffer_map.count("cam_params") ? buffer_map["cam_params"] : buffer_map["mlp_input"];
            InitCamParams(cams2ego_rot, cams2ego_trans, cams_intrin);
            cudaError_t cerr = cudaMemcpy(trt_buffers_[cp_idx].data(), cam_params_pinned_.data(),
                                          std::min(trt_buffers_[cp_idx].size(), cam_params_pinned_.size()),
                                          cudaMemcpyHostToDevice);
            if (cerr != cudaSuccess) {
                init_status_ = StatusFromCuda(cerr, __FILE__, __LINE__);
                return;
            }
        }
    }

    if (calib_initialized_) {
        auto upload_lss = [&](const std::string& name, const std::vector<int>& vec) -> Status {
            if (buffer_map.count(name) && !vec.empty()) {
                size_t bytes = vec.size() * sizeof(int);
                if (bytes > trt_buffers_[buffer_map[name]].capacity()) {
                    return Status::OutOfRange("Initial LSS tensor '" + name + "' exceeds profile capacity");
                }
                TRT_RETURN_IF_CUDA_ERROR(cudaMemcpy(trt_buffers_[buffer_map[name]].data(), vec.data(),
                                                    bytes, cudaMemcpyHostToDevice));
            }
            return Status::Ok();
        };
        if (!(init_status_ = upload_lss("ranks_bev", ranks_bev_vec)).ok()) return;
        if (!(init_status_ = upload_lss("ranks_depth", ranks_depth_vec)).ok()) return;
        if (!(init_status_ = upload_lss("ranks_feat", ranks_feat_vec)).ok()) return;
        if (!(init_status_ = upload_lss("interval_starts", interval_starts_vec)).ok()) return;
        if (!(init_status_ = upload_lss("interval_lengths", interval_lengths_vec)).ok()) return;
    }
}

void BEVDet::InitCamParams(const std::vector<Eigen::Quaternion<float>> &curr_cams2ego_rot,
                           const std::vector<Eigen::Translation3f> &curr_cams2ego_trans,
                           const std::vector<Eigen::Matrix3f> &curr_cams_intrin) {
    float* dst = cam_params_pinned_.as<float>();
    if (!dst) return;
    for (int i = 0; i < N_img; i++) {
        float* row = dst + i * cam_params_size;
        row[0] = curr_cams_intrin[i](0, 0);
        row[1] = curr_cams_intrin[i](1, 1);
        row[2] = curr_cams_intrin[i](0, 2);
        row[3] = curr_cams_intrin[i](1, 2);
        row[4] = post_rot(0, 0);
        row[5] = post_rot(0, 1);
        row[6] = post_trans.translation()(0);
        row[7] = post_rot(1, 0);
        row[8] = post_rot(1, 1);
        row[9] = post_trans.translation()(1);
        row[10] = 1.f;
        row[11] = 0.f;
        row[12] = 0.f;
        row[13] = 1.f;
        row[14] = 1.f;
        Eigen::Matrix3f R = curr_cams2ego_rot[i].matrix();
        Eigen::Vector3f T = curr_cams2ego_trans[i].translation();
        row[15] = R(0, 0); row[16] = R(0, 1); row[17] = R(0, 2); row[18] = T(0);
        row[19] = R(1, 0); row[20] = R(1, 1); row[21] = R(1, 2); row[22] = T(1);
        row[23] = R(2, 0); row[24] = R(2, 1); row[25] = R(2, 2); row[26] = T(2);
    }
}

Status BEVDet::InitParams(const std::string &config_file) {
    YAML::Node model_config;
    try {
        if (!opts_.model_config_yaml.empty()) {
            model_config = YAML::Load(opts_.model_config_yaml);
            config_digest_ = EngineManifest::ComputeBufferFnv1a64(
                opts_.model_config_yaml.data(), opts_.model_config_yaml.size());
        } else {
            model_config = YAML::LoadFile(config_file);
            config_digest_ = EngineManifest::ComputeFileFnv1a64(config_file);
        }

        use_sparse4d = (model_config["use_sparse4d"] && model_config["use_sparse4d"].as<bool>()) ||
                       (model_config["paradigm"] && model_config["paradigm"].as<std::string>() == "sparse4d");
        to_rgb_ = model_config["to_rgb"] ? model_config["to_rgb"].as<bool>() : use_sparse4d;

        if (!model_config["data_config"] || (!use_sparse4d && (!model_config["grid_config"] || !model_config["model"]))) {
            return Status::InvalidArgument("Model config YAML missing required sections (data_config/grid_config/model)");
        }

        mean.assign(3, 0.0f);
        std.assign(3, 1.0f);

        N_img = model_config["data_config"]["Ncams"].as<int>();
        src_img_h = model_config["data_config"]["src_size"][0].as<int>();
        src_img_w = model_config["data_config"]["src_size"][1].as<int>();
        input_img_h = model_config["data_config"]["input_size"][0].as<int>();
        input_img_w = model_config["data_config"]["input_size"][1].as<int>();
        crop_h = model_config["data_config"]["crop"][0].as<int>();
        crop_w = model_config["data_config"]["crop"][1].as<int>();
        for (int i = 0; i < 3; ++i) {
            mean[i] = model_config["mean"][i].as<float>();
            std[i] = model_config["std"][i].as<float>();
            if (!std::isfinite(mean[i]) || !std::isfinite(std[i]) || std::fabs(std[i]) <= 1e-12f) {
                return Status::InvalidArgument("Invalid mean/std normalization parameters in YAML");
            }
        }
        if (model_config["model"] && model_config["model"]["down_sample"]) {
            down_sample = model_config["model"]["down_sample"].as<int>();
        } else {
            down_sample = use_sparse4d ? 4 : 16;
        }
        if (model_config["grid_config"]) {
            depth_start = model_config["grid_config"]["depth"][0].as<float>();
            depth_end = model_config["grid_config"]["depth"][1].as<float>();
            depth_step = model_config["grid_config"]["depth"][2].as<float>();
            x_start = model_config["grid_config"]["x"][0].as<float>();
            x_end = model_config["grid_config"]["x"][1].as<float>();
            x_step = model_config["grid_config"]["x"][2].as<float>();
            y_start = model_config["grid_config"]["y"][0].as<float>();
            y_end = model_config["grid_config"]["y"][1].as<float>();
            y_step = model_config["grid_config"]["y"][2].as<float>();
            z_start = model_config["grid_config"]["z"][0].as<float>();
            z_end = model_config["grid_config"]["z"][1].as<float>();
            z_step = model_config["grid_config"]["z"][2].as<float>();
        }

        if (N_img <= 0 || N_img > kMaxSensorCams || src_img_h <= 0 || src_img_w <= 0 ||
            input_img_h <= 0 || input_img_w <= 0 || down_sample <= 0 ||
            (!use_sparse4d && (depth_step <= 0.f || x_step <= 0.f || y_step <= 0.f || z_step <= 0.f))) {
            return Status::InvalidArgument("Non-positive or out-of-range geometry parameters in model YAML");
        }

        if (use_sparse4d) {
            use_adj = false;
            use_stereo = false;
            use_sid = false;
            pred_det3d = true;
            pred_occ = false;
            pred_panoptic = false;
            use_depth = false;
            sparse4d_cfg_ = trt_bev_occ::Sparse4DConfig{};
            if (model_config["sparse4d"]) {
                auto sc = model_config["sparse4d"];
                if (sc["num_anchor"]) sparse4d_cfg_.num_anchor = sc["num_anchor"].as<int>();
                if (sc["num_temp_instances"]) sparse4d_cfg_.num_temp_instances = sc["num_temp_instances"].as<int>();
                if (sc["embed_dims"]) sparse4d_cfg_.embed_dims = sc["embed_dims"].as<int>();
                if (sc["anchor_dims"]) sparse4d_cfg_.anchor_dims = sc["anchor_dims"].as<int>();
                if (sc["num_classes"]) sparse4d_cfg_.num_classes = sc["num_classes"].as<int>();
                if (sc["max_output_boxes"]) sparse4d_cfg_.max_output_boxes = sc["max_output_boxes"].as<int>();
                if (sc["confidence_decay"]) sparse4d_cfg_.confidence_decay = sc["confidence_decay"].as<float>();
                if (sc["max_time_interval"]) sparse4d_cfg_.max_time_interval = sc["max_time_interval"].as<float>();
                if (sc["default_time_interval"]) sparse4d_cfg_.default_time_interval = sc["default_time_interval"].as<float>();
                if (sc["score_threshold"]) sparse4d_cfg_.score_threshold = sc["score_threshold"].as<float>();
                if (sc["track_threshold"]) sparse4d_cfg_.track_threshold = sc["track_threshold"].as<float>();
                if (sc["enable_tracking"]) sparse4d_cfg_.enable_tracking = sc["enable_tracking"].as<bool>();
                if (sc["legacy_yaw_projection"]) sparse4d_cfg_.legacy_yaw_projection = sc["legacy_yaw_projection"].as<bool>();
                if (sc["convert_lidar_to_ego"]) sparse4d_cfg_.convert_lidar_to_ego = sc["convert_lidar_to_ego"].as<bool>();
                if (sc["max_det_radius"]) sparse4d_cfg_.max_det_radius = sc["max_det_radius"].as<float>();
                if (sc["max_queue_length"]) sparse4d_cfg_.max_queue_length = sc["max_queue_length"].as<int>();
            }
            if (opts_.max_temporal_gap_us > 0) {
                sparse4d_cfg_.max_time_interval = std::min(
                    sparse4d_cfg_.max_time_interval,
                    static_cast<float>(static_cast<double>(opts_.max_temporal_gap_us) * 1e-6));
            }
        } else {
            use_adj = model_config["use_adj"] ? model_config["use_adj"].as<bool>() : false;
            use_stereo = model_config["use_stereo"] ? model_config["use_stereo"].as<bool>() : false;
            use_sid = model_config["sid"] ? model_config["sid"].as<bool>() : false;
            if (model_config["pred_det3d"] || model_config["pred_occ"]) {
                pred_det3d = model_config["pred_det3d"] ? model_config["pred_det3d"].as<bool>() : false;
                pred_occ = model_config["pred_occ"] ? model_config["pred_occ"].as<bool>() : false;
            } else {
                pred_occ = (model_config["model"] && model_config["model"]["occ_task"]) ? true : false;
                pred_det3d = (model_config["model"] && model_config["model"]["tasks"]) ? !pred_occ : false;
            }
            pred_panoptic = model_config["pred_panoptic"] ? model_config["pred_panoptic"].as<bool>() : false;
            use_depth = model_config["use_depth"] ? model_config["use_depth"].as<bool>() : true;
        }
        transform_size = model_config["transform_size"] ? model_config["transform_size"].as<int>() : 6;
        cam_params_size = model_config["cam_params_size"] ? model_config["cam_params_size"].as<int>() : 27;
        bevpool_channel = (model_config["model"] && model_config["model"]["bevpool_channels"])
                              ? model_config["model"]["bevpool_channels"].as<int>()
                              : 64;

        if (pred_det3d && !use_sparse4d) {
            nms_pre_maxnum = model_config["test_cfg"]["pre_max_size"]
                                 ? model_config["test_cfg"]["pre_max_size"].as<int>()
                                 : model_config["test_cfg"]["max_per_img"].as<int>();
            nms_post_maxnum = model_config["test_cfg"]["post_max_size"].as<int>();
            score_thresh = model_config["test_cfg"]["score_threshold"].as<float>();
            YAML::Node nms_thr_node = model_config["test_cfg"]["nms_thr"];
            nms_thr_per_task.clear();
            if (nms_thr_node && nms_thr_node.IsSequence()) {
                for (size_t idx = 0; idx < nms_thr_node.size(); ++idx) {
                    nms_thr_per_task.push_back(nms_thr_node[idx].as<float>());
                }
                nms_overlap_thresh = nms_thr_per_task.empty() ? 0.2f : nms_thr_per_task[0];
            } else if (nms_thr_node) {
                nms_overlap_thresh = nms_thr_node.as<float>();
                nms_thr_per_task.push_back(nms_overlap_thresh);
            } else {
                nms_overlap_thresh = 0.2f;
            }

            YAML::Node nms_factor_node = model_config["test_cfg"]["nms_rescale_factor"];
            nms_rescale_factor.clear();
            for (size_t idx = 0; idx < nms_factor_node.size(); ++idx) {
                YAML::Node item = nms_factor_node[idx];
                if (item.IsSequence()) {
                    for (size_t j = 0; j < item.size(); ++j) {
                        nms_rescale_factor.push_back(item[j].as<float>());
                    }
                } else {
                    nms_rescale_factor.push_back(item.as<float>());
                }
            }

            class_num = 0;
            class_num_pre_task.clear();
            for (auto it : model_config["model"]["tasks"]) {
                int num = it["num_class"].as<int>();
                class_num_pre_task.push_back(num);
                class_num += num;
            }

            YAML::Node ch_ch = model_config["model"]["common_head"]["channels"];
            YAML::Node ch_nm = model_config["model"]["common_head"]["names"];
            for (size_t i = 0; i < ch_ch.size(); i++) {
                out_num_task_head[ch_nm[i].as<std::string>()] = ch_ch[i].as<int>();
            }
        }

        if (pred_occ) {
            YAML::Node occ_task = model_config["model"]["occ_task"];
            occ_class_num_pre_task.clear();
            int num = (occ_task && occ_task["occ_num_class"]) ? occ_task["occ_num_class"].as<int>() : 18;
            occ_class_num_pre_task.push_back(num);
            occ_class_num = num;
            occ_z = (occ_task && occ_task["occ_z"]) ? occ_task["occ_z"].as<int>() : 16;
        }

        panoptic_thing_classes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        if (model_config["panoptic"]) {
            auto pn = model_config["panoptic"];
            if (pn["thing_classes"]) panoptic_thing_classes = pn["thing_classes"].as<std::vector<int>>();
            if (pn["center_thresh"]) panoptic_center_thresh = pn["center_thresh"].as<float>();
            if (pn["max_instances"]) panoptic_max_instances = pn["max_instances"].as<int>();
            if (pn["max_assign_dist"]) panoptic_max_assign_dist = pn["max_assign_dist"].as<float>();
        }

        float resize_test = model_config["data_config"]["resize_test"]
                                ? model_config["data_config"]["resize_test"].as<float>()
                                : 0.0f;
        resize_radio = std::max(static_cast<float>(input_img_h) / src_img_h,
                                static_cast<float>(input_img_w) / src_img_w) + resize_test;
        feat_h = input_img_h / down_sample;
        feat_w = input_img_w / down_sample;
        depth_num = static_cast<int>(std::round((depth_end - depth_start) / depth_step));
        xgrid_num = static_cast<int>(std::round((x_end - x_start) / x_step));
        ygrid_num = static_cast<int>(std::round((y_end - y_start) / y_step));
        zgrid_num = std::max(1, static_cast<int>(std::round((z_end - z_start) / z_step)));
        if (feat_h <= 1 || feat_w <= 1 || depth_num <= 1 || xgrid_num <= 0 || ygrid_num <= 0 || resize_radio <= 0.f) {
            return Status::InvalidArgument("Derived feature/grid dimensions invalid in model YAML");
        }
        if (zgrid_num > 1 && !(model_config["model"]["occ_task"] && model_config["model"]["occ_task"]["occ_z"])) {
            occ_z = zgrid_num;
        }
        bev_h = ygrid_num;
        bev_w = xgrid_num;

        post_rot << resize_radio, 0, 0,
                    0, resize_radio, 0,
                    0, 0, 1;
        post_trans.translation() << -static_cast<float>(crop_w), -static_cast<float>(crop_h), 0.0f;

        adj_num = use_adj ? model_config["adj_num"].as<int>() : 0;
        if (use_adj && adj_num <= 0) {
            return Status::InvalidArgument("use_adj=true requires adj_num >= 1");
        }

        float offset_h = static_cast<float>(crop_h) / resize_radio;
        float offset_w = static_cast<float>(crop_w) / resize_radio;
        SamplingMode sampling_mode = SamplingMode::kBilinear;
        if (opts_.sampling_mode == SdkSamplingMode::kNearest) {
            sampling_mode = SamplingMode::kNearest;
        } else if (opts_.sampling_mode == SdkSamplingMode::kBilinear) {
            sampling_mode = SamplingMode::kBilinear;
        } else if (model_config["sampling"] && model_config["sampling"].as<std::string>() == "nearest") {
            sampling_mode = SamplingMode::kNearest;
        }
        TRT_LOG_INFO("BEVDet", "Preprocess sampling: %s, channel_order: %s",
                     sampling_mode == SamplingMode::kBilinear ? "bilinear" : "nearest",
                     to_rgb_ ? "RGB" : "BGR");
        preprocess_ptr = std::make_unique<PreprocessGPU>(
            N_img, src_img_h, src_img_w,
            input_img_h, input_img_w, 0,
            mean.data(), std.data(),
            offset_h, offset_w, resize_radio,
            sampling_mode, to_rgb_);
        return Status::Ok();
    } catch (const std::exception& e) {
        return Status::InvalidArgument("Failed parsing model config YAML: " + std::string(e.what()));
    }
}

Status BEVDet::MallocDeviceMemory() {
    const int nb_io = trt_engine->getNbIOTensors();
    trt_buffers_.clear();
    trt_buffers_.resize(nb_io);

    for (int i = 0; i < nb_io; ++i) {
        const char* tname = tensor_names_[i].c_str();
        nvinfer1::Dims dim = trt_context->getTensorShape(tname);
        size_t vol = DimsVolume(dim);
        if (vol == 0) {
            return Status::IncompatibleEngine(
                "Unresolved dynamic tensor shape for '" + tensor_names_[i] + "': " + shapeToString(dim));
        }
        size_t elem_sz = dataTypeToSize(trt_engine->getTensorDataType(tname));
        size_t size = vol * elem_sz;
        size_t cap = size;

        if (trt_engine->getTensorIOMode(tname) == nvinfer1::TensorIOMode::kINPUT &&
            trt_engine->getNbOptimizationProfiles() > 0) {
            nvinfer1::Dims max_dim = trt_engine->getProfileShape(tname, 0, nvinfer1::OptProfileSelector::kMAX);
            size_t max_vol = DimsVolume(max_dim);
            if (max_vol > 0) {
                cap = std::max(cap, max_vol * elem_sz);
            }
        }
        TRT_RETURN_IF_ERROR(trt_buffers_[i].Reserve(cap, true));
        if (size < cap) {
            TRT_RETURN_IF_ERROR(trt_buffers_[i].Reserve(size, false));
        }
    }

    // Validate temporal / stereo buffer byte-size contracts upfront (zero runtime OOB!)
    if (use_adj && buffer_map.count("adj_feats") && buffer_map.count("curr_bevfeat")) {
        size_t adj_total = trt_buffers_[buffer_map["adj_feats"]].size();
        size_t curr_sz = trt_buffers_[buffer_map["curr_bevfeat"]].size();
        if (adj_num <= 0 || adj_total != curr_sz * static_cast<size_t>(adj_num)) {
            return Status::IncompatibleEngine(
                "Temporal tensor size mismatch: adj_feats=" + std::to_string(adj_total) +
                " bytes vs adj_num(" + std::to_string(adj_num) + ") * curr_bevfeat(" +
                std::to_string(curr_sz) + ")");
        }
    }
    if (use_stereo && buffer_map.count("curr_stereo_feat")) {
        int prev_idx = buffer_map.count("prev_stereo_feat") ? buffer_map["prev_stereo_feat"]
                       : (buffer_map.count("adj_stereo_feat") ? buffer_map["adj_stereo_feat"] : -1);
        if (prev_idx >= 0) {
            size_t prev_sz = trt_buffers_[prev_idx].size();
            size_t curr_sz = trt_buffers_[buffer_map["curr_stereo_feat"]].size();
            if (prev_sz != curr_sz) {
                return Status::IncompatibleEngine(
                    "Stereo tensor size mismatch: prev_stereo_feat=" + std::to_string(prev_sz) +
                    " vs curr_stereo_feat=" + std::to_string(curr_sz));
            }
        }
    }

    size_t det_heads = (pred_det3d && !use_sparse4d) ? (class_num_pre_task.size() * 6) : 0;
    size_t occ_heads = (pred_occ && buffer_map.count("cls_occ_label")) ? 1 : 0;
    post_buffer_vec_.assign(det_heads + occ_heads, nullptr);
    size_t start_ind = 0;
    det3d_output_fp16 = false;

    if (pred_det3d && !use_sparse4d) {
        nvinfer1::DataType expected_det_dt = nvinfer1::DataType::kFLOAT;
        bool has_det_dt = false;
        for (size_t i = 0; i < class_num_pre_task.size(); i++) {
            std::string suf = "_" + std::to_string(i);
            auto resolve_head = [&](const std::string &base, bool required) -> int {
                if (buffer_map.count(base + suf)) return buffer_map[base + suf];
                if (i == 0 && buffer_map.count(base)) return buffer_map[base];
                if (required) {
                    TRT_LOG_ERROR("BEVDet", "Missing required Det3D output tensor: %s%s", base.c_str(), suf.c_str());
                }
                return -1;
            };
            int r_idx = resolve_head("reg", true);
            int h_idx = resolve_head("height", true);
            int d_idx = resolve_head("dim", true);
            int rot_idx = resolve_head("rot", true);
            int v_idx = resolve_head("vel", false);
            int hm_idx = resolve_head("heatmap", true);
            if (r_idx < 0 || h_idx < 0 || d_idx < 0 || rot_idx < 0 || hm_idx < 0) {
                return Status::IncompatibleEngine("Missing required Det3D output tensors for task " + std::to_string(i));
            }
            int head_indices[6] = {r_idx, h_idx, d_idx, rot_idx, v_idx, hm_idx};
            for (int hi : head_indices) {
                if (hi < 0) continue;
                nvinfer1::DataType dt = trt_engine->getTensorDataType(tensor_names_[hi].c_str());
                if (dt != nvinfer1::DataType::kFLOAT && dt != nvinfer1::DataType::kHALF) {
                    return Status::IncompatibleEngine("Unsupported Det3D head dtype for tensor '" + tensor_names_[hi] + "'");
                }
                if (!has_det_dt) {
                    expected_det_dt = dt;
                    has_det_dt = true;
                } else if (dt != expected_det_dt) {
                    return Status::IncompatibleEngine(
                        "Mismatched Det3D head dtypes across tasks at tensor '" + tensor_names_[hi] + "'");
                }
            }
            det3d_output_fp16 = (expected_det_dt == nvinfer1::DataType::kHALF);
            post_buffer_vec_[i * 6 + 0] = trt_buffers_[r_idx].data();
            post_buffer_vec_[i * 6 + 1] = trt_buffers_[h_idx].data();
            post_buffer_vec_[i * 6 + 2] = trt_buffers_[d_idx].data();
            post_buffer_vec_[i * 6 + 3] = trt_buffers_[rot_idx].data();
            post_buffer_vec_[i * 6 + 4] = (v_idx >= 0) ? trt_buffers_[v_idx].data() : nullptr;
            post_buffer_vec_[i * 6 + 5] = trt_buffers_[hm_idx].data();
        }
        start_ind += det_heads;
    }
    if (occ_heads > 0) {
        post_buffer_vec_[start_ind] = trt_buffers_[buffer_map["cls_occ_label"]].data();
    }
    return Status::Ok();
}

Status BEVDet::BindAllTensorAddresses() {
    for (size_t i = 0; i < tensor_names_.size(); ++i) {
        if (!trt_context->setTensorAddress(tensor_names_[i].c_str(), trt_buffers_[i].data())) {
            return Status::TensorRtError("Failed setTensorAddress for '" + tensor_names_[i] + "'");
        }
    }
    return Status::Ok();
}

Status BEVDet::ComputeViewTransformer(
    const std::vector<Eigen::Matrix3f> &in_intrin,
    const std::vector<Eigen::Quaternion<float>> &in_rot,
    const std::vector<Eigen::Translation3f> &in_trans,
    std::vector<int> &ranks_bev_vec,
    std::vector<int> &ranks_depth_vec,
    std::vector<int> &ranks_feat_vec,
    std::vector<int> &interval_starts_vec,
    std::vector<int> &interval_lengths_vec,
    int &out_valid_feat_num,
    int &out_unique_bev_num) const {
    TRT_NVTX_SCOPE("BEVDet::ComputeViewTransformer");
    const int num_points = N_img * depth_num * feat_h * feat_w;
    std::vector<Eigen::Vector3f> frustum(num_points);

    if (std::fabs(post_rot.determinant()) <= 1e-8f) {
        return Status::InvalidArgument("Singular post_rot matrix in view transformer");
    }
    Eigen::Matrix3f inv_post = post_rot.inverse();
    for (int i = 0; i < N_img; i++) {
        if (!IsFiniteMatrix3f(in_intrin[i]) || std::fabs(in_intrin[i].determinant()) <= 1e-6f) {
            return Status::InvalidArgument("Singular or non-finite camera intrinsic matrix for cam " + std::to_string(i));
        }
        Eigen::Matrix3f inv_intrin = in_intrin[i].inverse();
        for (int d_ = 0; d_ < depth_num; d_++) {
            float depth_val = use_sid
                ? std::exp(std::log(depth_start) +
                           static_cast<float>(d_) / static_cast<float>(depth_num - 1) *
                           std::log((depth_end - 1.0f) / depth_start))
                : (static_cast<float>(d_) * depth_step + depth_start);
            for (int h_ = 0; h_ < feat_h; h_++) {
                float py = static_cast<float>(h_) * (input_img_h - 1) / (feat_h - 1);
                for (int w_ = 0; w_ < feat_w; w_++) {
                    int offset = i * depth_num * feat_h * feat_w + d_ * feat_h * feat_w + h_ * feat_w + w_;
                    Eigen::Vector3f pt(static_cast<float>(w_) * (input_img_w - 1) / (feat_w - 1), py, depth_val);
                    pt -= post_trans.translation();
                    pt = inv_post * pt;
                    pt.x() *= pt.z();
                    pt.y() *= pt.z();
                    pt = in_rot[i] * (inv_intrin * pt) + in_trans[i].translation();
                    pt -= Eigen::Vector3f(x_start, y_start, z_start);
                    pt.x() = static_cast<float>(static_cast<int>(pt.x() / x_step));
                    pt.y() = static_cast<float>(static_cast<int>(pt.y() / y_step));
                    pt.z() = static_cast<float>(static_cast<int>(pt.z() / z_step));
                    frustum[offset] = pt;
                }
            }
        }
    }

    std::vector<int> kept;
    kept.reserve(num_points);
    for (int i = 0; i < num_points; i++) {
        int gx = static_cast<int>(frustum[i].x());
        int gy = static_cast<int>(frustum[i].y());
        int gz = static_cast<int>(frustum[i].z());
        if (gx >= 0 && gx < xgrid_num && gy >= 0 && gy < ygrid_num && gz >= 0 && gz < zgrid_num) {
            kept.push_back(i);
        }
    }

    out_valid_feat_num = static_cast<int>(kept.size());
    std::vector<int> raw_bev(out_valid_feat_num);
    std::vector<int> order(out_valid_feat_num);
    for (int i = 0; i < out_valid_feat_num; i++) {
        const Eigen::Vector3f &p = frustum[kept[i]];
        raw_bev[i] = static_cast<int>(p.z()) * xgrid_num * ygrid_num +
                     static_cast<int>(p.y()) * xgrid_num + static_cast<int>(p.x());
        order[i] = i;
    }

    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (raw_bev[a] != raw_bev[b]) return raw_bev[a] < raw_bev[b];
        return a < b;
    });

    ranks_bev_vec.resize(out_valid_feat_num);
    ranks_depth_vec.resize(out_valid_feat_num);
    ranks_feat_vec.resize(out_valid_feat_num);
    const int hw = feat_h * feat_w;
    const int dhw = depth_num * hw;
    for (int i = 0; i < out_valid_feat_num; i++) {
        int oi = order[i];
        int orig_idx = kept[oi];
        ranks_bev_vec[i] = raw_bev[oi];
        ranks_depth_vec[i] = orig_idx;
        int cam_i = orig_idx / dhw;
        int u = orig_idx % hw;
        ranks_feat_vec[i] = cam_i * hw + u;
    }

    interval_starts_vec.clear();
    interval_lengths_vec.clear();
    if (out_valid_feat_num > 0) {
        interval_starts_vec.push_back(0);
        int len = 1;
        for (int i = 1; i < out_valid_feat_num; i++) {
            if (ranks_bev_vec[i] != ranks_bev_vec[i - 1]) {
                interval_starts_vec.push_back(i);
                interval_lengths_vec.push_back(len);
                len = 1;
            } else {
                len++;
            }
        }
        interval_lengths_vec.push_back(len);
    }
    out_unique_bev_num = static_cast<int>(interval_lengths_vec.size());
    return Status::Ok();
}

Status BEVDet::DeserializeTRTEngine(const std::string &engine_file) {
    if (opts_.manifest_policy != ManifestPolicy::kDisabled) {
        std::string mpath = EngineManifest::ManifestPathForEngine(engine_file);
        auto m_or = EngineManifest::Load(mpath);
        if (!m_or.ok()) {
            if (opts_.manifest_policy == ManifestPolicy::kStrict) {
                return m_or.status();
            }
            if (m_or.status().code() == trt_bev_occ::StatusCode::kNotFound) {
                TRT_LOG_WARN("BEVDet", "Engine manifest missing (policy=WarnIfMissing): %s", mpath.c_str());
            } else {
                return m_or.status();
            }
        } else {
            TRT_RETURN_IF_ERROR(m_or.value().ValidateAgainstRuntime(device_id_, config_digest_));
            TRT_LOG_INFO("BEVDet", "Verified engine manifest: %s (TRT=%d, sm_%d, %s)",
                         mpath.c_str(), m_or.value().trt_version, m_or.value().sm_arch,
                         m_or.value().precision.c_str());
        }
    }

    std::ifstream file(engine_file, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return Status::NotFound("Cannot open TensorRT engine file: " + engine_file);
    }
    std::streamsize engine_size = file.tellg();
    if (engine_size <= 0) {
        return Status::IoError("TensorRT engine file is empty: " + engine_file);
    }
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> engine_bytes(static_cast<size_t>(engine_size));
    if (!file.read(reinterpret_cast<char*>(engine_bytes.data()), engine_size)) {
        return Status::IoError("Failed reading TensorRT engine file: " + engine_file);
    }
    file.close();

    trt_runtime.reset(nvinfer1::createInferRuntime(g_logger));
    if (!trt_runtime) {
        return Status::TensorRtError("Failed creating TensorRT IRuntime");
    }

    trt_engine.reset(trt_runtime->deserializeCudaEngine(engine_bytes.data(), engine_bytes.size()));
    if (!trt_engine) {
        return Status::IncompatibleEngine("Failed deserializing TensorRT 10 engine: " + engine_file);
    }
    return Status::Ok();
}

Status BEVDet::InitEngine(const std::string &engine_file) {
    TRT_RETURN_IF_ERROR(DeserializeTRTEngine(engine_file));

    trt_context.reset(trt_engine->createExecutionContext());
    if (!trt_context) {
        return Status::TensorRtError("Failed creating TensorRT IExecutionContext");
    }

    const int nb_io = trt_engine->getNbIOTensors();
    tensor_names_.resize(nb_io);
    buffer_map.clear();

    auto set_checked_shape = [&](const char* name, const nvinfer1::Dims& d) -> Status {
        if (!trt_context->setInputShape(name, d)) {
            return Status::IncompatibleEngine(
                "setInputShape failed for '" + std::string(name) + "' with shape " + shapeToString(d));
        }
        return Status::Ok();
    };

    for (int i = 0; i < nb_io; ++i) {
        std::string bname(trt_engine->getIOTensorName(i));
        tensor_names_[i] = bname;
        buffer_map[bname] = i;

        if (trt_engine->getTensorIOMode(bname.c_str()) != nvinfer1::TensorIOMode::kINPUT) {
            continue;
        }
        nvinfer1::Dims dim = trt_engine->getTensorShape(bname.c_str());
        if (bname == "img" || bname == "images") {
            if (dim.nbDims == 5) {
                nvinfer1::Dims d5{};
                d5.nbDims = 5;
                d5.d[0] = 1; d5.d[1] = N_img; d5.d[2] = 3; d5.d[3] = input_img_h; d5.d[4] = input_img_w;
                TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d5));
            } else {
                TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), nvinfer1::Dims4{N_img, 3, input_img_h, input_img_w}));
            }
        } else if (bname == "ranks_depth" || bname == "ranks_feat" || bname == "ranks_bev") {
            nvinfer1::Dims d;
            if (calib_initialized_) {
                d = nvinfer1::Dims{1, {valid_feat_num}};
            } else {
                d = trt_engine->getProfileShape(bname.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
            }
            TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d));
        } else if (bname == "interval_starts" || bname == "interval_lengths") {
            nvinfer1::Dims d;
            if (calib_initialized_) {
                d = nvinfer1::Dims{1, {unique_bev_num}};
            } else {
                d = trt_engine->getProfileShape(bname.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
            }
            TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d));
        } else if (bname == "adj_feats") {
            nvinfer1::Dims d{};
            d.nbDims = 5;
            int temporal_c = bevpool_channel * std::max(1, zgrid_num);
            d.d[0] = (dim.d[0] > 0) ? dim.d[0] : 1;
            d.d[1] = (dim.d[1] > 0) ? dim.d[1] : std::max(1, adj_num);
            d.d[2] = (dim.d[2] > 0) ? dim.d[2] : temporal_c;
            d.d[3] = (dim.d[3] > 0) ? dim.d[3] : bev_h;
            d.d[4] = (dim.d[4] > 0) ? dim.d[4] : bev_w;
            TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d));
        } else if (bname == "transforms") {
            nvinfer1::Dims d = dim;
            if (d.nbDims == 3) {
                if (d.d[0] < 0) d.d[0] = 1;
                if (d.d[1] < 0) d.d[1] = std::max(1, adj_num);
                if (d.d[2] < 0) d.d[2] = transform_size;
            } else if (d.nbDims == 2) {
                if (d.d[0] < 0) d.d[0] = std::max(1, adj_num);
                if (d.d[1] < 0) d.d[1] = transform_size;
            }
            TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d));
        } else if (bname == "flag") {
            nvinfer1::Dims d = dim;
            for (int k = 0; k < d.nbDims; ++k) if (d.d[k] < 0) d.d[k] = 1;
            TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d));
        } else if (HasDynamicDim(dim)) {
            nvinfer1::Dims opt = trt_engine->getProfileShape(bname.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
            if (opt.nbDims > 0) TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), opt));
        }
    }

    if (!trt_context->allInputDimensionsSpecified()) {
        return Status::IncompatibleEngine("Not all TensorRT input dimensions were specified");
    }

    for (int i = 0; i < nb_io; ++i) {
        const char* tname = tensor_names_[i].c_str();
        bool is_in = (trt_engine->getTensorIOMode(tname) == nvinfer1::TensorIOMode::kINPUT);
        auto dim = trt_context->getTensorShape(tname);
        printf("IO[%d] (%s) %s %s: ", i, is_in ? "IN " : "OUT",
               dataTypeToString(trt_engine->getTensorDataType(tname)).c_str(), tname);
        PrintDim(dim);
    }
    return Status::Ok();
}

void BEVDet::InvalidateSlotGraphsLocked() {
    for (int s = 0; s < 2; ++s) {
        if (slot_graph_exec[s]) { cudaGraphExecDestroy(slot_graph_exec[s]); slot_graph_exec[s] = nullptr; }
        if (slot_graph[s]) { cudaGraphDestroy(slot_graph[s]); slot_graph[s] = nullptr; }
        slot_graph_ready[s] = false;
        slot_imgs_dev[s] = nullptr;
        slot_occ_host[s] = nullptr;
    }
}

void BEVDet::InvalidateGraphsLocked() {
    if (infer_stream) cudaStreamSynchronize(infer_stream);
    if (infer_graph_exec) { cudaGraphExecDestroy(infer_graph_exec); infer_graph_exec = nullptr; }
    if (infer_graph) { cudaGraphDestroy(infer_graph); infer_graph = nullptr; }
    graph_captured = false;
    graph_capture_failed_ = false;
    InvalidateSlotGraphsLocked();
}

void BEVDet::InvalidateSlotGraphs() {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    ScopedCudaDevice dev_guard(device_id_);
    if (infer_stream) cudaStreamSynchronize(infer_stream);
    InvalidateSlotGraphsLocked();
}

void BEVDet::ResetTemporalState() {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (adj_frame_ptr) adj_frame_ptr->reset();
    if (stereo_frame_ptr) stereo_frame_ptr->reset();
    if (sparse4d_bank_) sparse4d_bank_->Reset();
    while (!s4d_v1_queue_.empty()) {
        s4d_v1_pool_.push_back(std::move(s4d_v1_queue_.back()));
        s4d_v1_queue_.pop_back();
    }
    s4d_v1_last_scene_.clear();
    s4d_v1_last_ts_sec_ = 0.0;
    s4d_v1_has_last_ts_ = false;
    has_last_timestamp_ = false;
    last_timestamp_us_ = 0;
}

trt_bev_occ::RuntimeHealthStats BEVDet::GetHealthStats() const {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    trt_bev_occ::RuntimeHealthStats st;
    st.frames_completed = frames_completed_;
    st.frames_failed = frames_failed_;
    st.temporal_resets = temporal_resets_;
    st.total_dropped_cams = total_dropped_cams_;
    st.device_id = device_id_;
    st.cuda_graph_enabled = opts_.enable_cuda_graph;
    st.cuda_graph_active = graph_captured && (infer_graph_exec != nullptr);
    st.temporal_warm = (adj_frame_ptr && adj_frame_ptr->isInit()) ||
                       (stereo_frame_ptr && stereo_frame_ptr->isInit()) ||
                       (sparse4d_bank_ && sparse4d_bank_->IsWarm()) ||
                       !s4d_v1_queue_.empty();
    ScopedCudaDevice dev_guard(device_id_);
    if (dev_guard.status().ok()) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            st.gpu_mem_free_bytes = free_b;
            st.gpu_mem_total_bytes = total_b;
        }
    }
    return st;
}

Status BEVDet::GetAdjBEVFeature(const std::string &curr_scene_token,
                                const Eigen::Quaternion<float> &ego2global_rot,
                                const Eigen::Translation3f &ego2global_trans,
                                cudaStream_t stream,
                                int staging_slot) {
    if (!adj_frame_ptr || !buffer_map.count("adj_feats") ||
        !buffer_map.count("transforms") || !buffer_map.count("flag")) {
        return Status::Ok();
    }
    TRT_NVTX_SCOPE_COLOR("BEVDet::GetAdjBEVFeature", 0xFFEA4335u);

    int slot = staging_slot & 1;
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
    size_t buf_size = trt_buffers_[adj_idx].size() / static_cast<size_t>(adj_num);

    for (int i = 0; i < adj_num; i++) {
        const void* adj_buffer = adj_frame_ptr->getFrameBuffer(i);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            static_cast<char*>(trt_buffers_[adj_idx].data()) + static_cast<size_t>(i) * buf_size,
            adj_buffer, buf_size, cudaMemcpyDeviceToDevice, stream));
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

    int tf_idx = buffer_map["transforms"];
    TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
        trt_buffers_[tf_idx].data(), tf_host,
        static_cast<size_t>(adj_num * transform_size) * sizeof(float),
        cudaMemcpyHostToDevice, stream));

    *flag_pinned_[slot].as<int32_t>() = flag;
    int fl_idx = buffer_map["flag"];
    TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
        trt_buffers_[fl_idx].data(), flag_pinned_[slot].data(),
        std::min(trt_buffers_[fl_idx].size(), sizeof(int32_t)),
        cudaMemcpyHostToDevice, stream));

    if (staging_done_ev_[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(staging_done_ev_[slot], stream));
    }
    return Status::Ok();
}

Status BEVDet::GetStereoInputs(const std::string &curr_scene_token,
                               const Eigen::Quaternion<float> &ego2global_rot,
                               const Eigen::Translation3f &ego2global_trans,
                               cudaStream_t stream,
                               int staging_slot) {
    if (!stereo_frame_ptr) return Status::Ok();
    TRT_NVTX_SCOPE_COLOR("BEVDet::GetStereoInputs", 0xFF9C27B0u);

    int slot = staging_slot & 1;
    int prev_idx = buffer_map.count("prev_stereo_feat") ? buffer_map["prev_stereo_feat"]
                   : (buffer_map.count("adj_stereo_feat") ? buffer_map["adj_stereo_feat"] : -1);
    int trans_idx = buffer_map.count("curr2adjsensor") ? buffer_map["curr2adjsensor"]
                    : (buffer_map.count("stereo_trans") ? buffer_map["stereo_trans"] : -1);

    bool valid_prev = stereo_frame_ptr->isInit() && (stereo_frame_ptr->lastScenesToken() == curr_scene_token);
    if (!valid_prev) {
        stereo_frame_ptr->reset();
    }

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
            Eigen::Matrix4f c2a = cam2ego.inverse() * currEgo2adjEgo * cam2ego;
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < 4; ++k) {
                    mats[c * 16 + r * 4 + k] = c2a(r, k);
                }
            }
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

Status BEVDet::PrepareSparse4DInputs(const camParams &param,
                                     const Eigen::Quaternion<float> &ego_rot_norm,
                                     cudaStream_t stream,
                                     int staging_slot,
                                     bool &out_was_reset) {
    out_was_reset = false;
    if (!use_sparse4d || !sparse4d_bank_) return Status::Ok();
    TRT_NVTX_SCOPE_COLOR("BEVDet::PrepareSparse4DInputs", 0xFF00ACC1u);

    int slot = staging_slot & 1;
    if (staging_done_ev_[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(staging_done_ev_[slot]));
    }

    Eigen::Quaternion<float> l2e_rot = param.lidar2ego_rot;
    if (!ValidateAndNormalizeQuat(l2e_rot, l2e_rot)) {
        l2e_rot = Eigen::Quaternion<float>::Identity();
    }
    Eigen::Vector3f l2e_trans = IsFiniteVec3f(param.lidar2ego_trans.translation())
                                    ? param.lidar2ego_trans.translation()
                                    : Eigen::Vector3f::Zero();

    Eigen::Matrix4d T_l2e_d = Eigen::Matrix4d::Identity();
    T_l2e_d.block<3, 3>(0, 0) = l2e_rot.cast<double>().matrix();
    T_l2e_d.block<3, 1>(0, 3) = l2e_trans.cast<double>();

    Eigen::Matrix4d T_e2g_d = Eigen::Matrix4d::Identity();
    T_e2g_d.block<3, 3>(0, 0) = ego_rot_norm.cast<double>().matrix();
    T_e2g_d.block<3, 1>(0, 3) = param.ego2global_trans.translation().cast<double>();
    Eigen::Matrix4d T_l2g_d = T_e2g_d * T_l2e_d;

    const double timestamp_sec = (param.timestamp > 0ULL) ? (static_cast<double>(param.timestamp) * 1e-6) : 0.0;
    auto temp_in = sparse4d_bank_->PrepareFrame(param.scene_token, timestamp_sec, T_l2g_d);
    out_was_reset = temp_in.was_reset;

    // Sparse4D v1 H=4 temporal feature queue reset check & refine time_interval
    float effective_time_interval = temp_in.time_interval;
    if (s4d_v1_engine_queue_len_ > 0) {
        bool v1_reset = false;
        if (!s4d_v1_queue_.empty()) {
            const bool scene_changed =
                (!param.scene_token.empty() && !s4d_v1_last_scene_.empty() && param.scene_token != s4d_v1_last_scene_);
            if (scene_changed) {
                v1_reset = true;
            } else if (s4d_v1_has_last_ts_ && timestamp_sec > 0.0 && s4d_v1_last_ts_sec_ > 0.0) {
                double raw_dt = timestamp_sec - s4d_v1_last_ts_sec_;
                if (raw_dt < -1e-6 || std::fabs(raw_dt) > static_cast<double>(sparse4d_cfg_.max_time_interval) + 1e-6) {
                    v1_reset = true;
                }
            }
        }
        if (v1_reset) {
            while (!s4d_v1_queue_.empty()) {
                s4d_v1_pool_.push_back(std::move(s4d_v1_queue_.back()));
                s4d_v1_queue_.pop_back();
            }
            out_was_reset = true;
        }
        if (!s4d_v1_queue_.empty() && timestamp_sec > 0.0 && s4d_v1_queue_.front().timestamp_sec > 0.0) {
            double dt0 = timestamp_sec - s4d_v1_queue_.front().timestamp_sec;
            effective_time_interval = (std::fabs(dt0) > 1e-6)
                                          ? static_cast<float>(dt0)
                                          : sparse4d_cfg_.default_time_interval;
        } else {
            effective_time_interval = sparse4d_cfg_.default_time_interval;
        }
        s4d_v1_cur_l2g_ = T_l2g_d;
        s4d_v1_cur_ts_sec_ = timestamp_sec;
        s4d_v1_cur_scene_ = param.scene_token;
    }

    std::vector<float> cur_l2i_buf(static_cast<size_t>(N_img) * 16, 0.0f);
    if (buffer_map.count("lidar2img")) {
        int idx = buffer_map["lidar2img"];
        nvinfer1::DataType dt = trt_engine->getTensorDataType("lidar2img");
        Eigen::Matrix4f P_aug = Eigen::Matrix4f::Identity();
        P_aug(0, 0) = resize_radio;
        P_aug(0, 2) = -static_cast<float>(crop_w);
        P_aug(1, 1) = resize_radio;
        P_aug(1, 2) = -static_cast<float>(crop_h);

        Eigen::Matrix4f T_l2e_f = T_l2e_d.cast<float>();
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
            Eigen::Matrix4f L2I = P_aug * K4 * T_c2e.inverse() * T_l2e_f;
            float* dst = cur_l2i_buf.data() + static_cast<size_t>(c) * 16;
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < 4; ++k) {
                    dst[r * 4 + k] = L2I(r, k);
                }
            }
        }
        s4d_v1_cur_l2i_ = cur_l2i_buf;
        CopyFloatToPinnedBuf(cur_l2i_buf.data(), s4d_lidar2img_pinned_[slot].data(), dt, cur_l2i_buf.size());
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_lidar2img_pinned_[slot].data(),
            trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
    }

    if (buffer_map.count("image_wh")) {
        int idx = buffer_map["image_wh"];
        nvinfer1::DataType dt = trt_engine->getTensorDataType("image_wh");
        std::vector<float> wh_buf(static_cast<size_t>(N_img) * 2);
        for (int c = 0; c < N_img; ++c) {
            wh_buf[c * 2 + 0] = static_cast<float>(input_img_w);
            wh_buf[c * 2 + 1] = static_cast<float>(input_img_h);
        }
        CopyFloatToPinnedBuf(wh_buf.data(), s4d_image_wh_pinned_[slot].data(), dt, wh_buf.size());
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_image_wh_pinned_[slot].data(),
            trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
    }

    if (buffer_map.count("time_interval")) {
        int idx = buffer_map["time_interval"];
        nvinfer1::DataType dt = trt_engine->getTensorDataType("time_interval");
        CopyFloatToPinnedBuf(&effective_time_interval, s4d_time_interval_pinned_[slot].data(), dt, 1);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_time_interval_pinned_[slot].data(),
            trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
    }

    // Populate Sparse4D v1 H=4 historical feature queue inputs (right-aligned oldest -> newest)
    if (s4d_v1_engine_queue_len_ > 0) {
        const int Q_len = s4d_v1_engine_queue_len_;
        const int n_hist = std::min<int>(static_cast<int>(s4d_v1_queue_.size()), s4d_v1_active_queue_cap_);
        std::vector<float> hl2i_buf(static_cast<size_t>(Q_len) * N_img * 16, 0.0f);
        std::vector<float> hT_buf(static_cast<size_t>(Q_len) * 16, 0.0f);
        std::vector<float> hdt_buf(static_cast<size_t>(Q_len), sparse4d_cfg_.default_time_interval);
        std::vector<int32_t> hmask_buf(static_cast<size_t>(Q_len), 0);

        char* hist_feat_base = static_cast<char*>(trt_buffers_[buffer_map["hist_feats"]].data());
        for (int s = 0; s < Q_len; ++s) {
            const int k = s - (Q_len - n_hist);
            float* dst_l2i = hl2i_buf.data() + static_cast<size_t>(s) * N_img * 16;
            float* dst_T = hT_buf.data() + static_cast<size_t>(s) * 16;
            if (k < 0) {
                hmask_buf[s] = 0;
                hdt_buf[s] = sparse4d_cfg_.default_time_interval;
                std::memcpy(dst_l2i, cur_l2i_buf.data(), cur_l2i_buf.size() * sizeof(float));
                dst_T[0] = 1.f; dst_T[5] = 1.f; dst_T[10] = 1.f; dst_T[15] = 1.f;
            } else {
                // s4d_v1_queue_[0] = t-1 (newest), s4d_v1_queue_[n_hist-1] = t-n_hist (oldest)
                const auto& entry = s4d_v1_queue_[static_cast<size_t>(n_hist - 1 - k)];
                hmask_buf[s] = 1;
                double dt_s = (timestamp_sec > 0.0 && entry.timestamp_sec > 0.0)
                                  ? std::max(0.0, timestamp_sec - entry.timestamp_sec)
                                  : static_cast<double>(sparse4d_cfg_.default_time_interval) * (n_hist - k);
                hdt_buf[s] = static_cast<float>(dt_s);
                if (entry.lidar2img.size() == cur_l2i_buf.size()) {
                    std::memcpy(dst_l2i, entry.lidar2img.data(), cur_l2i_buf.size() * sizeof(float));
                } else {
                    std::memcpy(dst_l2i, cur_l2i_buf.data(), cur_l2i_buf.size() * sizeof(float));
                }
                Eigen::Matrix4f T_cur2temp = (entry.lidar2global.inverse() * T_l2g_d).cast<float>();
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        dst_T[r * 4 + c] = T_cur2temp(r, c);
                    }
                }
                TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                    hist_feat_base + static_cast<size_t>(s) * s4d_v1_feat_bytes_,
                    entry.feat_dev.data(), s4d_v1_feat_bytes_,
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (buffer_map.count("hist_lidar2img")) {
            int idx = buffer_map["hist_lidar2img"];
            CopyFloatToPinnedBuf(hl2i_buf.data(), s4d_v1_hl2i_pinned_[slot].data(),
                                 trt_engine->getTensorDataType("hist_lidar2img"), hl2i_buf.size());
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                trt_buffers_[idx].data(), s4d_v1_hl2i_pinned_[slot].data(),
                trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
        }
        if (buffer_map.count("hist_T_cur2temp")) {
            int idx = buffer_map["hist_T_cur2temp"];
            CopyFloatToPinnedBuf(hT_buf.data(), s4d_v1_hT_pinned_[slot].data(),
                                 trt_engine->getTensorDataType("hist_T_cur2temp"), hT_buf.size());
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                trt_buffers_[idx].data(), s4d_v1_hT_pinned_[slot].data(),
                trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
        }
        if (buffer_map.count("hist_time_intervals")) {
            int idx = buffer_map["hist_time_intervals"];
            CopyFloatToPinnedBuf(hdt_buf.data(), s4d_v1_hdt_pinned_[slot].data(),
                                 trt_engine->getTensorDataType("hist_time_intervals"), hdt_buf.size());
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                trt_buffers_[idx].data(), s4d_v1_hdt_pinned_[slot].data(),
                trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
        }
        if (buffer_map.count("hist_valid_mask")) {
            int idx = buffer_map["hist_valid_mask"];
            std::memcpy(s4d_v1_hmask_pinned_[slot].data(), hmask_buf.data(),
                        hmask_buf.size() * sizeof(int32_t));
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                trt_buffers_[idx].data(), s4d_v1_hmask_pinned_[slot].data(),
                std::min(trt_buffers_[idx].size(), hmask_buf.size() * sizeof(int32_t)),
                cudaMemcpyHostToDevice, stream));
        }
    }

    if (buffer_map.count("mask")) {
        int idx = buffer_map["mask"];
        *s4d_mask_pinned_[slot].as<int32_t>() = temp_in.mask;
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_mask_pinned_[slot].data(),
            std::min(trt_buffers_[idx].size(), sizeof(int32_t)),
            cudaMemcpyHostToDevice, stream));
    }
    if (buffer_map.count("temp_instance_feature") && temp_in.temp_instance_feature) {
        int idx = buffer_map["temp_instance_feature"];
        nvinfer1::DataType dt = trt_engine->getTensorDataType("temp_instance_feature");
        const size_t count = static_cast<size_t>(sparse4d_cfg_.num_temp_instances) * sparse4d_cfg_.embed_dims;
        CopyFloatToPinnedBuf(temp_in.temp_instance_feature, s4d_temp_feat_pinned_[slot].data(), dt, count);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_temp_feat_pinned_[slot].data(),
            trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
    }
    if (buffer_map.count("temp_anchor") && temp_in.temp_anchor) {
        int idx = buffer_map["temp_anchor"];
        nvinfer1::DataType dt = trt_engine->getTensorDataType("temp_anchor");
        const size_t count = static_cast<size_t>(sparse4d_cfg_.num_temp_instances) * sparse4d_cfg_.anchor_dims;
        CopyFloatToPinnedBuf(temp_in.temp_anchor, s4d_temp_anchor_pinned_[slot].data(), dt, count);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_temp_anchor_pinned_[slot].data(),
            trt_buffers_[idx].size(), cudaMemcpyHostToDevice, stream));
    }
    if (buffer_map.count("track_id") && temp_in.track_ids) {
        int idx = buffer_map["track_id"];
        const size_t bytes = static_cast<size_t>(sparse4d_cfg_.num_anchor) * sizeof(int32_t);
        std::memcpy(s4d_track_id_pinned_[slot].data(), temp_in.track_ids, bytes);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[idx].data(), s4d_track_id_pinned_[slot].data(),
            std::min(trt_buffers_[idx].size(), bytes), cudaMemcpyHostToDevice, stream));
    }

    if (staging_done_ev_[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(staging_done_ev_[slot], stream));
    }
    return Status::Ok();
}

Status BEVDet::DecodeSparse4DOutputs(const camParams &param,
                                     cudaStream_t stream,
                                     std::vector<Box> &out_boxes) {
    if (!use_sparse4d || !sparse4d_bank_) return Status::Ok();
    TRT_NVTX_SCOPE_COLOR("BEVDet::DecodeSparse4DOutputs", 0xFFFB8C00u);

    const bool has_feat = buffer_map.count("pred_instance_feature") > 0;
    const bool has_qual = buffer_map.count("pred_quality_score") > 0;
    const bool has_tid = buffer_map.count("pred_track_id") > 0;

    if (has_feat) {
        int idx = buffer_map["pred_instance_feature"];
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            s4d_pred_feat_pinned_.data(), trt_buffers_[idx].data(),
            trt_buffers_[idx].size(), cudaMemcpyDeviceToHost, stream));
    }
    {
        int idx = buffer_map["pred_anchor"];
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            s4d_pred_anchor_pinned_.data(), trt_buffers_[idx].data(),
            trt_buffers_[idx].size(), cudaMemcpyDeviceToHost, stream));
    }
    {
        int idx = buffer_map["pred_class_score"];
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            s4d_pred_cls_pinned_.data(), trt_buffers_[idx].data(),
            trt_buffers_[idx].size(), cudaMemcpyDeviceToHost, stream));
    }
    if (has_qual) {
        int idx = buffer_map["pred_quality_score"];
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            s4d_pred_quality_pinned_.data(), trt_buffers_[idx].data(),
            trt_buffers_[idx].size(), cudaMemcpyDeviceToHost, stream));
    }
    if (has_tid) {
        int idx = buffer_map["pred_track_id"];
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            s4d_pred_track_id_pinned_.data(), trt_buffers_[idx].data(),
            trt_buffers_[idx].size(), cudaMemcpyDeviceToHost, stream));
    }

    // Sparse4D v1 H=4: asynchronously cache current frame's flattened FP16 FPN features into GPU ring buffer
    if (s4d_v1_active_queue_cap_ > 0 && buffer_map.count("curr_mc_ms_feat")) {
        Sparse4DV1HistEntry next_entry;
        if (static_cast<int>(s4d_v1_queue_.size()) >= s4d_v1_active_queue_cap_) {
            next_entry = std::move(s4d_v1_queue_.back());
            s4d_v1_queue_.pop_back();
        } else if (!s4d_v1_pool_.empty()) {
            next_entry = std::move(s4d_v1_pool_.back());
            s4d_v1_pool_.pop_back();
        } else {
            TRT_RETURN_IF_ERROR(next_entry.feat_dev.Reserve(s4d_v1_feat_bytes_, true));
        }
        int cf_idx = buffer_map["curr_mc_ms_feat"];
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            next_entry.feat_dev.data(), trt_buffers_[cf_idx].data(),
            s4d_v1_feat_bytes_, cudaMemcpyDeviceToDevice, stream));
        next_entry.lidar2img = s4d_v1_cur_l2i_;
        next_entry.lidar2global = s4d_v1_cur_l2g_;
        next_entry.timestamp_sec = s4d_v1_cur_ts_sec_;
        s4d_v1_queue_.push_front(std::move(next_entry));
        s4d_v1_last_scene_ = s4d_v1_cur_scene_;
        if (s4d_v1_cur_ts_sec_ > 0.0) {
            s4d_v1_last_ts_sec_ = s4d_v1_cur_ts_sec_;
            s4d_v1_has_last_ts_ = true;
        }
    }

    TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_sync_, stream));
    TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(ev_sync_));

    const int Q = sparse4d_cfg_.num_anchor;
    const float* feat_f32 = has_feat
        ? ConvertPinnedBufToFloat(s4d_pred_feat_pinned_.data(),
                                  trt_engine->getTensorDataType("pred_instance_feature"),
                                  static_cast<size_t>(Q) * sparse4d_cfg_.embed_dims,
                                  s4d_fp32_feat_tmp_)
        : nullptr;
    const float* anchor_f32 = ConvertPinnedBufToFloat(
        s4d_pred_anchor_pinned_.data(),
        trt_engine->getTensorDataType("pred_anchor"),
        static_cast<size_t>(Q) * sparse4d_cfg_.anchor_dims,
        s4d_fp32_anchor_tmp_);
    const float* cls_f32 = ConvertPinnedBufToFloat(
        s4d_pred_cls_pinned_.data(),
        trt_engine->getTensorDataType("pred_class_score"),
        static_cast<size_t>(Q) * sparse4d_cfg_.num_classes,
        s4d_fp32_cls_tmp_);
    const float* qual_f32 = has_qual
        ? ConvertPinnedBufToFloat(s4d_pred_quality_pinned_.data(),
                                  trt_engine->getTensorDataType("pred_quality_score"),
                                  static_cast<size_t>(Q) * 2,
                                  s4d_fp32_quality_tmp_)
        : nullptr;
    const int32_t* tid_i32 = has_tid ? s4d_pred_track_id_pinned_.as<int32_t>() : nullptr;

    return sparse4d_bank_->UpdateAndDecode(
        feat_f32, anchor_f32, cls_f32, qual_f32, tid_i32,
        param.lidar2ego_rot, param.lidar2ego_trans, out_boxes);
}

void BEVDet::ComputeCurr2AdjTransformHost(const Eigen::Quaternion<float> &curr_ego2global_rot,
                                          const Eigen::Quaternion<float> &adj_ego2global_rot,
                                          const Eigen::Translation3f &curr_ego2global_trans,
                                          const Eigen::Translation3f &adj_ego2global_trans,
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

    Eigen::Matrix3f currgrid2adjgrid = gridbev2egobev.inverse() * currEgo2adjEgo_2d * gridbev2egobev;
    Eigen::Matrix3f row_major = currgrid2adjgrid.transpose();
    std::memcpy(transform_host, row_major.data(), static_cast<size_t>(transform_size) * sizeof(float));
}

Status BEVDet::UpdateSceneCalibration(const camParams &param) {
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
    if (!changed) {
        for (int i = 0; i < N_img; ++i) {
            if ((cams_intrin[i] - param.cams_intrin[i]).cwiseAbs().maxCoeff() > 1e-4f ||
                (cams2ego_rot[i].matrix() - norm_rots[i].matrix()).cwiseAbs().maxCoeff() > 1e-4f ||
                (cams2ego_trans[i].translation() - param.cams2ego_trans[i].translation()).cwiseAbs().maxCoeff() > 1e-4f) {
                changed = true;
                break;
            }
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

    // Compute new LSS geometry into temporaries and validate profile bounds BEFORE mutating any state!
    std::vector<int> ranks_bev_vec, ranks_depth_vec, ranks_feat_vec;
    std::vector<int> interval_starts_vec, interval_lengths_vec;
    int new_valid_feat = 0, new_unique_bev = 0;
    TRT_RETURN_IF_ERROR(ComputeViewTransformer(
        param.cams_intrin, norm_rots, param.cams2ego_trans,
        ranks_bev_vec, ranks_depth_vec, ranks_feat_vec,
        interval_starts_vec, interval_lengths_vec,
        new_valid_feat, new_unique_bev));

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

    // Synchronize stream and invalidate all graphs BEFORE resizing / overwriting device buffers!
    InvalidateGraphsLocked();

    auto update_1d_int = [&](const std::string &name, const std::vector<int> &vec) -> Status {
        if (!buffer_map.count(name)) return Status::Ok();
        int idx = buffer_map[name];
        size_t bytes = vec.size() * sizeof(int);
        TRT_RETURN_IF_ERROR(trt_buffers_[idx].Reserve(bytes, false));
        if (!trt_context->setInputShape(name.c_str(), nvinfer1::Dims{1, {static_cast<int64_t>(vec.size())}})) {
            return Status::IncompatibleEngine("setInputShape failed during calibration update for '" + name + "'");
        }
        if (!trt_context->setTensorAddress(name.c_str(), trt_buffers_[idx].data())) {
            return Status::TensorRtError("setTensorAddress failed during calibration update for '" + name + "'");
        }
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(trt_buffers_[idx].data(), vec.data(), bytes,
                                                 cudaMemcpyHostToDevice, infer_stream));
        return Status::Ok();
    };

    TRT_RETURN_IF_ERROR(update_1d_int("ranks_bev", ranks_bev_vec));
    TRT_RETURN_IF_ERROR(update_1d_int("ranks_depth", ranks_depth_vec));
    TRT_RETURN_IF_ERROR(update_1d_int("ranks_feat", ranks_feat_vec));
    TRT_RETURN_IF_ERROR(update_1d_int("interval_starts", interval_starts_vec));
    TRT_RETURN_IF_ERROR(update_1d_int("interval_lengths", interval_lengths_vec));

    cams_intrin = param.cams_intrin;
    cams2ego_rot = std::move(norm_rots);
    cams2ego_trans = param.cams2ego_trans;
    valid_feat_num = new_valid_feat;
    unique_bev_num = new_unique_bev;
    calib_initialized_ = true;

    if (buffer_map.count("cam_params") || buffer_map.count("mlp_input")) {
        int cp_idx = buffer_map.count("cam_params") ? buffer_map["cam_params"] : buffer_map["mlp_input"];
        TRT_RETURN_IF_ERROR(cam_params_pinned_.Reserve(static_cast<size_t>(N_img * cam_params_size) * sizeof(float)));
        InitCamParams(cams2ego_rot, cams2ego_trans, cams_intrin);
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            trt_buffers_[cp_idx].data(), cam_params_pinned_.data(),
            std::min(trt_buffers_[cp_idx].size(), cam_params_pinned_.size()),
            cudaMemcpyHostToDevice, infer_stream));
    }

    // Reset temporal/stereo history on calibration change to prevent misaligned feature fusion
    if (adj_frame_ptr) adj_frame_ptr->reset();
    if (stereo_frame_ptr) stereo_frame_ptr->reset();
    has_last_timestamp_ = false;
    last_timestamp_us_ = 0;

    TRT_LOG_INFO("BEVDet", "Updated calibration for scene '%s' (valid_feat=%d, unique_bev=%d)",
                 param.scene_token.c_str(), valid_feat_num, unique_bev_num);
    return Status::Ok();
}

Status BEVDet::UpdateCalibration(const std::vector<trt_bev_occ::CameraCalib> &calibs) {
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

Status BEVDet::ExecuteTrtGraph(cudaStream_t stream, bool allow_graph, bool &out_graph_used) {
    out_graph_used = false;
    auto run_direct = [&]() -> Status {
        if (!trt_context->enqueueV3(stream)) {
            return Status::TensorRtError("TensorRT enqueueV3 returned false");
        }
        TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());
        return Status::Ok();
    };

    if (!opts_.enable_cuda_graph || !allow_graph || graph_capture_failed_) {
        return run_direct();
    }

    if (!graph_captured) {
        // First execution initializes any lazy TensorRT resources outside capture
        TRT_RETURN_IF_ERROR(run_direct());
        TRT_RETURN_IF_CUDA_ERROR(cudaStreamSynchronize(stream));

        cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) {
            TRT_LOG_WARN("BEVDet", "CUDA Graph begin capture failed (%s); falling back to enqueueV3",
                         cudaGetErrorString(err));
            graph_capture_failed_ = true;
            return Status::Ok();
        }
        bool enq_ok = trt_context->enqueueV3(stream);
        cudaError_t end_err = cudaStreamEndCapture(stream, &infer_graph);
        if (!enq_ok || end_err != cudaSuccess || !infer_graph) {
            if (infer_graph) { cudaGraphDestroy(infer_graph); infer_graph = nullptr; }
            TRT_LOG_WARN("BEVDet", "CUDA Graph capture failed (enq=%d, err=%s); falling back to enqueueV3",
                         enq_ok ? 1 : 0, cudaGetErrorString(end_err));
            graph_capture_failed_ = true;
            return Status::Ok();
        }
        cudaError_t inst_err = cudaGraphInstantiate(&infer_graph_exec, infer_graph, nullptr, nullptr, 0);
        if (inst_err != cudaSuccess || !infer_graph_exec) {
            if (infer_graph_exec) { cudaGraphExecDestroy(infer_graph_exec); infer_graph_exec = nullptr; }
            if (infer_graph) { cudaGraphDestroy(infer_graph); infer_graph = nullptr; }
            TRT_LOG_WARN("BEVDet", "CUDA Graph instantiate failed (%s); falling back to enqueueV3",
                         cudaGetErrorString(inst_err));
            graph_capture_failed_ = true;
            return Status::Ok();
        }
        graph_captured = true;
        return Status::Ok();
    }

    TRT_RETURN_IF_CUDA_ERROR(cudaGraphLaunch(infer_graph_exec, stream));
    out_graph_used = true;
    return Status::Ok();
}

Status BEVDet::DoInferSensor(const SensorBatchInput &sensor_batch,
                             const camParams &param,
                             const uint64_t *cam_timestamps_us,
                             trt_bev_occ::PerceptionOutput *host_out,
                             trt_bev_occ::DeviceOutputView *dev_out,
                             cudaStream_t caller_stream) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    auto fail = [&](const Status& s) -> Status {
        frames_failed_++;
        return s;
    };

    if (!init_status_.ok()) return fail(init_status_);
    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return fail(dev_guard.status());

    TRT_NVTX_SCOPE("BEVDet::DoInferSensor");
    auto wall_t0 = steady_clock::now();

    if (sensor_batch.num_cams != N_img) {
        return fail(Status::InvalidArgument(
            "FrameInput::num_cams (" + std::to_string(sensor_batch.num_cams) +
            ") != engine Ncams (" + std::to_string(N_img) + ")"));
    }

    // Validate ego pose finite & normalized
    Eigen::Quaternion<float> ego_rot_norm;
    if (!ValidateAndNormalizeQuat(param.ego2global_rot, ego_rot_norm) ||
        !IsFiniteVec3f(param.ego2global_trans.translation())) {
        return fail(Status::InvalidArgument("Invalid or non-finite ego_pose"));
    }

    // Camera validity & timestamp skew guards
    int valid_cams = 0;
    uint64_t min_ts = UINT64_MAX;
    uint64_t max_ts = 0;
    int ts_count = 0;
    for (int k = 0; k < sensor_batch.num_cams; ++k) {
        if (sensor_batch.valid_mask[k]) {
            valid_cams++;
            if (cam_timestamps_us && cam_timestamps_us[k] > 0) {
                min_ts = std::min(min_ts, cam_timestamps_us[k]);
                max_ts = std::max(max_ts, cam_timestamps_us[k]);
                ts_count++;
            }
        }
    }
    total_dropped_cams_ += static_cast<uint64_t>(sensor_batch.num_cams - valid_cams);
    uint64_t max_skew_us = (ts_count >= 2 && max_ts >= min_ts) ? (max_ts - min_ts) : 0;

    if (opts_.min_valid_cams > 0 && valid_cams < opts_.min_valid_cams) {
        return fail(Status::InvalidArgument(
            "Valid camera count (" + std::to_string(valid_cams) +
            ") below min_valid_cams (" + std::to_string(opts_.min_valid_cams) + ")"));
    }
    if (opts_.max_cam_skew_us > 0 && max_skew_us > opts_.max_cam_skew_us) {
        return fail(Status::InvalidArgument(
            "Camera timestamp skew (" + std::to_string(max_skew_us) +
            " us) exceeds max_cam_skew_us (" + std::to_string(opts_.max_cam_skew_us) + " us)"));
    }

    // Dynamic calibration update (and check calibration initialized!)
    {
        Status cal_st = UpdateSceneCalibration(param);
        if (!cal_st.ok()) return fail(cal_st);
    }
    if (!calib_initialized_) {
        return fail(Status::NotInitialized(
            "Camera calibrations not initialized; provide EngineConfig::initial_calibs, "
            "call UpdateCalibration(), or supply FrameInput::cam_calibs"));
    }

    // Temporal discontinuity / timestamp gap safety guard
    bool temporal_reset = false;
    if ((use_adj || use_stereo) && param.timestamp > 0) {
        if (has_last_timestamp_) {
            bool backward = (param.timestamp < last_timestamp_us_);
            bool gap_exceeded = (!backward && opts_.max_temporal_gap_us > 0 &&
                                 (param.timestamp - last_timestamp_us_) > opts_.max_temporal_gap_us);
            if (backward || gap_exceeded) {
                TRT_LOG_WARN("BEVDet", "Temporal %s detected (prev=%llu us, curr=%llu us); resetting 4D/Stereo history",
                             backward ? "backward jump" : "gap",
                             static_cast<unsigned long long>(last_timestamp_us_),
                             static_cast<unsigned long long>(param.timestamp));
                if (adj_frame_ptr) adj_frame_ptr->reset();
                if (stereo_frame_ptr) stereo_frame_ptr->reset();
                temporal_reset = true;
                temporal_resets_++;
            }
        }
        last_timestamp_us_ = param.timestamp;
        has_last_timestamp_ = true;
    }

    const bool using_external_stream = (caller_stream != nullptr);
    cudaStream_t active_stream = using_external_stream ? caller_stream : infer_stream;
    const bool copy_to_host = (host_out != nullptr);
    const bool need_sync = copy_to_host || !using_external_stream || pred_det3d;
    int staging_slot = (async_staging_slot_ ^= 1);

    if (need_sync) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_pre0_, active_stream));
    }

    {
        Status pre_st = preprocess_ptr->DoPreprocessSensor(
            sensor_batch, trt_buffers_[img_binding_idx].data(), active_stream);
        if (!pre_st.ok()) return fail(pre_st);
    }

    if (need_sync) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_pre1_, active_stream));
    }

    if (use_adj) {
        Status st = GetAdjBEVFeature(param.scene_token, ego_rot_norm, param.ego2global_trans,
                                     active_stream, staging_slot);
        if (!st.ok()) return fail(st);
    }
    if (use_stereo) {
        Status st = GetStereoInputs(param.scene_token, ego_rot_norm, param.ego2global_trans,
                                    active_stream, staging_slot);
        if (!st.ok()) return fail(st);
    }
    if (use_sparse4d) {
        bool s4d_reset = false;
        Status st = PrepareSparse4DInputs(param, ego_rot_norm, active_stream, staging_slot, s4d_reset);
        if (!st.ok()) return fail(st);
        if (s4d_reset) {
            temporal_reset = true;
            temporal_resets_++;
        }
    }

    bool graph_used = false;
    {
        Status trt_st = ExecuteTrtGraph(active_stream, !using_external_stream, graph_used);
        if (!trt_st.ok()) return fail(trt_st);
    }

    if (need_sync) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_trt1_, active_stream));
    }

    // Save current temporal/stereo features into ring buffers
    if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
        Status st = adj_frame_ptr->saveFrameBuffer(
            trt_buffers_[buffer_map["curr_bevfeat"]].data(),
            param.scene_token, ego_rot_norm, param.ego2global_trans, active_stream);
        if (!st.ok()) return fail(st);
    }
    if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
        Status st = stereo_frame_ptr->saveFrameBuffer(
            trt_buffers_[buffer_map["curr_stereo_feat"]].data(),
            param.scene_token, ego_rot_norm, param.ego2global_trans, active_stream);
        if (!st.ok()) return fail(st);
    }

    // OCC pack (+ optional host D2H) & Panoptic instance clustering
    const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && buffer_map.count("cls_occ_label");
    if (has_occ) {
        const int* occ_dev_ptr = trt_buffers_[buffer_map["cls_occ_label"]].as<int>();
        pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(),
                            static_cast<int>(occ_voxel_num), active_stream);
        cudaError_t kerr = cudaGetLastError();
        if (kerr != cudaSuccess) return fail(StatusFromCuda(kerr, __FILE__, __LINE__));
        if (copy_to_host && occ_label_u8_host_.data()) {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                occ_label_u8_host_.data(), occ_label_u8_dev_.data(),
                occ_voxel_num * sizeof(uint8_t), cudaMemcpyDeviceToHost, active_stream));
        }
    }

    if (pred_panoptic && panoptic_post_ptr && has_occ && !occ_inst_id_dev_.empty()) {
        int ctr_idx = buffer_map["inst_center"];
        int off_idx = buffer_map["inst_offset"];
        nvinfer1::Dims ctr_dim = trt_context->getTensorShape("inst_center");
        int ctr_c = (ctr_dim.nbDims >= 2 && ctr_dim.d[1] > 0) ? static_cast<int>(ctr_dim.d[1]) : 1;
        Status pst = panoptic_post_ptr->Run(
            occ_label_u8_dev_.as<uint8_t>(),
            trt_buffers_[ctr_idx].data(),
            trt_engine->getTensorDataType("inst_center") == nvinfer1::DataType::kHALF, ctr_c,
            trt_buffers_[off_idx].data(),
            trt_engine->getTensorDataType("inst_offset") == nvinfer1::DataType::kHALF,
            occ_inst_id_dev_.as<int32_t>(), active_stream);
        if (!pst.ok()) return fail(pst);
        if (copy_to_host && occ_inst_id_host_.data()) {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                occ_inst_id_host_.data(), occ_inst_id_dev_.data(),
                occ_voxel_num * sizeof(int32_t), cudaMemcpyDeviceToHost, active_stream));
        }
    }

    std::vector<Box> raw_boxes;
    if (use_sparse4d) {
        Status dst = DecodeSparse4DOutputs(param, active_stream, raw_boxes);
        if (!dst.ok()) return fail(dst);
    } else if (pred_det3d && postprocess_ptr) {
        Status dst = postprocess_ptr->DoPostprocess(
            post_buffer_vec_.data(), raw_boxes, det3d_output_fp16, active_stream);
        if (!dst.ok()) return fail(dst);
    }

    if (need_sync) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_post1_, active_stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_sync_, active_stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(ev_sync_));
    }

    trt_bev_occ::InferenceMetrics metrics;
    if (need_sync) {
        cudaEventElapsedTime(&metrics.preprocess_ms, ev_pre0_, ev_pre1_);
        cudaEventElapsedTime(&metrics.trt_ms, ev_pre1_, ev_trt1_);
        cudaEventElapsedTime(&metrics.postprocess_ms, ev_trt1_, ev_post1_);
    }
    auto wall_t1 = steady_clock::now();
    metrics.total_ms = static_cast<float>(duration<double, std::milli>(wall_t1 - wall_t0).count());
    metrics.valid_cams = valid_cams;
    metrics.max_cam_skew_us = max_skew_us;
    metrics.temporal_reset = temporal_reset;
    metrics.cuda_graph_used = graph_used;

    auto convert_boxes = [&](std::vector<trt_bev_occ::Detection3D>& dst) {
        dst.clear();
        dst.reserve(raw_boxes.size());
        for (const auto& b : raw_boxes) {
            trt_bev_occ::Detection3D d;
            d.x = b.x; d.y = b.y; d.z = b.z;
            d.l = b.l; d.w = b.w; d.h = b.h;
            d.yaw = b.r; d.vx = b.vx; d.vy = b.vy;
            d.score = b.score; d.label = b.label;
            d.track_id = b.track_id;
            dst.push_back(d);
        }
    };

    // Atomic copy of host outputs WHILE infer_mtx_ is still held (zero concurrent race!)
    if (host_out) {
        convert_boxes(host_out->detections);
        if (has_occ && occ_label_u8_host_.data()) {
            host_out->occ_labels.resize(occ_voxel_num);
            std::memcpy(host_out->occ_labels.data(), occ_label_u8_host_.data(), occ_voxel_num * sizeof(uint8_t));
            host_out->occ_w = bev_w;
            host_out->occ_h = bev_h;
            host_out->occ_z = occ_z;
        } else {
            host_out->occ_labels.clear();
            host_out->occ_w = host_out->occ_h = host_out->occ_z = 0;
        }
        if (pred_panoptic && panoptic_post_ptr && occ_inst_id_host_.data()) {
            host_out->panoptic_ids.resize(occ_voxel_num);
            std::memcpy(host_out->panoptic_ids.data(), occ_inst_id_host_.data(), occ_voxel_num * sizeof(int32_t));
            host_out->num_instances = panoptic_post_ptr->GetLastInstanceCount();
        } else {
            host_out->panoptic_ids.clear();
            host_out->num_instances = 0;
        }
        host_out->metrics = metrics;
    }

    if (dev_out) {
        convert_boxes(dev_out->detections);
        dev_out->occ_labels_dev = has_occ ? occ_label_u8_dev_.as<uint8_t>() : nullptr;
        dev_out->panoptic_ids_dev = (pred_panoptic && !occ_inst_id_dev_.empty())
                                        ? occ_inst_id_dev_.as<int32_t>() : nullptr;
        if (buffer_map.count("curr_bevfeat")) {
            int bi = buffer_map["curr_bevfeat"];
            dev_out->curr_bevfeat_dev = trt_buffers_[bi].data();
            dev_out->curr_bevfeat_bytes = trt_buffers_[bi].size();
        } else {
            dev_out->curr_bevfeat_dev = nullptr;
            dev_out->curr_bevfeat_bytes = 0;
        }
        dev_out->occ_w = has_occ ? bev_w : 0;
        dev_out->occ_h = has_occ ? bev_h : 0;
        dev_out->occ_z = has_occ ? occ_z : 0;
        dev_out->metrics = metrics;
    }

    frames_completed_++;
    return Status::Ok();
}

int BEVDet::DoInfer(const camsData& cam_data, std::vector<Box> &out_detections, float &cost_time, int idx) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (!init_status_.ok()) return EXIT_FAILURE;
    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return EXIT_FAILURE;
    TRT_NVTX_SCOPE("BEVDet::DoInfer");

    Status st = UpdateSceneCalibration(cam_data.param);
    if (!st.ok()) {
        TRT_LOG_ERROR("BEVDet", "DoInfer calibration update failed: %s", st.ToString().c_str());
        frames_failed_++;
        return EXIT_FAILURE;
    }

    Eigen::Quaternion<float> ego_rot_norm;
    if (!ValidateAndNormalizeQuat(cam_data.param.ego2global_rot, ego_rot_norm)) {
        ego_rot_norm = Eigen::Quaternion<float>::Identity();
    }

    auto wall_t0 = steady_clock::now();
    cudaEventRecord(ev_pre0_, infer_stream);

    st = preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
    if (!st.ok()) {
        TRT_LOG_ERROR("BEVDet", "DoInfer preprocess failed: %s", st.ToString().c_str());
        frames_failed_++;
        return EXIT_FAILURE;
    }
    cudaEventRecord(ev_pre1_, infer_stream);

    if (use_adj) {
        st = GetAdjBEVFeature(cam_data.param.scene_token, ego_rot_norm, cam_data.param.ego2global_trans, infer_stream, 0);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
    }
    if (use_stereo) {
        st = GetStereoInputs(cam_data.param.scene_token, ego_rot_norm, cam_data.param.ego2global_trans, infer_stream, 0);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
    }
    if (use_sparse4d) {
        bool s4d_reset = false;
        st = PrepareSparse4DInputs(cam_data.param, ego_rot_norm, infer_stream, 0, s4d_reset);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
        if (s4d_reset) temporal_resets_++;
    }

    bool graph_used = false;
    st = ExecuteTrtGraph(infer_stream, true, graph_used);
    if (!st.ok()) {
        TRT_LOG_ERROR("BEVDet", "DoInfer TRT execution failed: %s", st.ToString().c_str());
        frames_failed_++;
        return EXIT_FAILURE;
    }
    cudaEventRecord(ev_trt1_, infer_stream);

    if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
        st = adj_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_bevfeat"]].data(),
                                            cam_data.param.scene_token, ego_rot_norm,
                                            cam_data.param.ego2global_trans, infer_stream);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
    }
    if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
        st = stereo_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_stereo_feat"]].data(),
                                               cam_data.param.scene_token, ego_rot_norm,
                                               cam_data.param.ego2global_trans, infer_stream);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
    }

    const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && buffer_map.count("cls_occ_label");
    if (has_occ) {
        const int* occ_dev_ptr = trt_buffers_[buffer_map["cls_occ_label"]].as<int>();
        pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(),
                            static_cast<int>(occ_voxel_num), infer_stream);
        CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host_.data(), occ_label_u8_dev_.data(),
                                   occ_voxel_num * sizeof(uint8_t), cudaMemcpyDeviceToHost, infer_stream));
    }

    if (pred_panoptic && panoptic_post_ptr && has_occ && !occ_inst_id_dev_.empty()) {
        int ctr_idx = buffer_map["inst_center"];
        int off_idx = buffer_map["inst_offset"];
        nvinfer1::Dims ctr_dim = trt_context->getTensorShape("inst_center");
        int ctr_c = (ctr_dim.nbDims >= 2 && ctr_dim.d[1] > 0) ? static_cast<int>(ctr_dim.d[1]) : 1;
        st = panoptic_post_ptr->Run(
            occ_label_u8_dev_.as<uint8_t>(),
            trt_buffers_[ctr_idx].data(),
            trt_engine->getTensorDataType("inst_center") == nvinfer1::DataType::kHALF, ctr_c,
            trt_buffers_[off_idx].data(),
            trt_engine->getTensorDataType("inst_offset") == nvinfer1::DataType::kHALF,
            occ_inst_id_dev_.as<int32_t>(), infer_stream);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
        CHECK_CUDA(cudaMemcpyAsync(occ_inst_id_host_.data(), occ_inst_id_dev_.data(),
                                   occ_voxel_num * sizeof(int32_t), cudaMemcpyDeviceToHost, infer_stream));
    }

    if (use_sparse4d) {
        st = DecodeSparse4DOutputs(cam_data.param, infer_stream, out_detections);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
    } else if (pred_det3d && postprocess_ptr) {
        st = postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), out_detections, det3d_output_fp16, infer_stream);
        if (!st.ok()) { frames_failed_++; return EXIT_FAILURE; }
    }

    cudaEventRecord(ev_post1_, infer_stream);
    cudaEventRecord(ev_sync_, infer_stream);
    CHECK_CUDA(cudaEventSynchronize(ev_sync_));

    if (is_result_save && pred_occ && occ_label_u8_host_.data()) {
        SaveArrayTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt",
                     occ_label_u8_host_.as<uint8_t>(), occ_voxel_num);
        if (panoptic_post_ptr && occ_inst_id_host_.data()) {
            printf("Panoptic detected instances: %d\n", panoptic_post_ptr->GetLastInstanceCount());
            SaveArrayTxt(debug_file_save_path + "bevdet_occ_inst_result_cpu.txt",
                         occ_inst_id_host_.as<int32_t>(), occ_voxel_num);
        }
    }

    auto wall_t1 = steady_clock::now();
    float pre_t = 0.f, trt_t = 0.f, post_t = 0.f;
    cudaEventElapsedTime(&pre_t, ev_pre0_, ev_pre1_);
    cudaEventElapsedTime(&trt_t, ev_pre1_, ev_trt1_);
    cudaEventElapsedTime(&post_t, ev_trt1_, ev_post1_);
    cost_time = static_cast<float>(duration<double, std::milli>(wall_t1 - wall_t0).count());
    if (idx <= 2) {
        printf("[%d] Preprocess=%.3f ms | TRT=%.3f ms | Post=%.3f ms | Total=%.3f ms\n",
               idx + 1, pre_t, trt_t, post_t, cost_time);
    }
    frames_completed_++;
    return EXIT_SUCCESS;
}

BEVDet::~BEVDet() {
    ScopedCudaDevice dev_guard(device_id_);
    InvalidateGraphsLocked();
    for (int s = 0; s < 2; ++s) {
        if (staging_done_ev_[s]) { cudaEventDestroy(staging_done_ev_[s]); staging_done_ev_[s] = nullptr; }
    }
    if (ev_sync_) { cudaEventDestroy(ev_sync_); ev_sync_ = nullptr; }
    if (ev_post1_) { cudaEventDestroy(ev_post1_); ev_post1_ = nullptr; }
    if (ev_trt1_) { cudaEventDestroy(ev_trt1_); ev_trt1_ = nullptr; }
    if (ev_pre1_) { cudaEventDestroy(ev_pre1_); ev_pre1_ = nullptr; }
    if (ev_pre0_) { cudaEventDestroy(ev_pre0_); ev_pre0_ = nullptr; }
    if (infer_stream) { cudaStreamDestroy(infer_stream); infer_stream = nullptr; }
    // RAII buffers, postprocessors, and TensorRT handles clean up in reverse declaration order!
}

void BEVDet::Benchmark(const camsData &cam_data, int warmup, int iters, bool dump_layers) {
    if (!init_status_.ok()) return;
    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return;

    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr, e4 = nullptr;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventCreate(&e2));
    CHECK_CUDA(cudaEventCreate(&e3));
    CHECK_CUDA(cudaEventCreate(&e4));

    const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && buffer_map.count("cls_occ_label");
    const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;
    size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);

    if (use_adj) GetAdjBEVFeature(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans, infer_stream, 0);
    if (use_stereo) GetStereoInputs(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans, infer_stream, 0);
    if (use_sparse4d) {
        bool r = false;
        Eigen::Quaternion<float> eq = cam_data.param.ego2global_rot;
        if (!ValidateAndNormalizeQuat(eq, eq)) eq = Eigen::Quaternion<float>::Identity();
        PrepareSparse4DInputs(cam_data.param, eq, infer_stream, 0, r);
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        trt_context->enqueueV3(infer_stream);
        std::vector<Box> warm_boxes;
        DecodeSparse4DOutputs(cam_data.param, infer_stream, warm_boxes);
        PrepareSparse4DInputs(cam_data.param, eq, infer_stream, 0, r);
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
    }

    if (use_adj || use_stereo) {
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        trt_context->enqueueV3(infer_stream);
        if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
            adj_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_bevfeat"]].data(),
                                           cam_data.param.scene_token, cam_data.param.ego2global_rot,
                                           cam_data.param.ego2global_trans, infer_stream);
        }
        if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
            stereo_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_stereo_feat"]].data(),
                                              cam_data.param.scene_token, cam_data.param.ego2global_rot,
                                              cam_data.param.ego2global_trans, infer_stream);
        }
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
        if (use_adj) GetAdjBEVFeature(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans, infer_stream, 0);
        if (use_stereo) GetStereoInputs(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans, infer_stream, 0);
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
    }

    for (int i = 0; i < warmup; ++i) {
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        trt_context->enqueueV3(infer_stream);
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(), static_cast<int>(occ_voxel_num), infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host_.data(), occ_label_u8_dev_.data(), u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
        }
    }
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    std::vector<float> t_pre(iters), t_trt(iters), t_pack(iters), t_d2h(iters), t_total(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(e0, infer_stream));
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        CHECK_CUDA(cudaEventRecord(e1, infer_stream));
        trt_context->enqueueV3(infer_stream);
        CHECK_CUDA(cudaEventRecord(e2, infer_stream));
        if (has_occ) pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(), static_cast<int>(occ_voxel_num), infer_stream);
        CHECK_CUDA(cudaEventRecord(e3, infer_stream));
        if (has_occ) CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host_.data(), occ_label_u8_dev_.data(), u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
        CHECK_CUDA(cudaEventRecord(e4, infer_stream));
        CHECK_CUDA(cudaEventSynchronize(e4));

        CHECK_CUDA(cudaEventElapsedTime(&t_pre[i], e0, e1));
        CHECK_CUDA(cudaEventElapsedTime(&t_trt[i], e1, e2));
        CHECK_CUDA(cudaEventElapsedTime(&t_pack[i], e2, e3));
        CHECK_CUDA(cudaEventElapsedTime(&t_d2h[i], e3, e4));
        CHECK_CUDA(cudaEventElapsedTime(&t_total[i], e0, e4));
    }

    cudaGraph_t full_graph = nullptr;
    cudaGraphExec_t full_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeThreadLocal));
    preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
    trt_context->enqueueV3(infer_stream);
    if (has_occ) {
        pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(), static_cast<int>(occ_voxel_num), infer_stream);
        CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host_.data(), occ_label_u8_dev_.data(), u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
    }
    CHECK_CUDA(cudaStreamEndCapture(infer_stream, &full_graph));
    CHECK_CUDA(cudaGraphInstantiate(&full_exec, full_graph, nullptr, nullptr, 0));

    for (int i = 0; i < 10; ++i) CHECK_CUDA(cudaGraphLaunch(full_exec, infer_stream));
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    std::vector<float> t_graph(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(e0, infer_stream));
        CHECK_CUDA(cudaGraphLaunch(full_exec, infer_stream));
        CHECK_CUDA(cudaEventRecord(e4, infer_stream));
        CHECK_CUDA(cudaEventSynchronize(e4));
        CHECK_CUDA(cudaEventElapsedTime(&t_graph[i], e0, e4));
    }
    CHECK_CUDA(cudaGraphExecDestroy(full_exec));
    CHECK_CUDA(cudaGraphDestroy(full_graph));

    auto stats = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        double sum = 0.0;
        for (float x : v) sum += x;
        struct S { double mean, minv, p50, p95; };
        return S{sum / v.size(), v.front(), v[v.size() / 2], v[size_t(v.size() * 0.95)]};
    };
    auto s_pre = stats(t_pre), s_trt = stats(t_trt), s_pack = stats(t_pack), s_d2h = stats(t_d2h);
    auto s_tot = stats(t_total), s_grp = stats(t_graph);

    printf("\n================ Benchmark TRT %d.%d (%d warmup, %d iters) ================\n",
           NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, warmup, iters);
    printf("[BENCH] Img Binding Type         : %s (%zu bytes)\n",
           dataTypeToString(trt_engine->getTensorDataType(img_tensor_name_.c_str())).c_str(),
           trt_buffers_[img_binding_idx].size());
    printf("[BENCH] Preprocess (zero-copy)   : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", s_pre.mean, s_pre.minv, s_pre.p50, s_pre.p95);
    printf("[BENCH] TRT Engine (enqueueV3)   : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", s_trt.mean, s_trt.minv, s_trt.p50, s_trt.p95);
    if (has_occ) {
        printf("[BENCH] Postprocess Pack (u8)    : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", s_pack.mean, s_pack.minv, s_pack.p50, s_pack.p95);
        printf("[BENCH] Postprocess D2H (%.2fMB) : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n", u8_bytes / 1e6, s_d2h.mean, s_d2h.minv, s_d2h.p50, s_d2h.p95);
    }
    if (use_sparse4d && sparse4d_bank_) {
        std::vector<Box> det_boxes;
        auto d0 = steady_clock::now();
        const int det_iters = 20;
        for (int i = 0; i < det_iters; ++i) {
            det_boxes.clear();
            DecodeSparse4DOutputs(cam_data.param, infer_stream, det_boxes);
        }
        auto d1 = steady_clock::now();
        printf("[BENCH] Postprocess Sparse4D     : mean=%.3f ms (%zu tracked boxes, D2H+Bank+Decode)\n",
               duration<double, std::milli>(d1 - d0).count() / det_iters, det_boxes.size());
    } else if (pred_det3d && postprocess_ptr) {
        std::vector<Box> det_boxes;
        auto d0 = steady_clock::now();
        const int det_iters = 20;
        for (int i = 0; i < det_iters; ++i) {
            det_boxes.clear();
            postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), det_boxes, det3d_output_fp16, infer_stream);
        }
        auto d1 = steady_clock::now();
        printf("[BENCH] Postprocess Det3D (CUB)  : mean=%.3f ms (%zu boxes, %s, zero-alloc)\n",
               duration<double, std::milli>(d1 - d0).count() / det_iters,
               det_boxes.size(), det3d_output_fp16 ? "FP16" : "FP32");
    }
    printf("[BENCH] GPU Pipeline (enqueueV3) : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_tot.mean, s_tot.minv, s_tot.p50, s_tot.p95, 1000.0 / s_tot.mean);
    printf("[BENCH] GPU Pipeline (CUDA Graph): mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_grp.mean, s_grp.minv, s_grp.p50, s_grp.p95, 1000.0 / s_grp.mean);

    if (dump_layers) {
        const int prof_iters = 20;
        LayerProfiler profiler;
        TrtUniquePtr<nvinfer1::IExecutionContext> prof_ctx(trt_engine->createExecutionContext());
        if (prof_ctx) {
            for (size_t i = 0; i < tensor_names_.size(); ++i) {
                const char* tname = tensor_names_[i].c_str();
                if (trt_engine->getTensorIOMode(tname) == nvinfer1::TensorIOMode::kINPUT) {
                    prof_ctx->setInputShape(tname, trt_context->getTensorShape(tname));
                }
                prof_ctx->setTensorAddress(tname, trt_buffers_[i].data());
            }
            prof_ctx->setProfiler(&profiler);
            profiler.enabled = true;
            for (int i = 0; i < prof_iters; ++i) prof_ctx->enqueueV3(infer_stream);
            CHECK_CUDA(cudaStreamSynchronize(infer_stream));
            profiler.enabled = false;
            prof_ctx.reset();
        }

        std::vector<std::pair<float, std::string>> sorted_layers;
        float sum_layers = 0.f, sum_reformat = 0.f, sum_bevpool = 0.f, sum_conv = 0.f, sum_head = 0.f, sum_other = 0.f;
        for (const auto& name : profiler.order) {
            const auto& e = profiler.records[name];
            float avg = e.total_ms / e.count;
            sum_layers += avg;
            sorted_layers.push_back({avg, name});
            if (name.find("bev_pool") != std::string::npos || name.find("BEVPool") != std::string::npos) sum_bevpool += avg;
            else if (name.find("Reformat") != std::string::npos || name.find("reformat") != std::string::npos) sum_reformat += avg;
            else if (name.find("FusedOccHead") != std::string::npos || name.find("StereoCostVolume") != std::string::npos ||
                     name.find("DeformableAttentionAggr") != std::string::npos) sum_head += avg;
            else if (name.find("Conv") != std::string::npos || name.find("conv") != std::string::npos || name.find("Cask") != std::string::npos) sum_conv += avg;
            else sum_other += avg;
        }
        std::sort(sorted_layers.begin(), sorted_layers.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        if (sum_layers > 0.f) {
            printf("\n----------- TRT Layer Profile (avg over %d iters, sum=%.3f ms) -----------\n", prof_iters, sum_layers);
            printf("  Summary: Conv=%.3f (%.1f%%) | BEVPoolV2=%.3f (%.1f%%) | CustomPlugin=%.3f (%.1f%%) | Reformat=%.3f (%.1f%%) | Other=%.3f (%.1f%%)\n",
                   sum_conv, sum_conv / sum_layers * 100.f,
                   sum_bevpool, sum_bevpool / sum_layers * 100.f,
                   sum_head, sum_head / sum_layers * 100.f,
                   sum_reformat, sum_reformat / sum_layers * 100.f,
                   sum_other, sum_other / sum_layers * 100.f);
            printf("  Top 10 Slowest Layers:\n");
            for (size_t i = 0; i < std::min<size_t>(10, sorted_layers.size()); ++i) {
                printf("    %2zu. %6.3f ms (%5.1f%%)  %s\n",
                       i + 1, sorted_layers[i].first, sorted_layers[i].first / sum_layers * 100.f,
                       sorted_layers[i].second.c_str());
            }
        }
        printf("===================================================================\n\n");
    }

    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaEventDestroy(e2));
    CHECK_CUDA(cudaEventDestroy(e3));
    CHECK_CUDA(cudaEventDestroy(e4));
}

int BEVDet::GetSafeCropTop() const {
    if (!preprocess_ptr || preprocess_ptr->offset_h <= 0.0f) return 0;
    float min_src_y = (preprocess_ptr->sampling_mode == SamplingMode::kBilinear)
                          ? (0.5f / preprocess_ptr->resize_radio + preprocess_ptr->offset_h - 0.5f)
                          : preprocess_ptr->offset_h;
    int raw_top = static_cast<int>(std::floor(min_src_y));
    int aligned = (raw_top / 16) * 16;
    return (aligned > 0 && aligned < src_img_h) ? aligned : 0;
}

Status BEVDet::PrepareSlotGraph(int slot, const uchar* imgs_dev, uint8_t* occ_u8_host, int src_y_offset) {
    if (slot != 0 && slot != 1) return Status::InvalidArgument("PrepareSlotGraph: slot must be 0 or 1");
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (!init_status_.ok()) return init_status_;
    ScopedCudaDevice dev_guard(device_id_);
    TRT_RETURN_IF_ERROR(dev_guard.status());

    if (infer_stream) cudaStreamSynchronize(infer_stream);

    slot_imgs_dev[slot] = imgs_dev;
    slot_occ_host[slot] = occ_u8_host;
    slot_src_y_offset[slot] = src_y_offset;

    if (slot_graph_exec[slot]) { cudaGraphExecDestroy(slot_graph_exec[slot]); slot_graph_exec[slot] = nullptr; }
    if (slot_graph[slot]) { cudaGraphDestroy(slot_graph[slot]); slot_graph[slot] = nullptr; }
    slot_graph_ready[slot] = false;

    const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && occ_u8_host && buffer_map.count("cls_occ_label");
    size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);
    const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;
    const bool has_pan = pred_panoptic && panoptic_post_ptr && has_occ && !occ_inst_id_dev_.empty();

    auto run_slot_body = [&]() -> Status {
        TRT_RETURN_IF_ERROR(preprocess_ptr->DoPreprocess(
            imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream, src_y_offset));
        if (!trt_context->enqueueV3(infer_stream)) {
            return Status::TensorRtError("TensorRT enqueueV3 failed in slot graph");
        }
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(),
                                static_cast<int>(occ_voxel_num), infer_stream);
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(occ_u8_host, occ_label_u8_dev_.data(),
                                                     u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
        }
        if (has_pan) {
            int ctr_idx = buffer_map["inst_center"];
            int off_idx = buffer_map["inst_offset"];
            nvinfer1::Dims ctr_dim = trt_context->getTensorShape("inst_center");
            int ctr_c = (ctr_dim.nbDims >= 2 && ctr_dim.d[1] > 0) ? static_cast<int>(ctr_dim.d[1]) : 1;
            TRT_RETURN_IF_ERROR(panoptic_post_ptr->Run(
                occ_label_u8_dev_.as<uint8_t>(),
                trt_buffers_[ctr_idx].data(),
                trt_engine->getTensorDataType("inst_center") == nvinfer1::DataType::kHALF, ctr_c,
                trt_buffers_[off_idx].data(),
                trt_engine->getTensorDataType("inst_offset") == nvinfer1::DataType::kHALF,
                occ_inst_id_dev_.as<int32_t>(), infer_stream));
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(occ_inst_id_host_.data(), occ_inst_id_dev_.data(),
                                                     occ_voxel_num * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, infer_stream));
        }
        return Status::Ok();
    };

    // Warmup once prior to capture
    TRT_RETURN_IF_ERROR(run_slot_body());
    TRT_RETURN_IF_CUDA_ERROR(cudaStreamSynchronize(infer_stream));

    if (opts_.enable_cuda_graph) {
        cudaError_t berr = cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeThreadLocal);
        if (berr == cudaSuccess) {
            Status body_st = run_slot_body();
            cudaError_t eerr = cudaStreamEndCapture(infer_stream, &slot_graph[slot]);
            if (body_st.ok() && eerr == cudaSuccess && slot_graph[slot]) {
                cudaError_t ierr = cudaGraphInstantiate(&slot_graph_exec[slot], slot_graph[slot], nullptr, nullptr, 0);
                if (ierr != cudaSuccess) {
                    if (slot_graph_exec[slot]) { cudaGraphExecDestroy(slot_graph_exec[slot]); slot_graph_exec[slot] = nullptr; }
                    cudaGraphDestroy(slot_graph[slot]);
                    slot_graph[slot] = nullptr;
                    TRT_LOG_WARN("BEVDet", "Slot %d graph instantiate failed (%s); using direct enqueue",
                                 slot, cudaGetErrorString(ierr));
                }
            } else {
                if (slot_graph[slot]) { cudaGraphDestroy(slot_graph[slot]); slot_graph[slot] = nullptr; }
                TRT_LOG_WARN("BEVDet", "Slot %d graph capture failed; using direct enqueue", slot);
            }
        }
    }
    slot_graph_ready[slot] = true;
    return Status::Ok();
}

Status BEVDet::LaunchSlotAsync(int slot, cudaEvent_t done_event, const TemporalPoseInfo* pose) {
    if ((slot != 0 && slot != 1) || !slot_graph_ready[slot]) {
        return Status::NotInitialized("Slot graph not prepared");
    }
    ScopedCudaDevice dev_guard(device_id_);
    TRT_RETURN_IF_ERROR(dev_guard.status());
    TRT_NVTX_SCOPE_COLOR("BEVDet::LaunchSlotAsync", 0xFF4285F4u);

    TemporalPoseInfo default_pose;
    const TemporalPoseInfo& cur_pose = pose ? *pose : default_pose;

    // Upload per-frame temporal/stereo/sparse4d history using THIS slot's dedicated pinned staging buffer!
    if (use_adj) {
        TRT_RETURN_IF_ERROR(GetAdjBEVFeature(cur_pose.scene_token, cur_pose.ego2global_rot,
                                             cur_pose.ego2global_trans, infer_stream, slot));
    }
    if (use_stereo) {
        TRT_RETURN_IF_ERROR(GetStereoInputs(cur_pose.scene_token, cur_pose.ego2global_rot,
                                            cur_pose.ego2global_trans, infer_stream, slot));
    }
    if (use_sparse4d) {
        s4d_last_slot_param_.N_img = N_img;
        s4d_last_slot_param_.scene_token = cur_pose.scene_token;
        s4d_last_slot_param_.ego2global_rot = cur_pose.ego2global_rot;
        s4d_last_slot_param_.ego2global_trans = cur_pose.ego2global_trans;
        s4d_last_slot_param_.lidar2ego_rot = cur_pose.lidar2ego_rot;
        s4d_last_slot_param_.lidar2ego_trans = cur_pose.lidar2ego_trans;
        s4d_last_slot_param_.timestamp = cur_pose.timestamp_us;
        bool s4d_reset = false;
        Eigen::Quaternion<float> eq = cur_pose.ego2global_rot;
        if (!ValidateAndNormalizeQuat(eq, eq)) eq = Eigen::Quaternion<float>::Identity();
        TRT_RETURN_IF_ERROR(PrepareSparse4DInputs(s4d_last_slot_param_, eq, infer_stream, slot, s4d_reset));
    }

    if (slot_graph_exec[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaGraphLaunch(slot_graph_exec[slot], infer_stream));
    } else {
        const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && slot_occ_host[slot] && buffer_map.count("cls_occ_label");
        size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);
        const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;
        TRT_RETURN_IF_ERROR(preprocess_ptr->DoPreprocess(
            slot_imgs_dev[slot], trt_buffers_[img_binding_idx].data(),
            infer_stream, slot_src_y_offset[slot]));
        if (!trt_context->enqueueV3(infer_stream)) {
            return Status::TensorRtError("TensorRT enqueueV3 failed in LaunchSlotAsync");
        }
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(),
                                static_cast<int>(occ_voxel_num), infer_stream);
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(slot_occ_host[slot], occ_label_u8_dev_.data(),
                                                     u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
        }
        if (pred_panoptic && panoptic_post_ptr && has_occ && !occ_inst_id_dev_.empty()) {
            int ctr_idx = buffer_map["inst_center"];
            int off_idx = buffer_map["inst_offset"];
            nvinfer1::Dims ctr_dim = trt_context->getTensorShape("inst_center");
            int ctr_c = (ctr_dim.nbDims >= 2 && ctr_dim.d[1] > 0) ? static_cast<int>(ctr_dim.d[1]) : 1;
            TRT_RETURN_IF_ERROR(panoptic_post_ptr->Run(
                occ_label_u8_dev_.as<uint8_t>(),
                trt_buffers_[ctr_idx].data(),
                trt_engine->getTensorDataType("inst_center") == nvinfer1::DataType::kHALF, ctr_c,
                trt_buffers_[off_idx].data(),
                trt_engine->getTensorDataType("inst_offset") == nvinfer1::DataType::kHALF,
                occ_inst_id_dev_.as<int32_t>(), infer_stream));
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(occ_inst_id_host_.data(), occ_inst_id_dev_.data(),
                                                     occ_voxel_num * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, infer_stream));
        }
    }

    if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
        TRT_RETURN_IF_ERROR(adj_frame_ptr->saveFrameBuffer(
            trt_buffers_[buffer_map["curr_bevfeat"]].data(),
            cur_pose.scene_token, cur_pose.ego2global_rot, cur_pose.ego2global_trans, infer_stream));
    }
    if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
        TRT_RETURN_IF_ERROR(stereo_frame_ptr->saveFrameBuffer(
            trt_buffers_[buffer_map["curr_stereo_feat"]].data(),
            cur_pose.scene_token, cur_pose.ego2global_rot, cur_pose.ego2global_trans, infer_stream));
    }

    if (done_event) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(done_event, infer_stream));
    }
    cudaError_t q = cudaStreamQuery(infer_stream);
    if (q != cudaSuccess && q != cudaErrorNotReady) {
        return StatusFromCuda(q, __FILE__, __LINE__);
    }
    return Status::Ok();
}

Status BEVDet::DecodeSlotDet3D(std::vector<Box> &out_detections) {
    ScopedCudaDevice dev_guard(device_id_);
    TRT_RETURN_IF_ERROR(dev_guard.status());
    if (use_sparse4d) {
        return DecodeSparse4DOutputs(s4d_last_slot_param_, infer_stream, out_detections);
    }
    if (pred_det3d && postprocess_ptr) {
        return postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), out_detections, det3d_output_fp16, infer_stream);
    }
    out_detections.clear();
    return Status::Ok();
}

void BEVDet::SyncInferStream() {
    ScopedCudaDevice dev_guard(device_id_);
    if (infer_stream) CHECK_CUDA(cudaStreamSynchronize(infer_stream));
}

void BEVDet::SaveOccLabel(const uint8_t* occ_u8_host) {
    if (is_result_save && pred_occ && occ_u8_host) {
        SaveArrayTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt",
                     occ_u8_host, occ_voxel_num);
    }
}
