#include "bevdet.h"
#include "nvtx_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>

using std::chrono::duration;
using std::chrono::steady_clock;
using trt_bev_occ::EngineManifest;
using trt_bev_occ::ManifestPolicy;
using trt_bev_occ::ScopedCudaDevice;
using trt_bev_occ::SdkSamplingMode;
using trt_bev_occ::Status;
using trt_bev_occ::StatusFromCuda;
using trt_bev_occ::detail::DimsVolume;
using trt_bev_occ::detail::HasDynamicDim;
using trt_bev_occ::detail::IsFiniteMatrix3f;
using trt_bev_occ::detail::IsFiniteVec3f;
using trt_bev_occ::detail::ValidateAndNormalizeQuat;

namespace {

void PrintDim(const nvinfer1::Dims& dim) {
    for (int i = 0; i < dim.nbDims; ++i) {
        printf("%lld%c", static_cast<long long>(dim.d[i]), i == dim.nbDims - 1 ? '\n' : ' ');
    }
}

template <typename T>
void SaveArrayTxt(const std::string& path, const T* data, size_t n) {
    if (!data || n == 0) return;
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        TRT_LOG_WARN("BEVDet", "Cannot open output txt file: %s", path.c_str());
        return;
    }
    for (size_t i = 0; i < n; ++i) out << static_cast<long long>(data[i]) << '\n';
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

}  // namespace

BEVDet::BEVDet(const std::string& config_file, int n_img,
               std::vector<Eigen::Matrix3f> _cams_intrin,
               std::vector<Eigen::Quaternion<float>> _cams2ego_rot,
               std::vector<Eigen::Translation3f> _cams2ego_trans,
               const std::string& engine_file,
               const BEVDetRuntimeOptions& opts)
    : opts_(opts),
      device_id_(opts.device_id),
      is_result_save(opts.is_result_save),
      debug_file_save_path(opts.debug_file_save_path),
      cams_intrin(std::move(_cams_intrin)),
      cams2ego_rot(std::move(_cams2ego_rot)),
      cams2ego_trans(std::move(_cams2ego_trans)) {
    InitializeInternal(config_file, n_img, engine_file);
}

BEVDet::BEVDet(const std::string& config_file, int n_img,
               std::vector<Eigen::Matrix3f> _cams_intrin,
               std::vector<Eigen::Quaternion<float>> _cams2ego_rot,
               std::vector<Eigen::Translation3f> _cams2ego_trans,
               const std::string& engine_file,
               YAML::Node& config, int device_id, bool verify_manifest)
    : BEVDet(config_file, n_img,
             std::move(_cams_intrin), std::move(_cams2ego_rot), std::move(_cams2ego_trans),
             engine_file, OptionsFromLegacyYaml(config, device_id, verify_manifest)) {}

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
}

void BEVDet::InitializeInternal(const std::string& config_file, int n_img, const std::string& engine_file) {
    TRT_NVTX_SCOPE("BEVDet::Init");

    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) { init_status_ = dev_guard.status(); return; }

    init_status_ = InitParams(config_file);
    if (!init_status_.ok()) return;

    if (n_img != N_img) {
        init_status_ = Status::InvalidArgument(
            "Camera count mismatch: model expects " + std::to_string(N_img) +
            " cameras, got " + std::to_string(n_img));
        return;
    }

    LSSGeometryResult init_geom;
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
            init_status_ = ComputeViewTransformer(cams_intrin, cams2ego_rot, cams2ego_trans, init_geom);
            if (!init_status_.ok()) return;
            valid_feat_num = static_cast<int>(init_geom.ranks_bev.size());
            unique_bev_num = static_cast<int>(init_geom.interval_lengths.size());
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

    if (!(init_status_ = InitEngine(engine_file)).ok()) return;
    if (!(init_status_ = MallocDeviceMemory()).ok()) return;
    if (!(init_status_ = BindAllTensorAddresses()).ok()) return;

    if (use_sparse4d) {
        if (!(init_status_ = InitSparse4DState()).ok()) return;
    } else if (pred_det3d) {
        int det_h = bev_h, det_w = bev_w;
        const int reg_idx = buffer_map.count("reg_0") ? buffer_map["reg_0"]
                          : (buffer_map.count("reg") ? buffer_map["reg"] : -1);
        if (reg_idx >= 0) {
            nvinfer1::Dims rdim = trt_context->getTensorShape(tensor_names_[reg_idx].c_str());
            if (rdim.nbDims >= 4 && rdim.d[2] > 0 && rdim.d[3] > 0) {
                det_h = static_cast<int>(rdim.d[2]);
                det_w = static_cast<int>(rdim.d[3]);
            }
        }
        const float det_x_step = (x_end - x_start) / static_cast<float>(det_w);
        const float det_y_step = (y_end - y_start) / static_cast<float>(det_h);
        TRT_LOG_INFO("BEVDet", "Det3D Head: %zu tasks, %d classes, grid=%dx%d (step=%.3f,%.3f), dtype=%s",
                     class_num_pre_task.size(), class_num, det_h, det_w, det_x_step, det_y_step,
                     det3d_output_fp16 ? "FP16" : "FP32");
        postprocess_ptr = std::make_unique<PostprocessGPU>(
            class_num, score_thresh, nms_overlap_thresh,
            nms_pre_maxnum, nms_post_maxnum, down_sample,
            det_h, det_w, det_x_step, det_y_step, x_start, y_start,
            class_num_pre_task, nms_rescale_factor, nms_thr_per_task);
        if (!postprocess_ptr->InitStatus().ok()) { init_status_ = postprocess_ptr->InitStatus(); return; }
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
            TRT_RETURN_IF_CUDA_ERROR(cudaEventCreateWithFlags(
                &staging_done_ev_[s], cudaEventDisableTiming | cudaEventBlockingSync));
        }
        return Status::Ok();
    };
    if (!(init_status_ = create_cuda_objs()).ok()) return;

    if (pred_occ) {
        if (buffer_map.count("cls_occ_label")) {
            const nvinfer1::Dims occ_dim = trt_context->getTensorShape("cls_occ_label");
            occ_voxel_num = std::max<size_t>(1, DimsVolume(occ_dim));
            if (occ_dim.nbDims >= 4 && occ_dim.d[3] > 0) occ_z = static_cast<int>(occ_dim.d[3]);
        } else {
            occ_voxel_num = static_cast<size_t>(bev_h) * static_cast<size_t>(bev_w) * static_cast<size_t>(occ_z);
        }
        if (!(init_status_ = occ_label_u8_dev_.Reserve(occ_voxel_num * sizeof(uint8_t), true)).ok()) return;
        if (!(init_status_ = occ_label_u8_host_.Reserve(occ_voxel_num * sizeof(uint8_t))).ok()) return;
    }

    if (pred_panoptic && pred_occ && buffer_map.count("inst_center") && buffer_map.count("inst_offset")) {
        panoptic_post_ptr = std::make_unique<PanopticPostprocessGPU>(
            bev_h, bev_w, occ_z, panoptic_thing_classes,
            panoptic_center_thresh, panoptic_max_instances, panoptic_max_assign_dist);
        if (!panoptic_post_ptr->InitStatus().ok()) { init_status_ = panoptic_post_ptr->InitStatus(); return; }
        if (!(init_status_ = occ_inst_id_dev_.Reserve(occ_voxel_num * sizeof(int32_t), true)).ok()) return;
        if (!(init_status_ = occ_inst_id_host_.Reserve(occ_voxel_num * sizeof(int32_t))).ok()) return;
    }

    if (use_adj && buffer_map.count("curr_bevfeat")) {
        adj_frame_ptr = std::make_unique<adjFrame>(adj_num, trt_buffers_[buffer_map["curr_bevfeat"]].size());
        if (!adj_frame_ptr->InitStatus().ok()) { init_status_ = adj_frame_ptr->InitStatus(); return; }
        for (int s = 0; s < 2; ++s) {
            if (!(init_status_ = transforms_pinned_[s].Reserve(
                      static_cast<size_t>(std::max(1, adj_num)) * transform_size * sizeof(float))).ok()) return;
            if (!(init_status_ = flag_pinned_[s].Reserve(sizeof(int32_t))).ok()) return;
        }
    }
    if (use_stereo && buffer_map.count("curr_stereo_feat")) {
        stereo_frame_ptr = std::make_unique<adjFrame>(1, trt_buffers_[buffer_map["curr_stereo_feat"]].size());
        if (!stereo_frame_ptr->InitStatus().ok()) { init_status_ = stereo_frame_ptr->InitStatus(); return; }
        for (int s = 0; s < 2; ++s) {
            if (!(init_status_ = stereo_trans_pinned_[s].Reserve(static_cast<size_t>(N_img) * 16 * sizeof(float))).ok()) return;
        }
    }

    if (buffer_map.count("cam_params") || buffer_map.count("mlp_input")) {
        if (!(init_status_ = cam_params_pinned_.Reserve(static_cast<size_t>(N_img * cam_params_size) * sizeof(float))).ok()) return;
        if (calib_initialized_) {
            const int cp_idx = buffer_map.count("cam_params") ? buffer_map["cam_params"] : buffer_map["mlp_input"];
            InitCamParams(cams2ego_rot, cams2ego_trans, cams_intrin);
            cudaError_t cerr = cudaMemcpy(trt_buffers_[cp_idx].data(), cam_params_pinned_.data(),
                                          std::min(trt_buffers_[cp_idx].size(), cam_params_pinned_.size()),
                                          cudaMemcpyHostToDevice);
            if (cerr != cudaSuccess) { init_status_ = StatusFromCuda(cerr, __FILE__, __LINE__); return; }
        }
    }

    if (calib_initialized_ && !use_sparse4d) {
        auto upload_lss = [&](const std::string& name, const std::vector<int>& vec) -> Status {
            if (!buffer_map.count(name) || vec.empty()) return Status::Ok();
            const size_t bytes = vec.size() * sizeof(int);
            if (bytes > trt_buffers_[buffer_map[name]].capacity()) {
                return Status::OutOfRange("Initial LSS tensor '" + name + "' exceeds profile capacity");
            }
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpy(trt_buffers_[buffer_map[name]].data(), vec.data(),
                                                bytes, cudaMemcpyHostToDevice));
            return Status::Ok();
        };
        if (!(init_status_ = upload_lss("ranks_bev", init_geom.ranks_bev)).ok()) return;
        if (!(init_status_ = upload_lss("ranks_depth", init_geom.ranks_depth)).ok()) return;
        if (!(init_status_ = upload_lss("ranks_feat", init_geom.ranks_feat)).ok()) return;
        if (!(init_status_ = upload_lss("interval_starts", init_geom.interval_starts)).ok()) return;
        if (!(init_status_ = upload_lss("interval_lengths", init_geom.interval_lengths)).ok()) return;
    }
}

Status BEVDet::InitParams(const std::string& config_file) {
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
        auto dc = model_config["data_config"];
        N_img = dc["Ncams"].as<int>();
        src_img_h = dc["src_size"][0].as<int>();
        src_img_w = dc["src_size"][1].as<int>();
        input_img_h = dc["input_size"][0].as<int>();
        input_img_w = dc["input_size"][1].as<int>();
        crop_h = dc["crop"][0].as<int>();
        crop_w = dc["crop"][1].as<int>();

        for (int i = 0; i < 3; ++i) {
            mean[i] = model_config["mean"][i].as<float>();
            std[i] = model_config["std"][i].as<float>();
            if (!std::isfinite(mean[i]) || !std::isfinite(std[i]) || std::fabs(std[i]) <= 1e-12f) {
                return Status::InvalidArgument("Invalid mean/std normalization parameters in YAML");
            }
        }
        down_sample = (model_config["model"] && model_config["model"]["down_sample"])
                          ? model_config["model"]["down_sample"].as<int>()
                          : (use_sparse4d ? 4 : 16);

        if (model_config["grid_config"]) {
            auto gc = model_config["grid_config"];
            depth_start = gc["depth"][0].as<float>(); depth_end = gc["depth"][1].as<float>(); depth_step = gc["depth"][2].as<float>();
            x_start = gc["x"][0].as<float>(); x_end = gc["x"][1].as<float>(); x_step = gc["x"][2].as<float>();
            y_start = gc["y"][0].as<float>(); y_end = gc["y"][1].as<float>(); y_step = gc["y"][2].as<float>();
            z_start = gc["z"][0].as<float>(); z_end = gc["z"][1].as<float>(); z_step = gc["z"][2].as<float>();
        }

        if (N_img <= 0 || N_img > kMaxSensorCams || src_img_h <= 0 || src_img_w <= 0 ||
            input_img_h <= 0 || input_img_w <= 0 || down_sample <= 0 ||
            (!use_sparse4d && (depth_step <= 0.f || x_step <= 0.f || y_step <= 0.f || z_step <= 0.f))) {
            return Status::InvalidArgument("Non-positive or out-of-range geometry parameters in model YAML");
        }

        if (use_sparse4d) {
            use_adj = use_stereo = use_sid = pred_occ = pred_panoptic = use_depth = false;
            pred_det3d = true;
            s4d_.cfg = trt_bev_occ::Sparse4DConfig{};
            if (auto sc = model_config["sparse4d"]) {
                auto read_if = [&](const char* k, auto& dst) {
                    if (sc[k]) dst = sc[k].as<std::decay_t<decltype(dst)>>();
                };
                read_if("num_anchor", s4d_.cfg.num_anchor);
                read_if("num_temp_instances", s4d_.cfg.num_temp_instances);
                read_if("embed_dims", s4d_.cfg.embed_dims);
                read_if("anchor_dims", s4d_.cfg.anchor_dims);
                read_if("num_classes", s4d_.cfg.num_classes);
                read_if("max_output_boxes", s4d_.cfg.max_output_boxes);
                read_if("confidence_decay", s4d_.cfg.confidence_decay);
                read_if("max_time_interval", s4d_.cfg.max_time_interval);
                read_if("default_time_interval", s4d_.cfg.default_time_interval);
                read_if("score_threshold", s4d_.cfg.score_threshold);
                read_if("track_threshold", s4d_.cfg.track_threshold);
                read_if("enable_tracking", s4d_.cfg.enable_tracking);
                read_if("legacy_yaw_projection", s4d_.cfg.legacy_yaw_projection);
                read_if("convert_lidar_to_ego", s4d_.cfg.convert_lidar_to_ego);
                read_if("max_det_radius", s4d_.cfg.max_det_radius);
                read_if("max_queue_length", s4d_.cfg.max_queue_length);
            }
            if (opts_.max_temporal_gap_us > 0) {
                s4d_.cfg.max_time_interval = std::min(
                    s4d_.cfg.max_time_interval,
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
                              ? model_config["model"]["bevpool_channels"].as<int>() : 64;

        if (pred_det3d && !use_sparse4d) {
            auto tc = model_config["test_cfg"];
            nms_pre_maxnum = tc["pre_max_size"] ? tc["pre_max_size"].as<int>() : tc["max_per_img"].as<int>();
            nms_post_maxnum = tc["post_max_size"].as<int>();
            score_thresh = tc["score_threshold"].as<float>();
            nms_thr_per_task.clear();
            if (tc["nms_thr"] && tc["nms_thr"].IsSequence()) {
                for (size_t idx = 0; idx < tc["nms_thr"].size(); ++idx) nms_thr_per_task.push_back(tc["nms_thr"][idx].as<float>());
                nms_overlap_thresh = nms_thr_per_task.empty() ? 0.2f : nms_thr_per_task[0];
            } else if (tc["nms_thr"]) {
                nms_overlap_thresh = tc["nms_thr"].as<float>();
                nms_thr_per_task.push_back(nms_overlap_thresh);
            } else {
                nms_overlap_thresh = 0.2f;
            }
            nms_rescale_factor.clear();
            for (const auto& item : tc["nms_rescale_factor"]) {
                if (item.IsSequence()) {
                    for (const auto& sub : item) nms_rescale_factor.push_back(sub.as<float>());
                } else {
                    nms_rescale_factor.push_back(item.as<float>());
                }
            }
            class_num = 0;
            class_num_pre_task.clear();
            for (const auto& it : model_config["model"]["tasks"]) {
                int num = it["num_class"].as<int>();
                class_num_pre_task.push_back(num);
                class_num += num;
            }
            auto ch_ch = model_config["model"]["common_head"]["channels"];
            auto ch_nm = model_config["model"]["common_head"]["names"];
            for (size_t i = 0; i < ch_ch.size(); ++i) out_num_task_head[ch_nm[i].as<std::string>()] = ch_ch[i].as<int>();
        }

        if (pred_occ) {
            auto occ_task = model_config["model"]["occ_task"];
            occ_class_num = (occ_task && occ_task["occ_num_class"]) ? occ_task["occ_num_class"].as<int>() : 18;
            occ_class_num_pre_task = {occ_class_num};
            occ_z = (occ_task && occ_task["occ_z"]) ? occ_task["occ_z"].as<int>() : 16;
        }

        panoptic_thing_classes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        if (auto pn = model_config["panoptic"]) {
            if (pn["thing_classes"]) panoptic_thing_classes = pn["thing_classes"].as<std::vector<int>>();
            if (pn["center_thresh"]) panoptic_center_thresh = pn["center_thresh"].as<float>();
            if (pn["max_instances"]) panoptic_max_instances = pn["max_instances"].as<int>();
            if (pn["max_assign_dist"]) panoptic_max_assign_dist = pn["max_assign_dist"].as<float>();
        }

        const float resize_test = dc["resize_test"] ? dc["resize_test"].as<float>() : 0.0f;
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

        post_rot << resize_radio, 0, 0, 0, resize_radio, 0, 0, 0, 1;
        post_trans.translation() << -static_cast<float>(crop_w), -static_cast<float>(crop_h), 0.0f;

        adj_num = use_adj ? model_config["adj_num"].as<int>() : 0;
        if (use_adj && adj_num <= 0) return Status::InvalidArgument("use_adj=true requires adj_num >= 1");

        SamplingMode sampling_mode = SamplingMode::kBilinear;
        if (opts_.sampling_mode == SdkSamplingMode::kNearest) sampling_mode = SamplingMode::kNearest;
        else if (opts_.sampling_mode == SdkSamplingMode::kBilinear) sampling_mode = SamplingMode::kBilinear;
        else if (model_config["sampling"] && model_config["sampling"].as<std::string>() == "nearest") sampling_mode = SamplingMode::kNearest;

        TRT_LOG_INFO("BEVDet", "Preprocess sampling: %s, channel_order: %s",
                     sampling_mode == SamplingMode::kBilinear ? "bilinear" : "nearest",
                     to_rgb_ ? "RGB" : "BGR");
        preprocess_ptr = std::make_unique<PreprocessGPU>(
            N_img, src_img_h, src_img_w, input_img_h, input_img_w, 0,
            mean.data(), std.data(),
            static_cast<float>(crop_h) / resize_radio, static_cast<float>(crop_w) / resize_radio,
            resize_radio, sampling_mode, to_rgb_);
        return Status::Ok();
    } catch (const std::exception& e) {
        return Status::InvalidArgument("Failed parsing model config YAML: " + std::string(e.what()));
    }
}

Status BEVDet::DeserializeTRTEngine(const std::string& engine_file) {
    if (opts_.manifest_policy != ManifestPolicy::kDisabled) {
        const std::string mpath = EngineManifest::ManifestPathForEngine(engine_file);
        auto m_or = EngineManifest::Load(mpath);
        if (!m_or.ok()) {
            if (opts_.manifest_policy == ManifestPolicy::kStrict ||
                m_or.status().code() != trt_bev_occ::StatusCode::kNotFound) {
                return m_or.status();
            }
            TRT_LOG_WARN("BEVDet", "Engine manifest missing (policy=WarnIfMissing): %s", mpath.c_str());
        } else {
            TRT_RETURN_IF_ERROR(m_or.value().ValidateAgainstRuntime(device_id_, config_digest_));
            TRT_LOG_INFO("BEVDet", "Verified engine manifest: %s (TRT=%d, sm_%d, %s)",
                         mpath.c_str(), m_or.value().trt_version, m_or.value().sm_arch,
                         m_or.value().precision.c_str());
        }
    }

    std::ifstream file(engine_file, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return Status::NotFound("Cannot open TensorRT engine file: " + engine_file);
    const std::streamsize engine_size = file.tellg();
    if (engine_size <= 0) return Status::IoError("TensorRT engine file is empty: " + engine_file);
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(engine_size));
    if (!file.read(reinterpret_cast<char*>(bytes.data()), engine_size)) {
        return Status::IoError("Failed reading TensorRT engine file: " + engine_file);
    }

    trt_runtime.reset(nvinfer1::createInferRuntime(g_logger));
    if (!trt_runtime) return Status::TensorRtError("Failed creating TensorRT IRuntime");
    trt_engine.reset(trt_runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!trt_engine) return Status::IncompatibleEngine("Failed deserializing TensorRT 10 engine: " + engine_file);
    return Status::Ok();
}

Status BEVDet::InitEngine(const std::string& engine_file) {
    TRT_RETURN_IF_ERROR(DeserializeTRTEngine(engine_file));
    trt_context.reset(trt_engine->createExecutionContext());
    if (!trt_context) return Status::TensorRtError("Failed creating TensorRT IExecutionContext");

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
        if (trt_engine->getTensorIOMode(bname.c_str()) != nvinfer1::TensorIOMode::kINPUT) continue;

        nvinfer1::Dims dim = trt_engine->getTensorShape(bname.c_str());
        if (bname == "img" || bname == "images") {
            if (dim.nbDims == 5) {
                nvinfer1::Dims d5{5, {1, N_img, 3, input_img_h, input_img_w}};
                TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d5));
            } else {
                TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), nvinfer1::Dims4{N_img, 3, input_img_h, input_img_w}));
            }
        } else if (bname == "ranks_depth" || bname == "ranks_feat" || bname == "ranks_bev") {
            nvinfer1::Dims d = calib_initialized_
                ? nvinfer1::Dims{1, {valid_feat_num}}
                : trt_engine->getProfileShape(bname.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
            TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d));
        } else if (bname == "interval_starts" || bname == "interval_lengths") {
            nvinfer1::Dims d = calib_initialized_
                ? nvinfer1::Dims{1, {unique_bev_num}}
                : trt_engine->getProfileShape(bname.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
            TRT_RETURN_IF_ERROR(set_checked_shape(bname.c_str(), d));
        } else if (bname == "adj_feats") {
            nvinfer1::Dims d{5, {
                dim.d[0] > 0 ? dim.d[0] : 1,
                dim.d[1] > 0 ? dim.d[1] : std::max(1, adj_num),
                dim.d[2] > 0 ? dim.d[2] : bevpool_channel * std::max(1, zgrid_num),
                dim.d[3] > 0 ? dim.d[3] : bev_h,
                dim.d[4] > 0 ? dim.d[4] : bev_w}};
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

    for (int i = 0; i < nb_io; ++i) {
        const char* tname = tensor_names_[i].c_str();
        if (trt_engine->getTensorIOMode(tname) == nvinfer1::TensorIOMode::kINPUT &&
            HasDynamicDim(trt_context->getTensorShape(tname))) {
            return Status::IncompatibleEngine(
                "Unresolved TensorRT input dimension for '" + tensor_names_[i] + "'");
        }
    }

    for (int i = 0; i < nb_io; ++i) {
        const char* tname = tensor_names_[i].c_str();
        const bool is_in = (trt_engine->getTensorIOMode(tname) == nvinfer1::TensorIOMode::kINPUT);
        printf("IO[%d] (%s) %s %s: ", i, is_in ? "IN " : "OUT",
               dataTypeToString(trt_engine->getTensorDataType(tname)).c_str(), tname);
        PrintDim(trt_context->getTensorShape(tname));
    }
    return Status::Ok();
}

Status BEVDet::MallocDeviceMemory() {
    const int nb_io = trt_engine->getNbIOTensors();
    trt_buffers_.clear();
    trt_buffers_.resize(nb_io);

    for (int i = 0; i < nb_io; ++i) {
        const char* tname = tensor_names_[i].c_str();
        const nvinfer1::Dims dim = trt_context->getTensorShape(tname);
        const size_t vol = DimsVolume(dim);
        if (vol == 0) {
            return Status::IncompatibleEngine("Unresolved dynamic tensor shape for '" + tensor_names_[i] + "'");
        }
        const size_t elem_sz = dataTypeToSize(trt_engine->getTensorDataType(tname));
        const size_t size = vol * elem_sz;
        size_t cap = size;
        if (trt_engine->getTensorIOMode(tname) == nvinfer1::TensorIOMode::kINPUT &&
            trt_engine->getNbOptimizationProfiles() > 0) {
            const size_t max_vol = DimsVolume(trt_engine->getProfileShape(tname, 0, nvinfer1::OptProfileSelector::kMAX));
            if (max_vol > 0) cap = std::max(cap, max_vol * elem_sz);
        }
        TRT_RETURN_IF_ERROR(trt_buffers_[i].Reserve(cap, true));
        if (size < cap) TRT_RETURN_IF_ERROR(trt_buffers_[i].Reserve(size, false));
    }

    if (use_adj && buffer_map.count("adj_feats") && buffer_map.count("curr_bevfeat")) {
        const size_t adj_total = trt_buffers_[buffer_map["adj_feats"]].size();
        const size_t curr_sz = trt_buffers_[buffer_map["curr_bevfeat"]].size();
        if (adj_num <= 0 || adj_total != curr_sz * static_cast<size_t>(adj_num)) {
            return Status::IncompatibleEngine("Temporal tensor size mismatch between adj_feats and curr_bevfeat");
        }
    }
    if (use_stereo && buffer_map.count("curr_stereo_feat")) {
        const int prev_idx = buffer_map.count("prev_stereo_feat") ? buffer_map["prev_stereo_feat"]
                           : (buffer_map.count("adj_stereo_feat") ? buffer_map["adj_stereo_feat"] : -1);
        if (prev_idx >= 0 && trt_buffers_[prev_idx].size() != trt_buffers_[buffer_map["curr_stereo_feat"]].size()) {
            return Status::IncompatibleEngine("Stereo tensor size mismatch between prev_stereo_feat and curr_stereo_feat");
        }
    }

    const size_t det_heads = (pred_det3d && !use_sparse4d) ? (class_num_pre_task.size() * 6) : 0;
    const size_t occ_heads = (pred_occ && buffer_map.count("cls_occ_label")) ? 1 : 0;
    post_buffer_vec_.assign(det_heads + occ_heads, nullptr);
    det3d_output_fp16 = false;

    if (pred_det3d && !use_sparse4d) {
        nvinfer1::DataType expected_det_dt = nvinfer1::DataType::kFLOAT;
        bool has_det_dt = false;
        for (size_t i = 0; i < class_num_pre_task.size(); ++i) {
            const std::string suf = "_" + std::to_string(i);
            auto resolve = [&](const std::string& base, bool required) -> int {
                if (buffer_map.count(base + suf)) return buffer_map[base + suf];
                if (i == 0 && buffer_map.count(base)) return buffer_map[base];
                if (required) TRT_LOG_ERROR("BEVDet", "Missing Det3D output tensor: %s%s", base.c_str(), suf.c_str());
                return -1;
            };
            const int hi[6] = {resolve("reg", true), resolve("height", true), resolve("dim", true),
                               resolve("rot", true), resolve("vel", false), resolve("heatmap", true)};
            if (hi[0] < 0 || hi[1] < 0 || hi[2] < 0 || hi[3] < 0 || hi[5] < 0) {
                return Status::IncompatibleEngine("Missing required Det3D output tensors for task " + std::to_string(i));
            }
            for (int k = 0; k < 6; ++k) {
                if (hi[k] < 0) continue;
                const nvinfer1::DataType dt = trt_engine->getTensorDataType(tensor_names_[hi[k]].c_str());
                if (dt != nvinfer1::DataType::kFLOAT && dt != nvinfer1::DataType::kHALF) {
                    return Status::IncompatibleEngine("Unsupported Det3D head dtype");
                }
                if (!has_det_dt) { expected_det_dt = dt; has_det_dt = true; }
                else if (dt != expected_det_dt) return Status::IncompatibleEngine("Mismatched Det3D head dtypes");
                post_buffer_vec_[i * 6 + k] = trt_buffers_[hi[k]].data();
            }
            det3d_output_fp16 = (expected_det_dt == nvinfer1::DataType::kHALF);
        }
    }
    if (occ_heads > 0) post_buffer_vec_[det_heads] = trt_buffers_[buffer_map["cls_occ_label"]].data();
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
    ResetSparse4DStateLocked();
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
                       (s4d_.bank && s4d_.bank->IsWarm()) ||
                       !s4d_.v1_queue.empty();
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

Status BEVDet::PrepareTemporalInputsLocked(const camParams& param,
                                           const Eigen::Quaternion<float>& ego_rot_norm,
                                           cudaStream_t stream, int staging_slot,
                                           bool& out_was_reset) {
    out_was_reset = false;
    if (use_adj) {
        TRT_RETURN_IF_ERROR(GetAdjBEVFeature(param.scene_token, ego_rot_norm, param.ego2global_trans,
                                             stream, staging_slot));
    }
    if (use_stereo) {
        TRT_RETURN_IF_ERROR(GetStereoInputs(param.scene_token, ego_rot_norm, param.ego2global_trans,
                                            stream, staging_slot));
    }
    if (use_sparse4d) {
        TRT_RETURN_IF_ERROR(PrepareSparse4DInputs(param, ego_rot_norm, stream, staging_slot, out_was_reset));
    }
    return Status::Ok();
}

Status BEVDet::SaveTemporalFeaturesLocked(const std::string& scene_token,
                                          const Eigen::Quaternion<float>& ego_rot_norm,
                                          const Eigen::Translation3f& ego_trans,
                                          cudaStream_t stream) {
    if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
        TRT_RETURN_IF_ERROR(adj_frame_ptr->saveFrameBuffer(
            trt_buffers_[buffer_map["curr_bevfeat"]].data(), scene_token, ego_rot_norm, ego_trans, stream));
    }
    if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
        TRT_RETURN_IF_ERROR(stereo_frame_ptr->saveFrameBuffer(
            trt_buffers_[buffer_map["curr_stereo_feat"]].data(), scene_token, ego_rot_norm, ego_trans, stream));
    }
    return Status::Ok();
}

Status BEVDet::RunOccAndPanopticLocked(cudaStream_t stream, uint8_t* occ_host_dst, bool copy_inst_host) {
    const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && buffer_map.count("cls_occ_label");
    if (!has_occ) return Status::Ok();

    pack_int32_to_uint8(trt_buffers_[buffer_map["cls_occ_label"]].as<int>(),
                        occ_label_u8_dev_.as<uint8_t>(),
                        static_cast<int>(occ_voxel_num), stream);
    TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());
    if (occ_host_dst) {
        TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
            occ_host_dst, occ_label_u8_dev_.data(),
            occ_voxel_num * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
    }
    if (pred_panoptic && panoptic_post_ptr && !occ_inst_id_dev_.empty()) {
        const int ctr_idx = buffer_map["inst_center"];
        const int off_idx = buffer_map["inst_offset"];
        const nvinfer1::Dims ctr_dim = trt_context->getTensorShape("inst_center");
        const int ctr_c = (ctr_dim.nbDims >= 2 && ctr_dim.d[1] > 0) ? static_cast<int>(ctr_dim.d[1]) : 1;
        TRT_RETURN_IF_ERROR(panoptic_post_ptr->Run(
            occ_label_u8_dev_.as<uint8_t>(),
            trt_buffers_[ctr_idx].data(),
            trt_engine->getTensorDataType("inst_center") == nvinfer1::DataType::kHALF, ctr_c,
            trt_buffers_[off_idx].data(),
            trt_engine->getTensorDataType("inst_offset") == nvinfer1::DataType::kHALF,
            occ_inst_id_dev_.as<int32_t>(), stream));
        if (copy_inst_host && occ_inst_id_host_.data()) {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
                occ_inst_id_host_.data(), occ_inst_id_dev_.data(),
                occ_voxel_num * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
    }
    return Status::Ok();
}

Status BEVDet::RunDet3DDecodeLocked(const camParams& param, cudaStream_t stream, std::vector<Box>& out_boxes) {
    if (use_sparse4d) return DecodeSparse4DOutputs(param, stream, out_boxes);
    if (pred_det3d && postprocess_ptr) {
        return postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), out_boxes, det3d_output_fp16, stream);
    }
    out_boxes.clear();
    return Status::Ok();
}

Status BEVDet::ExecuteTrtGraph(cudaStream_t stream, bool allow_graph, bool& out_graph_used) {
    out_graph_used = false;
    auto run_direct = [&]() -> Status {
        if (!trt_context->enqueueV3(stream)) return Status::TensorRtError("TensorRT enqueueV3 returned false");
        TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());
        return Status::Ok();
    };

    if (!opts_.enable_cuda_graph || !allow_graph || graph_capture_failed_) return run_direct();

    if (!graph_captured) {
        TRT_RETURN_IF_ERROR(run_direct());
        TRT_RETURN_IF_CUDA_ERROR(cudaStreamSynchronize(stream));

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            graph_capture_failed_ = true;
            return Status::Ok();
        }
        const bool enq_ok = trt_context->enqueueV3(stream);
        const cudaError_t end_err = cudaStreamEndCapture(stream, &infer_graph);
        if (!enq_ok || end_err != cudaSuccess || !infer_graph) {
            if (infer_graph) { cudaGraphDestroy(infer_graph); infer_graph = nullptr; }
            graph_capture_failed_ = true;
            return Status::Ok();
        }
        if (cudaGraphInstantiate(&infer_graph_exec, infer_graph, nullptr, nullptr, 0) != cudaSuccess ||
            !infer_graph_exec) {
            if (infer_graph_exec) { cudaGraphExecDestroy(infer_graph_exec); infer_graph_exec = nullptr; }
            cudaGraphDestroy(infer_graph);
            infer_graph = nullptr;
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

Status BEVDet::DoInferSensor(const SensorBatchInput& sensor_batch,
                             const camParams& param,
                             const uint64_t* cam_timestamps_us,
                             trt_bev_occ::PerceptionOutput* host_out,
                             trt_bev_occ::DeviceOutputView* dev_out,
                             cudaStream_t caller_stream) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    auto fail = [&](const Status& s) -> Status { frames_failed_++; return s; };

    if (!init_status_.ok()) return fail(init_status_);
    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return fail(dev_guard.status());

    TRT_NVTX_SCOPE("BEVDet::DoInferSensor");
    auto wall_t0 = steady_clock::now();

    if (sensor_batch.num_cams != N_img) {
        return fail(Status::InvalidArgument("FrameInput::num_cams mismatch with engine Ncams"));
    }
    Eigen::Quaternion<float> ego_rot_norm;
    if (!ValidateAndNormalizeQuat(param.ego2global_rot, ego_rot_norm) ||
        !IsFiniteVec3f(param.ego2global_trans.translation())) {
        return fail(Status::InvalidArgument("Invalid or non-finite ego_pose"));
    }

    int valid_cams = 0, ts_count = 0;
    uint64_t min_ts = UINT64_MAX, max_ts = 0;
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
    const uint64_t max_skew_us = (ts_count >= 2 && max_ts >= min_ts) ? (max_ts - min_ts) : 0;
    if (opts_.min_valid_cams > 0 && valid_cams < opts_.min_valid_cams) {
        return fail(Status::InvalidArgument("Valid camera count below min_valid_cams"));
    }
    if (opts_.max_cam_skew_us > 0 && max_skew_us > opts_.max_cam_skew_us) {
        return fail(Status::InvalidArgument("Camera timestamp skew exceeds max_cam_skew_us"));
    }

    if (Status cal_st = UpdateSceneCalibration(param); !cal_st.ok()) return fail(cal_st);
    if (!calib_initialized_) {
        return fail(Status::NotInitialized("Camera calibrations not initialized"));
    }

    bool temporal_reset = false;
    if ((use_adj || use_stereo) && param.timestamp > 0) {
        if (has_last_timestamp_) {
            const bool backward = (param.timestamp < last_timestamp_us_);
            const bool gap = (!backward && opts_.max_temporal_gap_us > 0 &&
                              (param.timestamp - last_timestamp_us_) > opts_.max_temporal_gap_us);
            if (backward || gap) {
                TRT_LOG_WARN("BEVDet", "Temporal %s detected; resetting 4D/Stereo history",
                             backward ? "backward jump" : "gap");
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
    cudaStream_t stream = using_external_stream ? caller_stream : infer_stream;
    const bool copy_to_host = (host_out != nullptr);
    const bool need_sync = copy_to_host || !using_external_stream || pred_det3d;
    const int staging_slot = (async_staging_slot_ ^= 1);

    if (need_sync) TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_pre0_, stream));
    if (Status st = preprocess_ptr->DoPreprocessSensor(sensor_batch, trt_buffers_[img_binding_idx].data(), stream); !st.ok()) {
        return fail(st);
    }
    if (need_sync) TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_pre1_, stream));

    bool s4d_reset = false;
    if (Status st = PrepareTemporalInputsLocked(param, ego_rot_norm, stream, staging_slot, s4d_reset); !st.ok()) return fail(st);
    if (s4d_reset) { temporal_reset = true; temporal_resets_++; }

    bool graph_used = false;
    if (Status st = ExecuteTrtGraph(stream, !using_external_stream, graph_used); !st.ok()) return fail(st);
    if (need_sync) TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_trt1_, stream));

    if (Status st = SaveTemporalFeaturesLocked(param.scene_token, ego_rot_norm, param.ego2global_trans, stream); !st.ok()) return fail(st);
    if (Status st = RunOccAndPanopticLocked(stream, copy_to_host ? occ_label_u8_host_.as<uint8_t>() : nullptr, copy_to_host); !st.ok()) return fail(st);

    std::vector<Box> raw_boxes;
    if (Status st = RunDet3DDecodeLocked(param, stream, raw_boxes); !st.ok()) return fail(st);

    if (need_sync) {
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_post1_, stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(ev_sync_, stream));
        TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(ev_sync_));
    }

    trt_bev_occ::InferenceMetrics metrics;
    if (need_sync) {
        cudaEventElapsedTime(&metrics.preprocess_ms, ev_pre0_, ev_pre1_);
        cudaEventElapsedTime(&metrics.trt_ms, ev_pre1_, ev_trt1_);
        cudaEventElapsedTime(&metrics.postprocess_ms, ev_trt1_, ev_post1_);
    }
    metrics.total_ms = static_cast<float>(duration<double, std::milli>(steady_clock::now() - wall_t0).count());
    metrics.valid_cams = valid_cams;
    metrics.max_cam_skew_us = max_skew_us;
    metrics.temporal_reset = temporal_reset;
    metrics.cuda_graph_used = graph_used;

    auto convert_boxes = [&](std::vector<trt_bev_occ::Detection3D>& dst) {
        dst.clear();
        dst.reserve(raw_boxes.size());
        for (const auto& b : raw_boxes) {
            dst.push_back({b.x, b.y, b.z, b.l, b.w, b.h, b.r, b.vx, b.vy, b.score, b.label, b.track_id});
        }
    };

    const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && buffer_map.count("cls_occ_label");
    if (host_out) {
        convert_boxes(host_out->detections);
        if (has_occ && occ_label_u8_host_.data()) {
            host_out->occ_labels.assign(occ_label_u8_host_.as<uint8_t>(),
                                        occ_label_u8_host_.as<uint8_t>() + occ_voxel_num);
            host_out->occ_w = bev_w; host_out->occ_h = bev_h; host_out->occ_z = occ_z;
        } else {
            host_out->occ_labels.clear();
            host_out->occ_w = host_out->occ_h = host_out->occ_z = 0;
        }
        if (pred_panoptic && panoptic_post_ptr && occ_inst_id_host_.data()) {
            host_out->panoptic_ids.assign(occ_inst_id_host_.as<int32_t>(),
                                          occ_inst_id_host_.as<int32_t>() + occ_voxel_num);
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
        dev_out->panoptic_ids_dev = (pred_panoptic && !occ_inst_id_dev_.empty()) ? occ_inst_id_dev_.as<int32_t>() : nullptr;
        if (buffer_map.count("curr_bevfeat")) {
            const int bi = buffer_map["curr_bevfeat"];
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

int BEVDet::DoInfer(const camsData& cam_data, std::vector<Box>& out_detections, float& cost_time, int idx) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (!init_status_.ok()) return EXIT_FAILURE;
    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return EXIT_FAILURE;
    TRT_NVTX_SCOPE("BEVDet::DoInfer");

    auto fail = [&](const char* stage, const Status& st) {
        TRT_LOG_ERROR("BEVDet", "DoInfer %s failed: %s", stage, st.ToString().c_str());
        frames_failed_++;
        return EXIT_FAILURE;
    };

    if (Status st = UpdateSceneCalibration(cam_data.param); !st.ok()) return fail("calibration", st);
    Eigen::Quaternion<float> ego_rot_norm;
    if (!ValidateAndNormalizeQuat(cam_data.param.ego2global_rot, ego_rot_norm)) {
        ego_rot_norm = Eigen::Quaternion<float>::Identity();
    }

    auto wall_t0 = steady_clock::now();
    cudaEventRecord(ev_pre0_, infer_stream);
    if (Status st = preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream); !st.ok()) {
        return fail("preprocess", st);
    }
    cudaEventRecord(ev_pre1_, infer_stream);

    bool s4d_reset = false;
    if (Status st = PrepareTemporalInputsLocked(cam_data.param, ego_rot_norm, infer_stream, 0, s4d_reset); !st.ok()) {
        return fail("temporal", st);
    }
    if (s4d_reset) temporal_resets_++;

    bool graph_used = false;
    if (Status st = ExecuteTrtGraph(infer_stream, true, graph_used); !st.ok()) return fail("TRT", st);
    cudaEventRecord(ev_trt1_, infer_stream);

    if (Status st = SaveTemporalFeaturesLocked(cam_data.param.scene_token, ego_rot_norm, cam_data.param.ego2global_trans, infer_stream); !st.ok()) {
        return fail("save_temporal", st);
    }
    if (Status st = RunOccAndPanopticLocked(infer_stream, occ_label_u8_host_.as<uint8_t>(), true); !st.ok()) {
        return fail("occ_panoptic", st);
    }
    if (Status st = RunDet3DDecodeLocked(cam_data.param, infer_stream, out_detections); !st.ok()) {
        return fail("decode", st);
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

    float pre_t = 0.f, trt_t = 0.f, post_t = 0.f;
    cudaEventElapsedTime(&pre_t, ev_pre0_, ev_pre1_);
    cudaEventElapsedTime(&trt_t, ev_pre1_, ev_trt1_);
    cudaEventElapsedTime(&post_t, ev_trt1_, ev_post1_);
    cost_time = static_cast<float>(duration<double, std::milli>(steady_clock::now() - wall_t0).count());
    if (idx <= 2) {
        printf("[%d] Preprocess=%.3f ms | TRT=%.3f ms | Post=%.3f ms | Total=%.3f ms\n",
               idx + 1, pre_t, trt_t, post_t, cost_time);
    }
    frames_completed_++;
    return EXIT_SUCCESS;
}

int BEVDet::GetSafeCropTop() const {
    if (!preprocess_ptr || preprocess_ptr->offset_h <= 0.0f) return 0;
    const float min_src_y = (preprocess_ptr->sampling_mode == SamplingMode::kBilinear)
                                ? (0.5f / preprocess_ptr->resize_radio + preprocess_ptr->offset_h - 0.5f)
                                : preprocess_ptr->offset_h;
    const int aligned = (static_cast<int>(std::floor(min_src_y)) / 16) * 16;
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

    auto run_slot_body = [&]() -> Status {
        TRT_RETURN_IF_ERROR(preprocess_ptr->DoPreprocess(
            imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream, src_y_offset));
        if (!trt_context->enqueueV3(infer_stream)) {
            return Status::TensorRtError("TensorRT enqueueV3 failed in slot graph");
        }
        return RunOccAndPanopticLocked(infer_stream, occ_u8_host, true);
    };

    TRT_RETURN_IF_ERROR(run_slot_body());
    TRT_RETURN_IF_CUDA_ERROR(cudaStreamSynchronize(infer_stream));

    if (opts_.enable_cuda_graph &&
        cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        const Status body_st = run_slot_body();
        const cudaError_t eerr = cudaStreamEndCapture(infer_stream, &slot_graph[slot]);
        if (body_st.ok() && eerr == cudaSuccess && slot_graph[slot]) {
            if (cudaGraphInstantiate(&slot_graph_exec[slot], slot_graph[slot], nullptr, nullptr, 0) != cudaSuccess) {
                if (slot_graph_exec[slot]) { cudaGraphExecDestroy(slot_graph_exec[slot]); slot_graph_exec[slot] = nullptr; }
                cudaGraphDestroy(slot_graph[slot]);
                slot_graph[slot] = nullptr;
            }
        } else if (slot_graph[slot]) {
            cudaGraphDestroy(slot_graph[slot]);
            slot_graph[slot] = nullptr;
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

    s4d_.last_slot_param.N_img = N_img;
    s4d_.last_slot_param.scene_token = cur_pose.scene_token;
    s4d_.last_slot_param.ego2global_rot = cur_pose.ego2global_rot;
    s4d_.last_slot_param.ego2global_trans = cur_pose.ego2global_trans;
    s4d_.last_slot_param.lidar2ego_rot = cur_pose.lidar2ego_rot;
    s4d_.last_slot_param.lidar2ego_trans = cur_pose.lidar2ego_trans;
    s4d_.last_slot_param.timestamp = cur_pose.timestamp_us;

    Eigen::Quaternion<float> eq = cur_pose.ego2global_rot;
    if (!ValidateAndNormalizeQuat(eq, eq)) eq = Eigen::Quaternion<float>::Identity();

    bool s4d_reset = false;
    TRT_RETURN_IF_ERROR(PrepareTemporalInputsLocked(s4d_.last_slot_param, eq, infer_stream, slot, s4d_reset));

    if (slot_graph_exec[slot]) {
        TRT_RETURN_IF_CUDA_ERROR(cudaGraphLaunch(slot_graph_exec[slot], infer_stream));
    } else {
        TRT_RETURN_IF_ERROR(preprocess_ptr->DoPreprocess(
            slot_imgs_dev[slot], trt_buffers_[img_binding_idx].data(),
            infer_stream, slot_src_y_offset[slot]));
        if (!trt_context->enqueueV3(infer_stream)) {
            return Status::TensorRtError("TensorRT enqueueV3 failed in LaunchSlotAsync");
        }
        TRT_RETURN_IF_ERROR(RunOccAndPanopticLocked(infer_stream, slot_occ_host[slot], true));
    }

    TRT_RETURN_IF_ERROR(SaveTemporalFeaturesLocked(cur_pose.scene_token, eq, cur_pose.ego2global_trans, infer_stream));
    if (done_event) TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(done_event, infer_stream));
    cudaError_t q = cudaStreamQuery(infer_stream);
    if (q != cudaSuccess && q != cudaErrorNotReady) return StatusFromCuda(q, __FILE__, __LINE__);
    return Status::Ok();
}

Status BEVDet::DecodeSlotDet3D(std::vector<Box>& out_detections) {
    ScopedCudaDevice dev_guard(device_id_);
    TRT_RETURN_IF_ERROR(dev_guard.status());
    return RunDet3DDecodeLocked(s4d_.last_slot_param, infer_stream, out_detections);
}

void BEVDet::SyncInferStream() {
    ScopedCudaDevice dev_guard(device_id_);
    if (infer_stream) CHECK_CUDA(cudaStreamSynchronize(infer_stream));
}

void BEVDet::SaveOccLabel(const uint8_t* occ_u8_host) {
    if (is_result_save && pred_occ && occ_u8_host) {
        SaveArrayTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt", occ_u8_host, occ_voxel_num);
    }
}
