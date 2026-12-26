#include <iostream>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <cmath>
#include <cuda_fp16.h>

#include <thrust/sort.h>
#include <thrust/functional.h>

#include "bevdet.h"
#include "nvtx_utils.h"

#include "alignbev_plugin.h"
#include "bevpool_plugin.h"
#include "bevpoolv2_plugin.h"
#include "preprocess_plugin.h"
#include "gatherbev_plugin.h"
#include "occhead_plugin.h"
#include "stereo_cost_volume_plugin.h"
#include "debug.h"

using std::chrono::duration;
using std::chrono::high_resolution_clock;
using trt_bev_occ::EngineManifest;
using trt_bev_occ::FrameworkLogger;
using trt_bev_occ::LogLevel;
using trt_bev_occ::Status;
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

struct DummyProfiler : public nvinfer1::IProfiler {
    void reportLayerTime(const char*, float) noexcept override {}
};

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
               YAML::Node &config,
               int device_id,
               bool verify_manifest)
    : device_id_(device_id),
      cams_intrin(std::move(_cams_intrin)),
      cams2ego_rot(std::move(_cams2ego_rot)),
      cams2ego_trans(std::move(_cams2ego_trans)) {
    TRT_NVTX_SCOPE("BEVDet::Init");

    cudaError_t dev_err = cudaSetDevice(device_id_);
    if (dev_err != cudaSuccess) {
        init_status_ = Status::CudaError(dev_err, __FILE__, __LINE__);
        return;
    }

    is_load_input_from_torch = config["is_load_input_from_torch"] ? config["is_load_input_from_torch"].as<bool>() : false;
    is_result_save = config["is_result_save"] ? config["is_result_save"].as<bool>() : false;
    debug_file_save_path = config["debug_file_save_path"] ? config["debug_file_save_path"].as<std::string>() : "c++_output/";
    debug_in_from_torch_path = config["debug_in_from_torch_path"] ? config["debug_in_from_torch_path"].as<std::string>() : "";

    init_status_ = InitParams(config_file);
    if (!init_status_.ok()) return;

    if (n_img != N_img || static_cast<int>(cams_intrin.size()) != N_img ||
        static_cast<int>(cams2ego_rot.size()) != N_img ||
        static_cast<int>(cams2ego_trans.size()) != N_img) {
        init_status_ = Status::InvalidArgument(
            "Camera count mismatch: model expects " + std::to_string(N_img) +
            " cameras, got " + std::to_string(n_img));
        return;
    }

    auto start = high_resolution_clock::now();
    std::vector<int> ranks_bev_vec, ranks_depth_vec, ranks_feat_vec;
    std::vector<int> interval_starts_vec, interval_lengths_vec;

    if (!is_load_input_from_torch) {
        InitViewTransformer(ranks_bev_vec, ranks_depth_vec, ranks_feat_vec,
                            interval_starts_vec, interval_lengths_vec);
    } else {
        valid_feat_num = 302255;
        unique_bev_num = 22092;
        ranks_bev_vec.resize(valid_feat_num);
        ranks_depth_vec.resize(valid_feat_num);
        ranks_feat_vec.resize(valid_feat_num);
        interval_starts_vec.resize(unique_bev_num);
        interval_lengths_vec.resize(unique_bev_num);
        ReadPtrTxt(debug_in_from_torch_path + "params_for_lss/ranks_bev.txt", ranks_bev_vec.data(), valid_feat_num);
        ReadPtrTxt(debug_in_from_torch_path + "params_for_lss/ranks_depth.txt", ranks_depth_vec.data(), valid_feat_num);
        ReadPtrTxt(debug_in_from_torch_path + "params_for_lss/ranks_feat.txt", ranks_feat_vec.data(), valid_feat_num);
        ReadPtrTxt(debug_in_from_torch_path + "params_for_lss/interval_starts.txt", interval_starts_vec.data(), unique_bev_num);
        ReadPtrTxt(debug_in_from_torch_path + "params_for_lss/interval_lengths.txt", interval_lengths_vec.data(), unique_bev_num);
    }
    auto end = high_resolution_clock::now();
    printf("InitViewTransformer cost time : %.4lf ms\n", duration<double, std::milli>(end - start).count());

    init_status_ = InitEngine(engine_file, verify_manifest);
    if (!init_status_.ok()) return;

    init_status_ = MallocDeviceMemory();
    if (!init_status_.ok()) return;

    BindAllTensorAddresses();

    if (pred_det3d) {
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
        printf("[BEVDet] Det3D Head: %zu tasks, %d classes, grid=%dx%d (step=%.3f,%.3f), dtype=%s\n",
               class_num_pre_task.size(), class_num, det_h, det_w, det_x_step, det_y_step,
               det3d_output_fp16 ? "FP16" : "FP32");
        postprocess_ptr = std::make_unique<PostprocessGPU>(
            class_num, score_thresh, nms_overlap_thresh,
            nms_pre_maxnum, nms_post_maxnum, down_sample,
            det_h, det_w, det_x_step, det_y_step, x_start,
            y_start, class_num_pre_task, nms_rescale_factor,
            nms_thr_per_task);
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
    cudaError_t serr = cudaStreamCreateWithFlags(&infer_stream, cudaStreamNonBlocking);
    if (serr != cudaSuccess) {
        init_status_ = Status::CudaError(serr, __FILE__, __LINE__);
        return;
    }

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
        CHECK_CUDA(cudaMalloc((void**)&occ_label_u8_dev, occ_voxel_num * sizeof(uint8_t)));
        CHECK_CUDA(cudaMallocHost((void**)&occ_label_u8_host, occ_voxel_num * sizeof(uint8_t)));
    }

    if (pred_panoptic && pred_occ && buffer_map.count("inst_center") && buffer_map.count("inst_offset")) {
        panoptic_post_ptr = std::make_unique<PanopticPostprocessGPU>(
            bev_h, bev_w, occ_z,
            panoptic_thing_classes,
            panoptic_center_thresh,
            panoptic_max_instances,
            panoptic_max_assign_dist);
        CHECK_CUDA(cudaMalloc((void**)&occ_inst_id_dev, occ_voxel_num * sizeof(int32_t)));
        CHECK_CUDA(cudaMallocHost((void**)&occ_inst_id_host, occ_voxel_num * sizeof(int32_t)));
    }

    if (use_adj && buffer_map.count("curr_bevfeat")) {
        adj_frame_ptr = std::make_unique<adjFrame>(
            adj_num, trt_buffers_[buffer_map["curr_bevfeat"]].size());
        transforms_pinned_.Reserve(static_cast<size_t>(std::max(1, adj_num)) * transform_size * sizeof(float));
        flag_pinned_.Reserve(sizeof(int32_t));
    }
    if (use_stereo && buffer_map.count("curr_stereo_feat")) {
        stereo_frame_ptr = std::make_unique<adjFrame>(
            1, trt_buffers_[buffer_map["curr_stereo_feat"]].size());
        stereo_trans_pinned_.Reserve(static_cast<size_t>(N_img) * 16 * sizeof(float));
    }

    if (buffer_map.count("cam_params") || buffer_map.count("mlp_input")) {
        int cp_idx = buffer_map.count("cam_params") ? buffer_map["cam_params"] : buffer_map["mlp_input"];
        cam_params_pinned_.Reserve(static_cast<size_t>(N_img * cam_params_size) * sizeof(float));
        InitCamParams(cams2ego_rot, cams2ego_trans, cams_intrin);
        CHECK_CUDA(cudaMemcpy(trt_buffers_[cp_idx].data(), cam_params_pinned_.data(),
                              std::min(trt_buffers_[cp_idx].size(), cam_params_pinned_.size()),
                              cudaMemcpyHostToDevice));
    }

    auto upload_lss = [&](const std::string& name, const std::vector<int>& vec) {
        if (buffer_map.count(name) && !vec.empty()) {
            CHECK_CUDA(cudaMemcpy(trt_buffers_[buffer_map[name]].data(), vec.data(),
                                  vec.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
    };
    upload_lss("ranks_bev", ranks_bev_vec);
    upload_lss("ranks_depth", ranks_depth_vec);
    upload_lss("ranks_feat", ranks_feat_vec);
    upload_lss("interval_starts", interval_starts_vec);
    upload_lss("interval_lengths", interval_lengths_vec);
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
        model_config = YAML::LoadFile(config_file);
    } catch (const std::exception& e) {
        return Status::IoError("Failed loading model config YAML '" + config_file + "': " + e.what());
    }

    if (!model_config["data_config"] || !model_config["grid_config"] || !model_config["model"]) {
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
    }
    down_sample = model_config["model"]["down_sample"].as<int>();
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
    transform_size = model_config["transform_size"] ? model_config["transform_size"].as<int>() : 6;
    cam_params_size = model_config["cam_params_size"] ? model_config["cam_params_size"].as<int>() : 27;
    bevpool_channel = (model_config["model"] && model_config["model"]["bevpool_channels"])
                          ? model_config["model"]["bevpool_channels"].as<int>()
                          : 64;

    if (pred_det3d) {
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

    float offset_h = static_cast<float>(crop_h) / resize_radio;
    float offset_w = static_cast<float>(crop_w) / resize_radio;
    SamplingMode sampling_mode = SamplingMode::kBilinear;
    if (model_config["sampling"] && model_config["sampling"].as<std::string>() == "nearest") {
        sampling_mode = SamplingMode::kNearest;
    }
    printf("[BEVDet] Preprocess sampling: %s\n",
           sampling_mode == SamplingMode::kBilinear ? "bilinear" : "nearest");
    preprocess_ptr = std::make_unique<PreprocessGPU>(
        N_img, src_img_h, src_img_w,
        input_img_h, input_img_w, 0,
        mean.data(), std.data(),
        offset_h, offset_w, resize_radio,
        sampling_mode);
    return Status::Ok();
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
        // Logical current byte size = actual current shape bytes
        if (size < cap) {
            // Keep allocated capacity >= cap while remembering logical bytes via Reserve(size, false)
            TRT_RETURN_IF_ERROR(trt_buffers_[i].Reserve(size, false));
        }
    }

    size_t det_heads = pred_det3d ? (class_num_pre_task.size() * 6) : 0;
    size_t occ_heads = (pred_occ && buffer_map.count("cls_occ_label")) ? 1 : 0;
    post_buffer_vec_.assign(det_heads + occ_heads, nullptr);
    size_t start_ind = 0;
    det3d_output_fp16 = false;

    if (pred_det3d) {
        for (size_t i = 0; i < class_num_pre_task.size(); i++) {
            std::string suf = "_" + std::to_string(i);
            auto resolve_head = [&](const std::string &base, bool required) -> int {
                if (buffer_map.count(base + suf)) return buffer_map[base + suf];
                if (i == 0 && buffer_map.count(base)) return buffer_map[base];
                if (required) {
                    fprintf(stderr, "[BEVDet] Missing required Det3D output tensor: %s%s\n", base.c_str(), suf.c_str());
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
            if (i == 0) {
                det3d_output_fp16 = (trt_engine->getTensorDataType(tensor_names_[r_idx].c_str()) == nvinfer1::DataType::kHALF);
            }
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

void BEVDet::BindAllTensorAddresses() {
    for (size_t i = 0; i < tensor_names_.size(); ++i) {
        trt_context->setTensorAddress(tensor_names_[i].c_str(), trt_buffers_[i].data());
    }
}

void BEVDet::InitViewTransformer(std::vector<int> &ranks_bev_vec,
                                 std::vector<int> &ranks_depth_vec,
                                 std::vector<int> &ranks_feat_vec,
                                 std::vector<int> &interval_starts_vec,
                                 std::vector<int> &interval_lengths_vec) {
    TRT_NVTX_SCOPE("BEVDet::InitViewTransformer");
    const int num_points = N_img * depth_num * feat_h * feat_w;
    std::vector<Eigen::Vector3f> frustum(num_points);

    Eigen::Matrix3f inv_post = post_rot.inverse();
    for (int i = 0; i < N_img; i++) {
        Eigen::Matrix3f inv_intrin = cams_intrin[i].inverse();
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
                    pt = cams2ego_rot[i] * (inv_intrin * pt) + cams2ego_trans[i].translation();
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

    valid_feat_num = static_cast<int>(kept.size());
    ranks_bev_vec.resize(valid_feat_num);
    ranks_depth_vec.resize(valid_feat_num);
    ranks_feat_vec.resize(valid_feat_num);
    std::vector<int> order(valid_feat_num);

    for (int i = 0; i < valid_feat_num; i++) {
        const Eigen::Vector3f &p = frustum[kept[i]];
        ranks_bev_vec[i] = static_cast<int>(p.z()) * xgrid_num * ygrid_num +
                           static_cast<int>(p.y()) * xgrid_num + static_cast<int>(p.x());
        order[i] = i;
    }

    thrust::sort_by_key(ranks_bev_vec.begin(), ranks_bev_vec.end(), order.begin());

    const int hw = feat_h * feat_w;
    const int dhw = depth_num * hw;
    for (int i = 0; i < valid_feat_num; i++) {
        int orig_idx = kept[order[i]];
        ranks_depth_vec[i] = orig_idx;
        int cam_i = orig_idx / dhw;
        int u = orig_idx % hw;
        ranks_feat_vec[i] = cam_i * hw + u;
    }

    interval_starts_vec.clear();
    interval_lengths_vec.clear();
    if (valid_feat_num > 0) {
        interval_starts_vec.push_back(0);
        int len = 1;
        for (int i = 1; i < valid_feat_num; i++) {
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
    unique_bev_num = static_cast<int>(interval_lengths_vec.size());
    printf("valid_feat_num: %d, unique_bev_num: %d\n", valid_feat_num, unique_bev_num);
}

Status BEVDet::DeserializeTRTEngine(const std::string &engine_file, bool verify_manifest) {
    if (verify_manifest) {
        std::string mpath = EngineManifest::ManifestPathForEngine(engine_file);
        auto m_or = EngineManifest::Load(mpath);
        if (m_or.ok()) {
            Status v = m_or.value().ValidateAgainstRuntime(device_id_);
            if (!v.ok()) {
                return v;
            }
            printf("[BEVDet] Verified engine manifest: %s (TRT=%d, sm_%d, %s)\n",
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

Status BEVDet::InitEngine(const std::string &engine_file, bool verify_manifest) {
    TRT_RETURN_IF_ERROR(DeserializeTRTEngine(engine_file, verify_manifest));

    trt_context.reset(trt_engine->createExecutionContext());
    if (!trt_context) {
        return Status::TensorRtError("Failed creating TensorRT IExecutionContext");
    }

    const int nb_io = trt_engine->getNbIOTensors();
    tensor_names_.resize(nb_io);
    buffer_map.clear();

    for (int i = 0; i < nb_io; ++i) {
        std::string bname(trt_engine->getIOTensorName(i));
        tensor_names_[i] = bname;
        buffer_map[bname] = i;

        if (trt_engine->getTensorIOMode(bname.c_str()) != nvinfer1::TensorIOMode::kINPUT) {
            continue;
        }
        nvinfer1::Dims dim = trt_engine->getTensorShape(bname.c_str());
        if (bname == "img" || bname == "images") {
            trt_context->setInputShape(bname.c_str(), nvinfer1::Dims4{N_img, 3, input_img_h, input_img_w});
        } else if (bname == "ranks_depth" || bname == "ranks_feat" || bname == "ranks_bev") {
            trt_context->setInputShape(bname.c_str(), nvinfer1::Dims{1, {valid_feat_num}});
        } else if (bname == "interval_starts" || bname == "interval_lengths") {
            trt_context->setInputShape(bname.c_str(), nvinfer1::Dims{1, {unique_bev_num}});
        } else if (bname == "adj_feats") {
            nvinfer1::Dims d{};
            d.nbDims = 5;
            int temporal_c = bevpool_channel * std::max(1, zgrid_num);
            d.d[0] = (dim.d[0] > 0) ? dim.d[0] : 1;
            d.d[1] = (dim.d[1] > 0) ? dim.d[1] : std::max(1, adj_num);
            d.d[2] = (dim.d[2] > 0) ? dim.d[2] : temporal_c;
            d.d[3] = (dim.d[3] > 0) ? dim.d[3] : bev_h;
            d.d[4] = (dim.d[4] > 0) ? dim.d[4] : bev_w;
            trt_context->setInputShape(bname.c_str(), d);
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
            trt_context->setInputShape(bname.c_str(), d);
        } else if (bname == "flag") {
            nvinfer1::Dims d = dim;
            for (int k = 0; k < d.nbDims; ++k) if (d.d[k] < 0) d.d[k] = 1;
            trt_context->setInputShape(bname.c_str(), d);
        } else if (HasDynamicDim(dim)) {
            nvinfer1::Dims opt = trt_engine->getProfileShape(bname.c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
            if (opt.nbDims > 0) trt_context->setInputShape(bname.c_str(), opt);
        }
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

void BEVDet::InvalidateGraphs() {
    if (infer_stream) cudaStreamSynchronize(infer_stream);
    if (infer_graph_exec) { cudaGraphExecDestroy(infer_graph_exec); infer_graph_exec = nullptr; }
    if (infer_graph) { cudaGraphDestroy(infer_graph); infer_graph = nullptr; }
    graph_captured = false;
    for (int s = 0; s < 2; ++s) {
        if (slot_graph_exec[s]) { cudaGraphExecDestroy(slot_graph_exec[s]); slot_graph_exec[s] = nullptr; }
        if (slot_graph[s]) { cudaGraphDestroy(slot_graph[s]); slot_graph[s] = nullptr; }
        slot_graph_ready[s] = false;
    }
}

void BEVDet::ResetTemporalState() {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (adj_frame_ptr) adj_frame_ptr->reset();
    if (stereo_frame_ptr) stereo_frame_ptr->reset();
}

void BEVDet::GetAdjBEVFeature(const std::string &curr_scene_token,
                              const Eigen::Quaternion<float> &ego2global_rot,
                              const Eigen::Translation3f &ego2global_trans) {
    if (!adj_frame_ptr || !buffer_map.count("adj_feats") ||
        !buffer_map.count("transforms") || !buffer_map.count("flag")) {
        return;
    }
    TRT_NVTX_SCOPE_COLOR("BEVDet::GetAdjBEVFeature", 0xFFEA4335u);

    int32_t flag = 1;
    if (!adj_frame_ptr->isInit() || adj_frame_ptr->lastScenesToken() != curr_scene_token) {
        adj_frame_ptr->reset();
        flag = 0;
    }

    float* tf_host = transforms_pinned_.as<float>();
    const int adj_idx = buffer_map["adj_feats"];
    size_t buf_size = trt_buffers_[adj_idx].size() / static_cast<size_t>(adj_num);

    for (int i = 0; i < adj_num; i++) {
        const void* adj_buffer = adj_frame_ptr->getFrameBuffer(i);
        CHECK_CUDA(cudaMemcpyAsync(static_cast<char*>(trt_buffers_[adj_idx].data()) + i * buf_size,
                                   adj_buffer, buf_size, cudaMemcpyDeviceToDevice, infer_stream));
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
    CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[tf_idx].data(), tf_host,
                               static_cast<size_t>(adj_num * transform_size) * sizeof(float),
                               cudaMemcpyHostToDevice, infer_stream));

    *flag_pinned_.as<int32_t>() = flag;
    int fl_idx = buffer_map["flag"];
    CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[fl_idx].data(), flag_pinned_.data(),
                               std::min(trt_buffers_[fl_idx].size(), sizeof(int32_t)),
                               cudaMemcpyHostToDevice, infer_stream));
}

void BEVDet::GetStereoInputs(const std::string &curr_scene_token,
                             const Eigen::Quaternion<float> &ego2global_rot,
                             const Eigen::Translation3f &ego2global_trans) {
    if (!stereo_frame_ptr) return;
    TRT_NVTX_SCOPE_COLOR("BEVDet::GetStereoInputs", 0xFF9C27B0u);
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
            CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[prev_idx].data(), stereo_frame_ptr->getFrameBuffer(0),
                                       trt_buffers_[prev_idx].size(), cudaMemcpyDeviceToDevice, infer_stream));
        } else {
            CHECK_CUDA(cudaMemsetAsync(trt_buffers_[prev_idx].data(), 0,
                                       trt_buffers_[prev_idx].size(), infer_stream));
        }
    }

    if (trans_idx >= 0 && stereo_trans_pinned_.data()) {
        float* mats = stereo_trans_pinned_.as<float>();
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
        CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[trans_idx].data(), mats,
                                   std::min(trt_buffers_[trans_idx].size(), stereo_trans_pinned_.size()),
                                   cudaMemcpyHostToDevice, infer_stream));
    }
}

void BEVDet::ComputeCurr2AdjTransformHost(const Eigen::Quaternion<float> &curr_ego2global_rot,
                                          const Eigen::Quaternion<float> &adj_ego2global_rot,
                                          const Eigen::Translation3f &curr_ego2global_trans,
                                          const Eigen::Translation3f &adj_ego2global_trans,
                                          float* transform_host) {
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

void BEVDet::UpdateSceneCalibration(const camParams &param) {
    if (is_load_input_from_torch || static_cast<int>(param.cams_intrin.size()) != N_img ||
        static_cast<int>(param.cams2ego_rot.size()) != N_img ||
        static_cast<int>(param.cams2ego_trans.size()) != N_img) {
        return;
    }
    bool changed = false;
    for (int i = 0; i < N_img; ++i) {
        if ((cams_intrin[i] - param.cams_intrin[i]).cwiseAbs().maxCoeff() > 1e-4f ||
            (cams2ego_rot[i].matrix() - param.cams2ego_rot[i].matrix()).cwiseAbs().maxCoeff() > 1e-4f ||
            (cams2ego_trans[i].translation() - param.cams2ego_trans[i].translation()).cwiseAbs().maxCoeff() > 1e-4f) {
            changed = true;
            break;
        }
    }
    if (!changed) return;

    TRT_NVTX_SCOPE("BEVDet::UpdateSceneCalibration");
    cams_intrin = param.cams_intrin;
    cams2ego_rot = param.cams2ego_rot;
    cams2ego_trans = param.cams2ego_trans;

    std::vector<int> ranks_bev_vec, ranks_depth_vec, ranks_feat_vec;
    std::vector<int> interval_starts_vec, interval_lengths_vec;
    InitViewTransformer(ranks_bev_vec, ranks_depth_vec, ranks_feat_vec,
                        interval_starts_vec, interval_lengths_vec);

    auto update_1d_int = [&](const std::string &name, const std::vector<int> &vec) {
        if (!buffer_map.count(name)) return;
        int idx = buffer_map[name];
        size_t bytes = vec.size() * sizeof(int);
        trt_buffers_[idx].Reserve(bytes, false);
        trt_context->setInputShape(name.c_str(), nvinfer1::Dims{1, {static_cast<int64_t>(vec.size())}});
        trt_context->setTensorAddress(name.c_str(), trt_buffers_[idx].data());
        CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[idx].data(), vec.data(), bytes,
                                   cudaMemcpyHostToDevice, infer_stream));
    };

    update_1d_int("ranks_bev", ranks_bev_vec);
    update_1d_int("ranks_depth", ranks_depth_vec);
    update_1d_int("ranks_feat", ranks_feat_vec);
    update_1d_int("interval_starts", interval_starts_vec);
    update_1d_int("interval_lengths", interval_lengths_vec);

    if (buffer_map.count("cam_params") || buffer_map.count("mlp_input")) {
        int cp_idx = buffer_map.count("cam_params") ? buffer_map["cam_params"] : buffer_map["mlp_input"];
        cam_params_pinned_.Reserve(static_cast<size_t>(N_img * cam_params_size) * sizeof(float));
        InitCamParams(cams2ego_rot, cams2ego_trans, cams_intrin);
        CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[cp_idx].data(), cam_params_pinned_.data(),
                                   std::min(trt_buffers_[cp_idx].size(), cam_params_pinned_.size()),
                                   cudaMemcpyHostToDevice, infer_stream));
    }

    InvalidateGraphs();
    printf("[BEVDet] Updated calibration for scene %s (valid_feat=%d, unique_bev=%d)\n",
           param.scene_token.c_str(), valid_feat_num, unique_bev_num);
}

void BEVDet::ExecuteCoreComputeGraph() {
    const bool has_occ = pred_occ && occ_label_u8_dev && buffer_map.count("cls_occ_label");
    const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;

    auto enqueue_body = [&]() {
        trt_context->enqueueV3(infer_stream);
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev, static_cast<int>(occ_voxel_num), infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev,
                                       occ_voxel_num * sizeof(uint8_t), cudaMemcpyDeviceToHost, infer_stream));
        }
    };

    if (!pred_panoptic) {
        if (!graph_captured) {
            // Execute once normally to finish any TRT lazy resource init, then capture static compute graph
            enqueue_body();
            CHECK_CUDA(cudaStreamSynchronize(infer_stream));

            CHECK_CUDA(cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeThreadLocal));
            enqueue_body();
            CHECK_CUDA(cudaStreamEndCapture(infer_stream, &infer_graph));
            CHECK_CUDA(cudaGraphInstantiate(&infer_graph_exec, infer_graph, nullptr, nullptr, 0));
            graph_captured = true;
        } else {
            CHECK_CUDA(cudaGraphLaunch(infer_graph_exec, infer_stream));
        }
    } else {
        enqueue_body();
        if (panoptic_post_ptr) {
            int ctr_idx = buffer_map["inst_center"];
            int off_idx = buffer_map["inst_offset"];
            nvinfer1::Dims ctr_dim = trt_context->getTensorShape("inst_center");
            int ctr_c = (ctr_dim.nbDims >= 2 && ctr_dim.d[1] > 0) ? static_cast<int>(ctr_dim.d[1]) : 1;
            panoptic_post_ptr->Run(
                occ_label_u8_dev,
                trt_buffers_[ctr_idx].data(),
                trt_engine->getTensorDataType("inst_center") == nvinfer1::DataType::kHALF, ctr_c,
                trt_buffers_[off_idx].data(),
                trt_engine->getTensorDataType("inst_offset") == nvinfer1::DataType::kHALF,
                occ_inst_id_dev, infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(occ_inst_id_host, occ_inst_id_dev,
                                       occ_voxel_num * sizeof(int32_t), cudaMemcpyDeviceToHost, infer_stream));
        }
    }
}

Status BEVDet::DoInferSensor(const SensorBatchInput &sensor_batch,
                             const camParams &param,
                             std::vector<Box> &out_detections,
                             float *pre_ms,
                             float *trt_ms,
                             float *post_ms) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (!init_status_.ok()) return init_status_;
    TRT_NVTX_SCOPE("BEVDet::DoInferSensor");

    UpdateSceneCalibration(param);

    auto pre_start = high_resolution_clock::now();
    preprocess_ptr->DoPreprocessSensor(sensor_batch, trt_buffers_[img_binding_idx].data(), infer_stream);
    auto trt_start = high_resolution_clock::now();

    if (use_adj) {
        GetAdjBEVFeature(param.scene_token, param.ego2global_rot, param.ego2global_trans);
    }
    if (use_stereo) {
        GetStereoInputs(param.scene_token, param.ego2global_rot, param.ego2global_trans);
    }

    ExecuteCoreComputeGraph();

    if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
        adj_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_bevfeat"]].data(),
                                       param.scene_token,
                                       param.ego2global_rot,
                                       param.ego2global_trans,
                                       infer_stream);
    }
    if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
        stereo_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_stereo_feat"]].data(),
                                          param.scene_token,
                                          param.ego2global_rot,
                                          param.ego2global_trans,
                                          infer_stream);
    }

    if (pred_det3d && postprocess_ptr) {
        // PostprocessGPU runs async on infer_stream and synchronizes at completion
        postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), out_detections, det3d_output_fp16, infer_stream);
    } else {
        TRT_RETURN_IF_CUDA_ERROR(cudaStreamSynchronize(infer_stream));
    }

    auto post_end = high_resolution_clock::now();
    if (pre_ms) *pre_ms = static_cast<float>(duration<double, std::milli>(trt_start - pre_start).count());
    if (trt_ms) *trt_ms = static_cast<float>(duration<double, std::milli>(post_end - trt_start).count());
    if (post_ms) *post_ms = 0.0f;
    return Status::Ok();
}

int BEVDet::DoInfer(const camsData& cam_data, std::vector<Box> &out_detections, float &cost_time, int idx) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    if (!init_status_.ok()) return EXIT_FAILURE;
    TRT_NVTX_SCOPE("BEVDet::DoInfer");

    UpdateSceneCalibration(cam_data.param);

    auto pre_start = high_resolution_clock::now();
    if (is_load_input_from_torch) {
        int img_size_num = N_img * input_img_h * input_img_w * 3;
        std::vector<float> img_processed_host(img_size_num);
        ReadPtrTxt(debug_in_from_torch_path + "torch_out_for_c_debug_0/torch_img.txt",
                   img_processed_host.data(), img_size_num);
        if (trt_engine->getTensorDataType(img_tensor_name_.c_str()) == nvinfer1::DataType::kHALF) {
            std::vector<uint16_t> fp16_buf(img_size_num);
            for (int i = 0; i < img_size_num; ++i) {
                __half h = __float2half(img_processed_host[i]);
                std::memcpy(&fp16_buf[i], &h, sizeof(uint16_t));
            }
            CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[img_binding_idx].data(), fp16_buf.data(),
                                       img_size_num * sizeof(uint16_t), cudaMemcpyHostToDevice, infer_stream));
        } else {
            CHECK_CUDA(cudaMemcpyAsync(trt_buffers_[img_binding_idx].data(), img_processed_host.data(),
                                       img_size_num * sizeof(float), cudaMemcpyHostToDevice, infer_stream));
        }
    } else {
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
    }
    auto start = high_resolution_clock::now();

    if (use_adj) {
        GetAdjBEVFeature(cam_data.param.scene_token,
                         cam_data.param.ego2global_rot,
                         cam_data.param.ego2global_trans);
    }
    if (use_stereo) {
        GetStereoInputs(cam_data.param.scene_token,
                        cam_data.param.ego2global_rot,
                        cam_data.param.ego2global_trans);
    }

    ExecuteCoreComputeGraph();

    if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
        adj_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_bevfeat"]].data(),
                                       cam_data.param.scene_token,
                                       cam_data.param.ego2global_rot,
                                       cam_data.param.ego2global_trans,
                                       infer_stream);
    }
    if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
        stereo_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_stereo_feat"]].data(),
                                          cam_data.param.scene_token,
                                          cam_data.param.ego2global_rot,
                                          cam_data.param.ego2global_trans,
                                          infer_stream);
    }

    if (!pred_det3d || idx <= 2) {
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
    }
    auto end = high_resolution_clock::now();

    if (pred_det3d && postprocess_ptr) {
        postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), out_detections, det3d_output_fp16, infer_stream);
    }

    if (is_result_save && pred_occ && occ_label_u8_host) {
        SavePtrTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt", occ_label_u8_host, static_cast<int>(occ_voxel_num));
        if (panoptic_post_ptr && occ_inst_id_host) {
            printf("Panoptic detected instances: %d\n", panoptic_post_ptr->GetLastInstanceCount());
            SavePtrTxt(debug_file_save_path + "bevdet_occ_inst_result_cpu.txt", occ_inst_id_host, static_cast<int>(occ_voxel_num));
        }
    }

    auto post_end = high_resolution_clock::now();
    duration<double, std::milli> pre_t = start - pre_start;
    duration<double, std::milli> engine_t = end - start;
    duration<double, std::milli> post_t = post_end - end;
    duration<double, std::milli> infer_t = post_end - pre_start;

    cost_time = static_cast<float>(infer_t.count());
    if (idx <= 2) {
        printf("[%d] Preprocess=%.3f ms | TRT=%.3f ms | Post=%.3f ms | Total=%.3f ms\n",
               idx + 1, pre_t.count(), engine_t.count(), post_t.count(), infer_t.count());
    }
    return EXIT_SUCCESS;
}

BEVDet::~BEVDet() {
    InvalidateGraphs();
    if (occ_inst_id_host) cudaFreeHost(occ_inst_id_host);
    if (occ_inst_id_dev) cudaFree(occ_inst_id_dev);
    if (occ_label_u8_host) cudaFreeHost(occ_label_u8_host);
    if (occ_label_u8_dev) cudaFree(occ_label_u8_dev);
    if (infer_stream) cudaStreamDestroy(infer_stream);
    // RAII members (trt_buffers_, pinned buffers, trt_context, trt_engine, trt_runtime) clean up in reverse order!
}

void BEVDet::Benchmark(const camsData &cam_data, int warmup, int iters, bool dump_layers) {
    if (!init_status_.ok()) return;
    cudaEvent_t e0, e1, e2, e3, e4;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventCreate(&e2));
    CHECK_CUDA(cudaEventCreate(&e3));
    CHECK_CUDA(cudaEventCreate(&e4));

    const bool has_occ = pred_occ && occ_label_u8_dev && buffer_map.count("cls_occ_label");
    const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;
    size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);

    if (use_adj) GetAdjBEVFeature(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans);
    if (use_stereo) GetStereoInputs(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans);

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
        if (use_adj) GetAdjBEVFeature(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans);
        if (use_stereo) GetStereoInputs(cam_data.param.scene_token, cam_data.param.ego2global_rot, cam_data.param.ego2global_trans);
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
    }

    for (int i = 0; i < warmup; ++i) {
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        trt_context->enqueueV3(infer_stream);
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev, static_cast<int>(occ_voxel_num), infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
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
        if (has_occ) pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev, static_cast<int>(occ_voxel_num), infer_stream);
        CHECK_CUDA(cudaEventRecord(e3, infer_stream));
        if (has_occ) CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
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
        pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev, static_cast<int>(occ_voxel_num), infer_stream);
        CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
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
    if (pred_det3d && postprocess_ptr) {
        std::vector<Box> det_boxes;
        auto d0 = high_resolution_clock::now();
        const int det_iters = 20;
        for (int i = 0; i < det_iters; ++i) {
            det_boxes.clear();
            postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), det_boxes, det3d_output_fp16, infer_stream);
        }
        auto d1 = high_resolution_clock::now();
        printf("[BENCH] Postprocess Det3D (NMS)  : mean=%.3f ms (%zu boxes, %s, stream-async)\n",
               duration<double, std::milli>(d1 - d0).count() / det_iters,
               det_boxes.size(), det3d_output_fp16 ? "FP16" : "FP32");
    }
    printf("[BENCH] GPU Pipeline (enqueueV3) : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_tot.mean, s_tot.minv, s_tot.p50, s_tot.p95, 1000.0 / s_tot.mean);
    printf("[BENCH] GPU Pipeline (CUDA Graph): mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_grp.mean, s_grp.minv, s_grp.p50, s_grp.p95, 1000.0 / s_grp.mean);

    if (dump_layers) {
        // Use an isolated execution context for profiling so trt_context never carries
        // persistent IProfiler hooks into subsequent CUDA Graph capture / pipeline execution!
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
            else if (name.find("FusedOccHead") != std::string::npos || name.find("StereoCostVolume") != std::string::npos) sum_head += avg;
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

void BEVDet::PrepareSlotGraph(int slot, const uchar* imgs_dev, uint8_t* occ_u8_host, int src_y_offset) {
    assert(slot == 0 || slot == 1);
    slot_imgs_dev[slot] = imgs_dev;
    slot_occ_host[slot] = occ_u8_host;
    slot_src_y_offset[slot] = src_y_offset;

    if (slot_graph_exec[slot]) { cudaGraphExecDestroy(slot_graph_exec[slot]); slot_graph_exec[slot] = nullptr; }
    if (slot_graph[slot]) { cudaGraphDestroy(slot_graph[slot]); slot_graph[slot] = nullptr; }

    const bool has_occ = pred_occ && occ_label_u8_dev && occ_u8_host && buffer_map.count("cls_occ_label");
    size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);
    const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;

    // Warmup TRT once on stream prior to graph capture
    preprocess_ptr->DoPreprocess(imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream, src_y_offset);
    trt_context->enqueueV3(infer_stream);
    if (has_occ) {
        pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev, static_cast<int>(occ_voxel_num), infer_stream);
        CHECK_CUDA(cudaMemcpyAsync(occ_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    // Capture full slot CUDA Graph (works for 1f, 4D, Stereo, Det3D, OCC, and Panoptic!)
    CHECK_CUDA(cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeThreadLocal));
    preprocess_ptr->DoPreprocess(imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream, src_y_offset);
    trt_context->enqueueV3(infer_stream);
    if (has_occ) {
        pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev, static_cast<int>(occ_voxel_num), infer_stream);
        CHECK_CUDA(cudaMemcpyAsync(occ_u8_host, occ_label_u8_dev, u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
    }
    CHECK_CUDA(cudaStreamEndCapture(infer_stream, &slot_graph[slot]));
    CHECK_CUDA(cudaGraphInstantiate(&slot_graph_exec[slot], slot_graph[slot], nullptr, nullptr, 0));
    slot_graph_ready[slot] = true;
}

void BEVDet::LaunchSlotAsync(int slot, cudaEvent_t done_event, const TemporalPoseInfo* pose) {
    assert((slot == 0 || slot == 1) && slot_graph_ready[slot]);
    TRT_NVTX_SCOPE_COLOR("BEVDet::LaunchSlotAsync", 0xFF4285F4u);

    TemporalPoseInfo default_pose;
    const TemporalPoseInfo& cur_pose = pose ? *pose : default_pose;

    // Upload real per-frame temporal/stereo history & transforms BEFORE launching CUDA Graph!
    if (use_adj) {
        GetAdjBEVFeature(cur_pose.scene_token, cur_pose.ego2global_rot, cur_pose.ego2global_trans);
    }
    if (use_stereo) {
        GetStereoInputs(cur_pose.scene_token, cur_pose.ego2global_rot, cur_pose.ego2global_trans);
    }

    if (slot_graph_exec[slot]) {
        CHECK_CUDA(cudaGraphLaunch(slot_graph_exec[slot], infer_stream));
    } else {
        const bool has_occ = pred_occ && occ_label_u8_dev && slot_occ_host[slot] && buffer_map.count("cls_occ_label");
        size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);
        const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;
        preprocess_ptr->DoPreprocess(slot_imgs_dev[slot], trt_buffers_[img_binding_idx].data(),
                                     infer_stream, slot_src_y_offset[slot]);
        trt_context->enqueueV3(infer_stream);
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev, static_cast<int>(occ_voxel_num), infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(slot_occ_host[slot], occ_label_u8_dev, u8_bytes,
                                       cudaMemcpyDeviceToHost, infer_stream));
        }
    }

    // Save current temporal/stereo features into ring buffer AFTER CUDA Graph completes on stream
    if (use_adj && adj_frame_ptr && buffer_map.count("curr_bevfeat")) {
        adj_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_bevfeat"]].data(),
                                       cur_pose.scene_token,
                                       cur_pose.ego2global_rot,
                                       cur_pose.ego2global_trans,
                                       infer_stream);
    }
    if (use_stereo && stereo_frame_ptr && buffer_map.count("curr_stereo_feat")) {
        stereo_frame_ptr->saveFrameBuffer(trt_buffers_[buffer_map["curr_stereo_feat"]].data(),
                                          cur_pose.scene_token,
                                          cur_pose.ego2global_rot,
                                          cur_pose.ego2global_trans,
                                          infer_stream);
    }

    if (done_event) {
        CHECK_CUDA(cudaEventRecord(done_event, infer_stream));
    }
    cudaError_t q = cudaStreamQuery(infer_stream);
    if (q != cudaSuccess && q != cudaErrorNotReady) {
        CHECK_CUDA(q);
    }
}

void BEVDet::DecodeSlotDet3D(std::vector<Box> &out_detections) {
    if (pred_det3d && postprocess_ptr) {
        out_detections.clear();
        postprocess_ptr->DoPostprocess(post_buffer_vec_.data(), out_detections, det3d_output_fp16, infer_stream);
    }
}

void BEVDet::SyncInferStream() {
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));
}

void BEVDet::SaveOccLabel(const uint8_t* occ_u8_host) {
    if (is_result_save && pred_occ && occ_u8_host) {
        SavePtrTxt(debug_file_save_path + "bevdet_occ_label_result_cpu.txt",
                   const_cast<uint8_t*>(occ_u8_host), static_cast<int>(occ_voxel_num));
    }
}
