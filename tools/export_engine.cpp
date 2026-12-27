#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <yaml-cpp/yaml.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "common.h"
#include "cuda_utils.h"
#include "status.h"
#include "engine_manifest.h"
#include "cpu_jpegdecoder.h"
#include "data.h"
#include "preprocess.h"
#include "alignbev_plugin.h"
#include "bevpoolv2_plugin.h"
#include "dfa_plugin.h"
#include "gatherbev_plugin.h"
#include "occhead_plugin.h"
#include "stereo_cost_volume_plugin.h"

using namespace nvinfer1;
using trt_bev_occ::TrtUniquePtr;
using trt_bev_occ::EngineManifest;
using trt_bev_occ::TensorSpecMeta;

static Logger gLogger(ILogger::Severity::kERROR);

struct ExportProfileCfg {
    int ncams = 6;
    int src_h = 900;
    int src_w = 1600;
    int img_h = 256;
    int img_w = 704;
    int crop_h = 140;
    int crop_w = 0;
    float resize_test = 0.0f;
    float mean[3] = {123.675f, 116.28f, 103.53f};
    float std[3]  = {58.395f, 57.12f, 57.375f};
    std::vector<std::string> cams = {
        "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"
    };

    int down_sample = 16;
    float depth_start = 1.0f, depth_end = 45.0f, depth_step = 0.5f;
    float x_start = -40.0f, x_end = 40.0f, x_step = 0.4f;
    float y_start = -40.0f, y_end = 40.0f, y_step = 0.4f;
    float z_start = -1.0f,  z_end = 5.4f,  z_step = 6.4f;

    int depth_num = 88;
    int bev_h = 200;
    int bev_w = 200;
    int bev_z = 1;
    bool use_adj = false;
    int adj_num = 0;
    int bevpool_channels = 64;
    int transform_size = 6;
    int cam_params_size = 27;
    bool use_stereo = false;
    bool use_sid = false;
    bool use_sparse4d = false;
    bool to_rgb = false;
    SamplingMode sampling_mode = SamplingMode::kBilinear;
    int stereo_channels = 64;
    int stereo_downsample = 4;

    int ranks_min = -1, ranks_opt = -1, ranks_max = -1;
    int intervals_min = -1, intervals_opt = -1, intervals_max = -1;
};

static bool pathExists(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

static bool isDirectory(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static ExportProfileCfg LoadExportProfile(const std::string &yaml_path,
                                          std::string &resolved_model_cfg_path) {
    ExportProfileCfg c;
    resolved_model_cfg_path = yaml_path;
    if (yaml_path.empty()) {
        c.ranks_min = 1; c.ranks_opt = 305000; c.ranks_max = 370000;
        c.intervals_min = 1; c.intervals_opt = 22000; c.intervals_max = 30000;
        return c;
    }

    YAML::Node cfg = YAML::LoadFile(yaml_path);
    if (cfg["ModelConfig"]) {
        resolved_model_cfg_path = cfg["ModelConfig"].as<std::string>();
        cfg = YAML::LoadFile(resolved_model_cfg_path);
    }

    if (cfg["mean"] && cfg["mean"].size() >= 3) {
        for (int i = 0; i < 3; ++i) c.mean[i] = cfg["mean"][i].as<float>();
    }
    if (cfg["std"] && cfg["std"].size() >= 3) {
        for (int i = 0; i < 3; ++i) c.std[i] = cfg["std"][i].as<float>();
    }
    if (cfg["data_config"]) {
        auto dc = cfg["data_config"];
        if (dc["Ncams"]) c.ncams = dc["Ncams"].as<int>();
        if (dc["cams"]) c.cams = dc["cams"].as<std::vector<std::string>>();
        if (dc["src_size"]) {
            c.src_h = dc["src_size"][0].as<int>();
            c.src_w = dc["src_size"][1].as<int>();
        }
        if (dc["input_size"]) {
            c.img_h = dc["input_size"][0].as<int>();
            c.img_w = dc["input_size"][1].as<int>();
        }
        if (dc["crop"]) {
            c.crop_h = dc["crop"][0].as<int>();
            c.crop_w = dc["crop"][1].as<int>();
        }
        if (dc["resize_test"]) c.resize_test = dc["resize_test"].as<float>();
    }
    if (cfg["model"]) {
        auto mc = cfg["model"];
        if (mc["down_sample"]) c.down_sample = mc["down_sample"].as<int>();
        if (mc["bevpool_channels"]) c.bevpool_channels = mc["bevpool_channels"].as<int>();
        if (mc["stereo_channels"]) c.stereo_channels = mc["stereo_channels"].as<int>();
        if (mc["stereo_downsample"]) c.stereo_downsample = mc["stereo_downsample"].as<int>();
    }
    if (cfg["grid_config"]) {
        auto gc = cfg["grid_config"];
        if (gc["depth"]) {
            c.depth_start = gc["depth"][0].as<float>();
            c.depth_end   = gc["depth"][1].as<float>();
            c.depth_step  = gc["depth"][2].as<float>();
            c.depth_num   = static_cast<int>(std::round((c.depth_end - c.depth_start) / c.depth_step));
        }
        if (gc["x"]) {
            c.x_start = gc["x"][0].as<float>();
            c.x_end   = gc["x"][1].as<float>();
            c.x_step  = gc["x"][2].as<float>();
            c.bev_w   = static_cast<int>(std::round((c.x_end - c.x_start) / c.x_step));
        }
        if (gc["y"]) {
            c.y_start = gc["y"][0].as<float>();
            c.y_end   = gc["y"][1].as<float>();
            c.y_step  = gc["y"][2].as<float>();
            c.bev_h   = static_cast<int>(std::round((c.y_end - c.y_start) / c.y_step));
        }
        if (gc["z"]) {
            c.z_start = gc["z"][0].as<float>();
            c.z_end   = gc["z"][1].as<float>();
            c.z_step  = gc["z"][2].as<float>();
            c.bev_z   = std::max(1, static_cast<int>(std::round((c.z_end - c.z_start) / c.z_step)));
        }
    }
    if (cfg["use_adj"]) c.use_adj = cfg["use_adj"].as<bool>();
    if (cfg["adj_num"]) c.adj_num = cfg["adj_num"].as<int>();
    if (cfg["use_stereo"]) c.use_stereo = cfg["use_stereo"].as<bool>();
    if (cfg["sid"]) c.use_sid = cfg["sid"].as<bool>();
    if ((cfg["use_sparse4d"] && cfg["use_sparse4d"].as<bool>()) ||
        (cfg["paradigm"] && cfg["paradigm"].as<std::string>() == "sparse4d")) {
        c.use_sparse4d = true;
    }
    c.to_rgb = cfg["to_rgb"] ? cfg["to_rgb"].as<bool>() : c.use_sparse4d;
    if (cfg["sampling"] && cfg["sampling"].as<std::string>() == "nearest") {
        c.sampling_mode = SamplingMode::kNearest;
    }
    if (cfg["transform_size"]) c.transform_size = cfg["transform_size"].as<int>();
    if (cfg["cam_params_size"]) c.cam_params_size = cfg["cam_params_size"].as<int>();

    if (cfg["trt_profile"]) {
        auto tp = cfg["trt_profile"];
        if (tp["ranks_min"]) c.ranks_min = tp["ranks_min"].as<int>();
        if (tp["ranks_opt"]) c.ranks_opt = tp["ranks_opt"].as<int>();
        if (tp["ranks_max"]) c.ranks_max = tp["ranks_max"].as<int>();
        if (tp["intervals_min"]) c.intervals_min = tp["intervals_min"].as<int>();
        if (tp["intervals_opt"]) c.intervals_opt = tp["intervals_opt"].as<int>();
        if (tp["intervals_max"]) c.intervals_max = tp["intervals_max"].as<int>();
    }

    const int feat_h = std::max(1, c.img_h / c.down_sample);
    const int feat_w = std::max(1, c.img_w / c.down_sample);
    const int total_frustum = std::max(16, c.ncams * c.depth_num * feat_h * feat_w);
    const int total_cells   = std::max(16, c.bev_h * c.bev_w * c.bev_z);

    if (c.ranks_min < 0) c.ranks_min = 1;
    if (c.ranks_opt < 0) c.ranks_opt = std::max(c.ranks_min, static_cast<int>(total_frustum * 0.82f));
    if (c.ranks_max < 0) c.ranks_max = std::max(c.ranks_opt, total_frustum);

    const int max_unique = std::min(total_frustum, total_cells);
    if (c.intervals_min < 0) c.intervals_min = 1;
    if (c.intervals_opt < 0) {
        float fill_ratio = (c.bev_z > 1) ? 0.25f : 0.55f;
        c.intervals_opt = std::min(max_unique, std::max(c.intervals_min, static_cast<int>(total_cells * fill_ratio)));
    }
    if (c.intervals_max < 0) c.intervals_max = std::max(c.intervals_opt, max_unique);

    return c;
}

static bool hasDynamicDim(const Dims &d) {
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] < 0) return true;
    }
    return false;
}

static size_t dimsVolume(const Dims &d) {
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        int64_t dim = static_cast<int64_t>(d.d[i]);
        v *= static_cast<size_t>(dim > 0 ? dim : 1);
    }
    return v;
}

static void ResolveInputProfile(ITensor *it, const ExportProfileCfg &cfg,
                                Dims &d_min, Dims &d_opt, Dims &d_max) {
    std::string name(it->getName());
    Dims orig = it->getDimensions();
    d_min = orig; d_opt = orig; d_max = orig;

    if (name == "img" || name == "images") {
        if (orig.nbDims == 5) {
            Dims d{};
            d.nbDims = 5;
            d.d[0] = 1; d.d[1] = cfg.ncams; d.d[2] = 3; d.d[3] = cfg.img_h; d.d[4] = cfg.img_w;
            d_min = d_opt = d_max = d;
        } else {
            d_min = d_opt = d_max = Dims4{cfg.ncams, 3, cfg.img_h, cfg.img_w};
        }
    } else if (name == "ranks_depth" || name == "ranks_feat" || name == "ranks_bev") {
        d_min = Dims{1, {cfg.ranks_min}};
        d_opt = Dims{1, {cfg.ranks_opt}};
        d_max = Dims{1, {cfg.ranks_max}};
    } else if (name == "interval_starts" || name == "interval_lengths") {
        d_min = Dims{1, {cfg.intervals_min}};
        d_opt = Dims{1, {cfg.intervals_opt}};
        d_max = Dims{1, {cfg.intervals_max}};
    } else if (name == "adj_feats") {
        if (hasDynamicDim(orig)) {
            int adj = std::max(1, cfg.adj_num);
            int temporal_c = cfg.bevpool_channels * std::max(1, cfg.bev_z);
            Dims d{};
            d.nbDims = 5;
            d.d[0] = (orig.d[0] > 0) ? orig.d[0] : 1;
            d.d[1] = (orig.d[1] > 0) ? orig.d[1] : adj;
            d.d[2] = (orig.d[2] > 0) ? orig.d[2] : temporal_c;
            d.d[3] = (orig.d[3] > 0) ? orig.d[3] : cfg.bev_h;
            d.d[4] = (orig.d[4] > 0) ? orig.d[4] : cfg.bev_w;
            d_min = d_opt = d_max = d;
        }
    } else if (name == "transforms") {
        if (hasDynamicDim(orig)) {
            int adj = std::max(1, cfg.adj_num);
            Dims d{};
            d.nbDims = orig.nbDims;
            if (orig.nbDims == 3) {
                d.d[0] = (orig.d[0] > 0) ? orig.d[0] : 1;
                d.d[1] = (orig.d[1] > 0) ? orig.d[1] : adj;
                d.d[2] = (orig.d[2] > 0) ? orig.d[2] : cfg.transform_size;
            } else {
                d.d[0] = (orig.d[0] > 0) ? orig.d[0] : adj;
                d.d[1] = (orig.d[1] > 0) ? orig.d[1] : cfg.transform_size;
            }
            d_min = d_opt = d_max = d;
        }
    } else if (name == "flag") {
        if (hasDynamicDim(orig)) {
            Dims d = orig;
            for (int i = 0; i < d.nbDims; ++i) {
                if (d.d[i] < 0) d.d[i] = 1;
            }
            d_min = d_opt = d_max = d;
        }
    } else if (name == "cam_params" || name == "mlp_input") {
        if (hasDynamicDim(orig)) {
            Dims d = orig;
            if (d.nbDims == 3) {
                if (d.d[0] < 0) d.d[0] = 1;
                if (d.d[1] < 0) d.d[1] = cfg.ncams;
                if (d.d[2] < 0) d.d[2] = cfg.cam_params_size;
            } else if (d.nbDims == 2) {
                if (d.d[0] < 0) d.d[0] = cfg.ncams;
                if (d.d[1] < 0) d.d[1] = cfg.cam_params_size;
            }
            d_min = d_opt = d_max = d;
        }
    } else if (name == "prev_stereo_feat" || name == "adj_stereo_feat" || name == "stereo_feat") {
        if (hasDynamicDim(orig)) {
            Dims d = orig;
            int sh = std::max(1, cfg.img_h / cfg.stereo_downsample);
            int sw = std::max(1, cfg.img_w / cfg.stereo_downsample);
            if (d.nbDims == 4) {
                if (d.d[0] < 0) d.d[0] = cfg.ncams;
                if (d.d[1] < 0) d.d[1] = cfg.stereo_channels;
                if (d.d[2] < 0) d.d[2] = sh;
                if (d.d[3] < 0) d.d[3] = sw;
            }
            d_min = d_opt = d_max = d;
        }
    } else if (name == "curr2adjsensor" || name == "stereo_trans") {
        if (hasDynamicDim(orig)) {
            Dims d = orig;
            if (d.nbDims == 4) {
                if (d.d[0] < 0) d.d[0] = 1;
                if (d.d[1] < 0) d.d[1] = cfg.ncams;
                if (d.d[2] < 0) d.d[2] = 4;
                if (d.d[3] < 0) d.d[3] = 4;
            }
            d_min = d_opt = d_max = d;
        }
    } else if (hasDynamicDim(orig)) {
        Dims d = orig;
        for (int i = 0; i < d.nbDims; ++i) {
            if (d.d[i] < 0) d.d[i] = 1;
        }
        d_min = d_opt = d_max = d;
    }
}

static bool HasExplicitQDQ(const INetworkDefinition *network) {
    for (int i = 0; i < network->getNbLayers(); ++i) {
        LayerType t = network->getLayer(i)->getType();
        if (t == LayerType::kQUANTIZE || t == LayerType::kDEQUANTIZE) {
            return true;
        }
    }
    return false;
}

static bool IsSensitiveName(const std::string &name) {
    static const char *kPatterns[] = {
        "img_neck", "lateral_convs", "fpn_convs",
        "depth_net", "depth_conv", "context_conv", "depth_mlp", "context_mlp",
        "depth_se", "context_se", "cost_volumn", "pre_process_net",
        "img_bev_encoder_neck", "up2",
        "occ_head", "final_conv", "predicter",
        "aux_centerness", "task_heads", "heatmap", "reg", "height", "dim",
        "rot", "vel", "inst_center", "inst_offset", "bev_pool", "FusedOccHead",
        // Sparse4D sensitive transformer decoder / geometry / tracking head layers
        "anchor_encoder", "kps_generator", "refine", "cls_layers", "quality_layers",
        "camera_encoder", "weights_fc", "fc_before", "fc_after", "output_proj",
        "identity_fc", "DeformableAttentionAggr", "/head/", "/layers.", "/layers_",
        "pos_fc", "size_fc", "yaw_fc", "vel_fc"
    };
    for (const char *p : kPatterns) {
        if (name.find(p) != std::string::npos) return true;
    }
    if (name.find("img_bev_encoder_backbone") != std::string::npos &&
        name.find("downsample") != std::string::npos) {
        return true;
    }
    return false;
}

static void ProtectSensitiveLayersFP16(INetworkDefinition *network, bool is_sparse4d_net = false) {
    if (is_sparse4d_net) {
        int kept_fp16 = 0;
        int int8_eligible_conv = 0;
        for (int i = 0; i < network->getNbLayers(); ++i) {
            ILayer *l = network->getLayer(i);
            LayerType t = l->getType();
            bool is_compute = (t == LayerType::kCONVOLUTION || t == LayerType::kDECONVOLUTION ||
                               t == LayerType::kMATRIX_MULTIPLY || t == LayerType::kSOFTMAX);
#if NV_TENSORRT_MAJOR < 10
            is_compute = is_compute || (t == LayerType::kFULLY_CONNECTED);
#endif
            if (!is_compute) continue;

            std::string lname = l->getName() ? l->getName() : "";
            // For Sparse4D, quantize ONLY the 2D CNN image backbone (+ FPN neck) Convs to INT8.
            // Keep ALL Transformer decoder MHA/FFN/AnchorEncoder/Projection/DFA/Refine layers in FP16/FP32!
            bool is_cnn_backbone = (t == LayerType::kCONVOLUTION) &&
                                   (lname.find("img_backbone") != std::string::npos ||
                                    lname.find("img_neck") != std::string::npos);
            if (!is_cnn_backbone) {
                if (!l->precisionIsSet()) {
                    l->setPrecision(DataType::kHALF);
                    for (int o = 0; o < l->getNbOutputs(); ++o) {
                        ITensor *ot = l->getOutput(o);
                        if (ot && (ot->getType() == DataType::kFLOAT || ot->getType() == DataType::kHALF)) {
                            l->setOutputType(o, DataType::kHALF);
                        }
                    }
                }
                kept_fp16++;
            } else {
                int8_eligible_conv++;
            }
        }
        printf("[INT8-PTQ] Sparse4D sensitive-layer protection: kept %d decoder/head layers in FP16, %d backbone/FPN Convs eligible for INT8\n",
               kept_fp16, int8_eligible_conv);
        return;
    }

    std::set<const ITensor *> sensitive_tensors;
    std::set<const ITensor *> post_bevpool_tensors;
    for (int i = 0; i < network->getNbOutputs(); ++i) {
        sensitive_tensors.insert(network->getOutput(i));
    }
    for (int i = 0; i < network->getNbLayers(); ++i) {
        ILayer *l = network->getLayer(i);
        LayerType t = l->getType();
        if (t == LayerType::kSOFTMAX || t == LayerType::kPLUGIN_V2) {
            for (int k = 0; k < l->getNbInputs(); ++k) {
                if (l->getInput(k)) sensitive_tensors.insert(l->getInput(k));
            }
            if (t == LayerType::kPLUGIN_V2) {
                for (int o = 0; o < l->getNbOutputs(); ++o) {
                    if (l->getOutput(o)) post_bevpool_tensors.insert(l->getOutput(o));
                }
            }
        }
    }
    for (int i = 0; i < network->getNbLayers(); ++i) {
        ILayer *l = network->getLayer(i);
        if (l->getType() == LayerType::kSHUFFLE) {
            bool touches = false;
            for (int k = 0; k < l->getNbInputs(); ++k) {
                if (post_bevpool_tensors.count(l->getInput(k))) { touches = true; break; }
            }
            if (touches) {
                for (int o = 0; o < l->getNbOutputs(); ++o) {
                    if (l->getOutput(o)) post_bevpool_tensors.insert(l->getOutput(o));
                }
            }
        }
    }
    for (int hop = 0; hop < 3; ++hop) {
        std::set<const ITensor *> next_set = sensitive_tensors;
        for (int i = 0; i < network->getNbLayers(); ++i) {
            ILayer *l = network->getLayer(i);
            LayerType t = l->getType();
            if (t == LayerType::kSLICE || t == LayerType::kSHUFFLE ||
                t == LayerType::kELEMENTWISE || t == LayerType::kACTIVATION ||
                t == LayerType::kCONCATENATION || t == LayerType::kUNARY ||
                t == LayerType::kSCALE || t == LayerType::kRESIZE) {
                bool touches = false;
                for (int o = 0; o < l->getNbOutputs(); ++o) {
                    if (sensitive_tensors.count(l->getOutput(o))) { touches = true; break; }
                }
                if (touches) {
                    for (int k = 0; k < l->getNbInputs(); ++k) {
                        if (l->getInput(k)) next_set.insert(l->getInput(k));
                    }
                }
            }
        }
        sensitive_tensors.swap(next_set);
    }

    int kept_fp16 = 0;
    int int8_eligible_conv = 0;
    for (int i = 0; i < network->getNbLayers(); ++i) {
        ILayer *l = network->getLayer(i);
        LayerType t = l->getType();
        bool is_compute = (t == LayerType::kCONVOLUTION || t == LayerType::kDECONVOLUTION ||
                           t == LayerType::kMATRIX_MULTIPLY || t == LayerType::kSOFTMAX);
#if NV_TENSORRT_MAJOR < 10
        is_compute = is_compute || (t == LayerType::kFULLY_CONNECTED);
#endif
        if (!is_compute) continue;

        std::string lname = l->getName() ? l->getName() : "";
        bool sensitive = (t == LayerType::kSOFTMAX) || IsSensitiveName(lname);
        for (int o = 0; o < l->getNbOutputs() && !sensitive; ++o) {
            if (sensitive_tensors.count(l->getOutput(o))) sensitive = true;
        }
        for (int k = 0; k < l->getNbInputs() && !sensitive; ++k) {
            if (post_bevpool_tensors.count(l->getInput(k))) sensitive = true;
        }

        if (sensitive) {
            l->setPrecision(DataType::kHALF);
            for (int o = 0; o < l->getNbOutputs(); ++o) {
                ITensor *ot = l->getOutput(o);
                if (ot && (ot->getType() == DataType::kFLOAT || ot->getType() == DataType::kHALF)) {
                    l->setOutputType(o, DataType::kHALF);
                }
            }
            kept_fp16++;
        } else {
            int8_eligible_conv++;
        }
    }
    printf("[INT8-PTQ] Sensitive-layer protection: kept %d layers in FP16, %d Conv/MatMul layers eligible for INT8\n",
           kept_fp16, int8_eligible_conv);
}

struct CalibLSSGeometry {
    std::vector<int> ranks_depth;
    std::vector<int> ranks_feat;
    std::vector<int> ranks_bev;
    std::vector<int> interval_starts;
    std::vector<int> interval_lengths;
    std::vector<float> cam_params;
};

static CalibLSSGeometry ComputeCalibGeometry(const ExportProfileCfg &cfg, const camParams &cp) {
    CalibLSSGeometry g;
    float resize_radio = std::max(static_cast<float>(cfg.img_h) / cfg.src_h,
                                  static_cast<float>(cfg.img_w) / cfg.src_w) + cfg.resize_test;
    Eigen::Matrix3f post_rot;
    post_rot << resize_radio, 0, 0,
                0, resize_radio, 0,
                0, 0, 1;
    Eigen::Translation3f post_trans(-static_cast<float>(cfg.crop_w), -static_cast<float>(cfg.crop_h), 0.0f);

    const int feat_h = cfg.img_h / cfg.down_sample;
    const int feat_w = cfg.img_w / cfg.down_sample;
    const int num_points = cfg.ncams * cfg.depth_num * feat_h * feat_w;

    std::vector<Eigen::Vector3f> frustum(num_points);
    for (int i = 0; i < cfg.ncams; ++i) {
        Eigen::Matrix3f inv_intrin = cp.cams_intrin[i].inverse();
        Eigen::Matrix3f inv_post = post_rot.inverse();
        for (int d_ = 0; d_ < cfg.depth_num; ++d_) {
            float depth_val = cfg.use_sid
                ? std::exp(std::log(cfg.depth_start) +
                           static_cast<float>(d_) / static_cast<float>(cfg.depth_num - 1) *
                           std::log((cfg.depth_end - 1.0f) / cfg.depth_start))
                : (static_cast<float>(d_) * cfg.depth_step + cfg.depth_start);
            for (int h_ = 0; h_ < feat_h; ++h_) {
                float py = static_cast<float>(h_) * (cfg.img_h - 1) / (feat_h - 1);
                for (int w_ = 0; w_ < feat_w; ++w_) {
                    int offset = i * cfg.depth_num * feat_h * feat_w + d_ * feat_h * feat_w + h_ * feat_w + w_;
                    Eigen::Vector3f pt(static_cast<float>(w_) * (cfg.img_w - 1) / (feat_w - 1), py, depth_val);
                    pt -= post_trans.translation();
                    pt = inv_post * pt;
                    pt.x() *= pt.z();
                    pt.y() *= pt.z();
                    pt = cp.cams2ego_rot[i] * (inv_intrin * pt) + cp.cams2ego_trans[i].translation();
                    pt -= Eigen::Vector3f(cfg.x_start, cfg.y_start, cfg.z_start);
                    pt.x() = static_cast<float>(static_cast<int>(pt.x() / cfg.x_step));
                    pt.y() = static_cast<float>(static_cast<int>(pt.y() / cfg.y_step));
                    pt.z() = static_cast<float>(static_cast<int>(pt.z() / cfg.z_step));
                    frustum[offset] = pt;
                }
            }
        }
    }

    std::vector<int> kept;
    kept.reserve(num_points);
    for (int i = 0; i < num_points; ++i) {
        int gx = static_cast<int>(frustum[i].x());
        int gy = static_cast<int>(frustum[i].y());
        int gz = static_cast<int>(frustum[i].z());
        if (gx >= 0 && gx < cfg.bev_w && gy >= 0 && gy < cfg.bev_h && gz >= 0 && gz < cfg.bev_z) {
            kept.push_back(i);
        }
    }

    const int valid_n = static_cast<int>(kept.size());
    std::vector<int> raw_bev(valid_n);
    std::vector<int> order(valid_n);
    for (int i = 0; i < valid_n; ++i) {
        const Eigen::Vector3f &p = frustum[kept[i]];
        raw_bev[i] = static_cast<int>(p.z()) * cfg.bev_w * cfg.bev_h +
                     static_cast<int>(p.y()) * cfg.bev_w + static_cast<int>(p.x());
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return raw_bev[a] < raw_bev[b];
    });

    g.ranks_bev.resize(valid_n);
    g.ranks_depth.resize(valid_n);
    g.ranks_feat.resize(valid_n);
    const int hw = feat_h * feat_w;
    const int dhw = cfg.depth_num * hw;
    for (int i = 0; i < valid_n; ++i) {
        int orig_idx = kept[order[i]];
        g.ranks_bev[i] = raw_bev[order[i]];
        g.ranks_depth[i] = orig_idx;
        int cam_i = orig_idx / dhw;
        int u = orig_idx % hw;
        g.ranks_feat[i] = cam_i * hw + u;
    }

    if (valid_n > 0) {
        g.interval_starts.push_back(0);
        int len = 1;
        for (int i = 1; i < valid_n; ++i) {
            if (g.ranks_bev[i] != g.ranks_bev[i - 1]) {
                g.interval_starts.push_back(i);
                g.interval_lengths.push_back(len);
                len = 1;
            } else {
                len++;
            }
        }
        g.interval_lengths.push_back(len);
    }

    g.cam_params.assign(cfg.ncams * cfg.cam_params_size, 0.0f);
    for (int i = 0; i < cfg.ncams; ++i) {
        float *dst = g.cam_params.data() + i * cfg.cam_params_size;
        dst[0] = cp.cams_intrin[i](0, 0);
        dst[1] = cp.cams_intrin[i](1, 1);
        dst[2] = cp.cams_intrin[i](0, 2);
        dst[3] = cp.cams_intrin[i](1, 2);
        dst[4] = post_rot(0, 0);
        dst[5] = post_rot(0, 1);
        dst[6] = post_trans.translation()(0);
        dst[7] = post_rot(1, 0);
        dst[8] = post_rot(1, 1);
        dst[9] = post_trans.translation()(1);
        dst[10] = 1.f; dst[11] = 0.f; dst[12] = 0.f; dst[13] = 1.f; dst[14] = 1.f;
        Eigen::Matrix3f R = cp.cams2ego_rot[i].matrix();
        Eigen::Vector3f T = cp.cams2ego_trans[i].translation();
        dst[15] = R(0, 0); dst[16] = R(0, 1); dst[17] = R(0, 2); dst[18] = T(0);
        dst[19] = R(1, 0); dst[20] = R(1, 1); dst[21] = R(1, 2); dst[22] = T(1);
        dst[23] = R(2, 0); dst[24] = R(2, 1); dst[25] = R(2, 2); dst[26] = T(2);
    }
    return g;
}

struct CalibDataset {
    camParams cam_param;
    std::vector<std::vector<std::string>> sample_img_files;
};

static void LoadTimeSequenceSamples(const std::string &dir, const ExportProfileCfg &cfg,
                                    std::vector<std::string> &cams, int max_samples,
                                    std::string &cam_yaml_path, CalibDataset &ds) {
    YAML::Node root = YAML::LoadFile(dir + "/time_sequence.yaml");
    YAML::Node seq = (root.IsMap() && root["time_sequence"]) ? root["time_sequence"] : root;
    if (!seq.IsSequence()) return;

    for (size_t i = 0; i < seq.size() && static_cast<int>(ds.sample_img_files.size()) < max_samples; ++i) {
        int idx = seq[i].as<int>();
        char buf[64];
        snprintf(buf, sizeof(buf), "/samples_info/sample%04d.yaml", idx);
        std::string sp = dir + buf;
        if (!pathExists(sp)) continue;
        YAML::Node sn = YAML::LoadFile(sp);
        camParams cp(sn, cfg.ncams, cams);
        bool all_ok = true;
        for (const auto &f : cp.imgs_file) {
            if (!pathExists(f)) { all_ok = false; break; }
        }
        if (all_ok) {
            if (ds.sample_img_files.empty()) cam_yaml_path = sp;
            ds.sample_img_files.push_back(cp.imgs_file);
        }
    }
}

static CalibDataset LoadCalibDataset(const ExportProfileCfg &cfg, const std::string &calib_data, int max_samples) {
    CalibDataset ds;
    std::vector<std::string> cams = cfg.cams;

    std::string cam_yaml_path = "sample0/sample0000.yaml";
    std::vector<std::string> default_imgs;
    for (const auto &c : cams) default_imgs.push_back("sample0/imgs/" + c + ".jpg");

    if (!calib_data.empty() && !isDirectory(calib_data) && pathExists(calib_data)) {
        YAML::Node y = YAML::LoadFile(calib_data);
        if (y["CamConfig"]) cam_yaml_path = y["CamConfig"].as<std::string>();
        if (y["sample"]) {
            std::vector<std::string> imgs;
            std::vector<std::string> names;
            for (auto it : y["sample"]) {
                names.push_back(it.first.as<std::string>());
                imgs.push_back(it.second.as<std::string>());
            }
            if (static_cast<int>(imgs.size()) == cfg.ncams) {
                cams = names;
                ds.sample_img_files.push_back(imgs);
            }
        }
        if (y["dataset_info"] && ds.sample_img_files.empty()) {
            std::string di = y["dataset_info"].as<std::string>();
            if (isDirectory(di) && pathExists(di + "/time_sequence.yaml")) {
                LoadTimeSequenceSamples(di, cfg, cams, max_samples, cam_yaml_path, ds);
            }
        }
    } else if (!calib_data.empty() && isDirectory(calib_data)) {
        if (pathExists(calib_data + "/time_sequence.yaml")) {
            LoadTimeSequenceSamples(calib_data, cfg, cams, max_samples, cam_yaml_path, ds);
        } else {
            std::vector<std::string> imgs;
            bool all_ok = true;
            for (const auto &c : cams) {
                std::string p = calib_data + "/" + c + ".jpg";
                if (!pathExists(p)) { all_ok = false; break; }
                imgs.push_back(p);
            }
            if (all_ok) ds.sample_img_files.push_back(imgs);
        }
    }

    if (ds.sample_img_files.empty()) {
        bool all_ok = true;
        for (const auto &f : default_imgs) {
            if (!pathExists(f)) { all_ok = false; break; }
        }
        if (all_ok) ds.sample_img_files.push_back(default_imgs);
    }

    if (pathExists(cam_yaml_path)) {
        YAML::Node cam_node = YAML::LoadFile(cam_yaml_path);
        ds.cam_param = camParams(cam_node, cfg.ncams, cams);
    }
    return ds;
}

template <typename BaseCalibrator>
class BEVInt8Calibrator : public BaseCalibrator {
public:
    BEVInt8Calibrator(const ExportProfileCfg &cfg,
                      const CalibDataset &dataset,
                      const CalibLSSGeometry &geom,
                      const INetworkDefinition &network,
                      const IOptimizationProfile &calib_profile,
                      const std::string &cache_file)
        : cfg_(cfg), dataset_(dataset), cache_file_(cache_file), cur_batch_(0) {
        float resize_radio = std::max(static_cast<float>(cfg_.img_h) / cfg_.src_h,
                                      static_cast<float>(cfg_.img_w) / cfg_.src_w) + cfg_.resize_test;
        float offset_h = static_cast<float>(cfg_.crop_h) / resize_radio;
        float offset_w = static_cast<float>(cfg_.crop_w) / resize_radio;
        int img_type_int = 0;
        for (int i = 0; i < network.getNbInputs(); ++i) {
            std::string n(network.getInput(i)->getName());
            if (n == "img" || n == "images") {
                img_type_int = static_cast<int>(network.getInput(i)->getType());
                break;
            }
        }
        preprocess_.reset(new PreprocessGPU(
            cfg_.ncams, cfg_.src_h, cfg_.src_w,
            cfg_.img_h, cfg_.img_w, img_type_int,
            cfg_.mean, cfg_.std, offset_h, offset_w, resize_radio,
            cfg_.sampling_mode, cfg_.to_rgb));

        CHECK_CUDA(cudaMalloc(&raw_imgs_dev_,
                              static_cast<size_t>(cfg_.ncams) * 3 * cfg_.src_w * cfg_.src_h * sizeof(uchar)));

        // Precompute realistic lidar2img [1, Ncams, 4, 4] for Sparse4D PTQ calibration
        std::vector<float> s4d_l2i(static_cast<size_t>(cfg_.ncams) * 16, 0.0f);
        if (!dataset_.cam_param.cams_intrin.empty() &&
            static_cast<int>(dataset_.cam_param.cams_intrin.size()) == cfg_.ncams) {
            Eigen::Matrix4f P_aug = Eigen::Matrix4f::Identity();
            P_aug(0, 0) = resize_radio;
            P_aug(0, 2) = -static_cast<float>(cfg_.crop_w);
            P_aug(1, 1) = resize_radio;
            P_aug(1, 2) = -static_cast<float>(cfg_.crop_h);

            Eigen::Matrix4f T_l2e = Eigen::Matrix4f::Identity();
            T_l2e.block<3, 3>(0, 0) = dataset_.cam_param.lidar2ego_rot.matrix();
            T_l2e.block<3, 1>(0, 3) = dataset_.cam_param.lidar2ego_trans.translation();

            for (int c = 0; c < cfg_.ncams; ++c) {
                Eigen::Matrix4f K4 = Eigen::Matrix4f::Identity();
                K4.block<3, 3>(0, 0) = dataset_.cam_param.cams_intrin[c];
                Eigen::Matrix4f T_c2e = Eigen::Matrix4f::Identity();
                T_c2e.block<3, 3>(0, 0) = dataset_.cam_param.cams2ego_rot[c].matrix();
                T_c2e.block<3, 1>(0, 3) = dataset_.cam_param.cams2ego_trans[c].translation();
                Eigen::Matrix4f L2I = P_aug * K4 * T_c2e.inverse() * T_l2e;
                for (int r = 0; r < 4; ++r) {
                    for (int k = 0; k < 4; ++k) {
                        s4d_l2i[static_cast<size_t>(c) * 16 + r * 4 + k] = L2I(r, k);
                    }
                }
            }
        } else {
            for (int c = 0; c < cfg_.ncams; ++c) {
                s4d_l2i[c * 16 + 0] = 500.0f; s4d_l2i[c * 16 + 2] = cfg_.img_w * 0.5f;
                s4d_l2i[c * 16 + 5] = 500.0f; s4d_l2i[c * 16 + 6] = cfg_.img_h * 0.5f;
                s4d_l2i[c * 16 + 10] = 1.0f;  s4d_l2i[c * 16 + 15] = 1.0f;
            }
        }

        for (int i = 0; i < network.getNbInputs(); ++i) {
            ITensor *it = network.getInput(i);
            std::string name(it->getName());
            Dims d = calib_profile.getDimensions(it->getName(), OptProfileSelector::kOPT);
            if (d.nbDims <= 0) d = it->getDimensions();
            size_t vol = dimsVolume(d);
            DataType dt = it->getType();
            size_t elem_sz = dataTypeToSize(dt);
            size_t bytes = vol * elem_sz;
            void *dev_ptr = nullptr;
            CHECK_CUDA(cudaMalloc(&dev_ptr, bytes));
            CHECK_CUDA(cudaMemset(dev_ptr, 0, bytes));

            if (name == "ranks_depth" && !geom.ranks_depth.empty()) {
                CHECK_CUDA(cudaMemcpy(dev_ptr, geom.ranks_depth.data(),
                                      std::min(bytes, geom.ranks_depth.size() * sizeof(int)),
                                      cudaMemcpyHostToDevice));
            } else if (name == "ranks_feat" && !geom.ranks_feat.empty()) {
                CHECK_CUDA(cudaMemcpy(dev_ptr, geom.ranks_feat.data(),
                                      std::min(bytes, geom.ranks_feat.size() * sizeof(int)),
                                      cudaMemcpyHostToDevice));
            } else if (name == "ranks_bev" && !geom.ranks_bev.empty()) {
                CHECK_CUDA(cudaMemcpy(dev_ptr, geom.ranks_bev.data(),
                                      std::min(bytes, geom.ranks_bev.size() * sizeof(int)),
                                      cudaMemcpyHostToDevice));
            } else if (name == "interval_starts" && !geom.interval_starts.empty()) {
                CHECK_CUDA(cudaMemcpy(dev_ptr, geom.interval_starts.data(),
                                      std::min(bytes, geom.interval_starts.size() * sizeof(int)),
                                      cudaMemcpyHostToDevice));
            } else if (name == "interval_lengths" && !geom.interval_lengths.empty()) {
                CHECK_CUDA(cudaMemcpy(dev_ptr, geom.interval_lengths.data(),
                                      std::min(bytes, geom.interval_lengths.size() * sizeof(int)),
                                      cudaMemcpyHostToDevice));
            } else if ((name == "cam_params" || name == "mlp_input") && !geom.cam_params.empty()) {
                CHECK_CUDA(cudaMemcpy(dev_ptr, geom.cam_params.data(),
                                      std::min(bytes, geom.cam_params.size() * sizeof(float)),
                                      cudaMemcpyHostToDevice));
            } else if (name == "transforms") {
                std::vector<float> id_t(vol, 0.0f);
                for (size_t k = 0; k + 5 < vol; k += 6) { id_t[k + 0] = 1.0f; id_t[k + 4] = 1.0f; }
                CHECK_CUDA(cudaMemcpy(dev_ptr, id_t.data(), bytes, cudaMemcpyHostToDevice));
            } else if (name == "curr2adjsensor" || name == "stereo_trans") {
                std::vector<float> id_m(vol, 0.0f);
                for (size_t k = 0; k + 15 < vol; k += 16) {
                    id_m[k + 0] = 1.0f; id_m[k + 5] = 1.0f; id_m[k + 10] = 1.0f; id_m[k + 15] = 1.0f;
                }
                CHECK_CUDA(cudaMemcpy(dev_ptr, id_m.data(), bytes, cudaMemcpyHostToDevice));
            } else if (name == "lidar2img") {
                CHECK_CUDA(cudaMemcpy(dev_ptr, s4d_l2i.data(),
                                      std::min(bytes, s4d_l2i.size() * sizeof(float)),
                                      cudaMemcpyHostToDevice));
            } else if (name == "image_wh") {
                std::vector<float> wh(vol, 0.0f);
                for (size_t k = 0; k + 1 < vol; k += 2) {
                    wh[k + 0] = static_cast<float>(cfg_.img_w);
                    wh[k + 1] = static_cast<float>(cfg_.img_h);
                }
                CHECK_CUDA(cudaMemcpy(dev_ptr, wh.data(), bytes, cudaMemcpyHostToDevice));
            } else if (name == "time_interval") {
                float dt = 0.5f;
                CHECK_CUDA(cudaMemcpy(dev_ptr, &dt, std::min(bytes, sizeof(float)), cudaMemcpyHostToDevice));
            } else if (name == "track_id") {
                std::vector<int32_t> tids(vol, -1);
                CHECK_CUDA(cudaMemcpy(dev_ptr, tids.data(), bytes, cudaMemcpyHostToDevice));
            }
            dev_bufs_[name] = dev_ptr;
        }
    }

    ~BEVInt8Calibrator() override {
        for (auto &kv : dev_bufs_) {
            if (kv.second) cudaFree(kv.second);
        }
        if (raw_imgs_dev_) cudaFree(raw_imgs_dev_);
    }

    int32_t getBatchSize() const noexcept override { return 1; }

    bool getBatch(void *bindings[], char const *names[], int32_t nbBindings) noexcept override {
        const size_t n_samples = dataset_.sample_img_files.size();
        if (n_samples == 0) {
            if (cur_batch_ >= 1) return false;
            cur_batch_++;
        } else {
            if (cur_batch_ >= n_samples) return false;
            std::vector<std::string> files = dataset_.sample_img_files[cur_batch_];
            std::vector<std::vector<char>> raw_jpegs;
            read_sample(files, raw_jpegs);
            decode_cpu(raw_jpegs, raw_imgs_dev_, cfg_.src_w, cfg_.src_h, 0);
            void *img_dst = dev_bufs_.count("img") ? dev_bufs_["img"]
                          : (dev_bufs_.count("images") ? dev_bufs_["images"] : nullptr);
            if (img_dst) {
                preprocess_->DoPreprocess(raw_imgs_dev_, img_dst, 0, 0);
                cudaDeviceSynchronize();
            }
            cur_batch_++;
        }

        for (int32_t i = 0; i < nbBindings; ++i) {
            auto it = dev_bufs_.find(names[i]);
            bindings[i] = (it != dev_bufs_.end()) ? it->second : nullptr;
        }
        return true;
    }

    void const *readCalibrationCache(std::size_t &length) noexcept override {
        cache_data_.clear();
        std::ifstream in(cache_file_, std::ios::binary);
        in >> std::noskipws;
        if (in.good()) {
            std::copy(std::istream_iterator<char>(in), std::istream_iterator<char>(),
                      std::back_inserter(cache_data_));
            printf("[INT8-PTQ] Loaded existing calibration cache: %s (%zu bytes)\n",
                   cache_file_.c_str(), cache_data_.size());
        }
        length = cache_data_.size();
        return cache_data_.empty() ? nullptr : cache_data_.data();
    }

    void writeCalibrationCache(void const *ptr, std::size_t length) noexcept override {
        if (!ptr || length == 0 || cache_file_.empty()) return;
        std::ofstream out(cache_file_, std::ios::binary);
        if (out.good()) {
            out.write(static_cast<const char *>(ptr), length);
            printf("[INT8-PTQ] Saved calibration cache: %s (%zu bytes)\n",
                   cache_file_.c_str(), length);
        }
    }

private:
    ExportProfileCfg cfg_;
    CalibDataset dataset_;
    std::string cache_file_;
    size_t cur_batch_;
    std::unique_ptr<PreprocessGPU> preprocess_;
    uchar *raw_imgs_dev_ = nullptr;
    std::map<std::string, void *> dev_bufs_;
    std::vector<char> cache_data_;
};

static void SaveEngineManifest(const std::string &trtFile,
                               const std::string &onnxFile,
                               const std::string &cfgFile,
                               const std::string &precision,
                               int device_id,
                               ICudaEngine *engine,
                               IExecutionContext *context) {
    EngineManifest manifest;
    manifest.trt_version = NV_TENSORRT_VERSION;
    manifest.cuda_version = CUDART_VERSION;
    manifest.sm_arch = EngineManifest::CurrentGpuSmArch(device_id);
    manifest.plugin_abi = trt_bev_occ::kPluginAbiVersion;
    manifest.precision = precision;
    manifest.onnx_file = onnxFile;
    manifest.config_file = cfgFile;
    manifest.config_digest = cfgFile.empty() ? "" : EngineManifest::ComputeFileFnv1a64(cfgFile);

    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i) {
        const char *name = engine->getIOTensorName(i);
        TensorSpecMeta meta;
        meta.name = name;
        meta.is_input = (engine->getTensorIOMode(name) == TensorIOMode::kINPUT);
        meta.dtype = dataTypeToString(engine->getTensorDataType(name));
        meta.shape = shapeToString(context->getTensorShape(name));
        manifest.tensors.push_back(std::move(meta));
    }

    std::string mpath = EngineManifest::ManifestPathForEngine(trtFile);
    auto st = manifest.Save(mpath);
    if (st.ok()) {
        printf("[Export] Wrote versioned manifest: %s (TRT %d, CUDA %d, sm_%d, plugin_abi=v%d)\n",
               mpath.c_str(), manifest.trt_version, manifest.cuda_version,
               manifest.sm_arch, manifest.plugin_abi);
    } else {
        fprintf(stderr, "[Export] Warning: %s\n", st.ToString().c_str());
    }
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Usage: ./export model.onnx model.engine [cfgs/model.yaml] [options]\n"
               "Options:\n"
               "  --fp16                      Build FP16 engine (default)\n"
               "  --fp32                      Build FP32 engine\n"
               "  --int8                      Build INT8+FP16 mixed-precision engine (auto Q/DQ or C++ PTQ)\n"
               "  --force                     Overwrite existing .engine file instead of loading it\n"
               "  --calib-algo entropy|minmax PTQ calibration algorithm (default: entropy)\n"
               "  --calib-data <yaml|dir>     Calibration launcher YAML, nuScenes data_infos dir, or 6-cam jpg dir\n"
               "  --calib-cache <file>        PTQ calibration cache path (default: <model.engine>.calib)\n"
               "  --calib-samples <N>         Max calibration frames (default: 64)\n"
               "  --int8-all                  Allow INT8 on sensitive depth/occ/det head layers too\n"
               "  --workspace-gb <N>          Workspace size in GB (default: 2)\n"
               "  --device <id>               CUDA device ordinal (default: 0)\n"
               "  --timing-cache <file>       Optional TensorRT ITimingCache file for faster rebuilds\n");
        return 0;
    }
    std::string onnxFile(argv[1]);
    std::string trtFile(argv[2]);
    std::string cfgFile;
    bool use_fp16 = true;
    bool use_int8 = false;
    bool force_rebuild = false;
    bool keep_sensitive_fp16 = true;
    std::string calib_algo = "entropy";
    std::string calib_data;
    std::string calib_cache;
    std::string timing_cache_path;
    int calib_samples = 64;
    size_t workspace_gb = 2;
    int device_id = 0;

    for (int i = 3; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--fp32") {
            use_fp16 = false;
            use_int8 = false;
        } else if (arg == "--fp16") {
            use_fp16 = true;
        } else if (arg == "--int8") {
            use_int8 = true;
            use_fp16 = true;
        } else if (arg == "--force") {
            force_rebuild = true;
        } else if (arg == "--int8-all") {
            keep_sensitive_fp16 = false;
        } else if (arg == "--calib-algo" && i + 1 < argc) {
            calib_algo = argv[++i];
        } else if (arg == "--calib-data" && i + 1 < argc) {
            calib_data = argv[++i];
        } else if (arg == "--calib-cache" && i + 1 < argc) {
            calib_cache = argv[++i];
        } else if (arg == "--calib-samples" && i + 1 < argc) {
            calib_samples = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--workspace-gb" && i + 1 < argc) {
            workspace_gb = static_cast<size_t>(std::max(1, std::atoi(argv[++i])));
        } else if (arg == "--device" && i + 1 < argc) {
            device_id = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--timing-cache" && i + 1 < argc) {
            timing_cache_path = argv[++i];
        } else if (cfgFile.empty() && arg[0] != '-') {
            cfgFile = arg;
        }
    }
    if (calib_cache.empty()) {
        calib_cache = trtFile + ".calib";
    }

    const std::string precision_str = use_int8 ? "INT8+FP16" : (use_fp16 ? "FP16" : "FP32");
    std::string resolved_model_cfg;
    ExportProfileCfg prof_cfg;
    try {
        prof_cfg = LoadExportProfile(cfgFile, resolved_model_cfg);
    } catch (const std::exception& e) {
        std::cerr << "[Export] Failed loading YAML '" << cfgFile << "': " << e.what() << std::endl;
        return 1;
    }
    if (std::getenv("TRT_VERBOSE")) {
        gLogger.reportableSeverity = ILogger::Severity::kVERBOSE;
    }
    CHECK_CUDA(cudaSetDevice(device_id));
    printf("[Export] TensorRT %d.%d.%d | CUDA %d | GPU[%d] sm_%d\n",
           NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH,
           CUDART_VERSION, device_id, EngineManifest::CurrentGpuSmArch(device_id));
    if (!resolved_model_cfg.empty()) {
        printf("[Export] Loaded config: %s (img=%dx3x%dx%d, depth=%d, bev=%dx%dx%d, adj=%d, stereo=%d, mode=%s)\n",
               resolved_model_cfg.c_str(), prof_cfg.ncams, prof_cfg.img_h, prof_cfg.img_w,
               prof_cfg.depth_num, prof_cfg.bev_h, prof_cfg.bev_w, prof_cfg.bev_z,
               prof_cfg.use_adj ? prof_cfg.adj_num : 0, prof_cfg.use_stereo ? 1 : 0,
               precision_str.c_str());
        printf("[Export] Dynamic profile: ranks=[%d, %d, %d], intervals=[%d, %d, %d]\n",
               prof_cfg.ranks_min, prof_cfg.ranks_opt, prof_cfg.ranks_max,
               prof_cfg.intervals_min, prof_cfg.intervals_opt, prof_cfg.intervals_max);
    }

    TrtUniquePtr<IRuntime> runtime;
    TrtUniquePtr<ICudaEngine> engine;
    std::map<std::string, Dims> opt_shapes_by_name;
    bool built_new_engine = false;

    if (!force_rebuild && access(trtFile.c_str(), F_OK) == 0) {
        std::ifstream engineFile(trtFile, std::ios::binary);
        engineFile.seekg(0, engineFile.end);
        std::streamoff fsize = engineFile.tellg();
        engineFile.seekg(0, engineFile.beg);
        std::vector<char> engineString(static_cast<size_t>(std::max<std::streamoff>(0, fsize)));
        engineFile.read(engineString.data(), fsize);
        if (engineString.empty()) {
            std::cerr << "Failed getting serialized engine!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded getting serialized engine!" << std::endl;
        runtime.reset(createInferRuntime(gLogger));
        engine.reset(runtime->deserializeCudaEngine(engineString.data(), engineString.size()));
        if (!engine) {
            std::cerr << "Failed loading engine (incompatible TRT version? pass --force to rebuild)!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded loading engine!" << std::endl;
    } else {
        TrtUniquePtr<IBuilder> builder(createInferBuilder(gLogger));
        if (!builder) {
            std::cerr << "Failed creating TensorRT builder!" << std::endl;
            return 1;
        }
#if NV_TENSORRT_MAJOR >= 10
        uint32_t net_flags = 0U;
#else
        uint32_t net_flags = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#endif
        TrtUniquePtr<INetworkDefinition> network(builder->createNetworkV2(net_flags));
        TrtUniquePtr<IBuilderConfig> config(builder->createBuilderConfig());
        config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, workspace_gb << 30UL);
        if (use_fp16) {
            config->setFlag(BuilderFlag::kFP16);
        }
        if (use_int8) {
            config->setFlag(BuilderFlag::kINT8);
        }
#if NV_TENSORRT_MAJOR < 10
        config->setFlag(BuilderFlag::kDIRECT_IO);
#endif
        config->setAvgTimingIterations(4);
        config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);

        TrtUniquePtr<ITimingCache> timing_cache;
        if (!timing_cache_path.empty()) {
            std::vector<char> tc_buf;
            std::ifstream tc_in(timing_cache_path, std::ios::binary | std::ios::ate);
            if (tc_in.is_open()) {
                std::streamsize sz = tc_in.tellg();
                if (sz > 0) {
                    tc_in.seekg(0, std::ios::beg);
                    tc_buf.resize(static_cast<size_t>(sz));
                    tc_in.read(tc_buf.data(), sz);
                }
            }
            timing_cache.reset(config->createTimingCache(tc_buf.data(), tc_buf.size()));
            if (timing_cache) {
                config->setTimingCache(*timing_cache, false);
                printf("[Export] Attached ITimingCache (%zu bytes): %s\n",
                       tc_buf.size(), timing_cache_path.c_str());
            }
        }

        TrtUniquePtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, gLogger));
        if (!parser->parseFromFile(onnxFile.c_str(), static_cast<int>(gLogger.reportableSeverity))) {
            std::cerr << "Failed parsing .onnx file: " << onnxFile << std::endl;
            for (int i = 0; i < parser->getNbErrors(); ++i) {
                auto *error = parser->getError(i);
                std::cerr << static_cast<int>(error->code()) << ": " << error->desc() << std::endl;
            }
            return 1;
        }
        std::cout << "Succeeded parsing .onnx file!" << std::endl;

        IOptimizationProfile *profile = builder->createOptimizationProfile();
        bool need_profile = false;
        int nbInputs = network->getNbInputs();

        bool is_sparse4d_net = prof_cfg.use_sparse4d;
        for (int i = 0; i < nbInputs; ++i) {
            std::string n(network->getInput(i)->getName());
            if (n == "lidar2img" || n == "temp_anchor") is_sparse4d_net = true;
        }

        for (int i = 0; i < nbInputs; ++i) {
            ITensor *it = network->getInput(i);
            std::string name(it->getName());
            if (use_fp16 && (name == "img" || name == "images" ||
                             name == "adj_feats" || name == "prev_stereo_feat" ||
                             name == "adj_stereo_feat" || name == "hist_feats")) {
                it->setType(DataType::kHALF);
            }
            Dims d_min, d_opt, d_max;
            ResolveInputProfile(it, prof_cfg, d_min, d_opt, d_max);
            opt_shapes_by_name[name] = d_opt;
            if (hasDynamicDim(it->getDimensions())) {
                need_profile = true;
            }
            profile->setDimensions(it->getName(), OptProfileSelector::kMIN, d_min);
            profile->setDimensions(it->getName(), OptProfileSelector::kOPT, d_opt);
            profile->setDimensions(it->getName(), OptProfileSelector::kMAX, d_max);
            std::cout << "  Input[" << i << "] " << name << " (" << dataTypeToString(it->getType())
                      << "): min=" << shapeToString(d_min)
                      << " opt=" << shapeToString(d_opt)
                      << " max=" << shapeToString(d_max) << std::endl;
        }
        if (use_fp16) {
            for (int i = 0; i < network->getNbOutputs(); ++i) {
                ITensor *ot = network->getOutput(i);
                std::string name(ot->getName());
                if (name == "curr_bevfeat" || name == "curr_stereo_feat" || name == "curr_mc_ms_feat") {
                    ot->setType(DataType::kHALF);
                }
            }
            // Sparse4D FP16 precision guard: pin only overflow-prone Div/Exp/Recip/Pow ops to FP32
            // (e.g. perspective z-clamp 1/1e-5 > FP16_MAX=65504 and exp(ln_dims)), letting LayerNorm/
            // Softmax/MatMul/Conv/DFA fuse natively in FP16 without excessive Reformat copies!
            if (is_sparse4d_net) {
                config->setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
                int guarded = 0;
                for (int i = 0; i < network->getNbLayers(); ++i) {
                    ILayer *l = network->getLayer(i);
                    LayerType lt = l->getType();
                    bool keep_fp32 = false;
                    if (lt == LayerType::kELEMENTWISE) {
                        auto *ew = static_cast<IElementWiseLayer *>(l);
                        if (ew->getOperation() == ElementWiseOperation::kDIV ||
                            ew->getOperation() == ElementWiseOperation::kPOW) {
                            keep_fp32 = true;
                        }
                    } else if (lt == LayerType::kUNARY) {
                        auto *un = static_cast<IUnaryLayer *>(l);
                        if (un->getOperation() == UnaryOperation::kEXP ||
                            un->getOperation() == UnaryOperation::kRECIP) {
                            keep_fp32 = true;
                        }
                    }
                    if (keep_fp32) {
                        bool is_float_in = false;
                        for (int k = 0; k < l->getNbInputs(); ++k) {
                            if (l->getInput(k) && l->getInput(k)->getType() == DataType::kFLOAT) {
                                is_float_in = true;
                                break;
                            }
                        }
                        if (is_float_in) {
                            l->setPrecision(DataType::kFLOAT);
                            for (int o = 0; o < l->getNbOutputs(); ++o) {
                                if (l->getOutput(o) && l->getOutput(o)->getType() == DataType::kFLOAT) {
                                    l->setOutputType(o, DataType::kFLOAT);
                                }
                            }
                            guarded++;
                        }
                    }
                }
                printf("[Export] Sparse4D FP16 precision guard: pinned %d Div/Pow/Exp/Recip ops to FP32\n", guarded);
            }
        }
        if (need_profile) {
            config->addOptimizationProfile(profile);
        }

        std::unique_ptr<IInt8Calibrator> calibrator;
        if (use_int8) {
            bool is_explicit_qdq = HasExplicitQDQ(network.get());
            if (is_explicit_qdq) {
                printf("[INT8-QDQ] Detected explicit QuantizeLinear/DequantizeLinear nodes -> Explicit Quantization mode\n");
                config->setInt8Calibrator(nullptr);
            } else {
                printf("[INT8-PTQ] No Q/DQ nodes found -> Running C++ PTQ calibration (algo=%s, cache=%s)\n",
                       calib_algo.c_str(), calib_cache.c_str());
                if (keep_sensitive_fp16) {
                    config->setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
                    ProtectSensitiveLayersFP16(network.get(), is_sparse4d_net);
                }
                CalibDataset ds = LoadCalibDataset(prof_cfg, calib_data, calib_samples);
                printf("[INT8-PTQ] Loaded %zu real 6-cam calibration frame(s)\n", ds.sample_img_files.size());
                CalibLSSGeometry geom;
                if (!is_sparse4d_net && !ds.cam_param.cams_intrin.empty()) {
                    geom = ComputeCalibGeometry(prof_cfg, ds.cam_param);
                    printf("[INT8-PTQ] Calibration LSS geometry: valid_feat=%zu, unique_bev=%zu\n",
                           geom.ranks_bev.size(), geom.interval_starts.size());
                }

                IOptimizationProfile *calib_profile = builder->createOptimizationProfile();
                for (int i = 0; i < nbInputs; ++i) {
                    ITensor *it = network->getInput(i);
                    std::string name(it->getName());
                    Dims d = opt_shapes_by_name[name];
                    if ((name == "ranks_depth" || name == "ranks_feat" || name == "ranks_bev") && !geom.ranks_bev.empty()) {
                        d = Dims{1, {static_cast<int32_t>(geom.ranks_bev.size())}};
                    } else if ((name == "interval_starts" || name == "interval_lengths") && !geom.interval_starts.empty()) {
                        d = Dims{1, {static_cast<int32_t>(geom.interval_starts.size())}};
                    }
                    calib_profile->setDimensions(it->getName(), OptProfileSelector::kMIN, d);
                    calib_profile->setDimensions(it->getName(), OptProfileSelector::kOPT, d);
                    calib_profile->setDimensions(it->getName(), OptProfileSelector::kMAX, d);
                }
                if (need_profile) {
                    config->setCalibrationProfile(calib_profile);
                }

                if (calib_algo == "minmax") {
                    calibrator.reset(new BEVInt8Calibrator<IInt8MinMaxCalibrator>(
                        prof_cfg, ds, geom, *network, *calib_profile, calib_cache));
                } else {
                    calibrator.reset(new BEVInt8Calibrator<IInt8EntropyCalibrator2>(
                        prof_cfg, ds, geom, *network, *calib_profile, calib_cache));
                }
                config->setInt8Calibrator(calibrator.get());
            }
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        TrtUniquePtr<IHostMemory> engineString(builder->buildSerializedNetwork(*network, *config));
        auto t1 = std::chrono::high_resolution_clock::now();
        if (!engineString || engineString->size() == 0) {
            std::cerr << "Failed building serialized engine!" << std::endl;
            return 1;
        }
        double build_sec = std::chrono::duration<double>(t1 - t0).count();
        printf("Succeeded building serialized engine in %.2f s (%.2f MB)!\n",
               build_sec, engineString->size() / (1024.0 * 1024.0));

        runtime.reset(createInferRuntime(gLogger));
        engine.reset(runtime->deserializeCudaEngine(engineString->data(), engineString->size()));
        if (!engine) {
            std::cerr << "Failed deserializing newly built engine!" << std::endl;
            return 1;
        }

        std::ofstream engineFile(trtFile, std::ios::binary | std::ios::trunc);
        if (!engineFile) {
            std::cerr << "Failed opening file to write: " << trtFile << std::endl;
            return 1;
        }
        engineFile.write(static_cast<const char *>(engineString->data()),
                         static_cast<std::streamsize>(engineString->size()));
        if (engineFile.fail()) {
            std::cerr << "Failed saving .engine file!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded saving engine: " << trtFile << std::endl;
        built_new_engine = true;

        if (!timing_cache_path.empty() && timing_cache) {
            TrtUniquePtr<IHostMemory> tc_mem(timing_cache->serialize());
            if (tc_mem && tc_mem->size() > 0) {
                std::ofstream tc_out(timing_cache_path, std::ios::binary | std::ios::trunc);
                if (tc_out.is_open()) {
                    tc_out.write(static_cast<const char*>(tc_mem->data()),
                                 static_cast<std::streamsize>(tc_mem->size()));
                    printf("[Export] Saved ITimingCache (%zu bytes): %s\n",
                           tc_mem->size(), timing_cache_path.c_str());
                }
            }
        }
    }

    // Native TensorRT 10.9 Tensor-Name Execution Sanity Check
    TrtUniquePtr<IExecutionContext> context(engine->createExecutionContext());
    const int32_t nbTensors = engine->getNbIOTensors();
    std::vector<std::string> tensorNames(nbTensors);

    for (int32_t i = 0; i < nbTensors; ++i) {
        const char *name = engine->getIOTensorName(i);
        tensorNames[i] = name;
        if (engine->getTensorIOMode(name) == TensorIOMode::kINPUT) {
            Dims d = engine->getTensorShape(name);
            if (opt_shapes_by_name.count(name)) {
                d = opt_shapes_by_name[name];
            } else if (hasDynamicDim(d)) {
                d = engine->getProfileShape(name, 0, OptProfileSelector::kOPT);
            }
            if (!context->setInputShape(name, d)) {
                std::cerr << "Failed setInputShape for " << name << std::endl;
                return 1;
            }
        }
    }

    std::cout << "Binding all? " << (context->allInputDimensionsSpecified() ? "Yes" : "No") << std::endl;
    std::vector<size_t> vTensorBytes(nbTensors, 0);
    for (int32_t i = 0; i < nbTensors; ++i) {
        const char *name = tensorNames[i].c_str();
        bool is_in = (engine->getTensorIOMode(name) == TensorIOMode::kINPUT);
        Dims dim = context->getTensorShape(name);
        DataType dt = engine->getTensorDataType(name);
        vTensorBytes[i] = dimsVolume(dim) * dataTypeToSize(dt);
        std::cout << "Tensor[" << i << (is_in ? "]:IN  " : "]:OUT ")
                  << dataTypeToString(dt) << " " << shapeToString(dim) << " "
                  << name << " (" << vTensorBytes[i] << " bytes)" << std::endl;
    }

    // Save versioned EngineManifest ONLY when building a new engine (never clobber existing INT8 manifests!)
    if (built_new_engine) {
        SaveEngineManifest(trtFile, onnxFile, resolved_model_cfg, precision_str,
                           device_id, engine.get(), context.get());
    }

    std::vector<trt_bev_occ::CudaDeviceBuffer> devBufs(nbTensors);
    for (int32_t i = 0; i < nbTensors; ++i) {
        auto st = devBufs[i].Allocate(vTensorBytes[i]);
        if (!st.ok()) {
            std::cerr << "CUDA alloc failed: " << st.ToString() << std::endl;
            return 1;
        }
        CHECK_CUDA(cudaMemset(devBufs[i].get(), 0, vTensorBytes[i]));
        if (tensorNames[i] == "time_interval" && vTensorBytes[i] >= sizeof(float)) {
            float dt = 0.5f;
            CHECK_CUDA(cudaMemcpy(devBufs[i].get(), &dt, sizeof(float), cudaMemcpyHostToDevice));
        }
        context->setTensorAddress(tensorNames[i].c_str(), devBufs[i].get());
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    if (!context->enqueueV3(stream)) {
        std::cerr << "Sanity-check enqueueV3 failed!" << std::endl;
        cudaStreamDestroy(stream);
        return 1;
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "[Export] TRT 10 enqueueV3 sanity check PASSED!" << std::endl;
    return 0;
}
