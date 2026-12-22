#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#include "common.h"
#include "preprocess_plugin.h"
#include "alignbev_plugin.h"
#include "bevpool_plugin.h"
#include "bevpoolv2_plugin.h"
#include "gatherbev_plugin.h"
#include "occhead_plugin.h"

using namespace nvinfer1;

static Logger gLogger(ILogger::Severity::kERROR);

struct ExportProfileCfg {
    int ncams = 6;
    int img_h = 256;
    int img_w = 704;
    int down_sample = 16;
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
    int stereo_channels = 64;
    int stereo_downsample = 4;

    // Optional explicit overrides from YAML `trt_profile:`
    int ranks_min = -1, ranks_opt = -1, ranks_max = -1;
    int intervals_min = -1, intervals_opt = -1, intervals_max = -1;
};

static ExportProfileCfg LoadExportProfile(const std::string &yaml_path) {
    ExportProfileCfg c;
    if (yaml_path.empty()) {
        // Default M1 calibration (backward-compatible with 2-arg ./export model.onnx model.engine)
        c.ranks_min = 200000; c.ranks_opt = 305000; c.ranks_max = 370000;
        c.intervals_min = 8000; c.intervals_opt = 22000; c.intervals_max = 30000;
        return c;
    }

    YAML::Node cfg = YAML::LoadFile(yaml_path);
    // Allow passing either a top-level launcher yaml (with ModelConfig) or a direct cfgs/*.yaml
    if (cfg["ModelConfig"]) {
        cfg = YAML::LoadFile(cfg["ModelConfig"].as<std::string>());
    }

    if (cfg["data_config"]) {
        auto dc = cfg["data_config"];
        if (dc["Ncams"]) c.ncams = dc["Ncams"].as<int>();
        if (dc["input_size"]) {
            c.img_h = dc["input_size"][0].as<int>();
            c.img_w = dc["input_size"][1].as<int>();
        }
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
            float s = gc["depth"][0].as<float>(), e = gc["depth"][1].as<float>(), st = gc["depth"][2].as<float>();
            c.depth_num = static_cast<int>(std::round((e - s) / st));
        }
        if (gc["x"]) {
            float s = gc["x"][0].as<float>(), e = gc["x"][1].as<float>(), st = gc["x"][2].as<float>();
            c.bev_w = static_cast<int>(std::round((e - s) / st));
        }
        if (gc["y"]) {
            float s = gc["y"][0].as<float>(), e = gc["y"][1].as<float>(), st = gc["y"][2].as<float>();
            c.bev_h = static_cast<int>(std::round((e - s) / st));
        }
        if (gc["z"]) {
            float s = gc["z"][0].as<float>(), e = gc["z"][1].as<float>(), st = gc["z"][2].as<float>();
            c.bev_z = std::max(1, static_cast<int>(std::round((e - s) / st)));
        }
    }
    if (cfg["use_adj"]) c.use_adj = cfg["use_adj"].as<bool>();
    if (cfg["adj_num"]) c.adj_num = cfg["adj_num"].as<int>();
    if (cfg["use_stereo"]) c.use_stereo = cfg["use_stereo"].as<bool>();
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

    // Derive dynamic frustum/cell bounds automatically when not explicitly overridden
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

static void ResolveInputProfile(ITensor *it, const ExportProfileCfg &cfg,
                                Dims &d_min, Dims &d_opt, Dims &d_max) {
    std::string name(it->getName());
    Dims orig = it->getDimensions();
    d_min = orig; d_opt = orig; d_max = orig;

    if (name == "img" || name == "images") {
        d_min = d_opt = d_max = Dims4{cfg.ncams, 3, cfg.img_h, cfg.img_w};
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
            Dims d;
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
            Dims d;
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

int main(int argc, char *argv[]) {
    if (argc < 3) {
        printf("Usage: ./export model.onnx model.engine [cfgs/model.yaml] [--fp16|--fp32] [--workspace-gb N]\n");
        return 0;
    }
    std::string onnxFile(argv[1]);
    std::string trtFile(argv[2]);
    std::string cfgFile;
    bool use_fp16 = true;
    size_t workspace_gb = 2;

    for (int i = 3; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--fp32") {
            use_fp16 = false;
        } else if (arg == "--fp16") {
            use_fp16 = true;
        } else if (arg == "--workspace-gb" && i + 1 < argc) {
            workspace_gb = static_cast<size_t>(std::max(1, std::atoi(argv[++i])));
        } else if (cfgFile.empty() && arg[0] != '-') {
            cfgFile = arg;
        }
    }

    ExportProfileCfg prof_cfg = LoadExportProfile(cfgFile);
    if (!cfgFile.empty()) {
        printf("[Export] Loaded config: %s (img=%dx3x%dx%d, depth=%d, bev=%dx%dx%d, adj=%d, stereo=%d)\n",
               cfgFile.c_str(), prof_cfg.ncams, prof_cfg.img_h, prof_cfg.img_w,
               prof_cfg.depth_num, prof_cfg.bev_h, prof_cfg.bev_w, prof_cfg.bev_z,
               prof_cfg.use_adj ? prof_cfg.adj_num : 0, prof_cfg.use_stereo ? 1 : 0);
        printf("[Export] Dynamic profile: ranks=[%d, %d, %d], intervals=[%d, %d, %d]\n",
               prof_cfg.ranks_min, prof_cfg.ranks_opt, prof_cfg.ranks_max,
               prof_cfg.intervals_min, prof_cfg.intervals_opt, prof_cfg.intervals_max);
    }

    CHECK_CUDA(cudaSetDevice(0));
    ICudaEngine *engine = nullptr;
    std::vector<Dims> opt_shapes;

    if (access(trtFile.c_str(), F_OK) == 0) {
        std::ifstream engineFile(trtFile, std::ios::binary);
        engineFile.seekg(0, engineFile.end);
        long int fsize = engineFile.tellg();
        engineFile.seekg(0, engineFile.beg);
        std::vector<char> engineString(fsize);
        engineFile.read(engineString.data(), fsize);
        if (engineString.empty()) {
            std::cout << "Failed getting serialized engine!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded getting serialized engine!" << std::endl;
        IRuntime *runtime{createInferRuntime(gLogger)};
        engine = runtime->deserializeCudaEngine(engineString.data(), fsize);
        if (engine == nullptr) {
            std::cout << "Failed loading engine!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded loading engine!" << std::endl;
    } else {
        IBuilder *builder = createInferBuilder(gLogger);
        INetworkDefinition *network = builder->createNetworkV2(1U << int(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
        IBuilderConfig *config = builder->createBuilderConfig();
        config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, workspace_gb << 30UL);
        if (use_fp16) {
            config->setFlag(BuilderFlag::kFP16);
        }
        config->setFlag(BuilderFlag::kDIRECT_IO);
        config->setAvgTimingIterations(4);
        config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);

        nvonnxparser::IParser *parser = nvonnxparser::createParser(*network, gLogger);
        if (!parser->parseFromFile(onnxFile.c_str(), int(gLogger.reportable_severity))) {
            std::cout << "Failed parsing .onnx file!" << std::endl;
            for (int i = 0; i < parser->getNbErrors(); ++i) {
                auto *error = parser->getError(i);
                std::cout << int(error->code()) << ":" << error->desc() << std::endl;
            }
            return 1;
        }
        std::cout << "Succeeded parsing .onnx file!" << std::endl;

        IOptimizationProfile *profile = builder->createOptimizationProfile();
        bool need_profile = false;
        int nbInputs = network->getNbInputs();
        opt_shapes.resize(nbInputs);

        for (int i = 0; i < nbInputs; ++i) {
            ITensor *it = network->getInput(i);
            std::string name(it->getName());
            // Zero-copy FP16 input for image & temporal BEV/stereo feature buffers
            if (use_fp16 && (name == "img" || name == "images" ||
                             name == "adj_feats" || name == "prev_stereo_feat" ||
                             name == "adj_stereo_feat")) {
                it->setType(DataType::kHALF);
            }
            Dims d_min, d_opt, d_max;
            ResolveInputProfile(it, prof_cfg, d_min, d_opt, d_max);
            opt_shapes[i] = d_opt;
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
        // Keep temporal output feature buffers FP16 when FP16 mode is active
        if (use_fp16) {
            for (int i = 0; i < network->getNbOutputs(); ++i) {
                ITensor *ot = network->getOutput(i);
                std::string name(ot->getName());
                if (name == "curr_bevfeat" || name == "curr_stereo_feat") {
                    ot->setType(DataType::kHALF);
                }
            }
        }
        if (need_profile) {
            config->addOptimizationProfile(profile);
        }

        IHostMemory *engineString = builder->buildSerializedNetwork(*network, *config);
        if (engineString == nullptr || engineString->size() == 0) {
            std::cout << "Failed building serialized engine!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded building serialized engine!" << std::endl;

        IRuntime *runtime{createInferRuntime(gLogger)};
        engine = runtime->deserializeCudaEngine(engineString->data(), engineString->size());
        if (engine == nullptr) {
            std::cout << "Failed building engine!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded building engine!" << std::endl;

        std::ofstream engineFile(trtFile, std::ios::binary);
        if (!engineFile) {
            std::cout << "Failed opening file to write" << std::endl;
            return 1;
        }
        engineFile.write(static_cast<char *>(engineString->data()), engineString->size());
        if (engineFile.fail()) {
            std::cout << "Failed saving .plan file!" << std::endl;
            return 1;
        }
        std::cout << "Succeeded saving .plan file!" << std::endl;
    }

    // Sanity-check execution with opt_shapes
    IExecutionContext *context = engine->createExecutionContext();
    int nBinding = engine->getNbBindings();
    int nInput = 0;
    for (int i = 0; i < nBinding; ++i) {
        if (engine->bindingIsInput(i)) {
            if (static_cast<size_t>(nInput) < opt_shapes.size()) {
                context->setBindingDimensions(i, opt_shapes[nInput]);
            } else {
                Dims d = engine->getProfileDimensions(i, 0, OptProfileSelector::kOPT);
                if (d.nbDims > 0) context->setBindingDimensions(i, d);
            }
            nInput++;
        }
    }

    std::cout << "Binding all? " << (context->allInputDimensionsSpecified() ? "Yes" : "No") << std::endl;
    for (int i = 0; i < nBinding; ++i) {
        bool is_in = engine->bindingIsInput(i);
        std::cout << "Bind[" << i << (is_in ? "]:i[" : "]:o[") << i << "]->"
                  << dataTypeToString(engine->getBindingDataType(i)) << " "
                  << shapeToString(context->getBindingDimensions(i)) << " "
                  << engine->getBindingName(i) << std::endl;
    }

    std::vector<size_t> vBindingSize(nBinding, 0);
    for (int i = 0; i < nBinding; ++i) {
        Dims dim = context->getBindingDimensions(i);
        size_t sz = 1;
        for (int j = 0; j < dim.nbDims; ++j) {
            sz *= static_cast<size_t>(std::max(1, dim.d[j]));
        }
        vBindingSize[i] = sz * dataTypeToSize(engine->getBindingDataType(i));
        printf("id : %d, %zu\n", i, vBindingSize[i]);
    }

    std::vector<void *> vBufferH(static_cast<size_t>(nBinding), nullptr);
    std::vector<void *> vBufferD(static_cast<size_t>(nBinding), nullptr);
    for (int i = 0; i < nBinding; ++i) {
        vBufferH[i] = new char[vBindingSize[i]];
        memset(vBufferH[i], 0, vBindingSize[i]);
        CHECK_CUDA(cudaMalloc(&vBufferD[i], vBindingSize[i]));
        if (engine->bindingIsInput(i)) {
            CHECK_CUDA(cudaMemcpy(vBufferD[i], vBufferH[i], vBindingSize[i], cudaMemcpyHostToDevice));
        }
    }

    context->executeV2(vBufferD.data());

    for (int i = 0; i < nBinding; ++i) {
        if (!engine->bindingIsInput(i)) {
            CHECK_CUDA(cudaMemcpy(vBufferH[i], vBufferD[i], vBindingSize[i], cudaMemcpyDeviceToHost));
        }
        CHECK_CUDA(cudaFree(vBufferD[i]));
        delete[] static_cast<char *>(vBufferH[i]);
    }

    return 0;
}
