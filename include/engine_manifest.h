#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "status.h"

namespace trt_bev_occ {

constexpr int32_t kPluginAbiVersion = 2;

struct TensorSpecMeta {
    std::string name;
    bool is_input = false;
    std::string dtype;
    std::string shape;
};

struct EngineManifest {
    int32_t manifest_version = 1;
    int32_t trt_version = NV_TENSORRT_VERSION;
    int32_t cuda_version = CUDART_VERSION;
    int32_t sm_arch = 0;
    int32_t plugin_abi = kPluginAbiVersion;
    std::string precision;
    std::string onnx_file;
    std::string config_file;
    std::string config_digest;
    std::vector<TensorSpecMeta> tensors;

    static std::string ManifestPathForEngine(const std::string& engine_path) {
        return engine_path + ".manifest.json";
    }

    static std::string ComputeFileFnv1a64(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) return "";
        uint64_t h = 14695981039346656037ULL;
        char buf[4096];
        while (in.good()) {
            in.read(buf, sizeof(buf));
            std::streamsize n = in.gcount();
            for (std::streamsize i = 0; i < n; ++i) {
                h ^= static_cast<uint8_t>(buf[i]);
                h *= 1099511628211ULL;
            }
        }
        char hex[20];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
        return std::string(hex);
    }

    static int32_t CurrentGpuSmArch(int device_id = 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return 0;
        return prop.major * 10 + prop.minor;
    }

    Status Save(const std::string& path) const {
        std::ofstream out(path, std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
            return Status::IoError("Cannot write engine manifest: " + path);
        }
        out << "{\n"
            << "  \"manifest_version\": " << manifest_version << ",\n"
            << "  \"trt_version\": " << trt_version << ",\n"
            << "  \"cuda_version\": " << cuda_version << ",\n"
            << "  \"sm_arch\": " << sm_arch << ",\n"
            << "  \"plugin_abi\": " << plugin_abi << ",\n"
            << "  \"precision\": \"" << precision << "\",\n"
            << "  \"onnx_file\": \"" << onnx_file << "\",\n"
            << "  \"config_file\": \"" << config_file << "\",\n"
            << "  \"config_digest\": \"" << config_digest << "\",\n"
            << "  \"tensors\": [\n";
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            out << "    {\"name\": \"" << t.name
                << "\", \"io\": \"" << (t.is_input ? "input" : "output")
                << "\", \"dtype\": \"" << t.dtype
                << "\", \"shape\": \"" << t.shape << "\"}"
                << (i + 1 < tensors.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        if (out.fail()) {
            return Status::IoError("Failed flushing engine manifest: " + path);
        }
        return Status::Ok();
    }

    static StatusOr<EngineManifest> Load(const std::string& path) {
        std::ifstream in(path);
        if (!in.is_open()) {
            return Status::NotFound("Engine manifest not found: " + path);
        }
        std::stringstream ss;
        ss << in.rdbuf();
        std::string s = ss.str();

        EngineManifest m;
        auto parse_int = [&](const std::string& key, int32_t& dst) {
            size_t pos = s.find("\"" + key + "\"");
            if (pos == std::string::npos) return;
            pos = s.find(':', pos);
            if (pos == std::string::npos) return;
            dst = static_cast<int32_t>(std::strtol(s.c_str() + pos + 1, nullptr, 10));
        };
        auto parse_str = [&](const std::string& key, std::string& dst) {
            size_t pos = s.find("\"" + key + "\"");
            if (pos == std::string::npos) return;
            pos = s.find(':', pos);
            if (pos == std::string::npos) return;
            size_t q1 = s.find('"', pos + 1);
            if (q1 == std::string::npos) return;
            size_t q2 = s.find('"', q1 + 1);
            if (q2 == std::string::npos) return;
            dst = s.substr(q1 + 1, q2 - q1 - 1);
        };

        parse_int("manifest_version", m.manifest_version);
        parse_int("trt_version", m.trt_version);
        parse_int("cuda_version", m.cuda_version);
        parse_int("sm_arch", m.sm_arch);
        parse_int("plugin_abi", m.plugin_abi);
        parse_str("precision", m.precision);
        parse_str("onnx_file", m.onnx_file);
        parse_str("config_file", m.config_file);
        parse_str("config_digest", m.config_digest);
        return m;
    }

    Status ValidateAgainstRuntime(int device_id = 0) const {
        if (trt_version != 0 && (trt_version / 100) != (NV_TENSORRT_VERSION / 100)) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Engine TRT version mismatch: built with %d, runtime is %d",
                          trt_version, static_cast<int>(NV_TENSORRT_VERSION));
            return Status::IncompatibleEngine(buf);
        }
        if (plugin_abi != 0 && plugin_abi != kPluginAbiVersion) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Engine plugin ABI mismatch: built with v%d, runtime is v%d",
                          plugin_abi, kPluginAbiVersion);
            return Status::IncompatibleEngine(buf);
        }
        int32_t cur_sm = CurrentGpuSmArch(device_id);
        if (sm_arch != 0 && cur_sm != 0 && sm_arch != cur_sm) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Engine GPU SM arch mismatch: built for sm_%d, current GPU is sm_%d",
                          sm_arch, cur_sm);
            return Status::IncompatibleEngine(buf);
        }
        return Status::Ok();
    }
};

}  // namespace trt_bev_occ
