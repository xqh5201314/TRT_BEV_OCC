#pragma once

// ============================================================================
// TRT_BEV_OCC Production C++17 Public SDK Header
// Clean ABI boundary: ZERO yaml-cpp, ZERO NvInfer.h, ZERO DataLoader leaks!
// ============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "status.h"

namespace trt_bev_occ {

enum class SdkPixelFormat : int32_t {
    kBGRPlanar = 0,       // Contiguous [N, 3, H, W] BGR uint8
    kBGRInterleaved = 1,  // Per-camera [H, W, 3] BGR uint8
    kRGBInterleaved = 2,  // Per-camera [H, W, 3] RGB uint8
    kRGBAInterleaved = 3, // Per-camera [H, W, 4] RGBA uint8
    kNV12 = 4,            // Per-camera Y [H, W] + UV [H/2, W] (GMSL/Orin ISP)
    kUYVY = 5,            // Per-camera packed YUV422 [H, 2*W]
};

enum class SdkSamplingMode : int32_t {
    kNearest = 0,
    kBilinear = 1,
};

struct CameraCalib {
    float intrin[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // Row-major 3x3 intrinsic K
    float sensor2ego_quat[4] = {1, 0, 0, 0};        // (w, x, y, z)
    float sensor2ego_trans[3] = {0, 0, 0};          // (tx, ty, tz) meters
};

struct EgoPose {
    float ego2global_quat[4] = {1, 0, 0, 0};        // (w, x, y, z)
    float ego2global_trans[3] = {0, 0, 0};          // (tx, ty, tz) meters
};

struct FrameInput {
    static constexpr int kMaxCams = 12;

    SdkPixelFormat format = SdkPixelFormat::kBGRPlanar;
    int num_cams = 6;
    int src_h = 900;
    int src_w = 1600;
    int src_y_offset = 0;

    // GPU device pointers per camera (for kNV12: plane0=Y, plane1=UV)
    const uint8_t* plane0[kMaxCams] = {nullptr};
    const uint8_t* plane1[kMaxCams] = {nullptr};
    int pitch0[kMaxCams] = {0};
    int pitch1[kMaxCams] = {0};
    uint8_t valid_mask[kMaxCams] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

    // Optional GPU remap LUT [num_cams, dst_h, dst_w, 2] of (src_x, src_y) for lens undistortion
    const float* undistort_lut_xy = nullptr;

    // Optional dynamic camera calibrations (triggers zero-downtime LSS update when vehicle/calib changes)
    std::vector<CameraCalib> cam_calibs;
    EgoPose ego_pose;
    std::string scene_token;
    uint64_t timestamp_us = 0;
    uint64_t cam_timestamps_us[kMaxCams] = {0};
};

struct Detection3D {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;      // bottom-center Z in ego frame (meters)
    float l = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float yaw = 0.0f;    // radians in ego frame
    float vx = 0.0f;     // m/s in ego frame
    float vy = 0.0f;     // m/s in ego frame
    float score = 0.0f;
    int32_t label = 0;
};

struct InferenceMetrics {
    float preprocess_ms = 0.0f;
    float trt_ms = 0.0f;
    float postprocess_ms = 0.0f;
    float total_ms = 0.0f;
    int32_t valid_cams = 0;
};

struct PerceptionOutput {
    std::vector<Detection3D> detections;
    std::vector<uint8_t> occ_labels;     // [occ_w * occ_h * occ_z] row-major (X, Y, Z)
    std::vector<int32_t> panoptic_ids;   // [occ_w * occ_h * occ_z] instance IDs (0 = stuff/free)
    int32_t occ_w = 0;
    int32_t occ_h = 0;
    int32_t occ_z = 0;
    int32_t num_instances = 0;
    InferenceMetrics metrics;
};

struct EngineConfig {
    std::string engine_path;
    std::string model_config_path;
    int32_t device_id = 0;
    bool verify_manifest = true;
    bool enable_cuda_graph = true;
    std::vector<CameraCalib> initial_calibs;
};

// Thread-safe PIMPL production inference session (no YAML / TensorRT header exposure)
class PerceptionEngine {
public:
    static StatusOr<std::unique_ptr<PerceptionEngine>> Create(const EngineConfig& cfg);
    ~PerceptionEngine();

    PerceptionEngine(const PerceptionEngine&) = delete;
    PerceptionEngine& operator=(const PerceptionEngine&) = delete;
    PerceptionEngine(PerceptionEngine&&) noexcept;
    PerceptionEngine& operator=(PerceptionEngine&&) noexcept;

    Status Infer(const FrameInput& input, PerceptionOutput& output);
    Status ResetTemporalState();

    bool HasDet3D() const noexcept;
    bool HasOcc() const noexcept;
    bool HasPanoptic() const noexcept;
    int32_t NumCams() const noexcept;
    int32_t InputWidth() const noexcept;
    int32_t InputHeight() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit PerceptionEngine(std::unique_ptr<Impl> impl);
};

}  // namespace trt_bev_occ
