#pragma once

// ============================================================================
// TRT_BEV_OCC v2.1 Production C++17 Public SDK Header
// Pure C++17 ABI boundary: ZERO <cuda_runtime.h>, ZERO <NvInfer.h>, ZERO <yaml-cpp>!
// ============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "status.h"

namespace trt_bev_occ {

#define TRT_BEV_OCC_VERSION_MAJOR 2
#define TRT_BEV_OCC_VERSION_MINOR 1
#define TRT_BEV_OCC_VERSION_PATCH 0

TRT_BEV_OCC_API std::string GetSdkVersion();

enum class SdkPixelFormat : int32_t {
    kBGRPlanar = 0,       // Contiguous [N, 3, H, W] BGR uint8
    kBGRInterleaved = 1,  // Per-camera [H, W, 3] BGR uint8
    kRGBInterleaved = 2,  // Per-camera [H, W, 3] RGB uint8
    kRGBAInterleaved = 3, // Per-camera [H, W, 4] RGBA uint8
    kNV12 = 4,            // Per-camera Y [H, W] + UV [H/2, W] (GMSL/Orin ISP)
    kUYVY = 5,            // Per-camera packed YUV422 [H, 2*W]
};

enum class SdkSamplingMode : int32_t {
    kAuto = -1,           // Follow model YAML config (default: Bilinear)
    kNearest = 0,
    kBilinear = 1,
};

enum class ManifestPolicy : int32_t {
    kStrict = 0,          // Fail if .manifest.json is missing, invalid, or mismatched
    kWarnIfMissing = 1,   // Verify if present, log warning if missing (default for legacy engines)
    kDisabled = 2,        // Skip manifest verification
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

    // Optional dynamic camera calibrations (must be empty or size == num_cams)
    std::vector<CameraCalib> cam_calibs;
    EgoPose ego_pose;
    // Optional LiDAR-to-Ego extrinsic (identity if working directly in ego frame; used by Sparse4D)
    EgoPose lidar2ego_pose;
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
    int32_t track_id = -1;  // Persistent 3D MOT track ID (>= 0 for Sparse4D tracking, -1 if unavailable)
};

struct InferenceMetrics {
    float preprocess_ms = 0.0f;   // True GPU preprocess duration (CUDA events)
    float trt_ms = 0.0f;          // True GPU TRT engine / graph duration
    float postprocess_ms = 0.0f;  // True postprocess (pack + D2H / Det3D NMS / Panoptic)
    float total_ms = 0.0f;        // End-to-end wall-clock latency
    int32_t valid_cams = 0;
    uint64_t max_cam_skew_us = 0;
    bool temporal_reset = false;
    bool cuda_graph_used = false;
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

// Zero-copy GPU-resident output pointers for downstream GPU consumers (valid until next Infer call)
struct DeviceOutputView {
    const uint8_t* occ_labels_dev = nullptr;    // [occ_w * occ_h * occ_z] uint8 on GPU
    const int32_t* panoptic_ids_dev = nullptr;  // [occ_w * occ_h * occ_z] int32 on GPU
    const void* curr_bevfeat_dev = nullptr;     // Optional temporal BEV feature tensor on GPU
    size_t curr_bevfeat_bytes = 0;
    int32_t occ_w = 0;
    int32_t occ_h = 0;
    int32_t occ_z = 0;
    std::vector<Detection3D> detections;        // Populated when HasDet3D()
    InferenceMetrics metrics;
};

struct RuntimeHealthStats {
    uint64_t frames_completed = 0;
    uint64_t frames_failed = 0;
    uint64_t temporal_resets = 0;
    uint64_t total_dropped_cams = 0;
    size_t gpu_mem_free_bytes = 0;
    size_t gpu_mem_total_bytes = 0;
    int32_t device_id = 0;
    bool cuda_graph_enabled = true;
    bool cuda_graph_active = false;
    bool temporal_warm = false;
};

struct EngineConfig {
    std::string engine_path;
    std::string model_config_path;              // Path to cfgs/*.yaml (or empty if model_config_yaml set)
    std::string model_config_yaml;              // Optional in-memory YAML string (zero filesystem config!)
    int32_t device_id = 0;
    ManifestPolicy manifest_policy = ManifestPolicy::kWarnIfMissing;
    bool verify_manifest = true;                // Kept for source compatibility (maps to kDisabled if false)
    bool enable_cuda_graph = true;
    SdkSamplingMode sampling_mode = SdkSamplingMode::kAuto;

    // Automotive safety guards (0 = disabled)
    uint64_t max_temporal_gap_us = 2000000ULL;  // Auto-reset 4D/Stereo history on >2s gap
    uint64_t max_cam_skew_us = 0;               // Optional: reject/warn if camera skew exceeds threshold
    int32_t min_valid_cams = 0;                 // Optional: fail-safe if fewer valid cameras than threshold

    std::vector<CameraCalib> initial_calibs;
};

// Thread-safe PIMPL production inference session (zero CUDA/TRT/YAML header exposure)
class TRT_BEV_OCC_API PerceptionEngine {
public:
    static StatusOr<std::unique_ptr<PerceptionEngine>> Create(const EngineConfig& cfg);
    ~PerceptionEngine();

    PerceptionEngine(const PerceptionEngine&) = delete;
    PerceptionEngine& operator=(const PerceptionEngine&) = delete;
    PerceptionEngine(PerceptionEngine&&) noexcept;
    PerceptionEngine& operator=(PerceptionEngine&&) noexcept;

    // Thread-safe synchronous inference (copies outputs to host PerceptionOutput under lock)
    Status Infer(const FrameInput& input, PerceptionOutput& output);

    // Zero-copy GPU-resident inference; pass optional cudaStream_t as opaque void* (nullptr = internal stream)
    Status InferDevice(const FrameInput& input, DeviceOutputView& view, void* cuda_stream = nullptr);

    // Explicit off-hot-path calibration update (validates profile bounds before reallocating)
    Status UpdateCalibration(const std::vector<CameraCalib>& calibs);

    Status ResetTemporalState();
    RuntimeHealthStats GetHealthStats() const;

    bool HasDet3D() const noexcept;
    bool HasTracking() const noexcept;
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
