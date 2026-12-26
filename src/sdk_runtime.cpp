#include "trt_bev_occ_sdk.h"
#include "bevdet.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace trt_bev_occ {

std::string GetSdkVersion() {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%d.%d.%d",
                  TRT_BEV_OCC_VERSION_MAJOR, TRT_BEV_OCC_VERSION_MINOR, TRT_BEV_OCC_VERSION_PATCH);
    return std::string(buf);
}

FrameworkLogger& FrameworkLogger::Instance() {
    static FrameworkLogger inst;
    return inst;
}

void FrameworkLogger::SetLevel(LogLevel lvl) {
    std::lock_guard<std::mutex> lk(mtx_);
    level_ = lvl;
}

LogLevel FrameworkLogger::GetLevel() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return level_;
}

void FrameworkLogger::SetCallback(LogCallback cb) {
    std::lock_guard<std::mutex> lk(mtx_);
    callback_ = std::move(cb);
}

void FrameworkLogger::Log(LogLevel lvl, const char* tag, const char* msg) {
    LogCallback cb;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (static_cast<int>(lvl) > static_cast<int>(level_)) return;
        cb = callback_;
    }
    const char* safe_tag = tag ? tag : "TRT_BEV_OCC";
    const char* safe_msg = msg ? msg : "";
    if (cb) {
        cb(lvl, safe_tag, safe_msg);
        return;
    }
    const char* lvl_str = "INFO";
    FILE* out = stdout;
    switch (lvl) {
        case LogLevel::kError: lvl_str = "ERROR"; out = stderr; break;
        case LogLevel::kWarn:  lvl_str = "WARN";  out = stderr; break;
        case LogLevel::kInfo:  lvl_str = "INFO";  out = stdout; break;
        case LogLevel::kDebug: lvl_str = "DEBUG"; out = stdout; break;
    }
    std::fprintf(out, "[%s][%s] %s\n", lvl_str, safe_tag, safe_msg);
}

void FrameworkLogger::Logf(LogLevel lvl, const char* tag, const char* fmt, ...) {
    if (static_cast<int>(lvl) > static_cast<int>(GetLevel())) return;
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    Log(lvl, tag, buf);
}

struct PerceptionEngine::Impl {
    std::unique_ptr<BEVDet> core;
    int32_t device_id = 0;
};

namespace {

Status FillCalibsFromSdk(const std::vector<CameraCalib>& calibs, int expected_n,
                         std::vector<Eigen::Matrix3f>& intrin,
                         std::vector<Eigen::Quaternion<float>>& rots,
                         std::vector<Eigen::Translation3f>& trans) {
    if (static_cast<int>(calibs.size()) != expected_n) {
        return Status::InvalidArgument(
            "CameraCalib vector size (" + std::to_string(calibs.size()) +
            ") != expected num_cams (" + std::to_string(expected_n) + ")");
    }
    intrin.resize(expected_n);
    rots.resize(expected_n);
    trans.resize(expected_n);
    for (int i = 0; i < expected_n; ++i) {
        const auto& c = calibs[i];
        Eigen::Matrix3f K;
        K << c.intrin[0], c.intrin[1], c.intrin[2],
             c.intrin[3], c.intrin[4], c.intrin[5],
             c.intrin[6], c.intrin[7], c.intrin[8];
        intrin[i] = K;
        rots[i] = Eigen::Quaternion<float>(c.sensor2ego_quat[0], c.sensor2ego_quat[1],
                                           c.sensor2ego_quat[2], c.sensor2ego_quat[3]);
        trans[i] = Eigen::Translation3f(c.sensor2ego_trans[0], c.sensor2ego_trans[1], c.sensor2ego_trans[2]);
    }
    return Status::Ok();
}

Status BuildSensorInputs(const FrameInput& input, int expected_ncams,
                         SensorBatchInput& sb, camParams& param) {
    if (input.num_cams <= 0 || input.num_cams > FrameInput::kMaxCams || input.num_cams != expected_ncams) {
        return Status::InvalidArgument(
            "FrameInput::num_cams (" + std::to_string(input.num_cams) +
            ") does not match engine num_cams (" + std::to_string(expected_ncams) + ")");
    }
    if (!input.cam_calibs.empty() && static_cast<int>(input.cam_calibs.size()) != input.num_cams) {
        return Status::InvalidArgument(
            "FrameInput::cam_calibs size (" + std::to_string(input.cam_calibs.size()) +
            ") must be empty or equal to num_cams (" + std::to_string(input.num_cams) + ")");
    }

    sb.format = static_cast<PixelFormat>(input.format);
    sb.num_cams = input.num_cams;
    sb.src_h = input.src_h;
    sb.src_w = input.src_w;
    sb.src_y_offset = input.src_y_offset;
    sb.undistort_lut_xy = input.undistort_lut_xy;

    for (int k = 0; k < FrameInput::kMaxCams && k < kMaxSensorCams; ++k) {
        sb.plane0[k] = input.plane0[k];
        sb.plane1[k] = input.plane1[k];
        sb.pitch0[k] = input.pitch0[k];
        sb.pitch1[k] = input.pitch1[k];
        sb.valid_mask[k] = input.valid_mask[k];
    }

    param.N_img = input.num_cams;
    param.scene_token = input.scene_token;
    param.timestamp = input.timestamp_us;
    param.ego2global_rot = Eigen::Quaternion<float>(
        input.ego_pose.ego2global_quat[0], input.ego_pose.ego2global_quat[1],
        input.ego_pose.ego2global_quat[2], input.ego_pose.ego2global_quat[3]);
    param.ego2global_trans = Eigen::Translation3f(
        input.ego_pose.ego2global_trans[0], input.ego_pose.ego2global_trans[1],
        input.ego_pose.ego2global_trans[2]);
    param.lidar2ego_rot = Eigen::Quaternion<float>(
        input.lidar2ego_pose.ego2global_quat[0], input.lidar2ego_pose.ego2global_quat[1],
        input.lidar2ego_pose.ego2global_quat[2], input.lidar2ego_pose.ego2global_quat[3]);
    param.lidar2ego_trans = Eigen::Translation3f(
        input.lidar2ego_pose.ego2global_trans[0], input.lidar2ego_pose.ego2global_trans[1],
        input.lidar2ego_pose.ego2global_trans[2]);
    if (!input.cam_calibs.empty()) {
        TRT_RETURN_IF_ERROR(FillCalibsFromSdk(input.cam_calibs, input.num_cams,
                                              param.cams_intrin, param.cams2ego_rot, param.cams2ego_trans));
    }
    return Status::Ok();
}

}  // namespace

PerceptionEngine::PerceptionEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
PerceptionEngine::~PerceptionEngine() = default;
PerceptionEngine::PerceptionEngine(PerceptionEngine&&) noexcept = default;
PerceptionEngine& PerceptionEngine::operator=(PerceptionEngine&&) noexcept = default;

StatusOr<std::unique_ptr<PerceptionEngine>> PerceptionEngine::Create(const EngineConfig& cfg) {
    if (cfg.engine_path.empty()) {
        return Status::InvalidArgument("EngineConfig requires non-empty engine_path");
    }
    if (cfg.model_config_path.empty() && cfg.model_config_yaml.empty()) {
        return Status::InvalidArgument("EngineConfig requires model_config_path or model_config_yaml");
    }

    int ncams = 0;
    try {
        YAML::Node mcfg = !cfg.model_config_yaml.empty()
                              ? YAML::Load(cfg.model_config_yaml)
                              : YAML::LoadFile(cfg.model_config_path);
        if (!mcfg["data_config"] || !mcfg["data_config"]["Ncams"]) {
            return Status::InvalidArgument("Model config missing data_config.Ncams");
        }
        ncams = mcfg["data_config"]["Ncams"].as<int>();
    } catch (const std::exception& e) {
        return Status::IoError("Cannot load model config: " + std::string(e.what()));
    }

    std::vector<Eigen::Matrix3f> intrin;
    std::vector<Eigen::Quaternion<float>> rots;
    std::vector<Eigen::Translation3f> trans;
    const bool has_init_calibs = !cfg.initial_calibs.empty();
    if (has_init_calibs) {
        Status cst = FillCalibsFromSdk(cfg.initial_calibs, ncams, intrin, rots, trans);
        if (!cst.ok()) return cst;
    }

    BEVDetRuntimeOptions opts;
    opts.device_id = cfg.device_id;
    opts.manifest_policy = cfg.verify_manifest ? cfg.manifest_policy : ManifestPolicy::kDisabled;
    opts.enable_cuda_graph = cfg.enable_cuda_graph;
    opts.sampling_mode = cfg.sampling_mode;
    opts.model_config_yaml = cfg.model_config_yaml;
    opts.max_temporal_gap_us = cfg.max_temporal_gap_us;
    opts.max_cam_skew_us = cfg.max_cam_skew_us;
    opts.min_valid_cams = cfg.min_valid_cams;
    opts.has_initial_calibs = has_init_calibs;
    opts.is_result_save = false;

    auto impl = std::make_unique<Impl>();
    impl->device_id = cfg.device_id;
    impl->core = std::make_unique<BEVDet>(
        cfg.model_config_path, ncams, std::move(intrin), std::move(rots), std::move(trans),
        cfg.engine_path, opts);
    if (!impl->core->InitStatus().ok()) {
        return impl->core->InitStatus();
    }
    return std::unique_ptr<PerceptionEngine>(new PerceptionEngine(std::move(impl)));
}

Status PerceptionEngine::Infer(const FrameInput& input, PerceptionOutput& output) {
    if (!impl_ || !impl_->core) {
        return Status::NotInitialized("PerceptionEngine not initialized");
    }
    SensorBatchInput sb;
    camParams param;
    TRT_RETURN_IF_ERROR(BuildSensorInputs(input, impl_->core->GetNumCams(), sb, param));
    return impl_->core->DoInferSensor(sb, param, input.cam_timestamps_us, &output, nullptr, nullptr);
}

Status PerceptionEngine::InferDevice(const FrameInput& input, DeviceOutputView& view, void* cuda_stream) {
    if (!impl_ || !impl_->core) {
        return Status::NotInitialized("PerceptionEngine not initialized");
    }
    SensorBatchInput sb;
    camParams param;
    TRT_RETURN_IF_ERROR(BuildSensorInputs(input, impl_->core->GetNumCams(), sb, param));
    return impl_->core->DoInferSensor(
        sb, param, input.cam_timestamps_us, nullptr, &view, static_cast<cudaStream_t>(cuda_stream));
}

Status PerceptionEngine::UpdateCalibration(const std::vector<CameraCalib>& calibs) {
    if (!impl_ || !impl_->core) {
        return Status::NotInitialized("PerceptionEngine not initialized");
    }
    return impl_->core->UpdateCalibration(calibs);
}

Status PerceptionEngine::ResetTemporalState() {
    if (!impl_ || !impl_->core) return Status::NotInitialized("PerceptionEngine not initialized");
    impl_->core->ResetTemporalState();
    return Status::Ok();
}

RuntimeHealthStats PerceptionEngine::GetHealthStats() const {
    if (!impl_ || !impl_->core) return RuntimeHealthStats{};
    return impl_->core->GetHealthStats();
}

bool PerceptionEngine::HasDet3D() const noexcept { return impl_ && impl_->core && impl_->core->IsPredDet3D(); }
bool PerceptionEngine::HasTracking() const noexcept { return impl_ && impl_->core && impl_->core->IsPredTracking(); }
bool PerceptionEngine::HasOcc() const noexcept { return impl_ && impl_->core && impl_->core->IsPredOcc(); }
bool PerceptionEngine::HasPanoptic() const noexcept { return impl_ && impl_->core && impl_->core->IsPredPanoptic(); }
int32_t PerceptionEngine::NumCams() const noexcept { return (impl_ && impl_->core) ? impl_->core->GetNumCams() : 0; }
int32_t PerceptionEngine::InputWidth() const noexcept { return (impl_ && impl_->core) ? impl_->core->GetInputW() : 0; }
int32_t PerceptionEngine::InputHeight() const noexcept { return (impl_ && impl_->core) ? impl_->core->GetInputH() : 0; }

}  // namespace trt_bev_occ
