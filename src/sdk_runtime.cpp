#include "trt_bev_occ_sdk.h"
#include "bevdet.h"

#include <cstring>

namespace trt_bev_occ {

struct PerceptionEngine::Impl {
    std::unique_ptr<BEVDet> core;
    int32_t device_id = 0;
};

namespace {

void FillCalibsFromSdk(const std::vector<CameraCalib>& calibs, int expected_n,
                       std::vector<Eigen::Matrix3f>& intrin,
                       std::vector<Eigen::Quaternion<float>>& rots,
                       std::vector<Eigen::Translation3f>& trans) {
    int n = expected_n > 0 ? expected_n : static_cast<int>(calibs.size());
    intrin.resize(n, Eigen::Matrix3f::Identity());
    rots.resize(n, Eigen::Quaternion<float>::Identity());
    trans.resize(n, Eigen::Translation3f(0.f, 0.f, 0.f));
    for (int i = 0; i < n && i < static_cast<int>(calibs.size()); ++i) {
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
}

}  // namespace

PerceptionEngine::PerceptionEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
PerceptionEngine::~PerceptionEngine() = default;
PerceptionEngine::PerceptionEngine(PerceptionEngine&&) noexcept = default;
PerceptionEngine& PerceptionEngine::operator=(PerceptionEngine&&) noexcept = default;

StatusOr<std::unique_ptr<PerceptionEngine>> PerceptionEngine::Create(const EngineConfig& cfg) {
    if (cfg.engine_path.empty() || cfg.model_config_path.empty()) {
        return Status::InvalidArgument("EngineConfig requires non-empty engine_path and model_config_path");
    }

    int ncams = static_cast<int>(cfg.initial_calibs.size());
    if (ncams == 0) {
        try {
            YAML::Node mcfg = YAML::LoadFile(cfg.model_config_path);
            ncams = mcfg["data_config"]["Ncams"].as<int>();
        } catch (const std::exception& e) {
            return Status::IoError("Cannot load model_config_path: " + std::string(e.what()));
        }
    }

    std::vector<Eigen::Matrix3f> intrin;
    std::vector<Eigen::Quaternion<float>> rots;
    std::vector<Eigen::Translation3f> trans;
    FillCalibsFromSdk(cfg.initial_calibs, ncams, intrin, rots, trans);

    YAML::Node runtime_cfg;
    runtime_cfg["is_load_input_from_torch"] = false;
    runtime_cfg["is_result_save"] = false;
    runtime_cfg["debug_in_from_torch_path"] = "";
    runtime_cfg["debug_file_save_path"] = "";

    auto impl = std::make_unique<Impl>();
    impl->device_id = cfg.device_id;
    impl->core = std::make_unique<BEVDet>(
        cfg.model_config_path, ncams, intrin, rots, trans,
        cfg.engine_path, runtime_cfg, cfg.device_id, cfg.verify_manifest);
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
    sb.format = static_cast<PixelFormat>(input.format);
    sb.num_cams = input.num_cams;
    sb.src_h = input.src_h;
    sb.src_w = input.src_w;
    sb.src_y_offset = input.src_y_offset;
    sb.undistort_lut_xy = input.undistort_lut_xy;

    int valid_cnt = 0;
    for (int k = 0; k < FrameInput::kMaxCams && k < kMaxSensorCams; ++k) {
        sb.plane0[k] = input.plane0[k];
        sb.plane1[k] = input.plane1[k];
        sb.pitch0[k] = input.pitch0[k];
        sb.pitch1[k] = input.pitch1[k];
        sb.valid_mask[k] = input.valid_mask[k];
        if (k < input.num_cams && input.valid_mask[k]) valid_cnt++;
    }

    camParams param;
    param.N_img = input.num_cams;
    param.scene_token = input.scene_token;
    param.timestamp = input.timestamp_us;
    param.ego2global_rot = Eigen::Quaternion<float>(
        input.ego_pose.ego2global_quat[0], input.ego_pose.ego2global_quat[1],
        input.ego_pose.ego2global_quat[2], input.ego_pose.ego2global_quat[3]);
    param.ego2global_trans = Eigen::Translation3f(
        input.ego_pose.ego2global_trans[0], input.ego_pose.ego2global_trans[1],
        input.ego_pose.ego2global_trans[2]);
    if (!input.cam_calibs.empty()) {
        FillCalibsFromSdk(input.cam_calibs, input.num_cams,
                          param.cams_intrin, param.cams2ego_rot, param.cams2ego_trans);
    }

    std::vector<Box> raw_boxes;
    float pre_ms = 0.0f, trt_ms = 0.0f, post_ms = 0.0f;
    TRT_RETURN_IF_ERROR(impl_->core->DoInferSensor(sb, param, raw_boxes, &pre_ms, &trt_ms, &post_ms));

    output.detections.clear();
    output.detections.reserve(raw_boxes.size());
    for (const auto& b : raw_boxes) {
        Detection3D d;
        d.x = b.x; d.y = b.y; d.z = b.z;
        d.l = b.l; d.w = b.w; d.h = b.h;
        d.yaw = b.r; d.vx = b.vx; d.vy = b.vy;
        d.score = b.score; d.label = b.label;
        output.detections.push_back(d);
    }

    if (impl_->core->IsPredOcc() && impl_->core->GetOccLabelHost()) {
        size_t nvox = impl_->core->GetOccVoxelNum();
        output.occ_labels.resize(nvox);
        std::memcpy(output.occ_labels.data(), impl_->core->GetOccLabelHost(), nvox * sizeof(uint8_t));
        output.occ_w = impl_->core->GetBevW();
        output.occ_h = impl_->core->GetBevH();
        output.occ_z = impl_->core->GetOccZ();
    } else {
        output.occ_labels.clear();
        output.occ_w = output.occ_h = output.occ_z = 0;
    }

    if (impl_->core->IsPredPanoptic() && impl_->core->GetPanopticInstHost()) {
        size_t nvox = impl_->core->GetOccVoxelNum();
        output.panoptic_ids.resize(nvox);
        std::memcpy(output.panoptic_ids.data(), impl_->core->GetPanopticInstHost(), nvox * sizeof(int32_t));
        output.num_instances = impl_->core->GetLastPanopticInstances();
    } else {
        output.panoptic_ids.clear();
        output.num_instances = 0;
    }

    output.metrics.preprocess_ms = pre_ms;
    output.metrics.trt_ms = trt_ms;
    output.metrics.postprocess_ms = post_ms;
    output.metrics.total_ms = pre_ms + trt_ms + post_ms;
    output.metrics.valid_cams = valid_cnt;
    return Status::Ok();
}

Status PerceptionEngine::ResetTemporalState() {
    if (!impl_ || !impl_->core) return Status::NotInitialized("PerceptionEngine not initialized");
    impl_->core->ResetTemporalState();
    return Status::Ok();
}

bool PerceptionEngine::HasDet3D() const noexcept { return impl_ && impl_->core && impl_->core->IsPredDet3D(); }
bool PerceptionEngine::HasOcc() const noexcept { return impl_ && impl_->core && impl_->core->IsPredOcc(); }
bool PerceptionEngine::HasPanoptic() const noexcept { return impl_ && impl_->core && impl_->core->IsPredPanoptic(); }
int32_t PerceptionEngine::NumCams() const noexcept { return (impl_ && impl_->core) ? impl_->core->GetNumCams() : 0; }
int32_t PerceptionEngine::InputWidth() const noexcept { return (impl_ && impl_->core) ? impl_->core->GetInputW() : 0; }
int32_t PerceptionEngine::InputHeight() const noexcept { return (impl_ && impl_->core) ? impl_->core->GetInputH() : 0; }

}  // namespace trt_bev_occ
