#ifndef __BEVDET_H__
#define __BEVDET_H__

#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "common.h"
#include "cuda_utils.h"
#include "data.h"
#include "engine_manifest.h"
#include "panoptic_postprocess.h"
#include "postprocess.h"
#include "preprocess.h"
#include "sparse4d_instance_bank.h"
#include "status.h"
#include "trt_bev_occ_sdk.h"

#include "NvInfer.h"

namespace trt_bev_occ::detail {

inline size_t DimsVolume(const nvinfer1::Dims& d) {
    if (d.nbDims <= 0) return 0;
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] <= 0) return 0;
        v *= static_cast<size_t>(d.d[i]);
    }
    return v;
}

inline bool HasDynamicDim(const nvinfer1::Dims& d) {
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] < 0) return true;
    }
    return false;
}

inline bool IsFiniteMatrix3f(const Eigen::Matrix3f& m) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            if (!std::isfinite(m(r, c))) return false;
    return true;
}

inline bool IsFiniteVec3f(const Eigen::Vector3f& v) {
    return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

inline bool ValidateAndNormalizeQuat(const Eigen::Quaternion<float>& q_in,
                                     Eigen::Quaternion<float>& q_out) {
    if (!std::isfinite(q_in.w()) || !std::isfinite(q_in.x()) ||
        !std::isfinite(q_in.y()) || !std::isfinite(q_in.z())) {
        return false;
    }
    float n = q_in.norm();
    if (!(n > 1e-6f)) return false;
    q_out = Eigen::Quaternion<float>(q_in.w() / n, q_in.x() / n, q_in.y() / n, q_in.z() / n);
    return true;
}

}  // namespace trt_bev_occ::detail

// Shared LSS ViewTransformer & CamParams builder (reused by both BEVDet runtime and tools/export_engine)
struct LSSGeometryConfig {
    int n_img = 6;
    int input_h = 256;
    int input_w = 704;
    int feat_h = 16;
    int feat_w = 44;
    float depth_start = 1.0f;
    float depth_end = 45.0f;
    float depth_step = 0.5f;
    int depth_num = 88;
    bool use_sid = false;
    float x_start = -40.0f;
    float x_step = 0.4f;
    float y_start = -40.0f;
    float y_step = 0.4f;
    float z_start = -1.0f;
    float z_step = 6.4f;
    int xgrid_num = 200;
    int ygrid_num = 200;
    int zgrid_num = 1;
    Eigen::Matrix3f post_rot = Eigen::Matrix3f::Identity();
    Eigen::Translation3f post_trans = Eigen::Translation3f(0.f, 0.f, 0.f);
};

struct LSSGeometryResult {
    std::vector<int> ranks_bev;
    std::vector<int> ranks_depth;
    std::vector<int> ranks_feat;
    std::vector<int> interval_starts;
    std::vector<int> interval_lengths;
};

trt_bev_occ::Status ComputeLSSGeometry(
    const LSSGeometryConfig& cfg,
    const std::vector<Eigen::Matrix3f>& cams_intrin,
    const std::vector<Eigen::Quaternion<float>>& cams2ego_rot,
    const std::vector<Eigen::Translation3f>& cams2ego_trans,
    LSSGeometryResult& out);

void FillCamParamsMatrix(
    int n_img, int cam_params_size,
    const Eigen::Matrix3f& post_rot,
    const Eigen::Translation3f& post_trans,
    const std::vector<Eigen::Matrix3f>& cams_intrin,
    const std::vector<Eigen::Quaternion<float>>& cams2ego_rot,
    const std::vector<Eigen::Translation3f>& cams2ego_trans,
    float* dst);

class adjFrame {
public:
    adjFrame() = default;
    adjFrame(int _n, size_t _buf_size)
        : n(_n),
          buf_size(_buf_size),
          scenes_token(_n > 0 ? _n : 0),
          ego2global_rot(_n > 0 ? _n : 0, Eigen::Quaternion<float>::Identity()),
          ego2global_trans(_n > 0 ? _n : 0, Eigen::Translation3f(0.f, 0.f, 0.f)) {
        if (_n <= 0 || _buf_size == 0) {
            init_status_ = trt_bev_occ::Status::InvalidArgument("adjFrame: invalid capacity or buffer size");
            return;
        }
        init_status_ = adj_buffer_.Reserve(static_cast<size_t>(_n) * _buf_size, true);
    }

    adjFrame(const adjFrame&) = delete;
    adjFrame& operator=(const adjFrame&) = delete;

    const trt_bev_occ::Status& InitStatus() const noexcept { return init_status_; }
    const std::string& lastScenesToken() const { return scenes_token[last]; }
    bool isInit() const noexcept { return init; }

    void reset() {
        last = 0;
        buffer_num = 0;
        init = false;
    }

    trt_bev_occ::Status saveFrameBuffer(const void* curr_buffer,
                                        const std::string& curr_token,
                                        const Eigen::Quaternion<float>& _ego2global_rot,
                                        const Eigen::Translation3f& _ego2global_trans,
                                        cudaStream_t stream = nullptr) {
        if (!init_status_.ok()) return init_status_;
        if (!curr_buffer || !adj_buffer_.data()) {
            return trt_bev_occ::Status::NotInitialized("adjFrame buffer is null");
        }
        int iters = init ? 1 : n;
        while (iters--) {
            last = (last + 1) % n;
            void* dst = static_cast<char*>(adj_buffer_.data()) + static_cast<size_t>(last) * buf_size;
            if (stream) {
                TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(dst, curr_buffer, buf_size,
                                                         cudaMemcpyDeviceToDevice, stream));
            } else {
                TRT_RETURN_IF_CUDA_ERROR(cudaMemcpy(dst, curr_buffer, buf_size,
                                                    cudaMemcpyDeviceToDevice));
            }
            scenes_token[last] = curr_token;
            ego2global_rot[last] = _ego2global_rot;
            ego2global_trans[last] = _ego2global_trans;
            buffer_num = std::min(buffer_num + 1, n);
        }
        init = true;
        return trt_bev_occ::Status::Ok();
    }

    int havingBuffer(int idx) const { return static_cast<int>(idx < buffer_num); }

    const void* getFrameBuffer(int idx) const {
        idx = ((-idx + last) % n + n) % n;
        return static_cast<const char*>(adj_buffer_.data()) + static_cast<size_t>(idx) * buf_size;
    }

    void getEgo2Global(int idx,
                       Eigen::Quaternion<float>& adj_ego2global_rot,
                       Eigen::Translation3f& adj_ego2global_trans) const {
        idx = ((-idx + last) % n + n) % n;
        adj_ego2global_rot = ego2global_rot[idx];
        adj_ego2global_trans = ego2global_trans[idx];
    }

private:
    trt_bev_occ::Status init_status_ = trt_bev_occ::Status::Ok();
    int n = 0;
    size_t buf_size = 0;
    int last = 0;
    int buffer_num = 0;
    bool init = false;
    std::vector<std::string> scenes_token;
    std::vector<Eigen::Quaternion<float>> ego2global_rot;
    std::vector<Eigen::Translation3f> ego2global_trans;
    trt_bev_occ::CudaDeviceBuffer adj_buffer_;
};

struct TemporalPoseInfo {
    std::string scene_token = "pipeline_stream";
    Eigen::Quaternion<float> ego2global_rot = Eigen::Quaternion<float>::Identity();
    Eigen::Translation3f ego2global_trans = Eigen::Translation3f(0.f, 0.f, 0.f);
    Eigen::Quaternion<float> lidar2ego_rot = Eigen::Quaternion<float>::Identity();
    Eigen::Translation3f lidar2ego_trans = Eigen::Translation3f(0.f, 0.f, 0.f);
    uint64_t timestamp_us = 0;
};

struct BEVDetRuntimeOptions {
    int device_id = 0;
    trt_bev_occ::ManifestPolicy manifest_policy = trt_bev_occ::ManifestPolicy::kWarnIfMissing;
    bool enable_cuda_graph = true;
    trt_bev_occ::SdkSamplingMode sampling_mode = trt_bev_occ::SdkSamplingMode::kAuto;
    std::string model_config_yaml;
    uint64_t max_temporal_gap_us = 2000000ULL;
    uint64_t max_cam_skew_us = 0;
    int32_t min_valid_cams = 0;
    bool has_initial_calibs = true;
    bool is_result_save = false;
    std::string debug_file_save_path = "c++_output/";
};

// Cohesive Sparse4D runtime staging & temporal queue state (v1 H=4/H=1 + v2/v3 InstanceBank)
struct Sparse4DRuntimeState {
    struct V1HistEntry {
        trt_bev_occ::CudaDeviceBuffer feat_dev;
        std::vector<float> lidar2img;
        Eigen::Matrix4d lidar2global = Eigen::Matrix4d::Identity();
        double timestamp_sec = 0.0;
    };

    trt_bev_occ::Sparse4DConfig cfg;
    std::unique_ptr<trt_bev_occ::SparseInstanceBank> bank;

    trt_bev_occ::CudaPinnedBuffer lidar2img_pinned[2];
    trt_bev_occ::CudaPinnedBuffer image_wh_pinned[2];
    trt_bev_occ::CudaPinnedBuffer time_interval_pinned[2];
    trt_bev_occ::CudaPinnedBuffer mask_pinned[2];
    trt_bev_occ::CudaPinnedBuffer temp_feat_pinned[2];
    trt_bev_occ::CudaPinnedBuffer temp_anchor_pinned[2];
    trt_bev_occ::CudaPinnedBuffer track_id_pinned[2];

    trt_bev_occ::CudaPinnedBuffer pred_feat_pinned;
    trt_bev_occ::CudaPinnedBuffer pred_anchor_pinned;
    trt_bev_occ::CudaPinnedBuffer pred_cls_pinned;
    trt_bev_occ::CudaPinnedBuffer pred_quality_pinned;
    trt_bev_occ::CudaPinnedBuffer pred_track_id_pinned;

    std::vector<float> fp32_feat_tmp;
    std::vector<float> fp32_anchor_tmp;
    std::vector<float> fp32_cls_tmp;
    std::vector<float> fp32_quality_tmp;
    camParams last_slot_param;

    // Sparse4D v1 H=4 GPU Historical Feature Queue (pre-allocated ring pool, zero runtime cudaMalloc)
    int v1_engine_queue_len = 0;
    int v1_active_queue_cap = 0;
    size_t v1_feat_bytes = 0;
    std::deque<V1HistEntry> v1_queue;
    std::vector<V1HistEntry> v1_pool;
    std::vector<float> v1_cur_l2i;
    Eigen::Matrix4d v1_cur_l2g = Eigen::Matrix4d::Identity();
    double v1_cur_ts_sec = 0.0;
    std::string v1_cur_scene;
    std::string v1_last_scene;
    double v1_last_ts_sec = 0.0;
    bool v1_has_last_ts = false;
    trt_bev_occ::CudaPinnedBuffer v1_hl2i_pinned[2];
    trt_bev_occ::CudaPinnedBuffer v1_hT_pinned[2];
    trt_bev_occ::CudaPinnedBuffer v1_hdt_pinned[2];
    trt_bev_occ::CudaPinnedBuffer v1_hmask_pinned[2];
};

class BEVDet {
public:
    BEVDet() = delete;

    BEVDet(const std::string& config_file, int n_img,
           std::vector<Eigen::Matrix3f> _cams_intrin,
           std::vector<Eigen::Quaternion<float>> _cams2ego_rot,
           std::vector<Eigen::Translation3f> _cams2ego_trans,
           const std::string& engine_file,
           const BEVDetRuntimeOptions& opts);

    BEVDet(const std::string& config_file, int n_img,
           std::vector<Eigen::Matrix3f> _cams_intrin,
           std::vector<Eigen::Quaternion<float>> _cams2ego_rot,
           std::vector<Eigen::Translation3f> _cams2ego_trans,
           const std::string& engine_file,
           YAML::Node& config,
           int device_id = 0,
           bool verify_manifest = true);

    BEVDet(const BEVDet&) = delete;
    BEVDet& operator=(const BEVDet&) = delete;

    const trt_bev_occ::Status& InitStatus() const noexcept { return init_status_; }
    bool IsReady() const noexcept { return init_status_.ok(); }

    int DoInfer(const camsData& cam_data, std::vector<Box>& out_detections,
                float& cost_time, int idx = -1);

    trt_bev_occ::Status DoInferSensor(const SensorBatchInput& sensor_batch,
                                      const camParams& param,
                                      const uint64_t* cam_timestamps_us,
                                      trt_bev_occ::PerceptionOutput* host_out,
                                      trt_bev_occ::DeviceOutputView* dev_out,
                                      cudaStream_t caller_stream = nullptr);

    trt_bev_occ::Status UpdateCalibration(const std::vector<trt_bev_occ::CameraCalib>& calibs);
    void ResetTemporalState();
    trt_bev_occ::RuntimeHealthStats GetHealthStats() const;

    void Benchmark(const camsData& cam_data, int warmup = 20, int iters = 100, bool dump_layers = true);

    size_t GetOccVoxelNum() const noexcept { return occ_voxel_num; }
    const uint8_t* GetOccLabelHost() const noexcept { return occ_label_u8_host_.as<uint8_t>(); }
    const int32_t* GetPanopticInstHost() const noexcept { return occ_inst_id_host_.as<int32_t>(); }
    int GetOccZ() const noexcept { return occ_z; }
    int GetBevH() const noexcept { return bev_h; }
    int GetBevW() const noexcept { return bev_w; }
    int GetNumCams() const noexcept { return N_img; }
    int GetInputH() const noexcept { return input_img_h; }
    int GetInputW() const noexcept { return input_img_w; }
    int GetDeviceId() const noexcept { return device_id_; }
    bool IsPredDet3D() const noexcept { return pred_det3d; }
    bool IsPredTracking() const noexcept {
        return use_sparse4d && s4d_.cfg.enable_tracking && s4d_.cfg.num_temp_instances > 0;
    }
    bool IsSparse4D() const noexcept { return use_sparse4d; }
    bool IsPredOcc() const noexcept { return pred_occ; }
    bool IsPredPanoptic() const noexcept { return pred_panoptic; }
    int GetLastPanopticInstances() const noexcept {
        return panoptic_post_ptr ? panoptic_post_ptr->GetLastInstanceCount() : 0;
    }
    cudaStream_t GetInferStream() const noexcept { return infer_stream; }
    int GetSafeCropTop() const;

    trt_bev_occ::Status PrepareSlotGraph(int slot, const uchar* imgs_dev,
                                         uint8_t* occ_u8_host, int src_y_offset = 0);
    trt_bev_occ::Status LaunchSlotAsync(int slot, cudaEvent_t done_event = nullptr,
                                        const TemporalPoseInfo* pose = nullptr);
    trt_bev_occ::Status DecodeSlotDet3D(std::vector<Box>& out_detections);
    void InvalidateSlotGraphs();
    void SyncInferStream();
    void SaveOccLabel(const uint8_t* occ_u8_host);

    ~BEVDet();

protected:
    void InitializeInternal(const std::string& config_file, int n_img, const std::string& engine_file);
    trt_bev_occ::Status InitParams(const std::string& config_file);
    trt_bev_occ::Status InitEngine(const std::string& engine_file);
    trt_bev_occ::Status DeserializeTRTEngine(const std::string& engine_file);
    trt_bev_occ::Status MallocDeviceMemory();
    trt_bev_occ::Status BindAllTensorAddresses();

    // Dense BEV LSS & Temporal helpers (src/bevdet_temporal.cpp)
    LSSGeometryConfig BuildLSSConfig() const;
    trt_bev_occ::Status ComputeViewTransformer(
        const std::vector<Eigen::Matrix3f>& in_intrin,
        const std::vector<Eigen::Quaternion<float>>& in_rot,
        const std::vector<Eigen::Translation3f>& in_trans,
        LSSGeometryResult& out) const;
    void InitCamParams(const std::vector<Eigen::Quaternion<float>>& curr_cams2ego_rot,
                       const std::vector<Eigen::Translation3f>& curr_cams2ego_trans,
                       const std::vector<Eigen::Matrix3f>& curr_cams_intrin);
    trt_bev_occ::Status UpdateSceneCalibration(const camParams& param);
    trt_bev_occ::Status GetAdjBEVFeature(const std::string& curr_scene_token,
                                         const Eigen::Quaternion<float>& ego2global_rot,
                                         const Eigen::Translation3f& ego2global_trans,
                                         cudaStream_t stream, int staging_slot);
    trt_bev_occ::Status GetStereoInputs(const std::string& curr_scene_token,
                                        const Eigen::Quaternion<float>& ego2global_rot,
                                        const Eigen::Translation3f& ego2global_trans,
                                        cudaStream_t stream, int staging_slot);
    void ComputeCurr2AdjTransformHost(const Eigen::Quaternion<float>& curr_ego2global_rot,
                                      const Eigen::Quaternion<float>& adj_ego2global_rot,
                                      const Eigen::Translation3f& curr_ego2global_trans,
                                      const Eigen::Translation3f& adj_ego2global_trans,
                                      float* transform_host) const;

    // Sparse4D runtime bridge (src/bevdet_sparse4d.cpp)
    trt_bev_occ::Status InitSparse4DState();
    void ResetSparse4DStateLocked();
    trt_bev_occ::Status PrepareSparse4DInputs(const camParams& param,
                                              const Eigen::Quaternion<float>& ego_rot_norm,
                                              cudaStream_t stream, int staging_slot,
                                              bool& out_was_reset);
    trt_bev_occ::Status DecodeSparse4DOutputs(const camParams& param,
                                              cudaStream_t stream,
                                              std::vector<Box>& out_boxes);

    // Deduplicated inference stage helpers (src/bevdet.cpp)
    trt_bev_occ::Status PrepareTemporalInputsLocked(const camParams& param,
                                                    const Eigen::Quaternion<float>& ego_rot_norm,
                                                    cudaStream_t stream, int staging_slot,
                                                    bool& out_was_reset);
    trt_bev_occ::Status SaveTemporalFeaturesLocked(const std::string& scene_token,
                                                   const Eigen::Quaternion<float>& ego_rot_norm,
                                                   const Eigen::Translation3f& ego_trans,
                                                   cudaStream_t stream);
    trt_bev_occ::Status RunOccAndPanopticLocked(cudaStream_t stream,
                                                uint8_t* occ_host_dst,
                                                bool copy_inst_host);
    trt_bev_occ::Status RunDet3DDecodeLocked(const camParams& param,
                                             cudaStream_t stream,
                                             std::vector<Box>& out_boxes);
    trt_bev_occ::Status ExecuteTrtGraph(cudaStream_t stream, bool allow_graph, bool& out_graph_used);
    void InvalidateGraphsLocked();
    void InvalidateSlotGraphsLocked();

private:
    trt_bev_occ::Status init_status_ = trt_bev_occ::Status::Ok();
    BEVDetRuntimeOptions opts_;
    int device_id_ = 0;
    std::string config_digest_;
    bool calib_initialized_ = false;
    mutable std::mutex infer_mtx_;

    bool is_result_save = false;
    std::string debug_file_save_path;

    int N_img = 6;
    int src_img_h = 900;
    int src_img_w = 1600;
    int input_img_h = 256;
    int input_img_w = 704;
    int crop_h = 140;
    int crop_w = 0;
    float resize_radio = 0.44f;
    int down_sample = 16;
    int feat_h = 16;
    int feat_w = 44;
    int bev_h = 200;
    int bev_w = 200;
    int bevpool_channel = 64;

    float depth_start = 1.0f;
    float depth_end = 45.0f;
    float depth_step = 0.5f;
    int depth_num = 88;
    float x_start = -40.0f;
    float x_end = 40.0f;
    float x_step = 0.4f;
    int xgrid_num = 200;
    float y_start = -40.0f;
    float y_end = 40.0f;
    float y_step = 0.4f;
    int ygrid_num = 200;
    float z_start = -1.0f;
    float z_end = 5.4f;
    float z_step = 6.4f;
    int zgrid_num = 1;

    std::vector<float> mean;
    std::vector<float> std;

    bool use_depth = true;
    bool use_adj = false;
    bool use_stereo = false;
    bool use_sid = false;
    bool use_sparse4d = false;
    bool to_rgb_ = false;
    bool pred_det3d = false;
    bool pred_occ = true;
    bool pred_panoptic = false;
    int adj_num = 0;
    int occ_z = 16;

    Sparse4DRuntimeState s4d_;

    std::vector<int> panoptic_thing_classes;
    float panoptic_center_thresh = 0.1f;
    int panoptic_max_instances = 256;
    float panoptic_max_assign_dist = 20.0f;

    int class_num = 0;
    float score_thresh = 0.1f;
    float nms_overlap_thresh = 0.2f;
    int nms_pre_maxnum = 1000;
    int nms_post_maxnum = 500;
    std::vector<float> nms_rescale_factor;
    std::vector<float> nms_thr_per_task;
    std::vector<int> class_num_pre_task;
    std::map<std::string, int> out_num_task_head;

    std::vector<Eigen::Matrix3f> cams_intrin;
    std::vector<Eigen::Quaternion<float>> cams2ego_rot;
    std::vector<Eigen::Translation3f> cams2ego_trans;

    int occ_class_num = 18;
    std::vector<int> occ_class_num_pre_task;

    Eigen::Matrix3f post_rot = Eigen::Matrix3f::Identity();
    Eigen::Translation3f post_trans = Eigen::Translation3f(0.f, 0.f, 0.f);

    std::vector<std::string> tensor_names_;
    std::vector<trt_bev_occ::CudaDeviceBuffer> trt_buffers_;
    std::vector<void*> post_buffer_vec_;
    std::map<std::string, int> buffer_map;

    trt_bev_occ::CudaPinnedBuffer cam_params_pinned_;
    trt_bev_occ::CudaPinnedBuffer transforms_pinned_[2];
    trt_bev_occ::CudaPinnedBuffer flag_pinned_[2];
    trt_bev_occ::CudaPinnedBuffer stereo_trans_pinned_[2];
    cudaEvent_t staging_done_ev_[2] = {nullptr, nullptr};
    int async_staging_slot_ = 0;

    int valid_feat_num = 0;
    int unique_bev_num = 0;
    int transform_size = 6;
    int cam_params_size = 27;

    Logger g_logger;

    trt_bev_occ::TrtUniquePtr<nvinfer1::IRuntime> trt_runtime;
    trt_bev_occ::TrtUniquePtr<nvinfer1::ICudaEngine> trt_engine;
    trt_bev_occ::TrtUniquePtr<nvinfer1::IExecutionContext> trt_context;

    std::unique_ptr<PreprocessGPU> preprocess_ptr;
    std::unique_ptr<PostprocessGPU> postprocess_ptr;
    std::unique_ptr<PanopticPostprocessGPU> panoptic_post_ptr;
    std::unique_ptr<adjFrame> adj_frame_ptr;
    std::unique_ptr<adjFrame> stereo_frame_ptr;

    cudaStream_t infer_stream = nullptr;
    cudaEvent_t ev_pre0_ = nullptr;
    cudaEvent_t ev_pre1_ = nullptr;
    cudaEvent_t ev_trt1_ = nullptr;
    cudaEvent_t ev_post1_ = nullptr;
    cudaEvent_t ev_sync_ = nullptr;

    int img_binding_idx = 0;
    std::string img_tensor_name_;
    bool det3d_output_fp16 = false;
    size_t occ_voxel_num = 0;
    trt_bev_occ::CudaDeviceBuffer occ_label_u8_dev_;
    trt_bev_occ::CudaPinnedBuffer occ_label_u8_host_;
    trt_bev_occ::CudaDeviceBuffer occ_inst_id_dev_;
    trt_bev_occ::CudaPinnedBuffer occ_inst_id_host_;

    cudaGraph_t infer_graph = nullptr;
    cudaGraphExec_t infer_graph_exec = nullptr;
    bool graph_captured = false;
    bool graph_capture_failed_ = false;

    cudaGraph_t slot_graph[2] = {nullptr, nullptr};
    cudaGraphExec_t slot_graph_exec[2] = {nullptr, nullptr};
    bool slot_graph_ready[2] = {false, false};
    const uchar* slot_imgs_dev[2] = {nullptr, nullptr};
    uint8_t* slot_occ_host[2] = {nullptr, nullptr};
    int slot_src_y_offset[2] = {0, 0};

    uint64_t frames_completed_ = 0;
    uint64_t frames_failed_ = 0;
    uint64_t temporal_resets_ = 0;
    uint64_t total_dropped_cams_ = 0;
    bool has_last_timestamp_ = false;
    uint64_t last_timestamp_us_ = 0;
};

#endif
