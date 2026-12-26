#ifndef __BEVDET_H__
#define __BEVDET_H__

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "common.h"
#include "status.h"
#include "engine_manifest.h"
#include "postprocess.h"
#include "panoptic_postprocess.h"
#include "preprocess.h"
#include "data.h"

#include "NvInfer.h"

class adjFrame {
public:
    adjFrame() = default;
    adjFrame(int _n, size_t _buf_size)
        : n(_n),
          buf_size(_buf_size),
          scenes_token(_n),
          ego2global_rot(_n),
          ego2global_trans(_n) {
        CHECK_CUDA(cudaMalloc((void**)&adj_buffer, static_cast<size_t>(_n) * _buf_size));
        CHECK_CUDA(cudaMemset(adj_buffer, 0, static_cast<size_t>(_n) * _buf_size));
        last = 0;
        buffer_num = 0;
        init = false;

        for (auto &rot : ego2global_rot) {
            rot = Eigen::Quaternion<float>::Identity();
        }
        for (auto &trans : ego2global_trans) {
            trans = Eigen::Translation3f(0.f, 0.f, 0.f);
        }
    }

    adjFrame(const adjFrame&) = delete;
    adjFrame& operator=(const adjFrame&) = delete;

    const std::string& lastScenesToken() const { return scenes_token[last]; }
    bool isInit() const { return init; }

    void reset() {
        last = 0;
        buffer_num = 0;
        init = false;
    }

    void saveFrameBuffer(const void* curr_buffer,
                         const std::string &curr_token,
                         const Eigen::Quaternion<float> &_ego2global_rot,
                         const Eigen::Translation3f &_ego2global_trans,
                         cudaStream_t stream = nullptr) {
        int iters = init ? 1 : n;
        while (iters--) {
            last = (last + 1) % n;
            if (stream) {
                CHECK_CUDA(cudaMemcpyAsync((char*)adj_buffer + static_cast<size_t>(last) * buf_size, curr_buffer,
                                           buf_size, cudaMemcpyDeviceToDevice, stream));
            } else {
                CHECK_CUDA(cudaMemcpy((char*)adj_buffer + static_cast<size_t>(last) * buf_size, curr_buffer,
                                      buf_size, cudaMemcpyDeviceToDevice));
            }
            scenes_token[last] = curr_token;
            ego2global_rot[last] = _ego2global_rot;
            ego2global_trans[last] = _ego2global_trans;
            buffer_num = std::min(buffer_num + 1, n);
        }
        init = true;
    }

    int havingBuffer(int idx) const { return static_cast<int>(idx < buffer_num); }

    const void* getFrameBuffer(int idx) const {
        idx = (-idx + last + n) % n;
        return (const char*)adj_buffer + static_cast<size_t>(idx) * buf_size;
    }

    void getEgo2Global(int idx,
                       Eigen::Quaternion<float> &adj_ego2global_rot,
                       Eigen::Translation3f &adj_ego2global_trans) const {
        idx = (-idx + last + n) % n;
        adj_ego2global_rot = ego2global_rot[idx];
        adj_ego2global_trans = ego2global_trans[idx];
    }

    ~adjFrame() {
        if (adj_buffer) {
            cudaFree(adj_buffer);
            adj_buffer = nullptr;
        }
    }

private:
    int n = 0;
    size_t buf_size = 0;
    int last = 0;
    int buffer_num = 0;
    bool init = false;

    std::vector<std::string> scenes_token;
    std::vector<Eigen::Quaternion<float>> ego2global_rot;
    std::vector<Eigen::Translation3f> ego2global_trans;
    void* adj_buffer = nullptr;
};

struct TemporalPoseInfo {
    std::string scene_token = "pipeline_stream";
    Eigen::Quaternion<float> ego2global_rot = Eigen::Quaternion<float>::Identity();
    Eigen::Translation3f ego2global_trans = Eigen::Translation3f(0.f, 0.f, 0.f);
};

class BEVDet {
public:
    BEVDet() = delete;
    BEVDet(const std::string &config_file, int n_img,
           std::vector<Eigen::Matrix3f> _cams_intrin,
           std::vector<Eigen::Quaternion<float>> _cams2ego_rot,
           std::vector<Eigen::Translation3f> _cams2ego_trans,
           const std::string &engine_file,
           YAML::Node &config,
           int device_id = 0,
           bool verify_manifest = true);

    BEVDet(const BEVDet&) = delete;
    BEVDet& operator=(const BEVDet&) = delete;

    const trt_bev_occ::Status& InitStatus() const noexcept { return init_status_; }
    bool IsReady() const noexcept { return init_status_.ok(); }

    int DoInfer(const camsData &cam_data, std::vector<Box> &out_detections,
                float &cost_time, int idx = -1);

    // Production zero-copy sensor ingress (NV12 / UYVY / RGB / BGR / RGBA + valid_mask + undistort LUT)
    trt_bev_occ::Status DoInferSensor(const SensorBatchInput &sensor_batch,
                                      const camParams &param,
                                      std::vector<Box> &out_detections,
                                      float *pre_ms = nullptr,
                                      float *trt_ms = nullptr,
                                      float *post_ms = nullptr);

    void ResetTemporalState();

    void Benchmark(const camsData &cam_data, int warmup = 20, int iters = 100, bool dump_layers = true);

    // Double-buffered pipeline support (now supports 1f, 4D, Stereo, Det3D, OCC & Panoptic!)
    size_t GetOccVoxelNum() const { return occ_voxel_num; }
    const uint8_t* GetOccLabelHost() const { return occ_label_u8_host; }
    const int32_t* GetPanopticInstHost() const { return occ_inst_id_host; }
    int GetOccZ() const { return occ_z; }
    int GetBevH() const { return bev_h; }
    int GetBevW() const { return bev_w; }
    int GetNumCams() const { return N_img; }
    int GetInputH() const { return input_img_h; }
    int GetInputW() const { return input_img_w; }
    int GetDeviceId() const { return device_id_; }
    bool IsPredDet3D() const { return pred_det3d; }
    bool IsPredOcc() const { return pred_occ; }
    bool IsPredPanoptic() const { return pred_panoptic; }
    int GetLastPanopticInstances() const { return panoptic_post_ptr ? panoptic_post_ptr->GetLastInstanceCount() : 0; }
    cudaStream_t GetInferStream() const { return infer_stream; }
    int GetSafeCropTop() const;

    void PrepareSlotGraph(int slot, const uchar* imgs_dev, uint8_t* occ_u8_host, int src_y_offset = 0);
    void LaunchSlotAsync(int slot, cudaEvent_t done_event = nullptr,
                         const TemporalPoseInfo* pose = nullptr);
    void DecodeSlotDet3D(std::vector<Box> &out_detections);
    void SyncInferStream();
    void SaveOccLabel(const uint8_t* occ_u8_host);

    ~BEVDet();

protected:
    trt_bev_occ::Status InitParams(const std::string &config_file);

    void InitViewTransformer(std::vector<int> &ranks_bev_vec,
                             std::vector<int> &ranks_depth_vec,
                             std::vector<int> &ranks_feat_vec,
                             std::vector<int> &interval_starts_vec,
                             std::vector<int> &interval_lengths_vec);

    trt_bev_occ::Status InitEngine(const std::string &engine_file, bool verify_manifest);
    trt_bev_occ::Status DeserializeTRTEngine(const std::string &engine_file, bool verify_manifest);
    trt_bev_occ::Status MallocDeviceMemory();
    void BindAllTensorAddresses();

    void InitCamParams(const std::vector<Eigen::Quaternion<float>> &curr_cams2ego_rot,
                       const std::vector<Eigen::Translation3f> &curr_cams2ego_trans,
                       const std::vector<Eigen::Matrix3f> &cams_intrin);

    void UpdateSceneCalibration(const camParams &param);

    void GetAdjBEVFeature(const std::string &curr_scene_token,
                          const Eigen::Quaternion<float> &ego2global_rot,
                          const Eigen::Translation3f &ego2global_trans);

    void GetStereoInputs(const std::string &curr_scene_token,
                         const Eigen::Quaternion<float> &ego2global_rot,
                         const Eigen::Translation3f &ego2global_trans);

    void ComputeCurr2AdjTransformHost(const Eigen::Quaternion<float> &curr_ego2global_rot,
                                      const Eigen::Quaternion<float> &adj_ego2global_rot,
                                      const Eigen::Translation3f &curr_ego2global_trans,
                                      const Eigen::Translation3f &adj_ego2global_trans,
                                      float* transform_host);

    void ExecuteCoreComputeGraph();
    void InvalidateGraphs();

private:
    trt_bev_occ::Status init_status_ = trt_bev_occ::Status::Ok();
    int device_id_ = 0;
    mutable std::mutex infer_mtx_;

    bool is_load_input_from_torch = false;
    bool is_result_save = false;
    std::string debug_in_from_torch_path;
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
    bool pred_det3d = false;
    bool pred_occ = true;
    bool pred_panoptic = false;
    int adj_num = 0;
    int occ_z = 16;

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

    // TRT 10 Tensor-Name Buffer Registry (RAII managed)
    std::vector<std::string> tensor_names_;
    std::vector<trt_bev_occ::CudaDeviceBuffer> trt_buffers_;
    std::vector<void*> post_buffer_vec_;
    std::map<std::string, int> buffer_map;

    // Pinned host staging buffers for zero-stall async H2D uploads
    trt_bev_occ::CudaPinnedBuffer cam_params_pinned_;
    trt_bev_occ::CudaPinnedBuffer transforms_pinned_;
    trt_bev_occ::CudaPinnedBuffer flag_pinned_;
    trt_bev_occ::CudaPinnedBuffer stereo_trans_pinned_;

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
    int img_binding_idx = 0;
    std::string img_tensor_name_;
    bool det3d_output_fp16 = false;
    size_t occ_voxel_num = 0;
    uint8_t* occ_label_u8_dev = nullptr;
    uint8_t* occ_label_u8_host = nullptr;
    int32_t* occ_inst_id_dev = nullptr;
    int32_t* occ_inst_id_host = nullptr;

    // Core GPU Compute Graph (works for 1f, 4D, Stereo, Det3D, OCC & Panoptic!)
    cudaGraph_t infer_graph = nullptr;
    cudaGraphExec_t infer_graph_exec = nullptr;
    bool graph_captured = false;

    cudaGraph_t slot_graph[2] = {nullptr, nullptr};
    cudaGraphExec_t slot_graph_exec[2] = {nullptr, nullptr};
    bool slot_graph_ready[2] = {false, false};
    const uchar* slot_imgs_dev[2] = {nullptr, nullptr};
    uint8_t* slot_occ_host[2] = {nullptr, nullptr};
    int slot_src_y_offset[2] = {0, 0};
};

#endif
