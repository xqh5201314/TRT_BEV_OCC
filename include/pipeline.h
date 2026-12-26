#ifndef __PIPELINE_H__
#define __PIPELINE_H__

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "bevdet.h"
#include "cpu_jpegdecoder.h"
#include "status.h"
#ifdef __HAVE_NVJPEG__
#include "nvjpegdecoder.h"
#endif

enum class DecodeBackend {
    CPU,
    NVJPEG
};

struct PipelineStats {
    double total_ms = 0.0;
    double avg_frame_ms = 0.0;
    double fps = 0.0;
    double avg_decode_ms = 0.0;
    double avg_infer_ms = 0.0;
};

// Ping-Pong Double-Buffered Decode || GPU Inference Pipeline.
// Overlaps multi-threaded JPEG decode (CPU / NVJPEG) of frame t+1 with
// CUDA Graph GPU inference (1f / 4D / Stereo / Det3D / OCC / Panoptic) of frame t.
class DoubleBufferPipeline {
public:
    DoubleBufferPipeline(BEVDet &bevdet,
                         size_t img_n,
                         size_t img_w,
                         size_t img_h,
                         DecodeBackend backend);
    ~DoubleBufferPipeline();

    DoubleBufferPipeline(const DoubleBufferPipeline&) = delete;
    DoubleBufferPipeline& operator=(const DoubleBufferPipeline&) = delete;

    const trt_bev_occ::Status& InitStatus() const noexcept { return init_status_; }

    using FrameProvider = std::function<const std::vector<std::vector<char>>& (int frame_idx)>;
    using PoseProvider = std::function<TemporalPoseInfo (int frame_idx)>;
    using ResultHandler = std::function<void(int frame_idx, const uint8_t* occ_u8_host, size_t voxel_num)>;
    using Det3DHandler = std::function<void(int frame_idx, const std::vector<Box>& boxes)>;

    PipelineStats RunSerial(int num_frames,
                            const FrameProvider &provider,
                            const ResultHandler &handler = nullptr,
                            const PoseProvider &pose_provider = nullptr,
                            const Det3DHandler &det_handler = nullptr);

    PipelineStats RunPipelined(int num_frames,
                               const FrameProvider &provider,
                               const ResultHandler &handler = nullptr,
                               const PoseProvider &pose_provider = nullptr,
                               const Det3DHandler &det_handler = nullptr);

    const uint8_t* GetLastOutput() const { return slots_[last_slot_].occ_u8_host; }
    const std::vector<Box>& GetLastBoxes() const { return last_boxes_; }

private:
    int DecodeIntoSlot(int slot, const std::vector<std::vector<char>> &imgs_data);

    struct Slot {
        uchar* imgs_dev = nullptr;
        uint8_t* occ_u8_host = nullptr;
        cudaEvent_t infer_done = nullptr;
        bool ready = false;
        int frame_idx = -1;
        std::mutex mtx;
        std::condition_variable cv;
    };

    trt_bev_occ::Status init_status_ = trt_bev_occ::Status::Ok();
    BEVDet &bevdet_;
    int device_id_ = 0;
    size_t img_n_;
    size_t img_w_;
    size_t img_h_;
    int crop_top_ = 0;
    size_t roi_h_ = 0;
    size_t voxel_num_;
    DecodeBackend backend_;
    Slot slots_[2];
    int last_slot_ = 0;
    std::vector<Box> last_boxes_;

#ifdef __HAVE_NVJPEG__
    std::unique_ptr<nvjpegDecoder> nvdec_;
#endif
};

#endif
