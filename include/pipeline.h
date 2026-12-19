#ifndef __PIPELINE_H__
#define __PIPELINE_H__

#include <vector>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <memory>
#include "bevdet.h"
#include "cpu_jpegdecoder.h"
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
// CUDA Graph GPU inference (Preprocess + TRT + Pack + Pinned D2H) of frame t.
class DoubleBufferPipeline {
public:
    DoubleBufferPipeline(BEVDet &bevdet,
                         size_t img_n,
                         size_t img_w,
                         size_t img_h,
                         DecodeBackend backend);
    ~DoubleBufferPipeline();

    using FrameProvider = std::function<const std::vector<std::vector<char>>& (int frame_idx)>;
    using ResultHandler = std::function<void(int frame_idx, const uint8_t* occ_u8_host, size_t voxel_num)>;

    // Execute N frames serially (Decode -> GPU Graph) as an apples-to-apples baseline
    PipelineStats RunSerial(int num_frames,
                            const FrameProvider &provider,
                            const ResultHandler &handler = nullptr);

    // Execute N frames in double-buffered producer/consumer parallel mode
    PipelineStats RunPipelined(int num_frames,
                               const FrameProvider &provider,
                               const ResultHandler &handler = nullptr);

    // Access the last completed slot's pinned output buffer
    const uint8_t* GetLastOutput() const { return slots_[last_slot_].occ_u8_host; }

private:
    void DecodeIntoSlot(int slot, const std::vector<std::vector<char>> &imgs_data);

    struct Slot {
        uchar* imgs_dev = nullptr;
        uint8_t* occ_u8_host = nullptr;
        cudaEvent_t infer_done = nullptr;
        bool ready = false;
        int frame_idx = -1;
        std::mutex mtx;
        std::condition_variable cv;
    };

    BEVDet &bevdet_;
    size_t img_n_;
    size_t img_w_;
    size_t img_h_;
    int crop_top_ = 0;
    size_t roi_h_ = 0;
    size_t voxel_num_;
    DecodeBackend backend_;
    Slot slots_[2];
    int last_slot_ = 0;

#ifdef __HAVE_NVJPEG__
    std::unique_ptr<nvjpegDecoder> nvdec_;
#endif
};

#endif
