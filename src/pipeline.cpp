#include "pipeline.h"
#include <chrono>
#include <thread>
#include <cstdio>

using std::chrono::high_resolution_clock;
using std::chrono::duration;

DoubleBufferPipeline::DoubleBufferPipeline(BEVDet &bevdet,
                                           size_t img_n,
                                           size_t img_w,
                                           size_t img_h,
                                           DecodeBackend backend)
    : bevdet_(bevdet),
      img_n_(img_n),
      img_w_(img_w),
      img_h_(img_h),
      crop_top_(bevdet.GetSafeCropTop()),
      roi_h_(img_h - static_cast<size_t>(crop_top_)),
      voxel_num_(bevdet.GetOccVoxelNum()),
      backend_(backend) {

    size_t img_bytes = img_n_ * 3 * img_w_ * roi_h_ * sizeof(uchar);
    size_t occ_bytes = voxel_num_ * sizeof(uint8_t);

    for (int s = 0; s < 2; ++s) {
        CHECK_CUDA(cudaMalloc((void**)&slots_[s].imgs_dev, img_bytes));
        CHECK_CUDA(cudaMemset(slots_[s].imgs_dev, 0, img_bytes));
        if (occ_bytes > 0) {
            CHECK_CUDA(cudaMallocHost((void**)&slots_[s].occ_u8_host, occ_bytes));
        }
        CHECK_CUDA(cudaEventCreateWithFlags(&slots_[s].infer_done, cudaEventDisableTiming));
        bevdet_.PrepareSlotGraph(s, slots_[s].imgs_dev, slots_[s].occ_u8_host, crop_top_);
    }

#ifdef __HAVE_NVJPEG__
    if (backend_ == DecodeBackend::NVJPEG) {
        nvdec_.reset(new nvjpegDecoder(img_n_, DECODE_BGR));
    }
#else
    backend_ = DecodeBackend::CPU;
#endif
}

DoubleBufferPipeline::~DoubleBufferPipeline() {
    for (int s = 0; s < 2; ++s) {
        if (slots_[s].infer_done) CHECK_CUDA(cudaEventDestroy(slots_[s].infer_done));
        if (slots_[s].occ_u8_host) CHECK_CUDA(cudaFreeHost(slots_[s].occ_u8_host));
        if (slots_[s].imgs_dev) CHECK_CUDA(cudaFree(slots_[s].imgs_dev));
    }
}

void DoubleBufferPipeline::DecodeIntoSlot(int slot, const std::vector<std::vector<char>> &imgs_data) {
#ifdef __HAVE_NVJPEG__
    if (backend_ == DecodeBackend::NVJPEG && nvdec_) {
        nvdec_->decode(imgs_data, slots_[slot].imgs_dev, crop_top_);
        return;
    }
#endif
    decode_cpu(imgs_data, slots_[slot].imgs_dev, img_w_, img_h_, crop_top_);
}

PipelineStats DoubleBufferPipeline::RunSerial(int num_frames,
                                              const FrameProvider &provider,
                                              const ResultHandler &handler) {
    PipelineStats st;
    if (num_frames <= 0) return st;

    double sum_dec = 0.0;
    double sum_inf = 0.0;
    auto t_start = high_resolution_clock::now();

    for (int f = 0; f < num_frames; ++f) {
        int slot = f & 1;
        const auto &jpeg_bufs = provider(f);

        auto d0 = high_resolution_clock::now();
        DecodeIntoSlot(slot, jpeg_bufs);
        auto d1 = high_resolution_clock::now();

        bevdet_.LaunchSlotAsync(slot, slots_[slot].infer_done);
        CHECK_CUDA(cudaEventSynchronize(slots_[slot].infer_done));
        auto d2 = high_resolution_clock::now();

        sum_dec += duration<double, std::milli>(d1 - d0).count();
        sum_inf += duration<double, std::milli>(d2 - d1).count();
        last_slot_ = slot;

        if (handler) {
            handler(f, slots_[slot].occ_u8_host, voxel_num_);
        }
    }

    auto t_end = high_resolution_clock::now();
    st.total_ms = duration<double, std::milli>(t_end - t_start).count();
    st.avg_frame_ms = st.total_ms / num_frames;
    st.fps = 1000.0 / st.avg_frame_ms;
    st.avg_decode_ms = sum_dec / num_frames;
    st.avg_infer_ms = sum_inf / num_frames;
    return st;
}

PipelineStats DoubleBufferPipeline::RunPipelined(int num_frames,
                                                 const FrameProvider &provider,
                                                 const ResultHandler &handler) {
    PipelineStats st;
    if (num_frames <= 0) return st;

    for (int s = 0; s < 2; ++s) {
        slots_[s].ready = false;
        slots_[s].frame_idx = -1;
    }

    double sum_dec = 0.0;
    double sum_inf = 0.0;
    auto t_start = high_resolution_clock::now();

    // Producer thread: decodes frame f into slot (f & 1) as soon as that slot is released
    std::thread decode_thread([&]() {
        CHECK_CUDA(cudaSetDevice(0));
        for (int f = 0; f < num_frames; ++f) {
            int slot = f & 1;
            {
                std::unique_lock<std::mutex> lk(slots_[slot].mtx);
                slots_[slot].cv.wait(lk, [&]() { return !slots_[slot].ready; });
            }

            const auto &jpeg_bufs = provider(f);
            auto d0 = high_resolution_clock::now();
            DecodeIntoSlot(slot, jpeg_bufs);
            auto d1 = high_resolution_clock::now();
            sum_dec += duration<double, std::milli>(d1 - d0).count();

            {
                std::lock_guard<std::mutex> lk(slots_[slot].mtx);
                slots_[slot].frame_idx = f;
                slots_[slot].ready = true;
            }
            slots_[slot].cv.notify_one();
        }
    });

    // Consumer (calling thread): 2-deep lookahead CUDA Graph submission!
    // Enqueues frame f's Graph onto infer_stream immediately (back-to-back with frame f-1 on GPU
    // with zero inter-frame host round-trip gap), then blocking-waits on frame f-1's completion event.
    int pending_slot = -1;
    int pending_frame = -1;
    for (int f = 0; f < num_frames; ++f) {
        int slot = f & 1;
        {
            std::unique_lock<std::mutex> lk(slots_[slot].mtx);
            slots_[slot].cv.wait(lk, [&]() { return slots_[slot].ready; });
        }

        auto i0 = high_resolution_clock::now();
        bevdet_.LaunchSlotAsync(slot, slots_[slot].infer_done);

        if (pending_slot != -1) {
            CHECK_CUDA(cudaEventSynchronize(slots_[pending_slot].infer_done));
            auto i1 = high_resolution_clock::now();
            sum_inf += duration<double, std::milli>(i1 - i0).count();
            last_slot_ = pending_slot;

            if (handler) {
                handler(pending_frame, slots_[pending_slot].occ_u8_host, voxel_num_);
            }

            {
                std::lock_guard<std::mutex> lk(slots_[pending_slot].mtx);
                slots_[pending_slot].ready = false;
            }
            slots_[pending_slot].cv.notify_one();
        }
        pending_slot = slot;
        pending_frame = f;
    }

    // Drain final in-flight frame
    if (pending_slot != -1) {
        auto i0 = high_resolution_clock::now();
        CHECK_CUDA(cudaEventSynchronize(slots_[pending_slot].infer_done));
        auto i1 = high_resolution_clock::now();
        sum_inf += duration<double, std::milli>(i1 - i0).count();
        last_slot_ = pending_slot;

        if (handler) {
            handler(pending_frame, slots_[pending_slot].occ_u8_host, voxel_num_);
        }

        {
            std::lock_guard<std::mutex> lk(slots_[pending_slot].mtx);
            slots_[pending_slot].ready = false;
        }
        slots_[pending_slot].cv.notify_one();
    }

    decode_thread.join();

    auto t_end = high_resolution_clock::now();
    st.total_ms = duration<double, std::milli>(t_end - t_start).count();
    st.avg_frame_ms = st.total_ms / num_frames;
    st.fps = 1000.0 / st.avg_frame_ms;
    st.avg_decode_ms = sum_dec / num_frames;
    st.avg_infer_ms = sum_inf / num_frames;
    return st;
}
