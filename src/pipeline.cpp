#include "pipeline.h"
#include "cuda_utils.h"
#include "nvtx_utils.h"

#include <chrono>
#include <cstdio>
#include <thread>

using std::chrono::duration;
using std::chrono::steady_clock;
using trt_bev_occ::ScopedCudaDevice;
using trt_bev_occ::Status;
using trt_bev_occ::StatusFromCuda;

DoubleBufferPipeline::DoubleBufferPipeline(BEVDet &bevdet,
                                           size_t img_n,
                                           size_t img_w,
                                           size_t img_h,
                                           DecodeBackend backend)
    : bevdet_(bevdet),
      device_id_(bevdet.GetDeviceId()),
      img_n_(img_n),
      img_w_(img_w),
      img_h_(img_h),
      crop_top_(bevdet.GetSafeCropTop()),
      roi_h_(img_h > static_cast<size_t>(crop_top_) ? (img_h - static_cast<size_t>(crop_top_)) : img_h),
      voxel_num_(bevdet.GetOccVoxelNum()),
      backend_(backend) {
    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) {
        init_status_ = dev_guard.status();
        return;
    }

    size_t img_bytes = img_n_ * 3 * img_w_ * roi_h_ * sizeof(uchar);
    size_t occ_bytes = voxel_num_ * sizeof(uint8_t);

    for (int s = 0; s < 2; ++s) {
        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&slots_[s].imgs_dev), img_bytes);
        if (err != cudaSuccess) { init_status_ = StatusFromCuda(err, __FILE__, __LINE__); return; }
        err = cudaMemset(slots_[s].imgs_dev, 0, img_bytes);
        if (err != cudaSuccess) { init_status_ = StatusFromCuda(err, __FILE__, __LINE__); return; }
        if (occ_bytes > 0) {
            err = cudaMallocHost(reinterpret_cast<void**>(&slots_[s].occ_u8_host), occ_bytes);
            if (err != cudaSuccess) { init_status_ = StatusFromCuda(err, __FILE__, __LINE__); return; }
        }
        // Use cudaEventBlockingSync so host thread sleeps (futex) instead of busy-spinning 100% CPU!
        err = cudaEventCreateWithFlags(&slots_[s].infer_done,
                                       cudaEventDisableTiming | cudaEventBlockingSync);
        if (err != cudaSuccess) { init_status_ = StatusFromCuda(err, __FILE__, __LINE__); return; }

        init_status_ = bevdet_.PrepareSlotGraph(s, slots_[s].imgs_dev, slots_[s].occ_u8_host, crop_top_);
        if (!init_status_.ok()) return;
    }

#ifdef __HAVE_NVJPEG__
    if (backend_ == DecodeBackend::NVJPEG) {
        nvdec_ = std::make_unique<nvjpegDecoder>(img_n_, DECODE_BGR);
    }
#else
    backend_ = DecodeBackend::CPU;
#endif
}

DoubleBufferPipeline::~DoubleBufferPipeline() {
    ScopedCudaDevice dev_guard(device_id_);
    // CRITICAL (P0-4): Sync stream and destroy slot CUDA Graphs BEFORE freeing slot buffers!
    bevdet_.SyncInferStream();
    bevdet_.InvalidateSlotGraphs();
    for (int s = 0; s < 2; ++s) {
        if (slots_[s].infer_done) { cudaEventDestroy(slots_[s].infer_done); slots_[s].infer_done = nullptr; }
        if (slots_[s].occ_u8_host) { cudaFreeHost(slots_[s].occ_u8_host); slots_[s].occ_u8_host = nullptr; }
        if (slots_[s].imgs_dev) { cudaFree(slots_[s].imgs_dev); slots_[s].imgs_dev = nullptr; }
    }
}

int DoubleBufferPipeline::DecodeIntoSlot(int slot, const std::vector<std::vector<char>> &imgs_data) {
    TRT_NVTX_SCOPE_COLOR("Pipeline::Decode", 0xFF0F9D58u);
#ifdef __HAVE_NVJPEG__
    if (backend_ == DecodeBackend::NVJPEG && nvdec_) {
        return nvdec_->decode(imgs_data, slots_[slot].imgs_dev, crop_top_);
    }
#endif
    return decode_cpu(imgs_data, slots_[slot].imgs_dev, img_w_, img_h_, crop_top_);
}

PipelineStats DoubleBufferPipeline::RunSerial(int num_frames,
                                              const FrameProvider &provider,
                                              const ResultHandler &handler,
                                              const PoseProvider &pose_provider,
                                              const Det3DHandler &det_handler) {
    PipelineStats st;
    if (num_frames <= 0 || !init_status_.ok()) return st;

    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return st;

    double sum_dec = 0.0;
    double sum_inf = 0.0;
    int executed = 0;
    auto t_start = steady_clock::now();

    for (int f = 0; f < num_frames; ++f) {
        int slot = f & 1;
        const auto &jpeg_bufs = provider(f);
        TemporalPoseInfo pose = pose_provider ? pose_provider(f) : TemporalPoseInfo{};

        auto d0 = steady_clock::now();
        if (DecodeIntoSlot(slot, jpeg_bufs) != EXIT_SUCCESS) {
            TRT_LOG_ERROR("Pipeline", "RunSerial decode failed at frame %d", f);
            break;
        }
        auto d1 = steady_clock::now();

        Status lst = bevdet_.LaunchSlotAsync(slot, slots_[slot].infer_done, &pose);
        if (!lst.ok()) {
            TRT_LOG_ERROR("Pipeline", "RunSerial launch failed at frame %d: %s", f, lst.ToString().c_str());
            break;
        }
        CHECK_CUDA(cudaEventSynchronize(slots_[slot].infer_done));
        if (bevdet_.IsSparse4D() || (bevdet_.IsPredDet3D() && det_handler)) {
            Status dst = bevdet_.DecodeSlotDet3D(last_boxes_);
            if (!dst.ok()) {
                TRT_LOG_ERROR("Pipeline", "RunSerial Det3D decode failed at frame %d: %s", f, dst.ToString().c_str());
                break;
            }
        }
        auto d2 = steady_clock::now();

        sum_dec += duration<double, std::milli>(d1 - d0).count();
        sum_inf += duration<double, std::milli>(d2 - d1).count();
        last_slot_ = slot;
        executed++;

        if (handler) handler(f, slots_[slot].occ_u8_host, voxel_num_);
        if (det_handler && bevdet_.IsPredDet3D()) det_handler(f, last_boxes_);
    }

    auto t_end = steady_clock::now();
    if (executed > 0) {
        st.total_ms = duration<double, std::milli>(t_end - t_start).count();
        st.avg_frame_ms = st.total_ms / executed;
        st.fps = 1000.0 / st.avg_frame_ms;
        st.avg_decode_ms = sum_dec / executed;
        st.avg_infer_ms = sum_inf / executed;
    }
    return st;
}

PipelineStats DoubleBufferPipeline::RunPipelined(int num_frames,
                                                 const FrameProvider &provider,
                                                 const ResultHandler &handler,
                                                 const PoseProvider &pose_provider,
                                                 const Det3DHandler &det_handler) {
    PipelineStats st;
    if (num_frames <= 0 || !init_status_.ok()) return st;

    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return st;

    for (int s = 0; s < 2; ++s) {
        slots_[s].ready = false;
        slots_[s].frame_idx = -1;
    }

    std::atomic<bool> stop_requested{false};
    auto signal_stop = [&]() {
        stop_requested.store(true);
        for (int s = 0; s < 2; ++s) {
            std::lock_guard<std::mutex> lk(slots_[s].mtx);
            slots_[s].cv.notify_all();
        }
    };

    double sum_dec = 0.0;
    double sum_inf = 0.0;
    int executed = 0;
    auto t_start = steady_clock::now();

    std::thread decode_thread([&]() {
        try {
            if (cudaSetDevice(device_id_) != cudaSuccess) {
                TRT_LOG_ERROR("Pipeline", "Decode thread failed cudaSetDevice(%d)", device_id_);
                signal_stop();
                return;
            }
            for (int f = 0; f < num_frames; ++f) {
                int slot = f & 1;
                {
                    std::unique_lock<std::mutex> lk(slots_[slot].mtx);
                    slots_[slot].cv.wait(lk, [&]() {
                        return !slots_[slot].ready || stop_requested.load();
                    });
                    if (stop_requested.load()) return;
                }

                const auto &jpeg_bufs = provider(f);
                auto d0 = steady_clock::now();
                int dec_rc = DecodeIntoSlot(slot, jpeg_bufs);
                auto d1 = steady_clock::now();
                if (dec_rc != EXIT_SUCCESS) {
                    TRT_LOG_ERROR("Pipeline", "Decode failed at frame %d; stopping pipeline", f);
                    signal_stop();
                    return;
                }
                sum_dec += duration<double, std::milli>(d1 - d0).count();

                {
                    std::lock_guard<std::mutex> lk(slots_[slot].mtx);
                    slots_[slot].frame_idx = f;
                    slots_[slot].ready = true;
                }
                slots_[slot].cv.notify_one();
            }
        } catch (const std::exception& e) {
            TRT_LOG_ERROR("Pipeline", "Decode thread exception: %s", e.what());
            signal_stop();
        } catch (...) {
            TRT_LOG_ERROR("Pipeline", "Decode thread unknown exception");
            signal_stop();
        }
    });

    int pending_slot = -1;
    int pending_frame = -1;
    for (int f = 0; f < num_frames; ++f) {
        int slot = f & 1;
        {
            std::unique_lock<std::mutex> lk(slots_[slot].mtx);
            slots_[slot].cv.wait(lk, [&]() {
                return slots_[slot].ready || stop_requested.load();
            });
            if (!slots_[slot].ready && stop_requested.load()) break;
        }

        TemporalPoseInfo pose = pose_provider ? pose_provider(f) : TemporalPoseInfo{};
        auto i0 = steady_clock::now();

        if (pending_slot != -1 && (bevdet_.IsSparse4D() || (bevdet_.IsPredDet3D() && det_handler))) {
            CHECK_CUDA(cudaEventSynchronize(slots_[pending_slot].infer_done));
            Status dst = bevdet_.DecodeSlotDet3D(last_boxes_);
            if (dst.ok()) {
                if (det_handler) det_handler(pending_frame, last_boxes_);
            } else {
                TRT_LOG_ERROR("Pipeline", "Det3D decode failed at frame %d: %s",
                              pending_frame, dst.ToString().c_str());
                signal_stop();
                break;
            }
        }

        Status lst = bevdet_.LaunchSlotAsync(slot, slots_[slot].infer_done, &pose);
        if (!lst.ok()) {
            TRT_LOG_ERROR("Pipeline", "LaunchSlotAsync failed at frame %d: %s", f, lst.ToString().c_str());
            signal_stop();
            break;
        }

        if (pending_slot != -1) {
            CHECK_CUDA(cudaEventSynchronize(slots_[pending_slot].infer_done));
            auto i1 = steady_clock::now();
            sum_inf += duration<double, std::milli>(i1 - i0).count();
            last_slot_ = pending_slot;
            executed++;

            if (handler) handler(pending_frame, slots_[pending_slot].occ_u8_host, voxel_num_);

            {
                std::lock_guard<std::mutex> lk(slots_[pending_slot].mtx);
                slots_[pending_slot].ready = false;
            }
            slots_[pending_slot].cv.notify_one();
        }
        pending_slot = slot;
        pending_frame = f;
    }

    if (pending_slot != -1) {
        auto i0 = steady_clock::now();
        CHECK_CUDA(cudaEventSynchronize(slots_[pending_slot].infer_done));
        if ((bevdet_.IsSparse4D() || (bevdet_.IsPredDet3D() && det_handler)) && !stop_requested.load()) {
            if (bevdet_.DecodeSlotDet3D(last_boxes_).ok()) {
                if (det_handler) det_handler(pending_frame, last_boxes_);
            }
        }
        auto i1 = steady_clock::now();
        sum_inf += duration<double, std::milli>(i1 - i0).count();
        last_slot_ = pending_slot;
        executed++;

        if (handler) handler(pending_frame, slots_[pending_slot].occ_u8_host, voxel_num_);

        {
            std::lock_guard<std::mutex> lk(slots_[pending_slot].mtx);
            slots_[pending_slot].ready = false;
        }
        slots_[pending_slot].cv.notify_one();
    }

    if (decode_thread.joinable()) {
        decode_thread.join();
    }

    auto t_end = steady_clock::now();
    if (executed > 0) {
        st.total_ms = duration<double, std::milli>(t_end - t_start).count();
        st.avg_frame_ms = st.total_ms / executed;
        st.fps = 1000.0 / st.avg_frame_ms;
        st.avg_decode_ms = sum_dec / executed;
        st.avg_infer_ms = sum_inf / executed;
    }
    return st;
}
