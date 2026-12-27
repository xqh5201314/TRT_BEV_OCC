#include "bevdet.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

using std::chrono::duration;
using std::chrono::steady_clock;
using trt_bev_occ::ScopedCudaDevice;
using trt_bev_occ::TrtUniquePtr;
using trt_bev_occ::detail::ValidateAndNormalizeQuat;

namespace {

struct LayerProfiler : public nvinfer1::IProfiler {
    struct Entry {
        float total_ms = 0.0f;
        int count = 0;
    };
    std::map<std::string, Entry> records;
    std::vector<std::string> order;
    bool enabled = false;

    void reportLayerTime(const char* layerName, float ms) noexcept override {
        if (!enabled || !layerName) return;
        auto it = records.find(layerName);
        if (it == records.end()) {
            order.push_back(layerName);
            records[layerName] = Entry{ms, 1};
        } else {
            it->second.total_ms += ms;
            it->second.count += 1;
        }
    }
};

}  // namespace

void BEVDet::Benchmark(const camsData& cam_data, int warmup, int iters, bool dump_layers) {
    if (!init_status_.ok()) return;
    ScopedCudaDevice dev_guard(device_id_);
    if (!dev_guard.status().ok()) return;

    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr, e4 = nullptr;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventCreate(&e2));
    CHECK_CUDA(cudaEventCreate(&e3));
    CHECK_CUDA(cudaEventCreate(&e4));

    const bool has_occ = pred_occ && !occ_label_u8_dev_.empty() && buffer_map.count("cls_occ_label");
    const int* occ_dev_ptr = has_occ ? trt_buffers_[buffer_map["cls_occ_label"]].as<int>() : nullptr;
    const size_t u8_bytes = occ_voxel_num * sizeof(uint8_t);

    Eigen::Quaternion<float> eq = cam_data.param.ego2global_rot;
    if (!ValidateAndNormalizeQuat(eq, eq)) eq = Eigen::Quaternion<float>::Identity();

    // Prime temporal / stereo / Sparse4D history before timing steady-state iterations
    bool r = false;
    PrepareTemporalInputsLocked(cam_data.param, eq, infer_stream, 0, r);
    if (use_adj || use_stereo || use_sparse4d) {
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        trt_context->enqueueV3(infer_stream);
        SaveTemporalFeaturesLocked(cam_data.param.scene_token, eq, cam_data.param.ego2global_trans, infer_stream);
        if (use_sparse4d) {
            std::vector<Box> warm_boxes;
            DecodeSparse4DOutputs(cam_data.param, infer_stream, warm_boxes);
        }
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
        PrepareTemporalInputsLocked(cam_data.param, eq, infer_stream, 0, r);
        CHECK_CUDA(cudaStreamSynchronize(infer_stream));
    }

    auto run_body = [&]() {
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        trt_context->enqueueV3(infer_stream);
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(),
                                static_cast<int>(occ_voxel_num), infer_stream);
            CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host_.data(), occ_label_u8_dev_.data(),
                                       u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
        }
    };

    for (int i = 0; i < warmup; ++i) run_body();
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    std::vector<float> t_pre(iters), t_trt(iters), t_pack(iters), t_d2h(iters), t_total(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(e0, infer_stream));
        preprocess_ptr->DoPreprocess(cam_data.imgs_dev, trt_buffers_[img_binding_idx].data(), infer_stream);
        CHECK_CUDA(cudaEventRecord(e1, infer_stream));
        trt_context->enqueueV3(infer_stream);
        CHECK_CUDA(cudaEventRecord(e2, infer_stream));
        if (has_occ) {
            pack_int32_to_uint8(occ_dev_ptr, occ_label_u8_dev_.as<uint8_t>(),
                                static_cast<int>(occ_voxel_num), infer_stream);
        }
        CHECK_CUDA(cudaEventRecord(e3, infer_stream));
        if (has_occ) {
            CHECK_CUDA(cudaMemcpyAsync(occ_label_u8_host_.data(), occ_label_u8_dev_.data(),
                                       u8_bytes, cudaMemcpyDeviceToHost, infer_stream));
        }
        CHECK_CUDA(cudaEventRecord(e4, infer_stream));
        CHECK_CUDA(cudaEventSynchronize(e4));

        CHECK_CUDA(cudaEventElapsedTime(&t_pre[i], e0, e1));
        CHECK_CUDA(cudaEventElapsedTime(&t_trt[i], e1, e2));
        CHECK_CUDA(cudaEventElapsedTime(&t_pack[i], e2, e3));
        CHECK_CUDA(cudaEventElapsedTime(&t_d2h[i], e3, e4));
        CHECK_CUDA(cudaEventElapsedTime(&t_total[i], e0, e4));
    }

    cudaGraph_t full_graph = nullptr;
    cudaGraphExec_t full_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(infer_stream, cudaStreamCaptureModeThreadLocal));
    run_body();
    CHECK_CUDA(cudaStreamEndCapture(infer_stream, &full_graph));
    CHECK_CUDA(cudaGraphInstantiate(&full_exec, full_graph, nullptr, nullptr, 0));

    for (int i = 0; i < 10; ++i) CHECK_CUDA(cudaGraphLaunch(full_exec, infer_stream));
    CHECK_CUDA(cudaStreamSynchronize(infer_stream));

    std::vector<float> t_graph(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(e0, infer_stream));
        CHECK_CUDA(cudaGraphLaunch(full_exec, infer_stream));
        CHECK_CUDA(cudaEventRecord(e4, infer_stream));
        CHECK_CUDA(cudaEventSynchronize(e4));
        CHECK_CUDA(cudaEventElapsedTime(&t_graph[i], e0, e4));
    }
    CHECK_CUDA(cudaGraphExecDestroy(full_exec));
    CHECK_CUDA(cudaGraphDestroy(full_graph));

    auto stats = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        double sum = 0.0;
        for (float x : v) sum += x;
        struct S { double mean, minv, p50, p95; };
        return S{sum / v.size(), v.front(), v[v.size() / 2], v[size_t(v.size() * 0.95)]};
    };
    auto s_pre = stats(t_pre), s_trt = stats(t_trt), s_pack = stats(t_pack), s_d2h = stats(t_d2h);
    auto s_tot = stats(t_total), s_grp = stats(t_graph);

    printf("\n================ Benchmark TRT %d.%d (%d warmup, %d iters) ================\n",
           NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, warmup, iters);
    printf("[BENCH] Img Binding Type         : %s (%zu bytes)\n",
           dataTypeToString(trt_engine->getTensorDataType(img_tensor_name_.c_str())).c_str(),
           trt_buffers_[img_binding_idx].size());
    printf("[BENCH] Preprocess (zero-copy)   : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n",
           s_pre.mean, s_pre.minv, s_pre.p50, s_pre.p95);
    printf("[BENCH] TRT Engine (enqueueV3)   : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n",
           s_trt.mean, s_trt.minv, s_trt.p50, s_trt.p95);
    if (has_occ) {
        printf("[BENCH] Postprocess Pack (u8)    : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n",
               s_pack.mean, s_pack.minv, s_pack.p50, s_pack.p95);
        printf("[BENCH] Postprocess D2H (%.2fMB) : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f\n",
               u8_bytes / 1e6, s_d2h.mean, s_d2h.minv, s_d2h.p50, s_d2h.p95);
    }
    if ((use_sparse4d && s4d_.bank) || (pred_det3d && postprocess_ptr)) {
        std::vector<Box> det_boxes;
        auto d0 = steady_clock::now();
        const int det_iters = 20;
        for (int i = 0; i < det_iters; ++i) {
            det_boxes.clear();
            RunDet3DDecodeLocked(cam_data.param, infer_stream, det_boxes);
        }
        auto d1 = steady_clock::now();
        const double avg_ms = duration<double, std::milli>(d1 - d0).count() / det_iters;
        if (use_sparse4d) {
            printf("[BENCH] Postprocess Sparse4D     : mean=%.3f ms (%zu tracked boxes, D2H+Bank+Decode)\n",
                   avg_ms, det_boxes.size());
        } else {
            printf("[BENCH] Postprocess Det3D (CUB)  : mean=%.3f ms (%zu boxes, %s, zero-alloc)\n",
                   avg_ms, det_boxes.size(), det3d_output_fp16 ? "FP16" : "FP32");
        }
    }
    printf("[BENCH] GPU Pipeline (enqueueV3) : mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_tot.mean, s_tot.minv, s_tot.p50, s_tot.p95, 1000.0 / s_tot.mean);
    printf("[BENCH] GPU Pipeline (CUDA Graph): mean=%.3f ms | min=%.3f | p50=%.3f | p95=%.3f (%.1f FPS)\n",
           s_grp.mean, s_grp.minv, s_grp.p50, s_grp.p95, 1000.0 / s_grp.mean);

    if (dump_layers) {
        const int prof_iters = 20;
        LayerProfiler profiler;
        TrtUniquePtr<nvinfer1::IExecutionContext> prof_ctx(trt_engine->createExecutionContext());
        if (prof_ctx) {
            for (size_t i = 0; i < tensor_names_.size(); ++i) {
                const char* tname = tensor_names_[i].c_str();
                if (trt_engine->getTensorIOMode(tname) == nvinfer1::TensorIOMode::kINPUT) {
                    prof_ctx->setInputShape(tname, trt_context->getTensorShape(tname));
                }
                prof_ctx->setTensorAddress(tname, trt_buffers_[i].data());
            }
            prof_ctx->setProfiler(&profiler);
            profiler.enabled = true;
            for (int i = 0; i < prof_iters; ++i) prof_ctx->enqueueV3(infer_stream);
            CHECK_CUDA(cudaStreamSynchronize(infer_stream));
            profiler.enabled = false;
            prof_ctx.reset();
        }

        std::vector<std::pair<float, std::string>> sorted_layers;
        float sum_layers = 0.f, sum_reformat = 0.f, sum_bevpool = 0.f, sum_conv = 0.f, sum_head = 0.f, sum_other = 0.f;
        for (const auto& name : profiler.order) {
            const auto& e = profiler.records[name];
            const float avg = e.total_ms / e.count;
            sum_layers += avg;
            sorted_layers.push_back({avg, name});
            if (name.find("bev_pool") != std::string::npos || name.find("BEVPool") != std::string::npos) sum_bevpool += avg;
            else if (name.find("Reformat") != std::string::npos || name.find("reformat") != std::string::npos) sum_reformat += avg;
            else if (name.find("FusedOccHead") != std::string::npos || name.find("StereoCostVolume") != std::string::npos ||
                     name.find("DeformableAttentionAggr") != std::string::npos ||
                     name.find("ModulatedDeformConv2d") != std::string::npos) sum_head += avg;
            else if (name.find("Conv") != std::string::npos || name.find("conv") != std::string::npos || name.find("Cask") != std::string::npos) sum_conv += avg;
            else sum_other += avg;
        }
        std::sort(sorted_layers.begin(), sorted_layers.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        if (sum_layers > 0.f) {
            printf("\n----------- TRT Layer Profile (avg over %d iters, sum=%.3f ms) -----------\n", prof_iters, sum_layers);
            printf("  Summary: Conv=%.3f (%.1f%%) | BEVPoolV2=%.3f (%.1f%%) | CustomPlugin=%.3f (%.1f%%) | Reformat=%.3f (%.1f%%) | Other=%.3f (%.1f%%)\n",
                   sum_conv, sum_conv / sum_layers * 100.f,
                   sum_bevpool, sum_bevpool / sum_layers * 100.f,
                   sum_head, sum_head / sum_layers * 100.f,
                   sum_reformat, sum_reformat / sum_layers * 100.f,
                   sum_other, sum_other / sum_layers * 100.f);
            printf("  Top 10 Slowest Layers:\n");
            for (size_t i = 0; i < std::min<size_t>(10, sorted_layers.size()); ++i) {
                printf("    %2zu. %6.3f ms (%5.1f%%)  %s\n",
                       i + 1, sorted_layers[i].first, sorted_layers[i].first / sum_layers * 100.f,
                       sorted_layers[i].second.c_str());
            }
        }
        printf("===================================================================\n\n");
    }

    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaEventDestroy(e2));
    CHECK_CUDA(cudaEventDestroy(e3));
    CHECK_CUDA(cudaEventDestroy(e4));
}
