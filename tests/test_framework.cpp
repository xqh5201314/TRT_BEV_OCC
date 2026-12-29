#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include "plugins/alignbev_plugin.h"
#include "plugins/bevpoolv2_plugin.h"
#include "cuda_utils.h"
#include "plugins/dcnv2_plugin.h"
#include "plugins/dfa_plugin.h"
#include "engine_manifest.h"
#include "plugins/gatherbev_plugin.h"
#include "plugins/occhead_plugin.h"
#include "panoptic_postprocess.h"
#include "postprocess.h"
#include "preprocess.h"
#include "sparse4d_instance_bank.h"
#include "status.h"
#include "plugins/stereo_cost_volume_plugin.h"
#include "trt_bev_occ_sdk.h"
#include "visualizer.h"

#ifndef TRT_BEV_OCC_SOURCE_DIR
#define TRT_BEV_OCC_SOURCE_DIR "."
#endif

namespace {

int g_failed = 0;
int g_passed = 0;

#define EXPECT_TRUE(cond, msg)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
            g_failed++;                                                                  \
            return false;                                                                \
        }                                                                                \
    } while (0)

#define EXPECT_NEAR(a, b, tol, msg)                                                      \
    do {                                                                                 \
        double _va = static_cast<double>(a), _vb = static_cast<double>(b);               \
        if (std::fabs(_va - _vb) > (tol)) {                                              \
            std::fprintf(stderr, "  [FAIL] %s:%d: %s (got %.6f, exp %.6f, tol %.6f)\n",  \
                         __FILE__, __LINE__, (msg), _va, _vb, static_cast<double>(tol)); \
            g_failed++;                                                                  \
            return false;                                                                \
        }                                                                                \
    } while (0)

void RunTest(const char* name, bool (*fn)()) {
    std::printf("[RUN ] %s\n", name);
    if (fn()) {
        std::printf("[PASS] %s\n", name);
        g_passed++;
    }
}

bool FileExists(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

std::string SrcPath(const std::string& rel) {
    return std::string(TRT_BEV_OCC_SOURCE_DIR) + "/" + rel;
}

static inline float Clamp255(float v) { return std::max(0.0f, std::min(255.0f, v)); }

// ============================================================================
// 1. Status, Version, EngineManifest & Non-Aborting SDK Error Handling
// ============================================================================
bool TestStatusAndManifest() {
    using namespace trt_bev_occ;

    EXPECT_TRUE(GetSdkVersion() == "2.1.0", "SDK version should be 2.1.0");
    Status ok = Status::Ok();
    EXPECT_TRUE(ok.ok(), "Status::Ok should be ok");

    Status nf = Status::NotFound("missing file");
    EXPECT_TRUE(!nf.ok() && nf.code() == StatusCode::kNotFound, "NotFound status code mismatch");

    StatusOr<int> v_ok(42);
    EXPECT_TRUE(v_ok.ok() && v_ok.value() == 42, "StatusOr value mismatch");

    StatusOr<int> v_err(Status::InvalidArgument("bad arg"));
    EXPECT_TRUE(!v_err.ok() && v_err.status().code() == StatusCode::kInvalidArgument, "StatusOr error mismatch");

    EngineManifest m;
    m.trt_version = NV_TENSORRT_VERSION;
    m.cuda_version = CUDART_VERSION;
    m.sm_arch = EngineManifest::CurrentGpuSmArch(0);
    m.plugin_abi = kPluginAbiVersion;
    m.precision = "FP16";
    m.onnx_file = "path/with \"quotes\"\\and\\slashes.onnx";
    m.config_file = "dummy.yaml";
    m.config_digest = "0123456789abcdef";
    m.tensors.push_back({"img", true, "FP16", "(6, 3, 256, 704)"});

    const std::string mpath = "/tmp/test_trt_bev_occ.engine.manifest.json";
    EXPECT_TRUE(m.Save(mpath).ok(), "EngineManifest::Save failed");
    auto loaded = EngineManifest::Load(mpath);
    EXPECT_TRUE(loaded.ok(), "EngineManifest::Load failed");
    EXPECT_TRUE(loaded.value().trt_version == m.trt_version, "TRT version roundtrip mismatch");
    EXPECT_TRUE(loaded.value().sm_arch == m.sm_arch, "SM arch roundtrip mismatch");
    EXPECT_TRUE(loaded.value().onnx_file == m.onnx_file, "JSON escape/unescape roundtrip mismatch");
    EXPECT_TRUE(loaded.value().ValidateAgainstRuntime(0, "0123456789abcdef").ok(), "Valid manifest + digest should pass");
    EXPECT_TRUE(!loaded.value().ValidateAgainstRuntime(0, "deadbeefcafebabe").ok(), "Config digest mismatch must fail");

    EngineManifest bad_trt = loaded.value();
    bad_trt.trt_version = (NV_TENSORRT_MAJOR < 10) ? 100900 : 8501;
    EXPECT_TRUE(!bad_trt.ValidateAgainstRuntime(0).ok(), "Mismatched TRT version manifest must fail");

    EngineManifest bad_abi = loaded.value();
    bad_abi.plugin_abi = 999;
    EXPECT_TRUE(!bad_abi.ValidateAgainstRuntime(0).ok(), "Plugin ABI mismatch must fail");

    EngineManifest bad_sm = loaded.value();
    bad_sm.sm_arch = 52;
    EXPECT_TRUE(!bad_sm.ValidateAgainstRuntime(0).ok(), "SM arch mismatch must fail");

    // Malformed manifest must fail cleanly (not return defaults!)
    const std::string bad_mpath = "/tmp/test_trt_bev_occ_malformed.manifest.json";
    {
        std::ofstream bad_out(bad_mpath, std::ios::trunc);
        bad_out << "{ \"precision\": \"FP16\" }\n";
    }
    EXPECT_TRUE(!EngineManifest::Load(bad_mpath).ok(), "Malformed manifest missing trt_version must fail");

    // Missing engine returns clean Status error instead of exit()
    EngineConfig bad_cfg;
    bad_cfg.engine_path = "/tmp/definitely_nonexistent_trt_bev_occ_engine_12345.engine";
    bad_cfg.model_config_path = SrcPath("cfgs/bevdet-oh.yaml");
    bad_cfg.manifest_policy = ManifestPolicy::kStrict;
    auto eng_res = PerceptionEngine::Create(bad_cfg);
    EXPECT_TRUE(!eng_res.ok(), "Missing engine must return non-OK Status cleanly");
    return true;
}

// ============================================================================
// 2. PreprocessGPU: All Formats, FP16, src_y_offset, Nearest, NaN LUT, Odd NV12
// ============================================================================
bool TestPreprocessAllFormatsAndEdgeCases() {
    const int n_cams = 2;
    const int src_h = 32;
    const int src_w = 48;
    const int dst_h = 16;
    const int dst_w = 24;
    const float resize = 0.5f;
    const float mean[3] = {123.675f, 116.28f, 103.53f};
    const float stdv[3] = {58.395f, 57.12f, 57.375f};

    std::vector<uint8_t> bgr_inter(static_cast<size_t>(n_cams) * src_h * src_w * 3);
    std::vector<uint8_t> bgr_planar(static_cast<size_t>(n_cams) * 3 * src_h * src_w);
    std::vector<uint8_t> rgb_inter(static_cast<size_t>(n_cams) * src_h * src_w * 3);
    std::vector<uint8_t> rgba_inter(static_cast<size_t>(n_cams) * src_h * src_w * 4);

    const int src_hw = src_h * src_w;
    for (int k = 0; k < n_cams; ++k) {
        for (int y = 0; y < src_h; ++y) {
            for (int x = 0; x < src_w; ++x) {
                uint8_t b = static_cast<uint8_t>((x * 5 + y * 3 + k * 41) % 256);
                uint8_t g = static_cast<uint8_t>((x * 2 + y * 7 + k * 23 + 30) % 256);
                uint8_t r = static_cast<uint8_t>((x * 9 + y * 4 + k * 67 + 15) % 256);
                size_t p_idx = static_cast<size_t>(k) * src_hw + y * src_w + x;
                bgr_inter[p_idx * 3 + 0] = b; bgr_inter[p_idx * 3 + 1] = g; bgr_inter[p_idx * 3 + 2] = r;
                rgb_inter[p_idx * 3 + 0] = r; rgb_inter[p_idx * 3 + 1] = g; rgb_inter[p_idx * 3 + 2] = b;
                rgba_inter[p_idx * 4 + 0] = r; rgba_inter[p_idx * 4 + 1] = g;
                rgba_inter[p_idx * 4 + 2] = b; rgba_inter[p_idx * 4 + 3] = 255;

                size_t pl_base = static_cast<size_t>(k) * 3 * src_hw;
                bgr_planar[pl_base + 0 * src_hw + y * src_w + x] = b;
                bgr_planar[pl_base + 1 * src_hw + y * src_w + x] = g;
                bgr_planar[pl_base + 2 * src_hw + y * src_w + x] = r;
            }
        }
    }

    std::vector<float> ref_out(static_cast<size_t>(n_cams) * 3 * dst_h * dst_w, 0.0f);
    const int dst_hw = dst_h * dst_w;
    for (int k = 0; k < n_cams; ++k) {
        for (int dy = 0; dy < dst_h; ++dy) {
            float fy = std::max(0.0f, std::min(static_cast<float>(src_h - 1), (dy + 0.5f) / resize - 0.5f));
            int y0 = static_cast<int>(std::floor(fy));
            int y1 = std::min(y0 + 1, src_h - 1);
            float wy = fy - y0;
            for (int dx = 0; dx < dst_w; ++dx) {
                float fx = std::max(0.0f, std::min(static_cast<float>(src_w - 1), (dx + 0.5f) / resize - 0.5f));
                int x0 = static_cast<int>(std::floor(fx));
                int x1 = std::min(x0 + 1, src_w - 1);
                float wx = fx - x0;
                auto at = [&](int y, int x, int ch) -> float {
                    return static_cast<float>(bgr_inter[(static_cast<size_t>(k) * src_hw + y * src_w + x) * 3 + ch]);
                };
                for (int ch = 0; ch < 3; ++ch) {
                    float top = at(y0, x0, ch) * (1 - wx) + at(y0, x1, ch) * wx;
                    float bot = at(y1, x0, ch) * (1 - wx) + at(y1, x1, ch) * wx;
                    float val = top * (1 - wy) + bot * wy;
                    ref_out[static_cast<size_t>(k) * 3 * dst_hw + ch * dst_hw + dy * dst_w + dx] = (val - mean[ch]) / stdv[ch];
                }
            }
        }
    }

    PreprocessGPU prep(n_cams, src_h, src_w, dst_h, dst_w, 0 /*FP32*/,
                       mean, stdv, 0.0f, 0.0f, resize, SamplingMode::kBilinear);
    PreprocessGPU prep_fp16(n_cams, src_h, src_w, dst_h, dst_w, 1 /*FP16*/,
                            mean, stdv, 0.0f, 0.0f, resize, SamplingMode::kBilinear);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    trt_bev_occ::CudaDeviceBuffer out_dev, out_fp16_dev;
    EXPECT_TRUE(out_dev.Allocate(ref_out.size() * sizeof(float)).ok(), "alloc out_dev failed");
    EXPECT_TRUE(out_fp16_dev.Allocate(ref_out.size() * sizeof(__half)).ok(), "alloc out_fp16_dev failed");
    std::vector<float> got(ref_out.size());
    std::vector<__half> got_fp16(ref_out.size());

    auto check_against_ref = [&](const char* tag, float tol) -> bool {
        cudaMemcpyAsync(got.data(), out_dev.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref_out[i])));
        }
        if (max_err > tol) {
            std::fprintf(stderr, "  [FAIL] %s max_err=%.6f > %.6f\n", tag, max_err, tol);
            return false;
        }
        return true;
    };

    // 2a. kBGRPlanar FP32 + FP16
    {
        trt_bev_occ::CudaDeviceBuffer in_dev;
        in_dev.Allocate(bgr_planar.size());
        cudaMemcpy(in_dev.get(), bgr_planar.data(), bgr_planar.size(), cudaMemcpyHostToDevice);
        EXPECT_TRUE(prep.DoPreprocess(in_dev.as<uint8_t>(), out_dev.get(), stream, 0).ok(), "DoPreprocess FP32 failed");
        EXPECT_TRUE(check_against_ref("kBGRPlanar FP32", 1e-4f), "kBGRPlanar FP32 mismatch");

        EXPECT_TRUE(prep_fp16.DoPreprocess(in_dev.as<uint8_t>(), out_fp16_dev.get(), stream, 0).ok(), "DoPreprocess FP16 failed");
        cudaMemcpyAsync(got_fp16.data(), out_fp16_dev.get(), got_fp16.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        double max_h_err = 0.0;
        for (size_t i = 0; i < got_fp16.size(); ++i) {
            max_h_err = std::max(max_h_err, std::fabs(static_cast<double>(__half2float(got_fp16[i])) - static_cast<double>(ref_out[i])));
        }
        EXPECT_TRUE(max_h_err < 5e-3, "kBGRPlanar FP16 mismatch");
    }

    // 2b. Interleaved BGR / RGB / RGBA
    auto test_interleaved = [&](PixelFormat fmt, const std::vector<uint8_t>& host_buf, int bpp, const char* tag) -> bool {
        trt_bev_occ::CudaDeviceBuffer in_dev;
        in_dev.Allocate(host_buf.size());
        cudaMemcpy(in_dev.get(), host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice);
        SensorBatchInput batch;
        batch.format = fmt;
        batch.num_cams = n_cams;
        batch.src_h = src_h;
        batch.src_w = src_w;
        size_t cam_bytes = static_cast<size_t>(src_h) * src_w * bpp;
        for (int k = 0; k < n_cams; ++k) {
            batch.plane0[k] = in_dev.as<uint8_t>() + k * cam_bytes;
            batch.pitch0[k] = src_w * bpp;
            batch.valid_mask[k] = 1;
        }
        if (!prep.DoPreprocessSensor(batch, out_dev.get(), stream).ok()) return false;
        return check_against_ref(tag, 1e-4f);
    };
    EXPECT_TRUE(test_interleaved(PixelFormat::kBGRInterleaved, bgr_inter, 3, "kBGRInterleaved"), "BGR interleaved");
    EXPECT_TRUE(test_interleaved(PixelFormat::kRGBInterleaved, rgb_inter, 3, "kRGBInterleaved"), "RGB interleaved");
    EXPECT_TRUE(test_interleaved(PixelFormat::kRGBAInterleaved, rgba_inter, 4, "kRGBAInterleaved"), "RGBA interleaved");

    // 2c. Odd-dimension NV12 (33x49) + Odd-dimension UYVY (33x49) + camera dropout (zero OOB!)
    {
        const int oh = 33, ow = 49;
        const int pitch_y = 64, pitch_uv = 64;
        std::vector<uint8_t> y_plane(static_cast<size_t>(oh) * pitch_y, 160);
        std::vector<uint8_t> uv_plane(static_cast<size_t>(oh / 2) * pitch_uv, 128);
        trt_bev_occ::CudaDeviceBuffer y_dev, uv_dev;
        y_dev.Allocate(y_plane.size());
        uv_dev.Allocate(uv_plane.size());
        cudaMemcpy(y_dev.get(), y_plane.data(), y_plane.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(uv_dev.get(), uv_plane.data(), uv_plane.size(), cudaMemcpyHostToDevice);

        SensorBatchInput batch;
        batch.format = PixelFormat::kNV12;
        batch.num_cams = n_cams;
        batch.src_h = oh;
        batch.src_w = ow;
        batch.plane0[0] = y_dev.as<uint8_t>();
        batch.plane1[0] = uv_dev.as<uint8_t>();
        batch.pitch0[0] = pitch_y;
        batch.pitch1[0] = pitch_uv;
        batch.valid_mask[0] = 1;
        batch.plane0[1] = nullptr;
        batch.valid_mask[1] = 0;

        EXPECT_TRUE(prep.DoPreprocessSensor(batch, out_dev.get(), stream).ok(), "Odd-dim NV12 failed");
        cudaMemcpyAsync(got.data(), out_dev.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        EXPECT_NEAR(got[0], (160.0f - mean[0]) / stdv[0], 1e-4, "Odd NV12 cam0 pixel mismatch");
        EXPECT_NEAR(got[3 * dst_hw], 0.0f, 1e-6, "Dropped cam1 must be 0.0");

        // Odd-dim UYVY
        std::vector<uint8_t> uyvy(static_cast<size_t>(oh) * ow * 2, 128);
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow - 1; x += 2) {
                size_t off = static_cast<size_t>(y) * ow * 2 + x * 2;
                uyvy[off + 0] = 128; uyvy[off + 1] = 200; uyvy[off + 2] = 128; uyvy[off + 3] = 200;
            }
        }
        trt_bev_occ::CudaDeviceBuffer uyvy_dev;
        uyvy_dev.Allocate(uyvy.size());
        cudaMemcpy(uyvy_dev.get(), uyvy.data(), uyvy.size(), cudaMemcpyHostToDevice);
        batch.format = PixelFormat::kUYVY;
        batch.plane0[0] = uyvy_dev.as<uint8_t>();
        batch.plane1[0] = nullptr;
        batch.pitch0[0] = ow * 2;
        EXPECT_TRUE(prep.DoPreprocessSensor(batch, out_dev.get(), stream).ok(), "Odd-dim UYVY failed");
        cudaStreamSynchronize(stream);
        EXPECT_TRUE(cudaGetLastError() == cudaSuccess, "Odd-dim UYVY had CUDA error");
    }

    // 2d. NaN / Inf / OOB entries in undistort_lut_xy MUST zero-fill safely (zero illegal memory access!)
    {
        trt_bev_occ::CudaDeviceBuffer in_dev, lut_dev;
        in_dev.Allocate(bgr_inter.size());
        cudaMemcpy(in_dev.get(), bgr_inter.data(), bgr_inter.size(), cudaMemcpyHostToDevice);

        std::vector<float> lut(static_cast<size_t>(n_cams) * dst_hw * 2, 4.0f);
        lut[0] = std::numeric_limits<float>::quiet_NaN();
        lut[1] = 2.0f;
        lut[2] = std::numeric_limits<float>::infinity();
        lut[3] = -std::numeric_limits<float>::infinity();
        lut[4] = -5.0f;
        lut[5] = 1000.0f;
        lut_dev.Allocate(lut.size() * sizeof(float));
        cudaMemcpy(lut_dev.get(), lut.data(), lut.size() * sizeof(float), cudaMemcpyHostToDevice);

        SensorBatchInput batch;
        batch.format = PixelFormat::kBGRInterleaved;
        batch.num_cams = n_cams;
        batch.src_h = src_h;
        batch.src_w = src_w;
        batch.undistort_lut_xy = lut_dev.as<float>();
        for (int k = 0; k < n_cams; ++k) {
            batch.plane0[k] = in_dev.as<uint8_t>() + static_cast<size_t>(k) * src_hw * 3;
            batch.pitch0[k] = src_w * 3;
            batch.valid_mask[k] = 1;
        }
        EXPECT_TRUE(prep.DoPreprocessSensor(batch, out_dev.get(), stream).ok(), "NaN/Inf LUT failed");
        cudaMemcpyAsync(got.data(), out_dev.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        EXPECT_TRUE(cudaGetLastError() == cudaSuccess, "NaN/Inf LUT triggered CUDA error");
        for (int p = 0; p < 3; ++p) {
            for (int ch = 0; ch < 3; ++ch) {
                EXPECT_NEAR(got[ch * dst_hw + p], 0.0f, 1e-6, "NaN/Inf/OOB LUT pixel must zero-fill");
            }
        }
    }

    // 2e. Validation guards: num_cams > n_img and null plane0 with valid_mask=1 must fail cleanly
    {
        SensorBatchInput bad_batch;
        bad_batch.num_cams = n_cams + 1;
        bad_batch.src_h = src_h;
        bad_batch.src_w = src_w;
        EXPECT_TRUE(!prep.DoPreprocessSensor(bad_batch, out_dev.get(), stream).ok(),
                    "num_cams > n_img must be rejected");

        bad_batch.num_cams = n_cams;
        bad_batch.plane0[0] = nullptr;
        bad_batch.valid_mask[0] = 1;
        EXPECT_TRUE(!prep.DoPreprocessSensor(bad_batch, out_dev.get(), stream).ok(),
                    "null plane0 with valid_mask=1 must be rejected");
    }

    // 2f. Nearest mode OOB clamp + non-zero src_y_offset parity
    {
        PreprocessGPU prep_near(n_cams, src_h, src_w, dst_h, dst_w, 0,
                                mean, stdv, 8.0f, 0.0f, resize, SamplingMode::kNearest);
        const int crop_top = 8;
        const int roi_h = src_h - crop_top;
        std::vector<uint8_t> roi_planar(static_cast<size_t>(n_cams) * 3 * roi_h * src_w);
        for (int k = 0; k < n_cams; ++k) {
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < roi_h; ++y) {
                    std::memcpy(roi_planar.data() + (static_cast<size_t>(k) * 3 + c) * roi_h * src_w + y * src_w,
                                bgr_planar.data() + (static_cast<size_t>(k) * 3 + c) * src_hw + (y + crop_top) * src_w,
                                src_w);
                }
            }
        }
        trt_bev_occ::CudaDeviceBuffer full_dev, roi_dev, out_full, out_roi;
        full_dev.Allocate(bgr_planar.size());
        roi_dev.Allocate(roi_planar.size());
        out_full.Allocate(ref_out.size() * sizeof(float));
        out_roi.Allocate(ref_out.size() * sizeof(float));
        cudaMemcpy(full_dev.get(), bgr_planar.data(), bgr_planar.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(roi_dev.get(), roi_planar.data(), roi_planar.size(), cudaMemcpyHostToDevice);

        EXPECT_TRUE(prep_near.DoPreprocess(full_dev.as<uint8_t>(), out_full.get(), stream, 0).ok(), "nearest full failed");
        EXPECT_TRUE(prep_near.DoPreprocess(roi_dev.as<uint8_t>(), out_roi.get(), stream, crop_top).ok(), "nearest roi failed");
        std::vector<float> f1(ref_out.size()), f2(ref_out.size());
        cudaMemcpyAsync(f1.data(), out_full.get(), f1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(f2.data(), out_roi.get(), f2.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        double max_diff = 0.0;
        for (size_t i = 0; i < f1.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(f1[i]) - static_cast<double>(f2[i])));
        }
        EXPECT_TRUE(max_diff < 1e-5, "Nearest src_y_offset ROI mismatch vs full image");
    }

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 3. Direct Plugin Numerical Parity: TRTBEVPoolV2 (FP32 + FP16x2 + n_intervals=0)
// ============================================================================
bool TestBEVPoolV2PluginParity() {
    using namespace nvinfer1;
    const int N = 2, D = 4, H = 4, W = 4, C = 64;
    const int bev_h = 8, bev_w = 8, bev_z = 1;
    const int total_depth = N * D * H * W;
    const int total_feat = N * H * W * C;
    const int out_vox = bev_z * bev_h * bev_w;

    std::vector<float> depth_f(total_depth), feat_f(total_feat);
    std::vector<__half> depth_h(total_depth), feat_h(total_feat);
    for (int i = 0; i < total_depth; ++i) {
        depth_f[i] = 0.05f + 0.02f * (i % 17);
        depth_h[i] = __float2half(depth_f[i]);
    }
    for (int i = 0; i < total_feat; ++i) {
        feat_f[i] = -0.5f + 0.03f * (i % 37);
        feat_h[i] = __float2half(feat_f[i]);
    }

    // Build 3 intervals mapping into bev cells {3, 17, 50}
    std::vector<int> ranks_bev = {3, 3, 3, 17, 17, 50};
    std::vector<int> ranks_depth = {0, 5, 19, 31, 40, 63};
    std::vector<int> ranks_feat = {0, 1, 3, 7, 10, 15};
    std::vector<int> interval_starts = {0, 3, 5};
    std::vector<int> interval_lengths = {3, 2, 1};

    // CPU float64 reference
    std::vector<double> ref(static_cast<size_t>(out_vox) * C, 0.0);
    for (size_t k = 0; k < interval_starts.size(); ++k) {
        int s = interval_starts[k];
        int len = interval_lengths[k];
        int bev_idx = ranks_bev[s];
        for (int j = s; j < s + len; ++j) {
            double d = depth_f[ranks_depth[j]];
            int f_base = ranks_feat[j] * C;
            for (int c = 0; c < C; ++c) {
                ref[static_cast<size_t>(bev_idx) * C + c] += d * feat_f[f_base + c];
            }
        }
    }

    TRTBEVPoolV2 orig("test_bp2", bev_h, bev_w, bev_z);
    std::vector<uint8_t> ser(orig.getSerializationSize());
    orig.serialize(ser.data());
    TRTBEVPoolV2 plugin("test_bp2_deser", ser.data(), ser.size());

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    trt_bev_occ::CudaDeviceBuffer d_depth_f, d_feat_f, d_out_f, d_depth_h, d_feat_h, d_out_h;
    trt_bev_occ::CudaDeviceBuffer d_rd, d_rf, d_rb, d_is, d_il;
    d_depth_f.Allocate(depth_f.size() * sizeof(float));
    d_feat_f.Allocate(feat_f.size() * sizeof(float));
    d_out_f.Allocate(ref.size() * sizeof(float));
    d_depth_h.Allocate(depth_h.size() * sizeof(__half));
    d_feat_h.Allocate(feat_h.size() * sizeof(__half));
    d_out_h.Allocate(ref.size() * sizeof(__half));
    d_rd.Allocate(ranks_depth.size() * sizeof(int));
    d_rf.Allocate(ranks_feat.size() * sizeof(int));
    d_rb.Allocate(ranks_bev.size() * sizeof(int));
    d_is.Allocate(interval_starts.size() * sizeof(int));
    d_il.Allocate(interval_lengths.size() * sizeof(int));

    cudaMemcpy(d_depth_f.get(), depth_f.data(), d_depth_f.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_feat_f.get(), feat_f.data(), d_feat_f.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_depth_h.get(), depth_h.data(), d_depth_h.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_feat_h.get(), feat_h.data(), d_feat_h.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rd.get(), ranks_depth.data(), d_rd.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rf.get(), ranks_feat.data(), d_rf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rb.get(), ranks_bev.data(), d_rb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_is.get(), interval_starts.data(), d_is.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_il.get(), interval_lengths.data(), d_il.size(), cudaMemcpyHostToDevice);

    PluginTensorDesc in_desc[7]{}, out_desc[1]{};
    in_desc[0].dims = Dims4{N, D, H, W};
    in_desc[1].dims = Dims4{N, H, W, C};
    Dims d_valid{}; d_valid.nbDims = 1; d_valid.d[0] = static_cast<int32_t>(ranks_bev.size());
    Dims d_uniq{};  d_uniq.nbDims = 1;  d_uniq.d[0] = static_cast<int32_t>(interval_starts.size());
    in_desc[2].dims = in_desc[3].dims = in_desc[4].dims = d_valid;
    in_desc[5].dims = in_desc[6].dims = d_uniq;
    out_desc[0].dims = Dims4{1, bev_h, bev_w, C};
    for (int i = 0; i < 7; ++i) in_desc[i].format = TensorFormat::kLINEAR;
    out_desc[0].format = TensorFormat::kLINEAR;
    for (int i = 2; i < 7; ++i) in_desc[i].type = DataType::kINT32;

    // FP32 test
    in_desc[0].type = in_desc[1].type = out_desc[0].type = DataType::kFLOAT;
    const void* ins_f[7] = {d_depth_f.get(), d_feat_f.get(), d_rd.get(), d_rf.get(), d_rb.get(), d_is.get(), d_il.get()};
    void* outs_f[1] = {d_out_f.get()};
    EXPECT_TRUE(plugin.enqueue(in_desc, out_desc, ins_f, outs_f, nullptr, stream) == 0, "BEVPoolV2 FP32 enqueue failed");
    std::vector<float> got_f(ref.size());
    cudaMemcpyAsync(got_f.data(), d_out_f.get(), got_f.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(got_f[i], ref[i], 1e-4, "BEVPoolV2 FP32 parity mismatch");
    }

    // FP16x2 test (C=64)
    in_desc[0].type = in_desc[1].type = out_desc[0].type = DataType::kHALF;
    const void* ins_h[7] = {d_depth_h.get(), d_feat_h.get(), d_rd.get(), d_rf.get(), d_rb.get(), d_is.get(), d_il.get()};
    void* outs_h[1] = {d_out_h.get()};
    EXPECT_TRUE(plugin.enqueue(in_desc, out_desc, ins_h, outs_h, nullptr, stream) == 0, "BEVPoolV2 FP16 enqueue failed");
    std::vector<__half> got_h(ref.size());
    cudaMemcpyAsync(got_h.data(), d_out_h.get(), got_h.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(__half2float(got_h[i]), ref[i], 5e-3, "BEVPoolV2 FP16 parity mismatch");
    }

    // n_intervals == 0 safety test (must zero output without launching 0-block grid)
    in_desc[5].dims = in_desc[6].dims = Dims{1, {0}};
    EXPECT_TRUE(plugin.enqueue(in_desc, out_desc, ins_h, outs_h, nullptr, stream) == 0, "BEVPoolV2 n_intervals=0 failed");
    cudaStreamSynchronize(stream);
    EXPECT_TRUE(cudaGetLastError() == cudaSuccess, "BEVPoolV2 n_intervals=0 CUDA error");

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 4. Direct Plugin Parity: AlignBEV (FP16) & GatherBEV (FP16, curr_first 0/1)
// ============================================================================
bool TestAlignAndGatherBEVPluginsParity() {
    using namespace nvinfer1;
    const int B = 1, ADJ = 2, C = 8, H = 8, W = 8;
    const size_t adj_cnt = static_cast<size_t>(B) * ADJ * C * H * W;
    const size_t cur_cnt = static_cast<size_t>(B) * C * H * W;

    std::vector<__half> adj_in(adj_cnt), cur_in(cur_cnt);
    for (size_t i = 0; i < adj_cnt; ++i) adj_in[i] = __float2half(0.1f * static_cast<float>(i % 29));
    for (size_t i = 0; i < cur_cnt; ++i) cur_in[i] = __float2half(-0.2f * static_cast<float>((i % 19) + 1));

    // Shift adj[0] by (+1.5, +0.5), adj[1] identity
    std::vector<float> trans = {
        1.0f, 0.0f, 1.5f, 0.0f, 1.0f, 0.5f,
        1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
    };

    trt_bev_occ::CudaDeviceBuffer d_adj, d_trans, d_aligned, d_cur, d_flag, d_gather;
    d_adj.Allocate(adj_cnt * sizeof(__half));
    d_trans.Allocate(trans.size() * sizeof(float));
    d_aligned.Allocate(adj_cnt * sizeof(__half));
    d_cur.Allocate(cur_cnt * sizeof(__half));
    d_flag.Allocate(sizeof(int32_t));
    d_gather.Allocate(static_cast<size_t>(B) * (ADJ + 1) * C * H * W * sizeof(__half));
    cudaMemcpy(d_adj.get(), adj_in.data(), d_adj.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_trans.get(), trans.data(), d_trans.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cur.get(), cur_in.data(), d_cur.size(), cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    // 4a. AlignBEV FP16
    AlignBEVPlugin align("test_align");
    PluginTensorDesc a_in[2]{}, a_out[1]{};
    a_in[0].dims = Dims{5, {B, ADJ, C, H, W}}; a_in[0].type = DataType::kHALF; a_in[0].format = TensorFormat::kLINEAR;
    a_in[1].dims = Dims{3, {B, ADJ, 6}};       a_in[1].type = DataType::kFLOAT; a_in[1].format = TensorFormat::kLINEAR;
    a_out[0] = a_in[0];
    const void* a_ins[2] = {d_adj.get(), d_trans.get()};
    void* a_outs[1] = {d_aligned.get()};
    EXPECT_TRUE(align.enqueue(a_in, a_out, a_ins, a_outs, nullptr, stream) == 0, "AlignBEV enqueue failed");

    std::vector<__half> got_aligned(adj_cnt);
    cudaMemcpyAsync(got_aligned.data(), d_aligned.get(), d_aligned.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    // Check adj[0] at (h=2, w=2) -> samples (iy=2.5, ix=3.5) bilinear average of 4 neighbors
    for (int c = 0; c < C; ++c) {
        size_t base = static_cast<size_t>(c) * H * W;
        float v00 = __half2float(adj_in[base + 2 * W + 3]);
        float v01 = __half2float(adj_in[base + 2 * W + 4]);
        float v10 = __half2float(adj_in[base + 3 * W + 3]);
        float v11 = __half2float(adj_in[base + 3 * W + 4]);
        float exp_v = 0.25f * (v00 + v01 + v10 + v11);
        EXPECT_NEAR(__half2float(got_aligned[base + 2 * W + 2]), exp_v, 1e-2, "AlignBEV bilinear warp mismatch");
        // adj[1] identity check
        size_t base1 = static_cast<size_t>(C * H * W) + base;
        EXPECT_NEAR(__half2float(got_aligned[base1 + 3 * W + 5]), __half2float(adj_in[base1 + 3 * W + 5]), 1e-3,
                    "AlignBEV identity mismatch");
    }

    // 4b. GatherBEV FP16: curr_first=1 (flag=1) AND curr_first=0 (flag=1 & flag=0)
    PluginTensorDesc g_in[3]{}, g_out[1]{};
    g_in[0].dims = Dims{5, {B, ADJ, C, H, W}}; g_in[0].type = DataType::kHALF; g_in[0].format = TensorFormat::kLINEAR;
    g_in[1].dims = Dims4{B, C, H, W};          g_in[1].type = DataType::kHALF; g_in[1].format = TensorFormat::kLINEAR;
    g_in[2].dims = Dims{1, {B}};               g_in[2].type = DataType::kINT32; g_in[2].format = TensorFormat::kLINEAR;
    g_out[0].dims = Dims4{B, (ADJ + 1) * C, H, W}; g_out[0].type = DataType::kHALF; g_out[0].format = TensorFormat::kLINEAR;

    const void* g_ins[3] = {d_adj.get(), d_cur.get(), d_flag.get()};
    void* g_outs[1] = {d_gather.get()};
    std::vector<__half> got_g((ADJ + 1) * cur_cnt);

    int32_t fl = 1;
    cudaMemcpy(d_flag.get(), &fl, sizeof(int32_t), cudaMemcpyHostToDevice);
    GatherBEVPlugin g_cf1("g1", 1);
    EXPECT_TRUE(g_cf1.enqueue(g_in, g_out, g_ins, g_outs, nullptr, stream) == 0, "GatherBEV curr_first=1 failed");
    cudaMemcpyAsync(got_g.data(), d_gather.get(), d_gather.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    EXPECT_NEAR(__half2float(got_g[0]), __half2float(cur_in[0]), 1e-4, "GatherBEV cf=1 slot 0 must be curr");
    EXPECT_NEAR(__half2float(got_g[cur_cnt]), __half2float(adj_in[0]), 1e-4, "GatherBEV cf=1 slot 1 must be adj[0]");

    GatherBEVPlugin g_cf0("g0", 0);
    EXPECT_TRUE(g_cf0.enqueue(g_in, g_out, g_ins, g_outs, nullptr, stream) == 0, "GatherBEV curr_first=0 failed");
    cudaMemcpyAsync(got_g.data(), d_gather.get(), d_gather.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    EXPECT_NEAR(__half2float(got_g[0]), __half2float(adj_in[0]), 1e-4, "GatherBEV cf=0 slot 0 must be adj[0]");
    EXPECT_NEAR(__half2float(got_g[ADJ * cur_cnt]), __half2float(cur_in[0]), 1e-4, "GatherBEV cf=0 last slot must be curr");

    fl = 0;
    cudaMemcpy(d_flag.get(), &fl, sizeof(int32_t), cudaMemcpyHostToDevice);
    EXPECT_TRUE(g_cf0.enqueue(g_in, g_out, g_ins, g_outs, nullptr, stream) == 0, "GatherBEV flag=0 failed");
    cudaMemcpyAsync(got_g.data(), d_gather.get(), d_gather.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    EXPECT_NEAR(__half2float(got_g[0]), __half2float(cur_in[0]), 1e-4, "GatherBEV flag=0 must replicate curr");

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 5. Direct Plugin Parity: TRTFusedOccHead (Ampere MMA FP16 + B=2 + FP32)
// ============================================================================
bool TestFusedOccHeadPluginParity() {
    using namespace nvinfer1;
    const int B = 2, in_dim = 256, hidden_dim = 512, num_z = 16, num_cls = 18;
    const int H = 4, W = 4;
    const int out_dim = num_z * num_cls;  // 288

    std::vector<float> x_f(static_cast<size_t>(B) * in_dim * H * W);
    std::vector<float> w0_f(static_cast<size_t>(hidden_dim) * in_dim);
    std::vector<float> b0_f(hidden_dim);
    std::vector<float> w1_f(static_cast<size_t>(out_dim) * hidden_dim);
    std::vector<float> b1_f(out_dim);

    auto pseudo = [](size_t i, float scale) -> float {
        return scale * std::sin(static_cast<float>(i) * 0.37f + 0.11f);
    };
    for (size_t i = 0; i < x_f.size(); ++i) x_f[i] = pseudo(i, 0.25f);
    for (size_t i = 0; i < w0_f.size(); ++i) w0_f[i] = pseudo(i + 17, 0.08f);
    for (size_t i = 0; i < b0_f.size(); ++i) b0_f[i] = pseudo(i + 53, 0.05f);
    for (size_t i = 0; i < w1_f.size(); ++i) w1_f[i] = pseudo(i + 97, 0.08f);
    for (size_t i = 0; i < b1_f.size(); ++i) b1_f[i] = pseudo(i + 131, 0.15f);

    // Plant strong distinct winning classes on b1 so argmax is unambiguous even in FP16
    for (int z = 0; z < num_z; ++z) {
        int win_cls = (z * 3 + 5) % num_cls;
        b1_f[z * num_cls + win_cls] += 4.0f;
    }

    auto to_half = [](const std::vector<float>& v) {
        std::vector<__half> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
        return h;
    };
    auto x_h = to_half(x_f), w0_h = to_half(w0_f), b0_h = to_half(b0_f), w1_h = to_half(w1_f), b1_h = to_half(b1_f);

    // CPU reference (swap_hw = 1 -> output [B, W, H, num_z])
    std::vector<int32_t> ref(static_cast<size_t>(B) * W * H * num_z, 0);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                std::vector<double> hid(hidden_dim, 0.0);
                for (int o = 0; o < hidden_dim; ++o) {
                    double acc = b0_f[o];
                    for (int c = 0; c < in_dim; ++c) {
                        acc += static_cast<double>(x_f[(static_cast<size_t>(b) * in_dim + c) * H * W + h * W + w]) *
                               static_cast<double>(w0_f[static_cast<size_t>(o) * in_dim + c]);
                    }
                    hid[o] = std::log1p(std::exp(acc));  // softplus
                }
                for (int z = 0; z < num_z; ++z) {
                    int best_c = 0;
                    double best_v = -1e30;
                    for (int c = 0; c < num_cls; ++c) {
                        int row = z * num_cls + c;
                        double acc = b1_f[row];
                        for (int k = 0; k < hidden_dim; ++k) {
                            acc += hid[k] * static_cast<double>(w1_f[static_cast<size_t>(row) * hidden_dim + k]);
                        }
                        if (acc > best_v) { best_v = acc; best_c = c; }
                    }
                    ref[((static_cast<size_t>(b) * W + w) * H + h) * num_z + z] = best_c;
                }
            }
        }
    }

    TRTFusedOccHead orig("occ", hidden_dim, num_z, num_cls, in_dim, OCC_ACT_SOFTPLUS, 1);
    std::vector<uint8_t> ser(orig.getSerializationSize());
    orig.serialize(ser.data());
    TRTFusedOccHead plugin("occ_deser", ser.data(), ser.size());

    trt_bev_occ::CudaDeviceBuffer dx_h, dw0_h, db0_h, dw1_h, db1_h, dout;
    dx_h.Allocate(x_h.size() * sizeof(__half));
    dw0_h.Allocate(w0_h.size() * sizeof(__half));
    db0_h.Allocate(b0_h.size() * sizeof(__half));
    dw1_h.Allocate(w1_h.size() * sizeof(__half));
    db1_h.Allocate(b1_h.size() * sizeof(__half));
    dout.Allocate(ref.size() * sizeof(int32_t));
    cudaMemcpy(dx_h.get(), x_h.data(), dx_h.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw0_h.get(), w0_h.data(), dw0_h.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db0_h.get(), b0_h.data(), db0_h.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1_h.get(), w1_h.data(), dw1_h.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db1_h.get(), b1_h.data(), db1_h.size(), cudaMemcpyHostToDevice);

    PluginTensorDesc in_desc[5]{}, out_desc[1]{};
    in_desc[0].dims = Dims4{B, in_dim, H, W};
    in_desc[1].dims = Dims{2, {hidden_dim, in_dim}};
    in_desc[2].dims = Dims{1, {hidden_dim}};
    in_desc[3].dims = Dims{2, {out_dim, hidden_dim}};
    in_desc[4].dims = Dims{1, {out_dim}};
    out_desc[0].dims = Dims4{B, W, H, num_z};
    for (int i = 0; i < 5; ++i) { in_desc[i].type = DataType::kHALF; in_desc[i].format = TensorFormat::kLINEAR; }
    out_desc[0].type = DataType::kINT32; out_desc[0].format = TensorFormat::kLINEAR;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    const void* ins[5] = {dx_h.get(), dw0_h.get(), db0_h.get(), dw1_h.get(), db1_h.get()};
    void* outs[1] = {dout.get()};
    EXPECT_TRUE(plugin.enqueue(in_desc, out_desc, ins, outs, nullptr, stream) == 0, "FusedOccHead FP16 MMA enqueue failed");

    std::vector<int32_t> got(ref.size(), -1);
    cudaMemcpyAsync(got.data(), dout.get(), dout.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);

    int matches = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] == ref[i]) matches++;
    }
    EXPECT_TRUE(matches == static_cast<int>(ref.size()), "FusedOccHead FP16 MMA (B=2) argmax mismatch vs CPU ref");
    return true;
}

// ============================================================================
// 6. Direct Plugin Parity: StereoCostVolume (TRT Workspace + FP16 half2 vs FP32)
// ============================================================================
bool TestStereoCostVolumePluginParity() {
    using namespace nvinfer1;
    const int N = 2, C = 128, H = 8, W = 12, D = 44;
    StereoCostVolumeParams p{1.0f, 45.0f, 1.0f, D, 0, 5.0f, 32, 48};
    StereoCostVolumePlugin plugin("stereo_cv", p);

    PluginTensorDesc in_desc[5]{}, out_desc[1]{};
    in_desc[0].dims = in_desc[1].dims = Dims4{N, C, H, W};
    in_desc[2].dims = Dims4{1, N, 4, 4};
    in_desc[3].dims = Dims{2, {N, 27}};
    in_desc[4].dims = Dims{1, {1}};
    out_desc[0].dims = Dims4{N, D, H, W};
    for (int i = 0; i < 5; ++i) in_desc[i].format = TensorFormat::kLINEAR;
    out_desc[0].format = TensorFormat::kLINEAR;
    in_desc[2].type = in_desc[3].type = DataType::kFLOAT;
    in_desc[4].type = DataType::kINT32;

    // Verify FP16 C=128 requests TRT workspace (eliminated private cudaMalloc!)
    in_desc[0].type = in_desc[1].type = out_desc[0].type = DataType::kHALF;
    size_t ws_bytes = plugin.getWorkspaceSize(in_desc, 5, out_desc, 1);
    EXPECT_TRUE(ws_bytes >= static_cast<size_t>(N) * C * H * W * sizeof(__half) * 2,
                "StereoCostVolume must request TRT workspace for FP16 NHWC scratch");

    std::vector<float> prev_f(static_cast<size_t>(N) * C * H * W);
    std::vector<float> curr_f(static_cast<size_t>(N) * C * H * W);
    std::vector<__half> prev_h(prev_f.size()), curr_h(curr_f.size());
    for (size_t i = 0; i < prev_f.size(); ++i) {
        prev_f[i] = 0.2f * std::sin(static_cast<float>(i) * 0.13f);
        curr_f[i] = 0.2f * std::cos(static_cast<float>(i) * 0.17f);
        prev_h[i] = __float2half(prev_f[i]);
        curr_h[i] = __float2half(curr_f[i]);
    }

    // Valid pinhole cam_params [N, 27] + small translation curr2adj [1, N, 4, 4]
    std::vector<float> cam_params(N * 27, 0.0f);
    std::vector<float> c2a(N * 16, 0.0f);
    for (int n = 0; n < N; ++n) {
        float* cp = cam_params.data() + n * 27;
        cp[0] = 60.0f; cp[1] = 60.0f; cp[2] = 24.0f; cp[3] = 16.0f;
        cp[4] = 1.0f; cp[8] = 1.0f;
        float* m = c2a.data() + n * 16;
        m[0] = 1.0f; m[5] = 1.0f; m[10] = 1.0f; m[15] = 1.0f;
        m[3] = 0.35f;  // 35cm lateral baseline
    }
    int32_t flag = 1;

    trt_bev_occ::CudaDeviceBuffer d_pf, d_cf, d_ph, d_ch, d_cp, d_c2a, d_fl, d_of, d_oh, d_ws;
    d_pf.Allocate(prev_f.size() * sizeof(float));
    d_cf.Allocate(curr_f.size() * sizeof(float));
    d_ph.Allocate(prev_h.size() * sizeof(__half));
    d_ch.Allocate(curr_h.size() * sizeof(__half));
    d_cp.Allocate(cam_params.size() * sizeof(float));
    d_c2a.Allocate(c2a.size() * sizeof(float));
    d_fl.Allocate(sizeof(int32_t));
    d_of.Allocate(static_cast<size_t>(N) * D * H * W * sizeof(float));
    d_oh.Allocate(static_cast<size_t>(N) * D * H * W * sizeof(__half));
    d_ws.Allocate(ws_bytes);

    cudaMemcpy(d_pf.get(), prev_f.data(), d_pf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cf.get(), curr_f.data(), d_cf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ph.get(), prev_h.data(), d_ph.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ch.get(), curr_h.data(), d_ch.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cp.get(), cam_params.data(), d_cp.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_c2a.get(), c2a.data(), d_c2a.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fl.get(), &flag, sizeof(int32_t), cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    // FP16 half2 path using TRT workspace (inputs[2]=curr2adj, inputs[3]=cam_params)
    const void* ins_h[5] = {d_ph.get(), d_ch.get(), d_c2a.get(), d_cp.get(), d_fl.get()};
    void* outs_h[1] = {d_oh.get()};
    EXPECT_TRUE(plugin.enqueue(in_desc, out_desc, ins_h, outs_h, d_ws.get(), stream) == 0,
                "StereoCostVolume FP16 enqueue failed");

    // FP32 generic path reference
    in_desc[0].type = in_desc[1].type = out_desc[0].type = DataType::kFLOAT;
    const void* ins_f[5] = {d_pf.get(), d_cf.get(), d_c2a.get(), d_cp.get(), d_fl.get()};
    void* outs_f[1] = {d_of.get()};
    EXPECT_TRUE(plugin.enqueue(in_desc, out_desc, ins_f, outs_f, nullptr, stream) == 0,
                "StereoCostVolume FP32 enqueue failed");

    std::vector<float> got_f(static_cast<size_t>(N) * D * H * W);
    std::vector<__half> got_h(got_f.size());
    cudaMemcpyAsync(got_f.data(), d_of.get(), d_of.size(), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(got_h.data(), d_oh.get(), d_oh.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    double max_err = 0.0;
    int non_zero = 0;
    for (size_t i = 0; i < got_f.size(); ++i) {
        if (std::fabs(got_f[i]) > 1e-4f) non_zero++;
        max_err = std::max(max_err, std::fabs(static_cast<double>(__half2float(got_h[i])) - static_cast<double>(got_f[i])));
    }
    EXPECT_TRUE(non_zero > 0, "StereoCostVolume produced all zeros on valid inputs");
    EXPECT_TRUE(max_err < 2e-2, "StereoCostVolume FP16 half2 vs FP32 generic parity mismatch");

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 7. pack_int32_to_uint8 + CUB PostprocessGPU (FP32 & FP16) + Collinear NMS
// ============================================================================
bool TestPackAndPostprocessCubAndCollinearNms() {
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    const int n = 1024;
    std::vector<int32_t> src_i32(n);
    for (int i = 0; i < n; ++i) src_i32[i] = i % 18;
    trt_bev_occ::CudaDeviceBuffer d_i32, d_u8;
    d_i32.Allocate(n * sizeof(int32_t));
    d_u8.Allocate(n);
    cudaMemcpyAsync(d_i32.get(), src_i32.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    pack_int32_to_uint8(d_i32.as<int>(), d_u8.as<uint8_t>(), n, stream);
    std::vector<uint8_t> got_u8(n);
    cudaMemcpyAsync(got_u8.data(), d_u8.get(), n, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int i = 0; i < n; ++i) {
        EXPECT_TRUE(got_u8[i] == static_cast<uint8_t>(i % 18), "pack_int32_to_uint8 mismatch");
    }

    const int H = 32, W = 32, map_sz = H * W;
    const float x_start = -16.0f, y_start = -16.0f, x_step = 1.0f, y_step = 1.0f;
    PostprocessGPU post(2, 0.3f, 0.2f, 100, 50, 8, H, W,
                        x_step, y_step, x_start, y_start,
                        {1, 1}, {1.0f, 1.0f}, {0.2f, 0.2f});
    EXPECT_TRUE(post.InitStatus().ok(), "PostprocessGPU init failed");

    auto run_det_case = [&](bool fp16) -> bool {
        auto make_zero = [&](std::vector<float>& reg, std::vector<float>& hei,
                             std::vector<float>& dim, std::vector<float>& rot,
                             std::vector<float>& vel, std::vector<float>& hm) {
            reg.assign(2 * map_sz, 0.0f);
            hei.assign(map_sz, 0.5f);
            dim.assign(3 * map_sz, 0.0f);
            rot.assign(2 * map_sz, 0.0f);
            vel.assign(2 * map_sz, 0.0f);
            hm.assign(map_sz, -10.0f);
        };
        std::vector<float> t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm;
        std::vector<float> t1_reg, t1_hei, t1_dim, t1_rot, t1_vel, t1_hm;
        make_zero(t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm);
        make_zero(t1_reg, t1_hei, t1_dim, t1_rot, t1_vel, t1_hm);

        auto plant = [&](int gx, int gy, float rx, float ry, float z, float l, float w, float h,
                         float yaw, float vx, float vy, float logit,
                         std::vector<float>& reg, std::vector<float>& hei,
                         std::vector<float>& dim, std::vector<float>& rot,
                         std::vector<float>& vel, std::vector<float>& hm) {
            int idx = gy * W + gx;
            reg[0 * map_sz + idx] = rx; reg[1 * map_sz + idx] = ry;
            hei[idx] = z;
            dim[0 * map_sz + idx] = std::log(l);
            dim[1 * map_sz + idx] = std::log(w);
            dim[2 * map_sz + idx] = std::log(h);
            rot[0 * map_sz + idx] = std::sin(yaw);
            rot[1 * map_sz + idx] = std::cos(yaw);
            vel[0 * map_sz + idx] = vx;
            vel[1 * map_sz + idx] = vy;
            hm[idx] = logit;
        };

        // Plant TWO EXACTLY IDENTICAL / COLLINEAR boxes (same world x, y, l, w, yaw=0.0!)
        // Previously collinear intersection caused 0/0 NaN bypassing NMS!
        plant(10, 10, 0.5f, 0.5f, 0.4f, 4.5f, 2.0f, 1.6f, 0.0f, 3.2f, -1.1f, 4.0f,
              t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm);
        plant(11, 10, -0.5f, 0.5f, 0.4f, 4.5f, 2.0f, 1.6f, 0.0f, 3.0f, -1.0f, 2.5f,
              t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm);
        plant(25, 25, 0.0f, 0.0f, 0.1f, 0.8f, 0.7f, 1.7f, -0.8f, 0.0f, 0.0f, 3.0f,
              t1_reg, t1_hei, t1_dim, t1_rot, t1_vel, t1_hm);

        auto upload = [&](std::vector<trt_bev_occ::CudaDeviceBuffer>& bufs,
                          const std::vector<float>* arr[6]) {
            bufs.resize(6);
            for (int i = 0; i < 6; ++i) {
                if (!fp16) {
                    bufs[i].Allocate(arr[i]->size() * sizeof(float));
                    cudaMemcpyAsync(bufs[i].get(), arr[i]->data(), bufs[i].size(), cudaMemcpyHostToDevice, stream);
                } else {
                    std::vector<__half> hv(arr[i]->size());
                    for (size_t j = 0; j < hv.size(); ++j) hv[j] = __float2half((*arr[i])[j]);
                    bufs[i].Allocate(hv.size() * sizeof(__half));
                    cudaMemcpyAsync(bufs[i].get(), hv.data(), bufs[i].size(), cudaMemcpyHostToDevice, stream);
                }
            }
        };
        std::vector<trt_bev_occ::CudaDeviceBuffer> t0_dev, t1_dev;
        const std::vector<float>* a0[6] = {&t0_reg, &t0_hei, &t0_dim, &t0_rot, &t0_vel, &t0_hm};
        const std::vector<float>* a1[6] = {&t1_reg, &t1_hei, &t1_dim, &t1_rot, &t1_vel, &t1_hm};
        upload(t0_dev, a0);
        upload(t1_dev, a1);

        void* head_ptrs[12] = {
            t0_dev[0].get(), t0_dev[1].get(), t0_dev[2].get(), t0_dev[3].get(), t0_dev[4].get(), t0_dev[5].get(),
            t1_dev[0].get(), t1_dev[1].get(), t1_dev[2].get(), t1_dev[3].get(), nullptr,          t1_dev[5].get(),
        };

        std::vector<Box> boxes;
        EXPECT_TRUE(post.DoPostprocess(head_ptrs, boxes, fp16, stream).ok(), "DoPostprocess failed");
        EXPECT_TRUE(boxes.size() == 2, "Collinear identical duplicate MUST be suppressed by NMS");
        EXPECT_NEAR(boxes[0].x, 10.5f * x_step + x_start, 2e-2, "car.x mismatch");
        EXPECT_NEAR(boxes[0].vx, 3.2f, 2e-2, "car.vx mismatch");
        EXPECT_NEAR(boxes[1].vx, 0.0f, 1e-5, "null velocity must decode as 0.0");
        return true;
    };

    EXPECT_TRUE(run_det_case(false), "FP32 CUB Postprocess + Collinear NMS failed");
    EXPECT_TRUE(run_det_case(true),  "FP16 CUB Postprocess + Collinear NMS failed");

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 8. PanopticPostprocessGPU: FP16, C_ctr=10, Non-Zero Offset, Deterministic Top-K
// ============================================================================
bool TestPanopticPostprocessFp16AndDeterministic() {
    const int H = 32, W = 32, Z = 4, C_ctr = 10;
    const size_t n_vox = static_cast<size_t>(W) * H * Z;
    std::vector<uint8_t> sem(n_vox, 17);
    for (int x = 0; x < W; ++x)
        for (int y = 0; y < H; ++y)
            sem[(static_cast<size_t>(x) * H + y) * Z + 0] = 11;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            sem[(static_cast<size_t>(8 + dx) * H + (8 + dy)) * Z + 1] = 4;
            sem[(static_cast<size_t>(24 + dx) * H + (24 + dy)) * Z + 1] = 4;
        }
    }

    // Plant peaks on different channels of C_ctr=10 and non-zero offset pointing toward (8,8)
    std::vector<__half> ctr_h(static_cast<size_t>(C_ctr) * H * W, __float2half(0.0f));
    std::vector<__half> off_h(static_cast<size_t>(2) * H * W, __float2half(0.0f));
    ctr_h[2 * H * W + 8 * W + 8] = __float2half(0.95f);
    ctr_h[7 * H * W + 24 * W + 24] = __float2half(0.85f);
    // Offset at (9, 8) points (-1, 0) toward center (8, 8)
    off_h[0 * H * W + 8 * W + 9] = __float2half(-1.0f);

    trt_bev_occ::CudaDeviceBuffer d_sem, d_ctr, d_off, d_inst;
    d_sem.Allocate(n_vox);
    d_ctr.Allocate(ctr_h.size() * sizeof(__half));
    d_off.Allocate(off_h.size() * sizeof(__half));
    d_inst.Allocate(n_vox * sizeof(int32_t));

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaMemcpyAsync(d_sem.get(), sem.data(), n_vox, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_ctr.get(), ctr_h.data(), d_ctr.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_off.get(), off_h.data(), d_off.size(), cudaMemcpyHostToDevice, stream);

    PanopticPostprocessGPU panoptic(H, W, Z, {4, 7}, 0.2f, 64, 10.0f);
    EXPECT_TRUE(panoptic.InitStatus().ok(), "Panoptic init failed");

    std::vector<int32_t> inst_run1(n_vox, -1), inst_run2(n_vox, -1);
    EXPECT_TRUE(panoptic.Run(d_sem.as<uint8_t>(), d_ctr.get(), true, C_ctr,
                             d_off.get(), true, d_inst.as<int32_t>(), stream).ok(), "Panoptic run 1 failed");
    cudaMemcpyAsync(inst_run1.data(), d_inst.get(), d_inst.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    EXPECT_TRUE(panoptic.GetLastInstanceCount() == 2, "Panoptic should detect exactly 2 instances");

    // Verify deterministic IDs: higher score peak (8,8) MUST ALWAYS get ID 1, (24,24) MUST get ID 2!
    EXPECT_TRUE(inst_run1[(8 * H + 8) * Z + 1] == 1, "Highest-score peak (8,8) must deterministically get ID 1");
    EXPECT_TRUE(inst_run1[(24 * H + 24) * Z + 1] == 2, "Second-highest peak (24,24) must deterministically get ID 2");
    EXPECT_TRUE(inst_run1[(16 * H + 16) * Z + 0] == 0, "Stuff road must have ID 0");

    // Re-run and verify bitwise identical deterministic assignment
    EXPECT_TRUE(panoptic.Run(d_sem.as<uint8_t>(), d_ctr.get(), true, C_ctr,
                             d_off.get(), true, d_inst.as<int32_t>(), stream).ok(), "Panoptic run 2 failed");
    cudaMemcpyAsync(inst_run2.data(), d_inst.get(), d_inst.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    EXPECT_TRUE(inst_run1 == inst_run2, "Panoptic IDs must be 100% deterministic across runs");

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 9. TensorRT 10.9 Active Plugin Registry Check (Dead Legacy Plugins Removed!)
// ============================================================================
bool TestCustomPluginRegistry() {
    auto* registry = getPluginRegistry();
    EXPECT_TRUE(registry != nullptr, "getPluginRegistry() returned nullptr");

    const char* active_plugins[] = {
        "bev_pool_v2",
        "AlignBEV",
        "GatherBEV",
        "TRT_FusedOccHead",
        "StereoCostVolume",
        "DeformableAttentionAggrPlugin",
        "ModulatedDeformConv2dPlugin",
    };
    for (const char* name : active_plugins) {
        auto* creator = registry->getPluginCreator(name, "1", "");
        if (!creator) {
            std::fprintf(stderr, "  [FAIL] Active plugin not registered: %s\n", name);
            return false;
        }
    }
    EXPECT_TRUE(registry->getPluginCreator("BEVPool", "1", "") == nullptr,
                "Dead legacy BEVPool plugin should be removed");
    return true;
}

// ============================================================================
// 10. Pure-C++ Visualizer: 3D Projection + Liang-Barsky + Joint + Offline Cam
// ============================================================================
bool TestPureCppVisualizer() {
    using namespace trt_bev_occ;

    const int cw = 160, ch = 90;
    std::vector<uint8_t> cam_buf(static_cast<size_t>(6) * 3 * cw * ch, 80);
    VisSceneInput det_scene;
    const char* cam_names[6] = {
        "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",  "CAM_BACK",  "CAM_BACK_RIGHT"
    };
    for (int k = 0; k < 6; ++k) {
        VisCameraImage ci;
        ci.name = cam_names[k];
        ci.width = cw; ci.height = ch;
        ci.data = (k == 5) ? nullptr : (cam_buf.data() + static_cast<size_t>(k) * 3 * cw * ch); // cam 5 offline!
        ci.planar_bgr = true;
        ci.has_calib = true;
        // Front-looking camera K and cam2ego (cam +Z = ego +X, cam +X = ego -Y, cam +Y = ego -Z)
        ci.calib.intrin[0] = 120.0f; ci.calib.intrin[2] = 80.0f;
        ci.calib.intrin[4] = 120.0f; ci.calib.intrin[5] = 45.0f;
        ci.calib.intrin[8] = 1.0f;
        ci.calib.sensor2ego_quat[0] = 0.5f; ci.calib.sensor2ego_quat[1] = -0.5f;
        ci.calib.sensor2ego_quat[2] = 0.5f; ci.calib.sensor2ego_quat[3] = -0.5f;
        ci.calib.sensor2ego_trans[0] = 1.5f; ci.calib.sensor2ego_trans[2] = 1.5f;
        det_scene.cameras.push_back(ci);
    }
    // Include a close-range box crossing camera near plane to exercise Liang-Barsky clipper!
    det_scene.pred_boxes.push_back({1.8f, 0.0f, 0.0f, 4.6f, 1.9f, 1.6f, 0.05f, 5.0f, 0.2f, 0.91f, 0});
    det_scene.pred_boxes.push_back({12.0f, -2.5f, 0.0f, 4.6f, 1.9f, 1.6f, 0.05f, 5.0f, 0.2f, 0.89f, 0});
    det_scene.gt_boxes.push_back({12.2f, -2.4f, 0.0f, 4.5f, 1.85f, 1.55f, 0.02f, 4.8f, 0.0f, 1.0f, 0});

    VisualizerOptions opts;
    opts.title = "CTest Pure-C++ Visualizer v2.1";
    opts.infer_ms = 5.42f;
    opts.png_compression_level = 1;

    // Test in-memory RenderPerceptionRgb API
    std::vector<uint8_t> rgb;
    int rw = 0, rh = 0;
    EXPECT_TRUE(RenderPerceptionRgb(det_scene, opts, rgb, rw, rh).ok(), "RenderPerceptionRgb failed");
    EXPECT_TRUE(rw == 1800 && rh == 1020 && rgb.size() == static_cast<size_t>(rw) * rh * 3,
                "Det3D RGB buffer dimensions mismatch");

    // Joint Det3D + OCC layout test
    const int ox = 64, oy = 64, oz = 8;
    std::vector<uint8_t> occ(static_cast<size_t>(ox) * oy * oz, 17);
    for (int x = 0; x < ox; ++x)
        for (int y = 0; y < oy; ++y)
            occ[(static_cast<size_t>(x) * oy + y) * oz + 0] = 11;
    VisSceneInput joint_scene = det_scene;
    joint_scene.occ_labels = occ.data();
    joint_scene.occ_w = ox; joint_scene.occ_h = oy; joint_scene.occ_z = oz;
    const std::string joint_png = "/tmp/test_trt_bev_occ_joint.png";
    EXPECT_TRUE(RenderPerceptionPng(joint_scene, opts, joint_png).ok(), "RenderPerceptionPng(Joint) failed");

    std::ifstream in(joint_png, std::ios::binary | std::ios::ate);
    EXPECT_TRUE(in.is_open() && in.tellg() > 1024, "Joint PNG missing or too small");
    in.seekg(0, std::ios::beg);
    uint8_t magic[8] = {0};
    in.read(reinterpret_cast<char*>(magic), 8);
    static const uint8_t kPng[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    EXPECT_TRUE(std::memcmp(magic, kPng, 8) == 0, "Joint PNG header magic mismatch");
    return true;
}

// ============================================================================
// 11. Live PerceptionEngine SDK Integration + InferDevice + Multi-Thread Stress
// ============================================================================
bool TestLivePerceptionEngineSdk() {
    using namespace trt_bev_occ;
#if NV_TENSORRT_MAJOR < 10
    const std::string engine_path = SrcPath("engine_trt8/bevdet_r50_fp16.engine");
#else
    const std::string engine_path = SrcPath("engine/bevdet_r50_fp16.engine");
#endif
    const std::string cfg_path = SrcPath("cfgs/bevdet-oh.yaml");
    if (!FileExists(engine_path) || !FileExists(cfg_path)) {
        std::printf("  [SKIP] %s not present\n", engine_path.c_str());
        return true;
    }

    // Load model YAML into memory to verify zero-filesystem model_config_yaml!
    std::ifstream cfg_in(cfg_path);
    std::stringstream ss;
    ss << cfg_in.rdbuf();
    std::string yaml_str = ss.str();

    EngineConfig cfg;
    cfg.engine_path = engine_path;
    cfg.model_config_yaml = yaml_str;
    cfg.manifest_policy = ManifestPolicy::kStrict;
    cfg.enable_cuda_graph = true;
    cfg.min_valid_cams = 4;
    // Intentionally leave cfg.initial_calibs empty to test deferred UpdateCalibration()!

    auto eng_or = PerceptionEngine::Create(cfg);
    EXPECT_TRUE(eng_or.ok(), ("PerceptionEngine::Create failed: " + eng_or.status().ToString()).c_str());
    auto engine = eng_or.take();
    EXPECT_TRUE(engine->HasDet3D() && engine->NumCams() == 6, "Engine capabilities mismatch");

    // Build synthetic NV12 GPU inputs [6 cameras, 900x1600]
    const int src_h = 900, src_w = 1600;
    CudaDeviceBuffer y_dev, uv_dev;
    EXPECT_TRUE(y_dev.Allocate(static_cast<size_t>(src_h) * src_w, true).ok(), "alloc NV12 Y failed");
    EXPECT_TRUE(uv_dev.Allocate(static_cast<size_t>(src_h / 2) * src_w, true).ok(), "alloc NV12 UV failed");

    FrameInput fin;
    fin.format = SdkPixelFormat::kNV12;
    fin.num_cams = 6;
    fin.src_h = src_h;
    fin.src_w = src_w;
    fin.scene_token = "ctest_sdk";
    fin.timestamp_us = 1000000ULL;
    for (int k = 0; k < 6; ++k) {
        fin.plane0[k] = y_dev.as<uint8_t>();
        fin.plane1[k] = uv_dev.as<uint8_t>();
        fin.pitch0[k] = src_w;
        fin.pitch1[k] = src_w;
        fin.valid_mask[k] = 1;
        fin.cam_timestamps_us[k] = 1000000ULL + k * 500ULL;
    }

    // Infer BEFORE calibration MUST return kNotInitialized!
    PerceptionOutput out0;
    Status pre_cal_st = engine->Infer(fin, out0);
    EXPECT_TRUE(!pre_cal_st.ok() && pre_cal_st.code() == StatusCode::kNotInitialized,
                "Infer before UpdateCalibration must return kNotInitialized");

    // Supply realistic 6-camera ring calibrations via UpdateCalibration()
    std::vector<CameraCalib> calibs(6);
    for (int k = 0; k < 6; ++k) {
        calibs[k].intrin[0] = 1266.4f; calibs[k].intrin[2] = 816.3f;
        calibs[k].intrin[4] = 1266.4f; calibs[k].intrin[5] = 491.5f;
        calibs[k].intrin[8] = 1.0f;
        float yaw = static_cast<float>(k) * 1.04719755f;
        // Compose yaw around Z with standard camera-to-ego base rotation
        float cy = std::cos(yaw * 0.5f), sy = std::sin(yaw * 0.5f);
        // q_base = (0.5, -0.5, 0.5, -0.5) maps cam(+Z)->ego(+X), cam(+X)->ego(-Y), cam(+Y)->ego(-Z)
        float bw = 0.5f, bx = -0.5f, by = 0.5f, bz = -0.5f;
        calibs[k].sensor2ego_quat[0] = cy * bw - sy * bz;
        calibs[k].sensor2ego_quat[1] = cy * bx - sy * by;
        calibs[k].sensor2ego_quat[2] = cy * by + sy * bx;
        calibs[k].sensor2ego_quat[3] = cy * bz + sy * bw;
        calibs[k].sensor2ego_trans[0] = 1.0f * std::cos(yaw);
        calibs[k].sensor2ego_trans[1] = 1.0f * std::sin(yaw);
        calibs[k].sensor2ego_trans[2] = 1.5f;
    }
    Status upd_st = engine->UpdateCalibration(calibs);
    EXPECT_TRUE(upd_st.ok(), ("UpdateCalibration failed: " + upd_st.ToString()).c_str());

    // First Infer (warmup + graph capture) and second Infer (graph launch!)
    PerceptionOutput out1, out2;
    EXPECT_TRUE(engine->Infer(fin, out1).ok(), "SDK Infer #1 failed");
    EXPECT_TRUE(engine->Infer(fin, out2).ok(), "SDK Infer #2 failed");
    EXPECT_TRUE(out2.metrics.preprocess_ms > 0.0f && out2.metrics.trt_ms > 0.0f && out2.metrics.postprocess_ms >= 0.0f,
                "CUDA event GPU timings must be > 0");
    EXPECT_TRUE(out2.metrics.cuda_graph_used, "Second Infer should execute captured CUDA Graph");
    EXPECT_TRUE(out2.metrics.max_cam_skew_us == 2500ULL, "max_cam_skew_us mismatch");

    // min_valid_cams safety guard check
    FrameInput bad_fin = fin;
    bad_fin.valid_mask[0] = bad_fin.valid_mask[1] = bad_fin.valid_mask[2] = 0; // only 3 valid < 4
    EXPECT_TRUE(!engine->Infer(bad_fin, out2).ok(), "min_valid_cams safety guard must reject frame");

    // InferDevice zero-copy GPU output on custom stream
    cudaStream_t user_stream = nullptr;
    cudaStreamCreate(&user_stream);
    DeviceOutputView dview;
    EXPECT_TRUE(engine->InferDevice(fin, dview, user_stream).ok(), "InferDevice on custom stream failed");
    cudaStreamSynchronize(user_stream);
    cudaStreamDestroy(user_stream);

    // 2-thread concurrent Infer stress test
    std::atomic<int> thread_errs{0};
    auto worker = [&]() {
        for (int i = 0; i < 4; ++i) {
            PerceptionOutput local_out;
            if (!engine->Infer(fin, local_out).ok()) {
                thread_errs.fetch_add(1);
            }
        }
    };
    std::thread t1(worker), t2(worker);
    t1.join();
    t2.join();
    EXPECT_TRUE(thread_errs.load() == 0, "Concurrent 2-thread Infer failed");

    RuntimeHealthStats health = engine->GetHealthStats();
    EXPECT_TRUE(health.frames_completed == 11, "frames_completed counter mismatch (2 + 1 + 8 = 11)");
    EXPECT_TRUE(health.frames_failed == 2, "frames_failed counter mismatch (1 pre-calib + 1 min_cams = 2)");
    EXPECT_TRUE(health.gpu_mem_total_bytes > 0 && health.cuda_graph_active, "Health stats GPU/graph flags mismatch");
    return true;
}

// ============================================================================
// 12. PreprocessGPU to_rgb=true Parity (Sparse4D RGB Channel Swap, FP32 & FP16)
// ============================================================================
bool TestPreprocessToRgbParity() {
    const int N = 2, sh = 8, sw = 8, dh = 8, dw = 8;
    const float mean[3] = {123.675f, 116.28f, 103.53f};
    const float stdv[3] = {58.395f, 57.12f, 57.375f};

    // Constant BGR planar image: B=10, G=120, R=230
    const size_t plane = static_cast<size_t>(sh) * sw;
    std::vector<uint8_t> bgr_planar(static_cast<size_t>(N) * 3 * plane);
    for (int k = 0; k < N; ++k) {
        size_t base = static_cast<size_t>(k) * 3 * plane;
        std::fill(bgr_planar.begin() + base + 0 * plane, bgr_planar.begin() + base + 1 * plane, 10);   // B
        std::fill(bgr_planar.begin() + base + 1 * plane, bgr_planar.begin() + base + 2 * plane, 120);  // G
        std::fill(bgr_planar.begin() + base + 2 * plane, bgr_planar.begin() + base + 3 * plane, 230);  // R
    }

    trt_bev_occ::CudaDeviceBuffer d_in, d_out_f, d_out_h;
    d_in.Allocate(bgr_planar.size());
    d_out_f.Allocate(static_cast<size_t>(N) * 3 * dh * dw * sizeof(float));
    d_out_h.Allocate(static_cast<size_t>(N) * 3 * dh * dw * sizeof(__half));
    cudaMemcpy(d_in.get(), bgr_planar.data(), bgr_planar.size(), cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    PreprocessGPU pre_rgb_f(N, sh, sw, dh, dw, static_cast<int>(nvinfer1::DataType::kFLOAT),
                            mean, stdv, 0.0f, 0.0f, 1.0f, SamplingMode::kBilinear, true);
    EXPECT_TRUE(pre_rgb_f.DoPreprocess(d_in.as<uchar>(), d_out_f.get(), stream).ok(),
                "PreprocessGPU(to_rgb=true, FP32) failed");

    PreprocessGPU pre_rgb_h(N, sh, sw, dh, dw, static_cast<int>(nvinfer1::DataType::kHALF),
                            mean, stdv, 0.0f, 0.0f, 1.0f, SamplingMode::kBilinear, true);
    SensorBatchInput sb;
    sb.format = PixelFormat::kBGRPlanar;
    sb.num_cams = N;
    sb.src_h = sh; sb.src_w = sw;
    sb.plane0[0] = d_in.as<uint8_t>();
    EXPECT_TRUE(pre_rgb_h.DoPreprocessSensor(sb, d_out_h.get(), stream).ok(),
                "PreprocessGPU::DoPreprocessSensor(to_rgb=true, FP16) failed");

    std::vector<float> got_f(static_cast<size_t>(N) * 3 * dh * dw);
    std::vector<__half> got_h(got_f.size());
    cudaMemcpyAsync(got_f.data(), d_out_f.get(), d_out_f.size(), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(got_h.data(), d_out_h.get(), d_out_h.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);

    // Expected RGB channels: c0=(R=230 - mean0)/std0, c1=(G=120 - mean1)/std1, c2=(B=10 - mean2)/std2
    const float exp_c[3] = {
        (230.0f - mean[0]) / stdv[0],
        (120.0f - mean[1]) / stdv[1],
        (10.0f  - mean[2]) / stdv[2],
    };
    const size_t dplane = static_cast<size_t>(dh) * dw;
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 3; ++c) {
            size_t idx = static_cast<size_t>(k) * 3 * dplane + c * dplane + (dh / 2) * dw + (dw / 2);
            EXPECT_NEAR(got_f[idx], exp_c[c], 1e-4, "PreprocessGPU to_rgb FP32 mismatch");
            EXPECT_NEAR(__half2float(got_h[idx]), exp_c[c], 5e-3, "PreprocessGPU to_rgb FP16 mismatch");
        }
    }
    return true;
}

// ============================================================================
// 13. Direct Plugin Parity: DeformableAttentionAggrPlugin (FP32 & FP16 vs CPU f64)
// ============================================================================
bool TestDfaPluginParityFp32AndFp16() {
    using namespace nvinfer1;
    const int B = 2, Cams = 3, Lvls = 2, Q = 17, Pts = 5, Groups = 4, C = 64;
    const int sp_h[2] = {6, 3};
    const int sp_w[2] = {8, 4};

    std::vector<int32_t> spatial_shapes(Cams * Lvls * 2);
    std::vector<int32_t> scale_start(Cams * Lvls);
    int32_t cur_start = 0;
    for (int cam = 0; cam < Cams; ++cam) {
        for (int lvl = 0; lvl < Lvls; ++lvl) {
            spatial_shapes[(cam * Lvls + lvl) * 2 + 0] = sp_h[lvl];
            spatial_shapes[(cam * Lvls + lvl) * 2 + 1] = sp_w[lvl];
            scale_start[cam * Lvls + lvl] = cur_start;
            cur_start += sp_h[lvl] * sp_w[lvl];
        }
    }
    const int num_feat = cur_start;

    std::vector<float> value_f(static_cast<size_t>(B) * num_feat * C);
    for (size_t i = 0; i < value_f.size(); ++i) {
        value_f[i] = 0.5f * std::sin(static_cast<float>(i) * 0.07f + 0.3f);
    }

    std::vector<float> loc_f(static_cast<size_t>(B) * Q * Pts * Cams * 2);
    for (size_t i = 0; i < loc_f.size() / 2; ++i) {
        // Mix in-bounds, boundary, OOB (<=0, >=1), and NaN!
        if (i % 11 == 0) {
            loc_f[i * 2 + 0] = -0.25f;
            loc_f[i * 2 + 1] = 0.5f;
        } else if (i % 13 == 0) {
            loc_f[i * 2 + 0] = 1.0f;
            loc_f[i * 2 + 1] = 0.4f;
        } else if (i % 17 == 0) {
            loc_f[i * 2 + 0] = std::numeric_limits<float>::quiet_NaN();
            loc_f[i * 2 + 1] = 0.3f;
        } else {
            loc_f[i * 2 + 0] = 0.05f + 0.90f * std::fmod(static_cast<float>(i) * 0.314159f, 1.0f);
            loc_f[i * 2 + 1] = 0.05f + 0.90f * std::fmod(static_cast<float>(i) * 0.271828f, 1.0f);
        }
    }

    std::vector<float> wt_f(static_cast<size_t>(B) * Q * Pts * Cams * Lvls * Groups);
    for (size_t i = 0; i < wt_f.size(); ++i) {
        wt_f[i] = 0.1f + 0.2f * std::cos(static_cast<float>(i) * 0.11f);
    }

    // Exact CPU float64 reference matching SparseEnd2End deformable_aggregation_cuda.cu
    std::vector<double> ref(static_cast<size_t>(B) * Q * C, 0.0);
    const int gdim = C / Groups;
    for (int b = 0; b < B; ++b) {
        for (int q = 0; q < Q; ++q) {
            int af = b * Q + q;
            for (int p = 0; p < Pts; ++p) {
                for (int cam = 0; cam < Cams; ++cam) {
                    size_t lo = ((static_cast<size_t>(af) * Pts + p) * Cams + cam) * 2;
                    double lw_n = loc_f[lo + 0], lh_n = loc_f[lo + 1];
                    if (!(lw_n > 0.0 && lw_n < 1.0 && lh_n > 0.0 && lh_n < 1.0)) continue;
                    for (int lvl = 0; lvl < Lvls; ++lvl) {
                        int cs = cam * Lvls + lvl;
                        int h = spatial_shapes[cs * 2 + 0];
                        int w = spatial_shapes[cs * 2 + 1];
                        int st = scale_start[cs];
                        double h_im = lh_n * h - 0.5;
                        double w_im = lw_n * w - 0.5;
                        int hl = static_cast<int>(std::floor(h_im));
                        int wl = static_cast<int>(std::floor(w_im));
                        int hh_i = hl + 1, wh_i = wl + 1;
                        double lh = h_im - hl, lw = w_im - wl;
                        double w1 = (1.0 - lh) * (1.0 - lw), w2 = (1.0 - lh) * lw;
                        double w3 = lh * (1.0 - lw), w4 = lh * lw;
                        for (int ch = 0; ch < C; ++ch) {
                            auto fetch = [&](int yy, int xx) -> double {
                                if (yy < 0 || yy >= h || xx < 0 || xx >= w) return 0.0;
                                size_t idx = (static_cast<size_t>(b * num_feat + st + yy * w + xx)) * C + ch;
                                return static_cast<double>(value_f[idx]);
                            };
                            double val = w1 * fetch(hl, wl) + w2 * fetch(hl, wh_i) +
                                         w3 * fetch(hh_i, wl) + w4 * fetch(hh_i, wh_i);
                            int g = ch / gdim;
                            size_t wo = ((((static_cast<size_t>(af) * Pts + p) * Cams + cam) * Lvls + lvl) * Groups + g);
                            ref[static_cast<size_t>(af) * C + ch] += val * static_cast<double>(wt_f[wo]);
                        }
                    }
                }
            }
        }
    }

    // Instantiate via TRT Plugin Registry (verifies creator registration & plugin name/version!)
    auto* creator = getPluginRegistry()->getPluginCreator("DeformableAttentionAggrPlugin", "1", "");
    EXPECT_TRUE(creator != nullptr, "DeformableAttentionAggrPlugin creator not registered");
    PluginFieldCollection empty_fc{0, nullptr};
    IPluginV2* raw_plugin = creator->createPlugin("test_dfa", &empty_fc);
    EXPECT_TRUE(raw_plugin != nullptr, "createPlugin returned nullptr");
    auto* plugin = static_cast<IPluginV2DynamicExt*>(raw_plugin);

    std::vector<__half> value_h(value_f.size()), loc_h(loc_f.size()), wt_h(wt_f.size());
    for (size_t i = 0; i < value_f.size(); ++i) value_h[i] = __float2half(value_f[i]);
    for (size_t i = 0; i < loc_f.size(); ++i) loc_h[i] = std::isnan(loc_f[i]) ? __float2half(loc_f[i]) : __float2half(loc_f[i]);
    for (size_t i = 0; i < wt_f.size(); ++i) wt_h[i] = __float2half(wt_f[i]);

    trt_bev_occ::CudaDeviceBuffer d_vf, d_vh, d_sp, d_st, d_lf, d_lh, d_wf, d_wh, d_of, d_oh;
    d_vf.Allocate(value_f.size() * sizeof(float));
    d_vh.Allocate(value_h.size() * sizeof(__half));
    d_sp.Allocate(spatial_shapes.size() * sizeof(int32_t));
    d_st.Allocate(scale_start.size() * sizeof(int32_t));
    d_lf.Allocate(loc_f.size() * sizeof(float));
    d_lh.Allocate(loc_h.size() * sizeof(__half));
    d_wf.Allocate(wt_f.size() * sizeof(float));
    d_wh.Allocate(wt_h.size() * sizeof(__half));
    d_of.Allocate(ref.size() * sizeof(float));
    d_oh.Allocate(ref.size() * sizeof(__half));

    // Pre-poison outputs with 0x7F (non-zero garbage!) to prove atomic-free kernel needs ZERO cudaMemset!
    cudaMemset(d_of.get(), 0x7F, d_of.size());
    cudaMemset(d_oh.get(), 0x7F, d_oh.size());

    cudaMemcpy(d_vf.get(), value_f.data(), d_vf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vh.get(), value_h.data(), d_vh.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp.get(), spatial_shapes.data(), d_sp.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st.get(), scale_start.data(), d_st.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lf.get(), loc_f.data(), d_lf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lh.get(), loc_h.data(), d_lh.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wf.get(), wt_f.data(), d_wf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wh.get(), wt_h.data(), d_wh.size(), cudaMemcpyHostToDevice);

    PluginTensorDesc in_desc[5]{}, out_desc[1]{};
    in_desc[0].dims = Dims{3, {B, num_feat, C}};
    in_desc[1].dims = Dims{3, {Cams, Lvls, 2}};
    in_desc[2].dims = Dims{2, {Cams, Lvls}};
    in_desc[3].dims = Dims{5, {B, Q, Pts, Cams, 2}};
    in_desc[4].dims = Dims{6, {B, Q, Pts, Cams, Lvls, Groups}};
    out_desc[0].dims = Dims{3, {B, Q, C}};
    for (int i = 0; i < 5; ++i) in_desc[i].format = TensorFormat::kLINEAR;
    out_desc[0].format = TensorFormat::kLINEAR;
    in_desc[1].type = in_desc[2].type = DataType::kINT32;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    // FP32 enqueue
    in_desc[0].type = in_desc[3].type = in_desc[4].type = out_desc[0].type = DataType::kFLOAT;
    const void* ins_f[5] = {d_vf.get(), d_sp.get(), d_st.get(), d_lf.get(), d_wf.get()};
    void* outs_f[1] = {d_of.get()};
    EXPECT_TRUE(plugin->enqueue(in_desc, out_desc, ins_f, outs_f, nullptr, stream) == 0, "DFA FP32 enqueue failed");

    // FP16 enqueue (upstream SparseEnd2End crashed/corrupted here!)
    in_desc[0].type = in_desc[3].type = in_desc[4].type = out_desc[0].type = DataType::kHALF;
    const void* ins_h[5] = {d_vh.get(), d_sp.get(), d_st.get(), d_lh.get(), d_wh.get()};
    void* outs_h[1] = {d_oh.get()};
    EXPECT_TRUE(plugin->enqueue(in_desc, out_desc, ins_h, outs_h, nullptr, stream) == 0, "DFA FP16 enqueue failed");

    std::vector<float> got_f(ref.size());
    std::vector<__half> got_h(ref.size());
    cudaMemcpyAsync(got_f.data(), d_of.get(), d_of.size(), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(got_h.data(), d_oh.get(), d_oh.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    plugin->destroy();

    double max_err_f = 0.0, max_err_h = 0.0;
    int non_zero = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_TRUE(std::isfinite(got_f[i]) && std::isfinite(__half2float(got_h[i])), "DFA produced non-finite output");
        if (std::fabs(ref[i]) > 1e-3) non_zero++;
        max_err_f = std::max(max_err_f, std::fabs(static_cast<double>(got_f[i]) - ref[i]));
        max_err_h = std::max(max_err_h, std::fabs(static_cast<double>(__half2float(got_h[i])) - ref[i]));
    }
    EXPECT_TRUE(non_zero > 0, "DFA reference output all zeros");
    EXPECT_TRUE(max_err_f < 1e-5, "DFA FP32 parity mismatch vs CPU float64 ref");
    EXPECT_TRUE(max_err_h < 2e-2, "DFA FP16 parity mismatch vs CPU float64 ref");
    return true;
}

// ============================================================================
// 14. SparseInstanceBank + SparseBox3DDecoder (v2 & v3, Ego Motion, Track ID)
// ============================================================================
bool TestSparseInstanceBankAndTracking() {
    using namespace trt_bev_occ;
    Sparse4DConfig cfg;
    cfg.num_anchor = 8;
    cfg.num_temp_instances = 4;
    cfg.embed_dims = 8;
    cfg.anchor_dims = 11;
    cfg.num_classes = 10;
    cfg.max_output_boxes = 6;
    cfg.confidence_decay = 0.6f;
    cfg.max_time_interval = 2.0f;
    cfg.default_time_interval = 0.5f;
    cfg.enable_tracking = true;
    cfg.legacy_yaw_projection = true;
    cfg.convert_lidar_to_ego = true;

    SparseInstanceBank bank(cfg);
    EXPECT_TRUE(!bank.IsWarm(), "Fresh bank should not be warm");

    // LiDAR -> Ego: +90 deg around Z (x_ego = -y_l, y_ego = x_l) + translate (0, 0, 1.8)
    Eigen::Quaternion<float> l2e_rot(Eigen::AngleAxisf(static_cast<float>(M_PI * 0.5), Eigen::Vector3f::UnitZ()));
    Eigen::Translation3f l2e_trans(0.0f, 0.0f, 1.8f);

    // Frame 0: mask must be 0
    Eigen::Matrix4d l2g0 = Eigen::Matrix4d::Identity();
    auto tin0 = bank.PrepareFrame("scene_A", 100.0, l2g0);
    EXPECT_TRUE(tin0.mask == 0 && !tin0.was_reset, "Frame 0 must have mask=0");
    EXPECT_NEAR(tin0.time_interval, 0.5f, 1e-6, "Frame 0 default dt");

    std::vector<float> feat(cfg.num_anchor * cfg.embed_dims, 0.0f);
    std::vector<float> anch(cfg.num_anchor * cfg.anchor_dims, 0.0f);
    std::vector<float> cls(cfg.num_anchor * cfg.num_classes, -5.0f);
    std::vector<float> qual(cfg.num_anchor * 2, 0.0f);  // sigmoid(0) = 0.5

    // Plant query 2 (high confidence car moving +4 m/s in LiDAR X) & query 5 (pedestrian)
    auto set_anchor = [&](int q, float x, float y, float z, float l, float w, float h,
                          float yaw, float vx, float vy, int c, float logit, float cns_logit) {
        float* a = anch.data() + q * 11;
        a[0] = x; a[1] = y; a[2] = z;
        a[3] = std::log(l); a[4] = std::log(w); a[5] = std::log(h);
        a[6] = std::sin(yaw); a[7] = std::cos(yaw);
        a[8] = vx; a[9] = vy; a[10] = 0.0f;
        cls[q * 10 + c] = logit;
        qual[q * 2 + 0] = cns_logit;
        feat[q * 8 + 0] = static_cast<float>(q + 1);
    };
    set_anchor(2, 10.0f, 2.0f, 0.0f, 4.5f, 2.0f, 1.6f, 0.0f, 4.0f, 0.0f, 0, 3.0f, 2.0f);
    set_anchor(5, -5.0f, 3.0f, -0.2f, 0.8f, 0.7f, 1.7f, 0.3f, 0.0f, 1.0f, 8, 2.0f, 1.0f);

    std::vector<Box> boxes0;
    EXPECT_TRUE(bank.UpdateAndDecode(feat.data(), anch.data(), cls.data(), qual.data(),
                                     nullptr, l2e_rot, l2e_trans, boxes0).ok(),
                "Frame 0 UpdateAndDecode failed");
    EXPECT_TRUE(bank.IsWarm(), "Bank must be warm after Frame 0");
    EXPECT_TRUE(boxes0.size() == 6, "max_output_boxes=6 mismatch");
    // Top box is query 2: LiDAR (10, 2, 0) rotated +90 deg -> Ego (-2, 10, 1.8 - 0.8 = 1.0)
    EXPECT_TRUE(boxes0[0].label == 0 && boxes0[0].track_id == 2, "Query 2 must get track_id=2 on frame 0");
    EXPECT_NEAR(boxes0[0].x, -2.0f, 1e-4, "LiDAR->Ego x mismatch");
    EXPECT_NEAR(boxes0[0].y, 10.0f, 1e-4, "LiDAR->Ego y mismatch");
    EXPECT_NEAR(boxes0[0].z, 1.0f, 1e-4, "LiDAR->Ego bottom-center z mismatch");
    EXPECT_NEAR(boxes0[0].r, static_cast<float>(M_PI * 0.5), 1e-4, "LiDAR->Ego yaw mismatch");
    EXPECT_NEAR(boxes0[0].vx, 0.0f, 1e-4, "LiDAR->Ego vx mismatch");
    EXPECT_NEAR(boxes0[0].vy, 4.0f, 1e-4, "LiDAR->Ego vy mismatch");
    // Check v3 quality centerness multiplication: sigmoid(3.0) * sigmoid(2.0)
    float exp_score0 = (1.0f / (1.0f + std::exp(-3.0f))) * (1.0f / (1.0f + std::exp(-2.0f)));
    EXPECT_NEAR(boxes0[0].score, exp_score0, 1e-5, "Sparse4D v3 quality re-scoring mismatch");

    // Frame 1: +0.5s, ego moves +1.0m in global X -> car at LiDAR x=10 with vx=+4 moves to 10 + 4*0.5 - 1.0 = 11.0!
    Eigen::Matrix4d l2g1 = Eigen::Matrix4d::Identity();
    l2g1(0, 3) = 1.0;
    auto tin1 = bank.PrepareFrame("scene_A", 100.5, l2g1);
    EXPECT_TRUE(tin1.mask == 1 && !tin1.was_reset, "Frame 1 must have mask=1");
    EXPECT_NEAR(tin1.time_interval, 0.5f, 1e-6, "Frame 1 dt mismatch");
    // Top-0 cached anchor is query 2 -> projected x = 10 + 4*0.5 - 1.0 = 11.0!
    EXPECT_NEAR(tin1.temp_anchor[0], 11.0f, 1e-4, "AnchorProjection velocity + ego-motion x mismatch");
    EXPECT_TRUE(tin1.track_ids[0] == 2 && tin1.track_ids[1] == 5 && tin1.track_ids[4] == -1,
                "Track ID propagation into frame 1 [0..K-1] + pad(-1) mismatch");

    // Run Frame 1 UpdateAndDecode WITHOUT quality (Sparse4D v2 mode!) — slot 0 keeps track_id=2!
    std::vector<float> anch1(cfg.num_anchor * cfg.anchor_dims, 0.0f);
    std::vector<float> cls1(cfg.num_anchor * cfg.num_classes, -5.0f);
    std::memcpy(anch1.data(), tin1.temp_anchor, cfg.num_temp_instances * 11 * sizeof(float));
    cls1[0 * 10 + 0] = 3.5f;  // slot 0 carries query 2 (track_id=2)!
    std::vector<Box> boxes1;
    EXPECT_TRUE(bank.UpdateAndDecode(feat.data(), anch1.data(), cls1.data(), nullptr,
                                     tin1.track_ids, l2e_rot, l2e_trans, boxes1).ok(),
                "Frame 1 (v2 no-quality) UpdateAndDecode failed");
    EXPECT_TRUE(boxes1[0].track_id == 2, "Persistent track_id=2 must survive across Frame 0 -> Frame 1");
    float exp_score1_v2 = 1.0f / (1.0f + std::exp(-3.5f));
    EXPECT_NEAR(boxes1[0].score, exp_score1_v2, 1e-5, "Sparse4D v2 (no quality) score mismatch");

    // Frame 2: scene switch -> MUST auto-reset bank & track IDs!
    auto tin2 = bank.PrepareFrame("scene_B", 101.0, l2g1);
    EXPECT_TRUE(tin2.mask == 0 && tin2.was_reset && bank.PrevTrackId() == 0,
                "Scene token change must reset SparseInstanceBank and track_id counter");
    return true;
}

// ============================================================================
// 15. Live Sparse4D v3 TRT 10.9 Engine + Built-in Tracking + C++ Visualizer
// ============================================================================
bool TestLiveSparse4DTrackingEngineAndVis() {
    using namespace trt_bev_occ;
#if NV_TENSORRT_MAJOR < 10
    const std::string engine_path = SrcPath("engine_trt8/sparse4d_v3_r50_fp16.engine");
#else
    const std::string engine_path = SrcPath("model/sparse4d_v3_r50_fp16.engine");
#endif
    const std::string cfg_path = SrcPath("cfgs/sparse4d_v3_r50.yaml");
    if (!FileExists(engine_path) || !FileExists(cfg_path)) {
        std::printf("  [SKIP] %s not present\n", engine_path.c_str());
        return true;
    }

    EngineConfig cfg;
    cfg.engine_path = engine_path;
    cfg.model_config_path = cfg_path;
    cfg.manifest_policy = ManifestPolicy::kStrict;
    cfg.enable_cuda_graph = true;
    cfg.initial_calibs.resize(6);
    for (int k = 0; k < 6; ++k) {
        cfg.initial_calibs[k].intrin[0] = 1266.4f; cfg.initial_calibs[k].intrin[2] = 816.3f;
        cfg.initial_calibs[k].intrin[4] = 1266.4f; cfg.initial_calibs[k].intrin[5] = 491.5f;
        cfg.initial_calibs[k].intrin[8] = 1.0f;
        float yaw = static_cast<float>(k) * 1.04719755f;
        float cy = std::cos(yaw * 0.5f), sy = std::sin(yaw * 0.5f);
        float bw = 0.5f, bx = -0.5f, by = 0.5f, bz = -0.5f;
        cfg.initial_calibs[k].sensor2ego_quat[0] = cy * bw - sy * bz;
        cfg.initial_calibs[k].sensor2ego_quat[1] = cy * bx - sy * by;
        cfg.initial_calibs[k].sensor2ego_quat[2] = cy * by + sy * bx;
        cfg.initial_calibs[k].sensor2ego_quat[3] = cy * bz + sy * bw;
        cfg.initial_calibs[k].sensor2ego_trans[0] = 1.0f * std::cos(yaw);
        cfg.initial_calibs[k].sensor2ego_trans[1] = 1.0f * std::sin(yaw);
        cfg.initial_calibs[k].sensor2ego_trans[2] = 1.5f;
    }

    auto eng_or = PerceptionEngine::Create(cfg);
    EXPECT_TRUE(eng_or.ok(), ("Sparse4D PerceptionEngine::Create failed: " + eng_or.status().ToString()).c_str());
    auto engine = eng_or.take();
    EXPECT_TRUE(engine->HasDet3D() && engine->HasTracking() && !engine->HasOcc() && engine->NumCams() == 6,
                "Sparse4D engine capability flags mismatch");

    const int src_h = 900, src_w = 1600;
    CudaDeviceBuffer imgs_dev;
    EXPECT_TRUE(imgs_dev.Allocate(static_cast<size_t>(6) * 3 * src_h * src_w, true).ok(), "alloc imgs failed");

    FrameInput fin;
    fin.format = SdkPixelFormat::kBGRPlanar;
    fin.num_cams = 6;
    fin.src_h = src_h; fin.src_w = src_w;
    fin.plane0[0] = imgs_dev.as<uint8_t>();
    fin.scene_token = "sparse4d_scene";

    PerceptionOutput out0, out1, out2;
    fin.timestamp_us = 1000000ULL;
    fin.ego_pose.ego2global_trans[0] = 0.0f;
    EXPECT_TRUE(engine->Infer(fin, out0).ok(), "Sparse4D Frame 0 Infer failed");
    EXPECT_TRUE(!out0.detections.empty() && out0.detections[0].track_id >= 0,
                "Sparse4D Frame 0 must output tracked detections");

    fin.timestamp_us = 1500000ULL;
    fin.ego_pose.ego2global_trans[0] = 2.0f;
    EXPECT_TRUE(engine->Infer(fin, out1).ok(), "Sparse4D Frame 1 Infer failed");
    EXPECT_TRUE(out1.metrics.cuda_graph_used && !out1.metrics.temporal_reset,
                "Sparse4D Frame 1 must run CUDA Graph without temporal reset");

    // Scene change triggers clean temporal reset!
    fin.scene_token = "sparse4d_scene_2";
    fin.timestamp_us = 2000000ULL;
    EXPECT_TRUE(engine->Infer(fin, out2).ok(), "Sparse4D Frame 2 (scene change) Infer failed");
    EXPECT_TRUE(out2.metrics.temporal_reset, "Sparse4D scene change must set temporal_reset=true");

    // Render pure-C++ tracking dashboard PNG (zero Python!)
    VisSceneInput vscene;
    vscene.pred_boxes = out1.detections;
    VisualizerOptions vopts;
    vopts.title = "Sparse4D v3 Tracking CTest";
    vopts.score_thresh = 0.0f;
    vopts.infer_ms = out1.metrics.total_ms;
    vopts.png_compression_level = 1;
    EXPECT_TRUE(RenderPerceptionPng(vscene, vopts, "/tmp/test_sparse4d_track.png").ok(),
                "Sparse4D tracking PNG render failed");
    return true;
}

// ============================================================================
// 16. Direct Plugin Parity: ModulatedDeformConv2dPlugin (FP32 + FP16 + Bias + NaN)
// ============================================================================
bool TestModulatedDeformConv2dPluginParity() {
    using namespace nvinfer1;
    const int N = 2, Ci = 4, Co = 6, H = 5, W = 6, kH = 3, kW = 3;
    const int pad = 1, stride = 1, dil = 1;
    const int Ho = H, Wo = W;

    std::vector<float> inp(static_cast<size_t>(N) * Ci * H * W);
    std::vector<float> off(static_cast<size_t>(N) * 18 * Ho * Wo);
    std::vector<float> mask(static_cast<size_t>(N) * 9 * Ho * Wo);
    std::vector<float> wt(static_cast<size_t>(Co) * Ci * kH * kW);
    std::vector<float> bias(static_cast<size_t>(Co));

    for (size_t i = 0; i < inp.size(); ++i) inp[i] = -0.6f + 0.07f * static_cast<float>(i % 19);
    for (size_t i = 0; i < off.size(); ++i) off[i] = -0.8f + 0.13f * static_cast<float>(i % 13);
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = 0.2f + 0.08f * static_cast<float>(i % 10);
    for (size_t i = 0; i < wt.size(); ++i) wt[i] = -0.3f + 0.05f * static_cast<float>(i % 11);
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = -0.2f + 0.1f * static_cast<float>(i);
    // Inject NaN offset at one tap to verify IEEE-754 OOB safety guard!
    off[0] = std::numeric_limits<float>::quiet_NaN();

    // CPU float64 ground-truth reference
    std::vector<double> ref(static_cast<size_t>(N) * Co * Ho * Wo, 0.0);
    auto sample_cpu = [&](int n, int c, double hy, double wx) -> double {
        if (!(hy > -1.0 && wx > -1.0 && hy < H && wx < W)) return 0.0;
        int h0 = static_cast<int>(std::floor(hy));
        int w0 = static_cast<int>(std::floor(wx));
        int h1 = h0 + 1, w1 = w0 + 1;
        double lh = hy - h0, lw = wx - w0, hh = 1.0 - lh, hw = 1.0 - lw;
        auto at = [&](int y, int x) -> double {
            if (y < 0 || x < 0 || y >= H || x >= W) return 0.0;
            return inp[((static_cast<size_t>(n) * Ci + c) * H + y) * W + x];
        };
        return hh * hw * at(h0, w0) + hh * lw * at(h0, w1) + lh * hw * at(h1, w0) + lh * lw * at(h1, w1);
    };
    for (int n = 0; n < N; ++n) {
        for (int co = 0; co < Co; ++co) {
            for (int y = 0; y < Ho; ++y) {
                for (int x = 0; x < Wo; ++x) {
                    double acc = bias[co];
                    for (int ci = 0; ci < Ci; ++ci) {
                        for (int i = 0; i < kH; ++i) {
                            for (int j = 0; j < kW; ++j) {
                                int tap = i * kW + j;
                                double oh = off[((static_cast<size_t>(n) * 18 + 2 * tap) * Ho + y) * Wo + x];
                                double ow = off[((static_cast<size_t>(n) * 18 + 2 * tap + 1) * Ho + y) * Wo + x];
                                double mv = mask[((static_cast<size_t>(n) * 9 + tap) * Ho + y) * Wo + x];
                                double hy = y * stride - pad + i * dil + oh;
                                double wx = x * stride - pad + j * dil + ow;
                                double wv = wt[((static_cast<size_t>(co) * Ci + ci) * kH + i) * kW + j];
                                acc += wv * sample_cpu(n, ci, hy, wx) * mv;
                            }
                        }
                    }
                    ref[((static_cast<size_t>(n) * Co + co) * Ho + y) * Wo + x] = acc;
                }
            }
        }
    }

    Dcnv2Params p{};
    p.stride_h = p.stride_w = stride;
    p.pad_h = p.pad_w = pad;
    p.dilation_h = p.dilation_w = dil;
    ModulatedDeformConv2dPlugin orig("dcn_test", p);
    DynamicPluginTensorDesc dyn_in[5]{}, dyn_out[1]{};
    orig.configurePlugin(dyn_in, 5, dyn_out, 1);

    std::vector<uint8_t> ser(orig.getSerializationSize());
    orig.serialize(ser.data());
    ModulatedDeformConv2dPlugin plugin("dcn_deser", ser.data(), ser.size());
    EXPECT_TRUE(plugin.initialize() == 0, "DCNv2 initialize failed");

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    auto run_case = [&](DataType dt, double tol, const char* label) -> bool {
        PluginTensorDesc in_d[5]{}, out_d[1]{};
        in_d[0].dims = Dims4{N, Ci, H, W};
        in_d[1].dims = Dims4{N, 18, Ho, Wo};
        in_d[2].dims = Dims4{N, 9, Ho, Wo};
        in_d[3].dims = Dims4{Co, Ci, kH, kW};
        in_d[4].dims = Dims{1, {Co}};
        out_d[0].dims = Dims4{N, Co, Ho, Wo};
        for (int i = 0; i < 5; ++i) { in_d[i].type = dt; in_d[i].format = TensorFormat::kLINEAR; }
        out_d[0].type = dt; out_d[0].format = TensorFormat::kLINEAR;

        size_t ws_bytes = plugin.getWorkspaceSize(in_d, 5, out_d, 1);
        EXPECT_TRUE(ws_bytes > 0, "DCNv2 workspace size must be > 0");

        trt_bev_occ::CudaDeviceBuffer d_in, d_off, d_mask, d_wt, d_b, d_out, d_ws;
        d_ws.Allocate(ws_bytes, true);
        if (dt == DataType::kFLOAT) {
            d_in.Allocate(inp.size() * sizeof(float));
            d_off.Allocate(off.size() * sizeof(float));
            d_mask.Allocate(mask.size() * sizeof(float));
            d_wt.Allocate(wt.size() * sizeof(float));
            d_b.Allocate(bias.size() * sizeof(float));
            d_out.Allocate(ref.size() * sizeof(float));
            cudaMemcpy(d_in.get(), inp.data(), d_in.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_off.get(), off.data(), d_off.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_mask.get(), mask.data(), d_mask.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wt.get(), wt.data(), d_wt.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b.get(), bias.data(), d_b.size(), cudaMemcpyHostToDevice);
        } else {
            auto to_h = [](const std::vector<float>& v) {
                std::vector<__half> h(v.size());
                for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
                return h;
            };
            auto hi = to_h(inp), ho = to_h(off), hm = to_h(mask), hw = to_h(wt), hb = to_h(bias);
            d_in.Allocate(hi.size() * sizeof(__half));
            d_off.Allocate(ho.size() * sizeof(__half));
            d_mask.Allocate(hm.size() * sizeof(__half));
            d_wt.Allocate(hw.size() * sizeof(__half));
            d_b.Allocate(hb.size() * sizeof(__half));
            d_out.Allocate(ref.size() * sizeof(__half));
            cudaMemcpy(d_in.get(), hi.data(), d_in.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_off.get(), ho.data(), d_off.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_mask.get(), hm.data(), d_mask.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wt.get(), hw.data(), d_wt.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b.get(), hb.data(), d_b.size(), cudaMemcpyHostToDevice);
        }

        const void* ins[5] = {d_in.get(), d_off.get(), d_mask.get(), d_wt.get(), d_b.get()};
        void* outs[1] = {d_out.get()};
        EXPECT_TRUE(plugin.enqueue(in_d, out_d, ins, outs, d_ws.get(), stream) == 0, label);
        cudaStreamSynchronize(stream);

        double max_err = 0.0;
        if (dt == DataType::kFLOAT) {
            std::vector<float> got(ref.size());
            cudaMemcpy(got.data(), d_out.get(), d_out.size(), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < ref.size(); ++i) {
                EXPECT_TRUE(std::isfinite(got[i]), "DCNv2 FP32 output non-finite");
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
            }
        } else {
            std::vector<__half> got(ref.size());
            cudaMemcpy(got.data(), d_out.get(), d_out.size(), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < ref.size(); ++i) {
                float fv = __half2float(got[i]);
                EXPECT_TRUE(std::isfinite(fv), "DCNv2 FP16 output non-finite");
                max_err = std::max(max_err, std::fabs(static_cast<double>(fv) - ref[i]));
            }
        }
        EXPECT_TRUE(max_err < tol, label);
        return true;
    };

    bool ok = run_case(DataType::kFLOAT, 1e-4, "DCNv2 FP32 parity failed") &&
              run_case(DataType::kHALF, 2e-2, "DCNv2 FP16 parity failed");
    plugin.terminate();
    cudaStreamDestroy(stream);
    return ok;
}

}  // namespace

int main() {
    cudaSetDevice(0);
    std::printf("================ TRT_BEV_OCC v2.2 Unit, Parity & SDK Test Suite ================\n");
    std::printf("Runtime: TensorRT %d.%d.%d | CUDA %d | GPU sm_%d | SDK v%s\n",
                NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH,
                CUDART_VERSION, trt_bev_occ::EngineManifest::CurrentGpuSmArch(0),
                trt_bev_occ::GetSdkVersion().c_str());

    RunTest("TestStatusAndManifest", TestStatusAndManifest);
    RunTest("TestPreprocessAllFormatsAndEdgeCases", TestPreprocessAllFormatsAndEdgeCases);
    RunTest("TestBEVPoolV2PluginParity", TestBEVPoolV2PluginParity);
    RunTest("TestAlignAndGatherBEVPluginsParity", TestAlignAndGatherBEVPluginsParity);
    RunTest("TestFusedOccHeadPluginParity", TestFusedOccHeadPluginParity);
    RunTest("TestStereoCostVolumePluginParity", TestStereoCostVolumePluginParity);
    RunTest("TestPackAndPostprocessCubAndCollinearNms", TestPackAndPostprocessCubAndCollinearNms);
    RunTest("TestPanopticPostprocessFp16AndDeterministic", TestPanopticPostprocessFp16AndDeterministic);
    RunTest("TestCustomPluginRegistry", TestCustomPluginRegistry);
    RunTest("TestPureCppVisualizer", TestPureCppVisualizer);
    RunTest("TestLivePerceptionEngineSdk", TestLivePerceptionEngineSdk);
    RunTest("TestPreprocessToRgbParity", TestPreprocessToRgbParity);
    RunTest("TestDfaPluginParityFp32AndFp16", TestDfaPluginParityFp32AndFp16);
    RunTest("TestSparseInstanceBankAndTracking", TestSparseInstanceBankAndTracking);
    RunTest("TestLiveSparse4DTrackingEngineAndVis", TestLiveSparse4DTrackingEngineAndVis);
    RunTest("TestModulatedDeformConv2dPluginParity", TestModulatedDeformConv2dPluginParity);

    std::printf("================================================================================\n");
    std::printf("Result: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
