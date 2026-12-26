#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "engine_manifest.h"
#include "panoptic_postprocess.h"
#include "postprocess.h"
#include "preprocess.h"
#include "status.h"
#include "trt_bev_occ_sdk.h"
#include "visualizer.h"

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

// ============================================================================
// 1. Status, RAII Buffers, EngineManifest & Non-Aborting SDK Error Handling
// ============================================================================
bool TestStatusAndManifest() {
    using namespace trt_bev_occ;

    Status ok = Status::Ok();
    EXPECT_TRUE(ok.ok(), "Status::Ok should be ok");

    Status nf = Status::NotFound("missing file");
    EXPECT_TRUE(!nf.ok() && nf.code() == StatusCode::kNotFound, "NotFound status code mismatch");

    StatusOr<int> v_ok(42);
    EXPECT_TRUE(v_ok.ok() && v_ok.value() == 42, "StatusOr value mismatch");

    StatusOr<int> v_err(Status::InvalidArgument("bad arg"));
    EXPECT_TRUE(!v_err.ok() && v_err.status().code() == StatusCode::kInvalidArgument, "StatusOr error mismatch");

    // EngineManifest save/load roundtrip + runtime validation
    EngineManifest m;
    m.trt_version = NV_TENSORRT_VERSION;
    m.cuda_version = CUDART_VERSION;
    m.sm_arch = EngineManifest::CurrentGpuSmArch(0);
    m.plugin_abi = kPluginAbiVersion;
    m.precision = "FP16";
    m.onnx_file = "dummy.onnx";
    m.config_file = "dummy.yaml";
    m.config_digest = "0123456789abcdef";
    m.tensors.push_back({"img", true, "FP16", "(6, 3, 256, 704)"});

    const std::string mpath = "/tmp/test_trt_bev_occ.engine.manifest.json";
    EXPECT_TRUE(m.Save(mpath).ok(), "EngineManifest::Save failed");
    auto loaded = EngineManifest::Load(mpath);
    EXPECT_TRUE(loaded.ok(), "EngineManifest::Load failed");
    EXPECT_TRUE(loaded.value().trt_version == m.trt_version, "TRT version roundtrip mismatch");
    EXPECT_TRUE(loaded.value().sm_arch == m.sm_arch, "SM arch roundtrip mismatch");
    EXPECT_TRUE(loaded.value().precision == "FP16", "Precision roundtrip mismatch");
    EXPECT_TRUE(loaded.value().ValidateAgainstRuntime(0).ok(), "Valid manifest should pass runtime check");

    EngineManifest bad_trt = loaded.value();
    bad_trt.trt_version = 8501;  // TRT 8.5 vs TRT 10.9
    EXPECT_TRUE(!bad_trt.ValidateAgainstRuntime(0).ok(), "TRT 8.5 manifest must fail on TRT 10.9");

    EngineManifest bad_abi = loaded.value();
    bad_abi.plugin_abi = 999;
    EXPECT_TRUE(!bad_abi.ValidateAgainstRuntime(0).ok(), "Plugin ABI mismatch must fail");

    EngineManifest bad_sm = loaded.value();
    bad_sm.sm_arch = 52;
    EXPECT_TRUE(!bad_sm.ValidateAgainstRuntime(0).ok(), "SM arch mismatch must fail");

    // Verify SDK returns clean Status error instead of calling exit() when engine is missing
    EngineConfig bad_cfg;
    bad_cfg.engine_path = "/tmp/definitely_nonexistent_trt_bev_occ_engine_12345.engine";
    bad_cfg.model_config_path = "cfgs/bevdet-oh.yaml";
    auto eng_res = PerceptionEngine::Create(bad_cfg);
    EXPECT_TRUE(!eng_res.ok(), "Missing engine must return non-OK Status cleanly");
    return true;
}

// ============================================================================
// 2. PreprocessGPU Numerical Parity across ALL Formats + valid_mask + LUT
// ============================================================================
static inline float Clamp255(float v) { return std::max(0.0f, std::min(255.0f, v)); }

bool TestPreprocessAllFormats() {
    const int n_cams = 2;
    const int src_h = 32;
    const int src_w = 48;
    const int dst_h = 16;
    const int dst_w = 24;
    const float resize = 0.5f;
    const float offset_h = 0.0f;
    const float offset_w = 0.0f;
    const float mean[3] = {123.675f, 116.28f, 103.53f};
    const float stdv[3] = {58.395f, 57.12f, 57.375f};

    // Synthetic ground-truth BGR pixels [n_cams, src_h, src_w, 3]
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

    // CPU exact bilinear FP32 reference (align_corners=False)
    std::vector<float> ref_out(static_cast<size_t>(n_cams) * 3 * dst_h * dst_w, 0.0f);
    const int dst_hw = dst_h * dst_w;
    for (int k = 0; k < n_cams; ++k) {
        for (int dy = 0; dy < dst_h; ++dy) {
            float fy = (dy + 0.5f) / resize + offset_h - 0.5f;
            fy = std::max(0.0f, std::min(static_cast<float>(src_h - 1), fy));
            int y0 = static_cast<int>(std::floor(fy));
            int y1 = std::min(y0 + 1, src_h - 1);
            float wy = fy - y0;
            for (int dx = 0; dx < dst_w; ++dx) {
                float fx = (dx + 0.5f) / resize + offset_w - 0.5f;
                fx = std::max(0.0f, std::min(static_cast<float>(src_w - 1), fx));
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
                    float m = mean[ch];
                    float s = stdv[ch];
                    ref_out[static_cast<size_t>(k) * 3 * dst_hw + ch * dst_hw + dy * dst_w + dx] = (val - m) / s;
                }
            }
        }
    }

    PreprocessGPU prep(n_cams, src_h, src_w, dst_h, dst_w, 0 /*FP32*/,
                       mean, stdv, offset_h, offset_w, resize, SamplingMode::kBilinear);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    trt_bev_occ::CudaDeviceBuffer out_dev;
    EXPECT_TRUE(out_dev.Allocate(ref_out.size() * sizeof(float)).ok(), "alloc out_dev failed");
    std::vector<float> got(ref_out.size());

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

    // 2a. kBGRPlanar fast path
    {
        trt_bev_occ::CudaDeviceBuffer in_dev;
        in_dev.Allocate(bgr_planar.size());
        cudaMemcpy(in_dev.get(), bgr_planar.data(), bgr_planar.size(), cudaMemcpyHostToDevice);
        prep.DoPreprocess(in_dev.as<uint8_t>(), out_dev.get(), stream, 0);
        EXPECT_TRUE(check_against_ref("kBGRPlanar", 1e-4f), "kBGRPlanar mismatch");
    }

    // 2b. kBGRInterleaved / kRGBInterleaved / kRGBAInterleaved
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
        prep.DoPreprocessSensor(batch, out_dev.get(), stream);
        return check_against_ref(tag, 1e-4f);
    };
    EXPECT_TRUE(test_interleaved(PixelFormat::kBGRInterleaved, bgr_inter, 3, "kBGRInterleaved"), "BGR interleaved");
    EXPECT_TRUE(test_interleaved(PixelFormat::kRGBInterleaved, rgb_inter, 3, "kRGBInterleaved"), "RGB interleaved");
    EXPECT_TRUE(test_interleaved(PixelFormat::kRGBAInterleaved, rgba_inter, 4, "kRGBAInterleaved"), "RGBA interleaved");

    // 2c. kNV12 with non-contiguous pitch (pitch0 = src_w + 16, pitch1 = src_w + 32)
    {
        const int pitch_y = src_w + 16;
        const int pitch_uv = src_w + 32;
        std::vector<uint8_t> y_plane(static_cast<size_t>(n_cams) * src_h * pitch_y, 0);
        std::vector<uint8_t> uv_plane(static_cast<size_t>(n_cams) * (src_h / 2) * pitch_uv, 128);
        for (int k = 0; k < n_cams; ++k) {
            for (int y = 0; y < src_h; ++y) {
                for (int x = 0; x < src_w; ++x) {
                    y_plane[static_cast<size_t>(k) * src_h * pitch_y + y * pitch_y + x] =
                        static_cast<uint8_t>((40 + x * 3 + y * 4 + k * 25) % 240);
                }
            }
            for (int y = 0; y < src_h / 2; ++y) {
                for (int x = 0; x < src_w; x += 2) {
                    size_t off = static_cast<size_t>(k) * (src_h / 2) * pitch_uv + y * pitch_uv + x;
                    uv_plane[off + 0] = static_cast<uint8_t>(96 + (x % 64));   // U
                    uv_plane[off + 1] = static_cast<uint8_t>(112 + (y * 3) % 48); // V
                }
            }
        }
        trt_bev_occ::CudaDeviceBuffer y_dev, uv_dev;
        y_dev.Allocate(y_plane.size());
        uv_dev.Allocate(uv_plane.size());
        cudaMemcpy(y_dev.get(), y_plane.data(), y_plane.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(uv_dev.get(), uv_plane.data(), uv_plane.size(), cudaMemcpyHostToDevice);

        SensorBatchInput batch;
        batch.format = PixelFormat::kNV12;
        batch.num_cams = n_cams;
        batch.src_h = src_h;
        batch.src_w = src_w;
        for (int k = 0; k < n_cams; ++k) {
            batch.plane0[k] = y_dev.as<uint8_t>() + static_cast<size_t>(k) * src_h * pitch_y;
            batch.plane1[k] = uv_dev.as<uint8_t>() + static_cast<size_t>(k) * (src_h / 2) * pitch_uv;
            batch.pitch0[k] = pitch_y;
            batch.pitch1[k] = pitch_uv;
            batch.valid_mask[k] = 1;
        }
        prep.DoPreprocessSensor(batch, out_dev.get(), stream);
        cudaMemcpyAsync(got.data(), out_dev.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        // Verify against exact BT.601 NV12 CPU reference
        double max_err = 0.0;
        for (int k = 0; k < n_cams; ++k) {
            auto fetch_nv12 = [&](int x, int y, float bgr[3]) {
                float Y = static_cast<float>(y_plane[static_cast<size_t>(k) * src_h * pitch_y + y * pitch_y + x]);
                size_t uvo = static_cast<size_t>(k) * (src_h / 2) * pitch_uv + (y >> 1) * pitch_uv + (x & ~1);
                float U = static_cast<float>(uv_plane[uvo + 0]) - 128.0f;
                float V = static_cast<float>(uv_plane[uvo + 1]) - 128.0f;
                bgr[2] = Clamp255(Y + 1.402f * V);
                bgr[1] = Clamp255(Y - 0.344136f * U - 0.714136f * V);
                bgr[0] = Clamp255(Y + 1.772f * U);
            };
            for (int dy = 0; dy < dst_h; ++dy) {
                float fy = std::max(0.0f, std::min(static_cast<float>(src_h - 1), (dy + 0.5f) / resize - 0.5f));
                int y0 = static_cast<int>(std::floor(fy)), y1 = std::min(y0 + 1, src_h - 1);
                float wy = fy - y0;
                for (int dx = 0; dx < dst_w; ++dx) {
                    float fx = std::max(0.0f, std::min(static_cast<float>(src_w - 1), (dx + 0.5f) / resize - 0.5f));
                    int x0 = static_cast<int>(std::floor(fx)), x1 = std::min(x0 + 1, src_w - 1);
                    float wx = fx - x0;
                    float c00[3], c01[3], c10[3], c11[3];
                    fetch_nv12(x0, y0, c00); fetch_nv12(x1, y0, c01);
                    fetch_nv12(x0, y1, c10); fetch_nv12(x1, y1, c11);
                    for (int ch = 0; ch < 3; ++ch) {
                        float top = c00[ch] * (1 - wx) + c01[ch] * wx;
                        float bot = c10[ch] * (1 - wx) + c11[ch] * wx;
                        float exp_v = ((top * (1 - wy) + bot * wy) - mean[ch]) / stdv[ch];
                        float gpu_v = got[static_cast<size_t>(k) * 3 * dst_hw + ch * dst_hw + dy * dst_w + dx];
                        max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_v) - static_cast<double>(exp_v)));
                    }
                }
            }
        }
        EXPECT_TRUE(max_err < 1e-4, "kNV12 pitched bilinear numerical mismatch");
    }

    // 2d. kUYVY + camera dropout valid_mask[1] = 0 (with plane0[1] = nullptr!)
    {
        std::vector<uint8_t> uyvy(static_cast<size_t>(src_h) * src_w * 2, 128);
        for (int y = 0; y < src_h; ++y) {
            for (int x = 0; x < src_w; x += 2) {
                size_t off = static_cast<size_t>(y) * src_w * 2 + x * 2;
                uyvy[off + 0] = 100; // U
                uyvy[off + 1] = 180; // Y0
                uyvy[off + 2] = 150; // V
                uyvy[off + 3] = 180; // Y1
            }
        }
        trt_bev_occ::CudaDeviceBuffer uyvy_dev;
        uyvy_dev.Allocate(uyvy.size());
        cudaMemcpy(uyvy_dev.get(), uyvy.data(), uyvy.size(), cudaMemcpyHostToDevice);

        SensorBatchInput batch;
        batch.format = PixelFormat::kUYVY;
        batch.num_cams = n_cams;
        batch.src_h = src_h;
        batch.src_w = src_w;
        batch.plane0[0] = uyvy_dev.as<uint8_t>();
        batch.pitch0[0] = src_w * 2;
        batch.valid_mask[0] = 1;
        batch.plane0[1] = nullptr;  // Dropped camera!
        batch.valid_mask[1] = 0;

        prep.DoPreprocessSensor(batch, out_dev.get(), stream);
        cudaMemcpyAsync(got.data(), out_dev.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        float U = 100.0f - 128.0f, V = 150.0f - 128.0f, Y = 180.0f;
        float exp_bgr[3] = {
            (Clamp255(Y + 1.772f * U) - mean[0]) / stdv[0],
            (Clamp255(Y - 0.344136f * U - 0.714136f * V) - mean[1]) / stdv[1],
            (Clamp255(Y + 1.402f * V) - mean[2]) / stdv[2],
        };
        for (int ch = 0; ch < 3; ++ch) {
            EXPECT_NEAR(got[ch * dst_hw + 5], exp_bgr[ch], 1e-4, "kUYVY cam0 value mismatch");
            // Dropped camera 1 must be exact 0.0f
            for (int p = 0; p < dst_hw; ++p) {
                EXPECT_NEAR(got[3 * dst_hw + ch * dst_hw + p], 0.0f, 1e-6, "Dropped cam1 must output 0.0");
            }
        }
    }

    // 2e. Fused lens undistortion LUT remap (horizontal mirror test)
    {
        trt_bev_occ::CudaDeviceBuffer in_dev, lut_dev;
        in_dev.Allocate(bgr_inter.size());
        cudaMemcpy(in_dev.get(), bgr_inter.data(), bgr_inter.size(), cudaMemcpyHostToDevice);

        std::vector<float> lut(static_cast<size_t>(n_cams) * dst_hw * 2);
        for (int k = 0; k < n_cams; ++k) {
            for (int dy = 0; dy < dst_h; ++dy) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    size_t li = (static_cast<size_t>(k) * dst_hw + dy * dst_w + dx) * 2;
                    lut[li + 0] = static_cast<float>(src_w - 1 - dx * 2); // mirrored X
                    lut[li + 1] = static_cast<float>(dy * 2);             // exact integer Y
                }
            }
        }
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
        prep.DoPreprocessSensor(batch, out_dev.get(), stream);
        cudaMemcpyAsync(got.data(), out_dev.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        for (int k = 0; k < n_cams; ++k) {
            int sx = src_w - 1 - 3 * 2;
            int sy = 4 * 2;
            for (int ch = 0; ch < 3; ++ch) {
                float raw_v = static_cast<float>(bgr_inter[(static_cast<size_t>(k) * src_hw + sy * src_w + sx) * 3 + ch]);
                float exp_v = (raw_v - mean[ch]) / stdv[ch];
                float gpu_v = got[static_cast<size_t>(k) * 3 * dst_hw + ch * dst_hw + 4 * dst_w + 3];
                EXPECT_NEAR(gpu_v, exp_v, 1e-4, "Undistort LUT remap mismatch");
            }
        }
    }

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 3. pack_int32_to_uint8 + Stream-Async PostprocessGPU & Rotated 3D NMS
// ============================================================================
bool TestPackAndPostprocessGpu() {
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    // 3a. pack_int32_to_uint8 parity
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
        EXPECT_TRUE(got_u8[i] == static_cast<uint8_t>(i % 18), "pack_int32_to_uint8 value mismatch");
    }

    // 3b. Synthetic 2-task CenterPoint detection + Rotated 3D NMS deduplication on async stream
    const int H = 32, W = 32, map_sz = H * W;
    const float x_start = -16.0f, y_start = -16.0f, x_step = 1.0f, y_step = 1.0f;
    std::vector<int> cls_per_task = {1, 1};
    std::vector<float> rescale = {1.0f, 1.0f};
    std::vector<float> nms_thr = {0.2f, 0.2f};

    PostprocessGPU post(2, 0.3f, 0.2f, 100, 50, 8, H, W,
                        x_step, y_step, x_start, y_start,
                        cls_per_task, rescale, nms_thr);

    // Task 0 (car): plant two overlapping peaks at (10,10) score=sigmoid(4.0)=0.982 and (11,10) score=sigmoid(2.0)=0.881
    // with l=4.5, w=2.0 -> high BEV IoU (~0.75 > 0.2) => NMS MUST keep only the stronger peak!
    // Task 1 (ped): plant one isolated peak at (25,25) score=sigmoid(3.0)=0.953 with null velocity pointer!
    auto make_task_bufs = [&](int num_cls, std::vector<trt_bev_occ::CudaDeviceBuffer>& bufs,
                              std::vector<float>& reg, std::vector<float>& hei,
                              std::vector<float>& dim, std::vector<float>& rot,
                              std::vector<float>& vel, std::vector<float>& hm) {
        reg.assign(2 * map_sz, 0.0f);
        hei.assign(map_sz, 0.5f);
        dim.assign(3 * map_sz, 0.0f);
        rot.assign(2 * map_sz, 0.0f);
        vel.assign(2 * map_sz, 0.0f);
        hm.assign(num_cls * map_sz, -10.0f);
        bufs.resize(6);
    };

    std::vector<trt_bev_occ::CudaDeviceBuffer> t0_dev, t1_dev;
    std::vector<float> t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm;
    std::vector<float> t1_reg, t1_hei, t1_dim, t1_rot, t1_vel, t1_hm;
    make_task_bufs(1, t0_dev, t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm);
    make_task_bufs(1, t1_dev, t1_reg, t1_hei, t1_dim, t1_rot, t1_vel, t1_hm);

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

    plant(10, 10, 0.25f, 0.50f, 0.4f, 4.5f, 2.0f, 1.6f, 0.5f, 3.2f, -1.1f, 4.0f,
          t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm);
    plant(11, 10, 0.00f, 0.50f, 0.4f, 4.5f, 2.0f, 1.6f, 0.5f, 3.0f, -1.0f, 2.0f,
          t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm);
    plant(25, 25, 0.00f, 0.00f, 0.1f, 0.8f, 0.7f, 1.7f, -0.8f, 0.0f, 0.0f, 3.0f,
          t1_reg, t1_hei, t1_dim, t1_rot, t1_vel, t1_hm);

    auto upload = [&](std::vector<trt_bev_occ::CudaDeviceBuffer>& bufs,
                      const std::vector<float>& a, const std::vector<float>& b,
                      const std::vector<float>& c, const std::vector<float>& d,
                      const std::vector<float>& e, const std::vector<float>& f) {
        const std::vector<float>* arr[6] = {&a, &b, &c, &d, &e, &f};
        for (int i = 0; i < 6; ++i) {
            bufs[i].Allocate(arr[i]->size() * sizeof(float));
            cudaMemcpyAsync(bufs[i].get(), arr[i]->data(), arr[i]->size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        }
    };
    upload(t0_dev, t0_reg, t0_hei, t0_dim, t0_rot, t0_vel, t0_hm);
    upload(t1_dev, t1_reg, t1_hei, t1_dim, t1_rot, t1_vel, t1_hm);

    // Intentionally pass nullptr for Task 1 velocity to verify null-velocity guard!
    void* head_ptrs[12] = {
        t0_dev[0].get(), t0_dev[1].get(), t0_dev[2].get(), t0_dev[3].get(), t0_dev[4].get(), t0_dev[5].get(),
        t1_dev[0].get(), t1_dev[1].get(), t1_dev[2].get(), t1_dev[3].get(), nullptr,          t1_dev[5].get(),
    };

    std::vector<Box> boxes;
    post.DoPostprocess(head_ptrs, boxes, false, stream);
    EXPECT_TRUE(boxes.size() == 2, "NMS must suppress duplicate car and retain 1 car + 1 ped");

    const Box& car = boxes[0];
    EXPECT_TRUE(car.label == 0, "Task 0 box should have label 0");
    EXPECT_NEAR(car.x, (10.0f + 0.25f) * x_step + x_start, 1e-3, "car.x mismatch");
    EXPECT_NEAR(car.y, (10.0f + 0.50f) * y_step + y_start, 1e-3, "car.y mismatch");
    EXPECT_NEAR(car.l, 4.5f, 1e-3, "car.l mismatch");
    EXPECT_NEAR(car.w, 2.0f, 1e-3, "car.w mismatch");
    EXPECT_NEAR(car.r, 0.5f, 1e-3, "car.yaw mismatch");
    EXPECT_NEAR(car.vx, 3.2f, 1e-3, "car.vx mismatch");
    EXPECT_NEAR(car.vy, -1.1f, 1e-3, "car.vy mismatch");

    const Box& ped = boxes[1];
    EXPECT_TRUE(ped.label == 1, "Task 1 box should have label 1");
    EXPECT_NEAR(ped.x, 25.0f * x_step + x_start, 1e-3, "ped.x mismatch");
    EXPECT_NEAR(ped.vx, 0.0f, 1e-5, "null velocity head must decode as 0.0");

    cudaStreamDestroy(stream);
    return true;
}

// ============================================================================
// 4. PanopticPostprocessGPU Instance Clustering
// ============================================================================
bool TestPanopticPostprocess() {
    const int H = 32, W = 32, Z = 4;
    const size_t n_vox = static_cast<size_t>(W) * H * Z;
    std::vector<uint8_t> sem(n_vox, 17);  // free
    // Road plane at z=0 (stuff class 11 -> must get instance_id == 0)
    for (int x = 0; x < W; ++x)
        for (int y = 0; y < H; ++y)
            sem[(static_cast<size_t>(x) * H + y) * Z + 0] = 11;

    // Two distinct cars (thing class 4) around (8,8) and (24,24)
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            sem[(static_cast<size_t>(8 + dx) * H + (8 + dy)) * Z + 1] = 4;
            sem[(static_cast<size_t>(24 + dx) * H + (24 + dy)) * Z + 1] = 4;
        }
    }

    std::vector<float> ctr(static_cast<size_t>(H) * W, 0.0f);
    std::vector<float> off(static_cast<size_t>(2) * H * W, 0.0f);
    ctr[8 * W + 8] = 0.92f;
    ctr[24 * W + 24] = 0.88f;

    trt_bev_occ::CudaDeviceBuffer d_sem, d_ctr, d_off, d_inst;
    d_sem.Allocate(n_vox);
    d_ctr.Allocate(ctr.size() * sizeof(float));
    d_off.Allocate(off.size() * sizeof(float));
    d_inst.Allocate(n_vox * sizeof(int32_t));

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaMemcpyAsync(d_sem.get(), sem.data(), n_vox, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_ctr.get(), ctr.data(), ctr.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_off.get(), off.data(), off.size() * sizeof(float), cudaMemcpyHostToDevice, stream);

    PanopticPostprocessGPU panoptic(H, W, Z, {4, 7}, 0.2f, 64, 10.0f);
    panoptic.Run(d_sem.as<uint8_t>(), d_ctr.get(), false, 1, d_off.get(), false, d_inst.as<int32_t>(), stream);

    std::vector<int32_t> inst(n_vox, -1);
    cudaMemcpyAsync(inst.data(), d_inst.get(), n_vox * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);

    EXPECT_TRUE(panoptic.GetLastInstanceCount() == 2, "Panoptic should detect exactly 2 instances");
    int32_t id_car1 = inst[(8 * H + 8) * Z + 1];
    int32_t id_car2 = inst[(24 * H + 24) * Z + 1];
    int32_t id_road = inst[(16 * H + 16) * Z + 0];
    int32_t id_free = inst[(16 * H + 16) * Z + 2];
    EXPECT_TRUE(id_car1 > 0 && id_car2 > 0 && id_car1 != id_car2, "Two cars must receive distinct positive IDs");
    EXPECT_TRUE(id_road == 0 && id_free == 0, "Stuff and free voxels must have instance ID 0");
    return true;
}

// ============================================================================
// 5. TensorRT 10.9 Custom Plugin Registry Discovery
// ============================================================================
bool TestCustomPluginRegistry() {
    auto* registry = getPluginRegistry();
    EXPECT_TRUE(registry != nullptr, "getPluginRegistry() returned nullptr");

    const char* expected_plugins[] = {
        "bev_pool_v2",
        "BEVPool",
        "AlignBEV",
        "GatherBEV",
        "TRT_FusedOccHead",
        "StereoCostVolume",
    };
    for (const char* name : expected_plugins) {
        auto* creator = registry->getPluginCreator(name, "1", "");
        if (!creator) {
            std::fprintf(stderr, "  [FAIL] Plugin not registered in TRT registry: %s\n", name);
            return false;
        }
    }
    return true;
}

// ============================================================================
// 6. Zero-Python Pure-C++ Visualizer (Det3D + OCC/Panoptic PNG Output)
// ============================================================================
bool TestPureCppVisualizer() {
    using namespace trt_bev_occ;

    // 6a. Det3D scene with 6 synthetic camera images + LiDAR + GT + Pred boxes
    const int cw = 160, ch = 90;
    std::vector<uint8_t> cam_buf(static_cast<size_t>(6) * 3 * cw * ch);
    for (int k = 0; k < 6; ++k) {
        for (int y = 0; y < ch; ++y) {
            for (int x = 0; x < cw; ++x) {
                size_t base = static_cast<size_t>(k) * 3 * cw * ch + y * cw + x;
                cam_buf[base + 0 * cw * ch] = static_cast<uint8_t>((x + k * 35) % 256);
                cam_buf[base + 1 * cw * ch] = static_cast<uint8_t>((y * 2 + 40) % 256);
                cam_buf[base + 2 * cw * ch] = static_cast<uint8_t>((60 + k * 25) % 256);
            }
        }
    }

    VisSceneInput det_scene;
    const char* cam_names[6] = {
        "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",  "CAM_BACK",  "CAM_BACK_RIGHT"
    };
    for (int k = 0; k < 6; ++k) {
        VisCameraImage ci;
        ci.name = cam_names[k];
        ci.width = cw; ci.height = ch;
        ci.data = cam_buf.data() + static_cast<size_t>(k) * 3 * cw * ch;
        ci.planar_bgr = true;
        det_scene.cameras.push_back(ci);
    }
    det_scene.pred_boxes.push_back({12.0f, -2.5f, 0.0f, 4.6f, 1.9f, 1.6f, 0.05f, 5.0f, 0.2f, 0.89f, 0});
    det_scene.pred_boxes.push_back({-18.0f, 6.0f, 0.0f, 8.2f, 2.5f, 3.1f, 3.10f, -3.0f, 0.0f, 0.77f, 1});
    det_scene.gt_boxes.push_back({12.2f, -2.4f, 0.0f, 4.5f, 1.85f, 1.55f, 0.02f, 4.8f, 0.0f, 1.0f, 0});
    for (int i = 0; i < 400; ++i) {
        float ang = static_cast<float>(i) * 0.0314159f;
        det_scene.lidar_points.push_back({15.0f * std::cos(ang), 15.0f * std::sin(ang), -0.5f + (i % 10) * 0.2f});
    }

    VisualizerOptions opts;
    opts.title = "CTest Det3D Pure-C++ Visualizer";
    opts.infer_ms = 5.42f;
    const std::string det_png = "/tmp/test_trt_bev_occ_det3d.png";
    EXPECT_TRUE(RenderPerceptionPng(det_scene, opts, det_png).ok(), "RenderPerceptionPng(Det3D) failed");

    // 6b. OCC + Panoptic scene
    const int ox = 64, oy = 64, oz = 8;
    std::vector<uint8_t> occ(static_cast<size_t>(ox) * oy * oz, 17);
    std::vector<int32_t> pano(static_cast<size_t>(ox) * oy * oz, 0);
    for (int x = 0; x < ox; ++x)
        for (int y = 0; y < oy; ++y)
            occ[(static_cast<size_t>(x) * oy + y) * oz + 0] = 11; // road
    for (int x = 28; x <= 36; ++x)
        for (int y = 26; y <= 30; ++y)
            for (int z = 1; z <= 3; ++z) {
                size_t idx = (static_cast<size_t>(x) * oy + y) * oz + z;
                occ[idx] = 4;
                pano[idx] = 1;
            }
    VisSceneInput occ_scene = det_scene;
    occ_scene.occ_labels = occ.data();
    occ_scene.panoptic_ids = pano.data();
    occ_scene.occ_w = ox; occ_scene.occ_h = oy; occ_scene.occ_z = oz;
    occ_scene.panoptic_instances = 1;
    const std::string occ_png = "/tmp/test_trt_bev_occ_occ.png";
    EXPECT_TRUE(RenderPerceptionPng(occ_scene, opts, occ_png).ok(), "RenderPerceptionPng(OCC) failed");

    auto verify_png_file = [&](const std::string& p) -> bool {
        std::ifstream in(p, std::ios::binary | std::ios::ate);
        if (!in.is_open()) return false;
        std::streamsize sz = in.tellg();
        if (sz < 1024) return false;
        in.seekg(0, std::ios::beg);
        uint8_t magic[8] = {0};
        in.read(reinterpret_cast<char*>(magic), 8);
        static const uint8_t kPng[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        return std::memcmp(magic, kPng, 8) == 0;
    };
    EXPECT_TRUE(verify_png_file(det_png), "Det3D PNG invalid or truncated");
    EXPECT_TRUE(verify_png_file(occ_png), "OCC PNG invalid or truncated");
    return true;
}

}  // namespace

int main() {
    cudaSetDevice(0);
    std::printf("================ TRT_BEV_OCC Unit & Parity Test Suite ================\n");
    std::printf("Runtime: TensorRT %d.%d.%d | CUDA %d | GPU sm_%d\n",
                NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH,
                CUDART_VERSION, trt_bev_occ::EngineManifest::CurrentGpuSmArch(0));

    RunTest("TestStatusAndManifest", TestStatusAndManifest);
    RunTest("TestPreprocessAllFormats", TestPreprocessAllFormats);
    RunTest("TestPackAndPostprocessGpu", TestPackAndPostprocessGpu);
    RunTest("TestPanopticPostprocess", TestPanopticPostprocess);
    RunTest("TestCustomPluginRegistry", TestCustomPluginRegistry);
    RunTest("TestPureCppVisualizer", TestPureCppVisualizer);

    std::printf("======================================================================\n");
    std::printf("Result: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
