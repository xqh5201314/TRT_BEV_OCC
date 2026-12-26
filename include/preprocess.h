#pragma once

#include <cstdint>
#include "common.h"
#include "status.h"

void convert_RGBHWC_to_BGRCHW_batch(const uchar *input, uchar *output,
                                    int n_img, int height, int width,
                                    cudaStream_t stream = 0);

void pack_int32_to_uint8(const int *src, uint8_t *dst, int n, cudaStream_t stream = 0);

enum class SamplingMode : int32_t {
    kNearest = 0,
    kBilinear = 1,
};

enum class PixelFormat : int32_t {
    kBGRPlanar = 0,       // Contiguous [N, 3, H, W] BGR uint8 (default JPEG decoder output)
    kBGRInterleaved = 1,  // Per-cam [H, W, 3] BGR uint8 (OpenCV / HWC)
    kRGBInterleaved = 2,  // Per-cam [H, W, 3] RGB uint8
    kRGBAInterleaved = 3, // Per-cam [H, W, 4] RGBA uint8 (EGLImage / ISP)
    kNV12 = 4,            // Per-cam Y [H, W] + interleaved UV [H/2, W] (GMSL / Orin NvBufSurface / V4L2)
    kUYVY = 5,            // Per-cam packed YUV422 [H, W*2] U0 Y0 V0 Y1 (GMSL2 camera stream)
};

constexpr int kMaxSensorCams = 12;

struct SensorBatchInput {
    PixelFormat format = PixelFormat::kBGRPlanar;
    int num_cams = 6;
    int src_h = 900;
    int src_w = 1600;
    int src_y_offset = 0;

    const uint8_t* plane0[kMaxSensorCams] = {nullptr};
    const uint8_t* plane1[kMaxSensorCams] = {nullptr};
    int pitch0[kMaxSensorCams] = {0};
    int pitch1[kMaxSensorCams] = {0};

    uint8_t valid_mask[kMaxSensorCams] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const float* undistort_lut_xy = nullptr;
};

class PreprocessGPU {
public:
    PreprocessGPU(
        const int n_img, const int src_img_h, const int src_img_w,
        const int dst_img_h, const int dst_img_w, const int type_int,
        const float *mean_cpu, const float *std_cpu,
        const float offset_h, const float offset_w, const float resize_radio,
        const SamplingMode sampling_mode = SamplingMode::kBilinear,
        const bool to_rgb = false
    );

    trt_bev_occ::Status DoPreprocess(const uchar *inputs, void *outputs,
                                     cudaStream_t stream = 0, int src_y_offset = 0);

    trt_bev_occ::Status DoPreprocessSensor(const SensorBatchInput &batch, void *outputs,
                                           cudaStream_t stream = 0);

    ~PreprocessGPU() = default;

public:
    float mean_host[3];
    float std_host[3];
    int n_img;
    int src_img_h;
    int src_img_w;
    int dst_img_h;
    int dst_img_w;
    int type_int;
    float offset_h;
    float offset_w;
    float resize_radio;
    SamplingMode sampling_mode;
    bool to_rgb = false;
};
