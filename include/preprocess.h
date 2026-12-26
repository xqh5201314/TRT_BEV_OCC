#ifndef __PREPROCESS_H__
#define __PREPROCESS_H__

#include <cstdint>
#include "common.h"

void convert_RGBHWC_to_BGRCHW(uchar *input, uchar *output,
                              int channels, int height, int width,
                              cudaStream_t stream = 0);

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

// Device-resident per-camera descriptor for zero-copy vehicle sensor ingress
struct SensorBatchInput {
    PixelFormat format = PixelFormat::kBGRPlanar;
    int num_cams = 6;
    int src_h = 900;
    int src_w = 1600;
    int src_y_offset = 0;  // Non-zero when top rows were skipped (ROI JPEG decode)

    // Per-camera GPU pointers (or plane0=Y, plane1=UV for NV12).
    // If plane0[k] == nullptr for k > 0 and format == kBGRPlanar, assumes contiguous [N,3,H,W] at plane0[0].
    const uint8_t* plane0[kMaxSensorCams] = {nullptr};
    const uint8_t* plane1[kMaxSensorCams] = {nullptr};
    int pitch0[kMaxSensorCams] = {0};  // Row stride in bytes (0 = tight default)
    int pitch1[kMaxSensorCams] = {0};  // UV row stride in bytes for NV12 (0 = tight default)

    // 1 = camera valid, 0 = dropped/offline camera (outputs normalized 0.0 cleanly)
    uint8_t valid_mask[kMaxSensorCams] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

    // Optional precomputed per-output-pixel source coordinate LUT on GPU:
    // shape [num_cams, dst_h, dst_w, 2] storing (src_x, src_y) float32 pairs.
    // Fuses camera lens undistortion (Brown-Conrady / Kannala-Brandt fisheye) + resize + crop in 1 kernel!
    const float* undistort_lut_xy = nullptr;
};

class PreprocessGPU {
public:
    PreprocessGPU(
        const int n_img, const int src_img_h, const int src_img_w,
        const int dst_img_h, const int dst_img_w, const int type_int,
        const float *mean_cpu, const float *std_cpu,
        const float offset_h, const float offset_w, const float resize_radio,
        const SamplingMode sampling_mode = SamplingMode::kBilinear
    );

    void DoPreprocess(const uchar *inputs);
    void DoPreprocess(const uchar *inputs, void *outputs, cudaStream_t stream = 0, int src_y_offset = 0);

    // Production zero-copy sensor ingress supporting NV12 / UYVY / BGR / RGB / RGBA + valid_mask + undistort LUT
    void DoPreprocessSensor(const SensorBatchInput &batch, void *outputs, cudaStream_t stream = 0);

    ~PreprocessGPU();

public:
    float* mean = nullptr;
    float* std = nullptr;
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
    float* imgs_dev_processed = nullptr;
};

#endif
