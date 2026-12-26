#include "common.h"
#include "preprocess.h"
#include "nvtx_utils.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

__global__ void convert_RGBHWC_to_BGRCHW_batch_kernel(const uchar *__restrict__ input,
                                                      uchar *__restrict__ output,
                                                      int n_img, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int hw = height * width;
    int total = n_img * hw;
    if (idx < total) {
        int k = idx / hw;
        int pix = idx - k * hw;
        int src_base = (k * hw + pix) * 3;
        int dst_img_base = k * 3 * hw;
        uchar r = input[src_base + 0];
        uchar g = input[src_base + 1];
        uchar b = input[src_base + 2];
        output[dst_img_base + 0 * hw + pix] = b;
        output[dst_img_base + 1 * hw + pix] = g;
        output[dst_img_base + 2 * hw + pix] = r;
    }
}

void convert_RGBHWC_to_BGRCHW_batch(const uchar *input, uchar *output,
                                    int n_img, int height, int width,
                                    cudaStream_t stream) {
    int total = n_img * height * width;
    if (total <= 0) return;
    convert_RGBHWC_to_BGRCHW_batch_kernel<<<DIVUP(total, NUM_THREADS), NUM_THREADS, 0, stream>>>(
        input, output, n_img, height, width);
}

__global__ void pack_int32_to_uint8_vec4_kernel(const int4 *__restrict__ src,
                                                uchar4 *__restrict__ dst,
                                                int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        int4 v = src[idx];
        dst[idx] = make_uchar4(
            static_cast<uint8_t>(v.x),
            static_cast<uint8_t>(v.y),
            static_cast<uint8_t>(v.z),
            static_cast<uint8_t>(v.w));
    }
}

__global__ void pack_int32_to_uint8_scalar_kernel(const int *__restrict__ src,
                                                  uint8_t *__restrict__ dst,
                                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = static_cast<uint8_t>(src[idx]);
    }
}

void pack_int32_to_uint8(const int *src, uint8_t *dst, int n, cudaStream_t stream) {
    if (n <= 0 || !src || !dst) return;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 3) == 0) {
        int n4 = n >> 2;
        pack_int32_to_uint8_vec4_kernel<<<DIVUP(n4, NUM_THREADS), NUM_THREADS, 0, stream>>>(
            reinterpret_cast<const int4 *>(src), reinterpret_cast<uchar4 *>(dst), n4);
    } else {
        pack_int32_to_uint8_scalar_kernel<<<DIVUP(n, NUM_THREADS), NUM_THREADS, 0, stream>>>(
            src, dst, n);
    }
}

namespace {

template <typename T>
__device__ __forceinline__ T cast_from_float(float x);

template <>
__device__ __forceinline__ float cast_from_float<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __half cast_from_float<__half>(float x) {
    return __float2half_rn(x);
}

// Fast path: Contiguous BGR planar nearest (clamped OOB so stale pixels never persist)
template <typename T>
__global__ void preprocess_kernel_coalesced(const uint8_t *__restrict__ src_dev,
                                            T *__restrict__ dst_dev,
                                            int src_roi_h, int src_w,
                                            int src_y_offset,
                                            int dst_h, int dst_w,
                                            int n_img,
                                            float resize_radio,
                                            float offset_h, float offset_w,
                                            float inv_std0, float inv_std1, float inv_std2,
                                            float bias0, float bias1, float bias2) {
    int dst_hw = dst_h * dst_w;
    int total = n_img * dst_hw;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int k = idx / dst_hw;
    int rem = idx - k * dst_hw;
    int i = rem / dst_w;
    int j = rem - i * dst_w;

    int pX = static_cast<int>(roundf(static_cast<float>(i) / resize_radio + offset_h)) - src_y_offset;
    int pY = static_cast<int>(roundf(static_cast<float>(j) / resize_radio + offset_w));
    pX = max(0, min(pX, src_roi_h - 1));
    pY = max(0, min(pY, src_w - 1));

    int src_hw = src_roi_h * src_w;
    int src_base = k * 3 * src_hw + pX * src_w + pY;
    float c0 = static_cast<float>(__ldg(src_dev + src_base));
    float c1 = static_cast<float>(__ldg(src_dev + src_base + src_hw));
    float c2 = static_cast<float>(__ldg(src_dev + src_base + 2 * src_hw));

    int dst_base = k * 3 * dst_hw + rem;
    dst_dev[dst_base] = cast_from_float<T>(fmaf(c0, inv_std0, bias0));
    dst_dev[dst_base + dst_hw] = cast_from_float<T>(fmaf(c1, inv_std1, bias1));
    dst_dev[dst_base + 2 * dst_hw] = cast_from_float<T>(fmaf(c2, inv_std2, bias2));
}

// Fast path: Contiguous BGR planar 2x2 Bilinear (align_corners=False, 3-FMA per channel)
template <typename T>
__global__ void preprocess_kernel_bilinear_coalesced(const uint8_t *__restrict__ src_dev,
                                                     T *__restrict__ dst_dev,
                                                     int src_roi_h, int src_w,
                                                     int src_y_offset,
                                                     int dst_h, int dst_w,
                                                     int n_img,
                                                     float inv_resize,
                                                     float offset_h, float offset_w,
                                                     float inv_std0, float inv_std1, float inv_std2,
                                                     float bias0, float bias1, float bias2) {
    int dst_hw = dst_h * dst_w;
    int total = n_img * dst_hw;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int k = idx / dst_hw;
    int rem = idx - k * dst_hw;
    int i = rem / dst_w;
    int j = rem - i * dst_w;

    float fy = fmaf(static_cast<float>(i) + 0.5f, inv_resize, offset_h - 0.5f) - static_cast<float>(src_y_offset);
    float fx = fmaf(static_cast<float>(j) + 0.5f, inv_resize, offset_w - 0.5f);
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(src_roi_h - 1));
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(src_w - 1));

    int y0 = static_cast<int>(floorf(fy));
    int x0 = static_cast<int>(floorf(fx));
    int y1 = min(y0 + 1, src_roi_h - 1);
    int x1 = min(x0 + 1, src_w - 1);
    float wy = fy - static_cast<float>(y0);
    float wx = fx - static_cast<float>(x0);

    int src_hw = src_roi_h * src_w;
    int c0_base = k * 3 * src_hw;
    int r0 = y0 * src_w;
    int r1 = y1 * src_w;

    {
        const uint8_t *p = src_dev + c0_base;
        float p00 = static_cast<float>(__ldg(p + r0 + x0));
        float p01 = static_cast<float>(__ldg(p + r0 + x1));
        float p10 = static_cast<float>(__ldg(p + r1 + x0));
        float p11 = static_cast<float>(__ldg(p + r1 + x1));
        float top = fmaf(wx, p01 - p00, p00);
        float bot = fmaf(wx, p11 - p10, p10);
        dst_dev[k * 3 * dst_hw + rem] = cast_from_float<T>(fmaf(fmaf(wy, bot - top, top), inv_std0, bias0));
    }
    {
        const uint8_t *p = src_dev + c0_base + src_hw;
        float p00 = static_cast<float>(__ldg(p + r0 + x0));
        float p01 = static_cast<float>(__ldg(p + r0 + x1));
        float p10 = static_cast<float>(__ldg(p + r1 + x0));
        float p11 = static_cast<float>(__ldg(p + r1 + x1));
        float top = fmaf(wx, p01 - p00, p00);
        float bot = fmaf(wx, p11 - p10, p10);
        dst_dev[k * 3 * dst_hw + dst_hw + rem] = cast_from_float<T>(fmaf(fmaf(wy, bot - top, top), inv_std1, bias1));
    }
    {
        const uint8_t *p = src_dev + c0_base + 2 * src_hw;
        float p00 = static_cast<float>(__ldg(p + r0 + x0));
        float p01 = static_cast<float>(__ldg(p + r0 + x1));
        float p10 = static_cast<float>(__ldg(p + r1 + x0));
        float p11 = static_cast<float>(__ldg(p + r1 + x1));
        float top = fmaf(wx, p01 - p00, p00);
        float bot = fmaf(wx, p11 - p10, p10);
        dst_dev[k * 3 * dst_hw + 2 * dst_hw + rem] = cast_from_float<T>(fmaf(fmaf(wy, bot - top, top), inv_std2, bias2));
    }
}

struct SensorKernelParams {
    const uint8_t* plane0[kMaxSensorCams];
    const uint8_t* plane1[kMaxSensorCams];
    int pitch0[kMaxSensorCams];
    int pitch1[kMaxSensorCams];
    uint8_t valid_mask[kMaxSensorCams];
    const float* lut_xy;
    int format;
    int bilinear;
    int src_roi_h;
    int src_w;
    int src_y_offset;
    int dst_h;
    int dst_w;
    int n_img;
    float inv_resize;
    float offset_h;
    float offset_w;
    float inv_std0, inv_std1, inv_std2;
    float bias0, bias1, bias2;
};

__device__ __forceinline__ float clamp255(float v) {
    return fminf(fmaxf(v, 0.0f), 255.0f);
}

__device__ __forceinline__ void fetch_bgr_pixel(
    int fmt, const uint8_t* p0, const uint8_t* p1, int pitch0, int pitch1,
    int src_roi_h, int x, int y, float& b, float& g, float& r) {
    if (fmt == static_cast<int>(PixelFormat::kBGRPlanar)) {
        int plane_bytes = src_roi_h * pitch0;
        int off = y * pitch0 + x;
        b = static_cast<float>(__ldg(p0 + off));
        g = static_cast<float>(__ldg(p0 + plane_bytes + off));
        r = static_cast<float>(__ldg(p0 + 2 * plane_bytes + off));
    } else if (fmt == static_cast<int>(PixelFormat::kBGRInterleaved)) {
        const uint8_t* px = p0 + y * pitch0 + x * 3;
        b = static_cast<float>(__ldg(px + 0));
        g = static_cast<float>(__ldg(px + 1));
        r = static_cast<float>(__ldg(px + 2));
    } else if (fmt == static_cast<int>(PixelFormat::kRGBInterleaved)) {
        const uint8_t* px = p0 + y * pitch0 + x * 3;
        r = static_cast<float>(__ldg(px + 0));
        g = static_cast<float>(__ldg(px + 1));
        b = static_cast<float>(__ldg(px + 2));
    } else if (fmt == static_cast<int>(PixelFormat::kRGBAInterleaved)) {
        const uint8_t* px = p0 + y * pitch0 + x * 4;
        r = static_cast<float>(__ldg(px + 0));
        g = static_cast<float>(__ldg(px + 1));
        b = static_cast<float>(__ldg(px + 2));
    } else if (fmt == static_cast<int>(PixelFormat::kNV12)) {
        float Y = static_cast<float>(__ldg(p0 + y * pitch0 + x));
        int max_uv_y = max(0, (src_roi_h >> 1) - 1);
        int uv_y = min(y >> 1, max_uv_y);
        int max_uv_x = max(0, (pitch1 - 2) & ~1);
        int uv_x = min(x & ~1, max_uv_x);
        int uv_off = uv_y * pitch1 + uv_x;
        float U = static_cast<float>(__ldg(p1 + uv_off + 0)) - 128.0f;
        float V = static_cast<float>(__ldg(p1 + uv_off + 1)) - 128.0f;
        r = clamp255(fmaf(1.402f, V, Y));
        g = clamp255(fmaf(-0.344136f, U, fmaf(-0.714136f, V, Y)));
        b = clamp255(fmaf(1.772f, U, Y));
    } else {
        // kUYVY: macro-pixel [U0, Y0, V0, Y1] — clamped safely even on odd src_w
        int max_pair = max(0, pitch0 - 4);
        int pair_x = min((x >> 1) * 4, max_pair);
        const uint8_t* mp = p0 + y * pitch0 + pair_x;
        float U = static_cast<float>(__ldg(mp + 0)) - 128.0f;
        float Y = static_cast<float>(__ldg(mp + ((x & 1) ? 3 : 1)));
        float V = static_cast<float>(__ldg(mp + 2)) - 128.0f;
        r = clamp255(fmaf(1.402f, V, Y));
        g = clamp255(fmaf(-0.344136f, U, fmaf(-0.714136f, V, Y)));
        b = clamp255(fmaf(1.772f, U, Y));
    }
}

template <typename T>
__global__ void preprocess_sensor_kernel(SensorKernelParams P, T* __restrict__ dst_dev) {
    int dst_hw = P.dst_h * P.dst_w;
    int total = P.n_img * dst_hw;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int k = idx / dst_hw;
    int rem = idx - k * dst_hw;
    int dst_base = k * 3 * dst_hw + rem;

    const bool missing_uv = (P.format == static_cast<int>(PixelFormat::kNV12) && P.plane1[k] == nullptr);
    if (!P.valid_mask[k] || P.plane0[k] == nullptr || missing_uv) {
        T z = cast_from_float<T>(0.0f);
        dst_dev[dst_base] = z;
        dst_dev[dst_base + dst_hw] = z;
        dst_dev[dst_base + 2 * dst_hw] = z;
        return;
    }

    int i = rem / P.dst_w;
    int j = rem - i * P.dst_w;

    float fx, fy;
    if (P.lut_xy != nullptr) {
        int lut_idx = (k * dst_hw + rem) * 2;
        fx = __ldg(P.lut_xy + lut_idx + 0);
        fy = __ldg(P.lut_xy + lut_idx + 1) - static_cast<float>(P.src_y_offset);
        // Negated valid range check catches NaN and +/-Inf safely under IEEE 754!
        if (!(fx >= 0.0f && fy >= 0.0f &&
              fx <= static_cast<float>(P.src_w - 1) &&
              fy <= static_cast<float>(P.src_roi_h - 1))) {
            T z = cast_from_float<T>(0.0f);
            dst_dev[dst_base] = z;
            dst_dev[dst_base + dst_hw] = z;
            dst_dev[dst_base + 2 * dst_hw] = z;
            return;
        }
    } else if (P.bilinear) {
        fy = fmaf(static_cast<float>(i) + 0.5f, P.inv_resize, P.offset_h - 0.5f) - static_cast<float>(P.src_y_offset);
        fx = fmaf(static_cast<float>(j) + 0.5f, P.inv_resize, P.offset_w - 0.5f);
        fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(P.src_roi_h - 1));
        fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(P.src_w - 1));
    } else {
        fy = roundf(static_cast<float>(i) * P.inv_resize + P.offset_h) - static_cast<float>(P.src_y_offset);
        fx = roundf(static_cast<float>(j) * P.inv_resize + P.offset_w);
        fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(P.src_roi_h - 1));
        fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(P.src_w - 1));
    }

    const uint8_t* p0 = P.plane0[k];
    const uint8_t* p1 = P.plane1[k];
    int pitch0 = P.pitch0[k];
    int pitch1 = P.pitch1[k];

    float c0, c1, c2;
    if (P.bilinear) {
        int x0 = static_cast<int>(floorf(fx));
        int y0 = static_cast<int>(floorf(fy));
        int x1 = min(x0 + 1, P.src_w - 1);
        int y1 = min(y0 + 1, P.src_roi_h - 1);
        float wx = fx - static_cast<float>(x0);
        float wy = fy - static_cast<float>(y0);

        float b00, g00, r00, b01, g01, r01, b10, g10, r10, b11, g11, r11;
        fetch_bgr_pixel(P.format, p0, p1, pitch0, pitch1, P.src_roi_h, x0, y0, b00, g00, r00);
        fetch_bgr_pixel(P.format, p0, p1, pitch0, pitch1, P.src_roi_h, x1, y0, b01, g01, r01);
        fetch_bgr_pixel(P.format, p0, p1, pitch0, pitch1, P.src_roi_h, x0, y1, b10, g10, r10);
        fetch_bgr_pixel(P.format, p0, p1, pitch0, pitch1, P.src_roi_h, x1, y1, b11, g11, r11);

        c0 = fmaf(wy, fmaf(wx, b11 - b10, b10) - fmaf(wx, b01 - b00, b00), fmaf(wx, b01 - b00, b00));
        c1 = fmaf(wy, fmaf(wx, g11 - g10, g10) - fmaf(wx, g01 - g00, g00), fmaf(wx, g01 - g00, g00));
        c2 = fmaf(wy, fmaf(wx, r11 - r10, r10) - fmaf(wx, r01 - r00, r00), fmaf(wx, r01 - r00, r00));
    } else {
        int ix = max(0, min(static_cast<int>(roundf(fx)), P.src_w - 1));
        int iy = max(0, min(static_cast<int>(roundf(fy)), P.src_roi_h - 1));
        fetch_bgr_pixel(P.format, p0, p1, pitch0, pitch1, P.src_roi_h, ix, iy, c0, c1, c2);
    }

    dst_dev[dst_base] = cast_from_float<T>(fmaf(c0, P.inv_std0, P.bias0));
    dst_dev[dst_base + dst_hw] = cast_from_float<T>(fmaf(c1, P.inv_std1, P.bias1));
    dst_dev[dst_base + 2 * dst_hw] = cast_from_float<T>(fmaf(c2, P.inv_std2, P.bias2));
}

}  // namespace

PreprocessGPU::PreprocessGPU(
    const int n_img, const int src_img_h, const int src_img_w,
    const int dst_img_h, const int dst_img_w, const int type_int,
    const float *mean_cpu, const float *std_cpu,
    const float offset_h, const float offset_w, const float resize_radio,
    const SamplingMode sampling_mode
) :
    n_img(n_img),
    src_img_h(src_img_h),
    src_img_w(src_img_w),
    dst_img_h(dst_img_h),
    dst_img_w(dst_img_w),
    type_int(type_int),
    offset_h(offset_h),
    offset_w(offset_w),
    resize_radio(resize_radio),
    sampling_mode(sampling_mode)
{
    for (int i = 0; i < 3; ++i) {
        mean_host[i] = mean_cpu[i];
        std_host[i] = std_cpu[i];
    }
}

trt_bev_occ::Status PreprocessGPU::DoPreprocess(const uchar *inputs, void *outputs,
                                                cudaStream_t stream, int src_y_offset) {
    TRT_NVTX_SCOPE_COLOR("PreprocessGPU", 0xFF34A853u);
    if (!inputs || !outputs) {
        return trt_bev_occ::Status::InvalidArgument("PreprocessGPU::DoPreprocess null input/output pointer");
    }
    int total = dst_img_h * dst_img_w * n_img;
    dim3 grid(DIVUP(total, NUM_THREADS));
    dim3 block(NUM_THREADS);

    int safe_y_off = (src_y_offset > 0 && src_y_offset < src_img_h) ? src_y_offset : 0;
    int src_roi_h = src_img_h - safe_y_off;

    float inv_resize = 1.0f / resize_radio;
    float inv_std0 = 1.0f / std_host[0];
    float inv_std1 = 1.0f / std_host[1];
    float inv_std2 = 1.0f / std_host[2];
    float bias0 = -mean_host[0] * inv_std0;
    float bias1 = -mean_host[1] * inv_std1;
    float bias2 = -mean_host[2] * inv_std2;

    int DataType_kFLOAT_int = int(nvinfer1::DataType::kFLOAT);
    int DataType_kHALF_int = int(nvinfer1::DataType::kHALF);

    if (sampling_mode == SamplingMode::kBilinear) {
        if (type_int == DataType_kFLOAT_int) {
            preprocess_kernel_bilinear_coalesced<float><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(inputs),
                reinterpret_cast<float *>(outputs),
                src_roi_h, src_img_w, safe_y_off, dst_img_h, dst_img_w, n_img,
                inv_resize, offset_h, offset_w,
                inv_std0, inv_std1, inv_std2,
                bias0, bias1, bias2);
        } else if (type_int == DataType_kHALF_int) {
            preprocess_kernel_bilinear_coalesced<__half><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(inputs),
                reinterpret_cast<__half *>(outputs),
                src_roi_h, src_img_w, safe_y_off, dst_img_h, dst_img_w, n_img,
                inv_resize, offset_h, offset_w,
                inv_std0, inv_std1, inv_std2,
                bias0, bias1, bias2);
        } else {
            return trt_bev_occ::Status::InvalidArgument("Unsupported preprocess output dtype: " + std::to_string(type_int));
        }
    } else {
        if (type_int == DataType_kFLOAT_int) {
            preprocess_kernel_coalesced<float><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(inputs),
                reinterpret_cast<float *>(outputs),
                src_roi_h, src_img_w, safe_y_off, dst_img_h, dst_img_w, n_img,
                resize_radio, offset_h, offset_w,
                inv_std0, inv_std1, inv_std2,
                bias0, bias1, bias2);
        } else if (type_int == DataType_kHALF_int) {
            preprocess_kernel_coalesced<__half><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint8_t *>(inputs),
                reinterpret_cast<__half *>(outputs),
                src_roi_h, src_img_w, safe_y_off, dst_img_h, dst_img_w, n_img,
                resize_radio, offset_h, offset_w,
                inv_std0, inv_std1, inv_std2,
                bias0, bias1, bias2);
        } else {
            return trt_bev_occ::Status::InvalidArgument("Unsupported preprocess output dtype: " + std::to_string(type_int));
        }
    }
    TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());
    return trt_bev_occ::Status::Ok();
}

trt_bev_occ::Status PreprocessGPU::DoPreprocessSensor(const SensorBatchInput &batch, void *outputs,
                                                      cudaStream_t stream) {
    TRT_NVTX_SCOPE_COLOR("PreprocessGPU::Sensor", 0xFF34A853u);
    if (!outputs) {
        return trt_bev_occ::Status::InvalidArgument("PreprocessGPU::DoPreprocessSensor null output pointer");
    }
    if (batch.num_cams <= 0 || batch.num_cams > n_img || batch.num_cams > kMaxSensorCams) {
        return trt_bev_occ::Status::InvalidArgument(
            "PreprocessGPU: invalid num_cams=" + std::to_string(batch.num_cams) +
            " (engine expects <= " + std::to_string(n_img) + ")");
    }
    int fmt_int = static_cast<int>(batch.format);
    if (fmt_int < 0 || fmt_int > static_cast<int>(PixelFormat::kUYVY)) {
        return trt_bev_occ::Status::InvalidArgument("PreprocessGPU: invalid PixelFormat");
    }

    int sh = (batch.src_h > 0) ? batch.src_h : src_img_h;
    int sw = (batch.src_w > 0) ? batch.src_w : src_img_w;
    if (sh <= 0 || sw <= 0) {
        return trt_bev_occ::Status::InvalidArgument("PreprocessGPU: invalid src_h/src_w");
    }
    if (batch.src_y_offset < 0 || batch.src_y_offset >= sh) {
        return trt_bev_occ::Status::InvalidArgument("PreprocessGPU: src_y_offset out of range");
    }
    int safe_y_off = batch.src_y_offset;
    int src_roi_h = sh - safe_y_off;

    // Fast path ONLY when contiguous BGRPlanar matches configured dimensions & all cameras valid
    bool all_valid = true;
    bool contiguous_bgr = (batch.format == PixelFormat::kBGRPlanar &&
                           batch.undistort_lut_xy == nullptr &&
                           batch.plane0[0] != nullptr);
    for (int k = 0; k < batch.num_cams; ++k) {
        if (!batch.valid_mask[k]) all_valid = false;
        if (k > 0 && batch.plane0[k] != nullptr) contiguous_bgr = false;
        if (batch.pitch0[k] != 0 && batch.pitch0[k] != sw) contiguous_bgr = false;
    }
    if (contiguous_bgr && all_valid && batch.num_cams == n_img && sw == src_img_w && sh == src_img_h) {
        return DoPreprocess(batch.plane0[0], outputs, stream, safe_y_off);
    }

    SensorKernelParams P{};
    P.format = fmt_int;
    P.bilinear = (sampling_mode == SamplingMode::kBilinear) ? 1 : 0;
    P.src_roi_h = src_roi_h;
    P.src_w = sw;
    P.src_y_offset = safe_y_off;
    P.dst_h = dst_img_h;
    P.dst_w = dst_img_w;
    P.n_img = n_img;  // Always process all n_img slots so partial batches cleanly zero tail slots!
    P.inv_resize = 1.0f / resize_radio;
    P.offset_h = offset_h;
    P.offset_w = offset_w;
    P.inv_std0 = 1.0f / std_host[0];
    P.inv_std1 = 1.0f / std_host[1];
    P.inv_std2 = 1.0f / std_host[2];
    P.bias0 = -mean_host[0] * P.inv_std0;
    P.bias1 = -mean_host[1] * P.inv_std1;
    P.bias2 = -mean_host[2] * P.inv_std2;
    P.lut_xy = batch.undistort_lut_xy;

    int default_pitch0 = sw;
    if (batch.format == PixelFormat::kBGRInterleaved || batch.format == PixelFormat::kRGBInterleaved) {
        default_pitch0 = sw * 3;
    } else if (batch.format == PixelFormat::kRGBAInterleaved) {
        default_pitch0 = sw * 4;
    } else if (batch.format == PixelFormat::kUYVY) {
        default_pitch0 = sw * 2;
    }

    for (int k = 0; k < n_img; ++k) {
        if (k >= batch.num_cams) {
            P.valid_mask[k] = 0;
            P.plane0[k] = nullptr;
            P.plane1[k] = nullptr;
            continue;
        }
        P.valid_mask[k] = batch.valid_mask[k];
        P.pitch0[k] = (batch.pitch0[k] > 0) ? batch.pitch0[k] : default_pitch0;
        P.pitch1[k] = (batch.pitch1[k] > 0) ? batch.pitch1[k] : sw;
        if (batch.plane0[k] != nullptr) {
            P.plane0[k] = batch.plane0[k];
        } else if (batch.format == PixelFormat::kBGRPlanar && batch.plane0[0] != nullptr) {
            P.plane0[k] = batch.plane0[0] + static_cast<size_t>(k) * 3 * src_roi_h * P.pitch0[0];
        } else {
            P.plane0[k] = nullptr;
        }
        if (batch.plane1[k] != nullptr) {
            P.plane1[k] = batch.plane1[k];
        } else if (batch.format == PixelFormat::kNV12 && P.plane0[k] != nullptr) {
            P.plane1[k] = P.plane0[k] + static_cast<size_t>(src_roi_h) * P.pitch0[k];
        } else {
            P.plane1[k] = nullptr;
        }
        if (P.valid_mask[k] && P.plane0[k] == nullptr) {
            return trt_bev_occ::Status::InvalidArgument(
                "PreprocessGPU: plane0[" + std::to_string(k) + "] is null while valid_mask==1");
        }
    }

    int total = dst_img_h * dst_img_w * n_img;
    dim3 grid(DIVUP(total, NUM_THREADS));
    dim3 block(NUM_THREADS);
    int DataType_kFLOAT_int = int(nvinfer1::DataType::kFLOAT);
    int DataType_kHALF_int = int(nvinfer1::DataType::kHALF);
    if (type_int == DataType_kFLOAT_int) {
        preprocess_sensor_kernel<float><<<grid, block, 0, stream>>>(P, reinterpret_cast<float*>(outputs));
    } else if (type_int == DataType_kHALF_int) {
        preprocess_sensor_kernel<__half><<<grid, block, 0, stream>>>(P, reinterpret_cast<__half*>(outputs));
    } else {
        return trt_bev_occ::Status::InvalidArgument("Unsupported preprocess output dtype: " + std::to_string(type_int));
    }
    TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());
    return trt_bev_occ::Status::Ok();
}
