#include "common.h"
#include "preprocess.h"
#include <cuda_fp16.h>
#include <fstream>

__global__ void convert_RGBHWC_to_BGRCHW_kernel(const uchar *__restrict__ input,
                                                uchar *__restrict__ output,
                                                int height, int width) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int hw = height * width;
    if (pix < hw) {
        int base = pix * 3;
        uchar r = input[base + 0];
        uchar g = input[base + 1];
        uchar b = input[base + 2];
        output[0 * hw + pix] = b;
        output[1 * hw + pix] = g;
        output[2 * hw + pix] = r;
    }
}

void convert_RGBHWC_to_BGRCHW(uchar *input, uchar *output,
                              int channels, int height, int width,
                              cudaStream_t stream) {
    (void)channels;
    int hw = height * width;
    convert_RGBHWC_to_BGRCHW_kernel<<<DIVUP(hw, NUM_THREADS), NUM_THREADS, 0, stream>>>(
        input, output, height, width);
}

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

// Coalesced GPU preprocess kernel:
// Adjacent threads map to adjacent columns j within the same camera k,
// giving 100% coalesced global writes and strong L1/L2 cache locality on reads.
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

    int dst_base = k * 3 * dst_hw + rem;
    if (pX >= 0 && pX < src_roi_h && pY >= 0 && pY < src_w) {
        int src_hw = src_roi_h * src_w;
        int src_base = k * 3 * src_hw + pX * src_w + pY;
        float c0 = static_cast<float>(__ldg(src_dev + src_base));
        float c1 = static_cast<float>(__ldg(src_dev + src_base + src_hw));
        float c2 = static_cast<float>(__ldg(src_dev + src_base + 2 * src_hw));

        dst_dev[dst_base] = cast_from_float<T>(fmaf(c0, inv_std0, bias0));
        dst_dev[dst_base + dst_hw] = cast_from_float<T>(fmaf(c1, inv_std1, bias1));
        dst_dev[dst_base + 2 * dst_hw] = cast_from_float<T>(fmaf(c2, inv_std2, bias2));
    }
}

// Coalesced GPU preprocess kernel (2x2 Bilinear, align_corners=False, exact PyTorch/OpenCV pixel-center mapping):
// Matches F.interpolate(..., mode="bilinear", align_corners=False) + crop + normalize with 3-FMA per channel.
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

    float fy = fmaf(static_cast<float>(i) + 0.5f, inv_resize, offset_h - 0.5f - static_cast<float>(src_y_offset));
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

    // Channel 0
    {
        const uint8_t *p = src_dev + c0_base;
        float p00 = static_cast<float>(__ldg(p + r0 + x0));
        float p01 = static_cast<float>(__ldg(p + r0 + x1));
        float p10 = static_cast<float>(__ldg(p + r1 + x0));
        float p11 = static_cast<float>(__ldg(p + r1 + x1));
        float top = fmaf(wx, p01 - p00, p00);
        float bot = fmaf(wx, p11 - p10, p10);
        float val = fmaf(wy, bot - top, top);
        dst_dev[k * 3 * dst_hw + rem] = cast_from_float<T>(fmaf(val, inv_std0, bias0));
    }
    // Channel 1
    {
        const uint8_t *p = src_dev + c0_base + src_hw;
        float p00 = static_cast<float>(__ldg(p + r0 + x0));
        float p01 = static_cast<float>(__ldg(p + r0 + x1));
        float p10 = static_cast<float>(__ldg(p + r1 + x0));
        float p11 = static_cast<float>(__ldg(p + r1 + x1));
        float top = fmaf(wx, p01 - p00, p00);
        float bot = fmaf(wx, p11 - p10, p10);
        float val = fmaf(wy, bot - top, top);
        dst_dev[k * 3 * dst_hw + dst_hw + rem] = cast_from_float<T>(fmaf(val, inv_std1, bias1));
    }
    // Channel 2
    {
        const uint8_t *p = src_dev + c0_base + 2 * src_hw;
        float p00 = static_cast<float>(__ldg(p + r0 + x0));
        float p01 = static_cast<float>(__ldg(p + r0 + x1));
        float p10 = static_cast<float>(__ldg(p + r1 + x0));
        float p11 = static_cast<float>(__ldg(p + r1 + x1));
        float top = fmaf(wx, p01 - p00, p00);
        float bot = fmaf(wx, p11 - p10, p10);
        float val = fmaf(wy, bot - top, top);
        dst_dev[k * 3 * dst_hw + 2 * dst_hw + rem] = cast_from_float<T>(fmaf(val, inv_std2, bias2));
    }
}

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
    CHECK_CUDA(cudaMalloc((void**)&mean, 3 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(mean, mean_cpu, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc((void**)&std, 3 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(std, std_cpu, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc((void**)&(imgs_dev_processed), n_img * dst_img_h * dst_img_w * 3 * sizeof(float)));
}

PreprocessGPU::~PreprocessGPU() {
    CHECK_CUDA(cudaFree(mean));
    CHECK_CUDA(cudaFree(std));
    CHECK_CUDA(cudaFree(imgs_dev_processed));
}

void PreprocessGPU::DoPreprocess(const uchar *inputs) {
    DoPreprocess(inputs, imgs_dev_processed, 0, 0);
}

void PreprocessGPU::DoPreprocess(const uchar *inputs, void *outputs, cudaStream_t stream, int src_y_offset) {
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

    int DataType_kFLOAT_int = int(nvinfer1::DataType::kFLOAT);  // 0
    int DataType_kHALF_int = int(nvinfer1::DataType::kHALF);    // 1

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
            printf("Unsupported preprocess output type_int=%d!\n", type_int);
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
            printf("Unsupported preprocess output type_int=%d!\n", type_int);
        }
    }
}
