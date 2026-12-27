#include "plugins/dcnv2_plugin.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half_rn(v);
}

// Batched channel-tiled modulated deformable im2col:
//   data_im     : [B, C_in, H_in, W_in]
//   data_offset : [B, 2 * deform_groups * kH * kW, H_out, W_out]
//   data_mask   : [B, deform_groups * kH * kW, H_out, W_out]
//   data_col    : [B, C_in * kH * kW, H_out * W_out]
//
// Each thread computes (offset, mask, floor, bilinear weights * mask, 4 pixel offsets)
// ONCE per (batch, deform_group, kernel_tap, h_out, w_out) and streams across C_TILE=32
// channels within the same deform group — cutting redundant offset/mask reads & coordinate
// arithmetic by 32x while keeping 100% coalesced reads/writes along w_out!
template <typename T, int32_t C_TILE>
__global__ void modulated_deformable_im2col_batched_tiled_kernel(
    const T* __restrict__ data_im,
    const T* __restrict__ data_offset,
    const T* __restrict__ data_mask,
    T* __restrict__ data_col,
    int32_t batch,
    int32_t channels,
    int32_t height_in,
    int32_t width_in,
    int32_t height_out,
    int32_t width_out,
    int32_t kernel_h,
    int32_t kernel_w,
    int32_t pad_h,
    int32_t pad_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t dilation_h,
    int32_t dilation_w,
    int32_t deform_groups,
    int32_t c_per_dg,
    int32_t c_tiles_per_dg) {
    const int32_t hw_out = height_out * width_out;
    const int32_t hw = blockIdx.x * blockDim.x + threadIdx.x;
    if (hw >= hw_out) return;

    const int32_t k_area = kernel_h * kernel_w;
    const int32_t tap = blockIdx.y;
    const int32_t z = blockIdx.z;
    const int32_t tiles_per_batch = deform_groups * c_tiles_per_dg;
    const int32_t n = z / tiles_per_batch;
    if (n >= batch) return;
    const int32_t z_rem = z - n * tiles_per_batch;
    const int32_t dg = z_rem / c_tiles_per_dg;
    const int32_t tile_in_dg = z_rem - dg * c_tiles_per_dg;

    const int32_t dg_c_end = (dg + 1) * c_per_dg;
    const int32_t c_start = dg * c_per_dg + tile_in_dg * C_TILE;
    const int32_t c_end = (c_start + C_TILE < dg_c_end) ? (c_start + C_TILE) : dg_c_end;

    const int32_t h_out = hw / width_out;
    const int32_t w_out = hw - h_out * width_out;
    const int32_t ki = tap / kernel_w;
    const int32_t kj = tap - ki * kernel_w;

    const int64_t off_base = (static_cast<int64_t>(n) * deform_groups + dg) * 2 * k_area * hw_out;
    const int64_t mask_base = (static_cast<int64_t>(n) * deform_groups + dg) * k_area * hw_out;

    const float off_h = to_float(__ldg(data_offset + off_base + static_cast<int64_t>(2 * tap) * hw_out + hw));
    const float off_w = to_float(__ldg(data_offset + off_base + static_cast<int64_t>(2 * tap + 1) * hw_out + hw));
    const float m = to_float(__ldg(data_mask + mask_base + static_cast<int64_t>(tap) * hw_out + hw));

    const float h_im = static_cast<float>(h_out * stride_h - pad_h + ki * dilation_h) + off_h;
    const float w_im = static_cast<float>(w_out * stride_w - pad_w + kj * dilation_w) + off_w;

    T* col_base = data_col + (static_cast<int64_t>(n) * channels * k_area + static_cast<int64_t>(tap)) * hw_out + hw;
    const int64_t col_c_stride = static_cast<int64_t>(k_area) * hw_out;

    // Strict IEEE-754 bounds check also safely filters NaN / +/-Inf offsets to zero
    if (!(h_im > -1.0f && w_im > -1.0f &&
          h_im < static_cast<float>(height_in) && w_im < static_cast<float>(width_in))) {
        const T zero_val = from_float<T>(0.0f);
        #pragma unroll 4
        for (int32_t c = c_start; c < c_end; ++c) {
            col_base[static_cast<int64_t>(c) * col_c_stride] = zero_val;
        }
        return;
    }

    const int32_t h_low = static_cast<int32_t>(floorf(h_im));
    const int32_t w_low = static_cast<int32_t>(floorf(w_im));
    const int32_t h_high = h_low + 1;
    const int32_t w_high = w_low + 1;

    const float lh = h_im - static_cast<float>(h_low);
    const float lw = w_im - static_cast<float>(w_low);
    const float hh = 1.0f - lh;
    const float hw_w = 1.0f - lw;

    const bool hl_ok = (h_low >= 0 && h_low < height_in);
    const bool hh_ok = (h_high >= 0 && h_high < height_in);
    const bool wl_ok = (w_low >= 0 && w_low < width_in);
    const bool wh_ok = (w_high >= 0 && w_high < width_in);

    const bool v1_ok = hl_ok && wl_ok;
    const bool v2_ok = hl_ok && wh_ok;
    const bool v3_ok = hh_ok && wl_ok;
    const bool v4_ok = hh_ok && wh_ok;

    // Pre-multiply modulation mask into bilinear weights once for all C_TILE channels
    const float w1 = (hh * hw_w) * m;
    const float w2 = (hh * lw) * m;
    const float w3 = (lh * hw_w) * m;
    const float w4 = (lh * lw) * m;

    const int32_t o1 = v1_ok ? (h_low * width_in + w_low) : 0;
    const int32_t o2 = v2_ok ? (h_low * width_in + w_high) : 0;
    const int32_t o3 = v3_ok ? (h_high * width_in + w_low) : 0;
    const int32_t o4 = v4_ok ? (h_high * width_in + w_high) : 0;

    const int64_t hw_in = static_cast<int64_t>(height_in) * width_in;
    const T* im_n = data_im + static_cast<int64_t>(n) * channels * hw_in;

    #pragma unroll 4
    for (int32_t c = c_start; c < c_end; ++c) {
        const T* im_c = im_n + static_cast<int64_t>(c) * hw_in;
        float acc = 0.0f;
        if (v1_ok) acc = fmaf(w1, to_float(__ldg(im_c + o1)), acc);
        if (v2_ok) acc = fmaf(w2, to_float(__ldg(im_c + o2)), acc);
        if (v3_ok) acc = fmaf(w3, to_float(__ldg(im_c + o3)), acc);
        if (v4_ok) acc = fmaf(w4, to_float(__ldg(im_c + o4)), acc);
        col_base[static_cast<int64_t>(c) * col_c_stride] = from_float<T>(acc);
    }
}

template <typename T>
__global__ void dcn_add_bias_kernel(
    T* __restrict__ output,
    const T* __restrict__ bias,
    int32_t batch_size,
    int32_t out_channels,
    int32_t spatial_size) {
    const int64_t total = static_cast<int64_t>(batch_size) * out_channels * spatial_size;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int32_t c = static_cast<int32_t>((idx / spatial_size) % out_channels);
    const float v = to_float(output[idx]) + to_float(__ldg(bias + c));
    output[idx] = from_float<T>(v);
}

template <typename T>
void launch_im2col_batched_impl(
    const T* data_im,
    const T* data_offset,
    const T* data_mask,
    T* data_col,
    int32_t batch,
    int32_t channels,
    int32_t height_in,
    int32_t width_in,
    int32_t height_out,
    int32_t width_out,
    int32_t kernel_h,
    int32_t kernel_w,
    int32_t pad_h,
    int32_t pad_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t dilation_h,
    int32_t dilation_w,
    int32_t deform_groups,
    cudaStream_t stream) {
    const int32_t hw_out = height_out * width_out;
    const int32_t k_area = kernel_h * kernel_w;
    if (batch <= 0 || channels <= 0 || hw_out <= 0 || k_area <= 0) return;

    constexpr int32_t kBlock = 128;
    constexpr int32_t kCTile = 32;
    const int32_t dg = (deform_groups > 0) ? deform_groups : 1;
    const int32_t c_per_dg = channels / dg;
    const int32_t c_tiles_per_dg = (c_per_dg + kCTile - 1) / kCTile;
    const int32_t grid_z = batch * dg * c_tiles_per_dg;

    dim3 block(kBlock);
    dim3 grid((hw_out + kBlock - 1) / kBlock, k_area, grid_z);
    modulated_deformable_im2col_batched_tiled_kernel<T, kCTile><<<grid, block, 0, stream>>>(
        data_im, data_offset, data_mask, data_col,
        batch, channels, height_in, width_in, height_out, width_out,
        kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, dg, c_per_dg, c_tiles_per_dg);
}

}  // namespace

void launch_modulated_deform_im2col_batched_fp32(
    const float* data_im,
    const float* data_offset,
    const float* data_mask,
    float* data_col,
    int32_t batch,
    int32_t channels,
    int32_t height_in,
    int32_t width_in,
    int32_t height_out,
    int32_t width_out,
    int32_t kernel_h,
    int32_t kernel_w,
    int32_t pad_h,
    int32_t pad_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t dilation_h,
    int32_t dilation_w,
    int32_t deform_groups,
    cudaStream_t stream) {
    launch_im2col_batched_impl<float>(
        data_im, data_offset, data_mask, data_col,
        batch, channels, height_in, width_in, height_out, width_out,
        kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, deform_groups, stream);
}

void launch_modulated_deform_im2col_batched_fp16(
    const void* data_im,
    const void* data_offset,
    const void* data_mask,
    void* data_col,
    int32_t batch,
    int32_t channels,
    int32_t height_in,
    int32_t width_in,
    int32_t height_out,
    int32_t width_out,
    int32_t kernel_h,
    int32_t kernel_w,
    int32_t pad_h,
    int32_t pad_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t dilation_h,
    int32_t dilation_w,
    int32_t deform_groups,
    cudaStream_t stream) {
    launch_im2col_batched_impl<__half>(
        reinterpret_cast<const __half*>(data_im),
        reinterpret_cast<const __half*>(data_offset),
        reinterpret_cast<const __half*>(data_mask),
        reinterpret_cast<__half*>(data_col),
        batch, channels, height_in, width_in, height_out, width_out,
        kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, deform_groups, stream);
}

void launch_dcn_add_bias_fp32(
    float* output,
    const float* bias,
    int32_t batch_size,
    int32_t out_channels,
    int32_t spatial_size,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(batch_size) * out_channels * spatial_size;
    if (total <= 0) return;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((total + kBlock - 1) / kBlock);
    dcn_add_bias_kernel<float><<<grid, kBlock, 0, stream>>>(
        output, bias, batch_size, out_channels, spatial_size);
}

void launch_dcn_add_bias_fp16(
    void* output,
    const void* bias,
    int32_t batch_size,
    int32_t out_channels,
    int32_t spatial_size,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(batch_size) * out_channels * spatial_size;
    if (total <= 0) return;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((total + kBlock - 1) / kBlock);
    dcn_add_bias_kernel<__half><<<grid, kBlock, 0, stream>>>(
        reinterpret_cast<__half*>(output),
        reinterpret_cast<const __half*>(bias),
        batch_size, out_channels, spatial_size);
}
