#include "plugins/dfa_plugin.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float dfa_to_float(T v);

template <>
__device__ __forceinline__ float dfa_to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float dfa_to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T dfa_from_float(float v);

template <>
__device__ __forceinline__ float dfa_from_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half dfa_from_float<__half>(float v) {
    return __float2half_rn(v);
}

// Warp-coalesced, atomic-free Deformable Feature Aggregation kernel.
// Grid:  (ceil(num_embeds / 256), batch_size * num_anchors)
// Block: (256)
// Every warp of 32 threads handles 32 consecutive channels of the EXACT SAME
// (batch, anchor), sharing identical (loc_w, loc_h) OOB branches and weight
// reads while issuing 100% coalesced 32-lane global loads from mc_ms_feat.
// Zero atomicAdd contention, zero cudaMemsetAsync overhead, deterministic FP32 accum.
template <typename T>
__global__ void deformable_aggregation_coalesced_kernel(
    const T* __restrict__ mc_ms_feat,           // [B, num_feat, num_embeds]
    const int32_t* __restrict__ spatial_shape,  // [num_cams, num_levels, 2]
    const int32_t* __restrict__ scale_start,    // [num_cams, num_levels]
    const T* __restrict__ sample_location,      // [B, num_anchors, num_pts, num_cams, 2]
    const T* __restrict__ weights,              // [B, num_anchors, num_pts, num_cams, num_levels, num_groups]
    T* __restrict__ output,                     // [B, num_anchors, num_embeds]
    int32_t batch_size,
    int32_t num_feat,
    int32_t num_embeds,
    int32_t num_cams,
    int32_t num_levels,
    int32_t num_anchors,
    int32_t num_pts,
    int32_t num_groups) {
    const int32_t channel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t anchor_flat = blockIdx.y;
    if (channel_idx >= num_embeds || anchor_flat >= batch_size * num_anchors) {
        return;
    }

    const int32_t batch_idx = anchor_flat / num_anchors;
    const int32_t group_dims = num_embeds / num_groups;
    const int32_t group_idx = channel_idx / group_dims;

    const int64_t batch_feat_base = static_cast<int64_t>(batch_idx) * num_feat;
    const int64_t total_feat_elems = static_cast<int64_t>(batch_size) * num_feat * num_embeds;

    const int64_t loc_anchor_base = static_cast<int64_t>(anchor_flat) * num_pts * num_cams;
    const int64_t w_anchor_base = loc_anchor_base * num_levels * num_groups + group_idx;

    float acc = 0.0f;

    for (int32_t pts_idx = 0; pts_idx < num_pts; ++pts_idx) {
        const int64_t loc_pts_base = loc_anchor_base + static_cast<int64_t>(pts_idx) * num_cams;
        const int64_t w_pts_base = w_anchor_base + static_cast<int64_t>(pts_idx) * num_cams * num_levels * num_groups;

        for (int32_t cam_idx = 0; cam_idx < num_cams; ++cam_idx) {
            const int64_t loc_off = (loc_pts_base + cam_idx) * 2;
            const float loc_w = dfa_to_float(__ldg(sample_location + loc_off));
            if (!(loc_w > 0.0f && loc_w < 1.0f)) continue;
            const float loc_h = dfa_to_float(__ldg(sample_location + loc_off + 1));
            if (!(loc_h > 0.0f && loc_h < 1.0f)) continue;

            const int64_t w_cam_base = w_pts_base + static_cast<int64_t>(cam_idx) * num_levels * num_groups;
            const int32_t cam_scale_base = cam_idx * num_levels;

            for (int32_t scale_idx = 0; scale_idx < num_levels; ++scale_idx) {
                const int32_t cs_idx = cam_scale_base + scale_idx;
                const int32_t start_idx = __ldg(scale_start + cs_idx);
                const int32_t h = __ldg(spatial_shape + (cs_idx << 1));
                const int32_t w = __ldg(spatial_shape + (cs_idx << 1) + 1);
                if (h <= 0 || w <= 0 || start_idx < 0 || start_idx >= num_feat) continue;

                const float h_im = loc_h * static_cast<float>(h) - 0.5f;
                const float w_im = loc_w * static_cast<float>(w) - 0.5f;
                if (!(h_im > -1.0f && w_im > -1.0f && h_im < static_cast<float>(h) && w_im < static_cast<float>(w))) {
                    continue;
                }

                const int32_t h_low = static_cast<int32_t>(floorf(h_im));
                const int32_t w_low = static_cast<int32_t>(floorf(w_im));
                const int32_t h_high = h_low + 1;
                const int32_t w_high = w_low + 1;

                const float lh = h_im - static_cast<float>(h_low);
                const float lw = w_im - static_cast<float>(w_low);
                const float hh = 1.0f - lh;
                const float hw = 1.0f - lw;

                const int64_t base_ptr = (batch_feat_base + start_idx) * num_embeds + channel_idx;
                const int64_t w_stride = num_embeds;
                const int64_t h_stride = static_cast<int64_t>(w) * w_stride;
                const int64_t h_low_off = static_cast<int64_t>(h_low) * h_stride;
                const int64_t h_high_off = h_low_off + h_stride;
                const int64_t w_low_off = static_cast<int64_t>(w_low) * w_stride;
                const int64_t w_high_off = w_low_off + w_stride;

                float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f;
                if (h_low >= 0 && h_low < h) {
                    if (w_low >= 0 && w_low < w) {
                        const int64_t p1 = base_ptr + h_low_off + w_low_off;
                        if (p1 >= 0 && p1 < total_feat_elems) v1 = dfa_to_float(__ldg(mc_ms_feat + p1));
                    }
                    if (w_high >= 0 && w_high < w) {
                        const int64_t p2 = base_ptr + h_low_off + w_high_off;
                        if (p2 >= 0 && p2 < total_feat_elems) v2 = dfa_to_float(__ldg(mc_ms_feat + p2));
                    }
                }
                if (h_high >= 0 && h_high < h) {
                    if (w_low >= 0 && w_low < w) {
                        const int64_t p3 = base_ptr + h_high_off + w_low_off;
                        if (p3 >= 0 && p3 < total_feat_elems) v3 = dfa_to_float(__ldg(mc_ms_feat + p3));
                    }
                    if (w_high >= 0 && w_high < w) {
                        const int64_t p4 = base_ptr + h_high_off + w_high_off;
                        if (p4 >= 0 && p4 < total_feat_elems) v4 = dfa_to_float(__ldg(mc_ms_feat + p4));
                    }
                }

                const float val = (hh * hw) * v1 + (hh * lw) * v2 + (lh * hw) * v3 + (lh * lw) * v4;
                const float wt = dfa_to_float(__ldg(weights + w_cam_base + static_cast<int64_t>(scale_idx) * num_groups));
                acc = fmaf(val, wt, acc);
            }
        }
    }

    output[static_cast<int64_t>(anchor_flat) * num_embeds + channel_idx] = dfa_from_float<T>(acc);
}

}  // namespace

void launch_deformable_aggregation_fp32(
    const float* value,
    const int32_t* spatial_shapes,
    const int32_t* scale_start_index,
    const float* sampling_location,
    const float* weights,
    float* output,
    int32_t batch_size,
    int32_t num_feat,
    int32_t num_embeds,
    int32_t num_cams,
    int32_t num_levels,
    int32_t num_anchors,
    int32_t num_pts,
    int32_t num_groups,
    cudaStream_t stream) {
    constexpr int32_t kThreads = 256;
    dim3 block(kThreads);
    dim3 grid((num_embeds + kThreads - 1) / kThreads, batch_size * num_anchors);
    deformable_aggregation_coalesced_kernel<float><<<grid, block, 0, stream>>>(
        value, spatial_shapes, scale_start_index, sampling_location, weights, output,
        batch_size, num_feat, num_embeds, num_cams, num_levels, num_anchors, num_pts, num_groups);
}

void launch_deformable_aggregation_fp16(
    const void* value,
    const int32_t* spatial_shapes,
    const int32_t* scale_start_index,
    const void* sampling_location,
    const void* weights,
    void* output,
    int32_t batch_size,
    int32_t num_feat,
    int32_t num_embeds,
    int32_t num_cams,
    int32_t num_levels,
    int32_t num_anchors,
    int32_t num_pts,
    int32_t num_groups,
    cudaStream_t stream) {
    constexpr int32_t kThreads = 256;
    dim3 block(kThreads);
    dim3 grid((num_embeds + kThreads - 1) / kThreads, batch_size * num_anchors);
    deformable_aggregation_coalesced_kernel<__half><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(value),
        spatial_shapes,
        scale_start_index,
        reinterpret_cast<const __half*>(sampling_location),
        reinterpret_cast<const __half*>(weights),
        reinterpret_cast<__half*>(output),
        batch_size, num_feat, num_embeds, num_cams, num_levels, num_anchors, num_pts, num_groups);
}
