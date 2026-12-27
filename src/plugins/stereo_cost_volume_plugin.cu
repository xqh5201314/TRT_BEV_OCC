#include "plugins/stereo_cost_volume_plugin.h"
#include "common.h"
#include <climits>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

using namespace nvinfer1;

static inline __device__ float to_float_cv(float x) { return x; }
static inline __device__ float to_float_cv(__half x) { return __half2float(x); }

template <typename T>
static inline __device__ T from_float_cv(float x);
template <>
inline __device__ float from_float_cv<float>(float x) { return x; }
template <>
inline __device__ __half from_float_cv<__half>(float x) { return __float2half_rn(x); }

// ---------------------------------------------------------------------------
// 32x32 Bank-Conflict-Free Dual NCHW -> NHWC Transpose
// Transposes both prev_stereo_feat and curr_stereo_feat in a single kernel launch.
// Early-exits when flag[0] == 0 so frame 0 costs ~0.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void dual_nchw_to_nhwc_kernel(
    int N, int C, int HW,
    const T *__restrict__ prev_nchw,
    const T *__restrict__ curr_nchw,
    const int *__restrict__ flag,
    T *__restrict__ prev_nhwc,
    T *__restrict__ curr_nhwc
) {
    if (flag[0] == 0) return;

    __shared__ T tile[32][33];

    const int z = blockIdx.z;
    const bool is_curr = (z >= N);
    const int n = is_curr ? (z - N) : z;
    const T *src = (is_curr ? curr_nchw : prev_nchw) + (size_t)n * C * HW;
    T *dst = (is_curr ? curr_nhwc : prev_nhwc) + (size_t)n * HW * C;

    const int hw_base = blockIdx.x * 32;
    const int c_base = blockIdx.y * 32;
    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7

    const int hw_in = hw_base + tx;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int c_in = c_base + ty + k;
        if (c_in < C && hw_in < HW) {
            tile[ty + k][tx] = __ldg(src + (size_t)c_in * HW + hw_in);
        }
    }
    __syncthreads();

    const int c_out = c_base + tx;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int hw_out = hw_base + ty + k;
        if (hw_out < HW && c_out < C) {
            dst[(size_t)hw_out * C + c_out] = tile[tx][ty + k];
        }
    }
}

// ---------------------------------------------------------------------------
// Native Ampere half2 SIMD Vector Helpers (CHANNELS = 128 -> uint2, 256 -> uint4)
// ---------------------------------------------------------------------------
template <int CHANNELS>
struct Half2LaneVec;

template <>
struct Half2LaneVec<128> {
    using Storage = uint2;

    static __device__ __forceinline__ Storage zero() { return make_uint2(0u, 0u); }

    static __device__ __forceinline__ Storage load(const __half *pixel_ptr, int lane) {
        return __ldg(reinterpret_cast<const uint2 *>(pixel_ptr) + lane);
    }

    static __device__ __forceinline__ float l1_norm(Storage s) {
        __half2 h0 = *reinterpret_cast<const __half2 *>(&s.x);
        __half2 h1 = *reinterpret_cast<const __half2 *>(&s.y);
        __half2 acc = __hadd2(__habs2(h0), __habs2(h1));
        float2 f = __half22float2(acc);
        return f.x + f.y;
    }

    static __device__ __forceinline__ float bilinear_l1(
        Storage curr, Storage nw, Storage ne, Storage sw, Storage se,
        __half2 w_nw, __half2 w_ne, __half2 w_sw, __half2 w_se,
        int &check_is_zero
    ) {
        __half2 c0 = *reinterpret_cast<const __half2 *>(&curr.x);
        __half2 c1 = *reinterpret_cast<const __half2 *>(&curr.y);

        __half2 v0 = __hmul2(*reinterpret_cast<const __half2 *>(&nw.x), w_nw);
        __half2 v1 = __hmul2(*reinterpret_cast<const __half2 *>(&nw.y), w_nw);
        v0 = __hfma2(*reinterpret_cast<const __half2 *>(&ne.x), w_ne, v0);
        v1 = __hfma2(*reinterpret_cast<const __half2 *>(&ne.y), w_ne, v1);
        v0 = __hfma2(*reinterpret_cast<const __half2 *>(&sw.x), w_sw, v0);
        v1 = __hfma2(*reinterpret_cast<const __half2 *>(&sw.y), w_sw, v1);
        v0 = __hfma2(*reinterpret_cast<const __half2 *>(&se.x), w_se, v0);
        v1 = __hfma2(*reinterpret_cast<const __half2 *>(&se.y), w_se, v1);

        check_is_zero = (__low2float(v0) == 0.0f) ? 1 : 0;

        __half2 acc = __hadd2(__habs2(__hsub2(c0, v0)), __habs2(__hsub2(c1, v1)));
        float2 f = __half22float2(acc);
        return f.x + f.y;
    }
};

template <>
struct Half2LaneVec<256> {
    using Storage = uint4;

    static __device__ __forceinline__ Storage zero() { return make_uint4(0u, 0u, 0u, 0u); }

    static __device__ __forceinline__ Storage load(const __half *pixel_ptr, int lane) {
        return __ldg(reinterpret_cast<const uint4 *>(pixel_ptr) + lane);
    }

    static __device__ __forceinline__ float l1_norm(Storage s) {
        __half2 h0 = *reinterpret_cast<const __half2 *>(&s.x);
        __half2 h1 = *reinterpret_cast<const __half2 *>(&s.y);
        __half2 h2 = *reinterpret_cast<const __half2 *>(&s.z);
        __half2 h3 = *reinterpret_cast<const __half2 *>(&s.w);
        __half2 acc = __hadd2(__hadd2(__habs2(h0), __habs2(h1)),
                              __hadd2(__habs2(h2), __habs2(h3)));
        float2 f = __half22float2(acc);
        return f.x + f.y;
    }

    static __device__ __forceinline__ float bilinear_l1(
        Storage curr, Storage nw, Storage ne, Storage sw, Storage se,
        __half2 w_nw, __half2 w_ne, __half2 w_sw, __half2 w_se,
        int &check_is_zero
    ) {
        __half2 c0 = *reinterpret_cast<const __half2 *>(&curr.x);
        __half2 c1 = *reinterpret_cast<const __half2 *>(&curr.y);
        __half2 c2 = *reinterpret_cast<const __half2 *>(&curr.z);
        __half2 c3 = *reinterpret_cast<const __half2 *>(&curr.w);

        __half2 v0 = __hmul2(*reinterpret_cast<const __half2 *>(&nw.x), w_nw);
        __half2 v1 = __hmul2(*reinterpret_cast<const __half2 *>(&nw.y), w_nw);
        __half2 v2 = __hmul2(*reinterpret_cast<const __half2 *>(&nw.z), w_nw);
        __half2 v3 = __hmul2(*reinterpret_cast<const __half2 *>(&nw.w), w_nw);

        v0 = __hfma2(*reinterpret_cast<const __half2 *>(&ne.x), w_ne, v0);
        v1 = __hfma2(*reinterpret_cast<const __half2 *>(&ne.y), w_ne, v1);
        v2 = __hfma2(*reinterpret_cast<const __half2 *>(&ne.z), w_ne, v2);
        v3 = __hfma2(*reinterpret_cast<const __half2 *>(&ne.w), w_ne, v3);

        v0 = __hfma2(*reinterpret_cast<const __half2 *>(&sw.x), w_sw, v0);
        v1 = __hfma2(*reinterpret_cast<const __half2 *>(&sw.y), w_sw, v1);
        v2 = __hfma2(*reinterpret_cast<const __half2 *>(&sw.z), w_sw, v2);
        v3 = __hfma2(*reinterpret_cast<const __half2 *>(&sw.w), w_sw, v3);

        v0 = __hfma2(*reinterpret_cast<const __half2 *>(&se.x), w_se, v0);
        v1 = __hfma2(*reinterpret_cast<const __half2 *>(&se.y), w_se, v1);
        v2 = __hfma2(*reinterpret_cast<const __half2 *>(&se.z), w_se, v2);
        v3 = __hfma2(*reinterpret_cast<const __half2 *>(&se.w), w_se, v3);

        check_is_zero = (__low2float(v2) == 0.0f) ? 1 : 0;

        __half2 a01 = __hadd2(__habs2(__hsub2(c0, v0)), __habs2(__hsub2(c1, v1)));
        __half2 a23 = __hadd2(__habs2(__hsub2(c2, v2)), __habs2(__hsub2(c3, v3)));
        float2 f01 = __half22float2(a01);
        float2 f23 = __half22float2(a23);
        return (f01.x + f01.y) + (f23.x + f23.y);
    }
};

// ---------------------------------------------------------------------------
// v6 Bitmask-Compacted Epipolar Sweep + Exact IEEE Projection + half2 SIMD Kernel
// Supports D <= 96 (3 warp chunks of 32).
// - All 32 lanes project ALL D bins in 3 parallel iterations using exact IEEE __fdiv_rn
//   (eliminates --use_fast_math 1-ULP integer-boundary oscillation!)
// - __ballot_sync + __ffs + __clz bitmask compaction skips ALL OOB and duplicate-weight
//   bins in O(1) with zero wasted warp loop iterations!
// - Compact 4-load register cache with 1-pixel neighbor shifting along epipolar rays
// - Coalesced 8-wide output write across the 8 contiguous W pixels of each block
// ---------------------------------------------------------------------------
template <int CHANNELS>
__global__ void __launch_bounds__(256, 3) stereo_cost_volume_nhwc_v6_kernel(
    int N, int D, int H, int W,
    int tiles_x, int tiles_y, int d_stride,
    int input_h, int input_w,
    float depth_start, float depth_step,
    int sid, float log_d_start, float log_d_ratio,
    float bias,
    const __half *__restrict__ prev_nhwc,  // [N, H, W, CHANNELS]
    const __half *__restrict__ curr_nhwc,  // [N, H, W, CHANNELS]
    const float *__restrict__ curr2adj,    // [1, N, 4, 4]
    const float *__restrict__ cam_params,  // [1, N, 27]
    const int *__restrict__ flag,          // [1]
    __half *__restrict__ out_cv            // [N, D, H, W]
) {
    using Vec = Half2LaneVec<CHANNELS>;
    using Storage = typename Vec::Storage;

    extern __shared__ float smem[];
    float *s_out = smem;
    float *s_depth = smem + 8 * d_stride;

    const int tiles_per_img = tiles_x * tiles_y;
    const int blocks_per_img = tiles_per_img * 8;
    const int blk = blockIdx.x;
    const int n = blk / blocks_per_img;
    const int rem_img = blk - n * blocks_per_img;
    const int tile_idx = rem_img >> 3;
    const int row_in_tile = rem_img & 7;
    const int ty = tile_idx / tiles_x;
    const int tx = tile_idx - ty * tiles_x;

    const int h = (ty << 3) + row_in_tile;
    const int w_base = (tx << 3);
    if (h >= H) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int w = w_base + warp_id;
    const int hw = H * W;

    if (flag[0] == 0) {
        const __half zero_h = __float2half_rn(0.0f);
        const int dw = tid & 7;
        const int d0 = tid >> 3;
        const int w_out = w_base + dw;
        if (w_out < W) {
            const int rem_out = h * W + w_out;
            for (int d = d0; d < D; d += 32) {
                out_cv[((size_t)n * D + d) * hw + rem_out] = zero_h;
            }
        }
        return;
    }

    if (tid < D) {
        s_depth[tid] = (sid != 0)
            ? expf(log_d_start + ((float)tid / (float)(D - 1)) * log_d_ratio)
            : (depth_start + (float)tid * depth_step);
    }
    __syncthreads();

    float *my_out = s_out + warp_id * d_stride;

    if (w < W) {
        // 1) Parallel 32-lane exact epipolar projection across ALL D <= 96 depth bins (only 3 iters!)
        int p_cell[3];
        unsigned int p_w0[3];
        unsigned int p_w1[3];
        {
            const float *cp = cam_params + n * 27;
            const float fx = cp[0], fy = cp[1], cx = cp[2], cy = cp[3];
            const float pr00 = cp[4], pr01 = cp[5], pt0 = cp[6];
            const float pr10 = cp[7], pr11 = cp[8], pt1 = cp[9];

            const float *M = curr2adj + n * 16;
            const float R00 = M[0], R01 = M[1], R02 = M[2], mtx = M[3];
            const float R10 = M[4], R11 = M[5], R12 = M[6], mty = M[7];
            const float R20 = M[8], R21 = M[9], R22 = M[10], mtz = M[11];

            const float fx_pt = (W > 1) ? __fdiv_rn((float)w * (float)(input_w - 1), (float)(W - 1)) : 0.0f;
            const float fy_pt = (H > 1) ? __fdiv_rn((float)h * (float)(input_h - 1), (float)(H - 1)) : 0.0f;
            const float px0 = fx_pt - pt0;
            const float py0 = fy_pt - pt1;
            const float inv_det = __fdiv_rn(1.0f, pr00 * pr11 - pr01 * pr10);
            const float u_img = (pr11 * px0 - pr01 * py0) * inv_det;
            const float v_img = (-pr10 * px0 + pr00 * py0) * inv_det;
            const float ray_x = __fdiv_rn(u_img - cx, fx);
            const float ray_y = __fdiv_rn(v_img - cy, fy);

            const float rx = R00 * ray_x + R01 * ray_y + R02;
            const float ry = R10 * ray_x + R11 * ray_y + R12;
            const float rz = R20 * ray_x + R21 * ray_y + R22;

            // Exact camera-motion check: when translation is near-zero (stationary / pure rotation),
            // projection is depth-independent and needs zero fz multiplication!
            const bool zero_trans = (fabsf(mtx) + fabsf(mty) + fabsf(mtz)) < 1e-6f;
            const float Ax = pr00 * cx + pr01 * cy + pt0;
            const float Bx = pr00 * fx;
            const float Cx = pr01 * fy;
            const float Gx1 = Ax * rz + Bx * rx + Cx * ry;
            const float Gx0 = Ax * mtz + Bx * mtx + Cx * mty;

            const float Ay = pr10 * cx + pr11 * cy + pt1;
            const float By = pr10 * fx;
            const float Cy = pr11 * fy;
            const float Gy1 = Ay * rz + By * rx + Cy * ry;
            const float Gy0 = Ay * mtz + By * mtx + Cy * mty;

            const float wm1 = (float)(input_w - 1);
            const float hm1 = (float)(input_h - 1);
            const float half_Wm1 = 0.5f * (float)(W - 1);
            const float half_Hm1 = 0.5f * (float)(H - 1);

            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int d = (g << 5) + lane;
                int cell = -1;
                unsigned int w0 = 0u, w1 = 0u;
                if (d < D) {
                    const float fz = s_depth[d];
                    const float pz = zero_trans ? (fz * rz) : fmaf(fz, rz, mtz);
                    if (pz >= 1e-3f) {
                        const float gx = zero_trans ? __fdiv_rn(Gx1, rz) : __fdiv_rn(fmaf(fz, Gx1, Gx0), pz);
                        const float gy = zero_trans ? __fdiv_rn(Gy1, rz) : __fdiv_rn(fmaf(fz, Gy1, Gy0), pz);
                        const float nx = __fdiv_rn(gx, wm1) * 2.0f - 1.0f;
                        const float ny = __fdiv_rn(gy, hm1) * 2.0f - 1.0f;
                        const float ix = (nx + 1.0f) * half_Wm1;
                        const float iy = (ny + 1.0f) * half_Hm1;
                        const int ix_nw = (int)floorf(ix);
                        const int iy_nw = (int)floorf(iy);
                        if (ix_nw >= -1 && ix_nw < W && iy_nw >= -1 && iy_nw < H) {
                            cell = ((iy_nw + 1) << 16) | (ix_nw + 1);
                            const float fx_f = ix - (float)ix_nw;
                            const float fy_f = iy - (float)iy_nw;
                            const float omx = 1.0f - fx_f;
                            const float omy = 1.0f - fy_f;
                            __half2 hw0 = __floats2half2_rn(omx * omy, fx_f * omy);
                            __half2 hw1 = __floats2half2_rn(omx * fy_f, fx_f * fy_f);
                            w0 = *reinterpret_cast<unsigned int *>(&hw0);
                            w1 = *reinterpret_cast<unsigned int *>(&hw1);
                        }
                    }
                }
                p_cell[g] = cell;
                p_w0[g] = w0;
                p_w1[g] = w1;
            }
        }

        // 2) Load curr[n, h, w, :] once into packed __half2 registers
        const __half *prev_img = prev_nhwc + (size_t)n * hw * CHANNELS;
        const __half *curr_px = curr_nhwc + ((size_t)n * hw + h * W + w) * CHANNELS;
        const Storage curr_s = Vec::load(curr_px, lane);

        float curr_l1 = Vec::l1_norm(curr_s);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            curr_l1 += __shfl_down_sync(0xffffffffu, curr_l1, off);
        }
        curr_l1 = __shfl_sync(0xffffffffu, curr_l1, 0);
        const float oob_neg_cost = -(curr_l1 + bias);

        // 3) Bitmask-compacted epipolar sweep over the 3 precomputed 32-depth chunks
        int last_cell = -2;
        int last_ix = INT_MIN;
        int last_iy = INT_MIN;
        unsigned int last_w0 = 0xffffffffu;
        unsigned int last_w1 = 0xffffffffu;
        float last_neg_cost = oob_neg_cost;
        Storage reg_nw = Vec::zero();
        Storage reg_ne = Vec::zero();
        Storage reg_sw = Vec::zero();
        Storage reg_se = Vec::zero();

        auto process_chunk = [&](int g_base, int chunk_cell, unsigned int chunk_w0, unsigned int chunk_w1) {
            const int lim = min(32, D - g_base);
            const bool in_lim = (lane < lim);

            // Pre-fill OOB bins in parallel (1 single instruction for all 32 lanes!)
            if (in_lim && chunk_cell < 0) {
                my_out[g_base + lane] = oob_neg_cost;
            }

            // Detect consecutive duplicate (cell, w0, w1) bins in parallel across all 32 lanes!
            const int prev_c = __shfl_up_sync(0xffffffffu, chunk_cell, 1);
            const unsigned int prev_w0 = __shfl_up_sync(0xffffffffu, chunk_w0, 1);
            const unsigned int prev_w1 = __shfl_up_sync(0xffffffffu, chunk_w1, 1);

            const bool is_dup = in_lim && (chunk_cell >= 0) && (
                (lane == 0)
                    ? (chunk_cell == last_cell && chunk_w0 == last_w0 && chunk_w1 == last_w1)
                    : (chunk_cell == prev_c && chunk_w0 == prev_w0 && chunk_w1 == prev_w1)
            );
            const bool need_eval = in_lim && (chunk_cell >= 0) && !is_dup;
            const unsigned int orig_eval_mask = __ballot_sync(0xffffffffu, need_eval);
            const float prev_chunk_cost = last_neg_cost;

            // Compact loop: execute ONLY for unique, in-bounds depth bins!
            unsigned int mask = orig_eval_mask;
            while (mask != 0u) {
                const int s = __ffs(mask) - 1;
                mask &= (mask - 1u);

                const int cell = __shfl_sync(0xffffffffu, chunk_cell, s);
                const unsigned int w0 = __shfl_sync(0xffffffffu, chunk_w0, s);
                const unsigned int w1 = __shfl_sync(0xffffffffu, chunk_w1, s);

                if (cell != last_cell) {
                    const int ix_nw = (cell & 0xffff) - 1;
                    const int iy_nw = (cell >> 16) - 1;
                    const int ix_ne = ix_nw + 1;
                    const int iy_sw = iy_nw + 1;
                    const bool in_nw = (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W);
                    const bool in_ne = (iy_nw >= 0 && iy_nw < H && ix_ne >= 0 && ix_ne < W);
                    const bool in_sw = (iy_sw >= 0 && iy_sw < H && ix_nw >= 0 && ix_nw < W);
                    const bool in_se = (iy_sw >= 0 && iy_sw < H && ix_ne >= 0 && ix_ne < W);

                    const int dx = (last_ix == INT_MIN) ? 99 : (ix_nw - last_ix);
                    const int dy = (last_iy == INT_MIN) ? 99 : (iy_nw - last_iy);

                    Storage new_nw = reg_nw, new_ne = reg_ne, new_sw = reg_sw, new_se = reg_se;
                    bool load_nw = true, load_ne = true, load_sw = true, load_se = true;
                    if (dx == 1 && dy == 0) {
                        new_nw = reg_ne; new_sw = reg_se; load_nw = false; load_sw = false;
                    } else if (dx == -1 && dy == 0) {
                        new_ne = reg_nw; new_se = reg_sw; load_ne = false; load_se = false;
                    } else if (dx == 0 && dy == 1) {
                        new_nw = reg_sw; new_ne = reg_se; load_nw = false; load_ne = false;
                    } else if (dx == 0 && dy == -1) {
                        new_sw = reg_nw; new_se = reg_ne; load_sw = false; load_se = false;
                    }
                    if (load_nw) new_nw = in_nw ? Vec::load(prev_img + (size_t)(iy_nw * W + ix_nw) * CHANNELS, lane) : Vec::zero();
                    if (load_ne) new_ne = in_ne ? Vec::load(prev_img + (size_t)(iy_nw * W + ix_ne) * CHANNELS, lane) : Vec::zero();
                    if (load_sw) new_sw = in_sw ? Vec::load(prev_img + (size_t)(iy_sw * W + ix_nw) * CHANNELS, lane) : Vec::zero();
                    if (load_se) new_se = in_se ? Vec::load(prev_img + (size_t)(iy_sw * W + ix_ne) * CHANNELS, lane) : Vec::zero();

                    reg_nw = new_nw; reg_ne = new_ne; reg_sw = new_sw; reg_se = new_se;
                    last_cell = cell;
                    last_ix = ix_nw;
                    last_iy = iy_nw;
                }
                last_w0 = w0;
                last_w1 = w1;

                const __half2 hw0 = *reinterpret_cast<const __half2 *>(&w0);
                const __half2 hw1 = *reinterpret_cast<const __half2 *>(&w1);
                int local_zero = 0;
                float partial_cost = Vec::bilinear_l1(
                    curr_s, reg_nw, reg_ne, reg_sw, reg_se,
                    __low2half2(hw0), __high2half2(hw0),
                    __low2half2(hw1), __high2half2(hw1),
                    local_zero);
                const int inv_flag = __shfl_sync(0xffffffffu, local_zero, 31);

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    partial_cost += __shfl_down_sync(0xffffffffu, partial_cost, off);
                }
                if (lane == 0) {
                    if (bias != 0.0f && inv_flag != 0) {
                        partial_cost += bias;
                    }
                    last_neg_cost = -partial_cost;
                    my_out[g_base + s] = last_neg_cost;
                }
            }

            // Broadcast last_neg_cost from lane 0 & fill all skipped duplicate bins in parallel!
            last_neg_cost = __shfl_sync(0xffffffffu, last_neg_cost, 0);
            __syncwarp();
            if (is_dup) {
                const unsigned int prefix = orig_eval_mask & ((1u << lane) - 1u);
                my_out[g_base + lane] = (prefix != 0u) ? my_out[g_base + (31 - __clz(prefix))] : prev_chunk_cost;
            }
        };

        process_chunk(0,  p_cell[0], p_w0[0], p_w1[0]);
        if (D > 32) process_chunk(32, p_cell[1], p_w0[1], p_w1[1]);
        if (D > 64) process_chunk(64, p_cell[2], p_w0[2], p_w1[2]);

        // 4) Per-warp numerically stable softmax
        __syncwarp();
        float local_max = -1e30f;
        for (int d = lane; d < D; d += 32) {
            float val = my_out[d];
            if (val > local_max) local_max = val;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffffu, local_max, off);
            if (other > local_max) local_max = other;
        }
        const float max_val = __shfl_sync(0xffffffffu, local_max, 0);

        float local_sum = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float ex = expf(my_out[d] - max_val);
            my_out[d] = ex;
            local_sum += ex;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        const float inv_sum = 1.0f / (__shfl_sync(0xffffffffu, local_sum, 0) + 1e-12f);
        for (int d = lane; d < D; d += 32) {
            my_out[d] *= inv_sum;
        }
    }

    // 5) Coalesced 8-wide output write across the 8 contiguous W pixels of this block
    __syncthreads();
    const int dw = tid & 7;
    const int d0 = tid >> 3;
    const int w_out = w_base + dw;
    if (w_out < W) {
        const float *src_row = s_out + dw * d_stride;
        const int rem_out = h * W + w_out;
        for (int d = d0; d < D; d += 32) {
            out_cv[((size_t)n * D + d) * hw + rem_out] = __float2half_rn(src_row[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// Generic Fallback Kernel (FP32 / arbitrary C / D > 96)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void stereo_cost_volume_generic_kernel(
    int N, int C, int D, int H, int W,
    int input_h, int input_w,
    float depth_start, float depth_step,
    int sid, float log_d_start, float log_d_ratio,
    float bias,
    const T *__restrict__ prev_feat,
    const T *__restrict__ curr_feat,
    const float *__restrict__ curr2adj,
    const float *__restrict__ cam_params,
    const int *__restrict__ flag,
    T *__restrict__ out_cv
) {
    extern __shared__ float smem[];
    float *s_curr = smem;
    float *s_red = smem + C;

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int hw = H * W;
    const int n = blk / hw;
    const int rem = blk - n * hw;
    const int h = rem / W;
    const int w = rem - h * W;

    if (flag[0] == 0) {
        T zero_v = from_float_cv<T>(0.0f);
        for (int d = tid; d < D; d += blockDim.x) {
            out_cv[((size_t)n * D + d) * hw + rem] = zero_v;
        }
        return;
    }

    const T *curr_base = curr_feat + (size_t)n * C * hw + rem;
    for (int c = tid; c < C; c += blockDim.x) {
        s_curr[c] = to_float_cv(curr_base[(size_t)c * hw]);
    }
    __syncthreads();

    float neg_cost = -1e30f;
    if (tid < D) {
        const float *cp = cam_params + n * 27;
        const float fx = cp[0], fy = cp[1], cx = cp[2], cy = cp[3];
        const float pr00 = cp[4], pr01 = cp[5], pt0 = cp[6];
        const float pr10 = cp[7], pr11 = cp[8], pt1 = cp[9];

        const float *M = curr2adj + n * 16;
        const float R00 = M[0], R01 = M[1], R02 = M[2], tx = M[3];
        const float R10 = M[4], R11 = M[5], R12 = M[6], ty = M[7];
        const float R20 = M[8], R21 = M[9], R22 = M[10], tz = M[11];

        const float fx_pt = (W > 1) ? __fdiv_rn((float)w * (float)(input_w - 1), (float)(W - 1)) : 0.0f;
        const float fy_pt = (H > 1) ? __fdiv_rn((float)h * (float)(input_h - 1), (float)(H - 1)) : 0.0f;
        const float px0 = fx_pt - pt0;
        const float py0 = fy_pt - pt1;
        const float inv_det = __fdiv_rn(1.0f, pr00 * pr11 - pr01 * pr10);
        const float u_img = (pr11 * px0 - pr01 * py0) * inv_det;
        const float v_img = (-pr10 * px0 + pr00 * py0) * inv_det;
        const float ray_x = __fdiv_rn(u_img - cx, fx);
        const float ray_y = __fdiv_rn(v_img - cy, fy);
        const float rx = R00 * ray_x + R01 * ray_y + R02;
        const float ry = R10 * ray_x + R11 * ray_y + R12;
        const float rz = R20 * ray_x + R21 * ray_y + R22;

        float fz_pt = (sid != 0)
            ? expf(log_d_start + ((float)tid / (float)(D - 1)) * log_d_ratio)
            : (depth_start + (float)tid * depth_step);
        const float px_a = fz_pt * rx + tx;
        const float py_a = fz_pt * ry + ty;
        const float pz_a = fz_pt * rz + tz;

        float ix, iy;
        if (pz_a < 1e-3f) {
            ix = -2.0f * (float)W;
            iy = -2.0f * (float)H;
        } else {
            const float u_a = fx * __fdiv_rn(px_a, pz_a) + cx;
            const float v_a = fy * __fdiv_rn(py_a, pz_a) + cy;
            const float gx = pr00 * u_a + pr01 * v_a + pt0;
            const float gy = pr10 * u_a + pr11 * v_a + pt1;
            const float nx = __fdiv_rn(gx, (float)(input_w - 1)) * 2.0f - 1.0f;
            const float ny = __fdiv_rn(gy, (float)(input_h - 1)) * 2.0f - 1.0f;
            ix = (nx + 1.0f) * 0.5f * (float)(W - 1);
            iy = (ny + 1.0f) * 0.5f * (float)(H - 1);
        }

        const int ix_nw = (int)floorf(ix);
        const int iy_nw = (int)floorf(iy);
        const int ix_ne = ix_nw + 1, iy_ne = iy_nw;
        const int ix_sw = ix_nw,     iy_sw = iy_nw + 1;
        const int ix_se = ix_nw + 1, iy_se = iy_nw + 1;
        const float w_nw = ((float)ix_se - ix) * ((float)iy_se - iy);
        const float w_ne = (ix - (float)ix_sw) * ((float)iy_sw - iy);
        const float w_sw = ((float)ix_ne - ix) * (iy - (float)iy_ne);
        const float w_se = (ix - (float)ix_nw) * (iy - (float)iy_nw);
        const bool in_nw = (iy_nw >= 0 && iy_nw < H && ix_nw >= 0 && ix_nw < W);
        const bool in_ne = (iy_ne >= 0 && iy_ne < H && ix_ne >= 0 && ix_ne < W);
        const bool in_sw = (iy_sw >= 0 && iy_sw < H && ix_sw >= 0 && ix_sw < W);
        const bool in_se = (iy_se >= 0 && iy_se < H && ix_se >= 0 && ix_se < W);
        const int off_nw = in_nw ? (iy_nw * W + ix_nw) : 0;
        const int off_ne = in_ne ? (iy_ne * W + ix_ne) : 0;
        const int off_sw = in_sw ? (iy_sw * W + ix_sw) : 0;
        const int off_se = in_se ? (iy_se * W + ix_se) : 0;

        float cost = 0.0f;
        bool invalid = false;
        const int c_check = (C >= 4) ? (C - 4) : 0;
        if (!in_nw && !in_ne && !in_sw && !in_se) {
            for (int c = 0; c < C; ++c) cost += fabsf(s_curr[c]);
            invalid = true;
        } else {
            const T *prev_n = prev_feat + (size_t)n * C * hw;
            for (int c = 0; c < C; ++c) {
                const T *pc = prev_n + (size_t)c * hw;
                float v = 0.0f;
                if (in_nw) v += to_float_cv(pc[off_nw]) * w_nw;
                if (in_ne) v += to_float_cv(pc[off_ne]) * w_ne;
                if (in_sw) v += to_float_cv(pc[off_sw]) * w_sw;
                if (in_se) v += to_float_cv(pc[off_se]) * w_se;
                cost += fabsf(s_curr[c] - v);
                if (c == c_check && v == 0.0f) invalid = true;
            }
        }
        if (bias != 0.0f && invalid) cost += bias;
        neg_cost = -cost;
    }

    s_red[tid] = neg_cost;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_red[tid + stride] > s_red[tid]) s_red[tid] = s_red[tid + stride];
        __syncthreads();
    }
    const float max_val = s_red[0];
    __syncthreads();

    float ex = (tid < D) ? expf(neg_cost - max_val) : 0.0f;
    s_red[tid] = ex;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float sum_exp = s_red[0];
    if (tid < D) {
        out_cv[((size_t)n * D + tid) * hw + rem] = from_float_cv<T>(ex / (sum_exp + 1e-12f));
    }
}

void customStereoCostVolumePlugin(const PluginTensorDesc *inputDesc,
                                  const PluginTensorDesc *outputDesc,
                                  const void *const *inputs,
                                  void *const *outputs,
                                  void *nhwc_scratch,
                                  const StereoCostVolumeParams &params,
                                  cudaStream_t stream) noexcept {
    const int N = inputDesc[0].dims.d[0];
    const int C = inputDesc[0].dims.d[1];
    const int H = inputDesc[0].dims.d[2];
    const int W = inputDesc[0].dims.d[3];
    const int D = params.depth_num;
    const int HW = H * W;

    const float log_d_start = (params.sid != 0 && params.depth_start > 0.0f) ? std::log(params.depth_start) : 0.0f;
    const float log_d_ratio = (params.sid != 0 && params.depth_start > 0.0f && params.depth_end > 1.0f)
                                  ? std::log((params.depth_end - 1.0f) / params.depth_start)
                                  : 0.0f;

    // v6 Fast Path: FP16 + C in {128, 256} + D <= 96 + NHWC scratch
    if (outputDesc[0].type == DataType::kHALF && (C == 128 || C == 256) && D <= 96 && nhwc_scratch != nullptr) {
        const size_t one_tensor = static_cast<size_t>(N) * C * HW * sizeof(__half);
        const size_t aligned = (one_tensor + 255) & ~static_cast<size_t>(255);
        __half *prev_nhwc = reinterpret_cast<__half *>(nhwc_scratch);
        __half *curr_nhwc = reinterpret_cast<__half *>(static_cast<char *>(nhwc_scratch) + aligned);

        dim3 t_grid((HW + 31) / 32, (C + 31) / 32, 2 * N);
        dim3 t_block(32, 8);
        dual_nchw_to_nhwc_kernel<__half><<<t_grid, t_block, 0, stream>>>(
            N, C, HW,
            reinterpret_cast<const __half *>(inputs[0]),
            reinterpret_cast<const __half *>(inputs[1]),
            reinterpret_cast<const int *>(inputs[4]),
            prev_nhwc, curr_nhwc);

        const int tiles_x = (W + 7) / 8;
        const int tiles_y = (H + 7) / 8;
        const int blocks = N * tiles_x * tiles_y * 8;
        const int d_stride = (D % 2 == 0) ? (D + 1) : D;
        const size_t smem_bytes = static_cast<size_t>(8 * d_stride + D) * sizeof(float);

        if (C == 256) {
            stereo_cost_volume_nhwc_v6_kernel<256><<<blocks, 256, smem_bytes, stream>>>(
                N, D, H, W, tiles_x, tiles_y, d_stride,
                params.input_h, params.input_w,
                params.depth_start, params.depth_step,
                params.sid, log_d_start, log_d_ratio,
                params.bias,
                prev_nhwc, curr_nhwc,
                reinterpret_cast<const float *>(inputs[2]),
                reinterpret_cast<const float *>(inputs[3]),
                reinterpret_cast<const int *>(inputs[4]),
                reinterpret_cast<__half *>(outputs[0]));
        } else {
            stereo_cost_volume_nhwc_v6_kernel<128><<<blocks, 256, smem_bytes, stream>>>(
                N, D, H, W, tiles_x, tiles_y, d_stride,
                params.input_h, params.input_w,
                params.depth_start, params.depth_step,
                params.sid, log_d_start, log_d_ratio,
                params.bias,
                prev_nhwc, curr_nhwc,
                reinterpret_cast<const float *>(inputs[2]),
                reinterpret_cast<const float *>(inputs[3]),
                reinterpret_cast<const int *>(inputs[4]),
                reinterpret_cast<__half *>(outputs[0]));
        }
        return;
    }

    // Generic fallback (FP32 calibration or arbitrary C / D > 96, supports D up to 1024)
    const int threads = (D <= 128) ? 128 : (D <= 256) ? 256 : (D <= 512) ? 512 : 1024;
    const int blocks = N * HW;
    const size_t smem_bytes = static_cast<size_t>(C + threads) * sizeof(float);
    if (outputDesc[0].type == DataType::kHALF) {
        stereo_cost_volume_generic_kernel<__half><<<blocks, threads, smem_bytes, stream>>>(
            N, C, D, H, W, params.input_h, params.input_w,
            params.depth_start, params.depth_step, params.sid, log_d_start, log_d_ratio, params.bias,
            reinterpret_cast<const __half *>(inputs[0]),
            reinterpret_cast<const __half *>(inputs[1]),
            reinterpret_cast<const float *>(inputs[2]),
            reinterpret_cast<const float *>(inputs[3]),
            reinterpret_cast<const int *>(inputs[4]),
            reinterpret_cast<__half *>(outputs[0]));
    } else if (outputDesc[0].type == DataType::kFLOAT) {
        stereo_cost_volume_generic_kernel<float><<<blocks, threads, smem_bytes, stream>>>(
            N, C, D, H, W, params.input_h, params.input_w,
            params.depth_start, params.depth_step, params.sid, log_d_start, log_d_ratio, params.bias,
            reinterpret_cast<const float *>(inputs[0]),
            reinterpret_cast<const float *>(inputs[1]),
            reinterpret_cast<const float *>(inputs[2]),
            reinterpret_cast<const float *>(inputs[3]),
            reinterpret_cast<const int *>(inputs[4]),
            reinterpret_cast<float *>(outputs[0]));
    }
}
