#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <mutex>

namespace {

// ============================================================================
// Ampere sm_86 PTX primitives: cp.async, ldmatrix, mma.m16n8k16.f16
// ============================================================================

__device__ __forceinline__ unsigned smem_u32addr(const void *smem_ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void *smem_ptr, const void *gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned addr = smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
                                            const void *smem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t &r0, uint32_t &r1, const void *smem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(uint32_t &d0, uint32_t &d1,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ============================================================================
// Bank-conflict-free XOR swizzle helpers (in half units; 0 padding overhead!)
// ============================================================================
__device__ __forceinline__ int swiz_16(int row, int c8) {
    return (row << 4) + ((c8 ^ ((row >> 2) & 1)) << 3);
}

__device__ __forceinline__ int swiz_32(int row, int c8) {
    return (row << 5) + ((c8 ^ ((row >> 1) & 3)) << 3);
}

__device__ __forceinline__ int swiz_128(int row, int c8) {
    return (row << 7) + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ float apply_act_f32(float x, int activation) {
    if (activation == 0) {
        // Softplus: max(x, 0) + log(1 + exp(-|x|))
        return fmaxf(x, 0.0f) + __logf(1.0f + __expf(-fabsf(x)));
    } else if (activation == 1) {
        return fmaxf(x, 0.0f); // ReLU
    } else if (activation == 2) {
        return x / (1.0f + __expf(-x)); // SiLU / Swish
    } else {
        // GELU (tanh approximation)
        const float kAlpha = 0.7978845608f; // sqrt(2/pi)
        float t = tanhf(kAlpha * (x + 0.044715f * x * x * x));
        return 0.5f * x * (1.0f + t);
    }
}

__device__ __forceinline__ uint32_t add_bias_softplus_h2(uint32_t acc_h2, __half2 bias_h2) {
    __half2 a = *reinterpret_cast<const __half2 *>(&acc_h2);
    float2 fa = __half22float2(a);
    float2 fb = __half22float2(bias_h2);
    float x0 = fa.x + fb.x;
    float x1 = fa.y + fb.y;
    float y0 = fmaxf(x0, 0.0f) + __logf(1.0f + __expf(-fabsf(x0)));
    float y1 = fmaxf(x1, 0.0f) + __logf(1.0f + __expf(-fabsf(x1)));
    __half2 res = __floats2half2_rn(y0, y1);
    return *reinterpret_cast<uint32_t *>(&res);
}

constexpr int BM = 64;
constexpr int THREADS = 256;
constexpr int S1_A_STAGE  = BM * 32;     // 2,048 halfs (4 KB)
constexpr int S1_B1_STAGE = 128 * 32;    // 4,096 halfs (8 KB)
constexpr int S2_B2_STAGE = 288 * 16;    // 4,608 halfs (9 KB)

// ============================================================================
// Ampere Fast-Path Tile Loaders (parameterized by IN_DIM & HIDDEN_DIM)
// Covers M0 (128->256->288), M1/M2/M3/4D/Swin-B (256->512->288),
// compact (256->256->288), and wide (512->512->288) with zero overhead.
// ============================================================================
template <bool IS_NHWC, int IN_DIM>
__device__ __forceinline__ void load_s1_tile(int k_idx, int n_base, int row_block, int M, int tid,
                                             const __half *__restrict__ feat_in,
                                             const __half *__restrict__ w1_t,
                                             __half *s_A_buf, __half *s_B1_buf) {
    const int k_base = k_idx << 5; // * 32
    const int a_row = tid >> 2;
    const int a_c8  = tid & 3;
    const int g_row = row_block + a_row;
    __half *a_dst = s_A_buf + swiz_32(a_row, a_c8);
    if (IS_NHWC) {
        if (g_row < M) {
            cp_async_cg_16(a_dst, feat_in + g_row * IN_DIM + k_base + (a_c8 << 3));
        } else {
            *reinterpret_cast<uint4 *>(a_dst) = make_uint4(0, 0, 0, 0);
        }
    } else {
        __half tmp[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            tmp[u] = (g_row < M) ? feat_in[(k_base + (a_c8 << 3) + u) * M + g_row] : __float2half(0.0f);
        }
        *reinterpret_cast<uint4 *>(a_dst) = *reinterpret_cast<uint4 *>(tmp);
    }

    const int b_c8   = tid & 3;
    const int b_row0 = tid >> 2;
    const int b_row1 = b_row0 + 64;
    cp_async_cg_16(s_B1_buf + swiz_32(b_row0, b_c8),
                   w1_t + (n_base + b_row0) * IN_DIM + k_base + (b_c8 << 3));
    cp_async_cg_16(s_B1_buf + swiz_32(b_row1, b_c8),
                   w1_t + (n_base + b_row1) * IN_DIM + k_base + (b_c8 << 3));
    cp_async_commit();
}

template <int HIDDEN_DIM>
__device__ __forceinline__ void load_s2_tile(int k_global, int tid,
                                             const __half *__restrict__ w2_t,
                                             __half *s_B2_buf) {
    #pragma unroll
    for (int v = tid; v < 576; v += THREADS) {
        const int r = v >> 1;      // 0..287
        const int c8 = v & 1;      // 0..1
        cp_async_cg_16(s_B2_buf + swiz_16(r, c8),
                       w2_t + r * HIDDEN_DIM + k_global + (c8 << 3));
    }
    cp_async_commit();
}

// ============================================================================
// Fast-Path Ampere Kernel: num_z=16, num_classes=18 (out_dim=288), Softplus
// ============================================================================
template <bool IS_NHWC, int IN_DIM, int HIDDEN_DIM>
__global__ __launch_bounds__(256, 2)
void fused_occhead_mma_v2_kernel(const __half *__restrict__ feat_in,
                                 const __half *__restrict__ w1_t,      // [HIDDEN_DIM, IN_DIM]
                                 const __half *__restrict__ b1,        // [HIDDEN_DIM]
                                 const __half *__restrict__ w2_t,      // [288, HIDDEN_DIM]
                                 const __half *__restrict__ b2,        // [288]
                                 int *__restrict__ occ_out,            // [W, H, 16] or [H, W, 16]
                                 int H, int W, int swap_hw) {
    constexpr int K1_STEPS = IN_DIM / 32;
    constexpr int H_CHUNKS = HIDDEN_DIM / 128;

    extern __shared__ char smem_raw[];
    __half *s_H1_p = reinterpret_cast<__half *>(smem_raw);
    __half *scratch = s_H1_p + BM * 128;
    __half *s_A_base  = scratch;
    __half *s_B1_base = scratch + 2 * S1_A_STAGE;
    __half *s_B2_base = scratch;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int warp_m = warp_id >> 2;
    const int warp_n = warp_id & 3;

    const int M = H * W;
    const int row_block = blockIdx.x * BM;

    const int a_ld_row = lane & 15;
    const int a_ld_c8  = lane >> 4;
    const int b_ld_n   = ((lane >> 4) << 3) | (lane & 7);
    const int b_ld_k8  = (lane >> 3) & 1;
    const int b2_ld_n  = lane & 7;

    uint32_t Y_acc[2][9][2];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int n = 0; n < 9; ++n) {
            Y_acc[m][n][0] = 0u;
            Y_acc[m][n][1] = 0u;
        }
    }

    #pragma unroll 1
    for (int p = 0; p < H_CHUNKS; ++p) {
        const int h_base = p << 7;

        uint32_t H1_acc[2][4][2];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                H1_acc[m][n][0] = 0u;
                H1_acc[m][n][1] = 0u;
            }
        }

        load_s1_tile<IS_NHWC, IN_DIM>(0, h_base, row_block, M, tid, feat_in, w1_t, s_A_base, s_B1_base);
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int k_idx = 0; k_idx < K1_STEPS; ++k_idx) {
            const int cur = k_idx & 1;
            const int nxt = cur ^ 1;
            if (k_idx + 1 < K1_STEPS) {
                load_s1_tile<IS_NHWC, IN_DIM>(k_idx + 1, h_base, row_block, M, tid, feat_in, w1_t,
                                              s_A_base + nxt * S1_A_STAGE, s_B1_base + nxt * S1_B1_STAGE);
            }

            const __half *s_A_cur  = s_A_base  + cur * S1_A_STAGE;
            const __half *s_B1_cur = s_B1_base + cur * S1_B1_STAGE;

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k_c8 = kk << 1;
                uint32_t fa[2][4];
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int r = warp_m * 32 + m * 16 + a_ld_row;
                    ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3],
                                s_A_cur + swiz_32(r, k_c8 + a_ld_c8));
                }

                uint32_t fb0[4], fb1[4];
                const int bn0 = warp_n * 32 + b_ld_n;
                ldmatrix_x4(fb0[0], fb0[1], fb0[2], fb0[3],
                            s_B1_cur + swiz_32(bn0, k_c8 + b_ld_k8));
                ldmatrix_x4(fb1[0], fb1[1], fb1[2], fb1[3],
                            s_B1_cur + swiz_32(bn0 + 16, k_c8 + b_ld_k8));

                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma_m16n8k16_f16(H1_acc[m][0][0], H1_acc[m][0][1],
                                     fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb0[0], fb0[1]);
                    mma_m16n8k16_f16(H1_acc[m][1][0], H1_acc[m][1][1],
                                     fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb0[2], fb0[3]);
                    mma_m16n8k16_f16(H1_acc[m][2][0], H1_acc[m][2][1],
                                     fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb1[0], fb1[1]);
                    mma_m16n8k16_f16(H1_acc[m][3][0], H1_acc[m][3][1],
                                     fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb1[2], fb1[3]);
                }
            }

            if (k_idx + 1 < K1_STEPS) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int local_col = warp_n * 32 + n * 8 + (tid_in_grp << 1);
            const __half2 bias2 = *reinterpret_cast<const __half2 *>(b1 + h_base + local_col);
            const int c8 = local_col >> 3;
            const int in_c = local_col & 7;
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r0 = warp_m * 32 + m * 16 + group_id;
                const int r1 = r0 + 8;
                uint32_t v0 = add_bias_softplus_h2(H1_acc[m][n][0], bias2);
                uint32_t v1 = add_bias_softplus_h2(H1_acc[m][n][1], bias2);
                *reinterpret_cast<uint32_t *>(s_H1_p + swiz_128(r0, c8) + in_c) = v0;
                *reinterpret_cast<uint32_t *>(s_H1_p + swiz_128(r1, c8) + in_c) = v1;
            }
        }
        __syncthreads();

        // Stage 2: 3-stage cp.async pipeline (BK2 = 16, 8 steps, 2 stages in flight)
        load_s2_tile<HIDDEN_DIM>(h_base,      tid, w2_t, s_B2_base);
        load_s2_tile<HIDDEN_DIM>(h_base + 16, tid, w2_t, s_B2_base + S2_B2_STAGE);
        cp_async_wait<1>();
        __syncthreads();

        int cur = 0;
        int nxt_load = 2;
        const int n_warp_base = warp_n * 72;

        #pragma unroll 1
        for (int k_idx = 0; k_idx < 8; ++k_idx) {
            if (k_idx + 2 < 8) {
                load_s2_tile<HIDDEN_DIM>(h_base + ((k_idx + 2) << 4), tid, w2_t,
                                         s_B2_base + nxt_load * S2_B2_STAGE);
            }

            const __half *s_B2_cur = s_B2_base + cur * S2_B2_STAGE;
            const int k_local_c8 = k_idx << 1;

            uint32_t fa[2][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r = warp_m * 32 + m * 16 + a_ld_row;
                ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3],
                            s_H1_p + swiz_128(r, k_local_c8 + a_ld_c8));
            }

            uint32_t fb_cur[4], fb_nxt[4];
            ldmatrix_x4(fb_cur[0], fb_cur[1], fb_cur[2], fb_cur[3],
                        s_B2_cur + swiz_16(n_warp_base + b_ld_n, b_ld_k8));

            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                if (pair < 3) {
                    ldmatrix_x4(fb_nxt[0], fb_nxt[1], fb_nxt[2], fb_nxt[3],
                                s_B2_cur + swiz_16(n_warp_base + (pair + 1) * 16 + b_ld_n, b_ld_k8));
                } else {
                    ldmatrix_x2(fb_nxt[0], fb_nxt[1],
                                s_B2_cur + swiz_16(n_warp_base + 64 + b2_ld_n, b_ld_k8));
                }

                const int n0 = pair * 2;
                const int n1 = n0 + 1;
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma_m16n8k16_f16(Y_acc[m][n0][0], Y_acc[m][n0][1],
                                     fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb_cur[0], fb_cur[1]);
                    mma_m16n8k16_f16(Y_acc[m][n1][0], Y_acc[m][n1][1],
                                     fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb_cur[2], fb_cur[3]);
                }
                fb_cur[0] = fb_nxt[0];
                fb_cur[1] = fb_nxt[1];
                fb_cur[2] = fb_nxt[2];
                fb_cur[3] = fb_nxt[3];
            }

            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                mma_m16n8k16_f16(Y_acc[m][8][0], Y_acc[m][8][1],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb_cur[0], fb_cur[1]);
            }

            if (k_idx + 2 < 8) {
                cp_async_wait<1>();
                __syncthreads();
            } else if (k_idx + 1 < 8) {
                cp_async_wait<0>();
                __syncthreads();
            }
            cur = (cur == 2) ? 0 : (cur + 1);
            nxt_load = (nxt_load == 2) ? 0 : (nxt_load + 1);
        }
        __syncthreads();
    }

    constexpr int LD_LOG = 296;
    __half *s_logits = reinterpret_cast<__half *>(smem_raw);

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int r0 = warp_m * 32 + m * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int n = 0; n < 9; ++n) {
            const int c = warp_n * 72 + n * 8 + (tid_in_grp << 1);
            *reinterpret_cast<uint32_t *>(s_logits + r0 * LD_LOG + c) = Y_acc[m][n][0];
            *reinterpret_cast<uint32_t *>(s_logits + r1 * LD_LOG + c) = Y_acc[m][n][1];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int task = tid; task < BM * 16; task += THREADS) {
        const int r = task >> 4;
        const int zg = task & 15;
        const int g_row = row_block + r;
        if (g_row < M) {
            const int col_base = zg * 18;
            const __half *row_ptr = s_logits + r * LD_LOG + col_base;
            float best_val = __half2float(row_ptr[0]) + __half2float(__ldg(b2 + col_base));
            int best_cls = 0;
            #pragma unroll
            for (int c = 1; c < 18; ++c) {
                float val = __half2float(row_ptr[c]) + __half2float(__ldg(b2 + col_base + c));
                if (val > best_val) {
                    best_val = val;
                    best_cls = c;
                }
            }
            if (swap_hw) {
                int h, w;
                if (W == 200) {
                    h = g_row / 200;
                    w = g_row - h * 200;
                } else {
                    h = g_row / W;
                    w = g_row - h * W;
                }
                occ_out[(w * H + h) * 16 + zg] = best_cls;
            } else {
                occ_out[g_row * 16 + zg] = best_cls;
            }
        }
    }
}

// ============================================================================
// Generalized Fallback Kernel:
// Supports arbitrary (in_dim, hidden_dim, num_z, num_classes, activation, swap_hw, H, W).
// 1 warp (32 threads) processes 1 spatial pixel; 4 warps (128 threads) per block.
// ============================================================================
template <bool IS_NHWC>
__global__ void fused_occhead_generic_fp16_kernel(const __half *__restrict__ feat_in,
                                                  const __half *__restrict__ w1_t,
                                                  const __half *__restrict__ b1,
                                                  const __half *__restrict__ w2_t,
                                                  const __half *__restrict__ b2,
                                                  int *__restrict__ occ_out,
                                                  int H, int W,
                                                  int in_dim, int hidden_dim,
                                                  int num_z, int num_classes,
                                                  int activation, int swap_hw) {
    extern __shared__ __half smem_gen[];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp_id;
    const int M = H * W;
    if (g_row >= M) return;

    __half *s_x = smem_gen + warp_id * (in_dim + hidden_dim);
    __half *s_h = s_x + in_dim;

    // 1. Load pixel feature x[0..in_dim-1] into shared memory
    if (IS_NHWC) {
        const __half *src = feat_in + static_cast<size_t>(g_row) * in_dim;
        for (int k = lane; k < in_dim; k += 32) {
            s_x[k] = __ldg(src + k);
        }
    } else {
        for (int k = lane; k < in_dim; k += 32) {
            s_x[k] = __ldg(feat_in + static_cast<size_t>(k) * M + g_row);
        }
    }
    __syncwarp();

    // 2. Stage 1: h = Act(x @ W1 + b1)
    for (int h = lane; h < hidden_dim; h += 32) {
        const __half *w_row = w1_t + static_cast<size_t>(h) * in_dim;
        float acc = __half2float(__ldg(b1 + h));
        int k = 0;
        if ((in_dim & 1) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(s_x) & 3) == 0) {
            const __half2 *sx2 = reinterpret_cast<const __half2 *>(s_x);
            const __half2 *wr2 = reinterpret_cast<const __half2 *>(w_row);
            int half_k = in_dim >> 1;
            for (; k < half_k; ++k) {
                float2 xv = __half22float2(sx2[k]);
                float2 wv = __half22float2(__ldg(wr2 + k));
                acc = fmaf(xv.x, wv.x, acc);
                acc = fmaf(xv.y, wv.y, acc);
            }
        } else {
            for (; k < in_dim; ++k) {
                acc = fmaf(__half2float(s_x[k]), __half2float(__ldg(w_row + k)), acc);
            }
        }
        s_h[h] = __float2half_rn(apply_act_f32(acc, activation));
    }
    __syncwarp();

    // 3. Stage 2 + ArgMax + Optional Transpose scatter
    int out_pixel = g_row;
    if (swap_hw) {
        int h_coord = g_row / W;
        int w_coord = g_row - h_coord * W;
        out_pixel = w_coord * H + h_coord;
    }

    const bool can_vec2 = ((hidden_dim & 1) == 0) && ((reinterpret_cast<uintptr_t>(s_h) & 3) == 0);
    for (int zg = lane; zg < num_z; zg += 32) {
        const int col_base = zg * num_classes;
        float best_val = -1e30f;
        int best_cls = 0;
        for (int c = 0; c < num_classes; ++c) {
            const int out_col = col_base + c;
            const __half *w2_row = w2_t + static_cast<size_t>(out_col) * hidden_dim;
            float acc = __half2float(__ldg(b2 + out_col));
            if (can_vec2 && (reinterpret_cast<uintptr_t>(w2_row) & 3) == 0) {
                const __half2 *sh2 = reinterpret_cast<const __half2 *>(s_h);
                const __half2 *w2_2 = reinterpret_cast<const __half2 *>(w2_row);
                int half_h = hidden_dim >> 1;
                for (int k = 0; k < half_h; ++k) {
                    float2 hv = __half22float2(sh2[k]);
                    float2 wv = __half22float2(__ldg(w2_2 + k));
                    acc = fmaf(hv.x, wv.x, acc);
                    acc = fmaf(hv.y, wv.y, acc);
                }
            } else {
                for (int k = 0; k < hidden_dim; ++k) {
                    acc = fmaf(__half2float(s_h[k]), __half2float(__ldg(w2_row + k)), acc);
                }
            }
            if (c == 0 || acc > best_val) {
                best_val = acc;
                best_cls = c;
            }
        }
        occ_out[static_cast<size_t>(out_pixel) * num_z + zg] = best_cls;
    }
}

template <int IN_DIM, int HIDDEN_DIM>
void launch_mma_specialized(const __half *feat_in, const __half *w1_t, const __half *b1,
                            const __half *w2_t, const __half *b2, int *occ_out,
                            int H, int W, int swap_hw, bool is_nhwc, cudaStream_t stream) {
    constexpr size_t smem_bytes = (BM * 128 + 3 * S2_B2_STAGE) * sizeof(__half); // 44,032 B
    int dev_id = 0;
    cudaGetDevice(&dev_id);
    if (dev_id < 0 || dev_id >= 16) dev_id = 0;
    static std::mutex attr_mtx;
    static bool attr_inited[16] = {false};
    if (!attr_inited[dev_id]) {
        std::lock_guard<std::mutex> lk(attr_mtx);
        if (!attr_inited[dev_id]) {
            cudaFuncSetAttribute(fused_occhead_mma_v2_kernel<true, IN_DIM, HIDDEN_DIM>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            cudaFuncSetAttribute(fused_occhead_mma_v2_kernel<false, IN_DIM, HIDDEN_DIM>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            attr_inited[dev_id] = true;
        }
    }
    const int M = H * W;
    const int grid = (M + BM - 1) / BM;
    if (is_nhwc) {
        fused_occhead_mma_v2_kernel<true, IN_DIM, HIDDEN_DIM><<<grid, THREADS, smem_bytes, stream>>>(
            feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, swap_hw);
    } else {
        fused_occhead_mma_v2_kernel<false, IN_DIM, HIDDEN_DIM><<<grid, THREADS, smem_bytes, stream>>>(
            feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, swap_hw);
    }
}

} // namespace

void launch_fused_occhead_fp16(const __half *feat_in,
                               const __half *w1_t,
                               const __half *b1,
                               const __half *w2_t,
                               const __half *b2,
                               int *occ_out,
                               int H, int W,
                               int in_dim, int hidden_dim,
                               int num_z, int num_classes,
                               int activation, bool swap_hw,
                               bool is_nhwc,
                               cudaStream_t stream) {
    const int swap_flag = swap_hw ? 1 : 0;

    // Ampere PTX m16n8k16 3-stage cp.async fast paths (2 blocks/SM = 16 warps/SM)
    if (activation == 0 && num_z == 16 && num_classes == 18) {
        if (in_dim == 256 && hidden_dim == 512) {
            launch_mma_specialized<256, 512>(feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, swap_flag, is_nhwc, stream);
            return;
        }
        if (in_dim == 128 && hidden_dim == 256) {
            launch_mma_specialized<128, 256>(feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, swap_flag, is_nhwc, stream);
            return;
        }
        if (in_dim == 256 && hidden_dim == 256) {
            launch_mma_specialized<256, 256>(feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, swap_flag, is_nhwc, stream);
            return;
        }
        if (in_dim == 512 && hidden_dim == 512) {
            launch_mma_specialized<512, 512>(feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, swap_flag, is_nhwc, stream);
            return;
        }
    }

    // Generic fallback for any (in_dim, hidden_dim, num_z, num_classes, activation)
    const int M = H * W;
    const int grid = (M + 3) / 4;
    const size_t smem_gen = static_cast<size_t>(4) * (in_dim + hidden_dim) * sizeof(__half);
    if (is_nhwc) {
        fused_occhead_generic_fp16_kernel<true><<<grid, 128, smem_gen, stream>>>(
            feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, in_dim, hidden_dim, num_z, num_classes, activation, swap_flag);
    } else {
        fused_occhead_generic_fp16_kernel<false><<<grid, 128, smem_gen, stream>>>(
            feat_in, w1_t, b1, w2_t, b2, occ_out, H, W, in_dim, hidden_dim, num_z, num_classes, activation, swap_flag);
    }
}

namespace {
template <typename WType>
__device__ __forceinline__ float load_wt_f32(const WType *ptr, size_t idx);

template <>
__device__ __forceinline__ float load_wt_f32<float>(const float *ptr, size_t idx) {
    return __ldg(ptr + idx);
}

template <>
__device__ __forceinline__ float load_wt_f32<__half>(const __half *ptr, size_t idx) {
    return __half2float(__ldg(ptr + idx));
}

template <typename WType>
__global__ void fused_occhead_generic_fp32_kernel(const float *__restrict__ feat_in,
                                                  const WType *__restrict__ w1_t,
                                                  const WType *__restrict__ b1,
                                                  const WType *__restrict__ w2_t,
                                                  const WType *__restrict__ b2,
                                                  int *__restrict__ occ_out,
                                                  int H, int W,
                                                  int in_dim, int hidden_dim,
                                                  int num_z, int num_classes,
                                                  int activation, int swap_hw) {
    extern __shared__ float smem_f32[];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp_id;
    const int M = H * W;
    if (g_row >= M) return;

    float *s_x = smem_f32 + warp_id * (in_dim + hidden_dim);
    float *s_h = s_x + in_dim;

    for (int k = lane; k < in_dim; k += 32) {
        s_x[k] = __ldg(feat_in + static_cast<size_t>(k) * M + g_row);
    }
    __syncwarp();

    for (int h = lane; h < hidden_dim; h += 32) {
        const size_t row_off = static_cast<size_t>(h) * in_dim;
        float acc = load_wt_f32(b1, h);
        for (int k = 0; k < in_dim; ++k) {
            acc = fmaf(s_x[k], load_wt_f32(w1_t, row_off + k), acc);
        }
        s_h[h] = apply_act_f32(acc, activation);
    }
    __syncwarp();

    int out_pixel = g_row;
    if (swap_hw) {
        int h_coord = g_row / W;
        int w_coord = g_row - h_coord * W;
        out_pixel = w_coord * H + h_coord;
    }

    for (int zg = lane; zg < num_z; zg += 32) {
        const int col_base = zg * num_classes;
        float best_val = -1e30f;
        int best_cls = 0;
        for (int c = 0; c < num_classes; ++c) {
            const int out_col = col_base + c;
            const size_t row_off = static_cast<size_t>(out_col) * hidden_dim;
            float acc = load_wt_f32(b2, out_col);
            for (int k = 0; k < hidden_dim; ++k) {
                acc = fmaf(s_h[k], load_wt_f32(w2_t, row_off + k), acc);
            }
            if (c == 0 || acc > best_val) {
                best_val = acc;
                best_cls = c;
            }
        }
        occ_out[static_cast<size_t>(out_pixel) * num_z + zg] = best_cls;
    }
}
} // namespace

void launch_fused_occhead_fp32(const float *feat_in,
                               const void *w1_t,
                               const void *b1,
                               const void *w2_t,
                               const void *b2,
                               bool weights_fp16,
                               int *occ_out,
                               int H, int W,
                               int in_dim, int hidden_dim,
                               int num_z, int num_classes,
                               int activation, bool swap_hw,
                               cudaStream_t stream) {
    const int M = H * W;
    const int grid = (M + 3) / 4;
    const size_t smem_bytes = static_cast<size_t>(4) * (in_dim + hidden_dim) * sizeof(float);
    const int swap_flag = swap_hw ? 1 : 0;
    if (weights_fp16) {
        fused_occhead_generic_fp32_kernel<__half><<<grid, 128, smem_bytes, stream>>>(
            feat_in,
            reinterpret_cast<const __half *>(w1_t),
            reinterpret_cast<const __half *>(b1),
            reinterpret_cast<const __half *>(w2_t),
            reinterpret_cast<const __half *>(b2),
            occ_out, H, W, in_dim, hidden_dim, num_z, num_classes, activation, swap_flag);
    } else {
        fused_occhead_generic_fp32_kernel<float><<<grid, 128, smem_bytes, stream>>>(
            feat_in,
            reinterpret_cast<const float *>(w1_t),
            reinterpret_cast<const float *>(b1),
            reinterpret_cast<const float *>(w2_t),
            reinterpret_cast<const float *>(b2),
            occ_out, H, W, in_dim, hidden_dim, num_z, num_classes, activation, swap_flag);
    }
}
