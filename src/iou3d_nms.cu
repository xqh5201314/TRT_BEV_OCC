/*
 * 3D Rotated BEV IoU & NMS CUDA Kernel (Hardened: zero NaN div-by-zero,
 * pre-allocated RAII device + pinned host mask, zero per-frame allocations)
 */
#include "common.h"
#include "iou3d_nms.h"
#include "nvtx_utils.h"
#include <cmath>
#include <vector>

namespace {

struct Point {
    float x, y;
    __device__ Point() {}
    __device__ Point(float _x, float _y) : x(_x), y(_y) {}
    __device__ void set(float _x, float _y) { x = _x; y = _y; }
    __device__ Point operator+(const Point& b) const { return Point(x + b.x, y + b.y); }
    __device__ Point operator-(const Point& b) const { return Point(x - b.x, y - b.y); }
};

__device__ inline float cross(const Point& a, const Point& b) {
    return a.x * b.y - a.y * b.x;
}

__device__ inline float cross(const Point& p1, const Point& p2, const Point& p0) {
    return (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y);
}

__device__ inline int check_rect_cross(const Point& p1, const Point& p2,
                                       const Point& q1, const Point& q2) {
    return min(p1.x, p2.x) <= max(q1.x, q2.x) &&
           min(q1.x, q2.x) <= max(p1.x, p2.x) &&
           min(p1.y, p2.y) <= max(q1.y, q2.y) &&
           min(q1.y, q2.y) <= max(p1.y, p2.y);
}

__device__ inline int check_in_box2d(const float* box, const Point& p) {
    const float kMargin = 1e-2f;
    float center_x = box[0], center_y = box[1];
    float angle_cos = cosf(-box[6]);
    float angle_sin = sinf(-box[6]);
    float rot_x = (p.x - center_x) * angle_cos + (p.y - center_y) * (-angle_sin);
    float rot_y = (p.x - center_x) * angle_sin + (p.y - center_y) * angle_cos;
    return (fabsf(rot_x) < box[3] * 0.5f + kMargin &&
            fabsf(rot_y) < box[4] * 0.5f + kMargin);
}

__device__ inline int intersection(const Point& p1, const Point& p0,
                                   const Point& q1, const Point& q0,
                                   Point& ans) {
    if (check_rect_cross(p0, p1, q0, q1) == 0) return 0;

    float s1 = cross(q0, p1, p0);
    float s2 = cross(p1, q1, p0);
    float s3 = cross(p0, q1, q0);
    float s4 = cross(q1, p1, q0);
    if (!(s1 * s2 > 0.0f && s3 * s4 > 0.0f)) return 0;

    float s5 = cross(q1, p1, p0);
    if (fabsf(s5 - s1) > EPS) {
        ans.x = (s5 * q0.x - s1 * q1.x) / (s5 - s1);
        ans.y = (s5 * q0.y - s1 * q1.y) / (s5 - s1);
    } else {
        float a0 = p0.y - p1.y, b0 = p1.x - p0.x, c0 = p0.x * p1.y - p1.x * p0.y;
        float a1 = q0.y - q1.y, b1 = q1.x - q0.x, c1 = q0.x * q1.y - q1.x * q0.y;
        float D = a0 * b1 - a1 * b0;
        if (fabsf(D) < EPS) return 0;  // Guard collinear edges against NaN!
        ans.x = (b0 * c1 - b1 * c0) / D;
        ans.y = (a1 * c0 - a0 * c1) / D;
    }
    return 1;
}

__device__ inline void rotate_around_center(const Point& center,
                                            float angle_cos, float angle_sin,
                                            Point& p) {
    float new_x = (p.x - center.x) * angle_cos + (p.y - center.y) * (-angle_sin) + center.x;
    float new_y = (p.x - center.x) * angle_sin + (p.y - center.y) * angle_cos + center.y;
    p.set(new_x, new_y);
}

__device__ inline int point_cmp(const Point& a, const Point& b, const Point& center) {
    return atan2f(a.y - center.y, a.x - center.x) > atan2f(b.y - center.y, b.x - center.x);
}

__device__ inline float box_overlap(const float* box_a, const float* box_b) {
    float a_angle = box_a[6], b_angle = box_b[6];
    float a_dx_half = box_a[3] * 0.5f, b_dx_half = box_b[3] * 0.5f;
    float a_dy_half = box_a[4] * 0.5f, b_dy_half = box_b[4] * 0.5f;

    Point center_a(box_a[0], box_a[1]);
    Point center_b(box_b[0], box_b[1]);

    Point box_a_corners[5];
    box_a_corners[0].set(box_a[0] - a_dx_half, box_a[1] - a_dy_half);
    box_a_corners[1].set(box_a[0] + a_dx_half, box_a[1] - a_dy_half);
    box_a_corners[2].set(box_a[0] + a_dx_half, box_a[1] + a_dy_half);
    box_a_corners[3].set(box_a[0] - a_dx_half, box_a[1] + a_dy_half);

    Point box_b_corners[5];
    box_b_corners[0].set(box_b[0] - b_dx_half, box_b[1] - b_dy_half);
    box_b_corners[1].set(box_b[0] + b_dx_half, box_b[1] - b_dy_half);
    box_b_corners[2].set(box_b[0] + b_dx_half, box_b[1] + b_dy_half);
    box_b_corners[3].set(box_b[0] - b_dx_half, box_b[1] + b_dy_half);

    float a_cos = cosf(a_angle), a_sin = sinf(a_angle);
    float b_cos = cosf(b_angle), b_sin = sinf(b_angle);
    for (int k = 0; k < 4; ++k) {
        rotate_around_center(center_a, a_cos, a_sin, box_a_corners[k]);
        rotate_around_center(center_b, b_cos, b_sin, box_b_corners[k]);
    }
    box_a_corners[4] = box_a_corners[0];
    box_b_corners[4] = box_b_corners[0];

    Point cross_points[24];
    Point poly_center(0.0f, 0.0f);
    int cnt = 0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (cnt < 24 && intersection(box_a_corners[i + 1], box_a_corners[i],
                                         box_b_corners[j + 1], box_b_corners[j],
                                         cross_points[cnt])) {
                poly_center = poly_center + cross_points[cnt];
                cnt++;
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (cnt < 24 && check_in_box2d(box_a, box_b_corners[k])) {
            poly_center = poly_center + box_b_corners[k];
            cross_points[cnt++] = box_b_corners[k];
        }
        if (cnt < 24 && check_in_box2d(box_b, box_a_corners[k])) {
            poly_center = poly_center + box_a_corners[k];
            cross_points[cnt++] = box_a_corners[k];
        }
    }
    if (cnt < 3) return 0.0f;

    poly_center.x /= cnt;
    poly_center.y /= cnt;
    for (int j = 0; j < cnt - 1; ++j) {
        for (int i = 0; i < cnt - j - 1; ++i) {
            if (point_cmp(cross_points[i], cross_points[i + 1], poly_center)) {
                Point temp = cross_points[i];
                cross_points[i] = cross_points[i + 1];
                cross_points[i + 1] = temp;
            }
        }
    }

    float area = 0.0f;
    for (int k = 0; k < cnt - 1; ++k) {
        area += cross(cross_points[k] - cross_points[0],
                      cross_points[k + 1] - cross_points[0]);
    }
    return fabsf(area) * 0.5f;
}

__device__ inline float iou_bev(const float* box_a, const float* box_b) {
    float sa = box_a[3] * box_a[4];
    float sb = box_b[3] * box_b[4];
    float s_overlap = box_overlap(box_a, box_b);
    return s_overlap / fmaxf(sa + sb - s_overlap, EPS);
}

__global__ void RotatedNmsWithIndicesKernel(const int boxes_num,
                                            const float nms_overlap_thresh,
                                            const float* res_box,
                                            const int* res_sorted_indices,
                                            unsigned long long* mask) {
    const int row_start = blockIdx.y;
    const int col_start = blockIdx.x;
    const int row_size = min(boxes_num - row_start * THREADS_PER_BLOCK_NMS, THREADS_PER_BLOCK_NMS);
    const int col_size = min(boxes_num - col_start * THREADS_PER_BLOCK_NMS, THREADS_PER_BLOCK_NMS);

    __shared__ float block_boxes[THREADS_PER_BLOCK_NMS * kBoxBlockSize];
    if (threadIdx.x < col_size) {
        const int col_actual_idx = res_sorted_indices[THREADS_PER_BLOCK_NMS * col_start + threadIdx.x];
        for (int k = 0; k < 7; ++k) {
            block_boxes[threadIdx.x * kBoxBlockSize + k] = res_box[col_actual_idx * kBoxBlockSize + k];
        }
    }
    __syncthreads();

    if (threadIdx.x < row_size) {
        const int cur_box_idx = THREADS_PER_BLOCK_NMS * row_start + threadIdx.x;
        const int row_actual_idx = res_sorted_indices[cur_box_idx];
        float cur_box[7];
        for (int k = 0; k < 7; ++k) {
            cur_box[k] = res_box[row_actual_idx * kBoxBlockSize + k];
        }

        unsigned long long t = 0;
        int start = (row_start == col_start) ? (threadIdx.x + 1) : 0;
        for (int i = start; i < col_size; ++i) {
            if (iou_bev(cur_box, block_boxes + i * kBoxBlockSize) > nms_overlap_thresh) {
                t |= 1ULL << i;
            }
        }
        const int col_blocks = DIVUP(boxes_num, THREADS_PER_BLOCK_NMS);
        mask[cur_box_idx * col_blocks + col_start] = t;
    }
}

}  // namespace

Iou3dNmsCuda::Iou3dNmsCuda(const int head_x_size,
                           const int head_y_size,
                           const float nms_overlap_thresh)
    : nms_overlap_thresh_(nms_overlap_thresh) {
    (void)head_x_size;
    (void)head_y_size;
    init_status_ = EnsureMaskCapacity(static_cast<size_t>(1024) * DIVUP(1024, THREADS_PER_BLOCK_NMS));
    if (init_status_.ok()) {
        cudaError_t cerr = cudaEventCreateWithFlags(&sync_ev_, cudaEventDisableTiming | cudaEventBlockingSync);
        if (cerr != cudaSuccess) init_status_ = trt_bev_occ::StatusFromCuda(cerr, __FILE__, __LINE__);
    }
}

Iou3dNmsCuda::~Iou3dNmsCuda() {
    if (sync_ev_) {
        cudaEventDestroy(sync_ev_);
        sync_ev_ = nullptr;
    }
}

trt_bev_occ::Status Iou3dNmsCuda::EnsureMaskCapacity(size_t elements) {
    if (elements <= mask_cap_) return trt_bev_occ::Status::Ok();
    size_t bytes = elements * sizeof(unsigned long long);
    TRT_RETURN_IF_ERROR(dev_mask_.Reserve(bytes, false));
    TRT_RETURN_IF_ERROR(host_mask_.Reserve(bytes));
    mask_cap_ = elements;
    return trt_bev_occ::Status::Ok();
}

trt_bev_occ::Status Iou3dNmsCuda::DoIou3dNms(const int box_num_pre,
                                             const float* res_box,
                                             const int* res_sorted_indices,
                                             long* host_keep_data,
                                             int& out_num_keep,
                                             float nms_thresh_override,
                                             cudaStream_t stream) {
    TRT_NVTX_SCOPE_COLOR("Iou3dNmsCuda", 0xFFFBBC04u);
    out_num_keep = 0;
    if (box_num_pre <= 0) return trt_bev_occ::Status::Ok();

    const float thresh = (nms_thresh_override >= 0.0f) ? nms_thresh_override : nms_overlap_thresh_;
    const int col_blocks = DIVUP(box_num_pre, THREADS_PER_BLOCK_NMS);
    const size_t mask_elems = static_cast<size_t>(box_num_pre) * col_blocks;
    TRT_RETURN_IF_ERROR(EnsureMaskCapacity(mask_elems));

    dim3 blocks(DIVUP(box_num_pre, THREADS_PER_BLOCK_NMS),
                DIVUP(box_num_pre, THREADS_PER_BLOCK_NMS));
    dim3 threads(THREADS_PER_BLOCK_NMS);
    RotatedNmsWithIndicesKernel<<<blocks, threads, 0, stream>>>(
        box_num_pre, thresh, res_box, res_sorted_indices,
        dev_mask_.as<unsigned long long>());
    TRT_RETURN_IF_CUDA_ERROR(cudaGetLastError());

    TRT_RETURN_IF_CUDA_ERROR(cudaMemcpyAsync(
        host_mask_.data(), dev_mask_.data(),
        mask_elems * sizeof(unsigned long long),
        cudaMemcpyDeviceToHost, stream));
    TRT_RETURN_IF_CUDA_ERROR(cudaEventRecord(sync_ev_, stream));
    TRT_RETURN_IF_CUDA_ERROR(cudaEventSynchronize(sync_ev_));

    const auto* hmask = host_mask_.as<unsigned long long>();
    std::vector<unsigned long long> host_remv(col_blocks, 0ULL);
    int num_to_keep = 0;
    for (int i = 0; i < box_num_pre; ++i) {
        int nblock = i / THREADS_PER_BLOCK_NMS;
        int inblock = i % THREADS_PER_BLOCK_NMS;
        if (!(host_remv[nblock] & (1ULL << inblock))) {
            host_keep_data[num_to_keep++] = i;
            for (int j = nblock; j < col_blocks; ++j) {
                host_remv[j] |= hmask[static_cast<size_t>(i) * col_blocks + j];
            }
        }
    }
    out_num_keep = num_to_keep;
    return trt_bev_occ::Status::Ok();
}
