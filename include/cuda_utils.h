#pragma once

// ============================================================================
// Internal CUDA & TensorRT RAII Utilities (NOT installed as public SDK header)
// ============================================================================

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "status.h"

namespace trt_bev_occ {

inline Status StatusFromCuda(cudaError_t err, const char* file, int line) {
    if (err == cudaSuccess) return Status::Ok();
    char buf[512];
    std::snprintf(buf, sizeof(buf), "CUDA error (%d: %s) at %s:%d",
                  static_cast<int>(err), cudaGetErrorString(err), file, line);
    return Status::CudaErrorMessage(buf);
}

#define TRT_RETURN_IF_CUDA_ERROR(expr)                                                 \
    do {                                                                               \
        cudaError_t _cerr_ = (expr);                                                   \
        if (_cerr_ != cudaSuccess) {                                                   \
            return ::trt_bev_occ::StatusFromCuda(_cerr_, __FILE__, __LINE__);          \
        }                                                                              \
    } while (0)

// RAII thread-local CUDA device switcher for multi-GPU safety
class ScopedCudaDevice {
public:
    explicit ScopedCudaDevice(int target_device) : prev_device_(-1), switched_(false), err_(cudaSuccess) {
        if (target_device < 0) return;
        err_ = cudaGetDevice(&prev_device_);
        if (err_ != cudaSuccess) {
            err_ = cudaSetDevice(target_device);
            return;
        }
        if (prev_device_ != target_device) {
            err_ = cudaSetDevice(target_device);
            switched_ = (err_ == cudaSuccess);
        }
    }
    ~ScopedCudaDevice() {
        if (switched_ && prev_device_ >= 0) {
            cudaSetDevice(prev_device_);
        }
    }
    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

    Status status() const {
        return err_ == cudaSuccess ? Status::Ok() : StatusFromCuda(err_, __FILE__, __LINE__);
    }

private:
    int prev_device_;
    bool switched_;
    cudaError_t err_;
};

// TensorRT 10+ RAII deleter (uses delete; TRT 10 removed ->destroy())
template <typename T>
struct TrtDeleter {
    void operator()(T* ptr) const noexcept { delete ptr; }
};

template <typename T>
using TrtUniquePtr = std::unique_ptr<T, TrtDeleter<T>>;

// RAII GPU device memory buffer
class CudaDeviceBuffer {
public:
    CudaDeviceBuffer() = default;
    ~CudaDeviceBuffer() { Reset(); }

    CudaDeviceBuffer(const CudaDeviceBuffer&) = delete;
    CudaDeviceBuffer& operator=(const CudaDeviceBuffer&) = delete;

    CudaDeviceBuffer(CudaDeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), bytes_(other.bytes_), cap_(other.cap_) {
        other.ptr_ = nullptr;
        other.bytes_ = 0;
        other.cap_ = 0;
    }
    CudaDeviceBuffer& operator=(CudaDeviceBuffer&& other) noexcept {
        if (this != &other) {
            Reset();
            ptr_ = other.ptr_;
            bytes_ = other.bytes_;
            cap_ = other.cap_;
            other.ptr_ = nullptr;
            other.bytes_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    Status Reserve(size_t bytes, bool zero_init = false) {
        if (bytes == 0) {
            bytes_ = 0;
            return Status::Ok();
        }
        if (bytes > cap_) {
            void* new_ptr = nullptr;
            TRT_RETURN_IF_CUDA_ERROR(cudaMalloc(&new_ptr, bytes));
            if (zero_init) {
                cudaError_t zerr = cudaMemset(new_ptr, 0, bytes);
                if (zerr != cudaSuccess) {
                    cudaFree(new_ptr);
                    return StatusFromCuda(zerr, __FILE__, __LINE__);
                }
            }
            if (ptr_) cudaFree(ptr_);
            ptr_ = new_ptr;
            cap_ = bytes;
        } else if (zero_init && ptr_) {
            TRT_RETURN_IF_CUDA_ERROR(cudaMemset(ptr_, 0, bytes));
        }
        bytes_ = bytes;
        return Status::Ok();
    }

    Status Allocate(size_t bytes, bool zero_init = false) { return Reserve(bytes, zero_init); }

    void Reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
        bytes_ = 0;
        cap_ = 0;
    }

    void* get() noexcept { return ptr_; }
    const void* get() const noexcept { return ptr_; }
    void* data() noexcept { return ptr_; }
    const void* data() const noexcept { return ptr_; }
    template <typename T> T* as() noexcept { return reinterpret_cast<T*>(ptr_); }
    template <typename T> const T* as() const noexcept { return reinterpret_cast<const T*>(ptr_); }
    size_t size() const noexcept { return bytes_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return ptr_ == nullptr || bytes_ == 0; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    size_t cap_ = 0;
};

// RAII pinned host memory buffer (auto-detects integrated/Orin mapped memory when requested)
class CudaPinnedBuffer {
public:
    CudaPinnedBuffer() = default;
    ~CudaPinnedBuffer() { Reset(); }

    CudaPinnedBuffer(const CudaPinnedBuffer&) = delete;
    CudaPinnedBuffer& operator=(const CudaPinnedBuffer&) = delete;

    CudaPinnedBuffer(CudaPinnedBuffer&& other) noexcept
        : ptr_(other.ptr_), bytes_(other.bytes_), cap_(other.cap_) {
        other.ptr_ = nullptr;
        other.bytes_ = 0;
        other.cap_ = 0;
    }
    CudaPinnedBuffer& operator=(CudaPinnedBuffer&& other) noexcept {
        if (this != &other) {
            Reset();
            ptr_ = other.ptr_;
            bytes_ = other.bytes_;
            cap_ = other.cap_;
            other.ptr_ = nullptr;
            other.bytes_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    Status Reserve(size_t bytes, unsigned int flags = cudaHostAllocDefault) {
        if (bytes == 0) {
            bytes_ = 0;
            return Status::Ok();
        }
        if (bytes > cap_) {
            void* new_ptr = nullptr;
            TRT_RETURN_IF_CUDA_ERROR(cudaHostAlloc(&new_ptr, bytes, flags));
            if (ptr_) cudaFreeHost(ptr_);
            ptr_ = new_ptr;
            cap_ = bytes;
        }
        bytes_ = bytes;
        return Status::Ok();
    }

    Status Allocate(size_t bytes) { return Reserve(bytes); }

    void Reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        bytes_ = 0;
        cap_ = 0;
    }

    void* get() noexcept { return ptr_; }
    const void* get() const noexcept { return ptr_; }
    void* data() noexcept { return ptr_; }
    const void* data() const noexcept { return ptr_; }
    template <typename T> T* as() noexcept { return reinterpret_cast<T*>(ptr_); }
    template <typename T> const T* as() const noexcept { return reinterpret_cast<const T*>(ptr_); }
    size_t size() const noexcept { return bytes_; }
    size_t capacity() const noexcept { return cap_; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    size_t cap_ = 0;
};

}  // namespace trt_bev_occ
