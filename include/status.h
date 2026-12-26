#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace trt_bev_occ {

enum class StatusCode : int32_t {
    kOk = 0,
    kInvalidArgument = 1,
    kNotFound = 2,
    kIoError = 3,
    kCudaError = 4,
    kTensorRtError = 5,
    kIncompatibleEngine = 6,
    kNotInitialized = 7,
    kOutOfRange = 8,
    kInternalError = 9,
};

class Status {
public:
    Status() : code_(StatusCode::kOk) {}
    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    static Status Ok() { return Status(); }
    static Status InvalidArgument(std::string msg) { return Status(StatusCode::kInvalidArgument, std::move(msg)); }
    static Status NotFound(std::string msg) { return Status(StatusCode::kNotFound, std::move(msg)); }
    static Status IoError(std::string msg) { return Status(StatusCode::kIoError, std::move(msg)); }
    static Status CudaError(cudaError_t err, const char* file, int line) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "CUDA error (%d: %s) at %s:%d",
                      static_cast<int>(err), cudaGetErrorString(err), file, line);
        return Status(StatusCode::kCudaError, buf);
    }
    static Status TensorRtError(std::string msg) { return Status(StatusCode::kTensorRtError, std::move(msg)); }
    static Status IncompatibleEngine(std::string msg) { return Status(StatusCode::kIncompatibleEngine, std::move(msg)); }
    static Status NotInitialized(std::string msg) { return Status(StatusCode::kNotInitialized, std::move(msg)); }
    static Status OutOfRange(std::string msg) { return Status(StatusCode::kOutOfRange, std::move(msg)); }
    static Status InternalError(std::string msg) { return Status(StatusCode::kInternalError, std::move(msg)); }

    bool ok() const noexcept { return code_ == StatusCode::kOk; }
    explicit operator bool() const noexcept { return ok(); }
    StatusCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }
    std::string ToString() const {
        if (ok()) return "OK";
        return "[code=" + std::to_string(static_cast<int>(code_)) + "] " + message_;
    }

private:
    StatusCode code_;
    std::string message_;
};

template <typename T>
class StatusOr {
public:
    StatusOr(Status status) : status_(std::move(status)), has_value_(false) {}
    StatusOr(T value) : status_(Status::Ok()), value_(std::move(value)), has_value_(true) {}

    bool ok() const noexcept { return has_value_ && status_.ok(); }
    explicit operator bool() const noexcept { return ok(); }
    const Status& status() const noexcept { return status_; }
    T& value() { return value_; }
    const T& value() const { return value_; }
    T&& take() { return std::move(value_); }

private:
    Status status_;
    T value_{};
    bool has_value_ = false;
};

#define TRT_RETURN_IF_ERROR(expr)                                \
    do {                                                         \
        ::trt_bev_occ::Status _st_ = (expr);                     \
        if (!_st_.ok()) return _st_;                             \
    } while (0)

#define TRT_RETURN_IF_CUDA_ERROR(expr)                                              \
    do {                                                                            \
        cudaError_t _cerr_ = (expr);                                                \
        if (_cerr_ != cudaSuccess) {                                                \
            return ::trt_bev_occ::Status::CudaError(_cerr_, __FILE__, __LINE__);    \
        }                                                                           \
    } while (0)

enum class LogLevel : int32_t {
    kError = 0,
    kWarn = 1,
    kInfo = 2,
    kDebug = 3,
};

using LogCallback = std::function<void(LogLevel level, const char* tag, const char* msg)>;

class FrameworkLogger {
public:
    static FrameworkLogger& Instance() {
        static FrameworkLogger inst;
        return inst;
    }

    void SetLevel(LogLevel lvl) {
        std::lock_guard<std::mutex> lk(mtx_);
        level_ = lvl;
    }

    LogLevel GetLevel() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return level_;
    }

    void SetCallback(LogCallback cb) {
        std::lock_guard<std::mutex> lk(mtx_);
        cb_ = std::move(cb);
    }

    void Log(LogLevel lvl, const char* tag, const char* msg) const {
        std::lock_guard<std::mutex> lk(mtx_);
        if (static_cast<int32_t>(lvl) > static_cast<int32_t>(level_)) return;
        if (cb_) {
            cb_(lvl, tag, msg);
            return;
        }
        static const char* kNames[] = {"ERROR", "WARN", "INFO", "DEBUG"};
        int idx = static_cast<int>(lvl);
        if (idx < 0 || idx > 3) idx = 2;
        FILE* out = (lvl == LogLevel::kError) ? stderr : stdout;
        std::fprintf(out, "[%s][%s] %s\n", kNames[idx], tag ? tag : "TRT_BEV_OCC", msg ? msg : "");
    }

private:
    mutable std::mutex mtx_;
    LogLevel level_ = LogLevel::kInfo;
    LogCallback cb_;
};

template <typename T>
struct TrtDeleter {
    void operator()(T* ptr) const noexcept {
        delete ptr;
    }
};

template <typename T>
using TrtUniquePtr = std::unique_ptr<T, TrtDeleter<T>>;

// RAII device memory buffer with capacity tracking (zero leaks, exception/error safe)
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
                    return Status::CudaError(zerr, __FILE__, __LINE__);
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

    void Reset() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
        bytes_ = 0;
        cap_ = 0;
    }

    Status Allocate(size_t bytes, bool zero_init = false) { return Reserve(bytes, zero_init); }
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

// RAII pinned host memory buffer for true async H2D/D2H transfers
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

    Status Reserve(size_t bytes) {
        if (bytes == 0) {
            bytes_ = 0;
            return Status::Ok();
        }
        if (bytes > cap_) {
            void* new_ptr = nullptr;
            TRT_RETURN_IF_CUDA_ERROR(cudaMallocHost(&new_ptr, bytes));
            if (ptr_) cudaFreeHost(ptr_);
            ptr_ = new_ptr;
            cap_ = bytes;
        }
        bytes_ = bytes;
        return Status::Ok();
    }

    void Reset() noexcept {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        bytes_ = 0;
        cap_ = 0;
    }

    Status Allocate(size_t bytes) { return Reserve(bytes); }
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
