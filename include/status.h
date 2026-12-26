#pragma once

// ============================================================================
// TRT_BEV_OCC Pure-C++17 Public Status & Logging Header
// ZERO <cuda_runtime.h>, ZERO <NvInfer.h>, ZERO <yaml-cpp> dependencies!
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <utility>

#if defined(__GNUC__) || defined(__clang__)
#  define TRT_BEV_OCC_API __attribute__((visibility("default")))
#else
#  define TRT_BEV_OCC_API
#endif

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

class TRT_BEV_OCC_API Status {
public:
    Status() : code_(StatusCode::kOk) {}
    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    static Status Ok() { return Status(); }
    static Status InvalidArgument(std::string msg) { return Status(StatusCode::kInvalidArgument, std::move(msg)); }
    static Status NotFound(std::string msg) { return Status(StatusCode::kNotFound, std::move(msg)); }
    static Status IoError(std::string msg) { return Status(StatusCode::kIoError, std::move(msg)); }
    static Status CudaErrorMessage(std::string msg) { return Status(StatusCode::kCudaError, std::move(msg)); }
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

#define TRT_RETURN_IF_ERROR(expr)        \
    do {                                 \
        ::trt_bev_occ::Status _st_ = (expr); \
        if (!_st_.ok()) return _st_;     \
    } while (0)

enum class LogLevel : int32_t {
    kError = 0,
    kWarn = 1,
    kInfo = 2,
    kDebug = 3,
};

using LogCallback = std::function<void(LogLevel level, const char* tag, const char* msg)>;

class TRT_BEV_OCC_API FrameworkLogger {
public:
    static FrameworkLogger& Instance();

    void SetLevel(LogLevel lvl);
    LogLevel GetLevel() const;
    void SetCallback(LogCallback cb);
    void Log(LogLevel lvl, const char* tag, const char* msg);
    void Logf(LogLevel lvl, const char* tag, const char* fmt, ...);

private:
    FrameworkLogger() = default;
    mutable std::mutex mtx_;
    LogLevel level_ = LogLevel::kInfo;
    LogCallback callback_;
};

#define TRT_LOG_ERROR(tag, fmt, ...) \
    ::trt_bev_occ::FrameworkLogger::Instance().Logf(::trt_bev_occ::LogLevel::kError, (tag), (fmt), ##__VA_ARGS__)
#define TRT_LOG_WARN(tag, fmt, ...) \
    ::trt_bev_occ::FrameworkLogger::Instance().Logf(::trt_bev_occ::LogLevel::kWarn, (tag), (fmt), ##__VA_ARGS__)
#define TRT_LOG_INFO(tag, fmt, ...) \
    ::trt_bev_occ::FrameworkLogger::Instance().Logf(::trt_bev_occ::LogLevel::kInfo, (tag), (fmt), ##__VA_ARGS__)
#define TRT_LOG_DEBUG(tag, fmt, ...) \
    ::trt_bev_occ::FrameworkLogger::Instance().Logf(::trt_bev_occ::LogLevel::kDebug, (tag), (fmt), ##__VA_ARGS__)

}  // namespace trt_bev_occ
