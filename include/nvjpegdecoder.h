#ifndef __NVJPEGDECODER__
#define __NVJPEGDECODER__

#ifdef __HAVE_NVJPEG__
#include <algorithm>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <nvjpeg.h>
#include <sstream>
#include <string>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <vector>

#include "common.h"
#include "status.h"
#include "thread_pool.h"

#define DECODE_RGB 3
#define DECODE_BGR 4
#define DECODE_RGBI 5
#define DECODE_BGRI 6
#define DECODE_UNCHANGED 0

#define CHECK_NVJPEG(call) do { NvJpegAssert((call), __FILE__, __LINE__); } while (0)

inline bool NvJpegAssert(nvjpegStatus_t code, const char *file, int line) {
    if (code != NVJPEG_STATUS_SUCCESS) {
        TRT_LOG_ERROR("nvJPEG", "NVJPEG failure: code %d at %s:%d",
                      static_cast<int>(code), file, line);
        return false;
    }
    return true;
}

struct decode_params_t {
    decode_params_t() = default;

    cudaStream_t stream = nullptr;

    // used with decoupled API
    nvjpegBufferPinned_t pinned_buffers[2] = {nullptr, nullptr};
    nvjpegBufferDevice_t device_buffer = nullptr;
    nvjpegJpegStream_t jpeg_streams[2] = {nullptr, nullptr};

    nvjpegDecodeParams_t nvjpeg_decode_params = nullptr;
    nvjpegJpegDecoder_t nvjpeg_decoder = nullptr;
    nvjpegJpegState_t nvjpeg_decoupled_state = nullptr;
};

struct share_params {
    share_params() {
        fmt = NVJPEG_OUTPUT_UNCHANGED;
    }
    explicit share_params(size_t _fmt) {
        if (_fmt == DECODE_RGB || _fmt == DECODE_BGR || _fmt == DECODE_RGBI ||
            _fmt == DECODE_BGRI || _fmt == DECODE_UNCHANGED) {
            fmt = static_cast<nvjpegOutputFormat_t>(_fmt);
        } else {
            TRT_LOG_WARN("nvJPEG", "Unknown format %zu; switching to BGR", _fmt);
            fmt = NVJPEG_OUTPUT_BGR;
        }
    }

    nvjpegOutputFormat_t fmt = NVJPEG_OUTPUT_BGR;
    nvjpegJpegState_t nvjpeg_state = nullptr;
    nvjpegHandle_t nvjpeg_handle = nullptr;

    bool hw_decode_available = false;
};

class nvjpegDecoder {
public:
    nvjpegDecoder() = default;
    nvjpegDecoder(size_t n, size_t _fmt);

    int decode(const std::vector<std::vector<char>> &imgs_data, uchar* out_imgs, int crop_top = 0);
    int init();
    bool is_initialized() const noexcept { return initialized_; }
    ~nvjpegDecoder();

private:
    size_t N_img = 0;
    int device_id_ = 0;
    bool initialized_ = false;
    std::vector<nvjpegImage_t> iout;
    std::vector<nvjpegImage_t> isz;

    std::vector<int> widths;
    std::vector<int> heights;

    share_params share_param;
    std::vector<decode_params_t> params;
    std::unique_ptr<FixedThreadPool> pool;
    int last_crop_top = -1;
};

#endif

#endif
