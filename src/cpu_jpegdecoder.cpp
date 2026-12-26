#include <stddef.h>
#include <stdio.h>
#include <jpeglib.h>
#include <setjmp.h>
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <cuda_runtime.h>

#include "cpu_jpegdecoder.h"
#include "preprocess.h"
#include "status.h"
#include "thread_pool.h"

struct jpeg_error_handler {
    struct jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

int decode_jpeg(const std::vector<char>& buffer, uchar* output,
                size_t expected_width, size_t expected_height, int crop_top = 0) {
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_handler jerr;
    cinfo.err = jpeg_std_error(&jerr.pub);

    jerr.pub.error_exit = [](j_common_ptr cinfo_ptr) {
        jpeg_error_handler* myerr = reinterpret_cast<jpeg_error_handler*>(cinfo_ptr->err);
        longjmp(myerr->setjmp_buffer, 1);
    };

    if (setjmp(jerr.setjmp_buffer)) {
        TRT_LOG_ERROR("CpuJpeg", "Failed to decompress jpeg: %s",
                      jerr.pub.jpeg_message_table[jerr.pub.msg_code]);
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }
    jpeg_create_decompress(&cinfo);

    if (buffer.empty()) {
        TRT_LOG_ERROR("CpuJpeg", "Input JPEG buffer is empty");
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }
    jpeg_mem_src(&cinfo, reinterpret_cast<const unsigned char*>(buffer.data()), buffer.size());
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        TRT_LOG_ERROR("CpuJpeg", "Failed to read jpeg header");
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }
    cinfo.out_color_space = JCS_RGB;
    if (jpeg_start_decompress(&cinfo) != TRUE) {
        TRT_LOG_ERROR("CpuJpeg", "Failed to start decompress");
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }

    if (cinfo.output_width != expected_width || cinfo.output_height != expected_height ||
        cinfo.output_components != 3) {
        TRT_LOG_ERROR("CpuJpeg", "JPEG dimension/channel mismatch: got %ux%ux%d, expected %zux%zux3",
                      cinfo.output_width, cinfo.output_height, cinfo.output_components,
                      expected_width, expected_height);
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }

    int skipped = 0;
    if (crop_top > 0 && static_cast<JDIMENSION>(crop_top) < cinfo.output_height) {
        skipped = static_cast<int>(jpeg_skip_scanlines(&cinfo, static_cast<JDIMENSION>(crop_top)));
    }

    size_t row_stride = static_cast<size_t>(cinfo.output_width) * 3;
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW rows[8];
        int n_rows = std::min<int>(8, static_cast<int>(cinfo.output_height - cinfo.output_scanline));
        for (int r = 0; r < n_rows; ++r) {
            rows[r] = output + static_cast<size_t>(cinfo.output_scanline - skipped + r) * row_stride;
        }
        jpeg_read_scanlines(&cinfo, rows, n_rows);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return EXIT_SUCCESS;
}

namespace {
struct CpuDecodeCache {
    std::mutex mtx;
    uchar* pinned_host = nullptr;
    uchar* dev_staging = nullptr;
    size_t capacity = 0;
    int device_id = -1;
    cudaStream_t stream = nullptr;
    std::unique_ptr<FixedThreadPool> pool;
    size_t pool_threads = 0;

    bool ensure(size_t bytes, size_t n_threads) {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
        if (device_id != -1 && device_id != cur_dev) {
            release_cuda();
        }
        device_id = cur_dev;

        if (bytes > capacity) {
            if (pinned_host) { cudaFreeHost(pinned_host); pinned_host = nullptr; }
            if (dev_staging) { cudaFree(dev_staging); dev_staging = nullptr; }
            if (cudaMallocHost(reinterpret_cast<void**>(&pinned_host), bytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&dev_staging), bytes) != cudaSuccess) {
                release_cuda();
                return false;
            }
            capacity = bytes;
        }
        if (!stream) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                return false;
            }
        }
        if (!pool || pool_threads < n_threads) {
            pool = std::make_unique<FixedThreadPool>(std::max<size_t>(1, n_threads));
            pool_threads = std::max<size_t>(1, n_threads);
        }
        return true;
    }

    void release_cuda() {
        if (pinned_host) { cudaFreeHost(pinned_host); pinned_host = nullptr; }
        if (dev_staging) { cudaFree(dev_staging); dev_staging = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        capacity = 0;
    }

    ~CpuDecodeCache() {
        // Avoid crashing during process exit if CUDA runtime already unloaded
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess) {
            if (device_id >= 0) cudaSetDevice(device_id);
            release_cuda();
        }
    }
};
}  // namespace

int decode_cpu(const std::vector<std::vector<char>> &files_data, uchar* out_imgs,
               size_t width, size_t height, int crop_top) {
    const size_t n = files_data.size();
    if (n == 0 || !out_imgs || width == 0 || height == 0) {
        return EXIT_FAILURE;
    }
    const size_t roi_height = (crop_top > 0 && static_cast<size_t>(crop_top) < height)
                                  ? (height - static_cast<size_t>(crop_top))
                                  : height;
    const size_t img_bytes = width * roi_height * 3;
    const size_t total_bytes = n * img_bytes;

    static CpuDecodeCache cache;
    std::lock_guard<std::mutex> lk(cache.mtx);
    if (!cache.ensure(total_bytes, n)) {
        TRT_LOG_ERROR("CpuJpeg", "Failed allocating decode staging buffers (%zu bytes)", total_bytes);
        return EXIT_FAILURE;
    }

    std::atomic<int> failed(0);
    cache.pool->run_parallel(n, [&](size_t i) {
        if (decode_jpeg(files_data[i], cache.pinned_host + i * img_bytes, width, height, crop_top) != EXIT_SUCCESS) {
            failed.store(1);
        }
    });
    if (failed.load()) {
        return EXIT_FAILURE;
    }

    if (cudaMemcpyAsync(cache.dev_staging, cache.pinned_host, total_bytes,
                        cudaMemcpyHostToDevice, cache.stream) != cudaSuccess) {
        return EXIT_FAILURE;
    }
    convert_RGBHWC_to_BGRCHW_batch(cache.dev_staging, out_imgs,
                                   static_cast<int>(n), static_cast<int>(roi_height),
                                   static_cast<int>(width), cache.stream);
    if (cudaStreamSynchronize(cache.stream) != cudaSuccess) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
