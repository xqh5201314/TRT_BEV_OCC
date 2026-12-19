#include <stddef.h>
#include <stdio.h>
#include <jpeglib.h>
#include <setjmp.h>
#include <vector>
#include <thread>
#include <atomic>
#include <memory>
#include <cuda_runtime.h>
#include "preprocess.h"
#include "thread_pool.h"

#include "cpu_jpegdecoder.h"


struct jpeg_error_handler {
    struct jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

int decode_jpeg(const std::vector<char>& buffer, uchar* output, int crop_top = 0) {
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_handler jerr;
    cinfo.err = jpeg_std_error(&jerr.pub);

    jerr.pub.error_exit = [](j_common_ptr cinfo) {
        jpeg_error_handler* myerr = (jpeg_error_handler*)cinfo->err;
        longjmp(myerr->setjmp_buffer, 1);
    };

    if(setjmp(jerr.setjmp_buffer)) {
        printf("\033[31mFailed to decompress jpeg: %s\033[0m\n", jerr.pub.jpeg_message_table[jerr.pub.msg_code]);
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE ;
    }
    jpeg_create_decompress(&cinfo);

    if(buffer.size() == 0) {
        printf("buffer size is 0");
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }
    jpeg_mem_src(&cinfo, (uchar*)buffer.data(), buffer.size());
    if(jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        printf("\033[31mFailed to read jpeg header\033[0m\n");
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }
    if(jpeg_start_decompress(&cinfo) != TRUE) {
        printf("\033[31mFailed to start decompress\033[0m\n");
        jpeg_destroy_decompress(&cinfo);
        return EXIT_FAILURE;
    }

    int skipped = 0;
    if (crop_top > 0 && static_cast<JDIMENSION>(crop_top) < cinfo.output_height) {
        skipped = static_cast<int>(jpeg_skip_scanlines(&cinfo, static_cast<JDIMENSION>(crop_top)));
    }

    size_t row_stride = (size_t)cinfo.image_width * 3;
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW rows[8];
        int n_rows = std::min<int>(8, cinfo.output_height - cinfo.output_scanline);
        for (int r = 0; r < n_rows; ++r) {
            rows[r] = output + (cinfo.output_scanline - skipped + r) * row_stride;
        }
        jpeg_read_scanlines(&cinfo, rows, n_rows);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return EXIT_SUCCESS ;
}

namespace {
struct CpuDecodeCache {
    uchar* pinned_host = nullptr;
    uchar* dev_staging = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;
    std::unique_ptr<FixedThreadPool> pool;
    size_t pool_threads = 0;

    void ensure(size_t bytes, size_t n_threads) {
        if (bytes > capacity) {
            if (pinned_host) cudaFreeHost(pinned_host);
            if (dev_staging) cudaFree(dev_staging);
            CHECK_CUDA(cudaMallocHost((void**)&pinned_host, bytes));
            CHECK_CUDA(cudaMalloc((void**)&dev_staging, bytes));
            capacity = bytes;
        }
        if (!stream) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }
        if (!pool || pool_threads < n_threads) {
            pool.reset(new FixedThreadPool(n_threads));
            pool_threads = n_threads;
        }
    }

    ~CpuDecodeCache() {
        if (pinned_host) cudaFreeHost(pinned_host);
        if (dev_staging) cudaFree(dev_staging);
        if (stream) cudaStreamDestroy(stream);
    }
};
} // namespace

int decode_cpu(const std::vector<std::vector<char>> &files_data, uchar* out_imgs, size_t width, size_t height, int crop_top) {
    const size_t n = files_data.size();
    const size_t roi_height = (crop_top > 0 && static_cast<size_t>(crop_top) < height) ? (height - static_cast<size_t>(crop_top)) : height;
    const size_t img_bytes = width * roi_height * 3;
    const size_t total_bytes = n * img_bytes;

    static CpuDecodeCache cache;
    cache.ensure(total_bytes, n);

    std::atomic<int> failed(0);
    cache.pool->run_parallel(n, [&](size_t i) {
        if (decode_jpeg(files_data[i], cache.pinned_host + i * img_bytes, crop_top) != EXIT_SUCCESS) {
            failed.store(1);
        }
    });
    if (failed.load()) {
        return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaMemcpyAsync(cache.dev_staging, cache.pinned_host, total_bytes,
                               cudaMemcpyHostToDevice, cache.stream));
    convert_RGBHWC_to_BGRCHW_batch(cache.dev_staging, out_imgs, (int)n, (int)roi_height, (int)width, cache.stream);
    CHECK_CUDA(cudaStreamSynchronize(cache.stream));
    return EXIT_SUCCESS;
}
