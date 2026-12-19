#ifdef __HAVE_NVJPEG__

#include <chrono>
#include "nvjpegdecoder.h"

using std::chrono::high_resolution_clock;
using std::chrono::duration;

int dev_malloc(void **p, size_t s) { return (int)cudaMalloc(p, s); }

int dev_free(void *p) { return (int)cudaFree(p); }

int host_malloc(void **p, size_t s, unsigned int f) { return (int)cudaHostAlloc(p, s, f); }

int host_free(void *p) { return (int)cudaFreeHost(p); }

void create_decoupled_api_handles(std::vector<decode_params_t> &params, share_params &share_param) {
    for (size_t i = 0; i < params.size(); i++) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&params[i].stream, cudaStreamNonBlocking));
        CHECK_NVJPEG(nvjpegDecoderCreate(share_param.nvjpeg_handle, NVJPEG_BACKEND_DEFAULT, &params[i].nvjpeg_decoder));
        CHECK_NVJPEG(nvjpegDecoderStateCreate(share_param.nvjpeg_handle, params[i].nvjpeg_decoder, &params[i].nvjpeg_decoupled_state));

        CHECK_NVJPEG(nvjpegBufferPinnedCreate(share_param.nvjpeg_handle, NULL, &params[i].pinned_buffers[0]));
        CHECK_NVJPEG(nvjpegBufferPinnedCreate(share_param.nvjpeg_handle, NULL, &params[i].pinned_buffers[1]));
        CHECK_NVJPEG(nvjpegBufferDeviceCreate(share_param.nvjpeg_handle, NULL, &params[i].device_buffer));

        CHECK_NVJPEG(nvjpegJpegStreamCreate(share_param.nvjpeg_handle, &params[i].jpeg_streams[0]));
        CHECK_NVJPEG(nvjpegJpegStreamCreate(share_param.nvjpeg_handle, &params[i].jpeg_streams[1]));

        CHECK_NVJPEG(nvjpegDecodeParamsCreate(share_param.nvjpeg_handle, &params[i].nvjpeg_decode_params));
        CHECK_NVJPEG(nvjpegDecodeParamsSetOutputFormat(params[i].nvjpeg_decode_params, share_param.fmt));
        CHECK_NVJPEG(nvjpegStateAttachDeviceBuffer(params[i].nvjpeg_decoupled_state, params[i].device_buffer));
        CHECK_NVJPEG(nvjpegStateAttachPinnedBuffer(params[i].nvjpeg_decoupled_state, params[i].pinned_buffers[0]));
    }
}

void destroy_decoupled_api_handles(std::vector<decode_params_t> &params, share_params &share_param) {
    (void)share_param;
    for (size_t i = 0; i < params.size(); i++) {
        CHECK_NVJPEG(nvjpegDecodeParamsDestroy(params[i].nvjpeg_decode_params));
        CHECK_NVJPEG(nvjpegJpegStreamDestroy(params[i].jpeg_streams[0]));
        CHECK_NVJPEG(nvjpegJpegStreamDestroy(params[i].jpeg_streams[1]));
        CHECK_NVJPEG(nvjpegBufferPinnedDestroy(params[i].pinned_buffers[0]));
        CHECK_NVJPEG(nvjpegBufferPinnedDestroy(params[i].pinned_buffers[1]));
        CHECK_NVJPEG(nvjpegBufferDeviceDestroy(params[i].device_buffer));
        CHECK_NVJPEG(nvjpegJpegStateDestroy(params[i].nvjpeg_decoupled_state));
        CHECK_NVJPEG(nvjpegDecoderDestroy(params[i].nvjpeg_decoder));
        CHECK_CUDA(cudaStreamDestroy(params[i].stream));
    }
}

static void decode_single_image_fast(const std::vector<char> &img_data,
                                     nvjpegImage_t out,
                                     decode_params_t &params,
                                     share_params &share_param) {
    CHECK_NVJPEG(nvjpegJpegStreamParse(share_param.nvjpeg_handle,
                                       (const uchar *)img_data.data(), img_data.size(), 0, 0,
                                       params.jpeg_streams[0]));

    CHECK_NVJPEG(nvjpegDecodeJpegHost(share_param.nvjpeg_handle, params.nvjpeg_decoder,
                                      params.nvjpeg_decoupled_state, params.nvjpeg_decode_params,
                                      params.jpeg_streams[0]));

    CHECK_NVJPEG(nvjpegDecodeJpegTransferToDevice(share_param.nvjpeg_handle,
                                                  params.nvjpeg_decoder, params.nvjpeg_decoupled_state,
                                                  params.jpeg_streams[0], params.stream));

    CHECK_NVJPEG(nvjpegDecodeJpegDevice(share_param.nvjpeg_handle, params.nvjpeg_decoder,
                                        params.nvjpeg_decoupled_state, &out, params.stream));
}

nvjpegDecoder::nvjpegDecoder(size_t n, size_t _fmt)
    : N_img(n), iout(n), isz(n), widths(n, 0), heights(n, 0), params(n), share_param(_fmt) {
    init();
}

int nvjpegDecoder::decode(const std::vector<std::vector<char>> &files_data, uchar* out_imgs, int crop_top) {
    const size_t n = files_data.size();
    bool roi_changed = (crop_top != last_crop_top);
    // Parse dimensions once and bind zero-copy ROI output planes directly into out_imgs
    for (size_t i = 0; i < n; i++) {
        bool first_init = (widths[i] == 0 || heights[i] == 0);
        if (first_init) {
            int w[NVJPEG_MAX_COMPONENT];
            int h[NVJPEG_MAX_COMPONENT];
            int channels = 0;
            nvjpegChromaSubsampling_t subsampling;
            CHECK_NVJPEG(nvjpegGetImageInfo(
                share_param.nvjpeg_handle, (const uchar *)files_data[i].data(), files_data[i].size(),
                &channels, &subsampling, w, h));
            widths[i] = w[0];
            heights[i] = h[0];
        }
        int effective_crop = (crop_top > 0 && crop_top < heights[i]) ? crop_top : 0;
        int roi_h = heights[i] - effective_crop;
        if (first_init || roi_changed) {
            if (effective_crop > 0) {
                CHECK_NVJPEG(nvjpegDecodeParamsSetROI(params[i].nvjpeg_decode_params, 0, effective_crop, widths[i], roi_h));
            } else {
                CHECK_NVJPEG(nvjpegDecodeParamsSetROI(params[i].nvjpeg_decode_params, 0, 0, -1, -1));
            }
        }
        size_t plane_sz = (size_t)widths[i] * (size_t)roi_h;
        uchar *img_base = out_imgs + i * 3 * plane_sz;
        if (share_param.fmt == NVJPEG_OUTPUT_RGBI || share_param.fmt == NVJPEG_OUTPUT_BGRI) {
            iout[i].channel[0] = img_base;
            iout[i].pitch[0] = widths[i] * 3;
            for (size_t c = 1; c < NVJPEG_MAX_COMPONENT; c++) {
                iout[i].channel[c] = NULL;
                iout[i].pitch[c] = 0;
            }
        } else {
            for (int c = 0; c < 3; c++) {
                iout[i].channel[c] = img_base + c * plane_sz;
                iout[i].pitch[c] = widths[i];
            }
            for (size_t c = 3; c < NVJPEG_MAX_COMPONENT; c++) {
                iout[i].channel[c] = NULL;
                iout[i].pitch[c] = 0;
            }
        }
    }
    last_crop_top = crop_top;

    pool->run_parallel(n, [&](size_t i) {
        decode_single_image_fast(files_data[i], iout[i], params[i], share_param);
    });
    for (size_t i = 0; i < n; i++) {
        CHECK_CUDA(cudaStreamSynchronize(params[i].stream));
    }
    return EXIT_SUCCESS;
}

int nvjpegDecoder::init() {
    nvjpegDevAllocator_t dev_allocator = {&dev_malloc, &dev_free};
    nvjpegPinnedAllocator_t pinned_allocator = {&host_malloc, &host_free};

    nvjpegStatus_t status = nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, &dev_allocator,
                                           &pinned_allocator, NVJPEG_FLAGS_DEFAULT,
                                           &share_param.nvjpeg_handle);
    CHECK_NVJPEG(status);
    share_param.hw_decode_available = false;

    CHECK_NVJPEG(nvjpegJpegStateCreate(share_param.nvjpeg_handle, &share_param.nvjpeg_state));

    create_decoupled_api_handles(params, share_param);
    pool.reset(new FixedThreadPool(N_img > 0 ? N_img : 1));

    for (size_t i = 0; i < iout.size(); i++) {
        for (size_t c = 0; c < NVJPEG_MAX_COMPONENT; c++) {
            iout[i].channel[c] = NULL;
            iout[i].pitch[c] = 0;
            isz[i].pitch[c] = 0;
        }
    }
    return EXIT_SUCCESS;
}

nvjpegDecoder::~nvjpegDecoder() {
    destroy_decoupled_api_handles(params, share_param);
    CHECK_NVJPEG(nvjpegJpegStateDestroy(share_param.nvjpeg_state));
    CHECK_NVJPEG(nvjpegDestroy(share_param.nvjpeg_handle));
}

#endif
