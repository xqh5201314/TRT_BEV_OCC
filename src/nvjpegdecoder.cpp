#ifdef __HAVE_NVJPEG__

#include <atomic>
#include <chrono>
#include "nvjpegdecoder.h"

namespace {

int dev_malloc(void **p, size_t s) { return static_cast<int>(cudaMalloc(p, s)); }
int dev_free(void *p) { return static_cast<int>(cudaFree(p)); }
int host_malloc(void **p, size_t s, unsigned int f) { return static_cast<int>(cudaHostAlloc(p, s, f)); }
int host_free(void *p) { return static_cast<int>(cudaFreeHost(p)); }

bool create_decoupled_api_handles(std::vector<decode_params_t> &params, share_params &share_param) {
    for (size_t i = 0; i < params.size(); i++) {
        if (cudaStreamCreateWithFlags(&params[i].stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        if (!NvJpegAssert(nvjpegDecoderCreate(share_param.nvjpeg_handle, NVJPEG_BACKEND_DEFAULT, &params[i].nvjpeg_decoder), __FILE__, __LINE__)) return false;
        if (!NvJpegAssert(nvjpegDecoderStateCreate(share_param.nvjpeg_handle, params[i].nvjpeg_decoder, &params[i].nvjpeg_decoupled_state), __FILE__, __LINE__)) return false;

        if (!NvJpegAssert(nvjpegBufferPinnedCreate(share_param.nvjpeg_handle, NULL, &params[i].pinned_buffers[0]), __FILE__, __LINE__)) return false;
        if (!NvJpegAssert(nvjpegBufferPinnedCreate(share_param.nvjpeg_handle, NULL, &params[i].pinned_buffers[1]), __FILE__, __LINE__)) return false;
        if (!NvJpegAssert(nvjpegBufferDeviceCreate(share_param.nvjpeg_handle, NULL, &params[i].device_buffer), __FILE__, __LINE__)) return false;

        if (!NvJpegAssert(nvjpegJpegStreamCreate(share_param.nvjpeg_handle, &params[i].jpeg_streams[0]), __FILE__, __LINE__)) return false;
        if (!NvJpegAssert(nvjpegJpegStreamCreate(share_param.nvjpeg_handle, &params[i].jpeg_streams[1]), __FILE__, __LINE__)) return false;

        if (!NvJpegAssert(nvjpegDecodeParamsCreate(share_param.nvjpeg_handle, &params[i].nvjpeg_decode_params), __FILE__, __LINE__)) return false;
        if (!NvJpegAssert(nvjpegDecodeParamsSetOutputFormat(params[i].nvjpeg_decode_params, share_param.fmt), __FILE__, __LINE__)) return false;
        if (!NvJpegAssert(nvjpegStateAttachDeviceBuffer(params[i].nvjpeg_decoupled_state, params[i].device_buffer), __FILE__, __LINE__)) return false;
        if (!NvJpegAssert(nvjpegStateAttachPinnedBuffer(params[i].nvjpeg_decoupled_state, params[i].pinned_buffers[0]), __FILE__, __LINE__)) return false;
    }
    return true;
}

void destroy_decoupled_api_handles(std::vector<decode_params_t> &params) {
    for (size_t i = 0; i < params.size(); i++) {
        if (params[i].nvjpeg_decode_params) { nvjpegDecodeParamsDestroy(params[i].nvjpeg_decode_params); params[i].nvjpeg_decode_params = nullptr; }
        if (params[i].jpeg_streams[0]) { nvjpegJpegStreamDestroy(params[i].jpeg_streams[0]); params[i].jpeg_streams[0] = nullptr; }
        if (params[i].jpeg_streams[1]) { nvjpegJpegStreamDestroy(params[i].jpeg_streams[1]); params[i].jpeg_streams[1] = nullptr; }
        if (params[i].pinned_buffers[0]) { nvjpegBufferPinnedDestroy(params[i].pinned_buffers[0]); params[i].pinned_buffers[0] = nullptr; }
        if (params[i].pinned_buffers[1]) { nvjpegBufferPinnedDestroy(params[i].pinned_buffers[1]); params[i].pinned_buffers[1] = nullptr; }
        if (params[i].device_buffer) { nvjpegBufferDeviceDestroy(params[i].device_buffer); params[i].device_buffer = nullptr; }
        if (params[i].nvjpeg_decoupled_state) { nvjpegJpegStateDestroy(params[i].nvjpeg_decoupled_state); params[i].nvjpeg_decoupled_state = nullptr; }
        if (params[i].nvjpeg_decoder) { nvjpegDecoderDestroy(params[i].nvjpeg_decoder); params[i].nvjpeg_decoder = nullptr; }
        if (params[i].stream) { cudaStreamDestroy(params[i].stream); params[i].stream = nullptr; }
    }
}

bool decode_single_image_fast(const std::vector<char> &img_data,
                              nvjpegImage_t out,
                              decode_params_t &params,
                              share_params &share_param) {
    if (img_data.empty()) return false;
    if (!NvJpegAssert(nvjpegJpegStreamParse(share_param.nvjpeg_handle,
                                            reinterpret_cast<const uchar *>(img_data.data()), img_data.size(),
                                            0, 0, params.jpeg_streams[0]), __FILE__, __LINE__)) {
        return false;
    }
    if (!NvJpegAssert(nvjpegDecodeJpegHost(share_param.nvjpeg_handle, params.nvjpeg_decoder,
                                           params.nvjpeg_decoupled_state, params.nvjpeg_decode_params,
                                           params.jpeg_streams[0]), __FILE__, __LINE__)) {
        return false;
    }
    if (!NvJpegAssert(nvjpegDecodeJpegTransferToDevice(share_param.nvjpeg_handle,
                                                       params.nvjpeg_decoder, params.nvjpeg_decoupled_state,
                                                       params.jpeg_streams[0], params.stream), __FILE__, __LINE__)) {
        return false;
    }
    if (!NvJpegAssert(nvjpegDecodeJpegDevice(share_param.nvjpeg_handle, params.nvjpeg_decoder,
                                             params.nvjpeg_decoupled_state, &out, params.stream), __FILE__, __LINE__)) {
        return false;
    }
    return true;
}

}  // namespace

nvjpegDecoder::nvjpegDecoder(size_t n, size_t _fmt)
    : N_img(n), iout(n), isz(n), widths(n, 0), heights(n, 0), share_param(_fmt), params(n) {
    cudaGetDevice(&device_id_);
    init();
}

int nvjpegDecoder::decode(const std::vector<std::vector<char>> &files_data, uchar* out_imgs, int crop_top) {
    if (!initialized_ || !out_imgs || files_data.empty() || files_data.size() > N_img) {
        TRT_LOG_ERROR("nvJPEG", "Invalid decode call (init=%d, n=%zu, max=%zu)",
                      initialized_ ? 1 : 0, files_data.size(), N_img);
        return EXIT_FAILURE;
    }
    const size_t n = files_data.size();
    bool roi_changed = (crop_top != last_crop_top);

    for (size_t i = 0; i < n; i++) {
        if (files_data[i].empty()) return EXIT_FAILURE;
        bool first_init = (widths[i] == 0 || heights[i] == 0);
        if (first_init) {
            int w[NVJPEG_MAX_COMPONENT];
            int h[NVJPEG_MAX_COMPONENT];
            int channels = 0;
            nvjpegChromaSubsampling_t subsampling;
            if (!NvJpegAssert(nvjpegGetImageInfo(
                    share_param.nvjpeg_handle,
                    reinterpret_cast<const uchar *>(files_data[i].data()), files_data[i].size(),
                    &channels, &subsampling, w, h), __FILE__, __LINE__)) {
                return EXIT_FAILURE;
            }
            widths[i] = w[0];
            heights[i] = h[0];
        }
        int effective_crop = (crop_top > 0 && crop_top < heights[i]) ? crop_top : 0;
        int roi_h = heights[i] - effective_crop;
        if (first_init || roi_changed) {
            nvjpegStatus_t rst = (effective_crop > 0)
                ? nvjpegDecodeParamsSetROI(params[i].nvjpeg_decode_params, 0, effective_crop, widths[i], roi_h)
                : nvjpegDecodeParamsSetROI(params[i].nvjpeg_decode_params, 0, 0, -1, -1);
            if (!NvJpegAssert(rst, __FILE__, __LINE__)) return EXIT_FAILURE;
        }
        size_t plane_sz = static_cast<size_t>(widths[i]) * static_cast<size_t>(roi_h);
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

    std::atomic<int> failed(0);
    pool->run_parallel(n, [&](size_t i) {
        cudaSetDevice(device_id_);
        if (!decode_single_image_fast(files_data[i], iout[i], params[i], share_param)) {
            failed.store(1);
        }
    });
    for (size_t i = 0; i < n; i++) {
        if (cudaStreamSynchronize(params[i].stream) != cudaSuccess) {
            failed.store(1);
        }
    }
    return failed.load() ? EXIT_FAILURE : EXIT_SUCCESS;
}

int nvjpegDecoder::init() {
    nvjpegDevAllocator_t dev_allocator = {&dev_malloc, &dev_free};
    nvjpegPinnedAllocator_t pinned_allocator = {&host_malloc, &host_free};

    nvjpegStatus_t status = nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, &dev_allocator,
                                           &pinned_allocator, NVJPEG_FLAGS_DEFAULT,
                                           &share_param.nvjpeg_handle);
    if (!NvJpegAssert(status, __FILE__, __LINE__)) return EXIT_FAILURE;
    share_param.hw_decode_available = false;

    if (!NvJpegAssert(nvjpegJpegStateCreate(share_param.nvjpeg_handle, &share_param.nvjpeg_state), __FILE__, __LINE__)) {
        return EXIT_FAILURE;
    }

    if (!create_decoupled_api_handles(params, share_param)) {
        return EXIT_FAILURE;
    }
    pool = std::make_unique<FixedThreadPool>(N_img > 0 ? N_img : 1);

    for (size_t i = 0; i < iout.size(); i++) {
        for (size_t c = 0; c < NVJPEG_MAX_COMPONENT; c++) {
            iout[i].channel[c] = NULL;
            iout[i].pitch[c] = 0;
            isz[i].pitch[c] = 0;
        }
    }
    initialized_ = true;
    return EXIT_SUCCESS;
}

nvjpegDecoder::~nvjpegDecoder() {
    destroy_decoupled_api_handles(params);
    if (share_param.nvjpeg_state) {
        nvjpegJpegStateDestroy(share_param.nvjpeg_state);
        share_param.nvjpeg_state = nullptr;
    }
    if (share_param.nvjpeg_handle) {
        nvjpegDestroy(share_param.nvjpeg_handle);
        share_param.nvjpeg_handle = nullptr;
    }
}

#endif
