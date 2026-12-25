#ifndef __PREPROCESS_H__
#define __PREPROCESS_H__

#include "common.h"

void convert_RGBHWC_to_BGRCHW(uchar *input, uchar *output,
                              int channels, int height, int width,
                              cudaStream_t stream = 0);

void convert_RGBHWC_to_BGRCHW_batch(const uchar *input, uchar *output,
                                    int n_img, int height, int width,
                                    cudaStream_t stream = 0);

void pack_int32_to_uint8(const int *src, uint8_t *dst, int n, cudaStream_t stream = 0);

enum class SamplingMode {
    kNearest = 0,
    kBilinear = 1,
};

class PreprocessGPU{
public:
    PreprocessGPU(
        const int n_img, const int src_img_h, const int src_img_w,
        const int dst_img_h, const int dst_img_w, const int type_int,
        const float *mean_cpu, const float *std_cpu,
        const float offset_h, const float offset_w, const float resize_radio,
        const SamplingMode sampling_mode = SamplingMode::kBilinear
    );

    void DoPreprocess(const uchar *inputs);
    void DoPreprocess(const uchar *inputs, void *outputs, cudaStream_t stream = 0, int src_y_offset = 0);
    ~PreprocessGPU();

public:
    float* mean;
    float* std;
    float mean_host[3];
    float std_host[3];
    int n_img;
    int src_img_h;
    int src_img_w;
    int dst_img_h;
    int dst_img_w;
    int type_int;
    float offset_h;
    float offset_w;
    float resize_radio;
    SamplingMode sampling_mode;
    float* imgs_dev_processed;
};

#endif
