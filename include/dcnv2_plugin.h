#ifndef __DCNV2_PLUGIN_H__
#define __DCNV2_PLUGIN_H__

#ifndef __CUDACC__
#include <NvInfer.h>
#include <cublas_v2.h>
#endif
#include <cuda_runtime_api.h>
#include <cstdint>
#include <string>
#include <vector>

// ============================================================================
// Production ModulatedDeformConv2dPlugin (DCNv2) for Sparse4D v1 (R101-DCN)
// - ONNX custom op: "ModulatedDeformConv2dPlugin" v1
// - Inputs:
//     0: input   [N, C_in, H_in, W_in]                 (FP32 or FP16)
//     1: offset  [N, 2 * deform_groups * kH * kW, Ho, Wo]  (interleaved dy, dx)
//     2: mask    [N, deform_groups * kH * kW, Ho, Wo]  (post-sigmoid modulation)
//     3: weight  [C_out, C_in / groups, kH, kW]        (same dtype as input)
//     4: bias    [C_out]                               (optional, same dtype)
// - Output:
//     0: output  [N, C_out, Ho, Wo]                    (same dtype as input)
// - Zero private cudaMalloc (uses TensorRT shared workspace), FP32/FP16 native,
//   cuBLAS TensorCore GEMM (FP32 accumulation), NaN/OOB-safe, CUDA-Graph safe.
// ============================================================================

void launch_modulated_deform_im2col_batched_fp32(
    const float* data_im,
    const float* data_offset,
    const float* data_mask,
    float* data_col,
    int32_t batch,
    int32_t channels,
    int32_t height_in,
    int32_t width_in,
    int32_t height_out,
    int32_t width_out,
    int32_t kernel_h,
    int32_t kernel_w,
    int32_t pad_h,
    int32_t pad_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t dilation_h,
    int32_t dilation_w,
    int32_t deform_groups,
    cudaStream_t stream);

void launch_modulated_deform_im2col_batched_fp16(
    const void* data_im,
    const void* data_offset,
    const void* data_mask,
    void* data_col,
    int32_t batch,
    int32_t channels,
    int32_t height_in,
    int32_t width_in,
    int32_t height_out,
    int32_t width_out,
    int32_t kernel_h,
    int32_t kernel_w,
    int32_t pad_h,
    int32_t pad_w,
    int32_t stride_h,
    int32_t stride_w,
    int32_t dilation_h,
    int32_t dilation_w,
    int32_t deform_groups,
    cudaStream_t stream);

void launch_dcn_add_bias_fp32(
    float* output,
    const float* bias,
    int32_t batch_size,
    int32_t out_channels,
    int32_t spatial_size,
    cudaStream_t stream);

void launch_dcn_add_bias_fp16(
    void* output,
    const void* bias,
    int32_t batch_size,
    int32_t out_channels,
    int32_t spatial_size,
    cudaStream_t stream);

#ifndef __CUDACC__
namespace nvinfer1 {

inline constexpr const char* kDcnv2PluginName = "ModulatedDeformConv2dPlugin";
inline constexpr const char* kDcnv2PluginVersion = "1";

struct Dcnv2Params {
    int32_t stride_h = 1;
    int32_t stride_w = 1;
    int32_t pad_h = 1;
    int32_t pad_w = 1;
    int32_t dilation_h = 1;
    int32_t dilation_w = 1;
    int32_t groups = 1;
    int32_t deform_groups = 1;
};

class ModulatedDeformConv2dPlugin : public IPluginV2DynamicExt {
public:
    ModulatedDeformConv2dPlugin(const std::string& name, const Dcnv2Params& params);
    ModulatedDeformConv2dPlugin(const std::string& name, const void* serial_data, size_t serial_length);
    ModulatedDeformConv2dPlugin() = delete;
    ~ModulatedDeformConv2dPlugin() override;

    int32_t getNbOutputs() const noexcept override;
    DataType getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs,
                                  IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                   int32_t nbInputs, int32_t nbOutputs) noexcept override;
    void configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbInputs,
                         const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int32_t nbInputs,
                            const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept override;
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                    const void* const* inputs, void* const* outputs,
                    void* workspace, cudaStream_t stream) noexcept override;

    IPluginV2DynamicExt* clone() const noexcept override;
    void destroy() noexcept override;
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;
    const char* getPluginType() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    void attachToContext(cudnnContext* contextCudnn, cublasContext* contextCublas,
                         IGpuAllocator* gpuAllocator) noexcept override;
    void detachFromContext() noexcept override;

private:
    std::string name_;
    std::string namespace_;
    Dcnv2Params params_{};
    bool has_bias_ = false;
    cublasHandle_t cublas_handle_ = nullptr;
    bool owns_cublas_ = false;
};

class ModulatedDeformConv2dPluginCreator : public IPluginCreator {
public:
    ModulatedDeformConv2dPluginCreator();
    ~ModulatedDeformConv2dPluginCreator() override = default;

    IPluginV2DynamicExt* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;
    IPluginV2DynamicExt* deserializePlugin(const char* name, const void* serialData,
                                           size_t serialLength) noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;
    const char* getPluginName() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    const PluginFieldCollection* getFieldNames() noexcept override;

private:
    static PluginFieldCollection fc_;
    static std::vector<PluginField> attr_;
    std::string namespace_;
};

}  // namespace nvinfer1
#endif  // __CUDACC__

#endif  // __DCNV2_PLUGIN_H__
