#ifndef __DFA_PLUGIN_H__
#define __DFA_PLUGIN_H__

#ifndef __CUDACC__
#include <NvInfer.h>
#endif
#include <cuda_runtime_api.h>
#include <cstdint>
#include <string>
#include <vector>

// ============================================================================
// Production DeformableAttentionAggrPlugin (Sparse4D v1 / v2 / v3)
// - Exact ONNX custom op compatibility: "DeformableAttentionAggrPlugin" v1
// - Fixes BOTH upstream SparseEnd2End bugs:
//   1. Atomic-free warp-coalesced kernel (zero uninitialized atomicAdd buffer)
//   2. True native FP32 AND FP16 kernels with FP32 accumulation (zero UB/crash)
// - 100% deterministic, zero workspace, full OOB & NaN guards, CUDA-Graph safe
// ============================================================================

void launch_deformable_aggregation_fp32(
    const float* value,
    const int32_t* spatial_shapes,
    const int32_t* scale_start_index,
    const float* sampling_location,
    const float* weights,
    float* output,
    int32_t batch_size,
    int32_t num_feat,
    int32_t num_embeds,
    int32_t num_cams,
    int32_t num_levels,
    int32_t num_anchors,
    int32_t num_pts,
    int32_t num_groups,
    cudaStream_t stream);

void launch_deformable_aggregation_fp16(
    const void* value,
    const int32_t* spatial_shapes,
    const int32_t* scale_start_index,
    const void* sampling_location,
    const void* weights,
    void* output,
    int32_t batch_size,
    int32_t num_feat,
    int32_t num_embeds,
    int32_t num_cams,
    int32_t num_levels,
    int32_t num_anchors,
    int32_t num_pts,
    int32_t num_groups,
    cudaStream_t stream);

#ifndef __CUDACC__
namespace nvinfer1 {

inline constexpr const char* kDfaPluginName = "DeformableAttentionAggrPlugin";
inline constexpr const char* kDfaPluginVersion = "1";

class DeformableAttentionAggrPlugin : public IPluginV2DynamicExt {
public:
    explicit DeformableAttentionAggrPlugin(const std::string& name);
    DeformableAttentionAggrPlugin(const std::string& name, const void* serial_data, size_t serial_length);
    DeformableAttentionAggrPlugin() = delete;
    ~DeformableAttentionAggrPlugin() override = default;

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
};

class DeformableAttentionAggrPluginCreator : public IPluginCreator {
public:
    DeformableAttentionAggrPluginCreator();
    ~DeformableAttentionAggrPluginCreator() override = default;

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

#endif  // __DFA_PLUGIN_H__
