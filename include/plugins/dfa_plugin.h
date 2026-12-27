#pragma once

#ifndef __CUDACC__
#include "plugins/plugin_base.h"
#endif
#include <cuda_runtime_api.h>
#include <cstdint>

void launch_deformable_aggregation_fp32(
    const float* value, const int32_t* spatial_shapes, const int32_t* scale_start_index,
    const float* sampling_location, const float* weights, float* output,
    int32_t batch_size, int32_t num_feat, int32_t num_embeds, int32_t num_cams,
    int32_t num_levels, int32_t num_anchors, int32_t num_pts, int32_t num_groups,
    cudaStream_t stream);

void launch_deformable_aggregation_fp16(
    const void* value, const int32_t* spatial_shapes, const int32_t* scale_start_index,
    const void* sampling_location, const void* weights, void* output,
    int32_t batch_size, int32_t num_feat, int32_t num_embeds, int32_t num_cams,
    int32_t num_levels, int32_t num_anchors, int32_t num_pts, int32_t num_groups,
    cudaStream_t stream);

#ifndef __CUDACC__
namespace nvinfer1 {

inline constexpr const char* kDfaPluginName = "DeformableAttentionAggrPlugin";
inline constexpr const char* kDfaPluginVersion = "1";

class DeformableAttentionAggrPlugin : public TrtDynamicPluginBase {
public:
    DeformableAttentionAggrPlugin() = delete;
    explicit DeformableAttentionAggrPlugin(const std::string& name);
    DeformableAttentionAggrPlugin(const std::string& name, const void* serial_data, size_t serial_length);

    DataType getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs,
                                  IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                   int32_t nbInputs, int32_t nbOutputs) noexcept override;
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                    const void* const* inputs, void* const* outputs,
                    void* workspace, cudaStream_t stream) noexcept override;
    IPluginV2DynamicExt* clone() const noexcept override;
};

class DeformableAttentionAggrPluginCreator : public TrtPluginCreatorBase<DeformableAttentionAggrPlugin> {
public:
    DeformableAttentionAggrPluginCreator();
    IPluginV2DynamicExt* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;
};

}  // namespace nvinfer1
#endif  // __CUDACC__
