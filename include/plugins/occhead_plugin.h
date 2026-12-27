#pragma once

#include "plugins/plugin_base.h"

namespace nvinfer1 {

inline constexpr const char* TRTFusedOccHead_PLUGIN_VERSION = "1";
inline constexpr const char* TRTFusedOccHead_PLUGIN_NAME = "TRT_FusedOccHead";

enum OccHeadActivation : int {
    OCC_ACT_SOFTPLUS = 0,
    OCC_ACT_RELU     = 1,
    OCC_ACT_SILU     = 2,
    OCC_ACT_GELU     = 3
};

class TRTFusedOccHead : public TrtDynamicPluginBase {
public:
    TRTFusedOccHead() = delete;
    TRTFusedOccHead(const std::string& name, int hidden_dim, int num_z, int num_classes,
                    int in_dim = 256, int activation = OCC_ACT_SOFTPLUS, int swap_hw = 1);
    TRTFusedOccHead(const std::string& name, const void* buffer, size_t length);

    DataType getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs,
                                  IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                   int32_t nbInputs, int32_t nbOutputs) noexcept override;
    void configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbInputs,
                         const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept override;
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                    const void* const* inputs, void* const* outputs,
                    void* workspace, cudaStream_t stream) noexcept override;
    IPluginV2DynamicExt* clone() const noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;

private:
    struct {
        int hidden_dim = 512;
        int num_z = 16;
        int num_classes = 18;
        int in_dim = 256;
        int activation = OCC_ACT_SOFTPLUS;
        int swap_hw = 1;
    } m_;
};

class TRTFusedOccHeadCreator : public TrtPluginCreatorBase<TRTFusedOccHead> {
public:
    TRTFusedOccHeadCreator();
    IPluginV2DynamicExt* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;
};

}  // namespace nvinfer1
