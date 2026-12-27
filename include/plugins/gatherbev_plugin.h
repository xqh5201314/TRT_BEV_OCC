#pragma once

#ifndef __CUDACC__
#include "plugins/plugin_base.h"
#endif

inline constexpr const char* GATHERBEV_PLUGIN_NAME = "GatherBEV";
inline constexpr const char* GATHERBEV_PLUGIN_VERSION = "1";

#ifndef __CUDACC__
namespace nvinfer1 {

class GatherBEVPlugin : public TrtDynamicPluginBase {
public:
    GatherBEVPlugin() = delete;
    explicit GatherBEVPlugin(const std::string& name, int curr_first = 1);
    GatherBEVPlugin(const std::string& name, const void* buffer, size_t length);

    DataType getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs,
                                  IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                   int32_t nbInputs, int32_t nbOutputs) noexcept override;
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                    const void* const* inputs, void* const* outputs,
                    void* workspace, cudaStream_t stream) noexcept override;
    IPluginV2DynamicExt* clone() const noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;

private:
    struct {
        int curr_first = 1;
    } m_;
};

class GatherBEVPluginCreator : public TrtPluginCreatorBase<GatherBEVPlugin> {
public:
    GatherBEVPluginCreator();
    IPluginV2DynamicExt* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;
};

}  // namespace nvinfer1
#endif  // __CUDACC__
