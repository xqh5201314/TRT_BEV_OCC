#pragma once

#include "plugins/plugin_base.h"

inline constexpr const char* TRTBEVPoolV2_PLUGIN_VERSION = "1";
inline constexpr const char* TRTBEVPoolV2_PLUGIN_NAME = "bev_pool_v2";

namespace nvinfer1 {

class TRTBEVPoolV2 : public TrtDynamicPluginBase {
public:
    TRTBEVPoolV2() = delete;
    TRTBEVPoolV2(const std::string& name, int bev_h, int bev_w, int bev_z);
    TRTBEVPoolV2(const std::string& name, const void* buffer, size_t length);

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
        int output_height = 0;
        int output_width = 0;
        int output_z = 1;
    } m_;
};

class TRTBEVPoolV2Creator : public TrtPluginCreatorBase<TRTBEVPoolV2> {
public:
    TRTBEVPoolV2Creator();
    IPluginV2DynamicExt* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;
};

}  // namespace nvinfer1
