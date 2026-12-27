#pragma once

#ifndef __CUDACC__
#include "plugins/plugin_base.h"
#endif

inline constexpr const char* STEREO_CV_PLUGIN_NAME = "StereoCostVolume";
inline constexpr const char* STEREO_CV_PLUGIN_VERSION = "1";

namespace nvinfer1 {

struct StereoCostVolumeParams {
    float depth_start = 1.0f;
    float depth_end = 45.0f;
    float depth_step = 0.5f;
    int depth_num = 88;
    int sid = 0;
    float bias = 5.0f;
    int input_h = 256;
    int input_w = 704;
};

#ifndef __CUDACC__
class StereoCostVolumePlugin : public TrtDynamicPluginBase {
public:
    StereoCostVolumePlugin() = delete;
    StereoCostVolumePlugin(const std::string& name, const StereoCostVolumeParams& params);
    StereoCostVolumePlugin(const std::string& name, const void* buffer, size_t length);

    DataType getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs,
                                  IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                   int32_t nbInputs, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int32_t nbInputs,
                            const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept override;
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                    const void* const* inputs, void* const* outputs,
                    void* workspace, cudaStream_t stream) noexcept override;
    IPluginV2DynamicExt* clone() const noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;

private:
    StereoCostVolumeParams m_{};
};

class StereoCostVolumePluginCreator : public TrtPluginCreatorBase<StereoCostVolumePlugin> {
public:
    StereoCostVolumePluginCreator();
    IPluginV2DynamicExt* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;
};
#endif  // __CUDACC__

}  // namespace nvinfer1
