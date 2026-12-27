#include "plugins/alignbev_plugin.h"
#include "common.h"

void customAlignBEVPlugin(const nvinfer1::PluginTensorDesc* inputDesc,
                          const nvinfer1::PluginTensorDesc* outputDesc,
                          const void* const* inputs, void* const* outputs,
                          void* workspace, cudaStream_t stream);

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(AlignBEVPluginCreator);

AlignBEVPlugin::AlignBEVPlugin(const std::string& name)
    : TrtDynamicPluginBase(name, ALIGN_PLUGIN_NAME, ALIGN_PLUGIN_VERSION) {}

AlignBEVPlugin::AlignBEVPlugin(const std::string& name, const void* buffer, size_t length)
    : TrtDynamicPluginBase(name, ALIGN_PLUGIN_NAME, ALIGN_PLUGIN_VERSION) {
    DeserializePod(buffer, length, m_);
}

IPluginV2DynamicExt* AlignBEVPlugin::clone() const noexcept {
    return CloneWithNamespace<AlignBEVPlugin>(name_, &m_, sizeof(m_));
}

DataType AlignBEVPlugin::getOutputDataType(int32_t, const DataType* inputTypes, int32_t) const noexcept {
    return inputTypes[0];
}

DimsExprs AlignBEVPlugin::getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t, IExprBuilder&) noexcept {
    return inputs[0];
}

bool AlignBEVPlugin::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                               int32_t, int32_t) noexcept {
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0) return inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF;
    if (pos == 1) return inOut[1].type == DataType::kFLOAT;
    if (pos == 2) return inOut[2].type == inOut[0].type;
    return false;
}

int32_t AlignBEVPlugin::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                                const void* const* inputs, void* const* outputs,
                                void* workspace, cudaStream_t stream) noexcept {
    customAlignBEVPlugin(inputDesc, outputDesc, inputs, outputs, workspace, stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

size_t AlignBEVPlugin::getSerializationSize() const noexcept { return sizeof(m_); }
void AlignBEVPlugin::serialize(void* buffer) const noexcept { SerializePod(buffer, m_); }

AlignBEVPluginCreator::AlignBEVPluginCreator()
    : TrtPluginCreatorBase(ALIGN_PLUGIN_NAME, ALIGN_PLUGIN_VERSION) {}

IPluginV2DynamicExt* AlignBEVPluginCreator::createPlugin(const char* name, const PluginFieldCollection*) noexcept {
    return MakePlugin(name);
}

}  // namespace nvinfer1
