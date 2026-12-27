#include "plugins/gatherbev_plugin.h"
#include "common.h"

void customGatherBEVPlugin(const nvinfer1::PluginTensorDesc* inputDesc,
                           const nvinfer1::PluginTensorDesc* outputDesc,
                           const void* const* inputs, void* const* outputs,
                           void* workspace, int curr_first, cudaStream_t stream);

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(GatherBEVPluginCreator);

GatherBEVPlugin::GatherBEVPlugin(const std::string& name, int curr_first)
    : TrtDynamicPluginBase(name, GATHERBEV_PLUGIN_NAME, GATHERBEV_PLUGIN_VERSION) {
    m_.curr_first = curr_first;
}

GatherBEVPlugin::GatherBEVPlugin(const std::string& name, const void* buffer, size_t length)
    : TrtDynamicPluginBase(name, GATHERBEV_PLUGIN_NAME, GATHERBEV_PLUGIN_VERSION) {
    m_.curr_first = 1;
    DeserializePod(buffer, length, m_);
}

IPluginV2DynamicExt* GatherBEVPlugin::clone() const noexcept {
    return CloneWithNamespace<GatherBEVPlugin>(name_, &m_, sizeof(m_));
}

DataType GatherBEVPlugin::getOutputDataType(int32_t, const DataType* inputTypes, int32_t) const noexcept {
    return inputTypes[0];
}

DimsExprs GatherBEVPlugin::getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t,
                                               IExprBuilder& exprBuilder) noexcept {
    DimsExprs ret{};
    ret.nbDims = inputs[0].nbDims - 1;
    const IDimensionExpr* n_feat =
        exprBuilder.operation(DimensionOperation::kSUM, *inputs[0].d[1], *exprBuilder.constant(1));
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = exprBuilder.operation(DimensionOperation::kPROD, *n_feat, *inputs[0].d[2]);
    ret.d[2] = inputs[0].d[3];
    ret.d[3] = inputs[0].d[4];
    return ret;
}

bool GatherBEVPlugin::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                                int32_t, int32_t) noexcept {
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0) return inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF;
    if (pos == 1 || pos == 3) return inOut[pos].type == inOut[0].type;
    if (pos == 2) return inOut[2].type == DataType::kINT32;
    return false;
}

int32_t GatherBEVPlugin::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                                 const void* const* inputs, void* const* outputs,
                                 void* workspace, cudaStream_t stream) noexcept {
    customGatherBEVPlugin(inputDesc, outputDesc, inputs, outputs, workspace, m_.curr_first, stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

size_t GatherBEVPlugin::getSerializationSize() const noexcept { return sizeof(m_); }
void GatherBEVPlugin::serialize(void* buffer) const noexcept { SerializePod(buffer, m_); }

GatherBEVPluginCreator::GatherBEVPluginCreator()
    : TrtPluginCreatorBase(GATHERBEV_PLUGIN_NAME, GATHERBEV_PLUGIN_VERSION, {
          PluginField{"curr_first", nullptr, PluginFieldType::kINT32, 1},
      }) {}

IPluginV2DynamicExt* GatherBEVPluginCreator::createPlugin(const char* name, const PluginFieldCollection* fc) noexcept {
    return MakePlugin(name, ReadIntField(fc, "curr_first", 1));
}

}  // namespace nvinfer1
