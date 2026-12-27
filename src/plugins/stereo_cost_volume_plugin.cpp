#include "plugins/stereo_cost_volume_plugin.h"
#include "common.h"

void customStereoCostVolumePlugin(const nvinfer1::PluginTensorDesc* inputDesc,
                                  const nvinfer1::PluginTensorDesc* outputDesc,
                                  const void* const* inputs, void* const* outputs,
                                  void* nhwc_scratch, const nvinfer1::StereoCostVolumeParams& params,
                                  cudaStream_t stream) noexcept;

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(StereoCostVolumePluginCreator);

StereoCostVolumePlugin::StereoCostVolumePlugin(const std::string& name, const StereoCostVolumeParams& params)
    : TrtDynamicPluginBase(name, STEREO_CV_PLUGIN_NAME, STEREO_CV_PLUGIN_VERSION), m_(params) {}

StereoCostVolumePlugin::StereoCostVolumePlugin(const std::string& name, const void* buffer, size_t length)
    : TrtDynamicPluginBase(name, STEREO_CV_PLUGIN_NAME, STEREO_CV_PLUGIN_VERSION) {
    DeserializePod(buffer, length, m_);
}

IPluginV2DynamicExt* StereoCostVolumePlugin::clone() const noexcept {
    return CloneWithNamespace<StereoCostVolumePlugin>(name_, m_);
}

DataType StereoCostVolumePlugin::getOutputDataType(int32_t, const DataType* inputTypes, int32_t) const noexcept {
    return inputTypes[0];
}

DimsExprs StereoCostVolumePlugin::getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t,
                                                      IExprBuilder& exprBuilder) noexcept {
    DimsExprs ret{};
    ret.nbDims = 4;
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = exprBuilder.constant(m_.depth_num);
    ret.d[2] = inputs[0].d[2];
    ret.d[3] = inputs[0].d[3];
    return ret;
}

bool StereoCostVolumePlugin::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                                       int32_t, int32_t) noexcept {
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0) return inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF;
    if (pos == 1 || pos == 5) return inOut[pos].type == inOut[0].type;
    if (pos == 2 || pos == 3) return inOut[pos].type == DataType::kFLOAT;
    return pos == 4 && inOut[4].type == DataType::kINT32;
}

size_t StereoCostVolumePlugin::getWorkspaceSize(const PluginTensorDesc* inputs, int32_t nbInputs,
                                                const PluginTensorDesc*, int32_t) const noexcept {
    if (nbInputs <= 0 || inputs[0].dims.nbDims != 4 || inputs[0].type != DataType::kHALF) return 0;
    const auto& d = inputs[0].dims;
    if (d.d[0] <= 0 || d.d[1] <= 0 || d.d[2] <= 0 || d.d[3] <= 0) return 0;
    if ((d.d[1] != 128 && d.d[1] != 256) || m_.depth_num > 96) return 0;
    const size_t one_tensor = static_cast<size_t>(d.d[0]) * d.d[1] * d.d[2] * d.d[3] * sizeof(uint16_t);
    return ((one_tensor + 255U) & ~size_t(255U)) * 2;
}

int32_t StereoCostVolumePlugin::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                                        const void* const* inputs, void* const* outputs,
                                        void* workspace, cudaStream_t stream) noexcept {
    customStereoCostVolumePlugin(inputDesc, outputDesc, inputs, outputs, workspace, m_, stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

size_t StereoCostVolumePlugin::getSerializationSize() const noexcept { return sizeof(m_); }
void StereoCostVolumePlugin::serialize(void* buffer) const noexcept { SerializePod(buffer, m_); }

StereoCostVolumePluginCreator::StereoCostVolumePluginCreator()
    : TrtPluginCreatorBase(STEREO_CV_PLUGIN_NAME, STEREO_CV_PLUGIN_VERSION, {
          PluginField{"depth_start", nullptr, PluginFieldType::kFLOAT32, 1},
          PluginField{"depth_end", nullptr, PluginFieldType::kFLOAT32, 1},
          PluginField{"depth_step", nullptr, PluginFieldType::kFLOAT32, 1},
          PluginField{"depth_num", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"sid", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"bias", nullptr, PluginFieldType::kFLOAT32, 1},
          PluginField{"input_h", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"input_w", nullptr, PluginFieldType::kINT32, 1},
      }) {}

IPluginV2DynamicExt* StereoCostVolumePluginCreator::createPlugin(const char* name,
                                                                 const PluginFieldCollection* fc) noexcept {
    StereoCostVolumeParams p;
    p.depth_start = ReadFloatField(fc, "depth_start", 1.0f);
    p.depth_end = ReadFloatField(fc, "depth_end", 45.0f);
    p.depth_step = ReadFloatField(fc, "depth_step", 0.5f);
    p.depth_num = ReadIntField(fc, "depth_num", 88);
    p.sid = ReadIntField(fc, "sid", 0);
    p.bias = ReadFloatField(fc, "bias", 5.0f);
    p.input_h = ReadIntField(fc, "input_h", 256);
    p.input_w = ReadIntField(fc, "input_w", 704);
    return MakePlugin(name, p);
}

}  // namespace nvinfer1
