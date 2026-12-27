#include "plugins/dfa_plugin.h"
#include "status.h"

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(DeformableAttentionAggrPluginCreator);

DeformableAttentionAggrPlugin::DeformableAttentionAggrPlugin(const std::string& name)
    : TrtDynamicPluginBase(name, kDfaPluginName, kDfaPluginVersion) {}

DeformableAttentionAggrPlugin::DeformableAttentionAggrPlugin(const std::string& name, const void*, size_t)
    : TrtDynamicPluginBase(name, kDfaPluginName, kDfaPluginVersion) {}

IPluginV2DynamicExt* DeformableAttentionAggrPlugin::clone() const noexcept {
    return CloneWithNamespace<DeformableAttentionAggrPlugin>(name_);
}

DataType DeformableAttentionAggrPlugin::getOutputDataType(int32_t, const DataType* inputTypes,
                                                          int32_t nbInputs) const noexcept {
    return (inputTypes && nbInputs >= 1) ? inputTypes[0] : DataType::kFLOAT;
}

DimsExprs DeformableAttentionAggrPlugin::getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t nbInputs,
                                                             IExprBuilder&) noexcept {
    DimsExprs ret{};
    if (!inputs || nbInputs < 5) return ret;
    ret.nbDims = 3;
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = inputs[3].d[1];
    ret.d[2] = inputs[0].d[2];
    return ret;
}

bool DeformableAttentionAggrPlugin::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                                              int32_t nbInputs, int32_t nbOutputs) noexcept {
    if (!inOut || nbInputs != 5 || nbOutputs != 1 || pos < 0 || pos >= 6) return false;
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0) return inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF;
    if (pos == 1 || pos == 2) return inOut[pos].type == DataType::kINT32;
    return inOut[pos].type == inOut[0].type;
}

int32_t DeformableAttentionAggrPlugin::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc*,
                                               const void* const* inputs, void* const* outputs,
                                               void*, cudaStream_t stream) noexcept {
    if (!inputDesc || !inputs || !outputs || !inputs[0] || !inputs[1] || !inputs[2] ||
        !inputs[3] || !inputs[4] || !outputs[0]) {
        return 1;
    }
    if (inputDesc[0].dims.nbDims != 3 || inputDesc[1].dims.nbDims != 3 ||
        inputDesc[2].dims.nbDims != 2 || inputDesc[3].dims.nbDims != 5 || inputDesc[4].dims.nbDims != 6) {
        TRT_LOG_ERROR("DFAPlugin", "Unexpected input rank in DeformableAttentionAggrPlugin");
        return 1;
    }
    const int32_t B = static_cast<int32_t>(inputDesc[0].dims.d[0]);
    const int32_t num_feat = static_cast<int32_t>(inputDesc[0].dims.d[1]);
    const int32_t C = static_cast<int32_t>(inputDesc[0].dims.d[2]);
    const int32_t num_cams = static_cast<int32_t>(inputDesc[1].dims.d[0]);
    const int32_t num_levels = static_cast<int32_t>(inputDesc[1].dims.d[1]);
    const int32_t Q = static_cast<int32_t>(inputDesc[3].dims.d[1]);
    const int32_t num_pts = static_cast<int32_t>(inputDesc[3].dims.d[2]);
    const int32_t num_groups = static_cast<int32_t>(inputDesc[4].dims.d[5]);
    if (B <= 0 || num_feat <= 0 || C <= 0 || num_cams <= 0 || num_levels <= 0 ||
        Q <= 0 || num_pts <= 0 || num_groups <= 0 || (C % num_groups) != 0) {
        TRT_LOG_ERROR("DFAPlugin", "Invalid DFA dims B=%d feat=%d C=%d cams=%d lvls=%d Q=%d pts=%d grp=%d",
                      B, num_feat, C, num_cams, num_levels, Q, num_pts, num_groups);
        return 1;
    }
    const auto* sp = static_cast<const int32_t*>(inputs[1]);
    const auto* si = static_cast<const int32_t*>(inputs[2]);
    if (inputDesc[0].type == DataType::kFLOAT) {
        launch_deformable_aggregation_fp32(
            static_cast<const float*>(inputs[0]), sp, si,
            static_cast<const float*>(inputs[3]), static_cast<const float*>(inputs[4]),
            static_cast<float*>(outputs[0]),
            B, num_feat, C, num_cams, num_levels, Q, num_pts, num_groups, stream);
    } else if (inputDesc[0].type == DataType::kHALF) {
        launch_deformable_aggregation_fp16(
            inputs[0], sp, si, inputs[3], inputs[4], outputs[0],
            B, num_feat, C, num_cams, num_levels, Q, num_pts, num_groups, stream);
    } else {
        return 1;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

DeformableAttentionAggrPluginCreator::DeformableAttentionAggrPluginCreator()
    : TrtPluginCreatorBase(kDfaPluginName, kDfaPluginVersion) {}

IPluginV2DynamicExt* DeformableAttentionAggrPluginCreator::createPlugin(
    const char* name, const PluginFieldCollection*) noexcept {
    return MakePlugin(name);
}

}  // namespace nvinfer1
