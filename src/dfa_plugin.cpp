#include "dfa_plugin.h"
#include "status.h"

#include <cuda_runtime_api.h>

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(DeformableAttentionAggrPluginCreator);

PluginFieldCollection DeformableAttentionAggrPluginCreator::fc_{};
std::vector<PluginField> DeformableAttentionAggrPluginCreator::attr_;

DeformableAttentionAggrPlugin::DeformableAttentionAggrPlugin(const std::string& name)
    : name_(name) {}

DeformableAttentionAggrPlugin::DeformableAttentionAggrPlugin(
    const std::string& name, const void* serial_data, size_t serial_length)
    : name_(name) {
    (void)serial_data;
    (void)serial_length;
}

IPluginV2DynamicExt* DeformableAttentionAggrPlugin::clone() const noexcept {
    auto* p = new DeformableAttentionAggrPlugin(name_);
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

int32_t DeformableAttentionAggrPlugin::getNbOutputs() const noexcept { return 1; }

DataType DeformableAttentionAggrPlugin::getOutputDataType(
    int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept {
    (void)index;
    if (!inputTypes || nbInputs < 1) return DataType::kFLOAT;
    return inputTypes[0];
}

DimsExprs DeformableAttentionAggrPlugin::getOutputDimensions(
    int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs,
    IExprBuilder& exprBuilder) noexcept {
    (void)outputIndex;
    (void)exprBuilder;
    DimsExprs ret{};
    if (!inputs || nbInputs < 5) return ret;
    // inputs[0]: value [B, num_feat, num_embeds]
    // inputs[3]: sampling_location [B, num_anchors, num_pts, num_cams, 2]
    // output[0]: [B, num_anchors, num_embeds]
    ret.nbDims = 3;
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = inputs[3].d[1];
    ret.d[2] = inputs[0].d[2];
    return ret;
}

bool DeformableAttentionAggrPlugin::supportsFormatCombination(
    int32_t pos, const PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept {
    if (!inOut || nbInputs != 5 || nbOutputs != 1 || pos < 0 || pos >= nbInputs + nbOutputs) {
        return false;
    }
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    switch (pos) {
        case 0:  // value [B, num_feat, num_embeds]
            return inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF;
        case 1:  // spatial_shapes [num_cams, num_levels, 2]
        case 2:  // scale_start_index [num_cams, num_levels]
            return inOut[pos].type == DataType::kINT32;
        case 3:  // sampling_location [B, num_anchors, num_pts, num_cams, 2]
        case 4:  // weights [B, num_anchors, num_pts, num_cams, num_levels, num_groups]
        case 5:  // output [B, num_anchors, num_embeds]
            return inOut[pos].type == inOut[0].type;
        default:
            return false;
    }
}

void DeformableAttentionAggrPlugin::configurePlugin(
    const DynamicPluginTensorDesc* in, int32_t nbInputs,
    const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept {
    (void)in;
    (void)nbInputs;
    (void)out;
    (void)nbOutputs;
}

size_t DeformableAttentionAggrPlugin::getWorkspaceSize(
    const PluginTensorDesc* inputs, int32_t nbInputs,
    const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept {
    (void)inputs;
    (void)nbInputs;
    (void)outputs;
    (void)nbOutputs;
    return 0;
}

int32_t DeformableAttentionAggrPlugin::enqueue(
    const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
    const void* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream) noexcept {
    (void)outputDesc;
    (void)workspace;
    if (!inputDesc || !inputs || !outputs) return 1;
    if (!inputs[0] || !inputs[1] || !inputs[2] || !inputs[3] || !inputs[4] || !outputs[0]) {
        return 1;
    }

    // inputs[0]: value            [B, num_feat, num_embeds]
    // inputs[1]: spatial_shapes   [num_cams, num_levels, 2]
    // inputs[2]: scale_start_idx  [num_cams, num_levels]
    // inputs[3]: sampling_loc     [B, num_anchors, num_pts, num_cams, 2]
    // inputs[4]: weights          [B, num_anchors, num_pts, num_cams, num_levels, num_groups]
    if (inputDesc[0].dims.nbDims != 3 || inputDesc[1].dims.nbDims != 3 ||
        inputDesc[2].dims.nbDims != 2 || inputDesc[3].dims.nbDims != 5 ||
        inputDesc[4].dims.nbDims != 6) {
        TRT_LOG_ERROR("DFAPlugin", "Unexpected input rank in DeformableAttentionAggrPlugin");
        return 1;
    }

    const int32_t batch_size = static_cast<int32_t>(inputDesc[0].dims.d[0]);
    const int32_t num_feat = static_cast<int32_t>(inputDesc[0].dims.d[1]);
    const int32_t num_embeds = static_cast<int32_t>(inputDesc[0].dims.d[2]);
    const int32_t num_cams = static_cast<int32_t>(inputDesc[1].dims.d[0]);
    const int32_t num_levels = static_cast<int32_t>(inputDesc[1].dims.d[1]);
    const int32_t num_anchors = static_cast<int32_t>(inputDesc[3].dims.d[1]);
    const int32_t num_pts = static_cast<int32_t>(inputDesc[3].dims.d[2]);
    const int32_t num_groups = static_cast<int32_t>(inputDesc[4].dims.d[5]);

    if (batch_size <= 0 || num_feat <= 0 || num_embeds <= 0 || num_cams <= 0 ||
        num_levels <= 0 || num_anchors <= 0 || num_pts <= 0 || num_groups <= 0 ||
        (num_embeds % num_groups) != 0) {
        TRT_LOG_ERROR("DFAPlugin", "Invalid DFA dimensions: B=%d feat=%d C=%d cams=%d lvls=%d Q=%d pts=%d grp=%d",
                      batch_size, num_feat, num_embeds, num_cams, num_levels, num_anchors, num_pts, num_groups);
        return 1;
    }

    const auto* spatial_shapes = reinterpret_cast<const int32_t*>(inputs[1]);
    const auto* scale_start_idx = reinterpret_cast<const int32_t*>(inputs[2]);

    if (inputDesc[0].type == DataType::kFLOAT) {
        launch_deformable_aggregation_fp32(
            reinterpret_cast<const float*>(inputs[0]),
            spatial_shapes,
            scale_start_idx,
            reinterpret_cast<const float*>(inputs[3]),
            reinterpret_cast<const float*>(inputs[4]),
            reinterpret_cast<float*>(outputs[0]),
            batch_size, num_feat, num_embeds, num_cams, num_levels,
            num_anchors, num_pts, num_groups, stream);
    } else if (inputDesc[0].type == DataType::kHALF) {
        launch_deformable_aggregation_fp16(
            inputs[0],
            spatial_shapes,
            scale_start_idx,
            inputs[3],
            inputs[4],
            outputs[0],
            batch_size, num_feat, num_embeds, num_cams, num_levels,
            num_anchors, num_pts, num_groups, stream);
    } else {
        TRT_LOG_ERROR("DFAPlugin", "Unsupported DFA data type");
        return 1;
    }

    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

void DeformableAttentionAggrPlugin::destroy() noexcept { delete this; }
int32_t DeformableAttentionAggrPlugin::initialize() noexcept { return 0; }
void DeformableAttentionAggrPlugin::terminate() noexcept {}
size_t DeformableAttentionAggrPlugin::getSerializationSize() const noexcept { return 0; }
void DeformableAttentionAggrPlugin::serialize(void* buffer) const noexcept { (void)buffer; }
void DeformableAttentionAggrPlugin::setPluginNamespace(const char* pluginNamespace) noexcept {
    namespace_ = pluginNamespace ? pluginNamespace : "";
}
const char* DeformableAttentionAggrPlugin::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char* DeformableAttentionAggrPlugin::getPluginType() const noexcept { return kDfaPluginName; }
const char* DeformableAttentionAggrPlugin::getPluginVersion() const noexcept { return kDfaPluginVersion; }
void DeformableAttentionAggrPlugin::attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept {}
void DeformableAttentionAggrPlugin::detachFromContext() noexcept {}

DeformableAttentionAggrPluginCreator::DeformableAttentionAggrPluginCreator() {
    attr_.clear();
    fc_.nbFields = 0;
    fc_.fields = nullptr;
}

IPluginV2DynamicExt* DeformableAttentionAggrPluginCreator::createPlugin(
    const char* name, const PluginFieldCollection* fc) noexcept {
    (void)fc;
    auto* p = new DeformableAttentionAggrPlugin(name ? name : kDfaPluginName);
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

IPluginV2DynamicExt* DeformableAttentionAggrPluginCreator::deserializePlugin(
    const char* name, const void* serialData, size_t serialLength) noexcept {
    auto* p = new DeformableAttentionAggrPlugin(name ? name : kDfaPluginName, serialData, serialLength);
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

void DeformableAttentionAggrPluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept {
    namespace_ = pluginNamespace ? pluginNamespace : "";
}
const char* DeformableAttentionAggrPluginCreator::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char* DeformableAttentionAggrPluginCreator::getPluginName() const noexcept { return kDfaPluginName; }
const char* DeformableAttentionAggrPluginCreator::getPluginVersion() const noexcept { return kDfaPluginVersion; }
const PluginFieldCollection* DeformableAttentionAggrPluginCreator::getFieldNames() noexcept { return &fc_; }

}  // namespace nvinfer1
