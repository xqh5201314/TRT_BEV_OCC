#include "occhead_plugin.h"
#include "common.h"
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstring>

void launch_fused_occhead_fp16(const __half *feat_in,
                               const __half *w1_t,
                               const __half *b1,
                               const __half *w2_t,
                               const __half *b2,
                               int *occ_out,
                               int H, int W,
                               bool is_nhwc,
                               cudaStream_t stream);

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(TRTFusedOccHeadCreator);

PluginFieldCollection TRTFusedOccHeadCreator::fc_{};
std::vector<PluginField> TRTFusedOccHeadCreator::attr_;

TRTFusedOccHead::TRTFusedOccHead(const std::string &name, int hidden_dim, int num_z, int num_classes)
    : name_(name) {
    m_.hidden_dim = hidden_dim;
    m_.num_z = num_z;
    m_.num_classes = num_classes;
}

TRTFusedOccHead::TRTFusedOccHead(const std::string &name, const void *buffer, size_t length)
    : name_(name) {
    (void)length;
    memcpy(&m_, buffer, sizeof(m_));
}

TRTFusedOccHead::~TRTFusedOccHead() {}

IPluginV2DynamicExt *TRTFusedOccHead::clone() const noexcept {
    auto *p = new TRTFusedOccHead(name_, &m_, sizeof(m_));
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

int32_t TRTFusedOccHead::getNbOutputs() const noexcept {
    return 1;
}

DataType TRTFusedOccHead::getOutputDataType(int32_t index, DataType const *inputTypes, int32_t nbInputs) const noexcept {
    (void)index;
    (void)inputTypes;
    (void)nbInputs;
    return DataType::kINT32;
}

DimsExprs TRTFusedOccHead::getOutputDimensions(int32_t outputIndex, const DimsExprs *inputs,
                                               int32_t nbInputs, IExprBuilder &exprBuilder) noexcept {
    (void)outputIndex;
    (void)nbInputs;
    // input[0]: [N, C=256, H=200, W=200]
    // output[0]: [N, W=200, H=200, num_z=16] (absorbing Transpose_196 perm=[0,3,2,1])
    DimsExprs ret;
    ret.nbDims = 4;
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = inputs[0].d[3];
    ret.d[2] = inputs[0].d[2];
    ret.d[3] = exprBuilder.constant(m_.num_z);
    return ret;
}

bool TRTFusedOccHead::supportsFormatCombination(int32_t pos, const PluginTensorDesc *inOut,
                                                int32_t nbInputs, int32_t nbOutputs) noexcept {
    (void)nbInputs;
    (void)nbOutputs;
    // input[0]: feat [1, 256, 200, 200] -> FP16 kHWC8 (zero-reformat from Conv_194) or kLINEAR
    // input[1..4]: packed FP16 weight/bias constants -> FP16 kLINEAR
    // output[0]: cls_occ_label [1, 200, 200, 16] -> INT32 kLINEAR
    if (pos == 0) {
        return inOut[0].type == DataType::kHALF &&
               (inOut[0].format == TensorFormat::kHWC8 || inOut[0].format == TensorFormat::kLINEAR);
    } else if (pos >= 1 && pos <= 4) {
        return inOut[pos].type == DataType::kHALF && inOut[pos].format == TensorFormat::kLINEAR;
    } else if (pos == 5) {
        return inOut[pos].type == DataType::kINT32 && inOut[pos].format == TensorFormat::kLINEAR;
    }
    return false;
}

void TRTFusedOccHead::configurePlugin(const DynamicPluginTensorDesc *in, int32_t nbInputs,
                                      const DynamicPluginTensorDesc *out, int32_t nbOutputs) noexcept {
    (void)in;
    (void)nbInputs;
    (void)out;
    (void)nbOutputs;
}

size_t TRTFusedOccHead::getWorkspaceSize(const PluginTensorDesc *inputs, int32_t nbInputs,
                                         const PluginTensorDesc *outputs, int32_t nbOutputs) const noexcept {
    (void)inputs;
    (void)nbInputs;
    (void)outputs;
    (void)nbOutputs;
    return 0;
}

int32_t TRTFusedOccHead::enqueue(const PluginTensorDesc *inputDesc, const PluginTensorDesc *outputDesc,
                                 const void *const *inputs, void *const *outputs,
                                 void *workspace, cudaStream_t stream) noexcept {
    (void)outputDesc;
    (void)workspace;
    const int H = inputDesc[0].dims.d[2];
    const int W = inputDesc[0].dims.d[3];
    const bool is_nhwc = (inputDesc[0].format == TensorFormat::kHWC8);

    launch_fused_occhead_fp16(
        reinterpret_cast<const __half *>(inputs[0]),
        reinterpret_cast<const __half *>(inputs[1]),
        reinterpret_cast<const __half *>(inputs[2]),
        reinterpret_cast<const __half *>(inputs[3]),
        reinterpret_cast<const __half *>(inputs[4]),
        reinterpret_cast<int *>(outputs[0]),
        H, W, is_nhwc, stream);
    return 0;
}

void TRTFusedOccHead::destroy() noexcept { delete this; }
int32_t TRTFusedOccHead::initialize() noexcept { return 0; }
void TRTFusedOccHead::terminate() noexcept {}
size_t TRTFusedOccHead::getSerializationSize() const noexcept { return sizeof(m_); }
void TRTFusedOccHead::serialize(void *buffer) const noexcept { memcpy(buffer, &m_, sizeof(m_)); }
void TRTFusedOccHead::setPluginNamespace(const char *pluginNamespace) noexcept { namespace_ = pluginNamespace; }
const char *TRTFusedOccHead::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char *TRTFusedOccHead::getPluginType() const noexcept { return TRTFusedOccHead_PLUGIN_NAME; }
const char *TRTFusedOccHead::getPluginVersion() const noexcept { return TRTFusedOccHead_PLUGIN_VERSION; }
void TRTFusedOccHead::attachToContext(cudnnContext *, cublasContext *, IGpuAllocator *) noexcept {}
void TRTFusedOccHead::detachFromContext() noexcept {}

TRTFusedOccHeadCreator::TRTFusedOccHeadCreator() {
    attr_.clear();
    attr_.emplace_back(PluginField("hidden_dim", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("num_z", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("num_classes", nullptr, PluginFieldType::kINT32, 1));
    fc_.nbFields = static_cast<int32_t>(attr_.size());
    fc_.fields = attr_.data();
}

TRTFusedOccHeadCreator::~TRTFusedOccHeadCreator() {}

IPluginV2DynamicExt *TRTFusedOccHeadCreator::createPlugin(const char *name, const PluginFieldCollection *fc) noexcept {
    int hidden_dim = 512;
    int num_z = 16;
    int num_classes = 18;
    for (int i = 0; i < fc->nbFields; ++i) {
        std::string fname(fc->fields[i].name);
        if (fname == "hidden_dim") {
            hidden_dim = *reinterpret_cast<const int *>(fc->fields[i].data);
        } else if (fname == "num_z") {
            num_z = *reinterpret_cast<const int *>(fc->fields[i].data);
        } else if (fname == "num_classes") {
            num_classes = *reinterpret_cast<const int *>(fc->fields[i].data);
        }
    }
    auto *p = new TRTFusedOccHead(name, hidden_dim, num_z, num_classes);
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

IPluginV2DynamicExt *TRTFusedOccHeadCreator::deserializePlugin(const char *name, const void *serialData, size_t serialLength) noexcept {
    auto *p = new TRTFusedOccHead(name, serialData, serialLength);
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

void TRTFusedOccHeadCreator::setPluginNamespace(const char *pluginNamespace) noexcept { namespace_ = pluginNamespace; }
const char *TRTFusedOccHeadCreator::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char *TRTFusedOccHeadCreator::getPluginName() const noexcept { return TRTFusedOccHead_PLUGIN_NAME; }
const char *TRTFusedOccHeadCreator::getPluginVersion() const noexcept { return TRTFusedOccHead_PLUGIN_VERSION; }
const PluginFieldCollection *TRTFusedOccHeadCreator::getFieldNames() noexcept { return &fc_; }

} // namespace nvinfer1
