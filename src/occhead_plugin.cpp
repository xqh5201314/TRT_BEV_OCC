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
                               int in_dim, int hidden_dim,
                               int num_z, int num_classes,
                               int activation, bool swap_hw,
                               bool is_nhwc,
                               cudaStream_t stream);

void launch_fused_occhead_fp32(const float *feat_in,
                               const void *w1_t,
                               const void *b1,
                               const void *w2_t,
                               const void *b2,
                               bool weights_fp16,
                               int *occ_out,
                               int H, int W,
                               int in_dim, int hidden_dim,
                               int num_z, int num_classes,
                               int activation, bool swap_hw,
                               cudaStream_t stream);

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(TRTFusedOccHeadCreator);

PluginFieldCollection TRTFusedOccHeadCreator::fc_{};
std::vector<PluginField> TRTFusedOccHeadCreator::attr_;

TRTFusedOccHead::TRTFusedOccHead(const std::string &name,
                                 int hidden_dim,
                                 int num_z,
                                 int num_classes,
                                 int in_dim,
                                 int activation,
                                 int swap_hw)
    : name_(name) {
    m_.hidden_dim = hidden_dim;
    m_.num_z = num_z;
    m_.num_classes = num_classes;
    m_.in_dim = in_dim;
    m_.activation = activation;
    m_.swap_hw = swap_hw;
}

TRTFusedOccHead::TRTFusedOccHead(const std::string &name, const void *buffer, size_t length)
    : name_(name) {
    // Backward compatibility with legacy 3-int serialized engines (M1 256->512->288)
    m_.hidden_dim = 512;
    m_.num_z = 16;
    m_.num_classes = 18;
    m_.in_dim = 256;
    m_.activation = OCC_ACT_SOFTPLUS;
    m_.swap_hw = 1;
    if (buffer != nullptr && length >= sizeof(m_)) {
        memcpy(&m_, buffer, sizeof(m_));
    } else if (buffer != nullptr && length >= 3 * sizeof(int)) {
        memcpy(&m_, buffer, 3 * sizeof(int));
    }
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
    // input[0]: [N, C=in_dim, H, W]
    // swap_hw=1 (perm=[0,3,2,1]): output [N, W, H, num_z]
    // swap_hw=0 (perm=[0,2,3,1]): output [N, H, W, num_z]
    DimsExprs ret;
    ret.nbDims = 4;
    ret.d[0] = inputs[0].d[0];
    if (m_.swap_hw) {
        ret.d[1] = inputs[0].d[3];
        ret.d[2] = inputs[0].d[2];
    } else {
        ret.d[1] = inputs[0].d[2];
        ret.d[2] = inputs[0].d[3];
    }
    ret.d[3] = exprBuilder.constant(m_.num_z);
    return ret;
}

bool TRTFusedOccHead::supportsFormatCombination(int32_t pos, const PluginTensorDesc *inOut,
                                                int32_t nbInputs, int32_t nbOutputs) noexcept {
    (void)nbInputs;
    (void)nbOutputs;
    // input[0]: feat [1, C, H, W] -> FP16 (kHWC8 or kLINEAR) or FP32 (kLINEAR, for PTQ calib / FP32 mode)
    // input[1..4]: packed weight/bias constants -> kLINEAR (kHALF or kFLOAT)
    // output[0]: cls_occ_label [1, W/H, H/W, num_z] -> INT32 kLINEAR
    if (pos == 0) {
        if (inOut[0].type == DataType::kFLOAT) {
            return inOut[0].format == TensorFormat::kLINEAR;
        }
        if (inOut[0].type != DataType::kHALF) return false;
        if (inOut[0].format == TensorFormat::kLINEAR) return true;
        if (inOut[0].format == TensorFormat::kHWC8) {
            int c = (inOut[0].dims.nbDims >= 2 && inOut[0].dims.d[1] > 0) ? inOut[0].dims.d[1] : m_.in_dim;
            return (c % 8) == 0;
        }
        return false;
    } else if (pos >= 1 && pos <= 4) {
        if (inOut[pos].format != TensorFormat::kLINEAR) return false;
        if (inOut[0].type == DataType::kHALF) {
            return inOut[pos].type == DataType::kHALF;
        }
        // In FP32 mode (including TRT INT8 calibration), accept either FP32 or FP16 constant weights
        if (pos == 1) {
            return inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF;
        }
        return inOut[pos].type == inOut[1].type;
    } else if (pos == 5) {
        return inOut[pos].type == DataType::kINT32 && inOut[pos].format == TensorFormat::kLINEAR;
    }
    return false;
}

void TRTFusedOccHead::configurePlugin(const DynamicPluginTensorDesc *in, int32_t nbInputs,
                                      const DynamicPluginTensorDesc *out, int32_t nbOutputs) noexcept {
    (void)nbInputs;
    (void)out;
    (void)nbOutputs;
    if (in[0].desc.dims.nbDims >= 2 && in[0].desc.dims.d[1] > 0) {
        m_.in_dim = in[0].desc.dims.d[1];
    }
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
    const int B = static_cast<int>(inputDesc[0].dims.d[0]);
    const int in_dim = static_cast<int>(inputDesc[0].dims.d[1]);
    const int H = static_cast<int>(inputDesc[0].dims.d[2]);
    const int W = static_cast<int>(inputDesc[0].dims.d[3]);
    const bool is_nhwc = (inputDesc[0].format == TensorFormat::kHWC8);
    const size_t in_stride = static_cast<size_t>(in_dim) * H * W;
    const size_t out_stride = static_cast<size_t>(H) * W * m_.num_z;

    for (int b = 0; b < B; ++b) {
        if (inputDesc[0].type == DataType::kFLOAT) {
            launch_fused_occhead_fp32(
                reinterpret_cast<const float *>(inputs[0]) + b * in_stride,
                inputs[1], inputs[2], inputs[3], inputs[4],
                (inputDesc[1].type == DataType::kHALF),
                reinterpret_cast<int *>(outputs[0]) + b * out_stride,
                H, W, in_dim, m_.hidden_dim,
                m_.num_z, m_.num_classes,
                m_.activation, (m_.swap_hw != 0),
                stream);
        } else {
            launch_fused_occhead_fp16(
                reinterpret_cast<const __half *>(inputs[0]) + b * in_stride,
                reinterpret_cast<const __half *>(inputs[1]),
                reinterpret_cast<const __half *>(inputs[2]),
                reinterpret_cast<const __half *>(inputs[3]),
                reinterpret_cast<const __half *>(inputs[4]),
                reinterpret_cast<int *>(outputs[0]) + b * out_stride,
                H, W, in_dim, m_.hidden_dim,
                m_.num_z, m_.num_classes,
                m_.activation, (m_.swap_hw != 0),
                is_nhwc, stream);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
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
    attr_.emplace_back(PluginField("in_dim", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("activation", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("swap_hw", nullptr, PluginFieldType::kINT32, 1));
    fc_.nbFields = static_cast<int32_t>(attr_.size());
    fc_.fields = attr_.data();
}

TRTFusedOccHeadCreator::~TRTFusedOccHeadCreator() {}

IPluginV2DynamicExt *TRTFusedOccHeadCreator::createPlugin(const char *name, const PluginFieldCollection *fc) noexcept {
    int hidden_dim = 512;
    int num_z = 16;
    int num_classes = 18;
    int in_dim = 256;
    int activation = OCC_ACT_SOFTPLUS;
    int swap_hw = 1;
    for (int i = 0; i < fc->nbFields; ++i) {
        std::string fname(fc->fields[i].name);
        if (fname == "hidden_dim") {
            hidden_dim = *reinterpret_cast<const int *>(fc->fields[i].data);
        } else if (fname == "num_z") {
            num_z = *reinterpret_cast<const int *>(fc->fields[i].data);
        } else if (fname == "num_classes") {
            num_classes = *reinterpret_cast<const int *>(fc->fields[i].data);
        } else if (fname == "in_dim") {
            in_dim = *reinterpret_cast<const int *>(fc->fields[i].data);
        } else if (fname == "activation") {
            activation = *reinterpret_cast<const int *>(fc->fields[i].data);
        } else if (fname == "swap_hw") {
            swap_hw = *reinterpret_cast<const int *>(fc->fields[i].data);
        }
    }
    auto *p = new TRTFusedOccHead(name, hidden_dim, num_z, num_classes, in_dim, activation, swap_hw);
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
