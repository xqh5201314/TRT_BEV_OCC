#include "plugins/occhead_plugin.h"
#include "common.h"
#include <cuda_fp16.h>

void launch_fused_occhead_fp16(const __half* feat_in, const __half* w1_t, const __half* b1,
                               const __half* w2_t, const __half* b2, int* occ_out,
                               int H, int W, int in_dim, int hidden_dim, int num_z, int num_classes,
                               int activation, bool swap_hw, bool is_nhwc, cudaStream_t stream);

void launch_fused_occhead_fp32(const float* feat_in, const void* w1_t, const void* b1,
                               const void* w2_t, const void* b2, bool weights_fp16, int* occ_out,
                               int H, int W, int in_dim, int hidden_dim, int num_z, int num_classes,
                               int activation, bool swap_hw, cudaStream_t stream);

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(TRTFusedOccHeadCreator);

TRTFusedOccHead::TRTFusedOccHead(const std::string& name, int hidden_dim, int num_z, int num_classes,
                                 int in_dim, int activation, int swap_hw)
    : TrtDynamicPluginBase(name, TRTFusedOccHead_PLUGIN_NAME, TRTFusedOccHead_PLUGIN_VERSION) {
    m_.hidden_dim = hidden_dim;
    m_.num_z = num_z;
    m_.num_classes = num_classes;
    m_.in_dim = in_dim;
    m_.activation = activation;
    m_.swap_hw = swap_hw;
}

TRTFusedOccHead::TRTFusedOccHead(const std::string& name, const void* buffer, size_t length)
    : TrtDynamicPluginBase(name, TRTFusedOccHead_PLUGIN_NAME, TRTFusedOccHead_PLUGIN_VERSION) {
    // Backward compatibility with legacy 3-int serialized engines (M1 256->512->288)
    if (buffer != nullptr && length >= sizeof(m_)) {
        std::memcpy(static_cast<void*>(&m_), buffer, sizeof(m_));
    } else if (buffer != nullptr && length >= 3 * sizeof(int)) {
        std::memcpy(static_cast<void*>(&m_), buffer, 3 * sizeof(int));
    }
}

IPluginV2DynamicExt* TRTFusedOccHead::clone() const noexcept {
    return CloneWithNamespace<TRTFusedOccHead>(name_, &m_, sizeof(m_));
}

DataType TRTFusedOccHead::getOutputDataType(int32_t, const DataType*, int32_t) const noexcept {
    return DataType::kINT32;
}

DimsExprs TRTFusedOccHead::getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t,
                                               IExprBuilder& exprBuilder) noexcept {
    DimsExprs ret{};
    ret.nbDims = 4;
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = m_.swap_hw ? inputs[0].d[3] : inputs[0].d[2];
    ret.d[2] = m_.swap_hw ? inputs[0].d[2] : inputs[0].d[3];
    ret.d[3] = exprBuilder.constant(m_.num_z);
    return ret;
}

bool TRTFusedOccHead::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                                int32_t, int32_t) noexcept {
    if (pos == 0) {
        if (inOut[0].type == DataType::kFLOAT) return inOut[0].format == TensorFormat::kLINEAR;
        if (inOut[0].type != DataType::kHALF) return false;
        if (inOut[0].format == TensorFormat::kLINEAR) return true;
        if (inOut[0].format == TensorFormat::kHWC8) {
            int c = (inOut[0].dims.nbDims >= 2 && inOut[0].dims.d[1] > 0) ? inOut[0].dims.d[1] : m_.in_dim;
            return (c % 8) == 0;
        }
        return false;
    }
    if (pos >= 1 && pos <= 4) {
        if (inOut[pos].format != TensorFormat::kLINEAR) return false;
        if (inOut[0].type == DataType::kHALF) return inOut[pos].type == DataType::kHALF;
        if (pos == 1) return inOut[1].type == DataType::kFLOAT || inOut[1].type == DataType::kHALF;
        return inOut[pos].type == inOut[1].type;
    }
    return pos == 5 && inOut[5].type == DataType::kINT32 && inOut[5].format == TensorFormat::kLINEAR;
}

void TRTFusedOccHead::configurePlugin(const DynamicPluginTensorDesc* in, int32_t,
                                      const DynamicPluginTensorDesc*, int32_t) noexcept {
    if (in[0].desc.dims.nbDims >= 2 && in[0].desc.dims.d[1] > 0) {
        m_.in_dim = static_cast<int>(in[0].desc.dims.d[1]);
    }
}

int32_t TRTFusedOccHead::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc*,
                                 const void* const* inputs, void* const* outputs,
                                 void*, cudaStream_t stream) noexcept {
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
                static_cast<const float*>(inputs[0]) + b * in_stride,
                inputs[1], inputs[2], inputs[3], inputs[4], (inputDesc[1].type == DataType::kHALF),
                static_cast<int*>(outputs[0]) + b * out_stride,
                H, W, in_dim, m_.hidden_dim, m_.num_z, m_.num_classes,
                m_.activation, m_.swap_hw != 0, stream);
        } else {
            launch_fused_occhead_fp16(
                static_cast<const __half*>(inputs[0]) + b * in_stride,
                static_cast<const __half*>(inputs[1]), static_cast<const __half*>(inputs[2]),
                static_cast<const __half*>(inputs[3]), static_cast<const __half*>(inputs[4]),
                static_cast<int*>(outputs[0]) + b * out_stride,
                H, W, in_dim, m_.hidden_dim, m_.num_z, m_.num_classes,
                m_.activation, m_.swap_hw != 0, is_nhwc, stream);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

size_t TRTFusedOccHead::getSerializationSize() const noexcept { return sizeof(m_); }
void TRTFusedOccHead::serialize(void* buffer) const noexcept { SerializePod(buffer, m_); }

TRTFusedOccHeadCreator::TRTFusedOccHeadCreator()
    : TrtPluginCreatorBase(TRTFusedOccHead_PLUGIN_NAME, TRTFusedOccHead_PLUGIN_VERSION, {
          PluginField{"hidden_dim", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"num_z", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"num_classes", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"in_dim", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"activation", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"swap_hw", nullptr, PluginFieldType::kINT32, 1},
      }) {}

IPluginV2DynamicExt* TRTFusedOccHeadCreator::createPlugin(const char* name, const PluginFieldCollection* fc) noexcept {
    return MakePlugin(name,
                      ReadIntField(fc, "hidden_dim", 512),
                      ReadIntField(fc, "num_z", 16),
                      ReadIntField(fc, "num_classes", 18),
                      ReadIntField(fc, "in_dim", 256),
                      ReadIntField(fc, "activation", OCC_ACT_SOFTPLUS),
                      ReadIntField(fc, "swap_hw", 1));
}

}  // namespace nvinfer1
