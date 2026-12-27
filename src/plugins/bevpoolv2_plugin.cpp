#include "plugins/bevpoolv2_plugin.h"
#include "common.h"
#include <cuda_fp16.h>

void bev_pool_v2(int c, int n_intervals, const float* depth, const float* feat,
                 const int* ranks_depth, const int* ranks_feat, const int* ranks_bev,
                 const int* interval_starts, const int* interval_lengths, float* out, cudaStream_t stream);
void bev_pool_v2_fp16(int c, int n_intervals, const __half* depth, const __half* feat,
                      const int* ranks_depth, const int* ranks_feat, const int* ranks_bev,
                      const int* interval_starts, const int* interval_lengths, __half* out, cudaStream_t stream);

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(TRTBEVPoolV2Creator);

TRTBEVPoolV2::TRTBEVPoolV2(const std::string& name, int output_height, int output_width, int output_z)
    : TrtDynamicPluginBase(name, TRTBEVPoolV2_PLUGIN_NAME, TRTBEVPoolV2_PLUGIN_VERSION) {
    m_.output_height = output_height;
    m_.output_width = output_width;
    m_.output_z = output_z;
}

TRTBEVPoolV2::TRTBEVPoolV2(const std::string& name, const void* buffer, size_t length)
    : TrtDynamicPluginBase(name, TRTBEVPoolV2_PLUGIN_NAME, TRTBEVPoolV2_PLUGIN_VERSION) {
    DeserializePod(buffer, length, m_);
}

IPluginV2DynamicExt* TRTBEVPoolV2::clone() const noexcept {
    return CloneWithNamespace<TRTBEVPoolV2>(name_, &m_, sizeof(m_));
}

DataType TRTBEVPoolV2::getOutputDataType(int32_t, const DataType* inputTypes, int32_t) const noexcept {
    return inputTypes[0];
}

DimsExprs TRTBEVPoolV2::getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t,
                                            IExprBuilder& exprBuilder) noexcept {
    DimsExprs ret{};
    const IDimensionExpr* c_dim = inputs[1].d[inputs[1].nbDims - 1];
    if (m_.output_z > 1) {
        ret.nbDims = 5;
        ret.d[0] = exprBuilder.constant(1);
        ret.d[1] = exprBuilder.constant(m_.output_z);
        ret.d[2] = exprBuilder.constant(m_.output_height);
        ret.d[3] = exprBuilder.constant(m_.output_width);
        ret.d[4] = c_dim;
    } else {
        ret.nbDims = 4;
        ret.d[0] = exprBuilder.constant(1);
        ret.d[1] = exprBuilder.constant(m_.output_height);
        ret.d[2] = exprBuilder.constant(m_.output_width);
        ret.d[3] = c_dim;
    }
    return ret;
}

bool TRTBEVPoolV2::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut,
                                             int32_t, int32_t) noexcept {
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0) return inOut[0].type == DataType::kHALF || inOut[0].type == DataType::kFLOAT;
    if (pos == 1 || pos == 7) return inOut[pos].type == inOut[0].type;
    return inOut[pos].type == DataType::kINT32;
}

int32_t TRTBEVPoolV2::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                              const void* const* inputs, void* const* outputs,
                              void*, cudaStream_t stream) noexcept {
    const Dims feat_dims = inputDesc[1].dims;
    const Dims interval_dims = inputDesc[5].dims;
    const Dims out_dims = outputDesc[0].dims;
    size_t num_points = 1;
    for (int d = 0; d < out_dims.nbDims; ++d) num_points *= static_cast<size_t>(out_dims.d[d]);
    const int c = static_cast<int>(feat_dims.d[feat_dims.nbDims - 1]);
    const int n_int = static_cast<int>(interval_dims.d[0]);

    if (inputDesc[0].type == DataType::kFLOAT) {
        cudaMemsetAsync(outputs[0], 0, num_points * sizeof(float), stream);
        bev_pool_v2(c, n_int, static_cast<const float*>(inputs[0]), static_cast<const float*>(inputs[1]),
                    static_cast<const int*>(inputs[2]), static_cast<const int*>(inputs[3]),
                    static_cast<const int*>(inputs[4]), static_cast<const int*>(inputs[5]),
                    static_cast<const int*>(inputs[6]), static_cast<float*>(outputs[0]), stream);
    } else if (inputDesc[0].type == DataType::kHALF) {
        cudaMemsetAsync(outputs[0], 0, num_points * sizeof(__half), stream);
        bev_pool_v2_fp16(c, n_int, static_cast<const __half*>(inputs[0]), static_cast<const __half*>(inputs[1]),
                         static_cast<const int*>(inputs[2]), static_cast<const int*>(inputs[3]),
                         static_cast<const int*>(inputs[4]), static_cast<const int*>(inputs[5]),
                         static_cast<const int*>(inputs[6]), static_cast<__half*>(outputs[0]), stream);
    } else {
        return 1;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

size_t TRTBEVPoolV2::getSerializationSize() const noexcept { return sizeof(m_); }
void TRTBEVPoolV2::serialize(void* buffer) const noexcept { SerializePod(buffer, m_); }

TRTBEVPoolV2Creator::TRTBEVPoolV2Creator()
    : TrtPluginCreatorBase(TRTBEVPoolV2_PLUGIN_NAME, TRTBEVPoolV2_PLUGIN_VERSION, {
          PluginField{"output_height", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"output_width", nullptr, PluginFieldType::kINT32, 1},
          PluginField{"output_z", nullptr, PluginFieldType::kINT32, 1},
      }) {}

IPluginV2DynamicExt* TRTBEVPoolV2Creator::createPlugin(const char* name, const PluginFieldCollection* fc) noexcept {
    return MakePlugin(name,
                      ReadIntField(fc, "output_height", -1),
                      ReadIntField(fc, "output_width", -1),
                      ReadIntField(fc, "output_z", -1));
}

}  // namespace nvinfer1
