#include "stereo_cost_volume_plugin.h"
#include "common.h"
#include <cuda_runtime_api.h>
#include <cstring>

void customStereoCostVolumePlugin(const nvinfer1::PluginTensorDesc *inputDesc,
                                  const nvinfer1::PluginTensorDesc *outputDesc,
                                  const void *const *inputs,
                                  void *const *outputs,
                                  void *nhwc_scratch,
                                  const nvinfer1::StereoCostVolumeParams &params,
                                  cudaStream_t stream) noexcept;

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(StereoCostVolumePluginCreator);

PluginFieldCollection StereoCostVolumePluginCreator::fc_{};
std::vector<PluginField> StereoCostVolumePluginCreator::attr_;

void StereoCostVolumePlugin::ensureNhwcBuffer(size_t bytes) noexcept {
    if (bytes == 0 || (nhwc_buf_ != nullptr && nhwc_buf_bytes_ >= bytes)) return;
    releaseNhwcBuffer();
    if (cudaMalloc(&nhwc_buf_, bytes) == cudaSuccess) {
        nhwc_buf_bytes_ = bytes;
    } else {
        nhwc_buf_ = nullptr;
        nhwc_buf_bytes_ = 0;
    }
}

void StereoCostVolumePlugin::releaseNhwcBuffer() noexcept {
    if (nhwc_buf_ != nullptr) {
        cudaFree(nhwc_buf_);
        nhwc_buf_ = nullptr;
        nhwc_buf_bytes_ = 0;
    }
}

StereoCostVolumePlugin::StereoCostVolumePlugin(const std::string &name, const StereoCostVolumeParams &params)
    : name_(name), m_(params) {}

StereoCostVolumePlugin::StereoCostVolumePlugin(const std::string &name, const void *buffer, size_t length)
    : name_(name) {
    memset(&m_, 0, sizeof(m_));
    if (length >= sizeof(m_)) {
        memcpy(&m_, buffer, sizeof(m_));
    }
}

StereoCostVolumePlugin::~StereoCostVolumePlugin() {
    releaseNhwcBuffer();
}

IPluginV2DynamicExt *StereoCostVolumePlugin::clone() const noexcept {
    auto *p = new StereoCostVolumePlugin(name_, m_);
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

int32_t StereoCostVolumePlugin::getNbOutputs() const noexcept {
    return 1;
}

DataType StereoCostVolumePlugin::getOutputDataType(int32_t index, DataType const *inputTypes,
                                                   int32_t nbInputs) const noexcept {
    return inputTypes[0];
}

DimsExprs StereoCostVolumePlugin::getOutputDimensions(int32_t outputIndex, const DimsExprs *inputs,
                                                      int32_t nbInputs, IExprBuilder &exprBuilder) noexcept {
    // inputs[0]: prev_stereo_feat [N, C, H, W]
    // output[0]: cost_volume      [N, D, H, W]
    DimsExprs ret;
    ret.nbDims = 4;
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = exprBuilder.constant(m_.depth_num);
    ret.d[2] = inputs[0].d[2];
    ret.d[3] = inputs[0].d[3];
    return ret;
}

bool StereoCostVolumePlugin::supportsFormatCombination(int32_t pos, const PluginTensorDesc *inOut,
                                                       int32_t nbInputs, int32_t nbOutputs) noexcept {
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0) {
        return inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF;
    } else if (pos == 1) {
        return inOut[1].type == inOut[0].type;
    } else if (pos == 2 || pos == 3) {
        return inOut[pos].type == DataType::kFLOAT;
    } else if (pos == 4) {
        return inOut[pos].type == DataType::kINT32;
    } else if (pos == 5) {
        return inOut[5].type == inOut[0].type;
    }
    return false;
}

void StereoCostVolumePlugin::configurePlugin(const DynamicPluginTensorDesc *in, int32_t nbInputs,
                                             const DynamicPluginTensorDesc *out, int32_t nbOutputs) noexcept {
    if (nbInputs > 0 && in[0].desc.dims.nbDims == 4) {
        const auto &d = in[0].desc.dims;
        if (d.d[0] > 0 && d.d[1] > 0 && d.d[2] > 0 && d.d[3] > 0) {
            size_t elem_sz = (in[0].desc.type == DataType::kHALF) ? 2 : 4;
            size_t one_tensor = static_cast<size_t>(d.d[0]) * d.d[1] * d.d[2] * d.d[3] * elem_sz;
            // Align each NHWC buffer to 256 bytes; need 2 tensors (prev_nhwc + curr_nhwc)
            size_t aligned = (one_tensor + 255) & ~static_cast<size_t>(255);
            ensureNhwcBuffer(aligned * 2);
        }
    }
}

size_t StereoCostVolumePlugin::getWorkspaceSize(const PluginTensorDesc *inputs, int32_t nbInputs,
                                                const PluginTensorDesc *outputs, int32_t nbOutputs) const noexcept {
    return 0;
}

int32_t StereoCostVolumePlugin::enqueue(const PluginTensorDesc *inputDesc, const PluginTensorDesc *outputDesc,
                                        const void *const *inputs, void *const *outputs,
                                        void *workspace, cudaStream_t stream) noexcept {
    const auto &d = inputDesc[0].dims;
    size_t elem_sz = (inputDesc[0].type == DataType::kHALF) ? 2 : 4;
    size_t one_tensor = static_cast<size_t>(d.d[0]) * d.d[1] * d.d[2] * d.d[3] * elem_sz;
    size_t aligned = (one_tensor + 255) & ~static_cast<size_t>(255);
    if (nhwc_buf_ == nullptr || nhwc_buf_bytes_ < aligned * 2) {
        ensureNhwcBuffer(aligned * 2);
    }
    customStereoCostVolumePlugin(inputDesc, outputDesc, inputs, outputs, nhwc_buf_, m_, stream);
    return 0;
}

void StereoCostVolumePlugin::destroy() noexcept { delete this; }
int32_t StereoCostVolumePlugin::initialize() noexcept { return 0; }
void StereoCostVolumePlugin::terminate() noexcept { releaseNhwcBuffer(); }
size_t StereoCostVolumePlugin::getSerializationSize() const noexcept { return sizeof(m_); }
void StereoCostVolumePlugin::serialize(void *buffer) const noexcept { memcpy(buffer, &m_, sizeof(m_)); }
void StereoCostVolumePlugin::setPluginNamespace(const char *pluginNamespace) noexcept { namespace_ = pluginNamespace; }
const char *StereoCostVolumePlugin::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char *StereoCostVolumePlugin::getPluginType() const noexcept { return STEREO_CV_PLUGIN_NAME; }
const char *StereoCostVolumePlugin::getPluginVersion() const noexcept { return STEREO_CV_PLUGIN_VERSION; }
void StereoCostVolumePlugin::attachToContext(cudnnContext *, cublasContext *, IGpuAllocator *) noexcept {}
void StereoCostVolumePlugin::detachFromContext() noexcept {}

StereoCostVolumePluginCreator::StereoCostVolumePluginCreator() {
    attr_.clear();
    attr_.emplace_back(PluginField("depth_start", nullptr, PluginFieldType::kFLOAT32, 1));
    attr_.emplace_back(PluginField("depth_end", nullptr, PluginFieldType::kFLOAT32, 1));
    attr_.emplace_back(PluginField("depth_step", nullptr, PluginFieldType::kFLOAT32, 1));
    attr_.emplace_back(PluginField("depth_num", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("sid", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("bias", nullptr, PluginFieldType::kFLOAT32, 1));
    attr_.emplace_back(PluginField("input_h", nullptr, PluginFieldType::kINT32, 1));
    attr_.emplace_back(PluginField("input_w", nullptr, PluginFieldType::kINT32, 1));
    fc_.nbFields = static_cast<int32_t>(attr_.size());
    fc_.fields = attr_.data();
}

StereoCostVolumePluginCreator::~StereoCostVolumePluginCreator() {}

IPluginV2DynamicExt *StereoCostVolumePluginCreator::createPlugin(const char *name,
                                                                 const PluginFieldCollection *fc) noexcept {
    StereoCostVolumeParams p;
    p.depth_start = 1.0f;
    p.depth_end = 45.0f;
    p.depth_step = 0.5f;
    p.depth_num = 88;
    p.sid = 0;
    p.bias = 5.0f;
    p.input_h = 256;
    p.input_w = 704;

    if (fc) {
        for (int i = 0; i < fc->nbFields; ++i) {
            const PluginField &f = fc->fields[i];
            std::string fname(f.name);
            if (fname == "depth_start" && f.data) p.depth_start = *static_cast<const float *>(f.data);
            else if (fname == "depth_end" && f.data) p.depth_end = *static_cast<const float *>(f.data);
            else if (fname == "depth_step" && f.data) p.depth_step = *static_cast<const float *>(f.data);
            else if (fname == "depth_num" && f.data) p.depth_num = *static_cast<const int32_t *>(f.data);
            else if (fname == "sid" && f.data) p.sid = *static_cast<const int32_t *>(f.data);
            else if (fname == "bias" && f.data) p.bias = *static_cast<const float *>(f.data);
            else if (fname == "input_h" && f.data) p.input_h = *static_cast<const int32_t *>(f.data);
            else if (fname == "input_w" && f.data) p.input_w = *static_cast<const int32_t *>(f.data);
        }
    }
    auto *obj = new StereoCostVolumePlugin(name, p);
    obj->setPluginNamespace(namespace_.c_str());
    return obj;
}

IPluginV2DynamicExt *StereoCostVolumePluginCreator::deserializePlugin(const char *name,
                                                                      const void *serialData,
                                                                      size_t serialLength) noexcept {
    auto *obj = new StereoCostVolumePlugin(name, serialData, serialLength);
    obj->setPluginNamespace(namespace_.c_str());
    return obj;
}

void StereoCostVolumePluginCreator::setPluginNamespace(const char *pluginNamespace) noexcept { namespace_ = pluginNamespace; }
const char *StereoCostVolumePluginCreator::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char *StereoCostVolumePluginCreator::getPluginName() const noexcept { return STEREO_CV_PLUGIN_NAME; }
const char *StereoCostVolumePluginCreator::getPluginVersion() const noexcept { return STEREO_CV_PLUGIN_VERSION; }
const PluginFieldCollection *StereoCostVolumePluginCreator::getFieldNames() noexcept { return &fc_; }

} // namespace nvinfer1
