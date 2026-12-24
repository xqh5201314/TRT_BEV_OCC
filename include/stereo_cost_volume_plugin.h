#ifndef __STEREO_COST_VOLUME_PLUGIN_H__
#define __STEREO_COST_VOLUME_PLUGIN_H__

#include <NvInfer.h>
#include <string>
#include <vector>

namespace {
static const char *STEREO_CV_PLUGIN_NAME{"StereoCostVolume"};
static const char *STEREO_CV_PLUGIN_VERSION{"1"};
} // namespace

namespace nvinfer1 {

struct StereoCostVolumeParams {
    float depth_start;
    float depth_end;
    float depth_step;
    int depth_num;
    int sid;
    float bias;
    int input_h;
    int input_w;
};

class StereoCostVolumePlugin : public IPluginV2DynamicExt {
private:
    const std::string name_;
    std::string namespace_;
    StereoCostVolumeParams m_;
    void *nhwc_buf_ = nullptr;
    size_t nhwc_buf_bytes_ = 0;

    void ensureNhwcBuffer(size_t bytes) noexcept;
    void releaseNhwcBuffer() noexcept;

public:
    StereoCostVolumePlugin() = delete;
    StereoCostVolumePlugin(const std::string &name, const StereoCostVolumeParams &params);
    StereoCostVolumePlugin(const std::string &name, const void *buffer, size_t length);
    ~StereoCostVolumePlugin() override;

    // IPluginV2
    const char *getPluginType() const noexcept override;
    const char *getPluginVersion() const noexcept override;
    int32_t getNbOutputs() const noexcept override;
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void *buffer) const noexcept override;
    void destroy() noexcept override;
    void setPluginNamespace(const char *pluginNamespace) noexcept override;
    const char *getPluginNamespace() const noexcept override;

    // IPluginV2Ext
    DataType getOutputDataType(int32_t index, DataType const *inputTypes, int32_t nbInputs) const noexcept override;
    void attachToContext(cudnnContext *contextCudnn, cublasContext *contextCublas, IGpuAllocator *gpuAllocator) noexcept override;
    void detachFromContext() noexcept override;

    // IPluginV2DynamicExt
    IPluginV2DynamicExt *clone() const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs *inputs, int32_t nbInputs, IExprBuilder &exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    void configurePlugin(const DynamicPluginTensorDesc *in, int32_t nbInputs, const DynamicPluginTensorDesc *out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(const PluginTensorDesc *inputs, int32_t nbInputs, const PluginTensorDesc *outputs, int32_t nbOutputs) const noexcept override;
    int32_t enqueue(const PluginTensorDesc *inputDesc, const PluginTensorDesc *outputDesc,
                    const void *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream) noexcept override;

protected:
    using nvinfer1::IPluginV2::enqueue;
    using nvinfer1::IPluginV2::getOutputDimensions;
    using nvinfer1::IPluginV2::getWorkspaceSize;
    using nvinfer1::IPluginV2Ext::configurePlugin;
};

class StereoCostVolumePluginCreator : public IPluginCreator {
private:
    static PluginFieldCollection fc_;
    static std::vector<PluginField> attr_;
    std::string namespace_;

public:
    StereoCostVolumePluginCreator();
    ~StereoCostVolumePluginCreator() override;

    const char *getPluginName() const noexcept override;
    const char *getPluginVersion() const noexcept override;
    const PluginFieldCollection *getFieldNames() noexcept override;
    IPluginV2DynamicExt *createPlugin(const char *name, const PluginFieldCollection *fc) noexcept override;
    IPluginV2DynamicExt *deserializePlugin(const char *name, const void *serialData, size_t serialLength) noexcept override;
    void setPluginNamespace(const char *pluginNamespace) noexcept override;
    const char *getPluginNamespace() const noexcept override;
};

} // namespace nvinfer1

#endif // __STEREO_COST_VOLUME_PLUGIN_H__
