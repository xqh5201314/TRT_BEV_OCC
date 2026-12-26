#ifndef __OCCHEAD_PLUGIN_H__
#define __OCCHEAD_PLUGIN_H__

#include <NvInfer.h>
#include <string>
#include <vector>

namespace nvinfer1 {

inline constexpr const char *TRTFusedOccHead_PLUGIN_VERSION = "1";
inline constexpr const char *TRTFusedOccHead_PLUGIN_NAME = "TRT_FusedOccHead";

// Activation codes supported by TRTFusedOccHead
enum OccHeadActivation : int {
    OCC_ACT_SOFTPLUS = 0,
    OCC_ACT_RELU     = 1,
    OCC_ACT_SILU     = 2,
    OCC_ACT_GELU     = 3
};

class TRTFusedOccHead : public IPluginV2DynamicExt {
public:
    TRTFusedOccHead(const std::string &name,
                    int hidden_dim,
                    int num_z,
                    int num_classes,
                    int in_dim = 256,
                    int activation = OCC_ACT_SOFTPLUS,
                    int swap_hw = 1);
    TRTFusedOccHead(const std::string &name, const void *buffer, size_t length);
    TRTFusedOccHead() = delete;
    ~TRTFusedOccHead() override;

    int32_t getNbOutputs() const noexcept override;
    DataType getOutputDataType(int32_t index, DataType const *inputTypes, int32_t nbInputs) const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs *inputs, int32_t nbInputs, IExprBuilder &exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc *inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    void configurePlugin(const DynamicPluginTensorDesc *in, int32_t nbInputs, const DynamicPluginTensorDesc *out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(const PluginTensorDesc *inputs, int32_t nbInputs, const PluginTensorDesc *outputs, int32_t nbOutputs) const noexcept override;
    int32_t enqueue(const PluginTensorDesc *inputDesc, const PluginTensorDesc *outputDesc,
                    const void *const *inputs, void *const *outputs,
                    void *workspace, cudaStream_t stream) noexcept override;

    IPluginV2DynamicExt *clone() const noexcept override;
    void destroy() noexcept override;
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void *buffer) const noexcept override;
    void setPluginNamespace(const char *pluginNamespace) noexcept override;
    const char *getPluginNamespace() const noexcept override;
    const char *getPluginType() const noexcept override;
    const char *getPluginVersion() const noexcept override;
    void attachToContext(cudnnContext *contextCudnn, cublasContext *contextCublas, IGpuAllocator *gpuAllocator) noexcept override;
    void detachFromContext() noexcept override;

private:
    std::string name_;
    std::string namespace_;
    struct {
        int hidden_dim;
        int num_z;
        int num_classes;
        int in_dim;
        int activation;
        int swap_hw;
    } m_;
};

class TRTFusedOccHeadCreator : public IPluginCreator {
public:
    TRTFusedOccHeadCreator();
    ~TRTFusedOccHeadCreator() override;

    IPluginV2DynamicExt *createPlugin(const char *name, const PluginFieldCollection *fc) noexcept override;
    IPluginV2DynamicExt *deserializePlugin(const char *name, const void *serialData, size_t serialLength) noexcept override;
    void setPluginNamespace(const char *pluginNamespace) noexcept override;
    const char *getPluginNamespace() const noexcept override;
    const char *getPluginName() const noexcept override;
    const char *getPluginVersion() const noexcept override;
    const PluginFieldCollection *getFieldNames() noexcept override;

private:
    static PluginFieldCollection fc_;
    static std::vector<PluginField> attr_;
    std::string namespace_;
};

} // namespace nvinfer1

#endif
