#pragma once

#include <NvInfer.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace nvinfer1 {

// ============================================================================
// Shared TensorRT IPluginV2DynamicExt & IPluginCreator Base Classes
// Eliminates ~500 LOC of repeated boilerplate across all 7 custom plugins
// while preserving 100% binary-identical serialized engine formats.
// ============================================================================

class TrtDynamicPluginBase : public IPluginV2DynamicExt {
public:
    TrtDynamicPluginBase(std::string name, const char* type, const char* version)
        : name_(std::move(name)), type_(type), version_(version) {}

    ~TrtDynamicPluginBase() override = default;

    const char* getPluginType() const noexcept override { return type_; }
    const char* getPluginVersion() const noexcept override { return version_; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void* buffer) const noexcept override { (void)buffer; }
    void destroy() noexcept override { delete this; }
    void setPluginNamespace(const char* pluginNamespace) noexcept override {
        namespace_ = pluginNamespace ? pluginNamespace : "";
    }
    const char* getPluginNamespace() const noexcept override { return namespace_.c_str(); }
    void attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept override {}
    void detachFromContext() noexcept override {}
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t,
                         const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t,
                            const PluginTensorDesc*, int32_t) const noexcept override {
        return 0;
    }

protected:
    using IPluginV2::enqueue;
    using IPluginV2::getOutputDimensions;
    using IPluginV2::getWorkspaceSize;
    using IPluginV2Ext::configurePlugin;

    template <typename Pod>
    static void DeserializePod(const void* buf, size_t len, Pod& out) noexcept {
        if (buf != nullptr && len >= sizeof(Pod)) {
            std::memcpy(static_cast<void*>(&out), buf, sizeof(Pod));
        }
    }

    template <typename Pod>
    static void SerializePod(void* buf, const Pod& in) noexcept {
        if (buf != nullptr) {
            std::memcpy(buf, static_cast<const void*>(&in), sizeof(Pod));
        }
    }

    template <typename Derived, typename... Args>
    IPluginV2DynamicExt* CloneWithNamespace(Args&&... args) const noexcept {
        auto* p = new Derived(std::forward<Args>(args)...);
        p->setPluginNamespace(namespace_.c_str());
        return p;
    }

    std::string name_;
    std::string namespace_;
    const char* type_ = "";
    const char* version_ = "1";
};

template <typename PluginT>
class TrtPluginCreatorBase : public IPluginCreator {
public:
    TrtPluginCreatorBase(const char* name, const char* version,
                         std::initializer_list<PluginField> fields = {})
        : name_(name), version_(version), attr_(fields) {
        fc_.nbFields = static_cast<int32_t>(attr_.size());
        fc_.fields = attr_.empty() ? nullptr : attr_.data();
    }

    ~TrtPluginCreatorBase() override = default;

    const char* getPluginName() const noexcept override { return name_; }
    const char* getPluginVersion() const noexcept override { return version_; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }

    void setPluginNamespace(const char* pluginNamespace) noexcept override {
        namespace_ = pluginNamespace ? pluginNamespace : "";
    }
    const char* getPluginNamespace() const noexcept override { return namespace_.c_str(); }

    IPluginV2DynamicExt* deserializePlugin(const char* name,
                                           const void* serialData,
                                           size_t serialLength) noexcept override {
        auto* p = new PluginT(name ? name : name_, serialData, serialLength);
        p->setPluginNamespace(namespace_.c_str());
        return p;
    }

protected:
    static int32_t ReadIntField(const PluginFieldCollection* fc, const char* key, int32_t def) noexcept {
        if (!fc || !fc->fields) return def;
        for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (fc->fields[i].name && fc->fields[i].data && std::strcmp(fc->fields[i].name, key) == 0) {
                return *static_cast<const int32_t*>(fc->fields[i].data);
            }
        }
        return def;
    }

    static float ReadFloatField(const PluginFieldCollection* fc, const char* key, float def) noexcept {
        if (!fc || !fc->fields) return def;
        for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (fc->fields[i].name && fc->fields[i].data && std::strcmp(fc->fields[i].name, key) == 0) {
                return *static_cast<const float*>(fc->fields[i].data);
            }
        }
        return def;
    }

    static void ReadIntPairField(const PluginFieldCollection* fc, const char* key,
                                 int32_t& out0, int32_t& out1) noexcept {
        if (!fc || !fc->fields) return;
        for (int32_t i = 0; i < fc->nbFields; ++i) {
            if (fc->fields[i].name && fc->fields[i].data && std::strcmp(fc->fields[i].name, key) == 0) {
                const auto* iv = static_cast<const int32_t*>(fc->fields[i].data);
                out0 = iv[0];
                out1 = (fc->fields[i].length >= 2) ? iv[1] : iv[0];
                return;
            }
        }
    }

    template <typename... Args>
    IPluginV2DynamicExt* MakePlugin(const char* name, Args&&... args) noexcept {
        auto* p = new PluginT(name ? name : name_, std::forward<Args>(args)...);
        p->setPluginNamespace(namespace_.c_str());
        return p;
    }

    const char* name_;
    const char* version_;
    std::vector<PluginField> attr_;
    PluginFieldCollection fc_{};
    std::string namespace_;
};

}  // namespace nvinfer1
