#include "dcnv2_plugin.h"
#include "status.h"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstring>

namespace nvinfer1 {

REGISTER_TENSORRT_PLUGIN(ModulatedDeformConv2dPluginCreator);

PluginFieldCollection ModulatedDeformConv2dPluginCreator::fc_{};
std::vector<PluginField> ModulatedDeformConv2dPluginCreator::attr_;

namespace {

inline size_t Align256(size_t n) { return (n + 255U) & ~size_t(255U); }

// Cap batched im2col workspace at 128 MB so all 6 cameras (110.6 MB FP16 for R101 layer3)
// execute in a single batched kernel + single StridedBatched TensorCore GEMM without OOM.
inline int32_t ComputeBatchChunk(int32_t batch, size_t per_img_col_bytes) {
    constexpr size_t kMaxBatchWorkspaceBytes = 128ULL * 1024ULL * 1024ULL;
    if (batch <= 1 || per_img_col_bytes == 0) return std::max(1, batch);
    const size_t max_b = std::max<size_t>(1, kMaxBatchWorkspaceBytes / per_img_col_bytes);
    return static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(batch), max_b));
}

}  // namespace

ModulatedDeformConv2dPlugin::ModulatedDeformConv2dPlugin(const std::string& name, const Dcnv2Params& params)
    : name_(name), params_(params) {}

ModulatedDeformConv2dPlugin::ModulatedDeformConv2dPlugin(
    const std::string& name, const void* serial_data, size_t serial_length)
    : name_(name) {
    if (serial_data && serial_length >= sizeof(Dcnv2Params)) {
        std::memcpy(&params_, serial_data, sizeof(Dcnv2Params));
        if (serial_length >= sizeof(Dcnv2Params) + sizeof(int32_t)) {
            int32_t hb = 0;
            std::memcpy(&hb, static_cast<const uint8_t*>(serial_data) + sizeof(Dcnv2Params), sizeof(int32_t));
            has_bias_ = (hb != 0);
        }
    }
}

ModulatedDeformConv2dPlugin::~ModulatedDeformConv2dPlugin() {
    terminate();
}

IPluginV2DynamicExt* ModulatedDeformConv2dPlugin::clone() const noexcept {
    auto* p = new ModulatedDeformConv2dPlugin(name_, params_);
    p->has_bias_ = has_bias_;
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

int32_t ModulatedDeformConv2dPlugin::getNbOutputs() const noexcept { return 1; }

DataType ModulatedDeformConv2dPlugin::getOutputDataType(
    int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept {
    (void)index;
    if (!inputTypes || nbInputs < 1) return DataType::kFLOAT;
    return inputTypes[0];
}

DimsExprs ModulatedDeformConv2dPlugin::getOutputDimensions(
    int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs,
    IExprBuilder& exprBuilder) noexcept {
    (void)outputIndex;
    (void)exprBuilder;
    DimsExprs ret{};
    if (!inputs || nbInputs < 4) return ret;
    // inputs[0]: input  [N, C_in, H_in, W_in]
    // inputs[1]: offset [N, 2*dg*kH*kW, H_out, W_out]
    // inputs[3]: weight [C_out, C_in/g, kH, kW]
    ret.nbDims = 4;
    ret.d[0] = inputs[0].d[0];
    ret.d[1] = inputs[3].d[0];
    ret.d[2] = inputs[1].d[2];
    ret.d[3] = inputs[1].d[3];
    return ret;
}

bool ModulatedDeformConv2dPlugin::supportsFormatCombination(
    int32_t pos, const PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept {
    if (!inOut || (nbInputs != 4 && nbInputs != 5) || nbOutputs != 1 || pos < 0 || pos >= nbInputs + nbOutputs) {
        return false;
    }
    if (inOut[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0) {
        return inOut[0].type == DataType::kFLOAT || inOut[0].type == DataType::kHALF;
    }
    return inOut[pos].type == inOut[0].type;
}

void ModulatedDeformConv2dPlugin::configurePlugin(
    const DynamicPluginTensorDesc* in, int32_t nbInputs,
    const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept {
    (void)in;
    (void)out;
    (void)nbOutputs;
    has_bias_ = (nbInputs == 5);
}

size_t ModulatedDeformConv2dPlugin::getWorkspaceSize(
    const PluginTensorDesc* inputs, int32_t nbInputs,
    const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept {
    (void)outputs;
    (void)nbOutputs;
    if (!inputs || nbInputs < 4) return 0;
    const int32_t batch = static_cast<int32_t>(inputs[0].dims.d[0]);
    const int64_t c_in = inputs[0].dims.d[1];
    const int64_t kh = inputs[3].dims.d[2];
    const int64_t kw = inputs[3].dims.d[3];
    const int64_t h_out = inputs[1].dims.d[2];
    const int64_t w_out = inputs[1].dims.d[3];
    if (batch <= 0 || c_in <= 0 || kh <= 0 || kw <= 0 || h_out <= 0 || w_out <= 0) return 0;
    const size_t elem_bytes = (inputs[0].type == DataType::kHALF) ? sizeof(__half) : sizeof(float);
    const size_t per_img_bytes = static_cast<size_t>(c_in * kh * kw * h_out * w_out) * elem_bytes;
    const int32_t chunk_n = ComputeBatchChunk(batch, per_img_bytes);
    return Align256(per_img_bytes * static_cast<size_t>(chunk_n));
}

int32_t ModulatedDeformConv2dPlugin::initialize() noexcept {
    if (!cublas_handle_) {
        if (cublasCreate(&cublas_handle_) != CUBLAS_STATUS_SUCCESS) {
            TRT_LOG_ERROR("DCNv2Plugin", "cublasCreate failed in ModulatedDeformConv2dPlugin");
            cublas_handle_ = nullptr;
            return 1;
        }
        owns_cublas_ = true;
    }
    return 0;
}

void ModulatedDeformConv2dPlugin::terminate() noexcept {
    if (cublas_handle_ && owns_cublas_) {
        cublasDestroy(cublas_handle_);
    }
    cublas_handle_ = nullptr;
    owns_cublas_ = false;
}

void ModulatedDeformConv2dPlugin::attachToContext(
    cudnnContext* contextCudnn, cublasContext* contextCublas, IGpuAllocator* gpuAllocator) noexcept {
    (void)contextCudnn;
    (void)gpuAllocator;
    if (!cublas_handle_ && contextCublas) {
        cublas_handle_ = contextCublas;
        owns_cublas_ = false;
    }
}

void ModulatedDeformConv2dPlugin::detachFromContext() noexcept {
    if (!owns_cublas_) {
        cublas_handle_ = nullptr;
    }
}

int32_t ModulatedDeformConv2dPlugin::enqueue(
    const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
    const void* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream) noexcept {
    if (!inputDesc || !outputDesc || !inputs || !outputs || !workspace) return 1;
    if (!inputs[0] || !inputs[1] || !inputs[2] || !inputs[3] || !outputs[0]) return 1;

    if (!cublas_handle_) {
        if (initialize() != 0) return 1;
    }

    const int32_t batch = static_cast<int32_t>(inputDesc[0].dims.d[0]);
    const int32_t c_in = static_cast<int32_t>(inputDesc[0].dims.d[1]);
    const int32_t h_in = static_cast<int32_t>(inputDesc[0].dims.d[2]);
    const int32_t w_in = static_cast<int32_t>(inputDesc[0].dims.d[3]);

    const int32_t h_out = static_cast<int32_t>(inputDesc[1].dims.d[2]);
    const int32_t w_out = static_cast<int32_t>(inputDesc[1].dims.d[3]);
    const int32_t c_out = static_cast<int32_t>(inputDesc[3].dims.d[0]);
    const int32_t kh = static_cast<int32_t>(inputDesc[3].dims.d[2]);
    const int32_t kw = static_cast<int32_t>(inputDesc[3].dims.d[3]);

    const int32_t groups = std::max(1, params_.groups);
    const int32_t deform_groups = std::max(1, params_.deform_groups);

    if (batch <= 0 || c_in <= 0 || c_out <= 0 || h_in <= 0 || w_in <= 0 ||
        h_out <= 0 || w_out <= 0 || kh <= 0 || kw <= 0 ||
        (c_in % groups) != 0 || (c_out % groups) != 0 || (c_in % deform_groups) != 0) {
        TRT_LOG_ERROR("DCNv2Plugin", "Invalid DCNv2 dims N=%d Ci=%d Co=%d Hi=%d Wi=%d Ho=%d Wo=%d k=%dx%d g=%d dg=%d",
                      batch, c_in, c_out, h_in, w_in, h_out, w_out, kh, kw, groups, deform_groups);
        return 1;
    }

    const bool is_fp16 = (inputDesc[0].type == DataType::kHALF);
    if (!is_fp16 && inputDesc[0].type != DataType::kFLOAT) {
        TRT_LOG_ERROR("DCNv2Plugin", "Unsupported DCNv2 dtype");
        return 1;
    }

    const size_t elem_sz = is_fp16 ? sizeof(__half) : sizeof(float);
    const int32_t hw_in = h_in * w_in;
    const int32_t hw_out = h_out * w_out;
    const int32_t k_area = kh * kw;
    const int32_t c_in_g = c_in / groups;
    const int32_t c_out_g = c_out / groups;
    const int32_t K = c_in_g * k_area;

    const size_t in_stride_bytes = static_cast<size_t>(c_in) * hw_in * elem_sz;
    const size_t off_stride_bytes = static_cast<size_t>(2 * deform_groups * k_area) * hw_out * elem_sz;
    const size_t mask_stride_bytes = static_cast<size_t>(deform_groups * k_area) * hw_out * elem_sz;
    const size_t out_stride_bytes = static_cast<size_t>(c_out) * hw_out * elem_sz;

    const auto* base_in = reinterpret_cast<const uint8_t*>(inputs[0]);
    const auto* base_off = reinterpret_cast<const uint8_t*>(inputs[1]);
    const auto* base_mask = reinterpret_cast<const uint8_t*>(inputs[2]);
    const auto* base_w = reinterpret_cast<const uint8_t*>(inputs[3]);
    auto* base_out = reinterpret_cast<uint8_t*>(outputs[0]);
    auto* col_buf = reinterpret_cast<uint8_t*>(workspace);

    if (cublasSetStream(cublas_handle_, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode(cublas_handle_, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
        TRT_LOG_ERROR("DCNv2Plugin", "cublasSetStream/PointerMode failed");
        return 1;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t cuda_dt = is_fp16 ? CUDA_R_16F : CUDA_R_32F;
    const cublasComputeType_t compute_dt = CUBLAS_COMPUTE_32F;

    const size_t per_img_col_bytes = static_cast<size_t>(c_in) * k_area * hw_out * elem_sz;
    const int32_t chunk_n = ComputeBatchChunk(batch, per_img_col_bytes);
    const long long col_batch_stride = static_cast<long long>(c_in) * k_area * hw_out;
    const long long out_batch_stride = static_cast<long long>(c_out) * hw_out;

    for (int32_t n0 = 0; n0 < batch; n0 += chunk_n) {
        const int32_t cur_b = std::min(chunk_n, batch - n0);
        const uint8_t* in_n = base_in + static_cast<size_t>(n0) * in_stride_bytes;
        const uint8_t* off_n = base_off + static_cast<size_t>(n0) * off_stride_bytes;
        const uint8_t* mask_n = base_mask + static_cast<size_t>(n0) * mask_stride_bytes;
        uint8_t* out_n = base_out + static_cast<size_t>(n0) * out_stride_bytes;

        if (is_fp16) {
            launch_modulated_deform_im2col_batched_fp16(
                in_n, off_n, mask_n, col_buf,
                cur_b, c_in, h_in, w_in, h_out, w_out,
                kh, kw, params_.pad_h, params_.pad_w,
                params_.stride_h, params_.stride_w,
                params_.dilation_h, params_.dilation_w,
                deform_groups, stream);
        } else {
            launch_modulated_deform_im2col_batched_fp32(
                reinterpret_cast<const float*>(in_n),
                reinterpret_cast<const float*>(off_n),
                reinterpret_cast<const float*>(mask_n),
                reinterpret_cast<float*>(col_buf),
                cur_b, c_in, h_in, w_in, h_out, w_out,
                kh, kw, params_.pad_h, params_.pad_w,
                params_.stride_h, params_.stride_w,
                params_.dilation_h, params_.dilation_w,
                deform_groups, stream);
        }

        for (int32_t g = 0; g < groups; ++g) {
            const uint8_t* w_g = base_w + static_cast<size_t>(g) * c_out_g * K * elem_sz;
            const uint8_t* col_g = col_buf + static_cast<size_t>(g) * K * hw_out * elem_sz;
            uint8_t* out_g = out_n + static_cast<size_t>(g) * c_out_g * hw_out * elem_sz;

            // Row-major: Out[b, c_out_g, hw_out] = W[c_out_g, K] @ Col[b, K, hw_out]
            // Col-major: Out^T[b, hw_out, c_out_g] = Col^T[b, hw_out, K] @ W^T[K, c_out_g]
            // strideB=0 keeps weight matrix L2-resident across all cur_b cameras!
            cublasStatus_t st = cublasGemmStridedBatchedEx(
                cublas_handle_,
                CUBLAS_OP_N, CUBLAS_OP_N,
                hw_out, c_out_g, K,
                &alpha,
                col_g, cuda_dt, hw_out, col_batch_stride,
                w_g, cuda_dt, K, 0,
                &beta,
                out_g, cuda_dt, hw_out, out_batch_stride,
                cur_b,
                compute_dt,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                TRT_LOG_ERROR("DCNv2Plugin", "cublasGemmStridedBatchedEx failed with status=%d", static_cast<int>(st));
                return 1;
            }
        }
    }

    if (has_bias_ && inputs[4]) {
        if (is_fp16) {
            launch_dcn_add_bias_fp16(outputs[0], inputs[4], batch, c_out, hw_out, stream);
        } else {
            launch_dcn_add_bias_fp32(
                reinterpret_cast<float*>(outputs[0]),
                reinterpret_cast<const float*>(inputs[4]),
                batch, c_out, hw_out, stream);
        }
    }

    (void)outputDesc;
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

void ModulatedDeformConv2dPlugin::destroy() noexcept { delete this; }
size_t ModulatedDeformConv2dPlugin::getSerializationSize() const noexcept {
    return sizeof(Dcnv2Params) + sizeof(int32_t);
}
void ModulatedDeformConv2dPlugin::serialize(void* buffer) const noexcept {
    if (buffer) {
        std::memcpy(buffer, &params_, sizeof(Dcnv2Params));
        int32_t hb = has_bias_ ? 1 : 0;
        std::memcpy(static_cast<uint8_t*>(buffer) + sizeof(Dcnv2Params), &hb, sizeof(int32_t));
    }
}
void ModulatedDeformConv2dPlugin::setPluginNamespace(const char* pluginNamespace) noexcept {
    namespace_ = pluginNamespace ? pluginNamespace : "";
}
const char* ModulatedDeformConv2dPlugin::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char* ModulatedDeformConv2dPlugin::getPluginType() const noexcept { return kDcnv2PluginName; }
const char* ModulatedDeformConv2dPlugin::getPluginVersion() const noexcept { return kDcnv2PluginVersion; }

ModulatedDeformConv2dPluginCreator::ModulatedDeformConv2dPluginCreator() {
    attr_.clear();
    attr_.emplace_back(PluginField{"stride", nullptr, PluginFieldType::kINT32, 2});
    attr_.emplace_back(PluginField{"padding", nullptr, PluginFieldType::kINT32, 2});
    attr_.emplace_back(PluginField{"dilation", nullptr, PluginFieldType::kINT32, 2});
    attr_.emplace_back(PluginField{"groups", nullptr, PluginFieldType::kINT32, 1});
    attr_.emplace_back(PluginField{"deform_groups", nullptr, PluginFieldType::kINT32, 1});
    fc_.nbFields = static_cast<int32_t>(attr_.size());
    fc_.fields = attr_.data();
}

IPluginV2DynamicExt* ModulatedDeformConv2dPluginCreator::createPlugin(
    const char* name, const PluginFieldCollection* fc) noexcept {
    Dcnv2Params p{};
    if (fc && fc->fields) {
        for (int32_t i = 0; i < fc->nbFields; ++i) {
            const PluginField& f = fc->fields[i];
            if (!f.name || !f.data) continue;
            std::string fname(f.name);
            const auto* iv = reinterpret_cast<const int32_t*>(f.data);
            if (fname == "stride") {
                p.stride_h = iv[0];
                p.stride_w = (f.length >= 2) ? iv[1] : iv[0];
            } else if (fname == "padding") {
                p.pad_h = iv[0];
                p.pad_w = (f.length >= 2) ? iv[1] : iv[0];
            } else if (fname == "dilation") {
                p.dilation_h = iv[0];
                p.dilation_w = (f.length >= 2) ? iv[1] : iv[0];
            } else if (fname == "groups") {
                p.groups = iv[0];
            } else if (fname == "deform_groups") {
                p.deform_groups = iv[0];
            }
        }
    }
    auto* plugin = new ModulatedDeformConv2dPlugin(name ? name : kDcnv2PluginName, p);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
}

IPluginV2DynamicExt* ModulatedDeformConv2dPluginCreator::deserializePlugin(
    const char* name, const void* serialData, size_t serialLength) noexcept {
    auto* plugin = new ModulatedDeformConv2dPlugin(name ? name : kDcnv2PluginName, serialData, serialLength);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
}

void ModulatedDeformConv2dPluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept {
    namespace_ = pluginNamespace ? pluginNamespace : "";
}
const char* ModulatedDeformConv2dPluginCreator::getPluginNamespace() const noexcept { return namespace_.c_str(); }
const char* ModulatedDeformConv2dPluginCreator::getPluginName() const noexcept { return kDcnv2PluginName; }
const char* ModulatedDeformConv2dPluginCreator::getPluginVersion() const noexcept { return kDcnv2PluginVersion; }
const PluginFieldCollection* ModulatedDeformConv2dPluginCreator::getFieldNames() noexcept { return &fc_; }

}  // namespace nvinfer1
