#ifndef __COMMON_H__
#define __COMMON_H__

#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <cstdint>
#include <string>
#include <iostream>

#include <cuda_runtime.h>
#include <NvInfer.h>

typedef unsigned char uchar;

constexpr int NUM_THREADS = 512;

#define CHECK_CUDA(ans) { GPUAssert((ans), __FILE__, __LINE__); }

#define DIVUP(m, n) (((m) + (n)-1) / (n))

inline void GPUAssert(cudaError_t code, const char *file, int line, bool abort = false) {
    if (code != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] %s at %s:%d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

#define CUDA_1D_KERNEL_LOOP(i, n) \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)

const int MAXTENSORDIMS = 6;
struct TensorDesc {
    int shape[MAXTENSORDIMS];
    int stride[MAXTENSORDIMS];
    int dim;
};

inline int GET_BLOCKS(const int N) {
    int optimal_block_num = DIVUP(N, NUM_THREADS);
    int max_block_num = 4096;
    return optimal_block_num < max_block_num ? optimal_block_num : max_block_num;
}

__inline__ std::string dataTypeToString(nvinfer1::DataType dataType) {
    switch (dataType) {
        case nvinfer1::DataType::kFLOAT: return std::string("FP32 ");
        case nvinfer1::DataType::kHALF:  return std::string("FP16 ");
        case nvinfer1::DataType::kINT8:  return std::string("INT8 ");
        case nvinfer1::DataType::kINT32: return std::string("INT32");
        case nvinfer1::DataType::kBOOL:  return std::string("BOOL ");
#if NV_TENSORRT_MAJOR >= 9 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR >= 5)
        case nvinfer1::DataType::kUINT8: return std::string("UINT8");
#endif
#if NV_TENSORRT_MAJOR >= 9
        case nvinfer1::DataType::kFP8:   return std::string("FP8  ");
        case nvinfer1::DataType::kBF16:  return std::string("BF16 ");
        case nvinfer1::DataType::kINT64: return std::string("INT64");
#endif
#if NV_TENSORRT_MAJOR >= 10
        case nvinfer1::DataType::kINT4:  return std::string("INT4 ");
#endif
        default: return std::string("Unknown");
    }
}

__inline__ size_t dataTypeToSize(nvinfer1::DataType dataType) {
    switch (dataType) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF:  return 2;
        case nvinfer1::DataType::kINT8:  return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kBOOL:  return 1;
#if NV_TENSORRT_MAJOR >= 9 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR >= 5)
        case nvinfer1::DataType::kUINT8: return 1;
#endif
#if NV_TENSORRT_MAJOR >= 9
        case nvinfer1::DataType::kFP8:   return 1;
        case nvinfer1::DataType::kBF16:  return 2;
        case nvinfer1::DataType::kINT64: return 8;
#endif
#if NV_TENSORRT_MAJOR >= 10
        case nvinfer1::DataType::kINT4:  return 1;
#endif
        default: return 4;
    }
}

__inline__ std::string shapeToString(nvinfer1::Dims dim) {
    std::string output("(");
    if (dim.nbDims == 0) {
        return output + std::string(")");
    }
    for (int i = 0; i < dim.nbDims - 1; ++i) {
        output += std::to_string(static_cast<long long>(dim.d[i])) + std::string(", ");
    }
    output += std::to_string(static_cast<long long>(dim.d[dim.nbDims - 1])) + std::string(")");
    return output;
}

class Logger : public nvinfer1::ILogger {
public:
    Severity reportableSeverity;

    explicit Logger(Severity severity = Severity::kWARNING)
        : reportableSeverity(severity) {}

    void log(Severity severity, const char *msg) noexcept override {
        if (severity > reportableSeverity) return;
        switch (severity) {
            case Severity::kINTERNAL_ERROR: std::cerr << "[TRT INTERNAL_ERROR] "; break;
            case Severity::kERROR:          std::cerr << "[TRT ERROR] "; break;
            case Severity::kWARNING:        std::cerr << "[TRT WARNING] "; break;
            case Severity::kINFO:           std::cerr << "[TRT INFO] "; break;
            default:                        std::cerr << "[TRT VERBOSE] "; break;
        }
        std::cerr << msg << std::endl;
    }
};

#endif
