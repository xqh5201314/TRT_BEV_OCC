# TRT_FlashOcc — TensorRT C++/CUDA Implementation & Performance Optimization of FlashOcc

TensorRT C++ / CUDA deployment of **FlashOcc** (Camera-based 3D Semantic Occupancy Prediction) with full-pipeline latency optimizations: coalesced FP16 zero-copy preprocessing, native FP16 `half2`-vectorized `TRTBEVPoolV2` plugin, CUDA Graph execution, GPU `INT32→UINT8` output packing with pinned D2H, persistent worker-pool JPEG decoding, and a ping-pong **double-buffered decode/inference pipeline**.

---

## Benchmark Results (RTX 3070 Laptop GPU, WSL2)

### Test Environment
- **GPU**: NVIDIA GeForce RTX 3070 Laptop GPU (8 GB, Compute Capability 8.6 / `sm_86`)
- **Software**: WSL2 Ubuntu, CUDA 11.8, TensorRT 8.5.1.7, cuDNN 8, `yaml-cpp`, `Eigen3`, `libjpeg`, `nvjpeg`
- **Model**: `flashocc-r50` (`M1: FO(BEVDetOCC)-R50`), 6 cameras `1600×900` → input `6×3×256×704` (`FP16`), output `1×200×200×16` (18 semantic classes)
- **Verification**:
  - Voxel exact match vs. unoptimized baseline: **99.86%** (`639,099 / 640,000` voxels)
  - `compute-sanitizer --tool memcheck` (single-frame & double-buffer pipeline): **0 errors**

> **Note on Laptop Thermal/Power Throttling & Timing Scope**:
> Under continuous 100% load, the RTX 3070 Laptop GPU hits `SW Power Capping / HW Power Braking` after ~1–2 s (dropping from 1425 MHz boost clock). Both **peak boost latency (`min`)** and **sustained average latency (`mean`)** are reported below. Unlike the upstream table (which excluded decode, preprocess, and D2H copy), all timings below explicitly measure the **real host-accessible pipeline** including GPU preprocess and D2H copy.

### 1. Per-Stage GPU Pipeline Breakdown (`--bench`, 20 warmup + 100 iters)

| Stage / Metric | Baseline (Before) | Optimized (After) | Speedup |
|---|---:|---:|---:|
| **GPU Preprocess** (incl. old 12.97 MB D2D) | min 0.167 ms / mean 0.405 ms | **min 0.074 ms** (zero-copy FP16) | **2.26×** |
| **TRT `Conv_0 + Relu_1`** (boost / throttled) | 3.302 ms / 10.563 ms | **0.693 ms / 1.400 ms** | **4.8× – 7.5×** |
| **TRT Reformat Nodes Total** (boost / throttled) | 0.801 ms / 3.191 ms | **0.148 ms / 0.708 ms** | **4.5× – 5.4×** |
| **TRT `TRTBEVPoolV2` Plugin** (boost / throttled) | 0.362 ms / 0.611 ms | **0.121 ms / 0.338 ms** | **1.8× – 3.0×** |
| **TRT Layer Profile Sum** (boost, 20 iters) | 47.184 ms | **29.107 ms** | **1.62× (-38.3%)** |
| **TRT Engine Peak Single-Frame (`min`)** | 17.647 ms | **14.073 ms** | **-20.3%** |
| **Postprocess D2H** (`200×200×16` to Host) | mean 2.648 ms / min 0.627 ms | **mean 0.607 ms / min 0.150 ms** (pack `0.014 ms` + 0.64 MB pinned) | **4.2×** |
| **Full GPU Pipeline (`Pre + TRT + D2H`)** | mean 53.79 ms (18.6 FPS) / min 18.57 ms | **mean 36.63 ms (27.3 FPS) / min 14.19 ms (70.4 FPS)** via CUDA Graph | **1.47×** |
| **Same-Clock Throttled A/B (`Pre + TRT + D2H`)** | mean 71.63 ms (p95 84.52 ms) | **mean 62.42 ms (p95 67.64 ms)** | **-12.9% (p95 -20%)** |
| **Debug `SavePtrTxt` (640k lines, optional)** | 461.9 ms (leaked memory) | **34 – 119 ms** (1 MB buffered, leak-free) | **4× – 13×** |

### 2. End-to-End Streaming Throughput (`--pipeline 50`, 6× `1600×900` JPEG Decode + GPU Pipeline)

| Mode | Avg Frame Latency | Throughput | Speedup |
|---|---:|---:|---:|
| **Original Unoptimized Serial** (`decode_cpu` + old TRT + pageable D2H) | ~93 – 109 ms | ~9.2 – 10.8 FPS | 1.00× |
| **Optimized Serial** (`CPU Decode` → `CUDA Graph`) | 67.96 ms (`25.79 + 42.17`) | 14.71 FPS | 1.37× |
| **Double-Buffer Pipeline** (`CPU Decode` ∥ `CUDA Graph`) | **49.50 ms** | **20.20 FPS** | **1.37× vs serial** |
| **Optimized Serial** (`NVJPEG Decode` → `CUDA Graph`) | 54.94 ms (`17.09 + 37.85`) | 18.20 FPS | 1.69× |
| **Double-Buffer Pipeline** (`NVJPEG Decode` ∥ `CUDA Graph`) | **36.09 ms** | **27.71 FPS** | **1.52× vs serial / ~2.6×–3.0× vs baseline** |

- With `NVJPEG` + ping-pong double buffering, the entire **17.09 ms** 6-camera JPEG decoding overhead is **100% hidden** behind GPU inference.

---

## Key Optimizations Implemented

1. **Compiler & Architecture Fix (`CMakeLists.txt`)**
   - Updated NVCC target from `sm_70` to `sm_86` (+ PTX `compute_86`) to fix silent `cudaErrorNoKernelImageForDevice` failures on Ampere GPUs.
   - Switched NVCC flags from `-O0 -g` to `-O3 --use_fast_math -Xptxas -O3` and host flags from `-O2` to `-O3`.
2. **Coalesced Zero-Copy FP16 Preprocessing (`src/preprocess.cu`, `src/bevdet.cpp`)**
   - Rewrote thread-to-pixel mapping so warp threads access contiguous columns within the same camera (100% coalesced writes + L1/L2 locality), passed normalization constants via registers (`fmaf`), and wrote `FP16` directly into TensorRT input binding `img` (eliminating the 12.97 MB D2D `cudaMemcpy`).
3. **Native FP16 Vectorized `TRTBEVPoolV2` Plugin (`src/bevpoolv2_plugin.cu`, `src/bevpoolv2_plugin.cpp`)**
   - Added `DataType::kHALF` support with `half2` vectorization (`c=64` → 1 warp = 1 complete BEV pillar with 128-byte coalesced load/store and FP32 accumulation).
   - Replaced unstreamed zero-init kernel with `cudaMemsetAsync(..., stream)` for async stream safety and CUDA Graph capture compatibility.
4. **TensorRT Engine Export & CUDA Graph (`tools/export_engine.cpp`, `src/bevdet.cpp`)**
   - Configured binding 0 (`img`) directly as `DataType::kHALF` with `BuilderFlag::kDIRECT_IO` and calibrated optimization profile shapes (`ranks=305000`, `intervals=22000`), upgrading `Conv_0` to Ampere TensorCore and removing `MaxPool_2` input reformatting.
   - Executed inference asynchronously via `enqueueV2` on a non-blocking stream and captured `Preprocess + TRT + Pack + Pinned D2H` into CUDA Graphs.
5. **Postprocessing Compression & Pinned D2H (`src/preprocess.cu`, `src/bevdet.cpp`, `src/debug.cpp`)**
   - Added vectorized `int4 → uchar4` packing (`2.56 MB → 0.64 MB`, 75% PCIe reduction) combined with `cudaMallocHost` pinned async D2H.
   - Fixed `fopen` null-pointer crashes and `malloc` leak in `SavePtrTxt`, adding 1 MB buffered I/O.
6. **Persistent Thread-Pool Decoders & Double-Buffer Pipeline (`include/thread_pool.h`, `include/pipeline.h`, `src/pipeline.cpp`)**
   - Added `FixedThreadPool` to eliminate per-frame OS thread creation in both `nvjpegDecoder` and `decode_cpu`, and enabled zero-copy `nvjpeg` output directly into `imgs_dev` (removing 18 `cudaMemcpy2D` calls per frame).
   - Implemented `DoubleBufferPipeline` with two independent GPU input slots, two pre-captured CUDA Graphs, and two pinned host output buffers to overlap frame `t+1` decoding with frame `t` GPU inference.

---

## Dataset & Pretrained Weights

Place the downloaded assets as follows (excluded from git via `.gitignore`):

```text
├── data/nuscenes/data_infos/       # [Download1] nuScenes metadata (for full dataset eval)
├── debug_file_from_torch/          # [Download2] optional PyTorch alignment debug files
├── onnx_for_c_trt/                 # [Download3] ONNX models
│   └── flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx
└── model/
    └── bevdet_fp16.engine          # generated locally via ./build/export
```

- [Download1](https://drive.google.com/file/d/1RkjzvDJH4ZapYpeGZerQ6YZyervgE1UK/view?usp=drive_link) | [Baidu Netdisk (pwd: pa1v)](https://pan.baidu.com/s/1TyPoP6OPbkvD9xDRE36qxw?pwd=pa1v)
- [Download2](https://drive.google.com/file/d/1MxcApSI-CZMinuSOriJZ8JPIM_r-rmoX/view?usp=sharing)
- [Download3](https://drive.google.com/file/d/1dlN27GDuTB-RcnLS87s-EEmcLpNz2dDS/view?usp=sharing)

---

## Build & Run

### 1. Environment Setup (WSL2 Note)
```bash
source /home/xqh/linus/envs/cuda11.8_trt8.5.1.7.sh
# Required on WSL2 so libcudnn_cnn_infer.so.8 can locate libcuda.so:
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

### 2. Compile
Update the `TENSORRT_INCLUDE_DIRS` / `TENSORRT_LIBRARY_DIRS` and `-gencode` SM architecture in `CMakeLists.txt` for your GPU if needed (default: `sm_86`), then build:
```bash
mkdir -p build && cd build
cmake .. && make -j1
cd ..
```

### 3. Export TensorRT FP16 Engine
Use the trained 88-depth-bin `flashocc-r50` ONNX matching `cfgs/flashocc.yaml`:
```bash
mkdir -p model
./build/export ./onnx_for_c_trt/flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx ./model/bevdet_fp16.engine
```

### 4. Run Inference, Benchmark & Visualization
```bash
mkdir -p c++_output

# Single-frame inference (saves c++_output/bevdet_occ_label_result_cpu.txt when is_result_save: true)
./build/bevdemo ./flashocc.yaml

# Double-buffer pipeline benchmark (50 frames, Serial vs Pipelined for CPU & NVJPEG)
./build/bevdemo ./flashocc.yaml --pipeline 50

# Full stage breakdown + TensorRT layer profiler + double-buffer pipeline benchmark
./build/bevdemo ./flashocc.yaml --bench

# Visualize 6 cameras + BEV occupancy + 3D voxels to c++_output/occ_vis.png
python3 tools/vis_occ.py
```

---

## References
- [FlashOcc](https://github.com/Yzichen/FlashOCC)
- [TRT_FlashOcc (Upstream)](https://github.com/hitumwangli/TRT_FlashOcc)
- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
- [NuScenes](https://www.nuscenes.org/)
- [BEVDet_TRT](https://github.com/LCH1238/bevdet-tensorrt-cpp)
