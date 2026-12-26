# TRT_BEV_OCC (v2.0) — BEVDet & FlashOCC 统一纯 C++17 / TensorRT 10.9 高性能推理框架

> 由 `TRT_FlashOcc` 全面演进重构的生产级 **纯 C++17 / CUDA 12.8 / TensorRT 10.9** 统一感知推理框架与共享库 SDK（`libtrt_bev_occ.so`）——单套运行时同时覆盖 **BEVDet / BEVDet4D / FlashOCC (M0–M3) / BEVDetOCC / Panoptic-FlashOCC / Joint Det3D+OCC**，内置**零 Python 纯 C++ 可视化渲染器**（仅依赖 `zlib`）与 **CTest 单元/算子数值对齐测试套件**。

---

## v2.0 生产级框架核心能力

1. **原生 TensorRT 10.9 + CUDA 12.8 + 现代 CMake 工程化（`CMakeLists.txt`）**
   - 全面迁移至 TensorRT 10.9 原生张量名 API（`enqueueV3`、`setTensorAddress`、`getNbIOTensors`、`getTensorIOMode`、`setInputShape`、`getProfileShape`）与 `TrtUniquePtr<T>` RAII 零泄漏管理。
   - 现代 CMake ≥ 3.18 + C++17 / CUDA17，默认同时构建 **`sm_86;sm_87`**（RTX 30 系列 + Jetson Orin），可移植自动发现 `TENSORRT_ROOT`，导出共享库 **`libtrt_bev_occ.so`** 及 `install()` / `find_package(TRT_BEV_OCC)` 包配置。
   - 构建期自动生成版本化引擎清单 **`<model>.engine.manifest.json`**（[include/engine_manifest.h](include/engine_manifest.h)），加载时校验 TensorRT 主次版本、CUDA 版本、GPU SM 架构及插件 ABI 版本，彻底杜绝跨环境静默错配。
2. **干净 ABI 边界的 C++17 PIMPL SDK（[include/trt_bev_occ_sdk.h](include/trt_bev_occ_sdk.h) / [src/sdk_runtime.cpp](src/sdk_runtime.cpp)）**
   - 公开头文件**零 `yaml-cpp`、零 `NvInfer.h`、零 `DataLoader` 泄露**；无 `exit()` 强退，全面采用 `Status` / `StatusOr<T>`（[include/status.h](include/status.h)）结构化错误返回与线程安全 `FrameworkLogger`。
3. **实车传感器零拷贝 GPU 预处理（[include/preprocess.h](include/preprocess.h) / [src/preprocess.cu](src/preprocess.cu)）**
   - 单核融合支持 **`NV12`**（GMSL / Orin `NvBufSurface` / V4L2）、**`UYVY`**（YUV422）、**`RGB/BGR/RGBA`**、`BGRPlanar`、每相机独立 `pitch` 步长对齐、相机掉线 **`valid_mask`** 安全清零、以及融合镜头去畸变重映射 **`undistort_lut_xy`**（1 个 kernel 完成去畸变 + 3-FMA `2×2 Bilinear` 缩放裁剪 + 归一化 + FP16 输出，快路径仅 **`0.055 ms`**）。
4. **全异步流后处理 + 全架构 CUDA Graph + NVTX3（[src/postprocess.cu](src/postprocess.cu)、[src/iou3d_nms.cu](src/iou3d_nms.cu)、[src/bevdet.cpp](src/bevdet.cpp)、[src/pipeline.cpp](src/pipeline.cpp)）**
   - 彻底消除 `Iou3dNmsCuda` 每帧 `cudaMalloc`/`cudaFree`/Pageable 拷贝，改用预分配显存 + Pinned 掩码缓冲 + `thrust::cuda::par.on(infer_stream)` 异步执行。
   - **1f / 4D / 4D-Stereo / Det3D / OCC / Panoptic 全系列支持 CUDA Graph 与双缓冲流水线**，支持每帧真实 `PoseProvider`、跨车标定动态重算（`UpdateSceneCalibration`）与 `Det3DHandler`，并内置头文件级 **NVTX3**（[include/nvtx_utils.h](include/nvtx_utils.h)）供 Nsight Systems / `xprobe` 零开销剖析。
5. **零 Python 纯 C++ 高清可视化引擎（[include/visualizer.h](include/visualizer.h) / [src/visualizer.cpp](src/visualizer.cpp)）**
   - **不依赖 Python / OpenCV / matplotlib / Open3D**，仅用系统 `zlib` 无损编码 PNG，单帧渲染仅需 **~95–110 ms**：
     - **Det3D 看板**：16:9 六路环视相机 + 精确 3D 框投影（含近平面裁剪）+ Top-14 检测统计表 + BEV 雷达视图（支持 LiDAR 点云着色、GT 虚线框、预测框朝向与速度矢量叠加）。
     - **OCC / Panoptic 看板**：六路环视相机 + 2D BEV 语义/全景实例俯视图 + **带遮挡剔除与三面光照着色的 3D 等轴测体素场景**。
6. **核心高性能 CUDA 插件与量化能力**
   - 原生 FP16 `half2` 向量化 **`TRTBEVPoolV2`**（2D BEV 4D / 3D Voxel 5D / SID 与 Linear 深度）、任意帧数 **`AlignBEV` / `GatherBEV`**（兼容 `[curr,adj]` 与 `[adj,curr]`）、单引擎零额外显存 **`StereoCostVolume`**（`half2` SIMD + 位掩码压缩）、手写 Ampere PTX `m16n8k16` 全融合尾部 **`TRT_FusedOccHead`**、GPU 全景聚类 **`PanopticPostprocessGPU`**，以及 INT8 C++ PTQ（修复 `time_sequence.yaml` 多帧校准 + 敏感层自动 FP16 保护）与 NVIDIA ModelOpt Explicit Q/DQ。
7. **离线自包含 CTest 单元与数值对齐测试套件（[tests/test_framework.cpp](tests/test_framework.cpp)）**
   - 覆盖 `Status/Manifest`、`PreprocessGPU` 全格式（含 pitched NV12 / UYVY / `valid_mask` / `undistort_lut_xy` 与 CPU FP32 参考误差 `< 1e-4`）、`PostprocessGPU` 异步旋转 NMS、`PanopticPostprocessGPU`、TRT 10.9 插件注册表与纯 C++ 可视化；`ctest` **6/6 通过**且 `compute-sanitizer --tool memcheck` **0 errors**。

---

## 实测性能与精度（CUDA 12.8 + TensorRT 10.9.0.34，RTX 3070 Laptop 8 GB）

### 测试环境
- **GPU**：NVIDIA GeForce RTX 3070 Laptop GPU（8 GB，GA104 `sm_86`，40 SMs）
- **软件栈**：WSL2 Ubuntu、**CUDA 12.8.61**、**TensorRT 10.9.0.34**、`g++ 9.4.0`（C++17）、`CMake 3.27.9`、`yaml-cpp`、`Eigen3`、`libjpeg-turbo`、`nvJPEG`、`zlib`
- **显存与并发安全**：`ctest` + `BEVDet-1f` + `BEVDet4D` + `FlashOCC-M2-4D-Stereo` + `Panoptic-FlashOCC-Tiny` 全部通过 `compute-sanitizer --tool memcheck`（**0 errors**）

### 1. 全模型家族 TensorRT 10.9.0.34 实测总表（均启用 2×2 Bilinear GPU 预处理）

| 模型 / 精度 | 启动配置 | 输入分辨率 / 特性 | TRT10 引擎 | GPU `enqueueV3` | GPU `CUDA Graph` | 双缓冲端到端（含 6×1600×900 解码） |
|---|---|---|---:|---:|---:|---:|
| **BEVDet-R50 (1f, FP16)** | [bevdet.yaml](bevdet.yaml) | `256×704`, 1f, D=59, 10 类 3D 检测 | 89 MB | 9.09 ms (110.0 FPS) | **8.40 ms (119.1 FPS)** | **9.84 ms (101.7 FPS)**（1.51× 加速） |
| **BEVDet4D-R50 (2f, FP16)** | [bevdet_4d.yaml](bevdet_4d.yaml) | `256×704`, 2f 时序 (`AlignBEV`+`GatherBEV`) | 105 MB | 9.62 ms (104.0 FPS) | **9.43 ms (106.1 FPS)** | **10.83 ms (92.3 FPS)**（1.40× 加速） |
| **M0: FlashOCC-R50-M0 (FP16)** | [flashocc_m0.yaml](flashocc_m0.yaml) | `256×704`, 1f, D=44, `TRT_FusedOccHead` | 81 MB | 8.97 ms (111.5 FPS) | **8.78 ms (113.9 FPS)** | **9.63 ms (103.9 FPS)**（81f 均值 **120.5 FPS**） |
| **M0: FlashOCC-R50-M0 (INT8 Q/DQ)** | `engine/ckpt_m0_qdq_int8.engine` | ModelOpt Explicit Q/DQ + ConvBN Fold | 49 MB | 7.64 ms (130.9 FPS) | **7.45 ms (134.3 FPS)** | **7.71 ms (129.8 FPS)**（1.65×，85.5% 重叠） |
| **M1: FlashOCC-R50 (FP16)** | [flashocc.yaml](flashocc.yaml) | `256×704`, 1f, D=88, `TRT_FusedOccHead` | 90 MB | 12.63 ms (79.2 FPS) | **12.56 ms (79.6 FPS)** | **14.62 ms (68.4 FPS)**（1.25× 加速） |
| **Panoptic-FlashOCC-Tiny (FP16)** | [panoptic_flashocc_tiny.yaml](panoptic_flashocc_tiny.yaml) | `256×704`, BEVDepth ASPP+SE + 全景聚类 (20 实例) | 94 MB | 12.37 ms (80.8 FPS) | **10.27 ms (97.3 FPS)** | **10.86 ms (92.1 FPS)**（1.52×，82.0% 重叠） |
| **M2: FlashOCC-R50-4D-Stereo (FP16)** | [flashocc_m2_4d_stereo.yaml](flashocc_m2_4d_stereo.yaml) | `256×704`, 2f + `StereoCostVolume`, D=88 SID | 118 MB | 22.25 ms (45.0 FPS) | **20.54 ms (48.7 FPS)** | **20.34 ms (49.2 FPS)**（81f 均值 **54.8 FPS**） |
| **M3: FlashOCC-SwinB-4D-Stereo (FP16)** | [flashocc_m3_4d_stereo.yaml](flashocc_m3_4d_stereo.yaml) | `512×1408`, Swin-B 145M, 2f + Stereo | **320 MB** | 231.4 ms (min 176.4 ms) | — | 8 GB 显存单引擎稳定运行（较 TRT8 体积 -35%） |

> 注：TensorRT 10.9 + 4D/Stereo CUDA Graph + 异步流后处理相比早期 TRT 8.5 带来显著提升：`FlashOCC-M2-4D-Stereo` 81 帧真实驾驶序列均值从 `23.02 ms (43.4 FPS)` 提升至 **`18.23 ms (54.8 FPS, +26.3%)`**，`M0 Q/DQ INT8` 双缓冲吞吐从 `111.4 FPS` 提升至 **`129.8 FPS (+16.5%)`**，`M3 Swin-B` 引擎体积从 `490 MB` 降至 **`320 MB`**。

### 2. 官方 nuScenes `v1.0-mini / mini_val`（81 帧未见真实运动序列）Ground-Truth 精度验证

使用官方 `nuscenes-devkit`（`detection_cvpr_2019`）与物理 LiDAR + 2,320 个可见 GT 3D 框（`lidar_pts ≥ 5`）评测：

| 模型 | 后端 / 预处理 | 官方 mAP ↑ | 官方 NDS ↑ | mATE ↓ | mAOE ↓ | mAVE ↓ | Car AP | Cone AP | 81 帧平均推理 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BEVDet-R50 (1f)** | **TRT 10.9 FP16 (2×2 Bilinear)** | **0.2992** | **0.3552** | **0.7308 m** | 0.7326 | 0.7280 | **0.578** | **0.611** | **10.35 ms (96.6 FPS)** |
| **BEVDet-R50 (1f)** | *PyTorch FP32 (官方 PIL)* | *0.2957* | *0.3548* | *0.7433 m* | *0.7323* | *0.6907* | *0.580* | *0.578* | — |
| **BEVDet4D-R50 (2f)** | **TRT 10.9 FP16 (2×2 Bilinear)** | **0.2976** | **0.3765** | 0.7787 m | **0.6754** | **0.5095** | **0.597** | **0.633** | **11.59 ms (86.3 FPS)** |
| **BEVDet4D-R50 (2f)** | *PyTorch FP32 (官方 PIL)* | *0.2968* | *0.3785* | *0.7655 m* | *0.6640* | *0.5150* | *0.592* | *0.608* | — |

- **81 帧 FlashOCC 物理 LiDAR 与 GT 3D 框召回（TRT 10.9 FP16）**：
  - **FlashOCC-M0**：LiDAR 精确命中 **74.1%**（±1 体素 **83.9%**），GT 框几何命中 **98.6%** / 语义命中 **90.5%**（`8.30 ms / 120.5 FPS`）
  - **FlashOCC-M2-4D-Stereo**：LiDAR 精确命中 **83.2%**（±1 体素 **92.9%**，地上目标 ±1 体素 **88.1%**），GT 框几何命中 **99.1%** / 语义命中 **89.8%**（`18.23 ms / 54.8 FPS`）

---

## 编译、测试与快速上手（CUDA 12.8 + TensorRT 10.9）

### 1. 环境配置与编译
```bash
source /home/xqh/linus/envs/cuda12.8_trt10.9.0.34.sh
# WSL2 下需将 /usr/lib/wsl/lib 加入 LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

# 配置并编译（默认同时构建 sm_86;sm_87；可按需指定 -DCMAKE_CUDA_ARCHITECTURES=86 或 -DTENSORRT_ROOT=...）
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES="86;87"
cmake --build build -j2

# 运行 CTest 单元与算子数值对齐测试（可选加 compute-sanitizer --tool memcheck）
ctest --test-dir build --output-on-failure
```

### 2. 构建 TensorRT 10.9 引擎（自动写入 `.manifest.json`）
```bash
# BEVDet 1f / 4D
./build/export onnx/bevdet_r50/bevdet_r50.onnx engine/bevdet_r50_fp16.engine cfgs/bevdet-oh.yaml --fp16 --force
./build/export onnx/bevdet_r50_4d/bevdet_r50_4d.onnx engine/bevdet_r50_4d_fp16.engine cfgs/bevdet_4d.yaml --fp16 --force

# FlashOCC M0 / M1 / M2-4D-Stereo / M3-SwinB / Panoptic / INT8 Q/DQ
./build/export onnx/ckpt_m0/flashocc_m0_ckpt_fused_occhead.onnx engine/ckpt_m0_fp16.engine cfgs/flashocc_m0.yaml --fp16 --force
./build/export onnx/flashocc-r50/bevdet_fp16_fused_occhead.onnx engine/bevdet_fp16.engine cfgs/flashocc.yaml --fp16 --force
./build/export onnx/panoptic_r50_tiny/panoptic_flashocc_fused_occhead.onnx engine/panoptic_r50_tiny_fp16.engine cfgs/panoptic_flashocc_r50_tiny.yaml --fp16 --force
./build/export onnx/m2_r50_4d_stereo/flashocc_m2_fused_occhead.onnx engine/flashocc_m2_4d_stereo_fp16.engine cfgs/flashocc_4d_stereo.yaml --fp16 --force
./build/export onnx/m3_swinb_4d_stereo/flashocc_m3_fused_occhead.onnx engine/flashocc_m3_4d_stereo_fp16.engine cfgs/flashocc_stbase_4d_stereo_512x1408.yaml --fp16 --force --workspace-gb 4
./build/export onnx/ckpt_m0/flashocc_m0_qdq_fused_occhead.onnx engine/ckpt_m0_qdq_int8.engine cfgs/flashocc_m0.yaml --int8 --force
```

### 3. 推理、基准测试与零 Python 纯 C++ 可视化
```bash
# 纯 C++ 零 Python 高清可视化（自动渲染 6 路相机 3D 框投影 + BEV/LiDAR/GT + 3D 等轴测体素）
./build/bevdemo bevdet_4d.yaml --frames 5 --vis c++_output/cpp_vis_bevdet4d.png \
    --gt sample0/sample0000.yaml --lidar sample0/0.bin
./build/bevdemo flashocc_m2_4d_stereo.yaml --frames 5 --vis c++_output/cpp_vis_occ_m2.png
./build/bevdemo panoptic_flashocc_tiny.yaml --frames 5 --vis c++_output/cpp_vis_panoptic.png

# 全阶段基准测试（含逐层 Profiler + CUDA Graph + 50 帧双缓冲流水线）
./build/bevdemo bevdet.yaml --bench 50
./build/bevdemo flashocc_m0.yaml --bench 50
./build/bevdemo flashocc_m2_4d_stereo.yaml --bench 50

# 多帧数据集评测（自动触发跨场景标定重算）
./build/bevdemo bevdet_4d.yaml --eval-dataset data/nuscenes_mini_val c++_output/eval_trt10_bevdet4d
```

### 4. 在外部 C++17 项目中嵌入 `libtrt_bev_occ.so` SDK（零 YAML/TRT 头文件依赖）
```cpp
#include "trt_bev_occ_sdk.h"
#include "visualizer.h"

trt_bev_occ::EngineConfig cfg;
cfg.engine_path = "engine/bevdet_r50_4d_fp16.engine";
cfg.model_config_path = "cfgs/bevdet_4d.yaml";
cfg.initial_calibs = my_6cam_calibs;  // 相机内参与 sensor2ego 外参

auto engine_or = trt_bev_occ::PerceptionEngine::Create(cfg);
if (!engine_or.ok()) {
    fprintf(stderr, "Init failed: %s\n", engine_or.status().ToString().c_str());
    return 1;
}
auto engine = engine_or.take();

// 直接接入实车 GMSL/Orin ISP NV12 显存指针（支持 pitch 对齐、valid_mask 掉线保护与去畸变 LUT）
trt_bev_occ::FrameInput frame;
frame.format = trt_bev_occ::SdkPixelFormat::kNV12;
frame.num_cams = 6; frame.src_w = 1600; frame.src_h = 900;
for (int c = 0; c < 6; ++c) {
    frame.plane0[c] = d_y_planes[c];  frame.pitch0[c] = y_stride_bytes;
    frame.plane1[c] = d_uv_planes[c]; frame.pitch1[c] = uv_stride_bytes;
    frame.valid_mask[c] = cam_online[c];
}
frame.undistort_lut_xy = d_undistort_lut;  // 可选
frame.ego_pose = current_ego_pose;

trt_bev_occ::PerceptionOutput out;
auto st = engine->Infer(frame, out);
```

---

## 支持的模型家族与统一导出脚本

| 模型家族 | 对应配置模板 | 关键特性 |
|---|---|---|
| **BEVDet / BEVDet-OH (1f)** | [cfgs/bevdet.yaml](cfgs/bevdet.yaml) / [cfgs/bevdet-oh.yaml](cfgs/bevdet-oh.yaml) | 1-task / 6-task CenterHead、原生 FP16/FP32、异步旋转 3D IoU NMS |
| **BEVDet4D (2f) / Longterm (9f)** | [cfgs/bevdet_4d.yaml](cfgs/bevdet_4d.yaml) / [cfgs/bevdet_lt_depth.yaml](cfgs/bevdet_lt_depth.yaml) | `AlignBEV` + `GatherBEV` 时序对齐 + 4D CUDA Graph |
| **Joint BEVDet + FlashOCC** | [cfgs/bevdet_occ_joint.yaml](cfgs/bevdet_occ_joint.yaml) | 单引擎同时输出 3D 检测框 + 640k 语义体素 |
| **FlashOCC M0 / M1 (1f)** | [cfgs/flashocc_m0.yaml](cfgs/flashocc_m0.yaml) / [cfgs/flashocc.yaml](cfgs/flashocc.yaml) | Ampere PTX `m16n8k16` 全融合 `TRT_FusedOccHead` |
| **FlashOCC-4D / Longterm (2f/9f)** | [cfgs/flashocc_4d.yaml](cfgs/flashocc_4d.yaml) / [cfgs/flashocc_4d_longterm.yaml](cfgs/flashocc_4d_longterm.yaml) | 任意 `adj_num` 原生 FP16 BEV 时序融合 |
| **FlashOCC M2 / M3 (4D-Stereo)** | [cfgs/flashocc_4d_stereo.yaml](cfgs/flashocc_4d_stereo.yaml) / [cfgs/flashocc_stbase_4d_stereo_512x1408.yaml](cfgs/flashocc_stbase_4d_stereo_512x1408.yaml) | `StereoCostVolume` 单引擎融合插件 + SID/Linear 深度 |
| **BEVDetOCC (1f / 4D-Stereo 5D)** | [cfgs/bevdet_occ_3d.yaml](cfgs/bevdet_occ_3d.yaml) / [cfgs/bevdet_occ_r50_4d_stereo.yaml](cfgs/bevdet_occ_r50_4d_stereo.yaml) | `TRTBEVPoolV2` 5D 输出 `[1, Z, H, W, C]` |
| **Panoptic-FlashOCC** | [cfgs/panoptic_flashocc_r50_tiny.yaml](cfgs/panoptic_flashocc_r50_tiny.yaml) | 语义占据 + GPU 全景实例聚类 `PanopticPostprocessGPU` |

模型导出与转换工具保留在 [`tools/`](tools/)（[export_ckpt_standalone.py](tools/export_ckpt_standalone.py)、[export_flashocc_onnx.py](tools/export_flashocc_onnx.py)、[fuse_occhead_onnx.py](tools/fuse_occhead_onnx.py)、[export_qdq_modelopt.py](tools/export_qdq_modelopt.py)）；**运行时推理与可视化均 100% 纯 C++，无需 Python 环境**。

---

## 参考项目
- [FlashOcc](https://github.com/Yzichen/FlashOCC)
- [TRT_FlashOcc（上游仓库）](https://github.com/hitumwangli/TRT_FlashOcc)
- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
- [NuScenes](https://www.nuscenes.org/)
- [BEVDet_TRT](https://github.com/LCH1238/bevdet-tensorrt-cpp)
