# TRT_BEV_OCC (v2.2) — BEVDet · FlashOCC · Sparse4D (v1/v2/v3 + Tracking) 统一纯 C++17 / TensorRT 10.9 推理框架

> 由 `TRT_FlashOcc` 全面演进的 **纯 C++17 / CUDA 12.8 / TensorRT 10.9** 统一自动驾驶视觉感知推理框架与共享库 SDK（`libtrt_bev_occ.so`）——单套运行时同时覆盖 **Dense BEV（BEVDet / BEVDet4D / FlashOCC M0–M3 / BEVDetOCC / Panoptic-FlashOCC / Joint Det3D+OCC）** 与 **Sparse Query（Sparse4D v1 H=4/H=1 · v2 · v3 + 端到端 3D 多目标跟踪 `track_id`）**，内置**零 Python 纯 C++17 可视化渲染器**（支持 3D 框 + 跟踪 ID 渲染，仅依赖 `zlib`）、**零外部依赖 CMake SDK 包导出**与 **16 项 CTest 算子数值对齐 / 实机并发集成测试套件**。

---

## v2.2 新增：Sparse4D (v1 / v2 / v3) 单引擎推理与端到端 3D MOT 跟踪

1. **统一单引擎 Sparse4D 架构与显式 INT8 Q/DQ 导出（[tools/export_sparse4d_onnx.py](tools/export_sparse4d_onnx.py) / [tools/sparse4d_v1_model.py](tools/sparse4d_v1_model.py)）**
   - 将上游 `SparseEnd2End` 拆分的 3 个引擎（`backbone` + `head1st` + `head2nd`）合并为 **1 个统一 `.onnx` / `.engine`**，消除 ~90 MB 中间特征显存往返，并将 `spatial_shapes`、`scale_start_index`、`init_instance_feature`、`init_anchor` 直接烘焙进 ONNX（部署零外部 `.bin` 文件）。
   - 在 `temp_gnn` 中使用 `mask` 切换的显式 Scaled Dot-Product Attention 与 FP16 安全 `-1e4` 掩码，同时修复上游 `SparseEnd2End` 中反转的 `refine_yaw` 残差分支与逐帧相机标定支持，实现 **Frame 0 (`mask=0`) 比特级对齐（`max_err = 0.00e+00`）与 Frame 1+ (`mask=1`) 浮点级对齐（`max_err = 2.67e-5`）**，完整对齐官方预训练 **Sparse4D v3**（`decouple_attn=True` + `pred_quality_score` 中心度重打分）与 **Sparse4D v2**（`decouple_attn=False` + `add` 锚框编码，无质量分支）。
   - 支持 **TensorRT 10.9 Explicit Q/DQ INT8**（`--int8-qdq`）：在 ResNet-50 `layer1..4` 融合 Conv+BN（52 层）+ FPN Neck（8 层）共 **60 个 CNN 卷积** 上基于真实 nuScenes 标定插入对称 INT8 Q/DQ（Per-Channel 权重 + Per-Tensor 激活），Transformer Decoder / DFA 保持 100% FP16/FP32，精度近乎无损（v3 `mAP -0.19% / NDS -0.15% / AMOTA -0.24%`）且体积缩小 **24%–28%**、CUDA Graph 提速 **10%–12%**。
   - **完整适配官方 `Sparse4D v1 (R101-DCN, 640×1600)` — 同时支持完整 `H=4` 时序特征队列与 `H=1` 单帧模式**：
     - 100% 精确加载官方 `sparse4dv1_r101_H4_release.pth` 全部 **1,024 / 1,024** 权重（ResNet-101 Caffe BGR + 26 层 `DCNv2` + FPN `start_level=1` + `DepthReweightModule` + `LinearFusionModule`）。
     - 零拷贝复用 `DeformableAttentionAggrPlugin`（将 `(Q=900, Pts=13)` 展平为 `11700×1`，彻底省去 287 MB `grid_sample` 中间张量）；`H=4` 在 C++ 运行时维护预分配 **3 槽 FP16 GPU 环形特征队列（`3 × 62.3 MB`，运行期零 `cudaMalloc`）**，通过 `hist_valid_mask` 在单一静态引擎内对 `queue_len = 0, 1, 2, 3` 实现与官方 PyTorch 比特级一致（`0.00e+00`），实测 81 帧 `mini_val` 上 `H=4` 相比 `H=1` 提升 **`+6.74 mAP / +8.12 NDS`** 并将速度误差 `mAVE` 降低 **41.7%**（`0.7517 -> 0.4380 m/s`）。
2. **原生 FP32 / FP16 `ModulatedDeformConv2dPlugin` (DCNv2) 与无原子冲突 `DeformableAttentionAggrPlugin`**
   - **`ModulatedDeformConv2dPlugin`**（[include/plugins/dcnv2_plugin.h](include/plugins/dcnv2_plugin.h) / [src/plugins/dcnv2_plugin.cpp](src/plugins/dcnv2_plugin.cpp) / [src/plugins/dcnv2_plugin.cu](src/plugins/dcnv2_plugin.cu)）：采用 **Batched 通道分块 `im2col`（`C_TILE=32`，消除 32× 冗余偏移/掩码读取与双线性坐标计算，100% 合并写）+ `cublasGemmStridedBatchedEx`（`strideB=0` 权重 L2 驻留，TensorCore FP32 累加）**，共享 TensorRT Workspace（上限 128 MB，零私有 `cudaMalloc`）、支持可选偏置、IEEE-754 `NaN`/越界安全保护且兼容 CUDA Graph；单层 R101 `layer3` DCNv2 耗时由 `3.71 ms` 压降至 **`2.20 ms`**（41% 提速）。
   - **`DeformableAttentionAggrPlugin`**（[include/plugins/dfa_plugin.h](include/plugins/dfa_plugin.h) / [src/plugins/dfa_plugin.cpp](src/plugins/dfa_plugin.cpp) / [src/plugins/dfa_plugin.cu](src/plugins/dfa_plugin.cu)）：保持精确 ONNX 插件名与版本 `"DeformableAttentionAggrPlugin" v1`（100% 兼容 `SparseEnd2End`），改用 **Warp 合并访存 + 零 `atomicAdd` 线程映射**，无需 `cudaMemsetAsync` 且彻底消除原子冲突与非确定性；越界 `(pts, cam)` 在整个 Warp 内统一提前退出，原生支持 FP32/FP16 双精度内核且 100% 兼容 CUDA Graph。
3. **纯 C++17 `SparseInstanceBank` 时序记忆库与 3D MOT 跟踪解码器（[include/sparse4d_instance_bank.h](include/sparse4d_instance_bank.h) / [src/sparse4d_instance_bank.cpp](src/sparse4d_instance_bank.cpp)）**
   - 双精度 `T_temp2cur = global2lidar_cur @ lidar2global_prev` 自车运动补偿、恒速目标外推、置信度衰减融合（`max(prev * 0.6, cur)`）、Top-600 缓存、跨帧持久化 `track_id` 分配与场景切换/超时自动重置。
   - 自动适配 v3（`cls * sigmoid(quality_cns)`）与 v2（纯分类分数），并将 Sparse4D LiDAR 系 3D 框无缝统一转换到框架标准 Ego 坐标系（含 `Detection3D::track_id`），在 `PerceptionEngine` SDK（`HasTracking()`）、纯 C++ `Visualizer`（`#ID` 彩色标注 + `TID` 列表）和官方 `TrackingEval`（[tools/eval_nuscenes_official.py](tools/eval_nuscenes_official.py) `--track`）中全链路贯通。
   - `./build/export` 内置精简版 Sparse4D FP16 数值保护（仅锚定易溢出的 `Div(1/1e-5)` / `Pow` / `Exp` / `Recip` 于 FP32），结合导出器中无 `ScatterND` 的元素级关键点旋转与 Refinement 拼接，将 FP16↔FP32 `Reformat` 耗时由 `6.26 ms` 压降至 **`0.47–0.82 ms`**；实测真实权重下 **Sparse4D v3 INT8** CUDA Graph 达 **`13.80 ms (72.5 FPS)`**、**Sparse4D v2 INT8** CUDA Graph 达 **`12.81 ms (78.1 FPS)`**（6 路 1600×900 JPEG 双缓冲端到端 **`13.88 ms / 72.05 FPS`**）。

---

## v2.1 生产加固核心亮点

1. **真正零依赖泄露的纯 C++17 SDK 与 CMake 包（[include/trt_bev_occ_sdk.h](include/trt_bev_occ_sdk.h) / [include/status.h](include/status.h) / [CMakeLists.txt](CMakeLists.txt)）**
   - `cmake --install` 仅安装 **3 个纯 C++17 公开头文件**（`trt_bev_occ/{trt_bev_occ_sdk.h, status.h, visualizer.h}`）——**零 `<cuda_runtime.h>`、零 `<NvInfer.h>`、零 `yaml-cpp`、零 `JPEG` / `Eigen` 传递依赖**。
   - 外部纯 C++17 工程只需 `find_package(TRT_BEV_OCC REQUIRED)` + `target_link_libraries(app PRIVATE TRT_BEV_OCC::trt_bev_occ)` 即可直接编译链接与运行（已通过独立消费工程实测验证）。
   - 支持内存 YAML 配置（`EngineConfig::model_config_yaml`）、延迟标定（`UpdateCalibration()`）、零拷贝 GPU 驻留输出（`InferDevice(input, view, cuda_stream)`）、实时健康遥测（`GetHealthStats()`）与 `ManifestPolicy::{kStrict, kWarnIfMissing, kDisabled}` 策略（同时校验 TRT/CUDA/SM/Plugin ABI 与 `config_digest`）。
2. **多卡 / 多线程并发安全与时序安全护栏（[include/cuda_utils.h](include/cuda_utils.h) / [src/bevdet.cpp](src/bevdet.cpp) / [src/pipeline.cpp](src/pipeline.cpp)）**
   - 所有 CUDA 入口与析构路径由 `ScopedCudaDevice` 保护；`PerceptionEngine::Infer` 在持有 `infer_mtx_` 内原子完成输出拷贝，彻底消除多线程并发读写竞态。
   - 双缓冲流水线升级为 **双槽 Pinned DMA Staging (`[2]`)**，消除帧间时序矩阵 DMA 覆盖竞态；`~DoubleBufferPipeline()` 先同步流并销毁 slot CUDA Graph 再释放显存，彻底杜绝释放后使用（UAF）。
   - 新增实车安全护栏：时间戳回退 / 超时断层自动重置 4D/Stereo 历史（`max_temporal_gap_us`）、多相机时间戳偏斜检测（`max_cam_skew_us`）、最小有效相机数门槛（`min_valid_cams`）、四元数有限性与归一化校验、以及标定变更前的 TRT Optimization Profile 越界检查。
   - 移除库内所有 `exit()` 强退，并清理 ~1,150 LOC 废弃插件与调试死代码（`preprocess_plugin` / `bevpool_plugin` / `debug.cpp`）。
3. **CUDA 算子与插件生产级加固（全 5 个活跃插件 + 预处理 + CUB 零分配后处理）**
   - **`StereoCostVolumePlugin`**（[src/plugins/stereo_cost_volume_plugin.cpp](src/plugins/stereo_cost_volume_plugin.cpp) / [src/plugins/stereo_cost_volume_plugin.cu](src/plugins/stereo_cost_volume_plugin.cu)）：移除私有常驻 `cudaMalloc` 缓冲，改用 TensorRT `getWorkspaceSize()` 共享显存（**M3 节省 ~276 MB 常驻显存**，同时消除多上下文竞态并兼容 CUDA Graph）。
   - **`TRTFusedOccHead`**（[src/plugins/occhead_plugin.cu](src/plugins/occhead_plugin.cu)）：添加 `#if __CUDA_ARCH__ >= 800` 架构保护、按设备 `attr_inited[16]` 初始化与 `B > 1` 批循环支持。
   - **`PreprocessGPU`**（[src/preprocess.cu](src/preprocess.cu)）：清理冗余中间显存（节省 13–52 MB VRAM）；`NaN`/`Inf` 去畸变 LUT 坐标安全清零防越界；奇数宽高 `NV12`/`UYVY` 色度边界钳制；`kNearest` 边界钳制与 `src_y_offset` 校验。
   - **`PostprocessGPU` + `Iou3dNmsCuda`**（[src/postprocess.cu](src/postprocess.cu) / [src/iou3d_nms.cu](src/iou3d_nms.cu)）：以预分配 **`cub::DeviceRadixSort`** 替代 `thrust::sort_by_key`（**每帧零 `cudaMalloc`/`cudaFree`**，Det3D 后处理降至 **`0.60–0.78 ms`**）；NMS 关闭 `--use_fast_math` 并修复共线重合框 `0/0 NaN` 穿透问题；同步事件全部采用 **`cudaEventBlockingSync`**（`xprobe` 实测 `FlashOCC-M2` 流水线主线程 CPU 占用由 `85.8%` 降至 `62.4%`，`libcuda` 自旋占比由 `23.6%` 降至 `5%`）。
   - **`PanopticPostprocessGPU`**（[src/panoptic_postprocess.cu](src/panoptic_postprocess.cu)）：GPU 确定性 Top-K 排序 + Pinned 异步计数回传，**100% 兼容 CUDA Graph 且跨次运行实例 ID 完全确定**。
   - **`InferenceMetrics` 精确 GPU 事件计时**：使用 4 个可复用 CUDA Event 真实统计 `preprocess_ms` / `trt_ms` / `postprocess_ms`。
4. **零 Python 纯 C++17 可视化引擎升级（[include/visualizer.h](include/visualizer.h) / [src/visualizer.cpp](src/visualizer.cpp)）**
   - 仅依赖系统 `zlib`，零 Python / OpenCV / Open3D：新增内存 RGB 渲染接口 **`RenderPerceptionRgb()`**、可配 `png_compression_level`、`--eval-dataset --vis-dir <dir>` 批量逐帧出图、**Liang-Barsky** 解析线段裁剪（近距离跨视口 3D 框边线零丢失）、**Joint Det3D+OCC** 联合看板、1–12 路自适应拼图与掉线相机 **`CAM OFFLINE`** 标识。
   - 修复 `demo_bevdet.cpp` 中 `Egobox2Lidarbox` 速度矢量旋转与朝向向量 `atan2` 变换（彻底消除欧拉角 180° 翻转）。
5. **16 项离线 + 实机 CTest 测试套件（[tests/test_framework.cpp](tests/test_framework.cpp)）**
   - 覆盖 `Status/Manifest/config_digest`、`PreprocessGPU`（FP32/FP16/RGB/BGR/NV12/UYVY/NaN LUT/奇数分辨率/ROI）、**全部 7 个活跃 TRT 插件直接 `enqueue` 数值对齐**（含 `ModulatedDeformConv2dPlugin` FP32/FP16/Bias/NaN 与 `DeformableAttentionAggrPlugin` FP32/FP16）、`SparseInstanceBank` 时序投影与跨帧 `track_id` 跟踪、CUB FP32/FP16 + 共线 NMS、确定性 FP16 Panoptic、Visualizer 3D 投影与 Joint/Tracking 布局，以及 **实机 `PerceptionEngine` BEVDet + Sparse4D v3 跟踪集成与多线程并发压测**；**16/16 通过且 `compute-sanitizer --tool memcheck` 0 errors**。

---

## 实测性能与精度（CUDA 12.8 + TensorRT 10.9.0.34，RTX 3070 Laptop 8 GB）

### 测试环境
- **GPU**：NVIDIA GeForce RTX 3070 Laptop GPU（8 GB，GA104 `sm_86`，40 SMs）
- **软件栈**：WSL2 Ubuntu、**CUDA 12.8.61**、**TensorRT 10.9.0.34**、`g++ 9.4.0`（C++17，**0 warning**）、`CMake 3.27.9`、`yaml-cpp`、`Eigen3`、`libjpeg-turbo`、`nvJPEG`、`zlib`
- **内存与并发验证**：16/16 CTest、`BEVDet4D`、`FlashOCC-M2-4D-Stereo`、`Panoptic-FlashOCC-Tiny`、`Sparse4D-v3-R50`、`Sparse4D-v1-R101-H4` 全部通过 `compute-sanitizer --tool memcheck`（**0 errors**）；外部纯 C++17 消费工程 `find_package(TRT_BEV_OCC REQUIRED)` 零依赖编译运行通过。

### 1. 全模型家族 v2.2 实测总表（均启用 2×2 Bilinear GPU 预处理 + 零分配后处理）

| 模型 / 精度 | 启动配置 | 输入分辨率 / 特性 | TRT10 引擎 | GPU `enqueueV3` | GPU `CUDA Graph` | 双缓冲端到端（含 6×1600×900 解码） |
|---|---|---|---:|---:|---:|---:|
| **Sparse4D-v3-R50 (FP16, 跟踪)** | [launch/sparse4d_v3_r50.yaml](launch/sparse4d_v3_r50.yaml) | `256×704` RGB, Q=900/K=600, `ScatterND`-free + `DFA` (Post `0.36 ms`) | 106.5 MB | 17.30 ms (57.6 FPS) | **15.20 ms (65.8 FPS, p95 15.37 ms)** | 24.11 ms (41.5 FPS)（含 6 路解码 + 300 跟踪框） |
| **Sparse4D-v3-R50 (INT8 Q/DQ, 跟踪)** | [launch/sparse4d_v3_r50_int8.yaml](launch/sparse4d_v3_r50_int8.yaml) | `256×704` RGB, 60 层 Backbone/FPN INT8 + Decoder FP16 | **81.0 MB** | 16.06 ms (62.0 FPS) | **13.80 ms (72.5 FPS, p95 14.06 ms)** | **18.08 ms (55.3 FPS)**（CPU 双缓冲，1.16×） |
| **Sparse4D-v2-R50 (FP16, 跟踪)** | [launch/sparse4d_v2_r50.yaml](launch/sparse4d_v2_r50.yaml) | `256×704` RGB, Q=900/K=600, 无 Quality 头 + 3D MOT | 90.2 MB | 15.70 ms (63.4 FPS) | **14.31 ms (69.9 FPS, p95 14.50 ms)** | **15.38 ms (65.0 FPS)**（CPU 双缓冲，92.2% 重叠） |
| **Sparse4D-v2-R50 (INT8 Q/DQ, 跟踪)** | [launch/sparse4d_v2_r50_int8.yaml](launch/sparse4d_v2_r50_int8.yaml) | `256×704` RGB, 60 层 Backbone/FPN INT8 + Decoder FP16 | **64.7 MB** | 14.30 ms (69.6 FPS) | **12.81 ms (78.1 FPS, p95 12.97 ms)** | **13.88 ms (72.1 FPS)**（CPU 双缓冲，96.7% 重叠） |
| **Sparse4D-v1-R101-H4 (FP16, 4f 时序)** | [launch/sparse4d_v1_r101_h4.yaml](launch/sparse4d_v1_r101_h4.yaml) | `640×1600` Caffe BGR, 26× DCNv2 + 3×62.3 MB FP16 队列 | 139.3 MB | **125.73 ms (8.0 FPS, min 123.96 ms)** | 132.26 ms (7.6 FPS) | **149.89 ms (6.7 FPS)**（CPU 双缓冲，含 6 路 1600×900 解码） |
| **Sparse4D-v1-R101-H1 (FP16, 单帧)** | [launch/sparse4d_v1_r101_h1.yaml](launch/sparse4d_v1_r101_h1.yaml) | `640×1600` Caffe BGR, 26× DCNv2 + 单帧 DFA | 133.3 MB | 94.41 ms (10.6 FPS) | **93.40 ms (10.7 FPS, p95 94.01 ms)** | **95.23 ms (10.5 FPS)**（CPU 双缓冲，1.09× 加速） |
| **BEVDet-R50 (1f, FP16)** | [launch/bevdet.yaml](launch/bevdet.yaml) | `256×704`, 1f, D=59, CUB NMS (0.78 ms) | 89 MB | 8.45 ms (118.3 FPS) | **8.21 ms (121.9 FPS)** | **9.17 ms (109.1 FPS)**（含 Det3D 解码，1.55×） |
| **BEVDet4D-R50 (2f, FP16)** | [launch/bevdet_4d.yaml](launch/bevdet_4d.yaml) | `256×704`, 2f 时序 (`AlignBEV`+`GatherBEV`) | 105 MB | 9.43 ms (106.1 FPS) | **9.09 ms (110.0 FPS)** | **9.91 ms (100.9 FPS)**（含 Det3D 解码，92.3% 重叠） |
| **M0: FlashOCC-R50-M0 (FP16)** | [launch/flashocc_m0.yaml](launch/flashocc_m0.yaml) | `256×704`, 1f, D=44, `TRT_FusedOccHead` | 81 MB | 8.80 ms (113.7 FPS) | **8.49 ms (117.8 FPS)** | **8.68 ms (115.2 FPS)**（1.59×，91.5% 重叠） |
| **M0: FlashOCC-R50-M0 (INT8 Q/DQ)** | [launch/flashocc_m0_int8.yaml](launch/flashocc_m0_int8.yaml) | ModelOpt Explicit Q/DQ + ConvBN Fold | 49 MB | 7.64 ms (130.9 FPS) | **7.45 ms (134.3 FPS)** | **7.71 ms (129.8 FPS)**（1.65×，85.5% 重叠） |
| **M1: FlashOCC-R50 (FP16)** | [launch/flashocc.yaml](launch/flashocc.yaml) | `256×704`, 1f, D=88, `TRT_FusedOccHead` | 90 MB | 12.63 ms (79.2 FPS) | **12.56 ms (79.6 FPS)** | **14.62 ms (68.4 FPS)**（1.25× 加速） |
| **Panoptic-FlashOCC-Tiny (FP16)** | [launch/panoptic_flashocc_tiny.yaml](launch/panoptic_flashocc_tiny.yaml) | `256×704`, BEVDepth + 确定性全景 CUDA Graph | 94 MB | 10.37 ms (96.4 FPS) | **10.04 ms (99.6 FPS)** | **10.70 ms (93.5 FPS)**（1.50×，90.4% 重叠） |
| **M2: FlashOCC-R50-4D-Stereo (FP16)** | [launch/flashocc_m2_4d_stereo.yaml](launch/flashocc_m2_4d_stereo.yaml) | `256×704`, 2f + 共享 Workspace `StereoCostVolume` | 117 MB | 19.26 ms (51.9 FPS) | **19.14 ms (52.2 FPS)** | **21.33 ms (46.9 FPS)**（81f 均值 **51.3 FPS**） |
| **M3: FlashOCC-SwinB-4D-Stereo (FP16)** | [launch/flashocc_m3_4d_stereo.yaml](launch/flashocc_m3_4d_stereo.yaml) | `512×1408`, Swin-B 145M, 节省 ~276 MB 显存 | **319 MB** | 231.4 ms (min 176.4 ms) | — | 8 GB 显存单引擎 + 共享 TRT Workspace 稳定运行 |

### 2. 官方 nuScenes `v1.0-mini / mini_val`（81 帧未见真实运动序列）精度与 3D MOT 跟踪验证

使用官方 `nuscenes-devkit`（`detection_cvpr_2019` & `tracking_nips_2019`）与物理 LiDAR + 2,320 个可见 GT 3D 框（`lidar_pts ≥ 5`）实测（注：`mini_val` 中 `trailer / construction_vehicle / barrier` 3 类 GT 数为 0，10 类平均 mAP 理论上限为 `0.7000`）：

#### (a) 3D 目标检测（Official `NuScenesEval`）
| 模型 / 精度 | 后端 / 预处理 | 官方 mAP ↑ | 官方 NDS ↑ | mATE ↓ | mAOE ↓ | mAVE ↓ | Car AP / AOE | Bus AP | Cone AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sparse4D-v3-R50 (FP16)** | **TRT 10.9 单引擎 + Bilinear RGB** | **0.4583** | **0.4999** | **0.5835 m** | **0.5658** | 0.4060 | **0.724 / 0.067 (3.8°)** | 0.747 | 0.795 |
| **Sparse4D-v3-R50 (INT8 Q/DQ)** | **TRT 10.9 Explicit Q/DQ + Bilinear** | **0.4564** | **0.4984** | 0.5843 m | 0.5701 | **0.4057** | **0.722 / 0.072 (4.1°)** | **0.754** | 0.799 |
| **Sparse4D-v2-R50 (FP16)** | **TRT 10.9 单引擎 + Bilinear RGB** | **0.4291** | **0.4757** | 0.6209 m | 0.6156 | 0.4254 | 0.699 / 0.103 (5.9°) | 0.666 | **0.873** |
| **Sparse4D-v2-R50 (INT8 Q/DQ)** | **TRT 10.9 Explicit Q/DQ + Bilinear** | **0.4265** | **0.4718** | 0.6198 m | 0.6402 | 0.4225 | 0.701 / 0.102 (5.8°) | 0.708 | 0.865 |
| **Sparse4D-v1-R101-H4 (FP16)** | **TRT 10.9 DCNv2 + 4f GPU 队列 (640×1600)** | **0.4059** | **0.4501** | 0.7026 m | 0.6329 | 0.4380 | 0.700 / 0.092 (5.3°) | 0.519 | 0.854 |
| **Sparse4D-v1-R101-H1 (FP16)** | **TRT 10.9 DCNv2 + 单帧 (640×1600)** | 0.3385 | 0.3689 | 0.7495 m | 0.7245 | 0.7517 | 0.592 / 0.123 (7.0°) | 0.493 | 0.640 |
| **BEVDet-R50 (1f, FP16)** | **TRT 10.9 FP16 (CUB + Bilinear)** | 0.2992 | 0.3552 | 0.7308 m | 0.7326 | 0.7280 | 0.578 / — | — | 0.611 |
| **BEVDet4D-R50 (2f, FP16)** | **TRT 10.9 FP16 (CUB + Bilinear)** | 0.2976 | 0.3764 | 0.7789 m | 0.6758 | 0.5095 | 0.597 / — | — | 0.633 |

#### (b) 端到端 3D 多目标跟踪（Official `TrackingEval`，`score ≥ 0.20`）
| 模型 / 精度 | 官方 AMOTA ↑ | 官方 AMOTP ↓ | MOTA ↑ | RECALL ↑ | IDS ↓ | FRAG ↓ | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---|
| **Sparse4D-v3-R50 (FP16)** | **0.6679** | 0.9472 m | **0.6613** | 0.7067 | **21** | **21** | 2720 / 383 / 928 |
| **Sparse4D-v3-R50 (INT8 Q/DQ)** | **0.6655** | **0.9310 m** | 0.6506 | **0.7130** | 22 | **21** | 2717 / 392 / 930 |
| **Sparse4D-v2-R50 (FP16)** | **0.6097** | 0.9736 m | 0.6083 | **0.7271** | 65 | 29 | 2677 / 481 / 927 |
| **Sparse4D-v2-R50 (INT8 Q/DQ)** | 0.5986 | 0.9797 m | 0.6022 | 0.7032 | **45** | 28 | 2630 / 410 / 994 |

- **81 帧 FlashOCC 物理 LiDAR 与 GT 3D 框召回（v2.1 TRT 10.9 FP16）**：
  - **FlashOCC-M0**：LiDAR 精确命中 **74.1%**（±1 体素 **83.9%**），GT 框几何命中 **98.6%** / 语义命中 **90.5%**（`8.30 ms / 120.5 FPS`）
  - **FlashOCC-M2-4D-Stereo**（共享 TRT Workspace 版）：LiDAR 精确命中 **83.2%**（±1 体素 **92.9%**，地上目标 ±1 体素 **88.1%**），GT 框几何命中 **99.1%** / 语义命中 **89.9%**（`19.50 ms / 51.3 FPS`）

---

## 编译、测试与快速上手（CUDA 12.8 + TensorRT 10.9）

### 1. 编译、测试与安装 SDK
```bash
source /home/xqh/linus/envs/cuda12.8_trt10.9.0.34.sh
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

# 配置并编译（默认同时构建 sm_86;sm_87；可按需指定 -DCMAKE_CUDA_ARCHITECTURES=86 或 -DTENSORRT_ROOT=...）
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES="86;87"
cmake --build build -j4

# 运行 16 项 CTest（单元 + 7 插件数值对齐 + BEVDet & Sparse4D 实机 SDK 并发测试）
ctest --test-dir build --output-on-failure

# 可选：安装纯 C++17 SDK（仅导出 3 个无 CUDA/TRT 依赖头文件 + 零依赖 CMake 包）
cmake --install build --prefix /opt/trt_bev_occ
```

### 2. 导出与构建 TensorRT 10.9 引擎（支持 `--timing-cache` 与 `--device`，自动写入 `.manifest.json`）
```bash
# Sparse4D v1 (R101-DCNv2, 640x1600) — 完整 H=4 时序队列版 & H=1 单帧版
python3 tools/export_sparse4d_onnx.py --variant v1 --history 4 --ckpt checkpoints/sparse4dv1_r101_H4_release.pth --verify-pytorch --cpu --output model/sparse4d_v1_r101_h4.onnx
./build/export model/sparse4d_v1_r101_h4.onnx model/sparse4d_v1_r101_h4_fp16.engine cfgs/sparse4d_v1_r101_h4.yaml --fp16 --force --workspace-gb 2 --timing-cache model/sparse4d_v1_trt10.timing

python3 tools/export_sparse4d_onnx.py --variant v1 --history 1 --ckpt checkpoints/sparse4dv1_r101_H4_release.pth --verify-pytorch --cpu --output model/sparse4d_v1_r101_h1.onnx
./build/export model/sparse4d_v1_r101_h1.onnx model/sparse4d_v1_r101_h1_fp16.engine cfgs/sparse4d_v1_r101_h1.yaml --fp16 --force --workspace-gb 2 --timing-cache model/sparse4d_v1_trt10.timing

# Sparse4D v3 / v2 FP16（统一单引擎 + 端到端 3D MOT 跟踪）
python3 tools/export_sparse4d_onnx.py --variant v3 --ckpt checkpoints/sparse4dv3_r50.pth --verify-pytorch --cpu --output model/sparse4d_v3_r50.onnx
./build/export model/sparse4d_v3_r50.onnx model/sparse4d_v3_r50_fp16.engine cfgs/sparse4d_v3_r50.yaml --fp16 --force

python3 tools/export_sparse4d_onnx.py --variant v2 --ckpt checkpoints/sparse4dv2_r50_HInf_256x704.pth --verify-pytorch --cpu --output model/sparse4d_v2_r50.onnx
./build/export model/sparse4d_v2_r50.onnx model/sparse4d_v2_r50_fp16.engine cfgs/sparse4d_v2_r50.yaml --fp16 --force

# Sparse4D v3 / v2 TensorRT 10.9 Explicit Q/DQ INT8（60 层融合 Backbone/FPN INT8 + Decoder FP16）
python3 tools/export_sparse4d_onnx.py --variant v3 --ckpt checkpoints/sparse4dv3_r50.pth --int8-qdq --calib-dir data/nuscenes_mini_val --calib-samples 24 --cpu --output model/sparse4d_v3_r50_qdq.onnx
./build/export model/sparse4d_v3_r50_qdq.onnx model/sparse4d_v3_r50_int8.engine cfgs/sparse4d_v3_r50.yaml --int8 --force

python3 tools/export_sparse4d_onnx.py --variant v2 --ckpt checkpoints/sparse4dv2_r50_HInf_256x704.pth --int8-qdq --calib-dir data/nuscenes_mini_val --calib-samples 24 --cpu --output model/sparse4d_v2_r50_qdq.onnx
./build/export model/sparse4d_v2_r50_qdq.onnx model/sparse4d_v2_r50_int8.engine cfgs/sparse4d_v2_r50.yaml --int8 --force

# BEVDet 1f / 4D
./build/export onnx/bevdet_r50/bevdet_r50.onnx engine/bevdet_r50_fp16.engine cfgs/bevdet-oh.yaml --fp16 --force
./build/export onnx/bevdet_r50_4d/bevdet_r50_4d.onnx engine/bevdet_r50_4d_fp16.engine cfgs/bevdet_4d.yaml --fp16 --force

# FlashOCC M0 / M1 / M2-4D-Stereo / M3-SwinB / Panoptic / INT8 Q/DQ
./build/export onnx/ckpt_m0/flashocc_m0_ckpt_fused_occhead.onnx engine/ckpt_m0_fp16.engine cfgs/flashocc_m0.yaml --fp16 --force
./build/export onnx/flashocc-r50/bevdet_fp16_fused_occhead.onnx engine/bevdet_fp16.engine cfgs/flashocc.yaml --fp16 --force
./build/export onnx/panoptic_r50_tiny/panoptic_flashocc_fused_occhead.onnx engine/panoptic_r50_tiny_fp16.engine cfgs/panoptic_flashocc_r50_tiny.yaml --fp16 --force
./build/export onnx/m2_r50_4d_stereo/flashocc_m2_fused_occhead.onnx engine/flashocc_m2_4d_stereo_fp16.engine cfgs/flashocc_4d_stereo.yaml --fp16 --force --timing-cache /tmp/trt.timing
./build/export onnx/m3_swinb_4d_stereo/flashocc_m3_fused_occhead.onnx engine/flashocc_m3_4d_stereo_fp16.engine cfgs/flashocc_stbase_4d_stereo_512x1408.yaml --fp16 --force --workspace-gb 4 --timing-cache /tmp/trt.timing
./build/export onnx/ckpt_m0/flashocc_m0_qdq_fused_occhead.onnx engine/ckpt_m0_qdq_int8.engine cfgs/flashocc_m0.yaml --int8 --force
```

### 3. 推理、基准测试与零 Python 纯 C++17 可视化

> 配置目录说明：`cfgs/*.yaml` 为纯算法/几何模型规格（供 SDK 与 `export` 使用），`launch/*.yaml` 为 `bevdemo` CLI 启动配置（指定 `.engine`、测试样本与输出路径）。

```bash
# Sparse4D v1 H=4 时序 / H=1 单帧多帧推理、纯 C++ 看板可视化与基准测试
./build/bevdemo launch/sparse4d_v1_r101_h4.yaml --frames 5 --vis c++_output/sparse4d_v1_h4_vis.png --score 0.30
./build/bevdemo launch/sparse4d_v1_r101_h4.yaml --bench 30
./build/bevdemo launch/sparse4d_v1_r101_h1.yaml --bench 30
./build/bevdemo launch/sparse4d_v1_r101_h4.yaml --eval-dataset data/nuscenes_mini_val --vis-dir c++_output/vis_sparse4d_v1_h4 --score 0.30

# Sparse4D v3 / v2 多帧推理 + 3D MOT 跟踪纯 C++ 看板可视化 + 基准测试
./build/bevdemo launch/sparse4d_v3_r50.yaml --frames 5 --vis c++_output/sparse4d_v3_vis.png --score 0.25
./build/bevdemo launch/sparse4d_v3_r50.yaml --bench 50
./build/bevdemo launch/sparse4d_v3_r50.yaml --eval-dataset data/nuscenes_mini_val c++_output/eval_sparse4d_v3 \
    --vis-dir c++_output/vis_sparse4d_v3
# 官方 nuScenes 检测 (mAP/NDS) + 跟踪 (AMOTA/AMOTP/IDS) 评测
python3 tools/eval_nuscenes_official.py --dataroot /path/to/nuscenes --info-dir data/nuscenes_mini_val \
    --det Sparse4Dv3:c++_output/eval_sparse4d_v3 --track Sparse4Dv3:c++_output/eval_sparse4d_v3

# 单帧纯 C++ 高清可视化（6 路相机 Liang-Barsky 3D 框投影 + BEV/LiDAR/GT + 3D 等轴测体素）
./build/bevdemo launch/bevdet_4d.yaml --frames 5 --vis c++_output/cpp_vis_bevdet4d.png \
    --gt sample0/sample0000.yaml --lidar sample0/0.bin
./build/bevdemo launch/flashocc_m2_4d_stereo.yaml --frames 5 --vis c++_output/cpp_vis_occ_m2.png
./build/bevdemo launch/panoptic_flashocc_tiny.yaml --frames 5 --vis c++_output/cpp_vis_panoptic.png

# 多帧数据集评测 + 零 Python 纯 C++ 逐帧批量可视化 (--vis-dir)
./build/bevdemo launch/bevdet_4d.yaml --eval-dataset data/nuscenes_mini_val c++_output/eval_bevdet4d \
    --vis-dir c++_output/vis_bevdet4d

# 全阶段基准测试（含逐层 Profiler + CUDA Graph + 50 帧双缓冲流水线）
./build/bevdemo launch/bevdet_4d.yaml --bench 50
./build/bevdemo launch/flashocc_m0.yaml --bench 50
./build/bevdemo launch/flashocc_m0_int8.yaml --bench 50
./build/bevdemo launch/flashocc_m2_4d_stereo.yaml --bench 50
```

### 4. 在外部纯 C++17 项目中集成 `libtrt_bev_occ.so` SDK（零 CUDA / TRT / YAML 依赖）

**外部项目 `CMakeLists.txt`**：
```cmake
cmake_minimum_required(VERSION 3.18)
project(my_perception_node LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

find_package(TRT_BEV_OCC REQUIRED)
add_executable(my_node main.cpp)
target_link_libraries(my_node PRIVATE TRT_BEV_OCC::trt_bev_occ)
```

**外部项目 `main.cpp`**：
```cpp
#include <trt_bev_occ/trt_bev_occ_sdk.h>
#include <trt_bev_occ/visualizer.h>

trt_bev_occ::EngineConfig cfg;
cfg.engine_path = "engine/bevdet_r50_4d_fp16.engine";
cfg.model_config_path = "cfgs/bevdet_4d.yaml";   // 或使用 cfg.model_config_yaml 传内存字符串
cfg.manifest_policy = trt_bev_occ::ManifestPolicy::kStrict;
cfg.min_valid_cams = 4;                          // 实车掉线安全门槛
cfg.max_temporal_gap_us = 2000000ULL;            // >2s 断层自动重置 4D 历史

auto engine_or = trt_bev_occ::PerceptionEngine::Create(cfg);
if (!engine_or.ok()) return 1;
auto engine = engine_or.take();
engine->UpdateCalibration(my_6cam_calibs);       // 支持延迟标定与在线标定更新

trt_bev_occ::FrameInput frame;
frame.format = trt_bev_occ::SdkPixelFormat::kNV12;
frame.num_cams = 6; frame.src_w = 1600; frame.src_h = 900;
for (int c = 0; c < 6; ++c) {
    frame.plane0[c] = d_y_planes[c];  frame.pitch0[c] = y_stride_bytes;
    frame.plane1[c] = d_uv_planes[c]; frame.pitch1[c] = uv_stride_bytes;
    frame.valid_mask[c] = cam_online[c];
}
frame.undistort_lut_xy = d_undistort_lut;        // 可选（NaN/Inf 安全清零）
frame.ego_pose = current_ego_pose;
frame.timestamp_us = frame_ts_us;

// 方式 A：线程安全 Host 输出（含精确 GPU CUDA Event 耗时指标）
trt_bev_occ::PerceptionOutput out;
auto st = engine->Infer(frame, out);

// 方式 B：零拷贝 GPU 驻留输出（直接喂给下游 CUDA 规控/融合节点）
trt_bev_occ::DeviceOutputView dev_view;
auto st_dev = engine->InferDevice(frame, dev_view, my_cuda_stream);

// 实时运行态健康统计
auto health = engine->GetHealthStats();
```

---

## 支持的模型家族与统一导出脚本

| 模型家族 | 对应配置模板 | 关键特性 |
|---|---|---|
| **Sparse4D v3 / v2 (+3D MOT)** | [cfgs/sparse4d_v3_r50.yaml](cfgs/sparse4d_v3_r50.yaml) / [cfgs/sparse4d_v2_r50.yaml](cfgs/sparse4d_v2_r50.yaml) | 单引擎统一图 + 原生 FP16/FP32 `DeformableAttentionAggrPlugin` + `SparseInstanceBank` 端到端 3D 跟踪 (`track_id`) + INT8 Q/DQ |
| **Sparse4D v1 (H=4 / H=1)** | [cfgs/sparse4d_v1_r101_h4.yaml](cfgs/sparse4d_v1_r101_h4.yaml) / [cfgs/sparse4d_v1_r101_h1.yaml](cfgs/sparse4d_v1_r101_h1.yaml) | ResNet-101 Caffe + 26× 优化 `ModulatedDeformConv2dPlugin` (DCNv2) + 4 帧预分配 FP16 GPU 环形特征队列 / 单帧模式 |
| **BEVDet / BEVDet-OH (1f)** | [cfgs/bevdet.yaml](cfgs/bevdet.yaml) / [cfgs/bevdet-oh.yaml](cfgs/bevdet-oh.yaml) | 1-task / 6-task CenterHead、原生 FP16/FP32、CUB 零分配异步旋转 3D NMS |
| **BEVDet4D (2f) / Longterm (9f)** | [cfgs/bevdet_4d.yaml](cfgs/bevdet_4d.yaml) / [cfgs/bevdet_lt_depth.yaml](cfgs/bevdet_lt_depth.yaml) | `AlignBEV` + `GatherBEV` 时序对齐 + 4D CUDA Graph + 双槽 DMA Staging |
| **Joint BEVDet + FlashOCC** | [cfgs/bevdet_occ_joint.yaml](cfgs/bevdet_occ_joint.yaml) | 单引擎同时输出 3D 检测框 + 640k 语义体素 + 纯 C++ Joint 看板 |
| **FlashOCC M0 / M1 (1f)** | [cfgs/flashocc_m0.yaml](cfgs/flashocc_m0.yaml) / [cfgs/flashocc.yaml](cfgs/flashocc.yaml) | Ampere PTX `m16n8k16` 全融合 `TRT_FusedOccHead` |
| **FlashOCC-4D / Longterm (2f/9f)** | [cfgs/flashocc_4d.yaml](cfgs/flashocc_4d.yaml) / [cfgs/flashocc_4d_longterm.yaml](cfgs/flashocc_4d_longterm.yaml) | 任意 `adj_num` 原生 FP16 BEV 时序融合 |
| **FlashOCC M2 / M3 (4D-Stereo)** | [cfgs/flashocc_4d_stereo.yaml](cfgs/flashocc_4d_stereo.yaml) / [cfgs/flashocc_stbase_4d_stereo_512x1408.yaml](cfgs/flashocc_stbase_4d_stereo_512x1408.yaml) | 共享 TRT Workspace `StereoCostVolume` 单引擎插件 + SID/Linear 深度 |
| **BEVDetOCC (1f / 4D-Stereo 5D)** | [cfgs/bevdet_occ_3d.yaml](cfgs/bevdet_occ_3d.yaml) / [cfgs/bevdet_occ_r50_4d_stereo.yaml](cfgs/bevdet_occ_r50_4d_stereo.yaml) | `TRTBEVPoolV2` 5D 输出 `[1, Z, H, W, C]` |
| **Panoptic-FlashOCC** | [cfgs/panoptic_flashocc_r50_tiny.yaml](cfgs/panoptic_flashocc_r50_tiny.yaml) | 语义占据 + 确定性 CUDA-Graph 兼容 `PanopticPostprocessGPU` |

模型导出与转换工具保留在 [`tools/`](tools/)（[export_sparse4d_onnx.py](tools/export_sparse4d_onnx.py)、[sparse4d_v1_model.py](tools/sparse4d_v1_model.py)、[export_ckpt_standalone.py](tools/export_ckpt_standalone.py)、[export_flashocc_onnx.py](tools/export_flashocc_onnx.py)、[fuse_occhead_onnx.py](tools/fuse_occhead_onnx.py)、[export_qdq_modelopt.py](tools/export_qdq_modelopt.py)）；**运行时推理与可视化均 100% 纯 C++17，无需 Python 环境**。

---

## 项目目录结构（Modular Architecture）

```text
├── include/
│   ├── trt_bev_occ_sdk.h           # 公开纯 C++17 SDK 接口（零 CUDA/TRT/YAML 依赖）
│   ├── status.h                    # 公开 Status / StatusOr 错误码
│   ├── visualizer.h                # 公开零 Python 纯 C++17 可视化渲染接口
│   ├── bevdet.h                    # 核心运行时、共享 LSS 几何与 Sparse4DRuntimeState
│   ├── sparse4d_instance_bank.h    # Sparse4D v2/v3 时序实例库与 3D MOT 跟踪
│   ├── pipeline.h / preprocess.h / postprocess.h / panoptic_postprocess.h
│   └── plugins/
│       ├── plugin_base.h           # TrtDynamicPluginBase / TrtPluginCreatorBase 公共基类
│       └── {alignbev,bevpoolv2,dcnv2,dfa,gatherbev,occhead,stereo_cost_volume}_plugin.h
├── src/
│   ├── bevdet.cpp                  # 核心引擎生命周期、推理管线与 CUDA Graph 调度
│   ├── bevdet_temporal.cpp         # 共享 LSS 视图变换、在线标定与 Dense 4D/Stereo 时序
│   ├── bevdet_sparse4d.cpp         # Sparse4D v1(H=4/H=1) 环形特征队列与 v2/v3 桥接
│   ├── bevdet_benchmark.cpp        # 逐层 Profiler 与稳态 GPU 基准测试
│   ├── sdk_runtime.cpp             # PerceptionEngine 纯 C++17 门面实现
│   ├── sparse4d_instance_bank.cpp  # 运动补偿、Top-K 缓存与跨帧 track_id 解码
│   ├── preprocess.cu / postprocess.cu / iou3d_nms.cu / panoptic_postprocess.cu
│   ├── pipeline.cpp / data.cpp / cpu_jpegdecoder.cpp / nvjpegdecoder.cpp / visualizer.cpp
│   └── plugins/                    # 7 个活跃 TRT 10.9 自定义插件 (.cpp + .cu)
├── cfgs/                           # 纯模型算法/几何规格 YAML（供 SDK 与 export 使用）
├── launch/                         # bevdemo CLI 启动配置 YAML
├── tools/                          # ONNX 导出、TensorRT 引擎构建 (export_engine.cpp) 与官方评测脚本
├── tests/test_framework.cpp        # 16 项 CTest 单元、插件对齐与实机 SDK 并发测试
└── demo_bevdet.cpp                 # CLI 入口（推理 / --bench / --eval-dataset / --vis）
```

---

## 参考项目
- [SparseEnd2End / Sparse4D](https://github.com/ThomasVonWu/SparseEnd2End)
- [FlashOcc](https://github.com/Yzichen/FlashOCC)
- [TRT_FlashOcc（上游仓库）](https://github.com/hitumwangli/TRT_FlashOcc)
- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
- [NuScenes](https://www.nuscenes.org/)
- [BEVDet_TRT](https://github.com/LCH1238/bevdet-tensorrt-cpp)
