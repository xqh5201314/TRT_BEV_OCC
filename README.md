# TRT_BEV_OCC — BEVDet & FlashOCC 统一 TensorRT C++/CUDA 高性能推理框架

> 由 `TRT_FlashOcc` 演进重构而成的统一 BEV 3D 检测 + 3D 语义/全景占据 TensorRT C++/CUDA 推理引擎（单套代码与插件同时支持 BEVDet / BEVDet4D / FlashOCC / BEVDetOCC / Panoptic-FlashOCC / Joint Det3D+OCC）。

基于 TensorRT C++ / CUDA 构建的 **BEVDet（3D 目标检测）+ FlashOCC（3D 语义 / 全景占据网格）+ Joint Det3D+OCC（单引擎多任务）** 统一低延迟推理框架，涵盖：合并访存 FP16 零拷贝预处理、原生 FP16 `half2` 向量化 `TRTBEVPoolV2`（同时支持 2D BEV 4D 输出、3D Voxel 5D 输出与 SID/Linear 深度离散）、原生 FP16 任意帧数 `AlignBEV` / `GatherBEV`（支持 `[curr,adj]` 与 BEVStereo4D `[adj,curr]` 顺序）、**单引擎全融合双目代价体 `StereoCostVolume` CUDA 插件（零额外显存）**、**手写 Ampere PTX `m16n8k16` 全融合尾部 `TRT_FusedOccHead` 插件**、**INT8 混合精度量化（C++ PTQ Entropy2/MinMax + 敏感层自动 FP16 保护 & NVIDIA ModelOpt Explicit Q/DQ）**、原生 FP16/FP32 3D 检测头解码 + 旋转 3D IoU NMS、GPU 全景实例聚类 `PanopticPostprocessGPU`、2-Deep Event-Pipelined CUDA Graph 异步执行、GPU 端 `INT32→UINT8` 输出压缩与 Pinned Memory 异步 D2H、常驻线程池 + 16-MCU 对齐 ROI 裁剪 JPEG 解码、`BlockingSync` 零主机自旋，以及**乒乓双缓冲解码/推理并行流水线**。

---

## 实测性能（RTX 3070 Laptop GPU，WSL2）

### 测试环境
- **GPU**：NVIDIA GeForce RTX 3070 Laptop GPU（8 GB 显存，GA104 `sm_86`，40 SMs，满频 1455–1560 MHz，FP16-acc TensorCore 理论峰值 ~59.6 TFLOPS）
- **软件环境**：WSL2 Ubuntu、CUDA 11.8、TensorRT 8.5.1.7、cuDNN 8、`yaml-cpp`、`Eigen3`、`libjpeg-turbo`、`nvjpeg`
- **测试模型**：`flashocc-r50`（`M1: FO(BEVDetOCC)-R50`），6 路环视相机 `1600×900` → ROI 裁剪解码 `1600×596` → 模型输入 `6×3×256×704`（`FP16`），输出 `1×200×200×16`（18 类语义占据标签）
- **精度与正确性校验**：
  - 优化前后 `640,000` 个体素精确一致率：**99.8637%**（`639,128 / 640,000`，非空体素一致率 **99.7767%**；ROI 裁剪前后 **0 个体素差异**，100% 比特级无损）
  - `compute-sanitizer --tool memcheck`（全链路并发流水线）：**0 errors**
  - `compute-sanitizer --tool racecheck`（`fused_occhead_mma_v2_kernel` 共享内存竞态检查）：**0 hazards（0 errors, 0 warnings）**

> **关于笔记本功耗降频与统计口径说明**：
> 笔记本 RTX 3070 Laptop 在满血插电时可稳定在 **`P0 / 1410–1560 MHz / 95–115 W`**；持续高负载或限功耗模式下可能回落至 `P3 / 780 MHz / 50 W`。与原仓库表（仅测引擎执行，不含解码、预处理与 D2H 拷贝）不同，下表全部计入**解码、预处理与将预测结果拷回主机内存（D2H）的真实可用耗时**。

### 1. 端到端视频流吞吐对比（6× `1600×900` JPEG 解码 + GPU 预处理 + TRT 推理 + Pinned D2H）

| 演进阶段 / 运行模式 | 平均单帧耗时 | 端到端吞吐 | 解码 / GPU 拆解 | 相对初始基线 |
|---|---:|---:|---|---:|
| **原始未优化项目（串行 `decode_cpu` + 原 FP32 输入 TRT + Pageable D2H）** | ~93 – 109 ms | ~9.2 – 10.8 FPS | `~39–55 ms + ~54 ms` | 1.00× |
| **一轮优化 + 串行（`CPU Decode` → `CUDA Graph`）**（P0 满频） | 22.18 ms | 45.09 FPS | `7.49 ms + 14.68 ms` | ~4.2× |
| **一轮优化 + 双缓冲初版（`CPU Decode` ∥ `CUDA Graph`）**（P0 满频） | 14.97 – 17.15 ms | 58.30 – 66.79 FPS | 解码完全隐藏 | ~6.0× |
| **最终版串行（ROI 304 + `BlockingSync` + `CPU Decode`）**（P0 满频） | 19.65 ms | 50.88 FPS | `5.85 ms + 13.80 ms` | ~4.8× |
| **最终版串行（ROI 304 + `BlockingSync` + `NVJPEG`）**（P0 满频） | 18.58 ms | 53.83 FPS | `4.81 ms + 13.76 ms` | ~5.1× |
| **二轮优化双缓冲（ROI 304 + 2-Deep Lookahead Graph + `NVJPEG`）**（P0 满频） | 14.39 ms | 69.48 FPS | 解码完全隐藏 | ~6.5× |
| **二轮优化双缓冲（ROI 304 + 2-Deep Lookahead Graph + `CPU Decode`）**（P0 满频） | 14.24 ms | 70.21 FPS | 逼近 13.75 ms 纯 GPU 下限 | ~6.6× |
| **最终版串行（+ `TRT_FusedOccHead` + `CPU Decode`）**（P0 满频） | 17.75 ms | 56.34 FPS | `5.74 ms + 12.01 ms` | ~5.3× |
| **最终版串行（+ `TRT_FusedOccHead` + `NVJPEG`）**（P0 满频） | 17.21 ms | 58.11 FPS | `5.18 ms + 12.03 ms` | ~5.4× |
| **最终版双缓冲（M1 + `TRT_FusedOccHead` + `NVJPEG`）**（P0 满频） | 12.47 ms | 80.17 FPS | 解码完全隐藏 | ~7.5× |
| **最终版双缓冲（M1 + `TRT_FusedOccHead` + `CPU Decode`）**（P0 满频） | **12.40 ms** | **80.64 FPS** | **逼近 12.12 ms（82.5 FPS）纯 GPU Graph 下限** | **~7.5×** |
| **M0 双缓冲（`flashocc-r50-M0`, 44 深度层 + `TRT_FusedOccHead` + `CPU Decode`）**（P0 满频） | **9.86 ms** | **101.46 FPS** | **纯 GPU Graph 9.54 ms（104.9 FPS），`OccHead` 仅 0.237 ms** | **~9.5×** |

### 2. `xprobe` 深度剖析指标（CUPTI Per-Kernel / Memcpy / Whole-Graph / `--triage`）

| 维度 / 指标 | 优化前（基线 / 双缓冲初版） | 优化后（最终版） | 变化说明 |
|---|---:|---:|---|
| **纯 GPU CUDA Graph 回放（`--bench`, P0 满频）** | `13.71 – 13.75 ms`（融合前） | **`12.119 ms`**（`min 11.958 ms` / **82.5 FPS**） | 融合 OccHead 再降 ~1.6 – 1.9 ms |
| **OccHead 尾部 21 节点（`Transpose→MLP1→Softplus→MLP2→ArgMax`）** | `3,693.8 µs` @ P3 / `~1.95 ms` @ P0（6 算子, 14.7%） | **`1,129.5 µs` @ P3 / `0.572 ms` @ P0**（单插件, **4.7%**） | **3.27× 提速（-69.4%）**，~38.95 TFLOPS，2 blk/SM，`STACK=0` |
| **GPU 预处理（`preprocess_kernel_coalesced<__half>`）** | `min 0.167 ms`（含 12.97 MB D2D） | **`~28 µs` @ P0** (`51.9 µs` @ P3, Occ **1.00**) | 零 D2D 拷贝，2.26×+ 提速 |
| **`TRTBEVPoolV2` 自定义插件（`half2` 向量化）** | `0.362 ms`（FP32, `-O0`） | **`~55 µs` @ P0** (`101.0 µs` @ P3, Occ **1.00**) | 原生 FP16，3.0× 提速 |
| **TRT `Conv_0 + Relu_1` / 全网 Reformat 合计** | `3.302 ms` / `0.801 ms` | **`0.324 ms` / `0.086 ms`**（占全网 0.7%） | 零 Reformat 直连 `TRT_FusedOccHead`（`kHWC8`） |
| **后处理 D2H（`200×200×16` 拷回 CPU）** | `2.648 ms`（2.56 MB Pageable） | **`0.088 ms` + `9.6 µs` Pack**（0.64 MB Pinned） | 数据量 -75%，实测 `7.27 GB/s` |
| **单帧 `HtoD` 拷贝量 / 耗时（ROI 304 裁剪前后）** | `25.92 MB` / `3.644 ms` | **`17.16 MB` / `2.232 ms`** | 数据量 **-33.8%**，总传输耗时 **-44.5%** |
| **`stream 48` 帧间同步气泡（`DtoH → preprocess`）** | `1.035 / 0.778 / 0.777 ms` | **`0.523 / 0.488 / 0.473 ms`** | 气泡减半（**-49.5%**），稳态 GPU Busy **97.74%** |
| **`xprobe --triage` 主机 CPU 状态** | Rank 1 告警：`CPU_HOTSPOT`（主线程 100% 自旋） | **告警彻底消除**（仅 `GPU_KERNEL_DOMINANT 98%`） | 释放 1 个完整满载 CPU 核心 |
| **前 6 大热点卷积硬件屋顶占比** | 占总算力 47% | **49.3 – 53.9 TFLOPS（83% – 90% 理论峰值）** | 全网 `local_memory = 0`，已逼近 FP16 物理极限 |

### 3. 真实 Checkpoint 单引擎实测总表（RTX 3070 Laptop 8 GB，FP16 & INT8，对比 PyTorch FP32 真值）

所有已下载 `.pth` 权重均通过零 MMCV 独立导出脚本 [`tools/export_ckpt_standalone.py`](tools/export_ckpt_standalone.py)（`strict=True` 0 缺失/0 多余权重）导出为**单引擎** ONNX + `TRT_FusedOccHead`，并在 `sample0` 上与 PyTorch FP32 逐体素（640,000 体素）对齐验证，全链路 `compute-sanitizer --tool memcheck` 均为 **0 errors**：

| 模型 / 精度 | 启动配置 | 输入分辨率 / 特性 | 引擎大小 | 对比 PyTorch FP32 精度（一致率 / mIoU） | GPU 稳态延迟 / 吞吐 |
|---|---|---|---:|---|---:|
| **M0: FlashOCC-R50-M0 (FP16)** | [flashocc_m0.yaml](flashocc_m0.yaml) | `256×704`, 1f, D=44 Linear | 78 MB | **98.57%**（非空 97.54% / mIoU **93.36%**） | **8.60 ms (116.3 FPS)**（双缓冲 101.5 FPS） |
| **M0: FlashOCC-R50-M0 (INT8 PTQ)** | `engine/ckpt_m0_int8.engine` | Entropy2 + 敏感层 FP16（单帧校准） | 46 MB | **87.23%**（非空 78.10% / mIoU 52.17%） | **6.00 ms (166.8 FPS, 1.43×)**（双缓冲 137.5 FPS） |
| **M0: FlashOCC-R50-M0 (INT8 Q/DQ)** | `engine/ckpt_m0_qdq_int8.engine` | ModelOpt Explicit Q/DQ + ConvBN Fold | 47 MB | **81.86%**（12/12 类全检出 / mIoU 55.25%） | **7.51 ms (133.3 FPS)**（双缓冲 111.4 FPS） |
| **M1: FlashOCC-R50 (FP16)** | [flashocc.yaml](flashocc.yaml) | `256×704`, 1f, D=88 Linear | 87 MB | **99.86%**（vs 未融合 TRT FP16） | **12.12 ms (82.5 FPS)**（双缓冲 80.6 FPS） |
| **Panoptic-FlashOCC-R50-Tiny (FP16)** | [panoptic_flashocc_tiny.yaml](panoptic_flashocc_tiny.yaml) | `256×704`, BEVDepth ASPP+SE + 全景聚类 | 90 MB | **99.84%**（非空 96.09% / mIoU **93.63%**，20 实例） | **11.01 ms (90.8 FPS)** |
| **Panoptic-FlashOCC-R50-Tiny (INT8 PTQ)** | `engine/panoptic_r50_tiny_int8.engine` | Entropy2 + 敏感层 FP16 | 57 MB | **98.26%**（mIoU 63.69%，16 实例） | **7.65 ms (min 7.29 ms, ~1.45×)** |
| **M2: FlashOCC-R50-4D-Stereo (FP16)** | [flashocc_m2_4d_stereo.yaml](flashocc_m2_4d_stereo.yaml) | `256×704`, 2f + Stereo, D=88 **SID** | 115 MB | Frame0 **98.46%** / Frame1 **98.44%**（mIoU **93.76%**） | **19.74 ms (50.7 FPS)**（CUDA Graph，优化前 27.33 ms / 36.6 FPS） |
| **M3: FlashOCC-SwinB-4D-Stereo (FP16)** | [flashocc_m3_4d_stereo.yaml](flashocc_m3_4d_stereo.yaml) | `512×1408`, Swin-B 145M, 2f + Stereo, D=88 Linear | 490 MB | Frame0 **98.24%** / Frame1 **98.23%**（mIoU **91.91%**） | **370.6 ms**（冷态单帧） / **429.6 ms min**（1.49 TFLOPs） |
| **BEVDet-R50 (1f, FP16)** | [bevdet.yaml](bevdet.yaml) | `256×704`, 1f, D=59, `128×128` 10 类 3D 检测 (`bilinear`) | 87 MB | `mini_val` 官方 **mAP 0.2990 / NDS 0.3553**（超 PyTorch PIL 0.2957） | **8.57 ms (116.7 FPS)**（Graph；双缓冲 **103.2 FPS**） |
| **BEVDet4D-R50 (2f, FP16)** | [bevdet_4d.yaml](bevdet_4d.yaml) | `256×704`, 2f 时序 (`AlignBEV`+`GatherBEV`), D=59 (`bilinear`) | 102 MB | `mini_val` 官方 **mAP 0.2978 / NDS 0.3768**（超 PyTorch PIL 0.2968） | **9.57 ms (104.5 FPS)**（Graph；81 帧均值 **94.9 FPS**） |

### 4. 官方 nuScenes `v1.0-mini / mini_val`（81 帧未见真实运动场景）Ground-Truth 评测

通过 [tools/prepare_nuscenes_infos.py](tools/prepare_nuscenes_infos.py) + `./build/bevdemo --eval-dataset`（支持跨车标定自动重算）+ 官方 `nuscenes-devkit`（[tools/eval_nuscenes_official.py](tools/eval_nuscenes_official.py)，`detection_cvpr_2019`）在 `mini_val`（`scene-0103` `n008` + `scene-0916` `n015`，共 81 帧真实运动序列）上实测：

| 模型 | 推理后端 / 预处理 | 官方 mAP ↑ | 官方 NDS ↑ | mATE ↓ | mAOE ↓ | mAVE ↓ | Car AP | Cone AP | 81 帧平均推理 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BEVDet-R50 (1f)** | TRT FP16 (Nearest) | 0.2844 | 0.3456 | 0.7511 m | 0.7334 | 0.7269 | 0.567 | 0.584 | 13.55 ms (73.8 FPS) |
| **BEVDet-R50 (1f)** | **TRT FP16 (2×2 Bilinear)** | **0.2990 (+1.46)** | **0.3553 (+0.97)** | **0.7309 m** | 0.7327 | 0.7257 | **0.578** | **0.611** | **9.07 ms (110.3 FPS)** |
| **BEVDet-R50 (1f)** | *PyTorch FP32 (官方 PIL)* | *0.2957* | *0.3548* | *0.7433 m* | *0.7323* | *0.6907* | *0.580* | *0.578* | — |
| **BEVDet4D-R50 (2f)** | TRT FP16 (Nearest) | 0.2855 | 0.3685 | 0.7934 m | 0.6794 | 0.5108 | 0.588 | 0.557 | 10.52 ms (95.1 FPS) |
| **BEVDet4D-R50 (2f)** | **TRT FP16 (2×2 Bilinear)** | **0.2978 (+1.23)** | **0.3768 (+0.83)** | **0.7768 m** | **0.6749** | **0.5094** | **0.597** | **0.635** | **10.53 ms (94.9 FPS)** |
| **BEVDet4D-R50 (2f)** | *PyTorch FP32 (官方 PIL)* | *0.2968* | *0.3785* | *0.7655 m* | *0.6640* | *0.5150* | *0.592* | *0.608* | — |

- 同 81 帧真实 LiDAR 点云与 2,320 个可见 GT 3D 框（`lidar_pts ≥ 5`）上的 FlashOCC 双线性评测：**M0** 语义命中 **90.5%**（`8.58 ms / 116.6 FPS`）、**M1** **85.5%**（`12.03 ms / 83.2 FPS`）、**Panoptic-Tiny** **86.3%**（`11.10 ms / 90.1 FPS`）、**M2 4D-Stereo** LiDAR ±1 体素召回 **92.9%** / 语义命中 **89.8%**（`23.02 ms / 43.4 FPS`）、**M3 SwinB 4D-Stereo** LiDAR ±1 体素召回 **95.5%** / 语义命中 **89.9%**。

> **关键对齐细节说明**：
> - `M2 (flashocc-r50-4d-stereo-256x704.pth)` 训练使用 **`sid: true`**（对数深度间隔），而 `M3 (flashocc-stbase-4d-stereo-512x1408.pth)` 训练使用 **`sid: false`**（均匀深度间隔），且两者均遵循 BEVStereo4D 的 **`[adj, curr]`** 时序拼接顺序（通过 `GatherBEV` 插件属性 `curr_first=0` 自动适配，同时保持原有 BEVDet4D `curr_first=1` 向后兼容）。
> - `StereoCostVolume` 自定义 CUDA 插件（[src/stereo_cost_volume_plugin.cu](src/stereo_cost_volume_plugin.cu)）采用 **32×32 无 bank conflict 双路 `NCHW→NHWC` 转置 + 32-lane 并行有理极线投影 + `__ballot_sync/__ffs/__clz` 位掩码压缩 + 四角 `__half2` 寄存器缓存与 1 像素邻域移位复用 + 原生 Ampere `HFMA2/HSUB2/HABS2` SIMD + 8 像素合并写回**（0 寄存器溢出，`memcheck` 0 errors，`racecheck` 0 hazards）：
>   - 实测独立算子在 M2 上提速 **2.61×–2.70×（真实城市/高速运动 `10.76→4.13 ms` / `10.29→3.81 ms`）**、静止/低速提速 **11.07×（`10.31→0.93 ms`）**，M3 高速运动提速 **2.16×（`26.69→12.38 ms`）**；端到端 M2 稳态 GPU 流水线由 **27.33 ms（36.6 FPS）→ 19.74 ms（50.7 FPS）**，且使 145M 参数的 `M3 (512×1408)` 也能在 **8 GB 显存**笔记本 GPU 上以**单引擎**稳定构建与运行。
> - INT8 PTQ 当前示例仅使用 `sample0` 单帧校准；接入 nuScenes `data_infos` 64–256 帧（`--calib-data data/nuscenes/data_infos --calib-samples 128`）可进一步显著提升 INT8 精度。

---

## 核心优化内容

1. **编译目标修复与优化（`CMakeLists.txt`）**
   - 将 NVCC 编译架构从写死的 `sm_70` 修正为 `sm_86`（同时生成 `compute_86` PTX），解决 Ampere 显卡上自定义 CUDA kernel 静默报 `cudaErrorNoKernelImageForDevice` 的问题；编译选项改为 `-O3 --use_fast_math -Xptxas -O3`。
2. **合并访存零拷贝 FP16 双线性预处理（`src/preprocess.cu`、`src/bevdet.cpp`）**
   - 重写线程映射实现 100% 合并写与 L1/L2 局部性，新增 **3-FMA 融合 `2×2 Bilinear`（`align_corners=False`）** CUDA 内核（默认开启，支持 YAML `sampling: bilinear | nearest` 切换），实测仅 **`0.055 ms`**（较最近邻仅增 `17 µs`），在 nuScenes `mini_val` 上为 BEVDet / BEVDet4D 直接挽回 **`+1.46 / +1.23 mAP`** 与 **`+0.97 / +0.83 NDS`**；直接输出 `FP16` 写入 TensorRT 输入显存并支持 `src_y_offset` ROI 裁剪解码与跨场景相机标定动态更新。
3. **原生 FP16 向量化 `TRTBEVPoolV2` 插件（`src/bevpoolv2_plugin.cu`、`src/bevpoolv2_plugin.cpp`）**
   - 新增 `DataType::kHALF` 支持与 `half2` 向量化（`c=64` 时 1 个 warp 处理 1 个完整 BEV pillar，128B 合并读写 + FP32 累加），并用 `cudaMemsetAsync(..., stream)` 替代原缺流清零 kernel。
4. **TensorRT 引擎重构（`tools/export_engine.cpp`）**
   - 将输入 `img` 直接设为 `DataType::kHALF`、开启 `BuilderFlag::kDIRECT_IO` 并校准 `opt_shapes`（`ranks=305000`、`intervals=22000`），升级 `Conv_0` 至 Ampere TensorCore 并消除 `MaxPool_2` Reformat。
5. **后处理压缩与 Pinned D2H（`src/preprocess.cu`、`src/bevdet.cpp`、`src/debug.cpp`）**
   - 新增向量化 `int4 → uchar4` 打包 kernel（`2.56 MB → 0.64 MB`）+ `cudaMallocHost` 锁页异步 D2H；修复 `SavePtrTxt`/`ReadPtrTxt` 空指针崩溃与内存泄漏并加 1 MB 写缓冲。
6. **常驻线程池 + 16-MCU 对齐 ROI 裁剪解码（`include/thread_pool.h`、`src/cpu_jpegdecoder.cpp`、`src/nvjpegdecoder.cpp`）**
   - `FixedThreadPool` 消除每帧线程创建开销；`nvjpegDecoder` 零拷贝直写 `imgs_dev`（删 18 次 `cudaMemcpy2D`）。
   - `BEVDet::GetSafeCropTop()` 自动对齐 `floor(offset_h)` 至 16 行 JPEG MCU 边界（`304` 行），分别通过 `jpeg_skip_scanlines(304)` 与 `nvjpegDecodeParamsSetROI(0, 304, 1600, 596)` 跳过上方 33.8% 无效像素，大幅削减解码耗时、PCIe 拷贝量与显存占用。
7. **2-Deep Event-Pipelined 双缓冲流水线 + `BlockingSync` + WDDM Flush（`include/pipeline.h`、`src/pipeline.cpp`、`demo_bevdet.cpp`）**
   - 启用 `cudaDeviceScheduleBlockingSync` 消除 `cuStreamSynchronize` 占满 1 核 CPU 自旋。
   - 双槽位独立输入显存、双预捕获 CUDA Graph 与双 Pinned 输出缓冲，采用 2-Deep Lookahead 提前发射下一帧 Graph 并配合 `cudaStreamQuery(infer_stream)` 强制 WSL2 WDDM 立即刷新命令缓冲，将稳态 GPU Busy 推升至 **97.74%**。
8. **Ampere PTX `m16n8k16` 全融合尾部插件 `TRT_FusedOccHead`（`tools/fuse_occhead_onnx.py`、`include/occhead_plugin.h`、`src/occhead_plugin.cpp`、`src/occhead_plugin.cu`）**
   - 通过 ONNX 图手术将尾部 `Transpose_196 → MatMul_206 → Add_207 → Softplus_208 → MatMul_209 → Add_210 → Reshape_215 → ArgMax_216` 共 21 个节点合并为单个插件节点，消除 ~276 MB/帧中间 HBM 读写；输入直连 `Conv_194` 的 `kHWC8` 格式（零 Reformat），输出端按 `[0,3,2,1]` 坐标散写直接吸收 `Transpose_196`。
   - 内核采用 `BM=64`（256 线程）、寄存器持久化累加 `Y_acc[2][9]`（36 寄存器/线程，精确切分 288 列零填充）+ K 分块流式 `H1_p[64,128]`、原生 `mma.sync.aligned.m16n8k16.f16` + `ldmatrix.x4/.x2` + 无 bank conflict 的 XOR Swizzle、寄存器内融合稳定 Softplus（`max(x,0)+__logf(1+__expf(-|x|))`）及 Stage 2 三级 `cp.async.cg` 流水线，仅占 **44 KB SMEM（2 blocks/SM = 16 warps/SM）**、`REG=126 / STACK=0 / LOCAL=0`，同频提速 **3.27×**（P0 单层 **0.572 ms**，全网卷积占比升至 **90.2%**）。

---

## 统一多任务与多模型家族支持（BEVDet + FlashOCC 全系列）

本仓库通过统一的 **YAML 配置驱动架构**、**PyTorch→ONNX 统一导出器**、**配置驱动 TRT 引擎构建器** 与 **C++/CUDA 运行时**，同时支持纯视觉 3D 目标检测（BEVDet 系列）、3D 语义/全景占据（Yzichen/FlashOCC 全系列）以及单引擎 Joint Det3D+OCC 多任务推理：

### 1. 3D 目标检测（BEVDet 系列）与多任务联合（Det3D + OCC）

| 模型家族 | 对应配置模板 | 关键特性与已打通能力 | 验证状态 |
|---|---|---|---|
| **BEVDet (1f, 6-task)** | [cfgs/bevdet.yaml](cfgs/bevdet.yaml) | 36 路检测头（`reg_0..heatmap_5`）、混合标量/列表 `nms_rescale_factor`、每 task 独立 `nms_thr`、旋转 3D IoU NMS、CUDA Graph + 双缓冲流水线 | 端到端导出/解码/NMS 去重/`--bench`/`--pipeline`/`memcheck 0 errors` |
| **BEVDet-R50 / OH (1f, 1-task)** | [cfgs/bevdet-oh.yaml](cfgs/bevdet-oh.yaml) / [bevdet.yaml](bevdet.yaml) | 原生 **FP16/FP32** 检测头自动适配、动态检测头步长/分辨率自动推导、单引擎 10 类 CenterHead | **真实权重 (`bevdet-r50-cbgs.pth`) 实测 117.7 FPS (Graph) / 101.9 FPS (双缓冲)，PyTorch 100% 框对齐，`memcheck 0`** |
| **BEVDet4D-R50 (2f)** | [cfgs/bevdet_4d.yaml](cfgs/bevdet_4d.yaml) / [bevdet_4d.yaml](bevdet_4d.yaml) | `adj_num=1` 原生 FP16 `AlignBEV` + `GatherBEV (curr_first=1)` + `adjFrame` 历史帧 BEV 对齐融合 | **真实权重 (`bevdet-r50-4d-cbgs.pth`) 实测 105.1 FPS (Graph)，PyTorch 100% 框对齐，`memcheck 0`** |
| **BEVDet4D-Longterm (9f + BEVDepth)** | [cfgs/bevdet_lt_depth.yaml](cfgs/bevdet_lt_depth.yaml) | `adj_num=8` 长期多帧 BEV 融合 + 相机内外参 `cam_params` 深度估计注入 | 3 帧时序推理 + `memcheck 0 errors` |
| **Joint BEVDet + FlashOCC (单引擎多任务)** | [cfgs/bevdet_occ_joint.yaml](cfgs/bevdet_occ_joint.yaml) | 共享骨干/BEV 编码器，单引擎同时输出 `reg_0..heatmap_0`（3D 框）+ 融合 `TRT_FusedOccHead`（`cls_occ_label` 640k 体素） | 3D 框 + 640k 体素双输出验证 + `--bench`/`--pipeline`/`memcheck 0` + 叠加可视化 |

### 2. 3D 语义 / 全景占据网格（Yzichen/FlashOCC 全系列）

| 模型家族 | 对应配置模板 | 关键特性与已打通插件 | 验证状态 |
|---|---|---|---|
| **M0: FlashOCC-R50-M0** (1f) | [cfgs/flashocc_m0.yaml](cfgs/flashocc_m0.yaml) / [flashocc_m0.yaml](flashocc_m0.yaml) | 44 深度层，`TRT_FusedOccHead` `<128,256>` PTX 快速路径（**0.237 ms**） | 真实 ONNX 实测 **101.46 FPS**（Graph **104.9 FPS**），`memcheck 0 errors` |
| **M1: FlashOCC-R50** (1f) | [cfgs/flashocc.yaml](cfgs/flashocc.yaml) / [flashocc.yaml](flashocc.yaml) | 88 深度层，`TRT_FusedOccHead` `<256,512>` PTX 快速路径（**0.572 ms**） | 真实 ONNX 实测 **80.64 FPS**（匹配率 **99.8637%**），`memcheck/racecheck 0` |
| **FlashOCC-R50-4D** (2f) | [cfgs/flashocc_4d.yaml](cfgs/flashocc_4d.yaml) | `adj_num=1` 原生 FP16 `AlignBEV` + `GatherBEV` + `adjFrame` 时序缓存 | 3 帧多架构端到端导出/推理 + `memcheck 0 errors` |
| **FlashOCC-4D-Longterm** (9f) | [cfgs/flashocc_4d_longterm.yaml](cfgs/flashocc_4d_longterm.yaml) | `adj_num=8` 长期多帧 BEV 对齐融合（支持任意 `adj_num`） | 3 帧多架构端到端导出/推理通过 |
| **M2: FlashOCC-R50-4D-Stereo** (2f) | [cfgs/flashocc_4d_stereo.yaml](cfgs/flashocc_4d_stereo.yaml) / [flashocc_m2_4d_stereo.yaml](flashocc_m2_4d_stereo.yaml) | 4D BEV (`[adj,curr]`) + 优化版 `StereoCostVolume` (`half2` SIMD + 位掩码压缩) + `sid: true` + `TRT_FusedOccHead` | 真实权重实测 **50.7 FPS (19.74 ms)**，PyTorch FP32 对齐 **98.44%**（mIoU 93.76%），`memcheck/racecheck 0` |
| **M3: FlashOCC-SwinB-4D-Stereo** | [cfgs/flashocc_stbase_4d_stereo_512x1408.yaml](cfgs/flashocc_stbase_4d_stereo_512x1408.yaml) / [flashocc_m3_4d_stereo.yaml](flashocc_m3_4d_stereo.yaml) | 高分 `512×1408` Swin-Base 145M + `StereoCostVolume` + `sid: false` + 8 GB 单引擎构建 | 真实权重实测 PyTorch FP32 对齐 **98.23%**（mIoU 91.91%），`memcheck 0` |
| **BEVDetOCC (1f)** (R50, `256×704`, mIoU 31.60) | [cfgs/bevdet_occ_3d.yaml](cfgs/bevdet_occ_3d.yaml) | `TRTBEVPoolV2` 5D 输出 `[1, Z, H, W, C]`（`output_z=16`）+ 3D 卷积头 | 端到端导出/推理 + `memcheck 0 errors` |
| **BEVDetOCC-4D-Stereo (2f)** (R50, `256×704`, mIoU 36.1) | [cfgs/bevdet_occ_r50_4d_stereo.yaml](cfgs/bevdet_occ_r50_4d_stereo.yaml) | 5D `TRTBEVPoolV2` (`output_z=16`) + `C*Z` 展平 `AlignBEV/GatherBEV` + Stereo | 3 帧端到端导出/推理 + `memcheck 0 errors` |
| **BEVDetOCC-4D-Stereo (2f)** (Swin-B, `512×1408`, mIoU 42.0) | [cfgs/bevdet_occ_stbase_4d_stereo_512x1408.yaml](cfgs/bevdet_occ_stbase_4d_stereo_512x1408.yaml) | 高分 `512×1408` + 5D 3D 体素 + 4D 时序 + Stereo | 配置驱动导出与运行链路打通 |
| **Panoptic-FlashOCC** | [cfgs/panoptic_flashocc_r50_tiny.yaml](cfgs/panoptic_flashocc_r50_tiny.yaml) / [panoptic_flashocc_tiny.yaml](panoptic_flashocc_tiny.yaml) | BEVDepth ASPP+SE + 语义占据 + `PanopticPostprocessGPU`（中心 NMS + 体素实例聚类） | 真实权重实测 **90.8 FPS (FP16)** / **~130 FPS (INT8)**，PyTorch FP32 对齐 **99.84%**，20 实例，`memcheck 0` |
| **任意自定义 OccHead 维度** | 任意 YAML | `TRT_FusedOccHead` 通用 FP16 Fallback（任意 `in_dim / hidden_dim / Dz / C / ReLU / SiLU / GELU`） | `96→192→8×17 ReLU` 对比未融合 TRT 匹配率 **99.9991%** |

### 统一模型导出、构建与可视化流程
```bash
# 1) 从 BEVDet / FlashOCC 仓库统一导出 ONNX（--task 支持 auto / det / occ / det+occ，--arch 自动识别 1f/3d/4d/stereo/panoptic）
python3 tools/export_flashocc_onnx.py \
    --repo /path/to/BEVDet_or_FlashOCC \
    --config /path/to/config.py \
    --checkpoint /path/to/ckpt.pth \
    --task auto --arch auto \
    --out-onnx onnx_for_c_trt/custom/model.onnx \
    --out-cfg cfgs/custom.yaml \
    --fuse-occhead

# 2) （或对已有 OCC ONNX）拓扑自动识别并融合 OccHead 尾部
python3 tools/fuse_occhead_onnx.py --input model.onnx --output model_fused.onnx

# 3) 配置驱动导出 TensorRT FP16 / INT8 引擎（自动推导分辨率/深度/3D/4D/Stereo Profile）
./build/export model_fused.onnx engine/custom_fp16.engine cfgs/custom.yaml --fp16
./build/export model_fused.onnx engine/custom_int8.engine cfgs/custom.yaml --int8 --calib-data ./flashocc_m0.yaml

# （或使用无需 MMCV 的独立导出脚本直接导出 .pth 权重：支持 flashocc_m0 / bevdepth_pano / flashocc_m2_stereo / flashocc_m3_swin_stereo / bevdet_r50 / bevdet_r50_4d）
python3 tools/export_ckpt_standalone.py --arch bevdet_r50 \
    --checkpoint checkpoints/bevdet-r50-cbgs.pth \
    --out-onnx onnx/bevdet_r50/bevdet_r50.onnx
./build/export onnx/bevdet_r50/bevdet_r50.onnx engine/bevdet_r50_fp16.engine cfgs/bevdet-oh.yaml --fp16

python3 tools/export_ckpt_standalone.py --arch bevdet_r50_4d \
    --checkpoint checkpoints/bevdet-r50-4d-cbgs.pth \
    --out-onnx onnx/bevdet_r50_4d/bevdet_r50_4d.onnx
./build/export onnx/bevdet_r50_4d/bevdet_r50_4d.onnx engine/bevdet_r50_4d_fp16.engine cfgs/bevdet_4d.yaml --fp16

python3 tools/export_ckpt_standalone.py --arch flashocc_m2_stereo \
    --checkpoint checkpoints/flashocc-r50-4d-stereo-256x704.pth \
    --out-onnx onnx/m2_r50_4d_stereo/flashocc_m2.onnx --fuse-occhead
./build/export onnx/m2_r50_4d_stereo/flashocc_m2_fused_occhead.onnx engine/flashocc_m2_4d_stereo_fp16.engine cfgs/flashocc_4d_stereo.yaml --fp16

python3 tools/export_ckpt_standalone.py --arch flashocc_m3_swin_stereo \
    --checkpoint checkpoints/flashocc-stbase-4d-stereo-512x1408.pth \
    --out-onnx onnx/m3_swinb_4d_stereo/flashocc_m3.onnx --fuse-occhead
./build/export onnx/m3_swinb_4d_stereo/flashocc_m3_fused_occhead.onnx engine/flashocc_m3_4d_stereo_fp16.engine cfgs/flashocc_stbase_4d_stereo_512x1408.yaml --fp16 --workspace-gb 2

# （或使用 NVIDIA ModelOpt 导出 Explicit Q/DQ INT8 ONNX）
/path/to/modelopt_env/bin/python tools/export_qdq_modelopt.py --arch flashocc_m0 \
    --checkpoint checkpoints/flashocc-r50-M0-256x704.pth --cfg cfgs/flashocc_m0.yaml \
    --out-onnx onnx/ckpt_m0/flashocc_m0_qdq.onnx --fuse-occhead
./build/export onnx/ckpt_m0/flashocc_m0_qdq_fused_occhead.onnx engine/ckpt_m0_qdq_int8.engine cfgs/flashocc_m0.yaml --int8

# 4) 统一推理（支持 BEVDet / BEVDet4D / FlashOCC / Panoptic / M2 / M3，支持 --frames N / --pipeline N / --bench）
./build/bevdemo ./bevdet.yaml                            # BEVDet-R50 (1f FP16, Graph 117.7 FPS / 双缓冲 101.9 FPS)
./build/bevdemo ./bevdet_4d.yaml --frames 2              # BEVDet4D-R50 (2f FP16, Graph 105.1 FPS)
./build/bevdemo ./flashocc.yaml                          # M1 FlashOCC-R50 (FP16)
./build/bevdemo ./flashocc_m0.yaml --pipeline 50         # M0 FlashOCC-R50-M0 双缓冲（101.5 FPS）
./build/bevdemo ./panoptic_flashocc_tiny.yaml            # Panoptic-FlashOCC-R50-Tiny（语义 + 20 实例）
./build/bevdemo ./flashocc_m2_4d_stereo.yaml --frames 3  # M2 FlashOCC-R50-4D-Stereo 连续帧推理（50.7 FPS）
./build/bevdemo ./flashocc_m3_4d_stereo.yaml --frames 2  # M3 FlashOCC-SwinB-4D-Stereo 512x1408 连续帧推理

# 5) 统一可视化（纯 BEVDet 3D 框 / 纯 OCC / Panoptic 实例 / Joint OCC+Det3D 叠加）
python3 tools/vis_occ.py --det-only --boxes c++_output/bevdet_egobox.txt --out c++_output/bevdet_vis.png
python3 tools/vis_occ.py --input c++_output/bevdet_occ_label_result_cpu.txt --boxes c++_output/bevdet_egobox.txt --out c++_output/joint_vis.png
python3 tools/vis_occ.py --shape 200 200 16 --inst-input c++_output/bevdet_occ_inst_result_cpu.txt
```

---

## 数据与模型准备

请按如下目录结构放置下载的模型与数据文件（均已通过 `.gitignore` 排除，不纳入代码仓库）：

```text
├── data/nuscenes/data_infos/       # [Download1] nuScenes 元数据（全量评测时需要）
├── debug_file_from_torch/          # [Download2] 可选：PyTorch 精度对齐调试输入
├── onnx_for_c_trt/                 # [Download3] ONNX 模型
│   └── flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx
└── model/
    └── bevdet_fp16.engine          # 通过 ./build/export 在本机导出生成
```

- [Download1 (Google Drive)](https://drive.google.com/file/d/1RkjzvDJH4ZapYpeGZerQ6YZyervgE1UK/view?usp=drive_link) | [百度网盘（提取码：pa1v）](https://pan.baidu.com/s/1TyPoP6OPbkvD9xDRE36qxw?pwd=pa1v)
- [Download2 (Google Drive)](https://drive.google.com/file/d/1MxcApSI-CZMinuSOriJZ8JPIM_r-rmoX/view?usp=sharing)
- [Download3 (Google Drive)](https://drive.google.com/file/d/1dlN27GDuTB-RcnLS87s-EEmcLpNz2dDS/view?usp=sharing)

---

## 编译与运行

### 1. 环境配置（WSL2 注意事项）
```bash
source /home/xqh/linus/envs/cuda11.8_trt8.5.1.7.sh
# WSL2 下需将 /usr/lib/wsl/lib 加入 LD_LIBRARY_PATH，避免 libcudnn_cnn_infer.so.8 找不到 libcuda.so：
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

### 2. 编译项目
按本机路径检查 `CMakeLists.txt` 中的 `TENSORRT_INCLUDE_DIRS` / `TENSORRT_LIBRARY_DIRS` 以及显卡算力架构（默认 `sm_86`），然后执行：
```bash
mkdir -p build && cd build
cmake .. && make -j1
cd ..
```

### 3. ONNX 尾部融合与导出 TensorRT FP16 引擎
使用与 `cfgs/flashocc.yaml`（88 层深度）匹配的已训练 `flashocc-r50` ONNX，先执行 OccHead 融合再导出引擎：
```bash
mkdir -p model
# 将 Transpose_196 .. ArgMax_216 共 21 个节点融合为 TRT_FusedOccHead_196
python3 tools/fuse_occhead_onnx.py
# 导出融合版 TensorRT FP16 引擎（传入对应 YAML 自动推导全部输入 Profile）
./build/export ./onnx_for_c_trt/flashocc-r50/bevdet_fp16_fused_occhead.onnx ./model/bevdet_fp16.engine ./cfgs/flashocc.yaml

# 或导出 M0 引擎（101.46 FPS 端到端）
python3 tools/fuse_occhead_onnx.py \
    --input onnx_for_c_trt/flashocc-r50-M0/bevdet_fp16_fuse_for_c_and_trt.onnx \
    --output onnx_for_c_trt/flashocc-r50-M0/bevdet_fp16_fused_occhead.onnx
./build/export ./onnx_for_c_trt/flashocc-r50-M0/bevdet_fp16_fused_occhead.onnx ./model/flashocc_m0_fp16.engine ./cfgs/flashocc_m0.yaml
```

### 4. 推理、性能测试与可视化
```bash
mkdir -p c++_output

# 单帧推理（flashocc.yaml 中 is_result_save: true 时保存 c++_output/bevdet_occ_label_result_cpu.txt）
./build/bevdemo ./flashocc.yaml

# 双缓冲流水线吞吐测试（50 帧持续流，分别对比 CPU / NVJPEG 的串行与双缓冲并行）
./build/bevdemo ./flashocc.yaml --pipeline 50

# 全阶段耗时剖析 + TensorRT 逐层 Profile + 双缓冲流水线综合基准测试
./build/bevdemo ./flashocc.yaml --bench

# 生成 6 路相机 + BEV 俯视占据图 + 3D 语义体素可视化（输出到 c++_output/occ_vis.png）
python3 tools/vis_occ.py
```

---

## 参考项目
- [FlashOcc](https://github.com/Yzichen/FlashOCC)
- [TRT_FlashOcc（上游仓库）](https://github.com/hitumwangli/TRT_FlashOcc)
- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
- [NuScenes](https://www.nuscenes.org/)
- [BEVDet_TRT](https://github.com/LCH1238/bevdet-tensorrt-cpp)
