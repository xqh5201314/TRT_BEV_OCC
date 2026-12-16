# TRT_FlashOcc — FlashOcc 的 TensorRT C++/CUDA 部署与全链路性能优化

基于 TensorRT C++ / CUDA 实现的 **FlashOcc**（纯视觉 3D 语义占据网格预测）部署与全链路低延迟优化版本，涵盖：合并访存 FP16 零拷贝预处理、原生 FP16 `half2` 向量化 `TRTBEVPoolV2` 自定义插件、CUDA Graph 异步执行、GPU 端 `INT32→UINT8` 输出压缩与 Pinned Memory 异步 D2H、常驻线程池 JPEG 解码，以及**乒乓双缓冲解码/推理并行流水线**。

---

## 实测性能（RTX 3070 Laptop GPU，WSL2）

### 测试环境
- **GPU**：NVIDIA GeForce RTX 3070 Laptop GPU（8 GB 显存，Compute Capability 8.6 / `sm_86`）
- **软件环境**：WSL2 Ubuntu、CUDA 11.8、TensorRT 8.5.1.7、cuDNN 8、`yaml-cpp`、`Eigen3`、`libjpeg`、`nvjpeg`
- **测试模型**：`flashocc-r50`（`M1: FO(BEVDetOCC)-R50`），6 路环视相机 `1600×900` → 模型输入 `6×3×256×704`（`FP16`），输出 `1×200×200×16`（18 类语义占据标签）
- **精度与正确性校验**：
  - 优化前后 `640,000` 个体素精确一致率：**99.86%**（`639,099 / 640,000`）
  - `compute-sanitizer --tool memcheck`（单帧 & 双缓冲并发流水线）：**0 errors**

> **关于笔记本功耗降频与统计口径说明**：
> 笔记本 RTX 3070 Laptop 在持续 100% 满载约 1–2 秒后会触发功耗墙降频（`SW Power Capping / HW Power Braking`，核心频率自 1425 MHz 下调），因此下表同时给出**满频峰值延迟（`min`）**与**持续长测均值（`mean`）**。另外，与原仓库表（仅测引擎执行，不含解码、预处理与 D2H 拷贝）不同，下表全部计入**预处理与将预测结果拷回主机内存（D2H）的真实可用耗时**。

### 1. 分阶段 GPU 链路对比（`--bench`，20 次 Warmup + 100 次迭代）

| 阶段 / 指标 | 优化前（基线） | 优化后 | 加速比 |
|---|---:|---:|---:|
| **GPU 预处理**（含原 12.97 MB 冗余 D2D） | min 0.167 ms / mean 0.405 ms | **min 0.074 ms**（零拷贝直写 FP16） | **2.26×** |
| **TRT `Conv_0 + Relu_1`**（满频 / 降频态） | 3.302 ms / 10.563 ms | **0.693 ms / 1.400 ms** | **4.8× – 7.5×** |
| **TRT Reformat 节点合计**（满频 / 降频态） | 0.801 ms / 3.191 ms | **0.148 ms / 0.708 ms** | **4.5× – 5.4×** |
| **TRT `TRTBEVPoolV2` 插件**（满频 / 降频态） | 0.362 ms / 0.611 ms | **0.121 ms / 0.338 ms** | **1.8× – 3.0×** |
| **TRT 逐层 Profile 总耗时**（满频，20 次均值） | 47.184 ms | **29.107 ms** | **1.62× (-38.3%)** |
| **TRT 引擎满频最优单帧（`min`）** | 17.647 ms | **14.073 ms** | **-20.3%** |
| **后处理 D2H**（`200×200×16` 拷回 CPU） | mean 2.648 ms / min 0.627 ms | **mean 0.607 ms / min 0.150 ms**（打包 `0.014 ms` + 0.64 MB Pinned） | **4.2×** |
| **GPU 全链路（预处理 + TRT + D2H）** | mean 53.79 ms (18.6 FPS) / min 18.57 ms | **mean 36.63 ms (27.3 FPS) / min 14.19 ms (70.4 FPS)**（CUDA Graph） | **1.47×** |
| **同频降频态 A/B 稳态对比（预处理 + TRT + D2H）** | mean 71.63 ms (p95 84.52 ms) | **mean 62.42 ms (p95 67.64 ms)** | **-12.9% (p95 -20%)** |
| **调试文本落盘 `SavePtrTxt`（64 万行，可选）** | 461.9 ms（存在内存泄漏） | **34 – 119 ms**（1 MB 缓冲写入，无泄漏） | **4× – 13×** |

### 2. 端到端视频流吞吐（`--pipeline 50`，6× `1600×900` JPEG 解码 + GPU 推理全链路）

| 运行模式 | 平均单帧耗时 | 端到端吞吐 | 加速比 |
|---|---:|---:|---:|
| **原始未优化串行**（`decode_cpu` + 原 TRT + Pageable D2H） | ~93 – 109 ms | ~9.2 – 10.8 FPS | 1.00× |
| **优化后串行**（`CPU Decode` → `CUDA Graph`） | 67.96 ms（`25.79 + 42.17`） | 14.71 FPS | 1.37× |
| **双缓冲并行流水线**（`CPU Decode` ∥ `CUDA Graph`） | **49.50 ms** | **20.20 FPS** | **1.37× vs 串行** |
| **优化后串行**（`NVJPEG Decode` → `CUDA Graph`） | 54.94 ms（`17.09 + 37.85`） | 18.20 FPS | 1.69× |
| **双缓冲并行流水线**（`NVJPEG Decode` ∥ `CUDA Graph`） | **36.09 ms** | **27.71 FPS** | **1.52× vs 串行 / ~2.6×–3.0× vs 原始基线** |

- 采用 **`NVJPEG` + 乒乓双缓冲流水线** 时，6 路 `1600×900` 高分辨率 JPEG 解码的 **17.09 ms** 耗时被 **100% 隐藏**在 GPU 推理耗时之后。

---

## 核心优化内容

1. **编译目标修复与优化（`CMakeLists.txt`）**
   - 将 NVCC 编译架构从写死的 `sm_70` 修正为 `sm_86`（同时生成 `compute_86` PTX），解决 Ampere 显卡上所有自定义 CUDA kernel 静默报 `cudaErrorNoKernelImageForDevice` 的问题。
   - NVCC 编译选项由 `-O0 -g` 改为 `-O3 --use_fast_math -Xptxas -O3`，主机端由 `-O2` 改为 `-O3`。
2. **合并访存零拷贝 FP16 预处理（`src/preprocess.cu`、`src/bevdet.cpp`）**
   - 重写线程映射使同一 warp 内线程连续访问同一相机相邻列（100% 合并写 + 更高 L1/L2 缓存命中），均值/方差改为寄存器传参与 `fmaf` 计算，并直接输出 `FP16` 写入 TensorRT 输入显存，彻底消除 12.97 MB 冗余 D2D 拷贝。
3. **原生 FP16 向量化 `TRTBEVPoolV2` 插件（`src/bevpoolv2_plugin.cu`、`src/bevpoolv2_plugin.cpp`）**
   - 新增 `DataType::kHALF` 支持与 `half2` 向量化读写（`c=64` 时 1 个 warp 恰好处理 1 个完整 BEV pillar，128 字节合并读写，内部 FP32 累加保证精度）。
   - 使用 `cudaMemsetAsync(..., stream)` 替代原缺 `stream` 参数的清零 kernel，消除隐式默认流同步并支持 CUDA Graph 捕获。
4. **TensorRT 引擎重构与 CUDA Graph（`tools/export_engine.cpp`、`src/bevdet.cpp`）**
   - 将网络输入 `img` 直接设为 `DataType::kHALF`，开启 `BuilderFlag::kDIRECT_IO` 并校准动态维度 `opt_shapes`（`ranks=305000`、`intervals=22000`），使 `Conv_0` 直接走 Ampere TensorCore 并消除 `MaxPool_2` 前的 Reformat 拷贝。
   - 推理侧改为非阻塞流 `enqueueV2`，并将 `Preprocess + TRT + Pack + Pinned D2H` 捕获为 CUDA Graph 一次发射。
5. **后处理数据压缩与 Pinned D2H（`src/preprocess.cu`、`src/bevdet.cpp`、`src/debug.cpp`）**
   - 新增向量化 `int4 → uchar4` 打包 kernel（`2.56 MB → 0.64 MB`，PCIe 传输量减少 75%）+ `cudaMallocHost` 锁页内存异步 D2H。
   - 修复 `SavePtrTxt` / `ReadPtrTxt` 空指针崩溃与 `malloc` 内存泄漏，并增加 1 MB 写入缓冲。
6. **常驻线程池解码与双缓冲流水线（`include/thread_pool.h`、`include/pipeline.h`、`src/pipeline.cpp`）**
   - 新增 `FixedThreadPool` 常驻线程池消除每帧线程创建/销毁开销；`nvjpegDecoder` 改为预建复用流并零拷贝直写 `imgs_dev`（消除每帧 18 次 `cudaMemcpy2D` 和 CUDA Event 泄漏）。
   - 实现 `DoubleBufferPipeline`，分配 2 组独立 GPU 输入槽位、2 个预捕获 CUDA Graph 与 2 组 Pinned 输出缓冲，实现第 `t+1` 帧解码与第 `t` 帧 GPU 推理并行重叠。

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

### 3. 导出 TensorRT FP16 引擎
使用与 `cfgs/flashocc.yaml`（88 层深度）匹配的已训练 `flashocc-r50` ONNX 导出引擎：
```bash
mkdir -p model
./build/export ./onnx_for_c_trt/flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx ./model/bevdet_fp16.engine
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
