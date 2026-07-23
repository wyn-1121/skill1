# NVIDIA CUTLASS Official Documentation Index

> 官方文档地址: https://docs.nvidia.com/cutlass/latest/

## 文档结构总览

CUTLASS 官方文档（docs.nvidia.com/cutlass/latest/）涵盖以下三大板块：

### 1. CuTe DSL (Python)

面向 Python 的领域特定语言，用于快速 kernel 开发和自动调优。

| 章节 | 描述 |
|------|------|
| Overview / Functionality / Quick Start Guide | CuTe DSL 入门 |
| Introduction | DSL 介绍 |
| Code Generation | 代码生成 |
| Control Flow | 控制流 |
| JIT Argument Generation | JIT 参数生成 |
| JIT Argument: Layouts | JIT Layout 参数 |
| Struct-like JIT Arguments | 结构体类型 JIT 参数 |
| JIT Caching | JIT 缓存 |
| JIT Compilation Options | JIT 编译选项 |
| JIT Types | JIT 类型系统 |
| Integration with Frameworks | 与框架集成 |
| Debugging with the DSL | DSL 调试 |
| IKET Profiling | IKET 性能分析 |
| Autotuning with the DSL | DSL 自动调优 |
| Educational Notebooks | 教育 Notebook |
| Naming Conventions | 命名规范 |
| MMA Programming Guides | MMA 编程指南（wmma / wgmma / tcgen05）|
| CuTe DSL API | API 参考（cute, cute_nvgpu, pipeline, utils）|
| Limitations / FAQs | 限制和常见问题 |

### 2. CUTLASS Operator API

算子级别的 Python API，用于发现、编译和执行 kernels。

| 章节 | 描述 |
|------|------|
| CUTLASS Operator API | 算子 API 概述 |
| Tutorials | 7 个教程（基础 GEMM、融合 epilogue、自定义 kernel、延迟优化、fake tensor、grouped GEMM、block-scaled GEMM）|
| API reference | Operator / Arguments / Kernel discovery / Metadata |

### 3. CUTLASS C++

C++ 模板库，核心实现。

| 章节 | 描述 |
|------|------|
| Overview | CUTLASS 概述 |
| Getting Started | Quickstart, IDE Setup, Build (VS/Clang), Functionality, Terminology, Fundamental Types, Programming Guidelines, GEMM Heuristics |
| Efficient GEMM in CUDA | 层级分块结构详解（Threadblock/Warp/Thread-level GEMM）|
| Synchronization primitives | Pipeline, Barrier 同步原语 |
| CUTLASS Profiler | 性能分析工具 |
| GEMM Performance Measurement Guidelines | 性能测试指南 |
| Dependent Kernel Launch | 依赖 Kernel 启动 |
| Blackwell Specific | Blackwell SM100 GEMMs, Cluster Launch Control |
| CuTe | 00_quickstart → 0z_tma_tensors 系列教程 |
| CUTLASS 3.x | Design, Backwards Compatibility, GEMM API |
| CUTLASS 2.x | Layouts and Tensors, GEMM API, Tile Iterator, Utilities |
| Code Organization | 代码组织结构 |
| Grouped Kernel Schedulers | 分组 Kernel 调度 |
| CUTLASS Convolution | 隐式 GEMM 卷积 |

## Efficient GEMM in CUDA 核心内容

### 层级分块结构

```
for cta_n:   // Threadblock-level concurrency
  for cta_m:
    for cta_k:   // GEMM mainloop (one iteration = one stage)
      for warp_n:     // Warp-level parallelism
        for warp_m:
          for warp_k:   // fully unroll (one iteration = one k Group)
            for mma_k:  // Instruction-level parallelism
              for mma_n:
                for mma_m:
                  mma_instruction(d, a, b, c);  // TensorCore
```

### Threadblock-level GEMM

- Tile 尺寸: `ThreadblockShape::{kM, kN, kK}`
- 从 Global Memory 加载数据
- 需平衡: 大 Tile → 更少 GM 访问 vs 问题尺寸匹配

### Warp-level GEMM

- 多个 warp 从 Shared Memory 取数据到寄存器
- 实现: mma.sync / wmma 指令，或 CUDA core 线程级计算
- 避免 Shared Memory Bank Conflict
- 大 WarpTile → 更多数据复用

### Thread-level GEMM

- 每个线程负责特定数量的元素
- 2D tiled 结构，线程内寄存器复用
- SGEMM/IGEMM/HGEMM/DGEMM 通过 SIMT 计算

### 优化策略

1. **Software Pipelining** (双重缓冲):
   - Threadblock-scoped: 两个 Shared Memory tile
   - Warp-scoped: 两个寄存器 fragment

2. **Threadblock Rasterization** (swizzle):
   - 连续 threadblock 映射到相邻区域 → L2 cache 复用
   - 定义在 `cutlass/gemm/threadblock_swizzle.h`

3. **Parallelized Reductions**:
   - **Split-K**: 跨 threadblock 并行归约 K 维度
   - **Sliced-K**: 跨 warp 并行归约 K 维度

4. **Warp Specialization** (Hopper SM90):
   - Producer warp group: TMA 加载 GM→SM
   - Consumer warp group(s): MMA 计算
   - Async Pipeline 同步
   - 三种 kernel: Warp-Specialized / Persistent Cooperative / Persistent Ping-Pong

### Epilogue

- 独立阶段，线程通过 Shared Memory 交换数据
- Striped access pattern 合并访问 GM
- 支持线性缩放和 elementwise 操作
- Visitor Pattern 支持自定义操作

## 数据类型支持

- **浮点**: FP64, FP32, TF32, FP16, BF16
- **Tensor Core-emulated FP32**
- **8-bit 浮点**: e5m2, e4m3
- **Block scaled**: NVFP4, MXFP4, MXFP6, MXFP8
- **整数**: 4-bit, 8-bit signed/unsigned
- **二值**: 1-bit

## 架构支持

| 架构 | SM | Tensor Core | 关键指令 |
|------|-----|-------------|---------|
| Ampere | SM80 | V2 | mma.sync.m16n8k8, cp.async |
| Hopper | SM90 | V3 | wgmma, TMA |
| Blackwell | SM100 | V4 | umma, FP8 |

## CuTe Tutorial 索引

| 教程 | 内容 |
|------|------|
| 00_quickstart | CuTe 快速入门 |
| 01_layout | Layout = Shape + Stride |
| 02_layout_algebra | Layout 代数（composition, product, divide）|
| 03_tensor | Tensor<Engine, Layout> |
| 04_algorithms | CuTe 算法 |
| 0t_mma_atom | MmaAtom 抽象 |
| 0x_gemm_tutorial | GEMM kernel 实现教程 |
| 0y_predication | 谓词/掩码 |
| 0z_tma_tensors | TMA tensor |
