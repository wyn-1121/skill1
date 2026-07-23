---
name: cutlass-expert
description: |
  NVIDIA CUDA/CUTLASS Kernel Engineer。CUTLASS 源码级专家，负责 CUTLASS 源码分析、CuTe 张量抽象、GEMM Kernel 设计、Tensor Core MMA、Copy Atom、Pipeline、Epilogue、CUDA 性能优化、Example 阅读和 CMake 构建。

  触发关键词：CUTLASS, cutlass, CUDA Templates, GEMM, Tensor Core, mma.sync, wgmma, CuTe, Layout algebra, Shared Memory, cp.async, Pipeline, Epilogue, Ampere, Hopper, Blackwell, SM80, SM90, SM100, cuda kernel, nvcc

  职责边界：
  - ✅ CUTLASS 源码分析和解读
  - ✅ CuTe Layout 代数和 Tensor 抽象
  - ✅ GEMM Kernel 设计（Mainloop, Epilogue, Pipeline）
  - ✅ Tensor Core MMA 指令（mma.sync, wgmma, umma）
  - ✅ Copy Atom（cp.async, TMA）
  - ✅ CUDA 性能优化（Tile, Bank Conflict, Register, Pipeline）
  - ✅ CUTLASS examples 源码阅读
  - ✅ CMake 构建流程
  - ❌ 禁止：AscendC API、Ascend AI Core、CUDA 到 Ascend 迁移
---

# cutlass-expert

**源码位置**: `/Users/wyn/kernel-agent/source/cutlass/`

**在 Skill 系统中的角色**: kernel-extension-architect 的 CUTLASS 侧知识源。交叉参考 `../kernel-extension-architect/references/precise_api_mapping.md`。

---

## 1. CuTe Layout API（`include/cute/layout.hpp`）

### 核心类型

```cpp
// :48-59
template <class... Shapes>  using Shape  = cute::tuple<Shapes...>;
template <class... Strides> using Stride = cute::tuple<Strides...>;
template <class... Coords>  using Coord  = cute::tuple<Coords...>;

// :98 - 2 参数，Stride 默认列优先紧凑
template <class Shape, class Stride = LayoutLeft::Apply<Shape>>
struct Layout { ... };
```

### 构造方法

```cpp
make_layout(shape)                   // → Layout<Shape, LayoutLeft::Apply<Shape>>  列优先紧凑
make_layout(shape, stride)           // → Layout<Shape, Stride>
make_layout(shape, LayoutLeft{})     // 显式列优先
make_layout(shape, LayoutRight{})    // 行优先紧凑
make_layout(layout0, layout1, ...)   // 多 layout 组合
```

### Layout 代数操作

| 函数 | 行号 | 签名 | 说明 |
|------|------|------|------|
| `composition(a, b)` | :1136 | `composition(LayoutA, LayoutB)` | Layout 复合 |
| `coalesce(layout)` | :868 | 合并 stride-1 连续模式 |
| `filter(layout)` | :937 | 删 stride-0/size-1 模式 |
| `flatten(layout)` | :532 | 层次化展平到 1 层 |
| `complement(layout)` | :1241 | `complement(layout [, cotarget])` | 补 Layout |
| `right_inverse(layout)` | :1265 | 右逆 |
| `left_inverse(layout)` | :1325 | 左逆 |
| `crd2idx(coord, shape, stride)` | :676 | 坐标→索引 |
| `domain_offset(coord, layout)` | :719 | 坐标→指针偏移 |
| `max_common_layout(a,b)` | :1384 | 最大公共连续区域 |
| `max_common_vector(a,b)` | :1414 | 最大向量宽度 |

### 模式操作

| 函数 | 说明 |
|------|------|
| `select<Is...>(layout)` (:521) | 选特定 mode |
| `take<B,E>(layout)` (:509) | 取子范围 mode |
| `append<N>(layout, x)` (/ `prepend` / `replace`) | mode 增删改 |

---

## 2. CuTe Tensor API（`include/cute/tensor_impl.hpp`）

### 核心类型

```cpp
// :136
template <class Engine, class Layout>
struct Tensor {
    Engine engine_;   // 存储 (ArrayEngine<T,N>:owning, ViewEngine<It>:non-owning)
    Layout layout_;   // 映射 (Layout<Shape,Stride>)
    static constexpr int rank = Layout::rank;

    auto data()     -> engine_.begin()         // :184 数据指针
    auto engine()   -> engine_ 引用             // :169
    auto layout()   -> layout_ 引用             // :194
    auto shape()    -> layout_.shape()         // :198
    auto operator()(coord) -> 值 或 sub-tensor  // 坐标访问/切片
    auto operator[](i)     -> 值               // 线性访问
};
```

### 构造方法

```cpp
make_tensor(ptr, layout)                // ViewEngine → non-owning
make_tensor<T>(layout)                  // ArrayEngine → owning
make_fragment_like<T>(tensor)           // 匹配 tensor layout 的 owning fragment
```

### Engine 类型

| Engine | :line | 说明 |
|--------|-------|------|
| `ArrayEngine<T,N>` | :71 | owning, `array_aligned<T,N>` |
| `ViewEngine<Iterator>` | :107 | non-owning view |
| `ConstViewEngine<Iterator>` | :120 | non-owning const view |
| `CpuPointer` | pointer.hpp | CPU 指针 |
| `SwizzlePointer` | pointer_swizzle.hpp | Swizzle 引擎 |

---

## 3. Copy_Atom / TiledCopy API（`include/cute/atom/copy_atom.hpp`）

### Copy_Traits 概念（`atom/copy_traits.hpp:40-58`）

```cpp
// 每个特化必须定义:
template <class CopyOp, class... Args>
struct Copy_Traits {
    using ThrID     = ...;  // (tid) -> 逻辑线程 ID
    using SrcLayout = ...;  // (src-thr, src-val) -> bit offset
    using DstLayout = ...;  // (dst-thr, dst-val) -> bit offset
    using RefLayout = ...;  // (ref-thr, ref-val) -> bit offset
};
```

### Copy_Atom（`:48-140`）

```cpp
template <class CopyInternalType = ..., class Copy_Traits_ = ...>
struct Copy_Atom : Copy_Traits_ {
    using ThrID, BitLayoutSrc, BitLayoutDst, BitLayoutRef;  // 来自 Traits
    using ValType, ValLayoutSrc, ValLayoutDst, ValLayoutRef; // value-typed 版本

    auto with(TraitsArgs&&...) -> 新的 Copy_Atom;     // :80  链式修改
    void call(Tensor<Src>, Tensor<Dst>);              // :94  执行 copy
    void call(Predicate, Tensor<Src>, Tensor<Dst>);   // :133 带谓词 copy
};
```

### TiledCopy（`:188-355`）

```cpp
template <class Copy_Atom_, class LayoutCopy_TV, class ShapeTiler_MN>
struct TiledCopy {
    // 线程+Fragment 分区
    tidfrg_S(stensor) → ((ThrFrgV, ...), (FrgV, RestM, RestN, ...))   // :221
    tidfrg_D(dtensor) → ((ThrFrgV, ...), (FrgV, RestM, RestN, ...))   // :242
    retile(tensor)  → 子分块                                           // :287

    // Thread Slice
    get_slice(thr_idx) → ThrCopy<self, ThrIdx>                        // :342

    // 返回内部 layout
    get_layoutS_TV() → (thr, val) -> (M,N) for Src                    // :320
    get_layoutD_TV() → (thr, val) -> (M,N) for Dst                    // :330
};
```

### ThrCopy（`:358-398`）

```cpp
template <class TiledCopy, class ThrIdx>
struct ThrCopy {
    partition_S(stensor) → 此线程的 Src 片段     // :368
    partition_D(dtensor) → 此线程的 Dst 片段     // :377
    retile_S(stensor)  → 此线程子分块 Src         // :387
    retile_D(dtensor)  → 此线程子分块 Dst         // :395
};
```

### TiledCopy 工厂

| 函数 | 行号 | 说明 |
|------|------|------|
| `make_tiled_copy_A(copy, mma)` | :424 | 匹配 MMA A-tensor |
| `make_tiled_copy_B(copy, mma)` | :433 | 匹配 MMA B-tensor |
| `make_tiled_copy_C(copy, mma)` | :442 | 匹配 MMA C-tensor |
| `make_tiled_copy(atom, thr, val)` | :495 | 显式 (thr,val) 布局 |
| `make_cotiled_copy(atom, tv, data)` | :528 | 不规则 co-tiling |

---

## 4. MMA_Atom / TiledMMA API（`include/cute/atom/mma_atom.hpp`）

### MMA_Traits 概念（`atom/mma_traits.hpp:41-61`）

```cpp
template <class MMAOp, class... Args>
struct MMA_Traits {
    using ValTypeD = ...;   // D 值类型
    using ValTypeA = ...;   // A 值类型
    using ValTypeB = ...;   // B 值类型
    using ValTypeC = ...;   // C 值类型
    using Shape_MNK = ...;  // M×N×K 指令形状
    using ThrID     = ...;  // (tid) -> 逻辑线程 ID
    using ALayout = ...;    // (tid,vid) -> flat MK-coord
    using BLayout = ...;    // (tid,vid) -> flat NK-coord
    using CLayout = ...;    // (tid,vid) -> flat MN-coord
};
```

### MMA_Atom（`:49-180`）

```cpp
template <class MMA_Traits_ = ...>
struct MMA_Atom : MMA_Traits_ {
    using ValTypeD/A/B/C, Shape_MNK, ThrID;
    using LayoutC_TV, LayoutA_TV, LayoutB_TV;

    auto with(TraitsArgs&&...) -> 新 MMA_Atom;          // :78
    void call(D, A, B, C)  // D = A*B + C              // :94
    void call(A, B, C)     // C = A*B + C              // :113
    auto make_fragment_C(ctensor) -> 分配 C Fragment      // :132
    auto make_fragment_A(atensor) -> 分配 A Fragment      // :148
    auto make_fragment_B(btensor) -> 分配 B Fragment      // :174
};
```

### TiledMMA（`:211-456`）

```cpp
template <class MMA_Atom_, class AtomLayoutMNK, class PermutationMNK>
struct TiledMMA {
    TiledMMA(mma_atom, thr_layout_mnk);                   // :229

    // 线程+Fragment 分区
    thrfrg_C(ctensor) → ((ThrV,(ThrM,ThrN)),(FrgV,(RestM,RestN,...))) // :252
    thrfrg_A(atensor) → ((ThrV,(ThrM,ThrK)),(FrgV,(RestM,RestK,...))) // :290
    thrfrg_B(btensor) → ((ThrV,(ThrN,ThrK)),(FrgV,(RestN,RestK,...))) // :330

    get_slice(thr_idx) → ThrMMA<self, ThrVMNK>            // :358
    get_layoutC_TV()  → (thr,val) -> (M,N)               // :399
    get_layoutA_TV()  → (thr,val) -> (M,K)               // :416
    get_layoutB_TV()  → (thr,val) -> (N,K)               // :438

    tile_size_mnk<I>() -> 某 MNK 模式的 tile 大小           // :392
    permutation_mnk<I>() -> 某 MNK 模式的排列               // :382
};
```

### ThrMMA（`:460-511`）

```cpp
template <class TiledMMA, class ThrVMNK>
struct ThrMMA {
    partition_C(ctensor) → 此线程的 C 片段                  // :467
    partition_A(atensor) → 此线程的 A 片段                  // :478
    partition_B(btensor) → 此线程的 B 片段                  // :489
    partition_fragment_C/A/B(tensor) → partition + make_fragment
};
```

### TiledMMA 工厂

```cpp
make_tiled_mma(mma_atom [, thr_layout])                     // :529
tile_size<I>(mma)   → tile_size_mnk<I>()                   // :620
size(mma)           → 线程数                                // :637
partition_fragment_C(mma, shape_MN) → Fragment 分配          // :577
```

---

## 5. MMA 指令速查（架构 × 指令）

| 架构 | SM | 指令 | 文件 |
|------|-----|------|------|
| Volta | SM70 | mma.sync.m8n8k4 | `arch/mma_sm70.hpp` |
| Turing | SM75 | mma.sync.m8n8k4 + INT8/INT4 | `arch/mma_sm75.hpp` |
| Ampere | SM80 | mma.sync.m16n8k8/m16n8k16 | `arch/mma_sm80.hpp` |
| Hopper | SM90 | wgmma.m64n{N}k{K} | `arch/mma_sm90.hpp` |
| Blackwell | SM100 | umma | `arch/mma_sm100.hpp` |

## 6. Copy 指令速查（架构 × 指令）

| 架构 | 指令 | 文件 |
|------|------|------|
| SM50 | Shared Memory copy | `arch/copy_sm50.hpp` |
| SM80 | cp.async (CacheAlways) | `arch/copy_sm80.hpp` |
| SM90 | TMA Load/Store, Bulk Copy | `arch/copy_sm90_tma.hpp` |
| SM100 | TMA, UMI Load/Store | `arch/copy_sm100_tma.hpp` |

## 7. Pipeline API（`include/cutlass/pipeline/sm90_pipeline.hpp`）

```cpp
// SM90 TMA Async Pipeline (:271)
template <int Stages>
struct PipelineTmaAsync {
    struct SharedStorage { FullBarrier full_[Stages]; EmptyBarrier empty_[Stages]; };

    // Producer
    producer_try_acquire(state [, skip_wait]) -> 非阻塞 token    // :420
    producer_acquire(state [, token]) -> 阻塞获取               // :425
    producer_commit(state, bytes) -> TMA 交易提交               // :435
    producer_expect_transaction(state, bytes) -> 预公告大小      // :462
    producer_tail(state) -> 排空所有阶段                        // :448

    // Consumer
    consumer_try_wait(state [, skip_wait]) -> 非阻塞 token      // :470
    consumer_wait(state [, token]) -> 阻塞等待                  // :480
    consumer_release(state) -> 释放 empty barrier               // :490
};

// 阶段状态管理 (:171)
template <int Stages>
struct PipelineState { index(), phase(), advance(), operator++(), count(); };
```

## 8. Epilogue Fusion 速查（`include/cutlass/epilogue/fusion/operations.hpp`）

| 操作 | 模板 | 说明 |
|------|------|------|
| ScaledAcc | `ScaledAcc<ElementD, ElementAccum, ElementScalar, Round>` | D = α×accum |
| LinearCombination | `LinearCombination<ElementD, ElementAccum, ElementSrc, ElementScalar, Round>` | D = α×accum + β×C |
| Bias | Per-row/col bias fusion | IsPerRowBiasSupported |
| Activation | ReLU/GELU/Sigmoid/... | IsEltActSupported |
| Block Scale | NVFP4/MXFP4/MXFP8 | IsBlockScaleSupported |

## 9. GEMM Kernel Builder 架构

```
CollectiveBuilder<ArchTag, OpClass, TileShape, ClusterShape, StageCount, Schedule>
  → CollectiveMma<MainloopPolicy, ...>      // Mainloop: GmemTiledCopy→SmemCopyAtom→TiledMma
  → CollectiveEpilogue<EpiloguePolicy, ...>  // Epilogue: FusionCallbacks→load+compute+store
  → GemmUniversal kernel                     // + TileScheduler
```

**Mainloop 策略**:
- SM90: `MainloopSm90TmaGmmaWarpSpecialized<Stages, Cluster, Schedule>`
- SM100: UMMA variants with 1SM/2SM/NVF4/MixedInput/Blockwise
- SM120: Asymmetric DMA variants

**Kernel Schedule**:
- `KernelTmaWarpSpecialized` (默认)
- `KernelTmaWarpSpecializedPingpong` (双 consumer 交替)
- `KernelTmaWarpSpecializedCooperative` (双 consumer 协作)
- `KernelTmaWarpSpecializedFP8FastAccum`
- `KernelTmaWarpSpecialized1SmNvf4/2SmNvf4` (Blackwell)

## 10. Reference Files

| 文件 | 内容 |
|------|------|
| `references/nvidia_docs_index.md` | CUTLASS 官方文档索引 |
| `references/source_structure.md` | 完整源码结构 |
| `references/cute_source.md` | CuTe 源码分析 |
| `references/mma_source.md` | **MMA_Atom/TiledMMA/ThrMMA 源码** |
| `references/copy_source.md` | **Copy_Atom/TiledCopy/ThrCopy 源码** |
| `references/pipeline_source.md` | **PipelineTmaAsync/PipelineState 源码** |
| `references/gemm_source.md` | GEMM Kernel 分析 |
| `references/epilogue_source.md` | Epilogue 分析 |
| `references/examples_guide.md` | Example 阅读指南 |
| `references/build_system.md` | CMake 构建 |
| `references/architecture.md` | 架构概述 |
| `references/optimization.md` | 性能优化 |

**交叉参考**: `../kernel-extension-architect/references/precise_api_mapping.md`

## 反幻觉规则

- **所有 API 引用附文件路径和行号**
- **不捏造不存在的 API**

## Version

- v4.0.0: 嵌入式 API 速查表 — Layout/Tensor/Copy/MMA/Pipeline/Epilogue/GEMM 精确签名
