# CUTLASS ↔ AscendC API 精确映射与差异分析

> **目标**: 为 asc-devkit/impl/tensor_api 接口编写提供精确的 CUTLASS 参照，指出两者在接口设计、模板参数、抽象方式上的具体差异。

---

## 1. 总体设计哲学差异

| 维度 | CUTLASS (CuTe) | AscendC (Te) |
|------|---------------|-------------|
| **Layout 抽象** | `Layout<Shape, Stride>` 是独立一等公民，支持完整代数系统 | `Layout<Shape, Stride, Info>` 是辅助结构，`Info` 携带 `LayoutPattern + TraitType` |
| **Tensor 抽象** | `Tensor<Engine, Layout>` — Engine(存储) 和 Layout(映射) 正交分离 | `BaseTensor<EngineType, LayoutType>` — 类似分离，但 Layout 绑定 `LayoutPattern` |
| **Atom 模式** | `Copy_Atom` + `TiledCopy` — Atom 描述单指令，Tiled 描述多线程分块 | `CopyAtom<CopyTraits<...>>` — 一体化设计，通过 `CopyTraits` 承载操作参数 |
| **Pipeline** | 完整生产者-消费者 Pipeline + Barrier 系统 | `PipeBarrier` 流水同步，无高级 Pipeline 抽象 |
| **类型层级** | 编译期全模板化，零运行时开销 | 编译期全模板化，零运行时开销 |
| **全局/局部区分** | 不区分 GlobalTensor/LocalTensor，统一 `Tensor` | 显式 `GlobalTensor` vs `LocalTensor`，基于 Location |
| **LayoutPattern** | 不存在 LayoutPattern 概念，通过 Shape/Stride 隐含 | 明确的 12 种 LayoutPattern（ND/DN/NZ/ZN/ZZ/NN…）|
| **Fractal 布局** | 通过 ComposedLayout + Swizzle 表达 | 通过 MakeFractalShape + LayoutPattern 原生支持 |

---

## 2. Layout 系统精确对比

### 2.1 核心类型定义

**CUTLASS** (`include/cute/layout.hpp:48-59`):
```cpp
template <class... Shapes>  using Shape  = cute::tuple<Shapes...>;
template <class... Strides> using Stride = cute::tuple<Strides...>;
template <class... Coords>  using Coord  = cute::tuple<Coords...>;
template <class... Layouts> using Tile   = cute::tuple<Layouts...>;

template <class Shape, class Stride = LayoutLeft::Apply<Shape>>
struct Layout { /* Shape + Stride */ };
```

**AscendC** (`impl/tensor_api/tensor/layout_definition.h:36-49`):
```cpp
template <typename... Shapes>  using Shape  = Std::tuple<Shapes...>;
template <typename... Strides> using Stride = Std::tuple<Strides...>;
template <typename... Coords>  using Coord  = Std::tuple<Coords...>;
template <typename... Layouts> using Tile   = Std::tuple<Layouts...>;

template <typename T, typename U, typename Info = Std::ignore_t>
struct Layout : Std::tuple<T, U> { /* Shape + Stride + Info(Pattern+Trait) */ };
```

**关键差异**:
1. CUTLASS `Layout` 只有 2 参数，Stride 默认 `LayoutLeft::Apply<Shape>`（列优先紧凑）
2. AscendC `Layout` 有 3 参数，第 3 参数 `Info` 携带 `tuple<LayoutPattern, TraitType>`
3. AscendC 没有 `LayoutLeft`/`LayoutRight` 概念，通过 `MakeFrameLayout<Pattern>()` 决定
4. AscendC `MakeLayout()` 单参数重载不保证 `LayoutLeft` 语义而是 `MakeShape` 自动推导连续 stride

### 2.2 Layout 构造

| 操作 | CUTLASS | AscendC |
|------|---------|---------|
| 构造 Layout | `make_layout(shape)` / `make_layout(shape, stride)` | `MakeLayout(shape)` / `MakeLayout(shape, stride)` |
| 命名布局 | `make_layout(shape, LayoutLeft{})` / `LayoutRight{}` | `MakeFrameLayout<NDLayoutPtn>(rows, cols)` |
| Fractal 布局 | 不存在内置概念 | `MakeFrameLayout<NZLayoutPtn, half>(m, k)` |
| 复合布局 | `composition(a, b)` / `ComposedLayout` | 不存在 |
| Layout + Pattern | N/A | `MakePatternLayout<Pattern, Trait>(shape, stride)` |
| Crd2Idx | `crd2idx(coord, shape, stride)` (free fn) | `Crd2Idx(coord, shape, stride)` (free fn) |

**CUTLASS 有而 AscendC 没有的 Layout 操作**:
- `composition()` — Layout 复合
- `coalesce()` — 合并可合并的 mode
- `filter()` — 移除 stride-0 和 size-1 的 mode
- `flatten()` / `unflatten()` — 层次化展平/恢复
- `complement()` — 补 Layout
- `right_inverse()` / `left_inverse()` — 左右逆
- `max_common_layout()` / `max_common_vector()` — 最大公共 Layout
- `domain_offset()` — 坐标到指针偏移
- **Layout 是一个完整的代数闭包系统**

**AscendC 有而 CUTLASS 没有的**:
- `MakeFrameLayout` — 直接构造带 LayoutPattern 的 Fractal 布局
- `MakeFractalShape` — Fractal 维度分解
- `Squeeze` — 维度压缩
- `LayoutPattern` 概念 — 显式标记布局模式，用于路由分派
- `LayoutTrait` — 携带 C0 对齐等布局特性
- 12 种预定义 LayoutPattern: `ND`, `DN`, `NZ`, `ZN`, `ZZ`, `NN`, `NDExt`, `DNExt`, 以及 4 种 Scale 变体

### 2.3 Layout 查询

| 操作 | CUTLASS | AscendC |
|------|---------|---------|
| `shape()` | `layout.shape<Is...>()` | `layout.Shape<Is...>()` |
| `stride()` | `layout.stride<Is...>()` | `layout.Stride<Is...>()` |
| `rank` | `Layout::rank` (static) | `Layout::rank` (static); `Rank(layout)` (free fn) |
| `depth` | `depth(shape)` (free fn) | `Layout::depth` = `NestingDepthV<Shape>` |
| `size(shape)` | `size(shape)` (free fn) | `Size(layout)` (free fn) |
| `cosize` | `cosize(layout)` | `Cosize(layout)` (free fn) |
| `Get<I>` | `get<I>(tuple)` (free fn) | `Get<I...>(layout)` (free fn) |
| `Select<I>` | `select<Is...>(layout)` | `Select<I...>(layout)` (free fn) |
| `Capacity` | N/A | `Capacity(layout)` (含对齐填充) |

---

## 3. Tensor 系统精确对比

### 3.1 核心定义

**CUTLASS** (`include/cute/tensor_impl.hpp:136`):
```cpp
template <class Engine, class Layout>
struct Tensor {
    Engine  engine_;    // ArrayEngine 或 ViewEngine
    Layout  layout_;    // Layout<Shape, Stride>
    // rank = Layout::rank
    // data() -> engine_.begin()
    // operator()(coord) -> engine_[layout_(coord)]
};
```
- 全局/局部不区分，统一 `Tensor<ViewEngine<Iterator>, Layout>`
- Engine 类型: `ArrayEngine<T,N>` (owning), `ViewEngine<Iterator>` (non-owning), `ConstViewEngine<Iterator>`

**AscendC** (`impl/tensor_api/tensor/tensor_impl.h:51-285`):
```cpp
template <typename EngineType, typename LayoutType>
struct BaseTensor {
    Std::tuple<layoutType, engineType> rep;  // 存储 Layout + Engine
    
    auto GetTensor(), GetEngine(), GetLayout(), GetData();
    auto GetShape(), GetStride(), GetSize(), GetCapacity();
    auto operator[](const Coord&);
    auto operator()(const Coord&);  // Slice
    auto Slice(const Coord&, const Info&);
};

// 派生的 GlobalTensor / LocalTensor
using GlobalTensor = ...;  // 加 SetL2CacheHint(CacheMode)
using LocalTensor = ...;   // 同 BaseTensor
```

**关键差异**:
1. CUTLASS 不区分 Global/Local；AscendC **显式区分**，通过 Location 推导
2. CUTLASS `allocator` / `shape()` 在 layout 上；AscendC 提供 `GetShape()/GetShape()` 两个层级
3. AscendC 有 `Slice(cood, info)` 函数式切片，CUTLASS 通过 `operator()(coord)` 隐式切片
4. AscendC `SetL2CacheHint` 是 `GlobalTensor` 专有方法
5. AscendC `operator()` 返回切片后的 sub-tensor；CUTLASS 同样行为

### 3.2 Tensor 构造

| 操作 | CUTLASS | AscendC |
|------|---------|---------|
| 创建 Tensor | `make_tensor(ptr, layout)` | `MakeTensor(ptr, layout)` |
| 创建 owning Tensor | `make_tensor<T>(layout)` | N/A → 使用 `__ca__ T buf[N]` + `MakeMemPtr(buf)` + `MakeTensor` |
| 从 Shape+Stride | `make_tensor(ptr, make_layout(shape, stride))` | `MakeTensor(ptr, shape, stride)` |
| Fragment 构造 | `make_fragment_like<T>(tensor)` | N/A |

### 3.3 内存位置系统

| 概念 | CUTLASS | AscendC |
|------|---------|---------|
| 全局内存 | `T*` (GMEM) | `__gm__ T*` → `Location::GM` → `GlobalTensor` |
| 统一缓冲 | `__shared__ T*` | `__ubuf__ T*` → `Location::UB` → `LocalTensor` |
| L1 缓存 | N/A | `__cbuf__ T*` → `Location::L1` → `LocalTensor` |
| L0A | N/A | `__ca__ T*` → `Location::L0A` → `LocalTensor` |
| L0B | N/A | `__cb__ T*` → `Location::L0B` → `LocalTensor` |
| L0C | N/A | `__cc__ T*` → `Location::L0C` → `LocalTensor` |
| L0ScaleA/B | N/A | `T*` → `Location::L0ScaleA/L0ScaleB` → `LocalTensor` |
| BIAS | N/A | `__biasbuf__ T*` → `Location::BIAS` |
| FIXBUF(BT) | N/A | `__fbuf__ T*` → `Location::FIXBUF` |
| SSBUF | N/A | `__ssbuf__ T*` → `Location::SSBUF` |

**CUTLASS 有而 AscendC 没有的**:
- `make_counting_tensor(layout)` — 计数 Tensor（迭代器模式）
- CUTLASS 统一 Engine 抽象（`ArrayEngine`, `ViewEngine`, `ConstViewEngine`），AscendC 依赖 HardwareMemPtr + ViewEngine 但更复杂
- CUTLASS 的 `recast_ptr` 指针类型转换

**AscendC 有而 CUTLASS 没有的**:
- 精细的 Location 类型系统（10 种内存位置）
- `GetMemLocation` — 从 Tensor 恢复 Location 类型
- `HardwareMemPtr<PtrPattern, Pointer>` — 硬件地址限定符包装
- `SetL2CacheHint` / `CacheMode` — L2 缓存策略

---

## 4. Copy 系统精确对比

### 4.1 Atom 设计

**CUTLASS** (`include/cute/atom/copy_atom.hpp:48`):
```cpp
// Copy_Atom = Copy_Traits + value type 的包装
template <class CopyInternalType = Copy_Traits::ValType, 
          class Copy_Traits_ = Copy_Traits<CopyOperation, CopyOpArgs...>>
struct Copy_Atom : Copy_Traits_ {
    using Traits = Copy_Traits_;
    // Copy_Traits 是概念（concept），定义:
    //   ThrID, SrcLayout, DstLayout, RefLayout
    // with(args...) → 链式修改参数
    // call(src, dst) → 执行 copy
    // call(prd, src, dst) → 带谓词 copy
};

// TiledCopy = Copy_Atom + 线程布局 + 分块形状
template <class Copy_Atom_, class LayoutCopy_TV, class ShapeTiler_MN>
struct TiledCopy {
    // tidfrg_S(stensor) → 线程分区 Src tensor
    // tidfrg_D(dtensor) → 线程分区 Dst tensor
    // get_slice(thr_idx) → ThrCopy (每线程切片)
};
```

**AscendC** (`impl/tensor_api/atom/copy_atom_impl.h:50-80`):
```cpp
// CopyAtom 一体化 — 没有 Copy_Atom → TiledCopy 的分离
template <typename... Args>
struct CopyAtom<CopyTraits<Args...>> : CopyTraits<Args...> {
    using TraitType = ...;
    static constexpr const TraitType defaultTrait = ...;
    
    // Call(params...) — 直接调用
    // with(args...) — 链式修改 trait
};
```

**核心差异**:
1. **CUTLASS 两层架构**: `Copy_Atom` (单指令) + `TiledCopy` (多线程分块) → 显式分块
2. **AscendC 单层架构**: `CopyAtom<CopyTraits>` 一体化，分块通过 `CopyTraits` 参数控制
3. CUTLASS 有 `ThrCopy::partition_S/D()` 线程级分区；AscendC 无显式线程分布
4. CUTLASS 有 `retile_S/D()` 子分块支持；AscendC 没有
5. CUTLASS 4 参数 `CopyTraits`: `<CopyOp, Traits, CopyOpWith, TraitsWith>`；AscendC 同样 4 参数

### 4.2 Copy 操作映射

| CUTLASS Copy 操作 | AscendC CopyAtom | 说明 |
|-------------------|-----------------|------|
| `UniversalCopy<S,D>` (通用逐元素) | N/A | AscendC 通过 CopyMode::NORMAL 内置 |
| `SM80_CP_ASYNC_CACHEALWAYS` (cp.async) | `CopyGM2UB` | Vector Unit: GM→UB |
| `SM90_TMA_LOAD` / `SM90_TMA_STORE` | `CopyGM2L1` | Cube Unit: GM→L1 (TMA 等价体) |
| `SM90_BULK_COPY_G2S` (LDSM) | `CopyL12L0A` / `CopyL12L0B` | Cube Unit: L1→L0A/L0B |
| `SM90_BULK_COPY_S2G` (STSM) | `CopyUB2GM` (Vector) | Vector Unit: UB→GM |
| N/A | `CopyL12UB` | Cube Unit: L1→UB |
| N/A | `CopyL12BT` | Cube Unit: L1→BT(FIXBUF) |
| N/A | `CopyL12FB` | Cube Unit: L1→FB |
| N/A | `CopyL0C2GM` | Cube Unit: L0C→GM (with Fixpipe) |
| N/A | `CopyL0C2UB` | Cube Unit: L0C→UB (with Fixpipe) |
| N/A | `CopyGM2UB` (Vector) | Vector Unit: GM→UB |
| N/A | `CopyUB2L1` (Vector) | Vector Unit: UB→L1 |
| N/A | `CopyL12L0ScaleA/B` | MX 精度：L1→L0ScaleA/L0ScaleB |
| N/A | `CopyL0C2UB` (Fixpipe) | Cube Unit: 从累加器搬出 |

**AscendC 13 种 CopyAtom 的完整列表**:
```
Cube Unit (11 种): CopyGM2L1, CopyL12UB, CopyL12L0A, CopyL12L0B,
                    CopyL12L0ScaleA, CopyL12L0ScaleB, CopyL12BT, CopyL12FB,
                    CopyL0C2GM, CopyL0C2UB, CopyUB2GM(L1→UB→GM via Cube)
Vector Unit (3 种): CopyGM2UB, CopyUB2GM, CopyUB2L1
```

### 4.3 CopyMode 差异

| CUTLASS | AscendC | 说明 |
|---------|---------|------|
| N/A | `CopyMode::NORMAL` | 直接搬运，匹配布局 |
| N/A | `CopyMode::TRANS` | 搬运时转置（NZ↔ZN）|
| N/A | `CopyMode::TRANS_B8B4` | 搬运转置 + b8b4 打包 |

### 4.4 Copy API 调用

| 操作 | CUTLASS | AscendC |
|------|---------|---------|
| 创建 CopyAtom | `auto copy = Copy_Atom<CopyOp, ValType>{}` | `auto copy = MakeCopy(CopyGM2L1{})` |
| 带 trait 创建 | 非 fluent，通过 `with()` | `MakeCopy(CopyGM2L1{}, CopyGM2L1Trait{...})` |
| 执行 Copy | `copy(tgtensor, sgtensor)` (TiledCopy) | `Copy(atomCopy, dst, src)` |
| Tiled copy | `make_tiled_copy_A/B/C(copy, mma)` | 由 `CopyTraits` 内置 |
| 量化 copy | N/A | `Copy(atomCopy, dst, src, quantParam)` |

---

## 5. MMA/Mmad 系统精确对比

### 5.1 Atom 设计

**CUTLASS** (`include/cute/atom/mma_atom.hpp:49`):
```cpp
// MMA_Atom = MMA_Traits 包装
template <class MMA_Traits_ = MMA_Traits<MMAOp, MMAOpArgs...>>
struct MMA_Atom : MMA_Traits_ {
    // MMA_Traits 定义:
    //   ValTypeD/A/B/C, FrgTypeA/B/C
    //   Shape_MNK (M×N×K 指令形状)
    //   ThrID, ALayout, BLayout, CLayout
    // with(args...) → 链式修改
    // call(D, A, B, C) → D = A*B + C
    // call(A, B, C) → C = A*B + C
    // make_fragment_C/A/B(tensor) → 分配 Fragment
};

// TiledMMA = MMA_Atom + 线程分块 MNK + 排列
template <class MMA_Atom_, class AtomLayoutMNK, class PermutationMNK>
struct TiledMMA {
    // thrfrg_C/A/B(tensor) → 线程 + Fragment 分区
    // get_slice(thr_idx) → ThrMMA
};
```

**AscendC** (`impl/tensor_api/atom/mmad_atom_impl.h`, `mmad_traits_impl.h:33-49`):
```cpp
// MmadAtom = MmadTraits 包装（同 CopyAtom 模式）
template <typename... Args>
struct MmadAtom<MmadTraits<MmadOperation, Args...>> : MmadTraits<MmadOperation, Args...> {
    using TraitType = MmadTrait;
    static constexpr const TraitType defaultTrait = ...;
    // with(args...) → 链式修改
};

// MmadTrait 参数:
//   fmOffset: int32_t, kDirectionAlign: bool, cmatrixSource: bool,
//   disableGemv: bool, mmadType: MmadType

// MmadParams 参数:
//   m: uint16_t, n: uint16_t, k: uint16_t,
//   unitFlag: uint8_t, cmatrixInitVal: bool

// Mmad() API:
//   Mmad(atom, dst, fm, filter) — C = A * B
//   Mmad(atom, dst, fm, filter, bias) — C = A * B + Bias
//   MakeMmad(MmadOperation{}, trait) — 构造原子
```

**核心差异**:

| 维度 | CUTLASS | AscendC |
|------|---------|---------|
| Atom 分离度 | `MMA_Atom` + `TiledMMA` 两层 | `MmadAtom` 单层（参数内聚） |
| Fragment 管理 | `make_fragment_C/A/B()` 显式创建 | 不暴露 fragment 概念 |
| 线程布局 | `ThrID`, `ALayout`, `BLayout`, `CLayout` 由 MMA_Traits 指定 | 不暴露；由 Cube Unit 硬件管理 |
| Shape 抽象 | `Shape_MNK` 编译期静态形状 | `MmadParams{m,n,k}` 运行时值 |
| K 方向累加 | 通过 `gemm()` 算法覆盖 | 手动循环 + `cmatrixInitVal` 控制 |
| Bias 处理 | Epilogue 融合，或独立操作 | 内建于 `Mmad()` 的 `bias` 参数 |

### 5.2 数据类型组合对比

| CUTLASS MMA (通过 MMA_Traits 特化) | AscendC Mmad |
|---|---|
| FP64→FP64, FP32→FP32, TF32→FP32 | float→float | 
| FP16→FP16/FP32, BF16→BF16/FP32 | half→float, bfloat16→float |
| INT8→INT32, INT4→INT32 | int8_t→int32_t |
| INT1→INT32 | N/A |
| FP8 e4m3→FP16/FP32, e5m2→FP16/FP32 | fp8_e4m3fn_t→float, fp8_e5m2_t→float |
| Mixed FP8 (e4m3×e5m2) | 支持 mixed fp8 |
| NVFP4, MXFP4, MXFP6, MXFP8 | fp4x2_e2m1_t, fp4x2_e1m2_t (MX 模式) |
| hifloat8→HF32 | hifloat8_t→float |

### 5.3 Parallelized Reductions 差异

| 模式 | CUTLASS | AscendC |
|------|---------|---------|
| Split-K | `partitionedK` GEMM + `batched reduction` kernel 双 kernel | 手动实现 |
| Sliced-K | `SlicedK` 模式，warp 级并行 K | 手动实现 |
| Stream-K | `sm90_tile_scheduler_stream_k.hpp` 内置 | N/A |

---

## 6. Pipeline 系统精确对比

### 6.1 设计架构

**CUTLASS** (`include/cutlass/pipeline/sm90_pipeline.hpp:271`):
```cpp
template <int Stages>
struct PipelineTmaAsync {
    struct SharedStorage { FullBarrier full_[Stages]; EmptyBarrier empty_[Stages]; };
    enum class ThreadCategory { NonParticipant, Producer, Consumer, ProducerConsumer };
    
    // Producer API:
    producer_try_acquire(state [, skip_wait]) → ArrivalToken
    producer_acquire(state [, token])
    producer_commit(state, bytes)
    producer_expect_transaction(state, bytes)
    producer_tail(state)
    
    // Consumer API:
    consumer_try_wait(state [, skip_wait]) → ConsumerToken
    consumer_wait(state [, token])
    consumer_release(state)
};

// PipelineState<> 管理阶段索引和 phase
template <int Stages>
struct PipelineState { index(), phase(), count(), advance(), ... };
```

**AscendC**:
```cpp
// 无 Pipeline 高级抽象
// 只有:
// PipeBarrier<PIPE_MTE2>() — 等待 GM→UB 完成
// PipeBarrier<PIPE_MTE3>() — 等待 UB→GM 完成
// PipeBarrier<PIPE_V>()    — Vector 管道同步
// PipeBarrier<PIPE_M>() — Cube/矩阵管道同步
```

**核心差异**: CUTLASS 有完整的 **生产者-消费者 Pipeline 抽象**，包括:
- `PipelineState` 阶段管理
- `producer_try_acquire/commit`, `consumer_try_wait/release`
- Barrier 数组 + phase 旋转
- AscendC 只有底层 `PipeBarrier`

### 6.2 Pipeline Utilities

| 概念 | CUTLASS | AscendC |
|------|---------|---------|
| Pipeline 阶段数 | `StageCount<N>` / `StageCountAuto` | 手动管理 |
| Pipeline 角色 | `ThreadCategory` 枚举 | N/A |
| Ordered Sequence Barrier | `cutlass::OrderedSeqBarrier` | N/A |
| Async Pipeline | `PipelineTmaAsync` (SM90) / `PipelineUmmaAsync` (SM100) | N/A |
| Pipeline 复用预留 | `StageCountAutoCarveoutEpi<>` | N/A |

---

## 7. Epilogue 系统精确对比

### 7.1 设计架构

**CUTLASS**:
```
CollectiveEpilogue<DispatchPolicy, ...>
  ├─ load:    TMA Load C → Shared Memory → Registers
  ├─ compute: FusionCallbacks visitor 
  └─ store:   Registers → Shared Memory → TMA Store D
```

- **Visitor 模式**: `FusionCallbacks<Policy, Operation, ...>` 提供 load/compute/store 分离
- **线性组合**: `ScaledAcc`, `LinearCombination<ElementD, ElementCompute, ...>`
- **融合操作**: activation (ReLU, GELU, Sigmoid...), bias, scale, block-scale

**AscendC**:
- **无 Epilogue 抽象**: 所有后处理在 Mmad 后手动编写
- 向量运算由 Vector Unit 执行

### 7.2 融合操作对比

| 融合操作 | CUTLASS | AscendC |
|---------|---------|---------|
| Bias add | `FusionOperation` 内置 | `Mmad(bias=...)` 内建于 Mmad 调用 |
| Scale (αA·B) | `ElementScalar` 参数化 | 手动 post-Mmad 操作 |
| Linear Combination (αA·B + βC) | `LinearCombination` | 手动: `Mmad + Mul(mul) + Add(c)` (Vector) |
| ReLU/GELU/Sigmoid | `IsEltActSupported` visitor | Vector 指令手动调用 |
| Per-row/per-col scale | `IsPerRowScaleSupported` | 手动 Vector 操作 |
| Aux output | `IsAuxOutSupported` | 手动 Vector 操作 |
| Block scale (NVFP4, MX) | `IsBlockScaleSupported` | 通过 Fixpipe + Scale buffer 支持 MX |

### 7.3 Epilogue Dispatch Policies

CUTLASS 有两类 Epilogue:
1. **SM90+ TMA**: `TmaWarpSpecialized`, `TmaWarpSpecializedCooperative`, `TmaWarpSpecializedPingpong`
2. **SM100+ Direct Store**: `NoSmemWarpSpecialized1Sm/2Sm`

AscendC 没有对应的 Epilogue 策略系统。

---

## 8. GEMM Kernel 架构对比

### 8.1 CUTLASS 3.x Collective 架构

```cpp
GemmUniversal kernel
  ├─ CollectiveMma<MainloopPolicy, ...>     // Mainloop
  │   ├─ GmemTiledCopyA/B  → Shared Memory
  │   ├─ SmemCopyAtomA/B   → Registers
  │   └─ TiledMma          → Tensor Core MMA
  │
  ├─ CollectiveEpilogue<EpiloguePolicy, ...> // Epilogue
  │   └─ FusionCallbacks   → load+compute+store
  │
  └─ TileScheduler         // Persistent/Stream-K
```

**Builder 链**:
```
User: ArchTag, OpClass, TileShape, ClusterShape, StageCount, KernelSchedule, EpilogueSchedule
  |
CollectiveBuilder → 选择 CollectiveMma 特化
  |
CollectiveBuilder → 选择 CollectiveEpilogue 特化
  |
GemmUniversal → 组合 Mainloop + Epilogue + Scheduler
```

### 8.2 AscendC 对应架构

AscendC **没有 Kernel 级别的 Builder 抽象**。用户手动编写:
```cpp
// 伪代码:
for (int k_step = 0; k_step < K_steps; ++k_step) {
    CopyGM2L1(a_l1, a_gm[k_step]);
    CopyGM2L1(b_l1, b_gm[k_step]);
    PipeBarrier<PIPE_MTE2>();
    
    CopyL12L0A(a_l0, a_l1);
    CopyL12L0B(b_l0, b_l1);
    
    Mmad(c_l0, a_l0, b_l0);
}
// 后处理
CopyL0C2UB(c_ub, c_l0);
// Vector 操作
CopyUB2GM(c_gm, c_ub);
```

### 8.3 CUTLASS 有而 AscendC 缺少的关键抽象

| 抽象 | CUTLASS | 描述 |
|------|---------|------|
| **CollectiveMma** | `collective/collective_mma_decl.hpp` | Mainloop 的完整封装 |
| **CollectiveEpilogue** | `collective/collective_epilogue.hpp` | Epilogue 的完整封装 |
| **CollectiveBuilder** | `collective/collective_builder_decl.hpp` | 自动 Builder |
| **TileScheduler** | `kernel/sm90_tile_scheduler.hpp` | 持久化 kernel 调度 |
| **Warp Specialization** | `sm90_mma_tma_gmma_ss_warpspecialized.hpp` | 生产者/消费者 warp 分离 |
| **KernelSchedule tags** | `dispatch_policy.hpp` (40+ tags) | Kernel 调度策略标签 |
| **Cluster Launch Control** | `blackwell_cluster_launch_control.html` | SM100 Thread Block Cluster |

---

## 9. Swizzle / Bank Conflict 对比

| 概念 | CUTLASS | AscendC |
|------|---------|---------|
| Shared Memory Swizzle | `Swizzle<B,M,S>` + `SwizzleLayout` | 隐式（LayoutPattern 决定内存排布） |
| Bank Conflict 避免 | `Swizzle` 显式控制 + `max_common_layout`/`max_common_vector` 分析 | NZ/ZN Fractal 布局天然避免 Bank 冲突 |
| Register 排布 | `copy_sm*.hpp` 的 `BitLayoutSrc/Dst` 描述线程到寄存器的映射 | 隐式，由 Cube Unit 硬件管理 |

---

## 10. API 调用流程对比 (GEMM 端到端)

### CUTLASS (SM90 TMA, CUTLASS 3.x)
```cpp
// 1. 定义 Layout
auto layout_A = make_layout(make_shape(M, K), LayoutRight{});
auto layout_B = make_layout(make_shape(N, K), LayoutRight{});

// 2. 创建 Tensor
auto tensor_A = make_tensor(gmem_ptr_a, layout_A);
auto tensor_B = make_tensor(gmem_ptr_b, layout_B);

// 3. 定义 MMA+TiledMMA
using TiledMma = decltype(make_tiled_mma(
    MMA_Atom<SM90_64x64x16_F32F16F16F32_TN>{},
    Layout<Shape<_2,_2,_1>>{}, // thr_m, thr_n, thr_k
    Tile<_64,_64,_16>{}));

// 4. 定义 TiledCopy
using GmemTiledCopyA = decltype(make_tiled_copy_A(
    Copy_Atom<SM90_TMA_LOAD, float>{}, TiledMma{}));

// 5. 定义 Pipeline
cutlass::PipelineTmaAsync<Stages> pipeline(shared_storage, params);

// 6. GEMM 主循环: pipeline producer_acquire → TMA load → producer_commit
//                 pipeline consumer_wait → SmemCopy → mma.call()
// 7. Epilogue: TMA store + fusion
```

### AscendC (Tensor API)
```cpp
// 1. 创建指针和布局
auto gmPtrA = MakeMemPtr<Location::GM, half>(gmAddrA);
auto gmPtrB = MakeMemPtr<Location::GM, half>(gmAddrB);
auto gmPtrC = MakeMemPtr<Location::GM, float>(gmAddrC);

auto layoutA = MakeFrameLayout<NZLayoutPtn, half>(mTile, kTile);
auto layoutB = MakeFrameLayout<ZNLayoutPtn, half>(kTile, nTile);
auto layoutC = MakeFrameLayout<NZLayoutPtn, float>(mTile, nTile);

// 2. 创建 GlobalTensor
auto tensorA = MakeTensor(gmPtrA, layoutA);
auto tensorB = MakeTensor(gmPtrB, layoutB);
auto tensorC = MakeTensor(gmPtrC, layoutC);

// 3. 中间 Buffer
auto a_l1 = MakeTensor(MakeMemPtr(l1BufA), MakeFrameLayout<NZLayoutPtn, half>(mTile, kTile));
auto b_l1 = MakeTensor(MakeMemPtr(l1BufB), MakeFrameLayout<ZNLayoutPtn, half>(kTile, nTile));

// 4. 创建 CopyAtom 和 MmadAtom
auto copyGM2L1 = MakeCopy(CopyGM2L1{});
auto copyL12L0A = MakeCopy(CopyL12L0A{});
auto copyL12L0B = MakeCopy(CopyL12L0B{});
auto mmadAtom = MakeMmad(MmadOperation{}).with(MmadParams{mTile, nTile, kTile, 0, true});

// 5. GEMM 主循环
for (int k_step = 0; k_step < k_steps; ++k_step) {
    Copy(copyGM2L1, a_l1, tensorA);       // GM→L1
    Copy(copyGM2L1, b_l1, tensorB);       // GM→L1
    PipeBarrier<PIPE_MTE2>();
    
    auto a_l0a = MakeTensor(...); auto b_l0b = MakeTensor(...);
    Copy(copyL12L0A, a_l0a, a_l1);        // L1→L0A
    Copy(copyL12L0B, b_l0b, b_l1);        // L1→L0B
    
    auto c_l0c = MakeTensor(...);
    Mmad(mmadAtom, c_l0c, a_l0a, b_l0b);  // Cube MMA
}

// 6. 后处理（手动）
// CopyL0C2UB + Vector ops + CopyUB2GM
```

---

## 11. AscendC 接口编写 TODO（需补齐的 CUTLASS 概念）

基于以上精确对比，以下 CUTLASS 概念在 AscendC 中缺少对应：

| # | 缺失概念 | CUTLASS 对应 | 建议 |
|---|---------|-------------|------|
| 1 | **TiledCopy 线程分块抽象** | `TiledCopy` / `ThrCopy` | 考虑加 `TiledCopyAtom` 包装 CopyAtom |
| 2 | **TiledMMA 线程分块抽象** | `TiledMMA` / `ThrMMA` | 考虑加 `TiledMmadAtom` 包装 MmadAtom |
| 3 | **Layout 代数操作** | `composition`, `coalesce`, `filter`, `flatten` | `MakeCoordLayout`/`MakeSliceLayout` 部分覆盖，可增强 |
| 4 | **Fragment 管理** | `make_fragment_C/A/B`, `partition_fragment_C` | Mmad 输入/输出由用户手动管理 buffer |
| 5 | **Pipeline 高级抽象** | `PipelineTmaAsync`, `PipelineState` | 考虑加入 `Pipeline<Stages>` + `producer/consumer` API |
| 6 | **Epilogue Builder** | `CollectiveEpilogue` + `FusionCallbacks` | 考虑加入 `EpilogueBuilder` 链式 API |
| 7 | **Kernel Builder 自动选择** | `CollectiveBuilder` | 考虑加入 `KernelBuilder<Arch>` |
| 8 | **Tile Scheduler** | `Persistent` / `Stream-K` / `Cooperative` | 暂不需要，后续考虑 |
| 9 | **K 方向累加管理** | `gemm()` 算法自动处理 | 目前 `cmatrixInitVal` 手动控制，可加入 `gemm()` 包装 |
| 10 | **Copy 原子组合** | `make_tiled_copy_A/B/C()` 自动匹配 MMA | 考虑加入 `MakeCopyForMmad()` 自动匹配 |
