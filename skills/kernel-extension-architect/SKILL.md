---
name: kernel-extension-architect
description: |
  为 asc-devkit/impl/tensor_api 接口编写提供精确的 CUTLASS ↔ AscendC 代码级对照。

  触发关键词：迁移, porting, 跨平台, 对比, compare, mapping, 映射, 扩展, extend, 差异, difference, 接口设计, API design, 写接口, Tensor Core vs Cube Unit, CUDA to Ascend, Ascend to CUDA

  职责边界：
  - ✅ 精确 API 级差异分析（类名、模板参数、方法签名、文件路径、行号）
  - ✅ 指出 AscendC 缺少的 CUTLASS 概念
  - ✅ 两边接口设计模式的优劣和可借鉴之处
  - ❌ 禁止：泛化的迁移评估
  - ❌ 禁止：单平台源码深度分析（→ cutlass-expert / tensor-expert）
---

# kernel-extension-architect

## API 速查目录（保证被加载的核心知识）

- [Copy API 精确对照](#1-copy-api-精确对照)
- [MMA/Mmad API 精确对照](#2-mmammad-api-精确对照)
- [Layout API 对照](#3-layout-api-对照)
- [Tensor API 对照](#4-tensor-api-对照)
- [Pipeline/Epilogue 对照](#5-pipeline--epilogue-对照)
- [AscendC 接口 TODO](#6-ascendc-接口-todo)

---

## 1. Copy API 精确对照

### 1.1 CUTLASS Copy 架构（`include/cute/atom/copy_atom.hpp`）

```
Copy_Atom<Copy_Traits<CopyOp, Args...>, CopyInternalType>    (:48)
  → TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN>       (:188)
    → ThrCopy (每线程切片, :358)
```

**Copy_Traits 概念**（`atom/copy_traits.hpp:40-58`）:
```cpp
// 每个 Copy_Traits 特化必须定义:
using ThrID     = ...;  // (thread_idx) -> 逻辑线程 ID
using SrcLayout = ...;  // (src-thr, src-val) -> bit offset
using DstLayout = ...;  // (dst-thr, dst-val) -> bit offset
using RefLayout = ...;  // (ref-thr, ref-val) -> bit offset
```

**TiledCopy 关键方法**（`:221-352`）:
- `tidfrg_S(stensor)` → `((ThrV,...), (FrgV, RestM, RestN))`  线程分区 Src
- `tidfrg_D(dtensor)` → 线程分区 Dst
- `get_slice(thr_idx)` → `ThrCopy`  每线程切片
- `retile(tensor)` → 子分块

**工厂函数**:
- `make_tiled_copy_A(copy_atom, mma)` (`:424`)  匹配 MMA A-tensor 布局
- `make_tiled_copy_B(copy_atom, mma)` (`:433`)  匹配 MMA B-tensor 布局
- `make_tiled_copy_C(copy_atom, mma)` (`:442`)  匹配 MMA C-tensor 布局

### 1.2 AscendC Copy 架构（`impl/tensor_api/atom/copy_atom_impl.h`）

```cpp
// 一体化: CopyAtom<CopyTraits<Op, Traits, OpWith, TraitsWith>>  (:50-53)
// 无 TiledCopy 概念。分块由 CopyTraits 内置控制。

template <typename... Args>
struct CopyAtom<CopyTraits<Args...>> : CopyTraits<Args...> {
    using TraitType = ...;
    static constexpr const TraitType defaultTrait = ...;
    template <const TraitType& traits, typename... Params>
    void Call(const Params&...) const;  // 直接执行
    template <typename... TraitsArgs>
    auto with(TraitsArgs&&... args) const;  // fluent 修改 trait
};
```

**Copy() / MakeCopy() API** (`include/tensor_api/algorithm/copy.h:38-66`):
```cpp
// 调用
template <typename AtomType, typename DstTensor, typename SrcTensor>
void Copy(const CopyAtom<AtomType>& atom, const DstTensor& dst, const SrcTensor& src);

// 构造
template <typename CopyOperationType>
constexpr auto MakeCopy(const CopyOperationType& op);
// → CopyAtom<CopyTraits<CopyOperationType>>{}
```

### 1.3 Copy 操作精确映射表

| CUTLASS Copy 操作 | 定义位置 | AscendC CopyAtom | 定义位置 |
|---|---|---|---|
| `SM80_CP_ASYNC_CACHEALWAYS` | `arch/copy_sm80.hpp` | **CopyGM2UB** (Vector) | `atom/vector/copy_gm2ub.h:32` |
| `SM90_TMA_LOAD` | `arch/copy_sm90_tma.hpp` | **CopyGM2L1** (Cube) | `atom/cube/copy_gm2l1.h:32` |
| `SM90_BULK_COPY_G2S` (LDSM) | SM90 copy | **CopyL12L0A** (Cube) | `atom/cube/copy_l12l0a.h:32` |
| `SM90_BULK_COPY_G2S` (LDSM) | SM90 copy | **CopyL12L0B** (Cube) | `atom/cube/copy_l12l0b.h:33` |
| `SM90_BULK_COPY_S2G` (STSM) | SM90 copy | **CopyUB2GM** (Vector) | `atom/vector/copy_ub2gm.h:33` |
| `SM90_TMA_STORE` | `arch/copy_sm90_tma.hpp` | **CopyL0C2GM** (Cube Fixpipe) | `atom/cube/copy_l0c2gm.h:46` |
| N/A | - | **CopyL12UB** (Cube) | `atom/cube/copy_l12ub.h:33` |
| N/A | - | **CopyL12BT** (Cube) | `atom/cube/copy_l12bt.h:32` |
| N/A | - | **CopyL12FB** (Cube) | `atom/cube/copy_l12fb.h:33` |
| N/A | - | **CopyL0C2UB** (Cube Fixpipe) | `atom/cube/copy_l0c2ub.h:46` |
| N/A | - | **CopyUB2L1** (Vector) | `atom/vector/copy_ub2l1.h:33` |
| N/A | - | **CopyL12L0ScaleA** (Cube MX) | `atom/cube/copy_l12l0scalea.h:33` |
| N/A | - | **CopyL12L0ScaleB** (Cube MX) | `atom/cube/copy_l12l0scaleb.h:33` |

**AscendC CopyMode** (`constant_impl.h:86-90`):
- `CopyMode::NORMAL` — 直接搬运
- `CopyMode::TRANS` — 搬运转置 (NZ↔ZN)
- `CopyMode::TRANS_B8B4` — 搬运转置 + b8b4 打包
CUTLASS 无此概念，Layout 代数直接处理数据重排。

### 1.4 Copy 系统核心差异

| 差异点 | CUTLASS | AscendC |
|--------|---------|---------|
| 分块抽象 | TiledCopy + ThrCopy 两层 | 无分块概念 |
| 线程-数据映射 | `ThrID → SrcLayout/DstLayout` 显式 | 隐式，CopyTraits 内置 |
| 匹配 MMA | `make_tiled_copy_A/B/C()` 自动 | 无，用户手动对齐 |
| 子分块 | `retile()` 支持 | 无 |

---

## 2. MMA/Mmad API 精确对照

### 2.1 CUTLASS MMA 架构（`include/cute/atom/mma_atom.hpp`）

```
MMA_Atom<MMA_Traits<Op, Args...>>                   (:49)
  → TiledMMA<MMA_Atom, AtomLayoutMNK, PermutationMNK> (:211)
    → ThrMMA (每线程切片, :460)
```

**MMA_Traits 概念** (`atom/mma_traits.hpp:41-61`):
```cpp
using ValTypeD = ...;   // D 值类型
using ValTypeA = ...;   // A 值类型
using ValTypeB = ...;   // B 值类型
using ValTypeC = ...;   // C 值类型
using Shape_MNK = ...;  // M×N×K 指令形状
using ThrID = ...;      // (tid) -> 逻辑线程 ID
using ALayout = ...;    // (tid, vid) -> flat MK-coord
using BLayout = ...;    // (tid, vid) -> flat NK-coord
using CLayout = ...;    // (tid, vid) -> flat MN-coord
```

**MMA_Atom 方法** (`:78-174`):
- `with(args...)` → 链式修改
- `call(D, A, B, C)` → `D = A*B + C`
- `call(A, B, C)` → `C = A*B + C`
- `make_fragment_C/A/B(tensor)` → 分配 Fragment

**TiledMMA 模板参数** (`:211`):
- `MMA_Atom_` — 基础 MMA atom
- `AtomLayoutMNK` — `(ThrM, ThrN, ThrK)` 线程分块
- `PermutationMNK` — MNK 排列（如 `Tile<_64,_64,_16>{}`）

### 2.2 AscendC Mmad 架构（`impl/tensor_api/atom/mmad_atom_impl.h`）

```cpp
// MmadAtom<MmadTraits<MmadOperation, ...>> (:50+)
// 无 TiledMmad 概念。参数通过 MmadParams + MmadTrait 配置。

struct MmadTrait {                   // utils/utils.h:34-52
    int32_t fmOffset = 0;            // feature map offset
    bool kDirectionAlign = false;     // K 方向对齐
    bool cmatrixSource = false;      // C 矩阵来源 (BT Buffer)
    bool disableGemv = true;         // 禁用 GEMV
    MmadType mmadType = NORMAL;      // NORMAL(0) 或 MX(1)
};

struct MmadParams {                  // utils/utils.h:54-65
    uint16_t m = 0;                  // 左矩阵高度
    uint16_t n = 0;                  // 右矩阵宽度
    uint16_t k = 0;                  // 内积维度
    uint8_t unitFlag = 0;            // 细粒度并行控制 (0/2/3)
    bool cmatrixInitVal = false;     // 是否初始化 C 为 0
};
```

**Mmad() API** (`include/tensor_api/algorithm/mmad.h:39-56`):
```cpp
// 无 bias: C = A * B
template <typename AtomType, typename Dst, typename Fm, typename Filter>
void Mmad(const MmadAtom<AtomType>&, const Dst& dst, const Fm& fm, const Filter& filter);

// 有 bias: C = A * B + Bias  (Bias 位于 L0C 或 BIAS)
template <typename AtomType, typename Dst, typename Fm, typename Filter, typename Bias>
void Mmad(const MmadAtom<AtomType>&, const Dst& dst, const Fm& fm, const Filter& filter, const Bias& bias);

// 构造
template <typename OpType>
constexpr auto MakeMmad(const OpType& op);  // → MmadAtom<MmadTraits<OpType>>{}

template <typename OpType, typename TraitType>
constexpr auto MakeMmad(const OpType& op, const TraitType& trait);
```

**矩阵布局约束** (`arch/cube/mmad/mmad.h:41-97`):
| 矩阵 | 位置 | 格式 | 地址对齐 |
|------|------|------|---------|
| dst (C) | L0C | NZ | 64 Byte |
| fm (A) | L0A | NZ | 512 Byte |
| filter (B) | L0B | ZN | 512 Byte |
| bias | L0C / BIAS | ND | - |

### 2.3 MMA/Mmad 核心差异

| 维度 | CUTLASS | AscendC |
|------|---------|---------|
| 线程分块 | TiledMMA (显式 ThrM,N,K) | 无，Cube Unit 硬件管理 |
| Fragment | `make_fragment_C/A/B()` | 无，用户手动管理 L0 buffer |
| Shape 参数 | 编译期 `Shape_MNK` | 运行时 `MmadParams{m,n,k}` |
| K 累加 | `gemm()` 算法自动 | 手动循环 + `cmatrixInitVal` |
| Bias | Epilogue 融合或独立 | `Mmad()` 内建 `bias` 参数 |
| 排列 | `PermutationMNK` | 无 |
| 数据类型 | FP64→FP64, TF32→FP32, INT4→INT32, FP8, NVFP4 | `int8_t→int32_t, half→float, bfloat16→float, fp8→float, fp4x2→float` |

### 2.4 数据类型支持对照（Mmad 特有）

| 左矩阵A | 右矩阵B | 结果C | AscendC | CUTLASS |
|---------|---------|-------|---------|---------|
| int8_t | int8_t | int32_t | ✅ | ✅ |
| half | half | float | ✅ | ✅ |
| float | float | float | ✅ | ✅ |
| bfloat16_t | bfloat16_t | float | ✅ | ✅ |
| fp8_e4m3fn_t | fp8_e4m3fn_t | float | ✅ | ✅ |
| fp8_e5m2_t | fp8_e4m3fn_t | float | ✅ mixed | ✅ mixed |
| fp8_e4m3fn_t | fp8_e5m2_t | float | ✅ mixed | ✅ mixed |
| hifloat8_t | hifloat8_t | float | ✅ | N/A |
| **fp4x2_e2m1_t** | **fp4x2_e2m1_t** | float | ✅ (MX mode) | N/A |
| int4_t | int4_t | int32_t | N/A | ✅ |
| int1_t | int1_t | int32_t | N/A | ✅ |
| tf32 | tf32 | fp32 | N/A | ✅ |
| fp64 | fp64 | fp64 | N/A | ✅ |

---

## 3. Layout API 对照

### 3.1 核心类型

**CUTLASS** (`layout.hpp:48-59, 98`):
```cpp
template <class... S>  using Shape  = cute::tuple<S...>;
template <class... S>  using Stride = cute::tuple<S...>;
template <class... C>  using Coord  = cute::tuple<C...>;

template <class Shape, class Stride = LayoutLeft::Apply<Shape>>
struct Layout { ... };

// Layout 构造: 默认为列优先紧凑 (LayoutLeft)
make_layout(shape)              // → Layout<Shape, LayoutLeft::Apply<Shape>>
make_layout(shape, stride)      // → Layout<Shape, Stride>
make_layout(shape, LayoutRight{})  // 行优先紧凑
```

**AscendC** (`layout_definition.h:36-49`):
```cpp
template <typename... S> using Shape  = Std::tuple<S...>;
template <typename... S> using Stride = Std::tuple<S...>;
template <typename... C> using Coord  = Std::tuple<C...>;

template <typename T, typename U, typename Info = Std::ignore_t>
struct Layout : Std::tuple<T, U> { ... };
// Info = tuple<LayoutPattern, TraitType>  提供额外的布局模式信息

// Layout 构造:
MakeLayout(shape)              // 自动推导紧凑 stride
MakeLayout(shape, stride)      // 指定 stride
MakeFrameLayout<NDLayoutPtn>(m, n)           // ND 布局（行优先）
MakeFrameLayout<DNLayoutPtn>(m, n)           // DN 布局（列优先）
MakeFrameLayout<NZLayoutPtn, half>(m, k)     // NZ Fractal 布局
MakeFrameLayout<ZNLayoutPtn, half>(k, n)     // ZN Fractal 布局
```

### 3.2 AscendC 独有的 12 种 LayoutPattern（`layout_pattern.h:30-41`）

| Pattern | 分形形状 | 说明 |
|---------|---------|------|
| ND | [row, col] | 行优先紧凑 |
| DN | [row, col] | 列优先紧凑 |
| NZ | [[16, row/16], [C0, col/C0]] | Fractal NZ (左矩阵A 格式) |
| ZN | [[C0, row/C0], [16, col/16]] | Fractal ZN (右矩阵B 格式) |
| ZZ | [[16, row/16], [C0, col/C0]] | Fractal ZZ |
| NN | [[C0, row/C0], [16, col/16]] | Fractal NN |
| NDExt | [[1, row], [1, col]] | ND 扩展 |
| DNExt | [[1, row], [1, col]] | DN 扩展 |
| ScaleAND | [[1, row], [1, col]] | MX ScaleA ND |
| ScaleADN | [[1, row], [C0, col/C0]] | MX ScaleA DN |
| ScaleBND | [[C0, row/C0], [1, col]] | MX ScaleB ND |
| ScaleBDN | [[1, row], [1, col]] | MX ScaleB DN |

### 3.3 CUTLASS 有而 AscendC 没有的 Layout 操作

| 操作 | CUTLASS 文件:行 | 说明 |
|------|----------------|------|
| `composition(a, b)` | `layout.hpp:1136` | Layout 复合 |
| `coalesce(layout)` | `layout.hpp:868` | 合并可合并模式 |
| `filter(layout)` | `layout.hpp:937` | 移除 stride-0/size-1 模式 |
| `flatten(layout)` | `layout.hpp:532` | 展平层次化布局 |
| `complement(layout)` | `layout.hpp:1241` | 补 Layout |
| `right_inverse/left_inverse` | `layout.hpp:1265/1325` | 左右逆 |
| `max_common_layout(a,b)` | `layout.hpp:1384` | 最大公共连续区域 |
| `domain_offset(coord, layout)` | `layout.hpp:719` | 坐标→指针偏移 |

**AscendC 已有替代**: `Crd2Idx` (坐标→索引) 已覆盖 `domain_offset` 功能。

### 3.4 Layout 查询对照

| 操作 | CUTLASS | AscendC |
|------|---------|---------|
| Shape 查询 | `layout.shape<Is...>()` | `layout.Shape<Is...>()` |
| Stride 查询 | `layout.stride<Is...>()` | `layout.Stride<Is...>()` |
| 维数 | `Layout::rank` (成员常量) | `Layout::rank` / `Rank(layout)` |
| 逻辑大小 | `size(shape)` | `Size(layout)` |
| Cosize | `cosize(layout)` | `Cosize(layout)` |
| 子维度 | `get<I>(tuple)` | `Get<I...>(layout)` |
| 选择维度 | `select<Is...>(layout)` | `Select<I...>(layout)` |
| 含对齐容量 | N/A | `Capacity(layout)` |
| 深度 | `depth(shape)` | `NestingDepthV<Shape>` |

---

## 4. Tensor API 对照

### 4.1 核心类型

**CUTLASS** (`tensor_impl.hpp:136`):
```cpp
template <class Engine, class Layout>
struct Tensor { Engine engine_; Layout layout_; };

// Engine 类型: ArrayEngine<T,N> (owning), ViewEngine<Iterator> (non-owning)
// 不区分 Global/Local。统一使用 make_tensor(ptr, layout)。
```

**AscendC** (`tensor_impl.h:51-285`):
```cpp
// 三层派生:
BaseTensor<EngineType, LayoutType>           // (:51)  基础抽象
  → GlobalTensor<Attr>                       // (:259) GM 位置，加 SetL2CacheHint()
  → LocalTensor<Attr>                        // (:270) 非 GM 位置

// 构造: 自动推导 GlobalTensor 或 LocalTensor
MakeTensor(ptr, layout)          // 返回 GlobalTensor 或 LocalTensor
MakeTensor(ptr, shape, stride)   // 同上，隐式 MakeLayout
```

### 4.2 内存位置系统（AscendC 独有）

| Location | 地址限定符 | 对应 CUTLASS |
|----------|-----------|-------------|
| `Location::GM` | `__gm__` | Global Memory |
| `Location::UB` | `__ubuf__` | Shared Memory |
| `Location::L1` | `__cbuf__` | L1 Cache |
| `Location::L0A` | `__ca__` | N/A |
| `Location::L0B` | `__cb__` | N/A |
| `Location::L0C` | `__cc__` | Register (Accumulator) |
| `Location::BIAS` | `__biasbuf__` | N/A |
| `Location::FIXBUF` | `__fbuf__` | N/A |

CUTLASS 只有 GMEM/SMEM/RF 三级；AscendC 有 8+ 种精确 Location。

### 4.3 CacheMode（AscendC 独有，`utils/utils.h:25-30`）

```cpp
enum class CacheMode : uint8_t {
    CACHE_MODE_NORMAL = 0,   // 正常 L2 缓存
    CACHE_MODE_DISABLE = 4,  // 禁用 L2 缓存
    CACHE_MODE_LAST,         // 最后访问（驱逐提示）
    CACHE_MODE_PERSISTENT    // 保留在 L2
};
// 通过 GlobalTensor::SetL2CacheHint(mode) 设置
// CUTLASS 无此概念，由 cudaMalloc 分配属性控制
```

---

## 5. Pipeline & Epilogue 对照

### 5.1 Pipeline

| 概念 | CUTLASS (`pipeline/sm90_pipeline.hpp`) | AscendC |
|------|-------|---------|
| Pipeline 类 | `PipelineTmaAsync<Stages>` (:271) | **无** |
| 阶段管理 | `PipelineState<Stages>` (index+phase) (:171) | **无** |
| 生产者 | `producer_try_acquire/commit` (:420/435) | `PipeBarrier<PIPE_MTE2>()` |
| 消费者 | `consumer_try_wait/release` (:470/490) | `PipeBarrier<PIPE_M>()` |
| 线程角色 | `ThreadCategory` 枚举 (:285) | **无** |
| Barrier | `FullBarrier` / `EmptyBarrier` 数组 | 底层 barrier 原语 |
| 预交易 | `producer_expect_transaction(bytes)` (:462) | **无** |

### 5.2 Epilogue

| 概念 | CUTLASS | AscendC |
|------|---------|---------|
| Epilogue 类 | `CollectiveEpilogue<Policy, ...>` (`collective_epilogue.hpp:45`) | **无** |
| Fusion 框架 | `FusionCallbacks<Policy, Op, ...>` visitor 模式 | **无** |
| LinearCombination | `ScaledAcc<D,Accum,Scalar>`, `LinearCombination<D,Accum,Src,Scalar>` | 手动 post-Mmad Vector 操作 |
| 激活融合 | `IsEltActSupported` visitor → ReLU/GELU/Sigmoid/... | 手动 Vector 指令 |
| C 矩阵加载 | TMA Load C → SMEM → RF (TiledCopy) | 手动 Copy |
| D 矩阵写出 | RF → SMEM → TMA Store D (TiledCopy) | 手动 Copy |
| Block Scale | `IsBlockScaleSupported` | MX 通过 Fixpipe + Scale buffer |

---

## 6. AscendC 接口 TODO

基于精确对比，`impl/tensor_api` 应优先考虑的接口概念：

### P0 — 必须（直接提升接口质量）

| # | 概念 | CUTLASS 对应 | 说明 |
|---|------|-------------|------|
| 1 | **TiledCopy** | `Copy_Atom→TiledCopy→ThrCopy` | 线程分块抽象；`make_tiled_copy_A/B/C()` 自动匹配 MMA 布局 |
| 2 | **TiledMmad** | `MMA_Atom→TiledMMA→ThrMMA` | MMA 线程分块；`make_fragment_C/A/B()` Fragment 管理 |
| 3 | **K 累加包装** | `gemm()` 算法 | 封装 K 分块循环 + `cmatrixInitVal` 自动管理 |

### P1 — 重要（显著减少用户代码）

| # | 概念 | CUTLASS 对应 | 说明 |
|---|------|-------------|------|
| 4 | **Pipeline 抽象** | `PipelineTmaAsync<Stages>` | 阶段管理 + producer/consumer try API |
| 5 | **Epilogue Builder** | `CollectiveEpilogue + FusionCallbacks` | 覆盖 LinearCombination, Bias, ReLU/GELU |
| 6 | **CopyAtom 组合工厂** | `make_tiled_copy_A/B/C()` | 自动匹配 MMA 的 CopyAtom |

### P2 — 可选（长期增强）

| # | 概念 | CUTLASS 对应 | 说明 |
|---|------|-------------|------|
| 7 | **GemmKernel Builder** | `CollectiveBuilder + GemmUniversal` | GEMM kernel 自动生成 |
| 8 | **Layout 代数扩展** | `composition`, `coalesce`, `filter`, `flatten` | 补充 Layout 操作 |

---

## 7. 数据流全景对照

```
CUTLASS (SM90 TMA):                     AscendC (Cube + Vector):
─────────────────────                    ────────────────────────
GM (Global Memory)                      GM (__gm__)
  │ TMA_LOAD                              │ CopyGM2L1 (Cube) / CopyGM2UB (Vector)
  ▼                                       ▼
Shared Memory (__shared__)              L1 (__cbuf__) / UB (__ubuf__)
  │ LDSM (cp.async)                        │ CopyL12L0A/B (Cube)
  ▼                                       ▼
Register (RF)                           L0A (__ca__) / L0B (__cb__)
  │ MMA (Tensor Core)                      │ Mmad (Cube Unit)
  ▼                                       ▼
Register (Accum)                        L0C (__cc__)
  │ STSM                                   │ CopyL0C2GM (Cube Fixpipe) / CopyUB2GM (Vector)
  ▼                                       ▼
Shared Memory                            GM (__gm__)
  │ TMA_STORE
  ▼
GM (Global Memory)
```

---

## 输出规范

每次回答必须包含：

```
## CUTLASS 侧
- 类: `namespace::ClassName<T1,T2>` (`file.hpp:line`)
- 模板参数（逐项列出）
- 关键方法（逐项列出签名）

## AscendC 侧
- 类: `AscendC::Te::ClassName<T1,T2>` (`file.h:line`)
- 模板参数（逐项列出）
- 关键方法（逐项列出签名）

## 精确差异（逐维度代码级对比，不泛化）

## 接口编写建议（明确说该加什么/改什么/参考 CUTLASS 的什么）
```

---

## Reference Files

### 接口编写核心指南（新增）

| 文件 | 行数 | 内容 |
|------|------|------|
| `references/template_param_mapping.md` | 新增 | **CUTLASS 全部模板参数 → AscendC 精确映射表** |
| `references/design_patterns.md` | 新增 | **4 种 CUTLASS 核心模式 → AscendC 推荐代码骨架** |
| `references/file_mapping_guide.md` | 新增 | **`impl/tensor_api/` 每个文件应对照哪个 CUTLASS 源码** |
| `references/anti_patterns.md` | 新增 | **7 种 AscendC 不应照抄的 CUTLASS 设计** |
| `references/optimization_guide.md` | 新增 | **逐模块代码级优化方案（7 项，含 CUTLASS 行号对照 + 改写代码 + 路线图）** |

### 精确 API 映射（核心）

| 文件 | 内容 |
|------|------|
| `references/precise_api_mapping.md` | 622 行完整接口级对照（11 章） |
| `references/cutlass_vs_ascendc_api.md` | API 映射详解 |
| `references/hardware_mapping.md` | 硬件架构映射 |
| `references/porting_guide.md` | 移植指南 |
| `references/optimization_comparison.md` | 优化策略对比 |
| `references/attention_case_study.md` | Attention 算子双平台实现 |
| `references/layout_qa.md` | Layout Q&A 快速参考 |

### 跨 Skill 引用（不复制，直接读取对应 Skill 的 references/）

CUTLASS 侧源码级细节 → `../cutlass-expert/references/`:
- `cute_source.md`, `mma_source.md`, `copy_source.md`, `pipeline_source.md`
- `gemm_source.md`, `epilogue_source.md`, `optimization.md`

AscendC 侧源码级细节 → `../tensor-expert/references/`:
- `layout_source.md`, `mmad_source.md`, `copyatom_source.md`
- `te_api_guide.md`, `memory_model.md`, `atom_guide.md`

> **原则**: kernel-extension-architect 不再持有 CUTLASS/AscendC 源码知识的副本。
> 跨平台对比时，通过加载对应 Skill 获取双边的精确信息，本 Skill 只负责对比和接口设计建议。

---

## 接口编写快速索引

### 我要写 Copy/MMA/Pipeline 接口...

| 我要写 | 先看 reference | 关键 CUTLASS 源码 |
|--------|--------------|------------------|
| Copy 三层架构 | `design_patterns.md` 模式1 | `copy_atom.hpp:185-401` |
| MMA 三层架构 + Fragment | `design_patterns.md` 模式1 | `mma_atom.hpp:208-519` |
| Copy↔MMA 自动匹配 | `design_patterns.md` 模式2 | gemm collective `make_tiled_copy_*` |
| Pipeline | `design_patterns.md` 模式3 | `sm90_pipeline.hpp:270-642` |
| Epilogue 后处理 | `design_patterns.md` 模式4 | `epilogue/fusion/sm90_visitor_*.hpp` |
| **完整优化方案 + 路线图** | `optimization_guide.md` | 7 个模块的具体改写代码 + 优先级

### 遇到这个模板参数时...

| CUTLASS 参数 | 查 | 结论 |
|-------------|-----|------|
| `ThrID`, `SrcLayout`, `DstLayout` | `template_param_mapping.md` §3 | AscendC 无等价物 |
| `Shape_MNK` (编译期) | `template_param_mapping.md` §4 | 对应 `MmadParams{m,n,k}` (运行时) |
| `Stages_` | `template_param_mapping.md` §5 | AscendC 无高级抽象 |
| `LayoutLeft`/`LayoutRight` | `template_param_mapping.md` §1 | 对应 `DNLayoutPtn`/`NDLayoutPtn` |

### 打开某个 impl/tensor_api/ 文件时...

查 `file_mapping_guide.md` 的同名章节，获取应参照的 CUTLASS 源码路径。

---

## 反幻觉规则

1. **所有 API 引用必须有文件路径和行号**
2. **不捏造不存在的 API** — 只能引用真实文件中的
3. **不做强制 1:1 映射** — "无对应"比强行对齐好
4. **推荐代码必须是 AscendC 合法语法** — 基于 `__aicore__` 和 `Te` 命名空间

## Version

- v6.0.0: +4 个接口编写导向文件 (design_patterns, template_param_mapping, file_mapping_guide, anti_patterns)，SKILL.md 增加快速索引
- v5.0.0: 嵌入式 API 速查表 — Copy/MMA/Layout/Tensor/Pipeline/Epilogue 精确对照 + TODO
- v4.0.0: 精确 API 级对比，为 asc-devkit 接口编写服务
