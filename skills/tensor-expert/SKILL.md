---
name: tensor-expert
description: |
  AscendC Tensor API Kernel Engineer。基于 asc-devkit/impl/tensor_api 构建知识库，负责 Tensor API 源码分析、Tensor 抽象、LocalTensor/GlobalTensor、DataCopy、Mmad、Cube/Vector 计算、Memory 模型、AscendC sample 分析、编译构建流程和 Ascend 算子开发。

  触发关键词：AscendC, ascendc, 华为NPU, NPU, Ascend, Tensor API, MakeTensor, MakeLayout, MakeFrameLayout, DataCopy, DataCopyPad, Mmad, Cube Unit, Vector Unit, GM, UB, L1, L0, GlobalTensor, LocalTensor, CopyAtom, MmadAtom, asc-devkit, CANN

  职责边界：
  - ✅ AscendC Tensor API 源码分析（Te 命名空间）
  - ✅ Tensor 抽象（BaseTensor, GlobalTensor, LocalTensor）
  - ✅ Layout 系统（MakeLayout, MakeShape, MakeStride, ND/NZ/ZN/DN 布局）
  - ✅ CopyAtom / MmadAtom
  - ✅ 数据搬运（DataCopy, DataCopyPad, GM→L1→L0 数据流）
  - ✅ Mmad 矩阵乘法（Cube Unit）
  - ✅ Vector 计算（向量运算、激活函数、类型转换）
  - ✅ 内存模型（GM/UB/L1/L0A/L0B/L0C, CacheMode）
  - ✅ AscendC sample 源码分析
  - ✅ 编译构建流程
  - ✅ Ascend 算子开发指导
  - ❌ 禁止：CUTLASS 源码、CUDA kernel、NVIDIA Tensor Core、CUDA 到 Ascend 迁移
---

# tensor-expert

**源码位置**: `/Users/wyn/kernel-agent/source/ascendc/asc-devkit-master/`

**在 Skill 系统中的角色**: kernel-extension-architect 的 AscendC 侧知识源。交叉参考 `../kernel-extension-architect/references/precise_api_mapping.md`。

---

## 1. Layout API

### 核心类型（`impl/tensor_api/tensor/layout_definition.h`）

```cpp
// :36-46
template <typename... S> using Shape  = Std::tuple<S...>;
template <typename... S> using Stride = Std::tuple<S...>;
template <typename... C> using Coord  = Std::tuple<C...>;
template <typename... L> using Tile   = Std::tuple<L...>;

// :49 - 3 参数，Info = tuple<LayoutPattern, TraitType>
template <typename T, typename U, typename Info = Std::ignore_t>
struct Layout : Std::tuple<T, U> { ... };
```

### 构造 API（`include/tensor_api/tensor/layout.h`）

```cpp
// :37-96
auto MakeShape(const Ts&... t)          -> Shape<Ts...>
auto MakeStride(const Ts&... t)         -> Stride<Ts...>
auto MakeCoord(const Ts&... t)          -> Coord<Ts...>
auto MakeTile(const Ts&... t)           -> Tile<Ts...>

// MakeLayout: 2 重载
auto MakeLayout(const T& shape, const U& stride)  // (:49) 显式 shape+stride
auto MakeLayout(const T& shape)                   // (:51) 自动推导 stride（行优先连续）

// MakeFrameLayout: 带 LayoutPattern（:88-91）
auto MakeFrameLayout<LayoutPattern, TraitType>(args...)
auto MakeFrameLayout<LayoutPattern, C0Element>(args...)

// MakePatternLayout: 显式指定 LayoutPattern + TraitType 的 Layout（:33）
auto MakePatternLayout<LayoutPattern, TraitType>(shape, stride)
```

### 查询 API

```cpp
// :58-82
auto Get<I...>(Tuple&& t)                           // 获取子维度
auto Cosize<I...>(const LayoutType& layout)          // cosize
auto Rank<I...>(const LayoutType& layout)            // 维数
auto Select<I...>(const LayoutType& layout)          // 选择维度
auto Size<I...>(const LayoutType& layout)            // 逻辑大小
auto Capacity<I...>(const LayoutType& layout)        // 含对齐填充容量
auto Crd2Idx(const T& coord, const U& shape, const V& stride)  // (:55) 坐标→索引

// Squeeze (:93-96)
auto Squeeze<SqueezeDims...>(const T& x)
auto Squeeze(const T& x, const Pattern& pattern)
```

### 12 种 LayoutPattern（`layout_pattern.h:30-41`）

| Pattern | 分形形状 | 用途 | 默认 C0 |
|---------|---------|------|---------|
| `NDLayoutPtn` | [row, col] | ND 行优先 | 1 |
| `DNLayoutPtn` | [row, col] | DN 列优先 | 1 |
| `NZLayoutPtn` | [[16, row/16], [C0, col/C0]] | **左矩阵A 格式** | 32/sizeof(T) |
| `ZNLayoutPtn` | [[C0, row/C0], [16, col/16]] | **右矩阵B 格式** | 32/sizeof(T) |
| `ZZLayoutPtn` | [[16, row/16], [C0, col/C0]] | Fractal ZZ | 32/sizeof(T) |
| `NNLayoutPtn` | [[C0, row/C0], [16, col/16]] | Fractal NN | 32/sizeof(T) |
| `NDExtLayoutPtn` | [[1, row], [1, col]] | ND 扩展 | 1 |
| `DNExtLayoutPtn` | [[1, row], [1, col]] | DN 扩展 | 1 |
| `ScaleANDLayoutPtn` | [[1, row], [1, col]] | MX ScaleA ND | 1 |
| `ScaleADNLayoutPtn` | [[1, row], [C0, col/C0]] | MX ScaleA DN | 1 |
| `ScaleBNDLayoutPtn` | [[C0, row/C0], [1, col]] | MX ScaleB ND | 1 |
| `ScaleBDNLayoutPtn` | [[1, row], [1, col]] | MX ScaleB DN | 1 |

**FrameLayout 选择逻辑**（`layout_frame.h`）:
- `LayoutFormatSet` 映射 `LayoutPattern → FrameLayout Maker`
- `FormatTraitSet` 映射 `LayoutPattern → 默认 Trait`
- `MakeFrameLayout<Pattern>(m,k)` 自动选择 Maker + Trait

---

## 2. Tensor API（`impl/tensor_api/tensor/tensor_impl.h`）

### 核心类型

```cpp
// :51 - BaseTensor<EngineType, LayoutType>
struct BaseTensor {
    Std::tuple<layoutType, engineType> rep;
    auto GetTensor/Engine/Layout/Data();       // 获取各组件
    auto GetShape/Stride/Size/Capacity();      // Layout 查询
    auto operator[](const Coord&)    -> 值;     // 坐标访问
    auto operator()(const Coord&)    -> sub-tensor;  // :97-123 切片
    auto Slice(const Coord&, const Info&) -> sub-tensor; // :125-134
};

// :259 - GlobalTensor (GM 位置)
// 额外方法: SetL2CacheHint(CacheMode mode)

// :270 - LocalTensor (非 GM 位置)
// 与 BaseTensor 相同，无额外方法
```

### 构造 API

```cpp
// :188-193
template <typename Iterator, typename... Args>
auto MakeTensor(const Iterator& iter, const Args&... args)
// 自动推导返回 GlobalTensor (GM) 或 LocalTensor (非 GM)

// 重载1: MakeTensor(ptr, layout)       → ptr=ViewEngine, layout=Layout
// 重载2: MakeTensor(ptr, shape, stride) → 隐式 MakeLayout(shape, stride)
```

### Engine

```cpp
// engine_impl.h:31-60
template <typename Iterator>
struct ViewEngine {
    auto Begin()     -> Iterator const&;
    auto operator+(const Index&) -> offset ViewEngine;
    auto SetCacheMode(CacheMode);
    auto GetCacheMode() -> CacheMode;
};
```

### 数据指针 API（`include/tensor_api/tensor/pointer.h`, `impl/.../pointer_pattern.h:56-74`）

```cpp
// 3 重载
auto MakeMemPtr<PtrPattern, DataType>(Addr addr)  // 从原始地址
auto MakeMemPtr<PtrPattern>(Iterator iter)         // 包装 hardware pointer
auto MakeMemPtr(Iterator iter)                     // 自动推导 PtrPattern
```

---

## 3. Memory Location 系统（`impl/tensor_api/utils/constant_impl.h:92-105`）

| Location | 地址限定符 | 全称 | CUTLASS 对应 |
|----------|-----------|------|-------------|
| `Location::GM` | `__gm__` | Global Memory | Global Memory |
| `Location::UB` | `__ubuf__` | Unified Buffer | Shared Memory |
| `Location::L1` | `__cbuf__` | L1 Buffer | L1 Cache |
| `Location::L0A` | `__ca__` | L0A Buffer | N/A |
| `Location::L0B` | `__cb__` | L0B Buffer | N/A |
| `Location::L0C` | `__cc__` | L0C Buffer (Accumulator) | Register |
| `Location::L0ScaleA` | `T*` | L0 ScaleA (MX) | N/A |
| `Location::L0ScaleB` | `T*` | L0 ScaleB (MX) | N/A |
| `Location::BIAS` | `__biasbuf__` | Bias Buffer | N/A |
| `Location::FIXBUF` | `__fbuf__` | Fixed/BT Buffer | N/A |
| `Location::SSBUF` | `__ssbuf__` | SS Buffer | N/A |

### CacheMode（`include/tensor_api/utils/utils.h:25-30`）

```cpp
enum class CacheMode : uint8_t {
    CACHE_MODE_NORMAL = 0,   // 正常
    CACHE_MODE_DISABLE = 4,  // 禁用 L2
    CACHE_MODE_LAST,         // 最后访问提示
    CACHE_MODE_PERSISTENT    // 保留在 L2
};
// 仅 GlobalTensor 可设置: tensor.SetL2CacheHint(mode)  (:266)
```

### 支持数据类型（`location_impl.h:41-58`）

```
int8_t, int16_t, int32_t, int64_t,
uint8_t, uint16_t, uint32_t, uint64_t,
half, float, bfloat16_t, hifloat8_t,
fp4x2_e1m2_t, fp4x2_e2m1_t,   // 4-bit packed
fp8_e5m2_t, fp8_e4m3fn_t,      // FP8
fp8_e8m0_t                      // E8M0 scale
```

---

## 4. Copy API

### Copy Atom 架构（`impl/tensor_api/atom/copy_atom_impl.h:50-80`）

```cpp
// 一体化: CopyAtom<CopyTraits<Op, Traits, OpWith, TraitsWith>>
template <typename... Args>
struct CopyAtom<CopyTraits<Args...>> : CopyTraits<Args...> {
    using TraitType = ...;
    static constexpr const TraitType defaultTrait = ...;
    template <const TraitType& traits, typename... Params>
    void Call(const Params&...) const;
    template <typename... TraitsArgs>
    auto with(TraitsArgs&&... args) const;  // fluent 修改
};
```

### Copy() / MakeCopy()（`include/tensor_api/algorithm/copy.h`）

```cpp
// :38-39 - 基本 Copy
template <typename AtomType, typename DstTensor, typename SrcTensor>
void Copy(const CopyAtom<AtomType>&, const DstTensor&, const SrcTensor&);

// :48-52 - 量化 Copy (QuantParam = uint64_t 或 AttrTensor)
template <..., typename QuantParam>
void Copy(const CopyAtom<AtomType>&, const DstTensor&, const SrcTensor&, const QuantParam&);

// :58-59 - 构造（默认 trait）
template <typename CopyOperationType>
constexpr auto MakeCopy(const CopyOperationType& op);
// → CopyAtom<CopyTraits<CopyOperationType>>{}

// :65-66 - 构造（指定 trait）
template <typename CopyOperationType, typename CopyTraitType>
constexpr auto MakeCopy(const CopyOperationType& op, const CopyTraitType& trait);
```

### 13 种 CopyAtom 完整列表

#### Cube Unit (11 种) — 位于 `impl/tensor_api/atom/cube/`

| CopyAtom | 文件 | 路径 | 传输方向 | 特性 |
|----------|------|------|---------|------|
| **CopyGM2L1** | `copy_gm2l1.h:32` | GM→L1 | 等效 CUTLASS TMA_LOAD |
| **CopyL12UB** | `copy_l12ub.h:33` | L1→UB | 内部分发 |
| **CopyL12L0A** | `copy_l12l0a.h:32` | L1→L0A | 左矩阵搬运，支持 CopyMode(NORMAL/TRANS/TRANS_B8B4) |
| **CopyL12L0B** | `copy_l12l0b.h:33` | L1→L0B | 右矩阵搬运，支持 CopyMode |
| **CopyL12L0ScaleA** | `copy_l12l0scalea.h:33` | L1→L0ScaleA | MX 精度 ScaleA |
| **CopyL12L0ScaleB** | `copy_l12l0scaleb.h:33` | L1→L0ScaleB | MX 精度 ScaleB |
| **CopyL12BT** | `copy_l12bt.h:32` | L1→FIXBUF | Bias/固定数据 |
| **CopyL12FB** | `copy_l12fb.h:33` | L1→FB | 固定缓冲 |
| **CopyL0C2GM** | `copy_l0c2gm.h:46` | L0C→GM | Fixpipe 搬出，等效 CUTLASS STSM/TMA_STORE |
| **CopyL0C2UB** | `copy_l0c2ub.h:46` | L0C→UB | Fixpipe 搬出 |
| **CopyUB2GM** | (cube ver) | UB→GM | Cube Unit 写回 |

#### Vector Unit (3 种) — 位于 `impl/tensor_api/atom/vector/`

| CopyAtom | 文件 | 传输方向 |
|----------|------|---------|
| **CopyGM2UB** | `copy_gm2ub.h:32` | GM→UB |
| **CopyUB2GM** | `copy_ub2gm.h:33` | UB→GM |
| **CopyUB2L1** | `copy_ub2l1.h:33` | UB→L1 |

### CopyMode（`impl/tensor_api/utils/constant_impl.h:86-90`）

```cpp
namespace CopyMode {
    struct NORMAL {};       // 直接搬运
    struct TRANS {};        // 转置搬运 (NZ↔ZN)
    struct TRANS_B8B4 {};   // 转置 + b8b4 打包
};
```

---

## 5. Mmad API

### MmadTrait（`include/tensor_api/utils/utils.h:34-52`）

```cpp
struct MmadTrait {
    int32_t fmOffset = 0;           // feature map offset
    bool kDirectionAlign = false;   // K 方向对齐
    bool cmatrixSource = false;     // C 矩阵来源（BT Buffer）
    bool disableGemv = true;        // 禁用 GEMV 模式
    MmadType mmadType = NORMAL;     // NORMAL(0) 或 MX(1)
};
```

### MmadParams（`utils.h:54-65`）

```cpp
struct MmadParams {
    uint16_t m = 0;
    uint16_t n = 0;
    uint16_t k = 0;
    uint8_t unitFlag = 0;           // 细粒度并行: 0=不使能, 2=使能不复位, 3=使能且复位
    bool cmatrixInitVal = false;    // true=初始化 C 为 0（首次 K 累加）
};
```

### Mmad() / MakeMmad()（`include/tensor_api/algorithm/mmad.h`）

```cpp
// :39-41 - 无 bias: C = A * B
template <typename AtomType, typename Dst, typename Fm, typename Filter>
void Mmad(const MmadAtom<AtomType>&, const Dst& dst, const Fm& fm, const Filter& filter);

// :51-56 - 有 bias: C = A * B + Bias
template <..., typename Bias, Enable = IsAttrTensorV<Bias>>
void Mmad(const MmadAtom<AtomType>&, const Dst&, const Fm&, const Filter&, const Bias&);

// 构造
auto MakeMmad(const MmadOperationType& op)          // → MmadAtom<MmadTraits<Op>>
auto MakeMmad(const MmadOperationType& op, const MmadTraitType& trait)
```

### 矩阵布局约束

| 矩阵 | 位置 | 格式 | 地址对齐 |
|------|------|------|---------|
| dst (C) | `Location::L0C` | NZ | 64 Byte (:106) |
| fm (A) | `Location::L0A` | NZ | 512 Byte |
| filter (B) | `Location::L0B` | ZN | 512 Byte |
| bias | `Location::L0C` 或 `Location::BIAS` | ND | - |

### 支持数据类型

| 左矩阵A | 右矩阵B | 结果C |
|---------|---------|-------|
| int8_t | int8_t | int32_t |
| half | half | float |
| float | float | float |
| bfloat16_t | bfloat16_t | float |
| fp8_e4m3fn_t | fp8_e4m3fn_t | float |
| fp8_e4m3fn_t | fp8_e5m2_t | float |
| fp8_e5m2_t | fp8_e4m3fn_t | float |
| fp8_e5m2_t | fp8_e5m2_t | float |
| hifloat8_t | hifloat8_t | float |

**MX 模式** (`MmadType::MX`): 额外支持 `fp4x2_e2m1_t`, `fp4x2_e1m2_t`, `fp8`

### MmadAtom 内部架构（`impl/tensor_api/atom/mmad_atom_impl.h`）

```cpp
template <typename... Args>
struct MmadAtom<MmadTraits<MmadOperation, Args...>> : MmadTraits<MmadOperation, Args...> {
    using TraitType = MmadTrait;
    static constexpr const TraitType defaultTrait = ...;
    template <const TraitType& traits, typename... Params>
    void Call(const Params&...) const;
    auto with(TraitsArgs&&...) const;  // fluent
};
```

### Mmad 关键特性

| 特性 | 控制参数 | 说明 |
|------|---------|------|
| C 矩阵初始化 | `cmatrixInitVal` | true=首次 K 累加，false=后续累加 |
| UnitFlag 并行 | `unitFlag` (0/2/3) | 配合 FixpipeParams 实现 Mmad↔搬出 并行 |
| GEMV 模式 | `disableGemv` | M=1 时控制 |
| MX 精度 | `mmadType=MX` | 需先 Copy scale 到 L0ScaleA/B |

---

## 6. FixpipeParams（`utils.h:71-80`）

```cpp
// 用于 CopyL0C2GM / CopyL0C2UB 的 Fixpipe 控制
struct FixpipeParams {
    uint8_t unitFlag = 0;       // 与 MmadParams::unitFlag 配合
    bool subBlockId = false;    // 子块模式
};
```

---

## 7. GEMM 端到端数据流

```
GM (Global Memory, __gm__)
  │ CopyGM2L1 (Cube) 或 CopyGM2UB (Vector)
  ▼
L1 (__cbuf__) / UB (__ubuf__)
  │ CopyL12L0A (L1→L0A, NZ) / CopyL12L0B (L1→L0B, ZN)
  ▼
L0A (__ca__) / L0B (__cb__)
  │ Mmad (Cube Unit, PIPE_M)
  ▼
L0C (__cc__)
  │ CopyL0C2GM (Cube Fixpipe) 或 CopyUB2GM (Vector)
  ▼
GM (Global Memory, __gm__)
```

同步原语: `PipeBarrier<PIPE_MTE2>()` (等待 GM 搬运), `PipeBarrier<PIPE_M>()` (等待 Cube 计算)

---

## 8. Reference Files

| 文件 | 内容 |
|------|------|
| `references/tensorapi_docs_index.md` | **AscendC 官方文档索引**（gitcode） |
| `references/source_structure.md` | 完整源码结构 |
| `references/te_api_guide.md` | Te 命名空间 API 指南 |
| `references/layout_source.md` | **Layout 系统源码 (MakeFrameLayout/12 Pattern/Trait)** |
| `references/mmad_source.md` | **MmadAtom 源码 (MmadTraits/MmadParams/Cube 指令)** |
| `references/copyatom_source.md` | **CopyAtom 源码 (13 种/路由/CopyMode)** |
| `references/atom_guide.md` | CopyAtom / MmadAtom 详解 |
| `references/memory_model.md` | 内存层级和数据流 |
| `references/examples_source.md` | 示例代码分析 |
| `references/build_guide.md` | 编译构建 |

**交叉参考**: `../kernel-extension-architect/references/precise_api_mapping.md`

## 反幻觉规则

- **所有 API 引用附文件路径和行号**
- **不捏造不存在的 API**

## Version

- v4.0.0: 嵌入式 API 速查表 — Layout/Tensor/Copy/Mmad/Location/LayoutPattern 精确签名
