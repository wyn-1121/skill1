# CopyAtom 源码深度分析

> **核心文件**: `impl/tensor_api/atom/copy_atom_impl.h`, `atom/copy_traits_impl.h`
> **Cube 指令**: `impl/tensor_api/arch/cube/{gm_to_l1,l1_to_l0a,l1_to_l0b,l1_to_ub,l0c_to_gm,l0c_to_ub,l1_to_bt,l1_to_fb,l1_to_l0scalea,l1_to_l0scaleb}/`
> **Vector 指令**: `impl/tensor_api/arch/vector/{gm_to_ub,ub_to_gm,ub_to_l1}/`
> **常量定义**: `impl/tensor_api/utils/constant_impl.h` (Location, CopyMode)
> **公开 API**: `include/tensor_api/algorithm/copy.h` (MakeCopy, Copy 函数)

---

## 1. CopyAtom 类定义 (`copy_atom_impl.h:37-70`)

### 模板层次

```
CopyAtom<CopyOperation>
  └─→ CopyAtom<CopyTraits<CopyOperation>>
        └─ 继承 CopyTraits<CopyOperation, ...>
```

### 完整定义

```cpp
template <typename... Args>
struct CopyAtom<CopyTraits<Args...>> : CopyTraits<Args...>
{
    using CopyTraitType = CopyTraits<Args...>;
    using TraitType = typename CopyTraitType::TraitType;
    static constexpr const TraitType defaultTrait = CopyTraitType::defaultTrait;

    template <const TraitType& traits = defaultTrait, typename... Params>
    __aicore__ inline void Call(const Params&... params) const {
        return CopyTraitType::template CopyUnpack<traits>(params...);
    }

    template <typename... TraitsArgs>
    __aicore__ inline auto with(TraitsArgs&&... args) const {
        auto traits = CopyTraitType::with(std::forward<TraitsArgs>(args)...);
        return CopyAtom<decltype(traits)>(traits);
    }
};
```

---

## 2. CopyTraits — Trait 管理 (`copy_traits_impl.h:33-49`)

与 MmadTraits 完全同构：

```cpp
template <typename CopyOp, typename Traits,
          typename CopyOpWith, typename TraitsWith>
struct CopyTraits<CopyOp, Traits, CopyOpWith, TraitsWith> {
    using TraitType = typename Traits::TraitType;
    static constexpr const TraitType defaultTrait = Traits::value;

    // with() 返回 CopyTraits<CopyOpWith, TraitsWith>
    template <typename... Args>
    __aicore__ inline constexpr auto with(const Args&... args) const;

    // CopyUnpack 分派到 CopyOp::Copy()
    template <const TraitType& trait = defaultTrait, typename... Args>
    __aicore__ inline void CopyUnpack(const Args&... args) const;
};
```

---

## 3. 13 种 CopyAtom 完整列表

### Cube Unit (11 种)

| CopyAtom | 源 → 目标 | 文件 | Routing Key = (DstPattern, SrcPattern) |
|----------|----------|------|--------------------------------------|
| **CopyGM2L1** | GM → L1 | `arch/cube/gm_to_l1/copy.h:35` | NZ←ND, NZ←DN, NZ←NZ, ZN←ND, ZN←DN, ZN←ZN, ZZ←Scale*, NN←Scale* |
| **CopyL12L0A** | L1 → L0A | `arch/cube/l1_to_l0a/copy.h:35` | NZ←NZ, NZ←ZN(+TRANS), NZ←ZN+TRANS_B8B4 |
| **CopyL12L0B** | L1 → L0B | `arch/cube/l1_to_l0b/copy.h:35` | ZN←ZN, ZN←NZ(+TRANS), ZN←NZ+TRANS_B8B4 |
| **CopyL12UB** | L1 → UB | `arch/cube/l1_to_ub/copy.h:36` | ND←ND, DN←DN, NZ←NZ |
| **CopyL12BT** | L1 → BIAS (Bias Table) | `arch/cube/l1_to_bt/copy.h:35` | ND←ND |
| **CopyL12FB** | L1 → FIXBUF (Fix Buffer) | `arch/cube/l1_to_fb/copy.h:35` | ND←ND |
| **CopyL0C2GM** | L0C → GM (Fixpipe) | `arch/cube/l0c_to_gm/copy.h:49` | ND←NZ, DN←NZ, NZ←NZ |
| **CopyL0C2UB** | L0C → UB (Fixpipe) | `arch/cube/l0c_to_ub/copy.h:49` | ND←NZ, DN←NZ, NZ←NZ |
| **CopyL12L0ScaleA** | L1 → L0ScaleA | `arch/cube/l1_to_l0scalea/copy.h:35` | ZZ←ZZ |
| **CopyL12L0ScaleB** | L1 → L0ScaleB | `arch/cube/l1_to_l0scaleb/copy.h:35` | NN←NN |

### Vector Unit (3 种)

| CopyAtom | 源 → 目标 | 文件 | 说明 |
|----------|----------|------|------|
| **CopyGM2UB** | GM → UB | `arch/vector/gm_to_ub/copy.h:36` | Vector 单元直接搬运 |
| **CopyUB2GM** | UB → GM | `arch/vector/ub_to_gm/copy.h:36` | Vector 单元直接搬运 |
| **CopyUB2L1** | UB → L1 | `arch/vector/ub_to_l1/copy.h:36` | Vector 单元写入 L1 |

---

## 4. CopyMode 系统 (`constant_impl.h:86-90`)

```cpp
namespace CopyMode {
    struct NORMAL {};      // 同布局直接搬运
    struct TRANS {};       // 搬运时转置 (NZ↔ZN)
    struct TRANS_B8B4 {};  // 搬运时转置 + b8b4 打包
};
```

`CopyMode` 不是 enum，而是**命名空间内的 tag struct**，用作模板参数。仅在 L1→L0A 和 L1→L0B 的 CopyAtom 中使用。

### CopyL12L0A 的模式选择 (`l1_to_l0a/copy.h:37-39`)

```cpp
// CopyL12L0AModeSet:
// (noTrans=false, isB8B4=false) → CopyMode::NORMAL
// (noTrans=false, isB8B4=true)  → CopyMode::TRANS_B8B4
// (noTrans=true,  isB8B4=false) → CopyMode::TRANS
```

---

## 5. Location 类型系统 (`constant_impl.h:92-105`)

```cpp
namespace Location {
    struct INVALID {};
    struct GM {};       // __gm__
    struct UB {};       // __ubuf__
    struct L1 {};       // __cbuf__
    struct L0A {};      // __ca__
    struct L0B {};      // __cb__
    struct L0ScaleA {}; // scale A buffer
    struct L0ScaleB {}; // scale B buffer
    struct L0C {};      // __cc__ (accumulator)
    struct BIAS {};     // bias buffer
    struct FIXBUF {};   // __fbuf__ (fix/bt buffer)
    struct SSBUF {};    // __ssbuf__
};
```

所有的 CopyAtom 都在实现层通过 `static_assert` 或 SFINAE 验证 src/dst 的 Location。例如 `CopyGM2L1` 要求 `dst=Location::L1, src=Location::GM`。

---

## 6. 数据流路由 — CopyGM2L1 实例

`gm_to_l1/routing.h` 中的 `CopyGM2L1Routing` 是一个 `TupleMap`，从 `(DstLayoutPtn, SrcLayoutPtn)` 映射到具体实现类：

| DstPtn | SrcPtn | 实现类 | 说明 |
|--------|--------|--------|------|
| NZ | ND / NDExt | `CopyGmToCbufMultiND2Nz` | 行优先→NZ Fractal |
| NZ | DN / DNExt | `CopyGmToCbufMultiDN2Nz` | 列优先→NZ Fractal |
| ZN | ND / NDExt | `CopyGmToCbufMultiND2Zn` | 行优先→ZN Fractal |
| ZN | DN / DNExt | `CopyGmToCbufMultiDN2Zn` | 列优先→ZN Fractal |
| NZ | NZ | `CopyGmToCbufAlignV2NZ` | 同 Fractal 对齐搬运 |
| ZN | ZN | `CopyGmToCbufAlignV2ZN` | 同 Fractal 对齐搬运 |
| ZZ | ScaleAND | `CopyGmToCbufScaleAND2Zz` | Scale A ND→ZZ |
| ZZ | ScaleADN | `CopyGmToCbufScaleADN2Zz` | Scale A DN→ZZ |
| ZZ | ZZ | `CopyGmToCbufScaleAZz2Zz` | Scale A ZZ→ZZ |
| NN | ScaleBND | `CopyGmToCbufScaleBND2Nn` | Scale B ND→NN |
| NN | ScaleBDN | `CopyGmToCbufScaleBDN2Nn` | Scale B DN→NN |
| NN | NN | `CopyGmToCbufScaleBNn2Nn` | Scale B NN→NN |

其他 CopyAtom 的路由表类似（`l1_to_l0a/routing.h` 有 3 条，`l1_to_l0b/routing.h` 有 3 条，等等）。

---

## 7. 典型数据搬运路径 (GEMM 主循环)

```
GM─┐                              ┐
   ├─ CopyGM2L1 ──→ L1 (A)        │ Cube Unit (DMA)
GM─┤                              │
   ├─ CopyGM2L1 ──→ L1 (B)        ┘
                                   
L1 ── CopyL12L0A ──→ L0A (A)     ┐
L1 ── CopyL12L0B ──→ L0B (B)     │ Cube Unit (Load)
                                   
L0A ─┐                            ┐
L0B ─┤                            │ Cube Unit (Mmad)
L0C ─┘  (C = A * B + C)          ┘
                                   
L0C ── CopyL0C2UB ──→ UB          ┐ Fixpipe (Cube→Vector)
                                   
UB  ── Vector ops (激活/类型转换)   │ Vector Unit
                                   
UB  ── CopyUB2GM ──→ GM (C)       ┘ Vector Unit (Store)
```

---

## 8. Copy 公开 API (`include/tensor_api/algorithm/copy.h`)

### MakeCopy

```cpp
// 默认 trait
auto MakeCopy(const CopyOperationType& copyOperation);

// 自定义 trait
auto MakeCopy(const CopyOperationType& copyOperation,
              const CopyTraitType& copyTrait);
```

### Copy（自由函数）

```cpp
// 基本 copy
void Copy(const CopyAtom<AtomType>& atomCopy,
          const DstTensor& dst, const SrcTensor& src);

// 带量化 (L0C→GM, L0C→UB 支持)
void Copy(const CopyAtom<AtomType>& atomCopy,
          const DstTensor& dst, const SrcTensor& src,
          const QuantParam& quant);
```

---

## 9. 完整调用链追踪 (以 CopyGM2L1 NZ←ND 为例)

```
用户调用 Copy(copyGM2L1, dst_l1_nz, src_gm_nd)
  │
  ├─ CopyAtom::Call(params...)
  │   └─ CopyTraitType::CopyUnpack<traits>(params...)
  │       └─ CopyGM2L1::Copy<TraitType, traits>(args...)
  │           // arch/cube/gm_to_l1/copy.h
  │
  ├─ static_assert: dst=Location::L1, src=Location::GM
  │
  ├─ CopyGM2L1Routing<Version, NZLayoutPtn, NDLayoutPtn>::type
  │   // → CopyGmToCbufMultiND2Nz
  │
  ├─ CopyGmToCbufMultiND2Nz::Copy<traits>(dst, src)
  │   // 按 ND→NZ 布局转换执行多块 DMA
  │   └─ asc_copy_gm2l1(...) / asc_copy_gm2l1_align(...)
  │       // 底层 Cube DMA 指令
```

---

## 10. 与 CUTLASS Copy_Atom/TiledCopy 的关键差异

| 维度 | CUTLASS | AscendC |
|------|---------|---------|
| Atom 层数 | Copy_Atom + TiledCopy + ThrCopy 三层 | CopyAtom 单层 |
| 线程分块 | `TiledCopy` 显式分块到多线程 | 无线程概念，由 CopyTraits 隐式控制 |
| 线程切片 | `ThrCopy::partition_S/D()` | 无 |
| 复制模式 | 通过 SrcLayout/DstLayout 代数 | `CopyMode` tag (NORMAL/TRANS/TRANS_B8B4) |
| 目标匹配 | `make_tiled_copy_A/B/C()` 自动匹配 MMA | 无自动匹配工厂 |
| 内存位置 | 仅 GMEM/SMEM/RF | 10 种 Location tag |
| 量化复制 | 无 | `Copy(atom, dst, src, quantParam)` |
| 指令数 | 约 15 种 (含 TMA/Bulk/STSM/CPAsync) | 13 种 (Cube=11 + Vector=3，有重叠) |
| bit→value 映射 | `recast_layout<uint1_t, ValType>` | 隐式（由硬件完成） |
