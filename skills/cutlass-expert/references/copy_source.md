# Copy Atom 源码深度分析

> **核心文件**: `include/cute/atom/copy_atom.hpp`, `include/cute/atom/copy_traits.hpp`
> **架构特化**: `include/cute/atom/copy_traits_sm80.hpp`, `include/cute/atom/copy_traits_sm90.hpp`, `include/cute/atom/copy_traits_sm90_tma.hpp`

---

## 1. 三层架构总览

```
Copy_Atom<Operation, ValType>          ← 单指令的 (thread, value) 布局
    │
    └── TiledCopy<Atom, LayoutTV, ShapeTiler_MN>  ← 将 Atom 分块到多线程
            │
            └── ThrCopy<TiledCopy, ThrIdx>        ← 每线程的源/目标切片
                    ├── partition_S(STensor)       → 源 tensor 的线程切片
                    ├── partition_D(DTensor)       → 目标 tensor 的线程切片
                    ├── retile_S/D(Tensor)         → 转换 value layout
```

---

## 2. Copy_Traits — 概念接口 (`copy_traits.hpp:40-48`)

```cpp
template <class CopyOperation, class... CopyOpArgs>
struct Copy_Traits {
    using ThrID;      // 逻辑线程 id → tidx (Layout)
    using SrcLayout;  // (逻辑线程, 逻辑值) → bit (源侧)
    using DstLayout;  // (逻辑线程, 逻辑值) → bit (目标侧)
    using RefLayout;  // (逻辑线程, 逻辑值) → bit (参考侧，默认 = SrcLayout)
};
```

**UniversalCopy 特化** (`copy_traits.hpp:66-78`):
```cpp
template <class S, class D>
struct Copy_Traits<UniversalCopy<S,D>> {
    using ThrID     = Layout<_1>;
    using SrcLayout = Layout<Shape<_1, Int<sizeof_bits<S>::value>>>;
    using DstLayout = Layout<Shape<_1, Int<sizeof_bits<D>::value>>>;
    using RefLayout = SrcLayout;
};
```

---

## 3. Copy_Atom — 单指令封装 (`copy_atom.hpp:51-176`)

### 模板层次

```
Copy_Atom<CopyOperation, CopyInternalType>
  └─→ Copy_Atom<Copy_Traits<CopyOperation>, CopyInternalType>
        └─ 继承 Copy_Traits<CopyOperation>
```

### 核心成员

```cpp
template <class... Args, class CopyInternalType>
struct Copy_Atom<Copy_Traits<Args...>, CopyInternalType>
  : Copy_Traits<Args...>
{
    using ThrID        = typename Traits::ThrID;
    using BitLayoutSrc = typename Traits::SrcLayout;
    using BitLayoutDst = typename Traits::DstLayout;
    using BitLayoutRef = typename Traits::RefLayout;
    using ValType      = CopyInternalType;
    using ValLayoutSrc = recast_layout<uint1_t, ValType>(BitLayoutSrc{});
    using ValLayoutDst = recast_layout<uint1_t, ValType>(BitLayoutDst{});
    using ValLayoutRef = recast_layout<uint1_t, ValType>(BitLayoutRef{});
    using NumValSrc = size<1>(ValLayoutSrc{});  // 单次 copy 的值数量
    using NumValDst = size<1>(ValLayoutDst{});
};
```

`ValLayoutSrc/Dst/Ref` 通过 `recast_layout` 将 bit-level layout 提升到 value-level（如 16-bit → 128-bit 向量）。

### call() (`copy_atom.hpp:90-175`)

```cpp
// 2 参数版: copy(src, dst)
template <class TS, class SL, class TD, class DL>
CUTE_HOST_DEVICE constexpr void
call(Tensor<TS, SL> const& src, Tensor<TD, DL>& dst) const;

// 3 参数版: copy(prd, src, dst) — 带谓词
template <class TS, class SL, class TD, class DL>
CUTE_HOST_DEVICE constexpr void
call(bool prd, Tensor<TS, SL> const& src, Tensor<TD, DL>& dst) const;
```

### with() (`copy_atom.hpp:77-83`)

```cpp
template <class... TraitsArgs>
CUTE_HOST_DEVICE auto with(TraitsArgs&&... args) const;
```

---

## 4. TiledCopy — 多线程分块 Copy (`copy_atom.hpp:185-354`)

```cpp
template <class Copy_Atom,
          class LayoutCopy_TV,    // (tid,vid) → 坐标 — Atom 的 thr/value 映射
          class ShapeTiler_MN>    // MN 空间的分块形状
struct TiledCopy : Copy_Atom
```

### 核心成员类型

```cpp
using AtomNumThr = size(TiledThrID{});     // 每个 Atom 使用的线程数
using AtomNumVal = size<1>(ValLayoutRef{}); // 每个 Atom 的值数
using TiledNumThr = size(TiledThrID{});     // 总线程数
using TiledNumVal = size<1>(TiledValLayout{}); // 总 value 数 (每线程)
```

### 核心方法

| 方法 | 行号 | 功能 |
|------|------|------|
| `tidfrg_S(STensor)` | 218-227 | 将源 tensor 分区为 (Thr, FrgV, FrgX, RestM, ...) |
| `tidfrg_D(DTensor)` | 239-248 | 将目标 tensor 分区为 (Thr, FrgV, FrgX, RestM, ...) |
| `retile(Tensor)` | 284-316 | 将 flat value layout 转换为 tiled value layout |
| `get_layoutS_TV()` | 318-326 | 获取源侧 (Thr,Val) → 坐标 映射 |
| `get_layoutD_TV()` | 328-336 | 获取目标侧 (Thr,Val) → 坐标 映射 |
| `get_slice(ThrIdx)` | 338-345 | 获取某个线程的 ThrCopy |
| `get_thread_slice(ThrIdx)` | 347-354 | `get_slice` 的别名 |

### `tidfrg_S` 的分区结构

```
输入: Tensor with layout (M,N,K,...)
输出: Tensor with layout ((Thr, FrgV, FrgX), (RestM, RestN, RestK,...))
       └── Thr:  线程 ID 维度
       └── FrgV: 每个线程的 value 索引
       └── FrgX: 非 MN 方向的 value 索引 (如 K 方向)
       └── Rest*: 剩余维度的迭代
```

---

## 5. ThrCopy — 每线程 Copy 切片 (`copy_atom.hpp:357-401`)

```cpp
template <class TiledCopy, class ThrIdx>
struct ThrCopy
{
    // 获取本线程的 Tensor 切片
    auto partition_S(STensor&&) const;   // src ⊂ 全局 tensor
    auto partition_D(DTensor&&) const;   // dst ⊂ 全局 tensor

    // 转换 value layout
    static auto retile_S(STensor&&);     // flat→tiled
    static auto retile_D(DTensor&&);     // flat→tiled
};
```

---

## 6. SM80 Copy 指令 (`copy_traits_sm80.hpp`)

### cp.async 系列

| 指令 | ThrID | SrcLayout/DstLayout |
|------|-------|---------------------|
| `SM80_CP_ASYNC_CACHEALWAYS<S,D>` | `Layout<_1>` | `Layout<Shape<_1, sizeof_bits<S/D>>>` |
| `SM80_CP_ASYNC_CACHEGLOBAL<S,D>` | `Layout<_1>` | 同上 |
| `SM80_CP_ASYNC_CACHEALWAYS_ZFILL<S,D>` | `Layout<_1>` | 同上，支持谓词 |
| `SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<S,D>` | `Layout<_1>` | 同上，支持谓词 |

特点：`ThrID = Layout<_1>`，单线程操作，`SrcLayout/DstLayout` 由 `sizeof_bits<S/D>` 决定（4B/8B/16B 向量宽度）。

### `make_tiled_copy_A/B/C()` 自动匹配

```
make_tiled_copy_A(Copy_Atom, TiledMma)
  └─ 从 TiledMma 的 get_layoutA_TV() 推导 LayoutCopy_TV
  └─ 从 TiledMma 的 tile_size_mnk() 推导 ShapeTiler_MN
  └─ 自动对齐 MMA 分块
```

这是 CUTLASS 3.x 最关键的工厂函数 — 它将 CopyAtom 自动匹配到 MMA 的线程分块。

---

## 7. SM90 Copy 指令 (`copy_traits_sm90.hpp`, `copy_traits_sm90_tma.hpp`)

### TMA (Tensor Memory Accelerator)

| 指令 | ThrID | 特点 |
|------|-------|------|
| `SM90_TMA_LOAD` | `Layout<_1>` | 单线程发射 TMA，硬件完成 GMEM→SMEM |
| `SM90_TMA_LOAD_OP` | `Layout<_1>` | TMA Load + 简单运算 (add/max/min) |
| `SM90_TMA_LOAD::PREFETCH` | `Layout<_1>` | 预取变体 |
| `SM90_TMA_LOAD_MULTICAST` | `Layout<_1>` | 多播到多个 SM（Cluster 内共享） |
| `SM90_TMA_STORE` | `Layout<_1>` | SMEM→GMEM |
| `SM90_TMA_STORE_PTR` | `Layout<_1>` | SMEM→ptr-based GMEM |
| `SM90_TMA_REDUCE_ADD` | `Layout<_1>` | TMA reduction (atomic add 到 GMEM) |

### Bulk Copy (异步 SMEM↔GMEM)

| 指令 | ThrID | 说明 |
|------|-------|------|
| `SM90_BULK_COPY_G2S` | `Layout<_1>` | GMEM→SMEM bulk copy (需手动 barrier) |
| `SM90_BULK_COPY_S2G` | `Layout<_1>` | SMEM→GMEM bulk copy |

### STSM (Store Shared Memory — warp 级)

| 指令 | ThrID | 说明 |
|------|-------|------|
| `SM90_U32x1_STSM_N` | `Layout<_32>` | 32 线程，每线程 1×u32，N 布局 |
| `SM90_U32x2_STSM_N` | `Layout<_32>` | 32 线程，每线程 2×u32 |
| `SM90_U32x4_STSM_N` | `Layout<_32>` | 32 线程，每线程 4×u32 |
| `SM90_U16x2_STSM_T` | `Layout<_32>` | 32 线程，每线程 2×u16，转置布局 |
| `SM90_U16x4_STSM_T` | `Layout<_32>` | 32 线程，每线程 4×u16 |
| `SM90_U16x8_STSM_T` | `Layout<_32>` | 32 线程，每线程 8×u16 |

STSM 的 SrcLayout/DstLayout 由对应的 LDSM (SM75) 的 DstLayout/SrcLayout 交换得到（Store 是 Load 的逆过程）。

---

## 8. AscendC 侧对照

CUTLASS 的 `Copy_Atom → TiledCopy → ThrCopy` 三层架构在 AscendC 中没有对应：

| CUTLASS | AscendC | 差异 |
|---------|---------|------|
| Copy_Atom: (Thr,Val)→bit 映射 | CopyAtom: 直接 Copy(dst,src) | AscendC 不暴露线程/值映射 |
| TiledCopy: 多线程分块 | 无 | AscendC 的分块由 CopyTraits 隐式控制 |
| ThrCopy: 每线程切片 | 无 | AscendC 不暴露线程级 tensor |
| make_tiled_copy_A/B/C() | 无 | AscendC 无自动匹配 MMA 的 CopyAtom 工厂 |
| retile: flat↔tiled | CopyMode::TRANS | AscendC 用 CopyMode tag 处理转置 |
