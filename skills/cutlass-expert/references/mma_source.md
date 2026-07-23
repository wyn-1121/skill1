# MMA Atom 源码深度分析

> **核心文件**: `include/cute/atom/mma_atom.hpp`, `include/cute/atom/mma_traits.hpp`
> **架构 MMA Traits**: `include/cute/atom/mma_traits_sm80.hpp`, `include/cute/atom/mma_traits_sm90.hpp`
> **硬件指令**: `include/cute/arch/mma_sm80.hpp`, `include/cute/arch/mma_sm90.hpp`

---

## 1. MMA_Traits — 概念接口 (`mma_traits.hpp:41-61`)

MMA_Traits 是一个编译期概念（concept），定义了所有 MMA 指令的统一接口：

```cpp
// 概念定义，每种 MMA 指令都需要提供以下成员：
struct MMA_Traits {
    using ValTypeD;      // D (output) 逻辑类型
    using ValTypeA;      // A (operand) 逻辑类型
    using ValTypeB;      // B (operand) 逻辑类型
    using ValTypeC;      // C (accumulator) 逻辑类型
    using FrgTypeA;      // (可选) A 寄存器类型，默认 ValTypeA
    using FrgTypeB;      // (可选) B 寄存器类型，默认 ValTypeB
    using FrgTypeC;      // (可选) C 寄存器类型，默认 ValTypeC
    using Shape_MNK;     // 指令形状: Shape<_M, _N, _K>
    using ThrID;         // 线程 ID 分布: Layout<_N>   (N = 参与线程数)
    using ALayout;       // (tid,vid) -> (m,k)  映射
    using BLayout;       // (tid,vid) -> (n,k)  映射
    using CLayout;       // (tid,vid) -> (m,n)  映射
};
```

**默认模板** (`mma_traits.hpp:63-67`):
```cpp
template <class MMAOperation, class... MMAOpArgs>
struct MMA_Traits {
    static_assert(sizeof(MMAOperation) == 0,
        "MMA_Traits not implemented for this MMA_Operation.");
};
```

**FMA 特化** — 逐元素乘加 (`mma_traits.hpp:69-91`):
```cpp
template <class D, class A, class B, class C>
struct MMA_Traits<UniversalFMA<D,A,B,C>> {
    using ValTypeD = D;
    using ValTypeA = A;
    using ValTypeB = B;
    using ValTypeC = C;
    using Shape_MNK = Shape<_1,_1,_1>;
    using ThrID   = Layout<_1>;
    using ALayout = Layout<Shape<_1,_1>>;
    using BLayout = Layout<Shape<_1,_1>>;
    using CLayout = Layout<Shape<_1,_1>>;
};
```

---

## 2. MMA_Atom — 单指令封装 (`mma_atom.hpp:48-196`)

### 模板层次

```
MMA_Atom<MMAOperation>
  └─→ MMA_Atom<MMA_Traits<MMAOperation>>     // 继承 MMA_Traits
```

**完整定义** (`mma_atom.hpp:48-74`):
```cpp
template <class MMAOperation, class... Args>
struct MMA_Atom<MMA_Traits<MMAOperation, Args...>>
  : MMA_Traits<MMAOperation, Args...>
{
    using MMA_Op   = MMAOperation;
    using Traits   = MMA_Traits<MMAOperation, Args...>;
    using ValTypeD = typename Traits::ValTypeD;
    using ValTypeA = typename Traits::ValTypeA;
    using ValTypeB = typename Traits::ValTypeB;
    using ValTypeC = typename Traits::ValTypeC;
    using Shape_MNK  = typename Traits::Shape_MNK;
    using ThrID      = typename Traits::ThrID;
    using LayoutC_TV = typename Traits::CLayout;  // TV = Thread-Value
    using LayoutA_TV = typename Traits::ALayout;
    using LayoutB_TV = typename Traits::BLayout;
    // Fragment types (可能有独立类型，如 fp16 输入→f32 累加)
    using FrgTypeD = detail::FrgTypeC_or_Default<Traits>::type;
    using FrgTypeA = detail::FrgTypeA_or_Default<Traits>::type;
    using FrgTypeB = detail::FrgTypeB_or_Default<Traits>::type;
    using FrgTypeC = detail::FrgTypeC_or_Default<Traits>::type;
};
```

### `call()` — 执行 MMA (`mma_atom.hpp:88-118`)

**4 参数版** (D = A*B + C):
```cpp
template <class TD, class DLayout,
          class TA, class ALayout,
          class TB, class BLayout,
          class TC, class CLayout>
CUTE_HOST_DEVICE constexpr void
call(Tensor<TD, DLayout>      & D,
     Tensor<TA, ALayout> const& A,
     Tensor<TB, BLayout> const& B,
     Tensor<TC, CLayout> const& C) const;
```

**3 参数版** (C = A*B + C，自累加):
```cpp
template <class TA, class ALayout,
          class TB, class BLayout,
          class TC, class CLayout>
CUTE_HOST_DEVICE constexpr void
call(Tensor<TA, ALayout> const& A,
     Tensor<TB, BLayout> const& B,
     Tensor<TC, CLayout>      & C) const;
```

### `make_fragment_C/A/B()` — Fragment 分配 (`mma_atom.hpp:129-195`)

```cpp
// 从输入 Tensor 推导 Fragment 类型和布局
template <class CTensor>
CUTE_HOST_DEVICE static constexpr auto
make_fragment_C(CTensor&& ctensor);
// 返回: Tensor<FrgTypeD, LayoutC_TV> 但用 ctensor 的 engine 类型

template <class ATensor>
CUTE_HOST_DEVICE static constexpr auto
make_fragment_A(ATensor&& atensor);
// 返回: Tensor<FrgTypeA, LayoutA_TV>

template <class BTensor>
CUTE_HOST_DEVICE static constexpr auto
make_fragment_B(BTensor&& btensor);
// 返回: Tensor<FrgTypeB, LayoutB_TV>
```

### `with()` — trait 链式修改 (`mma_atom.hpp:75-81`)

```cpp
template <class... TraitsArgs>
CUTE_HOST_DEVICE
auto with(TraitsArgs&&... args) const;
```

---

## 3. TiledMMA — 多线程分块 MMA (`mma_atom.hpp:208-456`)

### 模板参数

```cpp
template <class MMA_Atom,
          class AtomLayoutMNK,  // (thr_m, thr_n, thr_k) — 线程分布
          class PermutationMNK = Tile<Underscore, Underscore, Underscore>>
struct TiledMMA : MMA_Atom
```

### 核心方法

| 方法 | 行号 | 功能 |
|------|------|------|
| `get_thr_layout_vmnk()` | 233 | 获取 (thr_m,thr_n,thr_k) 线程布局 |
| `thrfrg_C(CTensor)` | 249-275 | 将 C tensor 分区到 (Thr,Frg) 两维 |
| `thrfrg_A(ATensor)` | 288-314 | 将 A tensor 分区到 (Thr,Frg) 两维 |
| `thrfrg_B(BTensor)` | 327-353 | 将 B tensor 分区到 (Thr,Frg) 两维 |
| `get_slice(ThrIdx)` | 355-363 | 获取某个线程的 ThrMMA 切片 |
| `permutation_mnk<I>()` | 379-386 | 查询 MNK 排列 |
| `tile_size_mnk<I>()` | 389-395 | 查询 MNK 分块大小 |

### get_layoutC_TV / get_layoutA_TV / get_layoutB_TV

返回组合后的 `(Thr,V) -> (M,N)` / `(Thr,V) -> (M,K)` / `(Thr,V) -> (N,K)` 映射。

这些 Layout 用于 `partition_fragment_C/A/B()` 时自动推导 fragment 的分块子 Layout。

---

## 4. ThrMMA — 每线程 MMA 切片 (`mma_atom.hpp:460-519`)

```cpp
template <class TiledMMA, class ThrVMNK>
struct ThrMMA : TiledMMA
```

| 方法 | 行号 | 功能 |
|------|------|------|
| `partition_C(CTensor)` | 464-473 | 从全局 C tensor 提取本线程的 C fragment |
| `partition_A(ATensor)` | 475-484 | 从全局 A tensor 提取本线程的 A fragment |
| `partition_B(BTensor)` | 486-495 | 从全局 B tensor 提取本线程的 B fragment |
| `partition_fragment_C(CTensor)` | 497-503 | 将 C fragment 按线程进一步分区 |
| `partition_fragment_A(ATensor)` | 505-511 | 同上 for A |
| `partition_fragment_B(BTensor)` | 513-519 | 同上 for B |

---

## 5. SM80 MMA 指令类型汇总 (`mma_traits_sm80.hpp`, `arch/mma_sm80.hpp`)

### 数据类型家族

| 家族 | ValTypeD / A / B / C | 常见 Shape_MNK | ThrID |
|------|---------------------|----------------|-------|
| F16F16F16F16 | half / half / half / half | 16x8x8, 16x8x16 | `Layout<_32>` |
| F32F16F16F32 | float / half / half / float | 16x8x8, 16x8x16 | `Layout<_32>` |
| F32BF16BF16F32 | float / bf16 / bf16 / float | 16x8x8, 16x8x16 | `Layout<_32>` |
| F32TF32TF32F32 | float / tf32 / tf32 / float | 16x8x4, 16x8x8 | `Layout<_32>` |
| F64F64F64F64 | double / double / double / double | 8x8x4 | `Layout<_32>` |
| C64C64C64C64 | complex\<double\> / complex\<double\> / ... | 8x8x4 | `Layout<_32>` |
| S32S8S8S32 | int32_t / int8_t / int8_t / int32_t | 8x8x16, 16x8x16, 16x8x32 | `Layout<_32>` |
| S32S8U8S32 | int32_t / int8_t / uint8_t / int32_t | 同上 | `Layout<_32>` |
| S32U8S8S32 | int32_t / uint8_t / int8_t / int32_t | 同上 | `Layout<_32>` |
| S32U8U8S32 | int32_t / uint8_t / uint8_t / int32_t | 同上 | `Layout<_32>` |
| S32S4S4S32 | int32_t / int4b_t / int4b_t / int32_t | 8x8x32, 16x8x32, 16x8x64 | `Layout<_32>` |
| S32S4U4S32 / U4S4 / U4U4 | ... | 同上 | `Layout<_32>` |
| S32U1U1S32 (AND/XOR) | int32_t / uint1b_t / uint1b_t / int32_t | 8x8x128, 16x8x128, 16x8x256 | `Layout<_32>` |

### ALayout / BLayout / CLayout 模式

SM80 的 layout 由几个可复用模板组成：

```
SM80_8x4   = Layout<Shape<Shape<_4,_8>,_1>, Stride<Stride<_8,_1>,_0>>
SM80_8x8_Row  = Layout<Shape<Shape<_4,_8>,_2>, Stride<Stride<_16,_1>,_8>>
SM80_8x16_Row = Layout<Shape<Shape<_4,_8>,_4>, Stride<Stride<_32,_1>,_8>>
SM80_16x8_Row = Layout<Shape<Shape<_4,_8>,Shape<_2,_2>>, Stride<Stride<_32,_1>,Stride<_16,_8>>>
```

不同 Shape_MNK 的指令通过这些 base layout 组合实现线程→寄存器→内存坐标的映射。

### SATURATE 变体

S8/S4 整数 MMA 有 `_SATURATE` 后缀变体，对应 PTX `.satfinite` 饱和模式（超过 int32 范围时钳位而非溢出）。

---

## 6. SM90 MMA 指令类型汇总 (`mma_traits_sm90.hpp`, `arch/mma_sm90.hpp`)

### SM90::MMA (mma.sync.aligned, 仅 fp64/complex)

| 指令 | Shape_MNK | ThrID |
|------|-----------|-------|
| `MMA_16x8x4_F64F64F64F64_TN` | 16x8x4 | `Layout<_32>` |
| `MMA_16x8x8_F64F64F64F64_TN` | 16x8x8 | `Layout<_32>` |
| `MMA_16x8x16_F64F64F64F64_TN` | 16x8x16 | `Layout<_32>` |
| `MMA_16x8x4_C64C64C64C64_TN` | 16x8x4 | `Layout<_32>` |
| `MMA_16x8x8_C64C64C64C64_TN` | 16x8x8 | `Layout<_32>` |
| `MMA_16x8x16_C64C64C64C64_TN` | 16x8x16 | `Layout<_32>` |

### SM90::GMMA (wgmma — warp-group MMA)

**命名规律**: `MMA_64xNxK_ValTypeDValTypeAValTypeB_SS/RS[_TN]`

- **SS** = Source-to-Source: 两个 warp-group 共享 A 和 B 的 SMEM 源
- **RS** = Register-to-Source: 每个 warp-group 独享自己的 A/B 源
- M 固定为 64，N 取值范围 8..256 (step 8/16)，K 取决于数据类型

| 家族 | Accum | A/B 类型 | K | N 范围 | KeyA/B 模式 |
|------|-------|---------|---|--------|------------|
| F16F16F16 | half | half/half | 16 | 8,16,32,64,96,128,192,256 | K/MN 可配置 |
| F32F16F16 | float | half/half | 16 | 同上 | K/MN 可配置 |
| F32BF16BF16 | float | bf16/bf16 | 16 | 同上 | K/MN 可配置 |
| F32TF32TF32 | float | tf32/tf32 | 8 | 同上 | TN only |
| S32S8S8 | int32 | s8/s8 | 32 | 8,16,32,64,96,128,192,256 | TN only |
| F32E4M3E4M3 | float | fp8_e4m3/fp8_e4m3 | 32 | 8..256 | TN only |
| F16E4M3E4M3 | half | fp8_e4m3/fp8_e4m3 | 32 | 8..256 | TN only |
| Mixed FP8 | float/half | e4m3*e5m2 / e5m2*e4m3 / e5m2*e5m2 | 32 | 8..256 | TN only |

**N 值详细列表**: 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 256

**SPARSE 变体**: 在 `mma_sm90_gmma_sparse.hpp` 中，K 长度翻倍（结构稀疏时 2x pruned → 有效密度=50%）

---

## 7. 使用模式

### 最简单的 SM80 MMA 调用

```cpp
// 1. 定义 MMA Atom
using MMA = MMA_Atom<SM80_16x8x8_F32F16F16F32_TN>;

// 2. 定义 TiledMMA
using TiledMma = TiledMMA<MMA,
    Layout<Shape<_2,_2,_1>>,   // thr_m=2, thr_n=2, thr_k=1
    Tile<_64,_64,_16>>;         // 总分块 M=64, N=64, K=16

// 3. 获取线程切片
TiledMma tiled_mma;
auto thr_mma = tiled_mma.get_slice(threadIdx.x);

// 4. 分区 Tensor (全局 → 每线程 fragment)
// thr_mma.partition_C(tC_g)   → tCr_t (本线程的 C fragment)
// thr_mma.partition_A(tA_g)   → tAr_t (本线程的 A fragment)
// thr_mma.partition_B(tB_g)   → tBr_t (本线程的 B fragment)

// 5. 执行 MMA
tiled_mma.call(tCr_t, tAr_t, tBr_t);  // C = A*B + C (3 参数版)
```

### TiledMMA 线程分块计算

```
Shape_MNK  = (_16, _8, _8)         // 单条指令 16x8x8
AtomLayoutMNK = (_2, _2, _1)       // thr_m=2, thr_n=2, thr_k=1
Tile          = (_64, _64, _16)    // 全局分块 64x64x16

参与线程数 = thr_m * thr_n * thr_k = 2*2*1 = 4 线程/warp
每线程 M 贡献 = Tile_M / (Shape_M * thr_m) = 64 / (16*2) = 2
每线程 N 贡献 = Tile_N / (Shape_N * thr_n) = 64 / (8*2)  = 4
```

### 从硬件指令追踪到 MMA_Atom Traits

以 SM80 F16→F32 为例，完整调用链：

```
用户代码: MMA_Atom<SM80_16x8x8_F32F16F16F32_TN>
  │ 继承 mma_traits_sm80.hpp:99 的 MMA_Traits 特化
  │ ThrID=Layout<_32>, ALayout=SM80_16x8_Row (+ custom reg layout)
  │
  └─ call() → mma_unpack()
       └─ SM80_16x8x8_F32F16F16F32_TN::fma(rD, rA, rB, rC)
            └─ __hmma_m16n8k8_f32_f16_f16_f32()  // PTX mma.sync
```
