# Optimization Strategies

## Overview

优化策略库定义了所有可用的优化策略，按优先级 (P0/P1/P2) 分类。

---

## P0 策略（必须实现）

### 1. TiledCopy 抽象

**目标**: 为 CopyAtom 添加线程分块抽象

**CUTLASS 参照**: `include/cute/atom/copy_atom.hpp:188`

#### CUTLASS 架构

```
Copy_Atom<Copy_Traits<CopyOp, Args...>, ValType>    (:48)
  └── TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN>    (:188)
        └── ThrCopy (每线程切片, :358)
```

**Copy_Traits 概念** (`atom/copy_traits.hpp:40-58`):
```cpp
// 每个 Copy_Traits 特化必须定义:
using ThrID     = ...;  // (thread_idx) -> 逻辑线程 ID
using SrcLayout = ...;  // (src-thr, src-val) -> bit offset
using DstLayout = ...;  // (dst-thr, dst-val) -> bit offset
using RefLayout = ...;  // (ref-thr, ref-val) -> bit offset
```

**TiledCopy 关键方法** (`:221-352`):
```cpp
auto tiled_copy = make_tiled_copy_A(Copy_Atom<...>{}, tiled_mma);
auto thr_copy = tiled_copy.get_slice(thread_idx);
auto src = thr_copy.partition_S(src_tensor);
auto dst = thr_copy.partition_D(dst_tensor);
```

#### AscendC 现状

- CopyAtom 是单层架构，没有 TiledCopy
- 没有线程级分区
- 没有自动匹配 MMA 的 copy

#### 实现方案

```cpp
// 新增文件: impl/tensor_api/atom/tiled_copy_impl.h

template <class CopyAtom_, class LayoutCopy_TV, class ShapeTiler_MN>
struct TiledCopy : CopyAtom_ {
    // 线程切片
    auto get_slice(int thread_idx) const;
    
    // 自动匹配 MMA
    template <class TiledMMA>
    friend auto make_tiled_copy_A(CopyAtom_ atom, TiledMMA mma);
    
    template <class TiledMMA>
    friend auto make_tiled_copy_B(CopyAtom_ atom, TiledMMA mma);
    
    template <class TiledMMA>
    friend auto make_tiled_copy_C(CopyAtom_ atom, TiledMMA mma);
};

// 线程切片结构
template <class TiledCopy>
struct ThrCopy {
    auto partition_S(Tensor src);
    auto partition_D(Tensor dst);
    auto partition_P(Tensor pred);
    
    auto retile_S(Tensor src, Shape new_shape);
    auto retile_D(Tensor dst, Shape new_shape);
};
```

---

### 2. TiledMmad 抽象

**目标**: 为 MmadAtom 添加线程分块抽象

**CUTLASS 参照**: `include/cute/atom/mma_atom.hpp`

#### CUTLASS 架构

```
MMA_Atom<MMA_Traits<Op, Args...>>
  └── TiledMMA<MMA_Atom, AtomLayoutMNK, PermutationMNK>
        └── ThrMMA (每线程切片)
```

**关键方法**:
```cpp
auto tiled_mma = make_tiled_mma(
    MMA_Atom<SM80_16x8x8_F32F32F32F32_TN>{},
    Layout<Shape<_2,_2,_1>>{},  // thread layout
    Tile<_64,_64,_16>{}        // tile size
);

auto thr_mma = tiled_mma.get_slice(thread_idx);
auto frag_C = thr_mma.partition_fragment_C(acc_tensor);
auto frag_A = thr_mma.partition_fragment_A(src_A);
auto frag_B = thr_mma.partition_fragment_B(src_B);

// Fragment 管理
auto c_frag = make_fragment_C(tiled_mma);
cute::gemm(tiled_mma, c_frag, a_frag, b_frag);
```

#### AscendC 现状

- MmadAtom 是单层架构
- 没有 Fragment 管理
- K 累加需要手动管理

#### 实现方案

```cpp
// 新增文件: impl/tensor_api/atom/tiled_mmad_impl.h

template <class MmadAtom_, class AtomLayoutMNK, class PermutationMNK>
struct TiledMmad : MmadAtom_ {
    auto get_slice(int thread_idx) const;
    
    // Fragment 管理
    auto make_fragment_C(Tensor acc);
    auto make_fragment_A(Tensor src);
    auto make_fragment_B(Tensor src);
};

// Fragment 类型
template <class TiledMmad>
struct Fragment {
    // 自动管理大小和对齐
    static constexpr int size = ...;
    static constexpr int alignment = ...;
    
    // K 累加自动管理
    void clear();  // 初始化
    void accumulate(TiledMmad mma, Fragment A, Fragment B);  // 累加
};
```

---

### 3. K 累加自动管理

**目标**: 封装 K 分块循环 + cmatrixInitVal 逻辑

**CUTLASS 参照**: `gemm()` 算法

#### CUTLASS 模式

```cpp
// CUTLASS gemm() 自动管理 K 累加
cute::gemm(tiled_mma, frag_C, frag_A, frag_B);
// 自动处理首次/后续累加
```

#### AscendC 现状

```cpp
// 手动管理 K 累加
for (int k_step = 0; k_step < K; k_step += K_BLOCK) {
    // 首次: 初始化 C 矩阵
    Mmad(atom.with(MmadParams{M, N, K_BLOCK, 0, true}),
         l0CTensor, l0ATensor, l0BTensor, bias);
    
    // 后续: 累加
    Mmad(atom.with(MmadParams{M, N, K_BLOCK, 0, false}),
         l0CTensor, l0ATensor, l0BTensor);
}
```

#### 实现方案

```cpp
// 新增文件: impl/tensor_api/algorithm/gemm_runner.h

struct GemmRunner {
    // 配置
    int M, N, K;
    int blockK;
    bool has_bias;
    
    // 运行 GEMM
    void run(TiledMmad mmad, Fragment C, Fragment A, Fragment B);
    
    // 自动 K 分块
    template <int BlockK>
    void run_with_block_size(TiledMmad mmad, Fragment C, Fragment A, Fragment B);
};

// 简化用户代码
// 优化前: 10 行手写 K 循环
// 优化后: 3 行
GemmRunner runner{M, N, K};
runner.run(mmad, c_frag, a_frag, b_frag);
```

---

### 4. make_tiled_copy_A/B/C 工厂函数

**目标**: 自动匹配 MMA 的 CopyAtom 工厂

**CUTLASS 参照**: `include/cute/atom/copy_atom.hpp`

#### CUTLASS 模式

```cpp
auto tiled_copy_A = make_tiled_copy_A(copy_atom, tiled_mma);
auto tiled_copy_B = make_tiled_copy_B(copy_atom, tiled_mma);
auto tiled_copy_C = make_tiled_copy_C(copy_atom, tiled_mma);
// 自动从 TiledMMA 推导 TiledCopy 的 Shape
```

#### 实现方案

```cpp
// 新增: 继承到 impl/tensor_api/atom/tiled_copy.h

template <class CopyAtom, class TiledMMA>
auto make_tiled_copy_A(CopyAtom atom, TiledMMA mma) {
    // 从 TiledMMA 的 ALayout 推导 Copy 的 ShapeTiler_MN
    auto atom_layout = make_layout(mma.get_atom_layout_A());
    auto tile_shape = mma.get_tile_shape();
    return TiledCopy<CopyAtom, decltype(atom_layout), decltype(tile_shape)>{};
}

template <class CopyAtom, class TiledMMA>
auto make_tiled_copy_B(CopyAtom atom, TiledMMA mma) {
    // 从 TiledMMA 的 BLayout 推导
}

template <class CopyAtom, class TiledMMA>
auto make_tiled_copy_C(CopyAtom atom, TiledMMA mma) {
    // 从 TiledMMA 的 CLayout 推导
}
```

---

## P1 策略（重要）

### 5. Pipeline 抽象

**目标**: 阶段管理 + producer/consumer API

**CUTLASS 参照**: `include/cutlass/pipeline/sm90_pipeline.hpp`

#### 实现方案

```cpp
// 新增文件: impl/tensor_api/algorithm/pipeline.h

template <int Stages>
struct Pipeline {
    using State = PipelineState<Stages>;
    
    // Producer
    auto producer_acquire();
    void producer_commit(int bytes);
    
    // Consumer
    void consumer_wait();
    void consumer_release();
    
    // 状态
    auto state();
    void advance();
};

struct PipelineState<Stages> {
    int index;
    int phase;
    
    void advance();
    int count();
};
```

### 6. Epilogue Builder

**目标**: 覆盖 LinearCombination, Bias, ReLU/GELU

**CUTLASS 参照**: `include/cutlass/epilogue/fusion/`

#### 实现方案

```cpp
// 新增文件: impl/tensor_api/algorithm/epilogue.h

template <class FusionOp>
struct Epilogue {
    // 加载 C
    void load(Tensor c);
    
    // 计算: D = alpha * C + beta * D + bias
    void compute(Tensor d, Tensor c);
    
    // 存储
    void store(Tensor d);
};

// Fusion 操作
struct LinearCombination<ElementD, ElementAccum, ElementSrc, ElementScalar> {
    static constexpr float alpha = 1.0f;
    static constexpr float beta = 0.0f;
};

struct BiasReLU {
    void apply(Tensor d, Tensor bias);
};

// 链式 API
MakeEpilogue<LinearCombination<float, float, float, float>>()
    .with_alpha(1.0f)
    .with_beta(0.0f)
    .build();
```

---

## P2 策略（可选）

### 8. Layout 代数扩展

**目标**: 补充 CUTLASS 中有的 Layout 操作

**CUTLASS 参照**: `include/cute/layout.hpp`

#### 需要补充的操作

| 操作 | CUTLASS | 说明 |
|------|---------|------|
| `composition(a, b)` | `layout.hpp:1136` | Layout 复合 |
| `coalesce(layout)` | `layout.hpp:868` | 合并 mode |
| `filter(layout)` | `layout.hpp:937` | 过滤 stride-0 |
| `flatten/unflatten` | `layout.hpp:532/544` | 展平/恢复 |
| `complement(layout)` | `layout.hpp:1241` | 补 Layout |
| `right_inverse` | `layout.hpp:1265` | 右逆 |

### 9. Swizzle 支持

**目标**: 提供 Bank Conflict 避免的 Swizzle 模式

**CUTLASS 参照**: `Swizzle<B,M,S>` + `SwizzleLayout`

#### 实现方案

```cpp
template <int B, int M, int S>
struct Swizzle {
    static constexpr int num_bits = B;
    static constexpr int num_vals = 1 << M;
    static constexpr int num_strip = S;
    
    // Swizzle 布局
    using SwizzleLayout = Layout<...>;
    
    // 应用 Swizzle
    auto apply(Coord coord);
    auto inverse(Coord coord);
};
```

---

## 策略组合

### 推荐路径

```
路线 1: 快速见效
  1. TiledCopy 抽象 (P0)
  2. K 累加自动管理 (P0)
  → 预估提升: 30-40%

路线 2: 全面优化
  1. TiledCopy 抽象 (P0)
  2. TiledMmad 抽象 (P0)
  3. K 累加自动管理 (P0)
  4. Pipeline 抽象 (P1)
  → 预估提升: 50-70%

路线 3: 极致性能
  1-4. 全部 P0 策略
  5-7. 全部 P1 策略
  8-9. 全部 P2 策略
  → 预估提升: 70-90%
```

### 依赖关系

```
TiledCopy ← depends on CopyAtom
TiledMmad ← depends on MmadAtom
make_tiled_copy_A/B/C ← depends on TiledCopy + TiledMmad
GemmRunner ← depends on TiledCopy + TiledMmad
Pipeline ← independent
EpilogueBuilder ← independent
Layout extension ← independent
```
