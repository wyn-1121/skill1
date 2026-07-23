# CUTLASS 设计模式 → AscendC 接口翻译

> **目标**: 对每种 CUTLASS 核心设计模式，给出：
> 1. CUTLASS 源码骨架（精确行号）
> 2. AscendC 当前等价物（或注明缺失）
> 3. AscendC `impl/tensor_api` 的推荐写法
>
> **使用方式**: 写 `impl/tensor_api` 新接口时，对照本文找到对应的 CUTLASS 模式，直接参考翻译后的骨架。

---

## 模式 1: Atom + Tiled + Thr 三层架构

### 1.1 CUTLASS 的 Copy 三层

**第 1 层 — Copy_Atom**: 描述单指令的 (thread, value) → bit 映射
```cpp
// include/cute/atom/copy_atom.hpp:51-176
template <class... Args, class CopyInternalType>
struct Copy_Atom<Copy_Traits<Args...>, CopyInternalType>
  : Copy_Traits<Args...>
{
    using ThrID;          // 线程 ID 分布 Layout
    using ValLayoutSrc;   // (tid,vid) → 源坐标
    using ValLayoutDst;   // (tid,vid) → 目标坐标
    using NumValSrc;      // 单次 copy 的值数

    template <class TS, class SL, class TD, class DL>
    CUTE_HOST_DEVICE constexpr void
    call(Tensor<TS,SL> const& src, Tensor<TD,DL>& dst) const;  // :90
};
```

**第 2 层 — TiledCopy**: 将 Atom 分块到多线程 + 多步迭代
```cpp
// include/cute/atom/copy_atom.hpp:185-354
template <class Copy_Atom, class LayoutCopy_TV, class ShapeTiler_MN>
struct TiledCopy : Copy_Atom
{
    // 分区：输入 tensor → (Thr, FrgV, FrgX, RestM, RestN)
    auto tidfrg_S(STensor&&);   // :218
    auto tidfrg_D(DTensor&&);   // :239

    // 每线程切片
    auto get_slice(ThrIdx);     // :338   → ThrCopy
};
```

**第 3 层 — ThrCopy**: 回答"线程 #N 操作哪个子张量"
```cpp
// include/cute/atom/copy_atom.hpp:357-401
template <class TiledCopy, class ThrIdx>
struct ThrCopy
{
    auto partition_S(STensor&&);  // 源切片 :365
    auto partition_D(DTensor&&);  // 目标切片 :375
};
```

### 1.2 AscendC 当前状态

AscendC 只有第 1 层（CopyAtom），缺少第 2/3 层：

```cpp
// impl/tensor_api/atom/copy_atom_impl.h:52-70 — 仅此一层
template <typename... Args>
struct CopyAtom<CopyTraits<Args...>> : CopyTraits<Args...> {
    template <const TraitType& traits, typename... Params>
    void Call(const Params&... params) const;   // 直接执行，无分块
};
```

### 1.3 AscendC 推荐写法

```cpp
// ===== 新增文件: impl/tensor_api/atom/tiled_copy_atom.h =====

namespace AscendC::Te {

// --- TiledCopyAtom: 为 CopyAtom 添加线程分块抽象 ---
// 对应 CUTLASS 的 TiledCopy
template <typename CopyAtomType,
          typename LayoutCopyTV,    // CopyAtom 的 (tid,vid) 映射
          typename ShapeTilerMN>    // MN 分块形状（如 MakeShape(M,N)）
struct TiledCopyAtom : CopyAtomType
{
    using AtomType   = CopyAtomType;
    using TilerType  = ShapeTilerMN;
    using TVLayoutType = LayoutCopyTV;

    // 将源 tensor 分区为 (线程, 值, K方向, M方向, N方向)
    // 对应 CUTLASS tidfrg_S
    template <typename SrcTensor>
    __aicore__ inline constexpr auto
    TidFrgSrc(SrcTensor&& srcTensor) const
    {
        // 1. 按 Thr 维度切分 srcTensor
        // 2. 按 Atom 的 ValLayout 切分 value 方向
        // 3. 按 Tiler 切分 MN 迭代方向
        // 返回 Tensor with layout ((Thr, Val, KrI), (MrI, NrI))
    }

    template <typename DstTensor>
    __aicore__ inline constexpr auto
    TidFrgDst(DstTensor&& dstTensor) const;

    // 获取单线程切片 → ThrCopyAtom
    template <uint32_t ThrIdx>
    __aicore__ inline constexpr auto
    GetSlice() const
    {
        return ThrCopyAtom<TiledCopyAtom, ThrIdx>{*this};
    }
};

// --- ThrCopyAtom: 每线程的 copy 切片 ---
// 对应 CUTLASS 的 ThrCopy
template <typename TiledCopyType, uint32_t ThrIdx>
struct ThrCopyAtom
{
    TiledCopyType tiledCopy_;

    // 从全局 tensor 提取本线程的 fragment
    // 对应 CUTLASS partition_S
    template <typename SrcTensor>
    __aicore__ inline constexpr auto
    PartitionSrc(SrcTensor&& srcTensor) const;

    template <typename DstTensor>
    __aicore__ inline constexpr auto
    PartitionDst(DstTensor&& dstTensor) const;
};

} // namespace AscendC::Te
```

### 1.4 CUTLASS 的 MMA 三层 — 同样的模式

```
MMA_Atom (mma_atom.hpp:48)        → 单条 MMA 指令的 (tid,vid)→(m,n,k) 映射
  ↓
TiledMMA (mma_atom.hpp:208)       → 多线程 + MNK 排列
  ↓
ThrMMA  (mma_atom.hpp:460)        → 每线程 fragment 管理
```

AscendC MmadAtom 同样缺后两层。推荐写法与 Copy 完全对称：

```cpp
// ===== 新增文件: impl/tensor_api/atom/tiled_mmad_atom.h =====

template <typename MmadAtomType, typename AtomLayoutMNK>
struct TiledMmadAtom : MmadAtomType
{
    auto ThrFrgC(CTensor&&);
    auto ThrFrgA(ATensor&&);
    auto ThrFrgB(BTensor&&);

    template <uint32_t ThrIdx>
    auto GetSlice() const → ThrMmadAtom;

    // Fragment 管理（CUTLASS 的 make_fragment_C/A/B）
    // 自动推导 L0 buffer 的 shape + stride
    auto MakeFragmentC(CTensor&&) const;
    auto MakeFragmentA(ATensor&&) const;
    auto MakeFragmentB(BTensor&&) const;
};
```

---

## 模式 2: 工厂函数（Factory）

### 2.1 CUTLASS 的 `make_tiled_copy_A/B/C` 模式

CUTLASS 最精巧的设计：**Copy Atom 不知道 MMA 的存在，但工厂函数自动推导分块参数**。

```cpp
// 用户侧:
auto tiled_copy_A = make_tiled_copy_A(
    Copy_Atom<SM90_TMA_LOAD, float>{},  // 任意 Copy_Atom
    tiled_mma                           // 任意 TiledMma
);
// make_tiled_copy_A 内部:
// 1. 从 TiledMma::get_layoutA_TV() 推导 LayoutCopy_TV
// 2. 从 TiledMma::tile_size_mnk<0,2>() 推导 ShapeTiler_MN (M×K 方向)
// 3. 返回 TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN>
```

**关键**: Copy 不需要知道 MMA 的内部结构，只需要访问 MMA 的两个 getter。

### 2.2 AscendC 当前状态

无。用户手动对齐 CopyAtom 参数和 L1/L0A/L0B 的 shape。

### 2.3 AscendC 推荐写法

```cpp
// ===== 新增文件: impl/tensor_api/algorithm/make_tiled.h =====

namespace AscendC::Te {

// 自动为 A 矩阵创建匹配 MMA 的 TiledCopyAtom
template <typename CopyOp, typename TiledMmad>
__aicore__ inline constexpr auto
MakeTiledCopyA(CopyOp copyOp, TiledMmad tiledMmad)
{
    // 从 TiledMmad 提取:
    //   LayoutCopyTV = TiledMmad::GetLayoutA_TV()  // A 的 (tid,vid)→(m,k) 映射
    //   ShapeTilerMN = (TiledMmad::TileSizeM, TiledMmad::TileSizeK)
    // 返回: TiledCopyAtom<CopyOp, LayoutCopyTV, ShapeTilerMN>
}

template <typename CopyOp, typename TiledMmad>
__aicore__ inline constexpr auto
MakeTiledCopyB(CopyOp copyOp, TiledMmad tiledMmad);
// LayoutCopyTV = TiledMmad::GetLayoutB_TV()  // (tid,vid)→(n,k)
// ShapeTilerMN = (TiledMmad::TileSizeN, TiledMmad::TileSizeK)

template <typename CopyOp, typename TiledMmad>
__aicore__ inline constexpr auto
MakeTiledCopyC(CopyOp copyOp, TiledMmad tiledMmad);
// LayoutCopyTV = TiledMmad::GetLayoutC_TV()  // (tid,vid)→(m,n)
// ShapeTilerMN = (TiledMmad::TileSizeM, TiledMmad::TileSizeN)

} // namespace AscendC::Te
```

---

## 模式 3: Pipeline 生产者-消费者

### 3.1 CUTLASS 的 PipelineTmaAsync

```cpp
// include/cutlass/pipeline/sm90_pipeline.hpp:270-642
template <int Stages_>
class PipelineTmaAsync
{
    // 每 stage 一对 barrier
    struct SharedStorage {
        FullBarrier  full_barrier_[Stages];   // :281 — 数据就绪
        EmptyBarrier empty_barrier_[Stages];  // :282 — stage 可复用
    };

    // 阶段状态自动管理
    PipelineState state;  // :171 — index + phase + count

    // === Producer ===
    ProducerToken producer_try_acquire(state, skip_wait=false);  // :420
    void          producer_acquire(state);                       // :425
    void          producer_commit(state, bytes);                 // :435
    void          producer_expect_transaction(state, bytes);     // :462
    void          producer_tail(state);                          // :448

    // === Consumer ===
    ConsumerToken consumer_try_wait(state, skip_wait=false);    // :470
    void          consumer_wait(state);                          // :480
    void          consumer_release(state);                       // :490
};
```

### 3.2 AscendC 当前状态

只有底层 `PipeBarrier`，无高级抽象。

### 3.3 AscendC 推荐写法

```cpp
// ===== 新增文件: impl/tensor_api/algorithm/pipeline.h =====

namespace AscendC::Te {

template <int Stages>
struct PipelineState {
    int      index_ = 0;
    uint32_t phase_ = 0;
    uint32_t count_ = 0;

    int      Index() const;
    uint32_t Phase() const;
    void     Advance();  // index++ → 到 Stages 时 flip phase
};

template <int Stages>
struct Pipeline
{
    PipelineState state_;

    // === Producer (对应 PIPE_MTE2) ===
    void ProducerAcquire();   // 等待当前 stage 可写入
    void ProducerCommit();    // 通知数据就绪
    void ProducerTail();      // 排空所有 stage

    // === Consumer (对应 PIPE_M) ===
    void ConsumerWait();      // 等待当前 stage 数据就绪
    void ConsumerRelease();   // 释放当前 stage
};

} // namespace AscendC::Te
```

---

## 模式 4: Visitor — Epilogue Fusion

### 4.1 CUTLASS 的 FusionCallbacks

```cpp
// include/cutlass/epilogue/fusion/sm90_visitor_*.hpp
// Visitor 模式分离 load → compute → store

struct EpilogueVisitor {
    // 三个阶段的 operator():
    auto operator()(LoadStage  load);    // TMA Load C → SMEM → RF
    auto operator()(ComputeStage comp);   // Bias/Scale/Activation fusion
    auto operator()(StoreStage  store);   // RF → SMEM → TMA Store D
};

// 链式组合:
using Epilogue = FusionCallbacks<
    Policy,
    ScaledAcc<D, Accum, Scalar>,         // D = α * accum
    BiasAdd<ElementBias>,                // D += bias
    Activation<GELU>                     // D = gelu(D)
>;
```

### 4.2 AscendC 当前状态

无。用户手动编写 Mmad 后的 Vector 操作序列。

### 4.3 AscendC 推荐写法

```cpp
// ===== 新增文件: impl/tensor_api/algorithm/epilogue.h =====

namespace AscendC::Te {

// 基础操作 trait
template <typename DstType>
struct LinearCombination {
    float alpha = 1.0f;
    float beta  = 0.0f;

    template <typename Dst, typename Acc, typename Src>
    __aicore__ inline void operator()(Dst& d, const Acc& acc, const Src& c) const;
};

template <typename BiasType>
struct BiasAdd {
    template <typename Dst, typename Bias>
    __aicore__ inline void operator()(Dst& d, const Bias& bias) const;
};

template <template<typename> class ActivationOp>
struct Activation {
    template <typename Dst>
    __aicore__ inline void operator()(Dst& d) const;
};

// Epilogue Builder — 链式组合
template <typename... FusionOps>
struct EpilogueBuilder : FusionOps...
{
    template <typename DstTensor, typename AccTensor, typename CTensor,
              typename... ExtraArgs>
    __aicore__ inline void Run(DstTensor& d, AccTensor& acc, CTensor& c,
                                ExtraArgs&... args) const;
};

// 工厂函数
template <typename... Ops>
__aicore__ inline constexpr auto MakeEpilogue(Ops&&... ops)
    → EpilogueBuilder<Ops...>;

} // namespace AscendC::Te
```

### 使用示例

```cpp
auto epilogue = MakeEpilogue(
    LinearCombination<float>{/*alpha=*/1.0f, /*beta=*/0.0f},
    BiasAdd<float>{},
    Activation<ReluOp>{}
);

epilogue.Run(dst_gm, acc_l0c, c_gm, bias_tensor);
```

---

## 模式使用优先级

| # | 模式 | 复杂代码减量 | 正确性收益 | 推荐先做 |
|---|------|------------|-----------|---------|
| 1 | TiledCopy + ThrCopy 三层 | 高（消除手动分块） | 高（不会错配 MMA 分块） | ✅ P0 |
| 2 | TiledMmad + Fragment 管理 | 高（消除手动 L0 buffer 声明） | 高（shape 自推导） | ✅ P0 |
| 3 | 工厂函数 make_tiled_copy_A/B/C | 高（一行替代多行） | 极高（零错配） | ✅ P0 |
| 4 | Pipeline 抽象 | 中（简化 barrier 管理） | 中（减少死锁） | P1 |
| 5 | Epilogue Builder | 中（简化后处理） | 中（操作顺序正确） | P1 |
| 6 | GEMM Kernel Builder | 极高（一个 Builder 替代整个 kernel） | 高 | P2 |
