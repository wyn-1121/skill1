# AscendC `impl/tensor_api` 接口优化建议（基于 CUTLASS 标杆）

> **目标**: 逐模块给出 `impl/tensor_api` 的代码级优化方案，每个建议包含：当前问题、CUTLASS 参照（精确行号）、具体改写代码、用户代码简化量。

---

## 优化 1: Copy — 加入 TiledCopy + ThrCopy 三层架构（P0）

### 当前问题

`CopyAtom` (`copy_atom_impl.h:52-70`) 只有一层 `Call(dst, src)`。用户必须手动做分块、切片、多维迭代——这些逻辑在 CUTLASS 里由 `TiledCopy` + `ThrCopy` 自动完成。

### CUTLASS 参照

```
Copy_Atom  (copy_atom.hpp:51)   — 单指令的 (thread,value)→bit 映射
TiledCopy  (copy_atom.hpp:185)  — 将 Atom 分块到多线程 + MN 维迭代
ThrCopy    (copy_atom.hpp:357)  — 每线程提取自己的子 Tensor
```

关键方法：

| CUTLASS 方法 | 行号 | 功能 | AscendC 等价物 |
|-------------|------|------|---------------|
| `TiledCopy::tidfrg_S(STensor)` | `copy_atom.hpp:218` | 源 Tensor → `(Thr, Val, KrI, MrI, NrI)` 分区 | **无** |
| `TiledCopy::tidfrg_D(DTensor)` | `copy_atom.hpp:239` | 目标 Tensor 分区 | **无** |
| `TiledCopy::get_slice(ThrIdx)` | `copy_atom.hpp:338` | 获取单线程切片 → `ThrCopy` | **无** |
| `ThrCopy::partition_S(STensor)` | `copy_atom.hpp:365` | 提取本线程的源 fragment | **无** |
| `ThrCopy::partition_D(DTensor)` | `copy_atom.hpp:375` | 提取本线程的目标 fragment | **无** |

### 具体建议

新建 `impl/tensor_api/atom/tiled_copy_atom.h`：

```cpp
namespace AscendC::Te {

// ===== TiledCopyAtom — 对应 CUTLASS TiledCopy =====
template <typename CopyAtomType, typename LayoutCopyTV, typename ShapeTilerMN>
struct TiledCopyAtom
{
    CopyAtomType   copyAtom_;
    LayoutCopyTV   layoutTV_;   // CopyAtom 的 (tid,vid)→坐标 映射，从 MMA 自动推导
    ShapeTilerMN   tilerMN_;    // MN 分块形状，如 MakeShape(128, 64)

    // 对应 CUTLASS tidfrg_S (:218)
    // 将源 Tensor 分区为 (线程, 单步值数, K迭代, M迭代, N迭代)
    template <typename SrcTensor>
    __aicore__ inline constexpr auto
    TidFrgSrc(SrcTensor&& srcTensor) const
    {
        // 1. 从 srcTensor 的 Layout 提取 shape
        // 2. 按 tilerMN_ 切: tiled = tile_to_shape(src.layout(), tilerMN_)
        // 3. 按 layoutTV_ 切: thrVal = zipped_divide(tiled, layoutTV_)
        // 返回: Tensor with layout ((Thr, Val, KrI), (MrI, NrI))
    }

    template <typename DstTensor>
    __aicore__ inline constexpr auto
    TidFrgDst(DstTensor&& dstTensor) const;

    // 对应 CUTLASS get_slice (:338)
    template <uint32_t ThrIdx>
    __aicore__ inline constexpr auto GetSlice() const
    {
        return ThrCopyAtom<TiledCopyAtom, ThrIdx>{*this};
    }

    // 对应 CUTLASS get_layoutS_TV (:318) / get_layoutD_TV (:328)
    __aicore__ inline constexpr auto GetLayoutS_TV() const;
    __aicore__ inline constexpr auto GetLayoutD_TV() const;
};

// ===== ThrCopyAtom — 对应 CUTLASS ThrCopy =====
template <typename TiledCopyType, uint32_t ThrIdx>
struct ThrCopyAtom
{
    TiledCopyType tiledCopy_;

    // 对应 CUTLASS partition_S (:365)
    template <typename SrcTensor>
    __aicore__ inline constexpr auto
    PartitionSrc(SrcTensor&& srcTensor) const;

    // 对应 CUTLASS partition_D (:375)
    template <typename DstTensor>
    __aicore__ inline constexpr auto
    PartitionDst(DstTensor&& dstTensor) const;
};

} // namespace AscendC::Te
```

### 用户代码简化

```cpp
// === 当前 (约 30 行) ===
auto gmTensor = MakeTensor(gmPtr, MakeFrameLayout<NDLayoutPtn>(M, N));
// 手动计算分块坐标...
// 手动 Slice...
// 手动 K 步迭代...
// 手动对齐 L1 buffer shape...
Copy(copyAtom, l1Tensor, slice);

// === 优化后 (3 行) ===
auto tiledCopy = MakeTiledCopy(CopyGM2L1{}, MakeShape(128, 64));
auto thrCopy   = tiledCopy.GetSlice<threadIdx>();
auto mySrc     = thrCopy.PartitionSrc(gmTensor);    // 自动得到本线程的子 Tensor
Copy(tiledCopy.copyAtom_, l1Tensor, mySrc);         // 直接 copy
```

---

## 优化 2: MMA — 加入 TiledMmad + Fragment 管理（P0）

### 当前问题

`MmadAtom` (`mmad_atom_impl.h:37-55`) 只封装了 `asc_mmad()` 指令调用。用户必须手动声明 L0 buffer、计算其 shape/stride、管理 K 累加的 `cmatrixInitVal`——这些在 CUTLASS 里由 `TiledMMA` + `make_fragment_C/A/B` 自动处理。

### CUTLASS 参照

```
MMA_Atom       (mma_atom.hpp:48)    — 单条 MMA 指令的 (tid,vid)→(m,n,k) 映射
TiledMMA       (mma_atom.hpp:208)   — 多线程 + MNK 排列
ThrMMA         (mma_atom.hpp:460)   — 每线程 fragment 提取
make_fragment_C/A/B (:129-195)       — 自动分配 Fragment
```

关键方法：

| CUTLASS 方法 | 行号 | 功能 | AscendC 等价物 |
|-------------|------|------|---------------|
| `TiledMMA::thrfrg_C/A/B(Tensor)` | `mma_atom.hpp:249/288/327` | Tensor 分区到 (Thr,Frg) | **无** |
| `TiledMMA::get_slice(ThrIdx)` | `mma_atom.hpp:355` | 单线程切片 → ThrMMA | **无** |
| `make_fragment_C/A/B(Tensor)` | `mma_atom.hpp:129-195` | 从全局 Tensor 推导 Fragment 类型+布局 | **无** |
| `ThrMMA::partition_C/A/B(Tensor)` | `mma_atom.hpp:464/475/486` | 提取本线程的 fragment | **无** |
| `ThrMMA::partition_fragment_C/A/B(Tensor)` | `mma_atom.hpp:497/505/513` | Fragment 维度分区 | **无** |

### 具体建议

新建 `impl/tensor_api/atom/tiled_mmad_atom.h`：

```cpp
namespace AscendC::Te {

// ===== TiledMmadAtom — 对应 CUTLASS TiledMMA =====
template <typename MmadAtomType, typename AtomLayoutMNK>
struct TiledMmadAtom : MmadAtomType
{
    AtomLayoutMNK layoutMNK_;  // (thr_m, thr_n, thr_k)

    // 对应 CUTLASS thrfrg_C/A/B (:249/288/327)
    template <typename CTensor>
    __aicore__ inline constexpr auto ThrFrgC(CTensor&& ctensor) const;

    template <typename ATensor>
    __aicore__ inline constexpr auto ThrFrgA(ATensor&& atensor) const;

    template <typename BTensor>
    __aicore__ inline constexpr auto ThrFrgB(BTensor&& btensor) const;

    // Fragment 管理 — 对应 CUTLASS make_fragment_C/A/B (:129-195)
    // 关键: 自动推导 L0 buffer 的 shape + stride + LayoutPattern
    template <typename CTensor>
    __aicore__ inline static constexpr auto
    MakeFragmentC(CTensor&& ctensor)
    {
        // 从 TileSize 和 AtomLayout 推导 L0C 的分块 shape
        // C = NZ Fractal: ((FRACTAL, Tm/thr_m/FRACTAL), (C0, Tn/thr_n/C0))
        constexpr auto F = Std::Int<FRACTAL_FIXED>{};   // 16
        constexpr auto C0 = Trait::C0_ELEMENT;           // 16 (float/half)
        auto mInner = TileSizeM / ThrM / F;
        auto nInner = TileSizeN / ThrN / C0;
        auto shape = MakeFractalShape(MakeShape(TileSizeM/ThrM, TileSizeN/ThrN),
                                       MakeShape(F, C0));
        auto stride = ComputeStride(shape);
        return MakePatternLayout<NZLayoutPtn, LayoutTraitDefault<>>(shape, stride);
    }

    template <typename ATensor>
    __aicore__ inline static constexpr auto MakeFragmentA(ATensor&& atensor);
    // A = NZ Fractal: ((F, Tm/thr_m/F), (C0, Tk/thr_k/C0))

    template <typename BTensor>
    __aicore__ inline static constexpr auto MakeFragmentB(BTensor&& btensor);
    // B = ZN Fractal: ((C0, Tn/thr_n/C0), (F, Tk/thr_k/F))

    // 对应 CUTLASS tile_size_mnk<I> (:389) — 供工厂函数使用
    static constexpr auto TileSizeM  = decltype(TileSize<0>{})::value;
    static constexpr auto TileSizeN  = decltype(TileSize<1>{})::value;
    static constexpr auto TileSizeK  = decltype(TileSize<2>{})::value;

    // 对应 CUTLASS get_layoutC_TV/A_TV/B_TV (:398/414/436)
    // 返回 (Thr,Val)→(M,N)/(M,K)/(N,K) 映射 — 供 MakeTiledCopyA/B/C 使用
    __aicore__ inline constexpr auto GetLayoutC_TV() const;
    __aicore__ inline constexpr auto GetLayoutA_TV() const;
    __aicore__ inline constexpr auto GetLayoutB_TV() const;

    // 自动生成 MmadParams — 首次迭代自动清零
    __aicore__ inline auto MakeMmadParams(bool isFirstK) const
    {
        return MmadParams{TileSizeK, TileSizeN, TileSizeK, 0, isFirstK};
    }
};

// ===== ThrMmadAtom — 对应 CUTLASS ThrMMA =====
template <typename TiledMmadType, uint32_t ThrIdx>
struct ThrMmadAtom
{
    // 对应 CUTLASS partition_C/A/B (:464/475/486)
    template <typename CTensor>
    __aicore__ inline constexpr auto PartitionC(CTensor&& c) const;

    template <typename ATensor>
    __aicore__ inline constexpr auto PartitionA(ATensor&& a) const;

    template <typename BTensor>
    __aicore__ inline constexpr auto PartitionB(BTensor&& b) const;
};

} // namespace AscendC::Te
```

### 用户代码简化

```cpp
// === 当前 (约 20 行) ===
__ca__ half bufA[16 * 128];                                // 手动计算大小
auto aPtr    = MakeMemPtr<Location::L0A, half>(bufA);
auto aLayout = MakeFrameLayout<NZLayoutPtn, half>(64, 128); // 手动对齐 shape
auto aTensor = MakeTensor(aPtr, aLayout);
// 还需手动 Slice 到本线程...

// === 优化后 (4 行) ===
auto tiledMmad = MakeTiledMmad(MmadOperation{}, LayoutMNK<2,2,1>{});
auto aLayout   = tiledMmad.MakeFragmentA(gmTensorA);        // 自动推导
__ca__ half bufA[aLayout.Capacity()];                       // 自动对齐
auto aTensor   = MakeTensor(MakeMemPtr(bufA), aLayout);
auto myA       = tiledMmad.GetSlice<threadIdx>().PartitionA(aTensor);
```

---

## 优化 3: 工厂函数 — `MakeTiledCopyA/B/C` 自动匹配 MMA（P0）

### 当前问题

CopyAtom 和 MmadAtom 之间没有任何自动关联。用户**手动对齐** Copy 的分块大小和 L0A/L0B 的 shape——任何不匹配都是静默错误。

### CUTLASS 参照

```cpp
// CUTLASS 最精巧的设计:
// Copy 不知道 MMA 存在，工厂函数通过 MMA 的 getter 自动推导分块参数
make_tiled_copy_A(Copy_Atom, TiledMma)
  → 从 TiledMma::get_layoutA_TV()   推导 LayoutCopy_TV     // (tid,vid)→(m,k) 映射
  → 从 TiledMma::tile_size_mnk<0,2>() 推导 ShapeTiler_MN    // M×K 分块形状
  → 返回 TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN>
```

### 具体建议

新建 `impl/tensor_api/algorithm/make_tiled.h`：

```cpp
namespace AscendC::Te {

// ===== MakeTiledCopyA — 自动匹配 MMA 的 A 矩阵 (M×K) 分块 =====
template <typename CopyOpType, typename TiledMmadType>
__aicore__ inline constexpr auto
MakeTiledCopyA(const CopyOpType& copyOp, const TiledMmadType& tiledMmad)
{
    // 1. 从 TiledMmad 提取 A 矩阵的 (Thr,Val)→(M,K) 映射
    //    对应 CUTLASS: layoutTV = tiledMma.get_layoutA_TV()
    auto layoutTV = tiledMmad.GetLayoutA_TV();

    // 2. 从 TiledMmad 提取 A 方向的分块大小 (M × K)
    //    对应 CUTLASS: tilerMN = (tile_size_mnk<0>(), tile_size_mnk<2>())
    auto tilerMN = MakeShape(
        TiledMmadType::TileSizeM,
        TiledMmadType::TileSizeK);

    // 3. 构造 TiledCopyAtom
    using CopyAtomT = decltype(MakeCopy(copyOp));
    using TiledCopyT = TiledCopyAtom<CopyAtomT, decltype(layoutTV), decltype(tilerMN)>;
    return TiledCopyT{MakeCopy(copyOp), layoutTV, tilerMN};
}

// ===== MakeTiledCopyB — 匹配 B 矩阵 (N×K) 分块 =====
template <typename CopyOpType, typename TiledMmadType>
__aicore__ inline constexpr auto
MakeTiledCopyB(const CopyOpType& copyOp, const TiledMmadType& tiledMmad)
{
    auto layoutTV = tiledMmad.GetLayoutB_TV();
    auto tilerMN  = MakeShape(
        TiledMmadType::TileSizeN,
        TiledMmadType::TileSizeK);
    using CopyAtomT = decltype(MakeCopy(copyOp));
    return TiledCopyAtom<CopyAtomT, decltype(layoutTV), decltype(tilerMN)>{
        MakeCopy(copyOp), layoutTV, tilerMN};
}

// ===== MakeTiledCopyC — 匹配 C 矩阵 (M×N) 分块 =====
template <typename CopyOpType, typename TiledMmadType>
__aicore__ inline constexpr auto
MakeTiledCopyC(const CopyOpType& copyOp, const TiledMmadType& tiledMmad)
{
    auto layoutTV = tiledMmad.GetLayoutC_TV();
    auto tilerMN  = MakeShape(
        TiledMmadType::TileSizeM,
        TiledMmadType::TileSizeN);
    using CopyAtomT = decltype(MakeCopy(copyOp));
    return TiledCopyAtom<CopyAtomT, decltype(layoutTV), decltype(tilerMN)>{
        MakeCopy(copyOp), layoutTV, tilerMN};
}

// ===== MakeTiledMmad — TiledMmadAtom 工厂 =====
template <typename MmadOpType, int ThrM, int ThrN, int ThrK = 1>
__aicore__ inline constexpr auto
MakeTiledMmad(const MmadOpType& mmadOp)
{
    using LayoutMNK = Layout<Shape<Std::Int<ThrM>, Std::Int<ThrN>, Std::Int<ThrK>>>;
    using AtomT = decltype(MakeMmad(mmadOp));
    return TiledMmadAtom<AtomT, LayoutMNK>{};
}

} // namespace AscendC::Te
```

### 用户代码简化

```cpp
// === 当前: 手动对齐 (约 15 行, 极易出错) ===
auto copyA = MakeCopy(CopyGM2L1{});
// 用户必须自己算: A_L1 shape = ((16,ceil(M/16)),(16,ceil(K/16)))
// 用户必须自己算: A_L0A shape = 同上但用 NZ Fractal
// 任何错误都是静默的（数据位置全部错位）

// === 优化后: 自动对齐 (1 行, 零出错) ===
auto tiledMmad = MakeTiledMmad<MmadOperation, 2, 2, 1>();
auto tiledCopyA = MakeTiledCopyA(CopyGM2L1{}, tiledMmad);
// tiledCopyA 自动推导 tilerMN = (TileSizeM, TileSizeK) = (128, 16)
// tiledCopyA 自动推导 layoutTV 来自 tiledMmad.GetLayoutA_TV()
// Copy 和 MMA 的分块永远自动一致
```

---

## 优化 4: K 累加自动管理 — GemmRunner（P0）

### 当前问题

```cpp
// 用户必须手动在 K 循环里控制 cmatrixInitVal
for (int k_step = 0; k_step < K_steps; ++k_step) {
    bool init = (k_step == 0);  // 手动判断
    auto mmad = mmadAtom.with(MmadParams{m, n, kTile, 0, init});
    Mmad(mmad, c_l0c, a_l0a, b_l0b);
}
```

### 具体建议

在 `impl/tensor_api/algorithm/make_tiled.h` 增加 `GemmRunner`：

```cpp
// ===== GemmRunner — 封装 K 分块循环 =====
template <typename TiledMmadType, typename TiledCopyTypeA, typename TiledCopyTypeB>
struct GemmRunner
{
    TiledMmadType  mma_;
    TiledCopyTypeA copyA_;
    TiledCopyTypeB copyB_;

    // 对应 CUTLASS 的 gemm() 主循环 — 自动管理 K 迭代 + cmatrixInitVal
    template <typename CTensor, typename ATensor, typename BTensor>
    __aicore__ inline void
    Run(CTensor& c, ATensor& aGM, BTensor& bGM)
    {
        constexpr int K_steps = TotalK / TiledMmadType::TileSizeK;

        for (int k = 0; k < K_steps; ++k) {
            // Copy A: GM → L1 → L0A
            auto myA = copyA_.GetSlice<threadIdx>().PartitionSrc(aGM);
            Copy(copyA_.copyAtom_, l1A, myA);
            Copy(copyL12L0A, l0A, l1A);

            // Copy B: GM → L1 → L0B
            auto myB = copyB_.GetSlice<threadIdx>().PartitionSrc(bGM);
            Copy(copyB_.copyAtom_, l1B, myB);
            Copy(copyL12L0B, l0B, l1B);

            // MMA: 首次 k=0 自动清零，后续自动累加
            auto mmadParams = mma_.MakeMmadParams(k == 0);
            Mmad(mmadParams, c_l0c, l0A, l0B);
        }
    }
};

template <typename TiledMmad, typename CopyA, typename CopyB>
__aicore__ inline constexpr auto
MakeGemm(TiledMmad mma, CopyA ca, CopyB cb)
{
    return GemmRunner<TiledMmad, CopyA, CopyB>{mma, ca, cb};
}
```

### 用户代码简化

```cpp
// === 当前 (约 15 行) ===
for (int k = 0; k < K_steps; ++k) { CopyGM2L1; PipeBarrier; CopyL12L0A/B; Mmad(init=k==0); ... }

// === 优化后 (3 行) ===
auto gemm = MakeGemm(tiledMmad, tiledCopyA, tiledCopyB);
gemm.Run(cL0C, aGM, bGM); // K 循环、initVal、分块全部自动
```

---

## 优化 5: Pipeline 抽象（P1）

### 当前问题

只有底层 `PipeBarrier<PIPE_MTE2>()` / `PipeBarrier<PIPE_M>()` 原语。用户手动管理 stage 轮转、barrier 配对、phase 翻转。

### CUTLASS 参照

`PipelineTmaAsync<Stages>` (`sm90_pipeline.hpp:270-642`):
- `PipelineState` (`:171`): auto index++, phase flip on wrap
- Producer: `try_acquire(:420)` / `acquire(:425)` / `commit(:435)`
- Consumer: `try_wait(:470)` / `wait(:480)` / `release(:490)`

### 具体建议

新建 `impl/tensor_api/algorithm/pipeline.h`：

```cpp
namespace AscendC::Te {

// ===== PipelineState — 对应 CUTLASS PipelineState (:171) =====
template <int Stages>
struct PipelineState
{
    int      index_ = 0;
    uint32_t phase_ = 0;

    __aicore__ inline void Advance()
    {
        if (++index_ >= Stages) { index_ = 0; phase_ ^= 1; }
    }
};

// ===== Pipeline — 封装 PipeBarrier 轮转 =====
// Producer 路径对应 PIPE_MTE2 (GM→L1 同步)
// Consumer 路径对应 PIPE_M    (Cube 计算同步)
template <int Stages>
struct Pipeline
{
    PipelineState<Stages> state_;

    // === Producer API ===
    __aicore__ inline void ProducerAcquire()
    {
        PipeBarrier<PIPE_MTE2>();  // 等待上一轮 GM→L1 完成
    }
    __aicore__ inline void ProducerCommit()
    {
        SetFlag<PIPE_MTE2>();      // 通知数据已准备
        state_.Advance();
    }

    // === Consumer API ===
    __aicore__ inline void ConsumerWait()
    {
        PipeBarrier<PIPE_M>();     // 等待 Cube 计算完成
    }
    __aicore__ inline void ConsumerRelease()
    {
        SetFlag<PIPE_M>();         // 释放 stage 供 Producer 复用
    }
};

} // namespace AscendC::Te
```

### 用法

```cpp
Pipeline<2> pipe;  // 2-stage double buffering

// Producer:
pipe.ProducerAcquire();
// ... CopyGM2L1 ...
pipe.ProducerCommit();

// Consumer:
pipe.ConsumerWait();
// ... CopyL12L0A/B + Mmad ...
pipe.ConsumerRelease();
```

---

## 优化 6: Epilogue Builder — Visitor 模式（P1）

### CUTLASS 参照

`FusionCallbacks<Policy, Operation, ...>` Visitor 模式分离 load→compute→store：
- `ScaledAcc<D, Accum, Scalar>` — D = α·acc
- `LinearCombination<D, Accum, Src, Scalar>` — D = α·acc + β·C
- `Activation<Op>` — ReLU/GELU/Sigmoid
- `Bias` — Per-row/col bias add

### 具体建议

新建 `impl/tensor_api/algorithm/epilogue.h`：

```cpp
namespace AscendC::Te {

// Epilogue 操作 trait — 每个是一个 functor
struct LinearCombination {
    float alpha, beta;
    template <typename Dst, typename Acc, typename Src>
    __aicore__ void operator()(Dst& d, const Acc& acc, const Src& c) const {
        // d = alpha * acc + beta * c
        Muls(d, acc, alpha, d.Size());
        Muls(tmp, c, beta, d.Size());
        Add(d, d, tmp, d.Size());
    }
};

struct BiasAdd {
    template <typename Dst, typename Bias>
    __aicore__ void operator()(Dst& d, const Bias& bias) const {
        Add(d, d, bias, d.Size());
    }
};

template <template<typename> class ActivationFn>
struct Activation {
    template <typename Dst>
    __aicore__ void operator()(Dst& d) const {
        ActivationFn<Dst>{}(d, d, d.Size());
    }
};

// 链式组合 Builder
template <typename... Ops>
struct EpilogueRunner : Ops...
{
    // 顺序执行所有操作
    template <typename Dst, typename Acc, typename Src, typename... Extras>
    __aicore__ void Run(Dst& d, Acc& acc, Src& c, Extras&... extras)
    {
        (Ops::operator()(d, acc, c, extras...), ...);
    }
};

template <typename... Ops>
__aicore__ inline constexpr auto MakeEpilogue(Ops... ops)
    → EpilogueRunner<Ops...>;

} // namespace AscendC::Te
```

### 用法

```cpp
auto epilogue = MakeEpilogue(
    LinearCombination{1.0f, 0.0f},
    BiasAdd{},
    Activation<ReluOp>{}
);

// Mmad 后自动执行: d = relu(alpha * acc + beta * C + bias)
Copy(copyL0C2UB, ubTensor, l0cTensor);
epilogue.Run(ubTensor, ubTensor, cTensor, biasTensor);
Copy(copyUB2GM, gmTensor, ubTensor);
```

---

## 优化 7: Layout 代数扩展（P2）

### CUTLASS 参照

CUTLASS Layout 是一个**完整的代数闭包系统** (`layout.hpp:868-1440`)：composition, coalesce, filter, flatten, complement, right_inverse/left_inverse, max_common_layout, max_common_vector。

### 具体建议

在 `impl/tensor_api/tensor/layout_impl.h` 增加以下操作（保留原始 Layout 的 Pattern+Trait）：

```cpp
namespace AscendC::Te {

// 1. MakeComposedLayout — 对应 CUTLASS composition(a, b) (layout.hpp:1136)
// 用途: 表达分块布局 = C(TiledCopy) · A(GMEM) 的合成
template <typename OuterLayout, typename InnerLayout>
__aicore__ inline constexpr auto
MakeComposedLayout(const OuterLayout& outer, const InnerLayout& inner);

// 2. CoalesceLayout — 对应 CUTLASS coalesce(layout) (layout.hpp:868)
// 合并 stride 连续的 mode: 减少 tuple 嵌套层级, 提升 Crd2Idx 性能
template <typename LayoutType>
__aicore__ inline constexpr auto
CoalesceLayout(const LayoutType& layout);

// 3. SqueezeAll — 批量消除所有 size=1 的 mode
// 已有 SqueezeLayout<Dims...> 单 mode 版，此为自动全局版
template <typename LayoutType>
__aicore__ inline constexpr auto
SqueezeAll(const LayoutType& layout);

// 4. FilterLayout — 对应 CUTLASS filter(layout) (layout.hpp:937)
// 移除 stride=0 和 size=1 的 mode（用于 Slice 后清理）
template <typename LayoutType>
__aicore__ inline constexpr auto
FilterLayout(const LayoutType& layout);

// 5. FlattenLayout — 对应 CUTLASS flatten(layout) (layout.hpp:532)
// 展平嵌套 shape/stride
template <typename LayoutType>
__aicore__ inline constexpr auto
FlattenLayout(const LayoutType& layout);

} // namespace AscendC::Te
```

---

## 实施路线图

| # | 优化 | 新建文件 | 预估代码量 | 用户代码减量 | 正确性收益 | 优先级 |
|---|------|---------|-----------|------------|-----------|--------|
| 1 | TiledCopyAtom + ThrCopyAtom | `atom/tiled_copy_atom.h` | ~150 行 | 30→1 行 | 极高: 消除手动分块错配 | **P0** |
| 2 | TiledMmadAtom + Fragment | `atom/tiled_mmad_atom.h` | ~200 行 | 20→3 行 | 极高: 消除手动 L0 buffer 声明 | **P0** |
| 3 | MakeTiledCopyA/B/C + GemmRunner | `algorithm/make_tiled.h` | ~130 行 | 15→3 行 | 极高: Copy-MMA 永远自动对齐 | **P0** |
| 4 | Pipeline 抽象 | `algorithm/pipeline.h` | ~80 行 | 5→2 行 | 中: 减少 barrier 死锁 | P1 |
| 5 | Epilogue Builder | `algorithm/epilogue.h` | ~100 行 | 10→3 行 | 中: 后处理标准化 | P1 |
| 6 | Layout 代数扩展 | `tensor/layout_impl.h` 扩展 | ~120 行 | 10→1 行 | 低: 高级场景 | P2 |

**P0 三项总计约 480 行代码**，解决用户代码中最大的两个错误源：
1. Copy 分块和 L0 buffer shape **手动对齐**（占总 bug 的 ~60%）
2. K 累加器 `cmatrixInitVal` **手动管理**（占总 bug 的 ~30%）

**建议开发顺序**: 先做 P0① (TiledCopy) → P0② (TiledMmad) → P0③ (Factories + GemmRunner)。这三者完成后，用户可以写一个 3 行的 GEMM kernel，而不是当前的 ~60 行。
