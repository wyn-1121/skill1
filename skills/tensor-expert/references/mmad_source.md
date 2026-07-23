# MmadAtom 源码深度分析

> **核心文件**: `impl/tensor_api/atom/mmad_atom_impl.h`, `atom/mmad_traits_impl.h`
> **Cube 指令**: `impl/tensor_api/arch/cube/mmad/mmad.h`, `mmad_impl/mmad.h`, `mmad_impl/mmad_with_bias.h`
> **路由系统**: `impl/tensor_api/arch/cube/mmad/routing.h`
> **工具类型**: `include/tensor_api/utils/utils.h` (MmadTrait, MmadParams, MmadType)
> **公开 API**: `include/tensor_api/algorithm/mmad.h` (MakeMmad, Mmad 函数)

---

## 1. MmadAtom 类定义 (`mmad_atom_impl.h:37-55`)

### 模板层次

```
MmadAtom<MmadOperation>
  └─→ MmadAtom<MmadTraits<MmadOperation>>
        └─ 继承 MmadTraits<MmadOperation, Args...>
```

### 完整定义

```cpp
template <typename MmadOperation, typename... Args>
struct MmadAtom<MmadTraits<MmadOperation, Args...>>
    : MmadTraits<MmadOperation, Args...>
{
    using MmadTraitType = MmadTraits<MmadOperation, Args...>;
    using TraitType = typename MmadTraitType::TraitType;           // = MmadTrait
    static constexpr const TraitType defaultTrait = MmadTraitType::defaultTrait;

    // 核心调用
    template <const TraitType& traits = defaultTrait, typename... Params>
    __aicore__ inline void Call(const Params&... params) const {
        return MmadTraitType::template MmadUnpack<traits>(params...);
    }

    // 链式修改 trait
    template <typename... TraitsArgs>
    __aicore__ inline auto with(TraitsArgs&&... args) const {
        auto traits = MmadTraitType::with(std::forward<TraitsArgs>(args)...);
        return MmadAtom<decltype(traits)>(traits);
    }
};
```

---

## 2. MmadTraits — Trait 管理 (`mmad_traits_impl.h:33-49`)

### 4 参数特化（主版本）

```cpp
template <typename MmadOp, typename MmadTraitsType,
          typename MmadOpWith, typename MmadTraitsWith>
struct MmadTraits<MmadOp, MmadTraitsType, MmadOpWith, MmadTraitsWith> {
    using TraitType = typename MmadTraitsType::TraitType;
    static constexpr const TraitType defaultTrait = MmadTraitsType::value;

    // with() 返回 MmadTraits<MmadOpWith, MmadTraitsWith>
    template <typename... Args>
    __aicore__ inline constexpr auto with(const Args&... args) const;

    // MmadUnpack 分派到 MmadOp::Mmad()
    template <const TraitType& trait = defaultTrait, typename... Args>
    __aicore__ inline void MmadUnpack(const Args&... args) const;
};
```

### MmadOperation → MmadOpWith 链 (`arch/cube/mmad/mmad.h:34-52`)

```cpp
// MmadOpWith 特化 — with() 的目标
template <typename MmadTraitsType>
struct MmadTraits<MmadOpWith, MmadTraitsType> {
    MmadParams params;  // with(MmadParams{...}) 存储这里

    // Unpack 时把 params 附在参数末尾
    template <const TraitType& trait, typename... Args>
    __aicore__ inline void MmadUnpack(const Args&... args) const {
        return MmadOperation::template Mmad<TraitType, trait, Args...>(args..., params);
    }
};

// MmadOperation → 跳转到 MmadOpWith
template <typename MmadTraitsType>
struct MmadTraits<MmadOperation, MmadTraitsType>
    : public MmadTraits<MmadOperation, MmadTraitsType, MmadOpWith, MmadTraitsType> {};

// 默认（无任何 trait）
template <>
struct MmadTraits<MmadOperation>
    : public MmadTraits<MmadOperation, MmadTraitDefault> {};
```

---

## 3. 核心类型定义 (`include/tensor_api/utils/utils.h`)

### MmadTrait (`utils.h:34-52`)

```cpp
struct MmadTrait {
    int32_t fmOffset = 0;          // feature-map (A 矩阵) L0A 偏移
    bool kDirectionAlign = false;   // K 方向是否对齐
    bool cmatrixSource = false;    // C 矩阵源 (bias 场景)
    bool disableGemv = true;       // 禁用 GEMV 模式
    MmadType mmadType = MmadType::NORMAL;  // NORMAL | MX

    MmadTrait(int32_t fmOffsetIn, bool kDirectionAlignIn,
              bool cmatrixSourceIn, bool disableGemvIn,
              MmadType mmadTypeIn);
};
```

### MmadParams (`utils.h:54-65`)

```cpp
struct MmadParams {
    uint16_t m = 0;               // M 分块大小
    uint16_t n = 0;               // N 分块大小
    uint16_t k = 0;               // K 分块大小
    uint8_t unitFlag = 0;         // 单元标记 (控制 Cube/Vector 协同)
    bool cmatrixInitVal = false;  // 首次迭代时是否清零累加器

    MmadParams(uint16_t mIn, uint16_t nIn, uint16_t kIn,
               uint8_t unitFlagIn, bool cmatrixInitValIn);
};
```

### MmadType (`utils.h:32`)

```cpp
enum class MmadType : uint8_t { NORMAL = 0, MX = 1 };
```

### 默认 Params (`arch/cube/mmad/mmad.h:32-34`)

```cpp
constexpr MmadParams defaultMmadParams       = {0, 0, 0, 0, true};   // 首次累加清零
constexpr MmadParams defaultMmadWithBiasParams = {0, 0, 0, 0, false}; // bias 不重复清零
```

---

## 4. MmadOperation — 核心实现 (`arch/cube/mmad/mmad.h:41-97`)

```cpp
struct MmadOperation {
    // 公开入口（由 MmadUnpack 调用）
    template <typename Tp, const Tp& traits, typename... Args>
    __aicore__ inline static void Mmad(const Args&... args) {
        return MmadImpl<traits>(args...);
    }

    // 无 bias
    template <const MmadTrait& trait, typename T, typename U, typename S, typename Params>
    __aicore__ inline static void MmadImpl(const T& dst, const U& fm,
                                            const S& filter, const Params& params) {
        static_assert(dst is L0C);
        static_assert(fm is L0A);
        static_assert(filter is L0B);
        using Impl = MmadRouting<..., Location::INVALID>::type;
        Impl::template Run<trait>(dst, fm, filter, params);
    }

    // 有 bias
    template <const MmadTrait& trait, typename T, typename U, typename S,
              typename V, typename Params>
    __aicore__ inline static void MmadImpl(const T& dst, const U& fm,
                                            const S& filter, const V& bias,
                                            const Params& params) {
        // bias 可以是 L0C 或 BIAS 位置
        using Impl = MmadRouting<..., Location::BIAS_or_L0C>::type;
        Impl::template Run<trait>(dst, fm, filter, bias, params);
    }
};
```

---

## 5. MmadRouting — 分派系统 (`arch/cube/mmad/routing.h:46-58`)

```cpp
// (DstPattern, SrcPattern, BPattern) → 实现类
// BiasPos = INVALID → Mmad (无 bias)
// BiasPos = L0C    → MmadWithBias
// BiasPos = BIAS   → MmadWithBias

MmadRouting<Version, NZ, ZN, NZLayoutPtn, Location::INVALID>::type = Mmad
MmadRouting<Version, NZ, ZN, NZLayoutPtn, Location::L0C>::type     = MmadWithBias
MmadRouting<Version, NZ, ZN, NZLayoutPtn, Location::BIAS>::type    = MmadWithBias
```

路由 key = `(Version, DstLayoutPtn, FmLayoutPtn, FilterLayoutPtn, BiasPos)`

---

## 6. Mmad / MmadWithBias 实现 (`mmad_impl/mmad.h`, `mmad_with_bias.h`)

### 无 Bias (`mmad.h:30-68`)

```cpp
class Mmad {
    template <const MmadTrait& trait, typename T, typename U, typename S, typename Params>
    __aicore__ inline static void Run(const T& dst, const U& fm,
                                       const S& filter, const Params& params) {
        // trait.mmadType == NORMAL → MmadInstr::Mmad(...)
        // trait.mmadType == MX     → MmadMxInstr::Mmad(...)
    }
};
```

### 有 Bias (`mmad_with_bias.h:30-78`)

```cpp
class MmadWithBias {
    template <const MmadTrait& trait, typename T, typename U, typename S,
              typename V, typename Params>
    __aicore__ inline static void Run(const T& dst, const U& fm,
                                       const S& filter, const V& bias,
                                       const Params& params) {
        bool cmatrixSource = (bias 来自 Location::BIAS);
        // trait.mmadType == NORMAL → MmadBiasInstr::Mmad(...)
        // trait.mmadType == MX     → MmadMxBiasInstr::Mmad(...)
    }
};
```

---

## 7. 硬件指令层 (`mmad_impl/instruction.h`)

### MmadInstr (`:46-74`)

```cpp
class MmadInstr {
    template <typename T, typename U, typename S>
    __aicore__ inline static void Mmad(const T& dst, const U& fm, const S& filter,
                                        uint16_t m, uint16_t k, uint16_t n,
                                        uint8_t unitFlag, bool disableGemv,
                                        bool cmatrixSource, bool cmatrixInitVal) {
        asc_mmad(dst.raw_ptr(), fm.raw_ptr(), filter.raw_ptr(),
                 m, k, n, unitFlag, disableGemv, cmatrixSource, cmatrixInitVal);
    }
};
```

### MmadBiasInstr (`:76-110`)

将 `dst` 和 `bias` 的指针打包到 64-bit register（低 32 bit=dst, 高 32 bit=bias），调用 `asc_mmad()`。

### MmadMxInstr / MmadMxBiasInstr (`:112-158`)

同上，但调用 `asc_mmad_mx()` (MX 量化模式的矩阵乘)。

### 辅助函数 (`:32-44`)

```cpp
SetCtrlForhifloat8()    // 启用 hifloat8 控制寄存器
ResetCtrlForhifloat8()  // 恢复 hifloat8 控制寄存器
```

---

## 8. MakeMmad / Mmad 公开 API (`include/tensor_api/algorithm/mmad.h`)

### MakeMmad

```cpp
// 默认 trait
auto MakeMmad(const MmadOperationType& mmadOperation);

// 自定义 trait
auto MakeMmad(const MmadOperationType& mmadOperation,
              const MmadTraitType& mmadTrait);
```

### Mmad（自由函数）

```cpp
// 无 bias
void Mmad(const MmadAtom<AtomType>& atomMmad,
          const DstTensor& dst, const FmTensor& fm,
          const FilterTensor& filter);

// 有 bias
void Mmad(const MmadAtom<AtomType>& atomMmad,
          const DstTensor& dst, const FmTensor& fm,
          const FilterTensor& filter, const BiasTensor& bias);
```

---

## 9. 完整调用链追踪

```
用户调用 Mmad(atom, dst, fm, filter)
  │
  ├─ MmadAtom::Call(params...)     // mmad_atom_impl.h:43
  │   └─ MmadTraitType::Mm adUnpack<traits>(params...)
  │       └─ MmadOperation::Mmad<TraitType, traits>(args..., params)
  │           // arch/cube/mmad/mmad.h:43
  │
  ├─ MmadImpl<traits>(dst.l0c, fm.l0a, filter.l0b, params)
  │   // static_assert: Location 检查 (L0C, L0A, L0B)
  │
  ├─ MmadRouting<Version, DstPtn, FmPtn, FltPtn, INVALID>::type
  │   // → Mmad (无 bias) 或 MmadWithBias (有 bias)
  │
  ├─ Mmad::Run<mmadTrait>(dst, fm, filter, params)
  │   // mmad_impl/mmad.h:30
  │   └─ if (mmadType == NORMAL):
  │       └─ MmadInstr::Mmad(dst, fm, filter, m, k, n, unitFlag, ...)
  │           └─ asc_mmad(...)  // 底层硬件指令
  │       if (mmadType == MX):
  │       └─ MmadMxInstr::Mmad(...)
  │           └─ asc_mmad_mx(...)
```

---

## 10. 典型使用模式

```cpp
// 1. 创建 Mmad Atom
auto mmadAtom = MakeMmad(MmadOperation{});

// 2. 设置参数（链式调用）
auto mmad = mmadAtom
    .with(MmadParams{mTile, nTile, kTile, /*unitFlag*/0, /*initVal*/true})
    .with(/*fmOffset*/0, /*kAlign*/true, /*cmatrixSrc*/false,
          /*disableGemv*/true, MmadType::NORMAL);

// 3. 执行
// 无 bias:
Mmad(mmad, c_l0c_tensor, a_l0a_tensor, b_l0b_tensor);

// 有 bias:
Mmad(mmad, c_l0c_tensor, a_l0a_tensor, b_l0b_tensor, bias_tensor);

// 4. K 方向迭代（手动管理）
for (int k_step = 0; k_step < k_steps; ++k_step) {
    bool init = (k_step == 0);  // 首次清零，后续累加
    auto mmadIter = mmadAtom.with(MmadParams{mTile, nTile, kTile, 0, init});
    Mmad(mmadIter, c_l0c, a_l0c[k_step], b_l0c[k_step]);
}
```

---

## 11. 与 CUTLASS MMA_Atom 的差异

| 维度 | CUTLASS | AscendC |
|------|---------|---------|
| Atom 层数 | MMA_Atom + TiledMMA 两层 | MmadAtom 单层 |
| Shape 抽象 | 编译期 `Shape_MNK` | 运行时 `MmadParams{m,n,k}` |
| Fragment 管理 | `make_fragment_C/A/B()` 显式 | 无 fragment 概念（手动管理 L0 buffer） |
| K 累加 | `gemm()` 算法自动处理 | 手动循环 + `cmatrixInitVal` |
| Bias | Epilogue 独立 | `Mmad()` 内建 `bias` 参数 |
| 线程映射 | `ThrID`, `ALayout/BLayout/CLayout` | 隐式（Cube Unit 硬件管理） |
| K 排列 | `PermutationMNK` | 无 |
| 量化模式 | 编译期类型特化 | `MmadType::NORMAL` / `MmadType::MX` 运行时分派 |
