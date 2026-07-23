# CopyAtom and MmadAtom Guide

> Source: `include/tensor_api/atom/`, `impl/tensor_api/atom/`
> Namespace: `AscendC::Te`

---

## 1. CopyAtom

### 1.1 Template Structure

```cpp
// Primary template (variadic)
template <typename... Args>
struct CopyAtom;

// Partial specialization: from CopyOperation
template <typename CopyOperation>
struct CopyAtom<CopyOperation> : CopyAtom<CopyTraits<CopyOperation>> {};

// Full specialization: from CopyTraits
template <typename... Args>
struct CopyAtom<CopyTraits<Args...>> : CopyTraits<Args...> {
    using CopyTraitType = CopyTraits<Args...>;
    using TraitType = typename CopyTraitType::TraitType;
    static constexpr const TraitType defaultTrait = CopyTraitType::defaultTrait;

    // Execute the copy with default or custom traits
    template <const TraitType& traits = defaultTrait, typename... Params>
    __aicore__ inline void Call(const Params&... params) const {
        CopyTraitType::template CopyUnpack<traits>(params...);
    }

    // Create a new CopyAtom with modified traits
    template <typename... TraitsArgs>
    __aicore__ inline auto with(TraitsArgs&&... args) const {
        auto traits = CopyTraitType::with(static_cast<TraitsArgs&&>(args)...);
        return CopyAtom<decltype(traits)>{traits};
    }
};
```

### 1.2 CopyTraits

```cpp
// Primary template
template <typename CopyOperation, typename... CopyOpArgs>
struct CopyTraits {};

// Full specialization (4-arg form)
template <typename CopyOp, typename Traits, typename CopyOpWith, typename TraitsWith>
struct CopyTraits<CopyOp, Traits, CopyOpWith, TraitsWith> {
    using TraitType = typename Traits::TraitType;
    static constexpr const TraitType defaultTrait = Traits::value;

    // Create new traits with modified values
    template <typename... Args>
    __aicore__ inline constexpr CopyTraits<CopyOpWith, TraitsWith> with(const Args&... args) const {
        return {args...};
    }

    // Unpack traits and call the underlying copy operation
    template <const TraitType& trait = defaultTrait, typename... Args>
    __aicore__ inline void CopyUnpack(const Args&... args) const {
        CopyOp::template Copy<TraitType, trait, Args...>(args...);
    }
};
```

### 1.3 MakeCopy

```cpp
// Create CopyAtom from operation (uses default traits)
template <typename CopyOperationType>
__aicore__ inline constexpr auto MakeCopy(const CopyOperationType& copyOperation) {
    return CopyAtom<CopyTraits<CopyOperationType>>{};
}

// Create CopyAtom from operation + explicit traits
template <typename CopyOperationType, typename CopyTraitType>
__aicore__ inline constexpr auto MakeCopy(const CopyOperationType& copyOperation, const CopyTraitType& copyTrait) {
    return CopyAtom<CopyTraits<CopyOperationType, CopyTraitType>>{};
}
```

### 1.4 Copy Function

```cpp
// Basic copy
template <typename AtomType, typename DstTensor, typename SrcTensor>
__aicore__ inline void Copy(const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src) {
    atomCopy.Call(dst, src);
}

// Copy with quantization parameter
template <typename AtomType, typename DstTensor, typename SrcTensor, typename QuantParam,
    Std::enable_if_t<IsCopyQuantParamV<QuantParam>, int> Enable>
__aicore__ inline void Copy(
    const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src, const QuantParam& quant) {
    atomCopy.Call(dst, src, quant);
}
```

### 1.5 Cube Copy Traits

Each copy operation has a default trait type:

| Operation | Trait Type | Default | Description |
|-----------|-----------|---------|-------------|
| `CopyGM2L1` | `CopyGM2L1TraitDefault` | — | GM → L1 (cbuf) |
| `CopyL12L0A` | `CopyL12L0ATraitDefault` | — | L1 → L0A (ca) |
| `CopyL12L0B` | `CopyL12L0BTraitDefault` | — | L1 → L0B (cb) |
| `CopyL12L0ScaleA` | `CopyL12L0ScaleATraitDefault` | — | L1 → L0 ScaleA |
| `CopyL12L0ScaleB` | `CopyL12L0ScaleBTraitDefault` | — | L1 → L0 ScaleB |
| `CopyL12UB` | `CopyL12UBTraitDefault` | — | L1 → UB |
| `CopyL12BT` | `CopyL12BTTraitDefault` | — | L1 → BiasBuf |
| `CopyL12FB` | `CopyL12FBTraitDefault` | — | L1 → FixBuf |
| `CopyL0C2GM` | `CopyL0C2GMTraitDefault` | — | L0C → GM (via fixpipe) |
| `CopyL0C2UB` | `CopyL0C2UBTraitDefault` | — | L0C → UB |

### 1.6 Vector Copy Traits

| Operation | Trait Type | Default | Description |
|-----------|-----------|---------|-------------|
| `CopyGM2UB` | `CopyGM2UBTraitDefault` | — | GM → UB |
| `CopyUB2GM` | `CopyUB2GMTraitDefault` | — | UB → GM |
| `CopyUB2L1` | `CopyUB2L1TraitDefault` | — | UB → L1 |

### 1.7 CopyAtom Usage Patterns

```cpp
using namespace AscendC::Te;

// Pattern 1: Create atom, call directly
auto atom = MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{});
atom.Call(dstTensor, srcTensor);

// Pattern 2: Use with() to modify traits
auto atom2 = MakeCopy(CopyGM2L1{}).with(CopyGM2L1TraitDefault{});
atom2.Call(dstTensor, srcTensor);

// Pattern 3: Use Copy() free function
Copy(MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{}), dstTensor, srcTensor);

// Pattern 4: With quantization
Copy(MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{}), dstTensor, srcTensor, quantParam);

// Pattern 5: Direct CopyAtom construction
CopyAtom<CopyTraits<CopyGM2L1, CopyGM2L1TraitDefault>>{}.Call(dstTensor, srcTensor);
```

---

## 2. MmadAtom

### 2.1 Template Structure

```cpp
// Primary template
template <typename... Args>
struct MmadAtom;

// Partial specialization: from MmadOperation
template <typename MmadOperation>
struct MmadAtom<MmadOperation> : MmadAtom<MmadTraits<MmadOperation>> {};

// Full specialization: from MmadTraits
template <typename MmadOperation, typename... Args>
struct MmadAtom<MmadTraits<MmadOperation, Args...>> : MmadTraits<MmadOperation, Args...> {
    using MmadTraitType = MmadTraits<MmadOperation, Args...>;
    using TraitType = typename MmadTraitType::TraitType;
    static constexpr const TraitType defaultTrait = MmadTraitType::defaultTrait;

    // Execute MMAD with default or custom traits
    template <const TraitType& traits = defaultTrait, typename... Params>
    __aicore__ inline void Call(const Params&... params) const {
        MmadTraitType::template MmadUnpack<traits>(params...);
    }

    // Create a new MmadAtom with modified traits
    template <typename... TraitsArgs>
    __aicore__ inline auto with(TraitsArgs&&... args) const {
        auto traits = MmadTraitType::with(static_cast<TraitsArgs&&>(args)...);
        return MmadAtom<decltype(traits)>{traits};
    }
};
```

### 2.2 MmadTraits

```cpp
// Primary template
template <typename MmadOperation, typename... MmadOpArgs>
struct MmadTraits {};

// Full specialization (4-arg form)
template <typename MmadOp, typename MmadTraitsType, typename MmadOpWith, typename MmadTraitsWith>
struct MmadTraits<MmadOp, MmadTraitsType, MmadOpWith, MmadTraitsWith> {
    using TraitType = typename MmadTraitsType::TraitType;
    static constexpr const TraitType defaultTrait = MmadTraitsType::value;

    template <typename... Args>
    __aicore__ inline constexpr MmadTraits<MmadOpWith, MmadTraitsWith> with(const Args&... args) const {
        return {args...};
    }

    template <const TraitType& trait = defaultTrait, typename... Args>
    __aicore__ inline void MmadUnpack(const Args&... args) const {
        MmadOp::template Mmad<TraitType, trait, Args...>(args...);
    }
};
```

### 2.3 MmadParams

```cpp
struct MmadParams {
    uint16_t m = 0;          // M dimension
    uint16_t n = 0;          // N dimension
    uint16_t k = 0;          // K dimension
    uint8_t unitFlag = 0;    // Unit flag for hardware
    bool cmatrixInitVal = false;  // true = init C with bias, false = accumulate
};
```

### 2.4 MakeMmad

```cpp
// Create MmadAtom from operation (uses default traits)
template <typename MmadOperationType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation) {
    return MmadAtom<MmadTraits<MmadOperationType>>{};
}

// Create MmadAtom from operation + explicit traits
template <typename MmadOperationType, typename MmadTraitType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation, const MmadTraitType& mmadTrait) {
    return MmadAtom<MmadTraits<MmadOperationType, MmadTraitType>>{};
}
```

### 2.5 Mmad Function

```cpp
// Basic MMAD: C = A * B
template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst,
    const FmTensor& fm, const FilterTensor& filter) {
    atomMmad.Call(dst, fm, filter);
}

// MMAD with bias: C = A * B + bias
template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor, typename BiasTensor,
    Std::enable_if_t<IsAttrTensorV<BiasTensor>, int> Enable>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst,
    const FmTensor& fm, const FilterTensor& filter, const BiasTensor& bias) {
    atomMmad.Call(dst, fm, filter, bias);
}
```

### 2.6 MmadAtom Usage Patterns

```cpp
using namespace AscendC::Te;

// Pattern 1: Create atom, call with default traits
auto mmadAtom = MakeMmad(MmadOperation{}, MmadTraitDefault{});
Mmad(mmadAtom, l0CTensor, l0ATensor, l0BTensor);

// Pattern 2: Use with() to set MmadParams
auto mmadAtom2 = MakeMmad(MmadOperation{}, MmadTraitDefault{});
mmadAtom2.with(MmadParams{m, n, k, 0, true}).Call(l0CTensor, l0ATensor, l0BTensor);

// Pattern 3: With bias
Mmad(mmadAtom.with(MmadParams{m, n, k, 0, true}), l0CTensor, l0ATensor, l0BTensor, l0BiasTensor);

// Pattern 4: First iteration (init with bias), subsequent (accumulate)
if (kIter == 0) {
    Mmad(mmadAtom.with(MmadParams{curM, curN, curK, 0, true}), l0CTensor, l0ATensor, l0BTensor, l0BiasTensor);
} else {
    Mmad(mmadAtom.with(MmadParams{curM, curN, curK, 0, false}), l0CTensor, l0ATensor, l0BTensor);
}
```

---

## 3. Complete Matmul Pipeline Example

```cpp
#include "tensor_api/tensor.h"

template <int32_t BASE_M, int32_t BASE_N, int32_t BASE_K>
__aicore__ void matmulKernel(
    __gm__ half* gmA, __gm__ half* gmB, __gm__ float* gmC, __gm__ float* gmBias,
    int32_t M, int32_t N, int32_t K) {

    using namespace AscendC::Te;

    // 1. Create GM tensors
    auto gmAPtr = MakeMemPtr(gmA);
    auto gmBPtr = MakeMemPtr(gmB);
    auto gmCPtr = MakeMemPtr(gmC);
    auto gmBiasPtr = MakeMemPtr(gmBias);

    auto gmATensor = MakeTensor(gmAPtr, MakeFrameLayout<NZLayoutPtn, half>(M, K));
    auto gmBTensor = MakeTensor(gmBPtr, MakeFrameLayout<ZNLayoutPtn, half>(K, N));
    auto gmCTensor = MakeTensor(gmCPtr, MakeFrameLayout<NZLayoutPtn, float>(M, N));
    auto gmBiasTensor = MakeTensor(gmBiasPtr, MakeFrameLayout<NDExtLayoutPtn, float>(1, N));

    // 2. Create L1 buffers
    __cbuf__ half l1A[BASE_M * BASE_K];
    __cbuf__ half l1B[BASE_K * BASE_N];
    __cbuf__ float l1Bias[BASE_N];
    auto l1ATensor = MakeTensor(MakeMemPtr(l1A), MakeFrameLayout<NZLayoutPtn, half>(BASE_M, BASE_K));
    auto l1BTensor = MakeTensor(MakeMemPtr(l1B), MakeFrameLayout<ZNLayoutPtn, half>(BASE_K, BASE_N));
    auto l1BiasTensor = MakeTensor(MakeMemPtr(l1Bias), MakeFrameLayout<NDExtLayoutPtn, float>(1, BASE_N));

    // 3. Create L0 buffers
    __ca__ half l0A[BASE_M * BASE_K];
    __cb__ half l0B[BASE_K * BASE_N];
    __cc__ float l0C[BASE_M * BASE_N];
    __biasbuf__ float l0Bias[BASE_N];

    // 4. Create atoms
    auto copyGM2L1 = MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{});
    auto copyL12BT = MakeCopy(CopyL12BT{}, CopyL12BTTraitDefault{});
    auto copyL12L0A = MakeCopy(CopyL12L0A{}, CopyL12L0ATraitDefault{});
    auto copyL12L0B = MakeCopy(CopyL12L0B{}, CopyL12L0BTraitDefault{});
    auto copyL0C2GM = MakeCopy(CopyL0C2GM{}, CopyL0C2GMTraitDefault{});
    auto mmadAtom = MakeMmad(MmadOperation{}, MmadTraitDefault{});

    // 5. Main loop
    for (int32_t m = 0; m < M; m += BASE_M) {
        for (int32_t n = 0; n < N; n += BASE_N) {
            // Create L0C tensor for this tile
            auto l0CTensor = MakeTensor(MakeMemPtr(l0C), MakeFrameLayout<NZLayoutPtn, float>(BASE_M, BASE_N));
            auto l0BiasTensor = MakeTensor(MakeMemPtr(l0Bias), MakeFrameLayout<NDExtLayoutPtn, float>(1, BASE_N));

            // Move bias: GM → L1 → BiasBuf
            Copy(copyGM2L1, l1BiasTensor, gmBiasTensor.Slice(MakeCoord(0, n), MakeShape(1, BASE_N)));
            Copy(copyL12BT, l0BiasTensor, l1BiasTensor);

            for (int32_t k = 0; k < K; k += BASE_K) {
                // Move A: GM → L1 → L0A
                Copy(copyGM2L1, l1ATensor, gmATensor.Slice(MakeCoord(m, k), MakeShape(BASE_M, BASE_K)));
                Copy(copyL12L0A, l0ATensor, l1ATensor);

                // Move B: GM → L1 → L0B
                Copy(copyGM2L1, l1BTensor, gmBTensor.Slice(MakeCoord(k, n), MakeShape(BASE_K, BASE_N)));
                Copy(copyL12L0B, l0BTensor, l1BTensor);

                // MMAD
                if (k == 0) {
                    Mmad(mmadAtom.with(MmadParams{BASE_M, BASE_N, BASE_K, 0, true}),
                         l0CTensor, l0ATensor, l0BTensor, l0BiasTensor);
                } else {
                    Mmad(mmadAtom.with(MmadParams{BASE_M, BASE_N, BASE_K, 0, false}),
                         l0CTensor, l0ATensor, l0BTensor);
                }
            }

            // Move result: L0C → GM
            Copy(copyL0C2GM, gmCTensor.Slice(MakeCoord(m, n), MakeShape(BASE_M, BASE_N)), l0CTensor);
        }
    }
}
```

---

## 4. Atom Construction Flow

```
MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{})
  → CopyAtom<CopyTraits<CopyGM2L1, CopyGM2L1TraitDefault>>

CopyTraits<CopyGM2L1, CopyGM2L1TraitDefault>
  ::CopyUnpack(dst, src)
    → CopyGM2L1::Copy<TraitType, trait>(dst, src)
      → arch/cube/gm_to_l1/copy.h implementation
        → Hardware data movement instruction
```

```
MakeMmad(MmadOperation{}, MmadTraitDefault{})
  → MmadAtom<MmadTraits<MmadOperation, MmadTraitDefault>>

MmadTraits<MmadOperation, MmadTraitDefault>
  ::MmadUnpack(dst, fm, filter)
    → MmadOperation::Mmad<TraitType, trait>(dst, fm, filter)
      → arch/cube/mmad/mmad.h implementation
        → Hardware MMAD instruction
```

---

## 5. with() Interface

The `with()` method creates a new atom with modified traits:

```cpp
// CopyAtom with()
auto baseAtom = MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{});
auto customAtom = baseAtom.with(someCustomTrait{});
// customAtom is CopyAtom<CopyTraits<CopyGM2L1, someCustomTrait>>

// MmadAtom with()
auto baseMmad = MakeMmad(MmadOperation{}, MmadTraitDefault{});
auto customMmad = baseMmad.with(MmadParams{m, n, k, unitFlag, cmatrixInitVal});
// The MmadParams are stored in the trait and passed to the underlying Mmad call
```

Key insight: `with()` is a **factory** that returns a new atom type, not a modifier. This enables compile-time trait specialization.
