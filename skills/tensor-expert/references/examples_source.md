# Example Code Analysis

> Source: `examples/01_simd_cpp_api/`
> Focus: Tensor API usage patterns

---

## 1. copy_in_tensor_api (GM→L1→L0 Matmul)

**File:** `examples/01_simd_cpp_api/03_basic_api/00_data_movement/copy_in_tensor_api/copy_in_tensor_api.asc`

### 1.1 Overview

Complete matmul implementation using Tensor API with:
- Manual tiling (GM→L1→L0A/L0B→Mmad→L0C→GM)
- Pipeline synchronization via `Mutex::Lock/Unlock`
- Support for NZ/ZN/ND/DN layout formats

### 1.2 Key Patterns

**Layout Selection:**
```cpp
// Choose layout based on scenario
constexpr uint32_t scenarioNum = SCENARIO_NUM;
using gmLayout = Std::conditional_t<(scenarioNum < 2), NDExtLayoutPtn, DNExtLayoutPtn>;
using l1Layout = Std::conditional_t<(scenarioNum < 2), NZLayoutPtn, ZNLayoutPtn>;
```

**GM Tensor Creation:**
```cpp
auto gmPtrA = MakeMemPtr(x);
auto gmA = MakeTensor(gmPtrA, MakeFrameLayout<gmLayout>(m, k));
```

**L1/L0 Tensor Creation:**
```cpp
__cbuf__ A_TYPE l1ABuf[baseM * stepM * baseK * stepK];
__ca__ A_TYPE l0ABuf[baseM * baseK];
auto l1APtr = MakeMemPtr(l1ABuf);
auto l1ATensor = MakeTensor(l1APtr, l1ALayout);
```

**Atom Construction:**
```cpp
auto copyGM2L1Atom = MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{});
auto copyL12L0AAtom = MakeCopy(CopyL12L0A{}, CopyL12L0ATraitDefault{});
auto copyL12L0BAtom = MakeCopy(CopyL12L0B{}, CopyL12L0BTraitDefault{});
auto copyL0C2GMAtom = MakeCopy(CopyL0C2GM{}, CopyL0C2GMTraitDefault{});
auto mmadAtom = MakeMmad(MmadOperation{}, MmadTraitDefault{});
```

**Slice and Copy:**
```cpp
// GM → L1
Copy(copyGM2L1Atom, l1ATensor,
     globalA.Slice(MakeCoord(i * baseM, kIter * baseK), MakeShape(curM, curStepK)));

// L1 → L0
Copy(copyL12L0AAtom, l0ATensor,
     l1ATensor.Slice(MakeCoord(0, kIter % stepK * baseK), MakeShape(curM, curK)));
```

**MMAD with Bias:**
```cpp
// First K iteration: init with bias
Mmad(mmadAtom.with(MmadParams{curM, curN, curK, 0, true}),
     l0CTensor, l0ATensor, l0BTensor, l0BiasTensor);

// Subsequent K iterations: accumulate
Mmad(mmadAtom.with(MmadParams{curM, curN, curK, 0, false}),
     l0CTensor, l0ATensor, l0BTensor);
```

**Pipeline Synchronization:**
```cpp
AscendC::Mutex::Lock<PIPE_MTE2>(L1_Index);    // Lock MTE2 pipe
Copy(copyGM2L1Atom, l1ATensor, src);            // GM → L1
AscendC::Mutex::Unlock<PIPE_MTE2>(L1_Index);

AscendC::Mutex::Lock<PIPE_MTE1>(L1_Index);    // Lock MTE1 pipe
Copy(copyL12L0AAtom, l0ATensor, l1ATensor);    // L1 → L0
AscendC::Mutex::Unlock<PIPE_MTE1>(L1_Index);

AscendC::Mutex::Lock<PIPE_M>(L0_Index);       // Lock Cube pipe
Mmad(mmadAtom, l0CTensor, l0ATensor, l0BTensor);  // MMAD
AscendC::Mutex::Unlock<PIPE_M>(L0_Index);
```

---

## 2. matmul (High-Level Matmul API)

**File:** `examples/01_simd_cpp_api/04_advanced_api/00_matmul/matmul/matmul.asc`

### 2.1 Overview

Uses the high-level `AscendC::Matmul` template class (not raw Tensor API atoms):
- Automatic data movement and tiling
- Built-in optimization
- TCubeTiling-based configuration

### 2.2 Key Patterns

**Matmul Object Declaration:**
```cpp
AscendC::Matmul<
    AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, AType>,
    AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, BType>,
    AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, CType>,
    AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, BiasType>,
    CFG_NORM>
    matmulObj;
```

**Initialization:**
```cpp
matmulObj.SetTensorA(aGlobal, IS_TRANS_A);
matmulObj.SetTensorB(bGlobal, IS_TRANS_B);
matmulObj.SetBias(biasGlobal);
matmulObj.IterateAll(cGlobal);
matmulObj.End();
```

**Tiling Generation (Host Side):**
```cpp
matmul_tiling::MultiCoreMatmulTiling tilingApi(*ascendcPlatform);
tilingApi.SetDim(ascendcPlatform->GetCoreNumAic());
tilingApi.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                   matmul_tiling::DataType::DT_FLOAT16, IS_TRANS_A);
tilingApi.SetBType(...);
tilingApi.SetCType(...);
tilingApi.SetBiasType(...);
tilingApi.SetOrgShape(M, N, K);
tilingApi.SetShape(M, N, K);
tilingApi.EnableBias(IS_BIAS);
tilingApi.SetBufferSpace(-1, -1, -1);
int64_t res = tilingApi.GetTiling(tilingData);
```

---

## 3. Key API Patterns Summary

### 3.1 Standard Kernel Structure

```cpp
#include "tensor_api/tensor.h"

__global__ __cube__ void kernel(__gm__ half* a, __gm__ half* b, __gm__ float* c, ...) {
    using namespace AscendC::Te;

    // 1. Copy tiling from GM
    // 2. Calculate core iteration info
    // 3. Create GM tensors
    auto gmAPtr = MakeMemPtr(a);
    auto gmATensor = MakeTensor(gmAPtr, MakeFrameLayout<NZLayoutPtn, half>(M, K));

    // 4. Create L1/L0 buffers and tensors
    __cbuf__ half l1A[BUFFER_SIZE];
    auto l1ATensor = MakeTensor(MakeMemPtr(l1A), MakeFrameLayout<NZLayoutPtn, half>(M, K));

    // 5. Create atoms
    auto copyGM2L1 = MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{});
    auto mmadAtom = MakeMmad(MmadOperation{}, MmadTraitDefault{});

    // 6. Main compute loop
    for (...) {
        // Copy: GM → L1 → L0
        Copy(copyGM2L1, l1ATensor, gmATensor.Slice(...));

        // MMAD
        Mmad(mmadAtom.with(MmadParams{m, n, k, 0, true}), l0CTensor, l0ATensor, l0BTensor);

        // Copy: L0C → GM
        Copy(copyL0C2GM, gmCTensor.Slice(...), l0CTensor);
    }
}
```

### 3.2 Slice Pattern

```cpp
// Slice from global tensor
auto subTensor = globalTensor.Slice(
    MakeCoord(rowOffset, colOffset),  // Starting coordinate
    MakeShape(tileM, tileN)           // Slice shape
);

// The slice:
// 1. Offsets engine pointer by layout(coord)
// 2. Creates new layout with min(remaining, sliceShape)
```

### 3.3 Batch Layout Pattern

```cpp
// Create batched tensor
auto batchedLayout = MakeFrameLayout<NZLayoutPtn>(B, M, N);
// Shape: (B, ((16, M/16), (C0, N/C0)))
// Stride: (M*N, frameStride)

// Extract single batch
auto singleBatch = batchedTensor.Slice(
    MakeCoord(batchIdx, 0, 0),
    MakeShape(1, M, N)
);

// Or use MakeSingleBatchSubTensor
auto singleBatch = MakeSingleBatchSubTensor(batchedTensor, batchIdx);
```

### 3.4 with() Trait Modification

```cpp
// Create base atom
auto atom = MakeMmad(MmadOperation{}, MmadTraitDefault{});

// Modify traits at compile time
auto customAtom = atom.with(MmadParams{m, n, k, unitFlag, cmatrixInitVal});

// The new atom carries modified traits
customAtom.Call(dst, fm, filter);
```

---

## 4. Test Patterns

### 4.1 Basic Structure Tests

```cpp
// Layout construction
auto layout = MakeLayout(MakeShape(2, 3, 4), MakeStride(12, 4, 1));
EXPECT_EQ(Std::get<0>(layout.Shape()), 2);

// Layout metrics
auto layout = MakeLayout(MakeShape(3, 4), MakeStride(7, 1));
EXPECT_EQ(Rank(layout), 2);
EXPECT_EQ(Size(layout), 12);
EXPECT_EQ(Capacity(layout), 21);

// Crd2Idx
auto coord = MakeCoord(MakeCoord(1, 2), MakeCoord(3, 4));
auto idx = Crd2Idx(coord, shape, stride);
```

### 4.2 Squeeze Tests

```cpp
// Mode 1: by index
auto layout = MakeLayout(MakeShape(_1{}, _4{}, _1{}));
auto squeezed = Squeeze<1>(layout);
static_assert(decltype(squeezed)::rank == 2);

// Mode 2: by pattern
auto squeezed2 = Squeeze(layout, MakeCoord(_1{}, _, _1{}));
static_assert(decltype(squeezed2)::rank == 2);
```

### 4.3 Copy Tests

```cpp
// Create tensors
auto gmTensor = MakeTensor(MakeMemPtr<Location::GM>(src), MakeFrameLayout<NDExtLayoutPtn>(M, N));
auto l1Tensor = MakeTensor(MakeMemPtr<Location::L1>(dst), MakeFrameLayout<NDExtLayoutPtn>(M, N));

// Create atom and copy
auto atom = MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{});
atom.Call(l1Tensor, gmTensor);

// Or use Copy function
Copy(MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{}), l1Tensor, gmTensor);
```
