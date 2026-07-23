# CuTe Source Code Deep Dive

## Overview

CuTe (Core Templates) is CUTLASS 3.x's foundational tensor algebra library. It provides the `Layout`, `Tensor`, `TiledMma`, `TiledCopy`, and `Swizzle` abstractions that power all CUTLASS 3.x kernels.

**Root**: `/Users/wyn/kernel-agent/source/cutlass/include/cute/`

---

## 1. Layout Algebra (`layout.hpp`, 1931 lines)

The `Layout` class is CuTe's central abstraction. Every memory access pattern in CuTe is expressed as a Layout.

### Core Model: Shape + Stride

```cpp
// From: include/cute/layout.hpp
// Layout<Shape, Stride> maps logical coordinates to memory offsets

// Example: A 3x4 row-major matrix
// Shape = (3, 4), Stride = (4, 1)
// offset(i, j) = i * 4 + j * 1

using Layout3x4 = Layout<Shape<_3, _4>, Stride<_4, _1>>;

// Example: A 4x3 column-major matrix
// Shape = (4, 3), Stride = (1, 4)
// offset(i, j) = i * 1 + j * 4

using Layout4x3 = Layout<Shape<_4, _3>, Stride<_1, _4>>;
```

### Layout Algebra Operations

```cpp
// From: include/cute/layout.hpp

// COMPLEMENT - given a layout, find the "missing" layout
// that together tiles the full range
Layout A = make_layout(make_shape(4, 3), make_stride(1, 4));
Layout B = complement(A);  // B covers the gaps in A

// COMPOSE - nested layout composition
// compose(A, B) = A(B(x)) for all x
Layout outer = make_layout(make_shape(2, 3), make_stride(1, 2));
Layout inner = make_layout(make_shape(4, 2), make_stride(1, 4));
Layout composed = composition(outer, inner);

// PRODUCT - Kronecker-like product of layouts
Layout C = product(A, B);

// DIVIDE - divide a layout by another
Layout D = logical_divide(A, B);

// FLATTEN - collapse nested shape/stride
Layout flat = flatten(A);
```

### Key Layout Functions

```cpp
// From: include/cute/layout.hpp

// Size: total number of elements
layout.size();      // Shape product
layout.size<0>();   // Size of mode 0

// Stride: memory stride per mode
layout.stride();    // Returns stride tuple
layout.stride<0>(); // Stride of mode 0

// is_expanded: whether layout has "expanded" modes (stride=0)
layout.is_expanded();

// is_identity: whether layout is identity (stride=1 for all)
layout.is_identity();

// is_packed: whether layout is compact (no gaps)
layout.is_packed();

// is_contiguous: whether mode-0 stride is 1
layout.is_contiguous();
```

### Layout Construction Patterns

```cpp
// From: include/cute/layout.hpp

// Row-major: stride = (N, 1)
auto row_major = make_layout(make_shape(M, N), make_stride(N, _1{}));

// Column-major: stride = (1, M)
auto col_major = make_layout(make_shape(M, N), make_stride(_1{}, M));

// General: stride = (s0, s1, ...)
auto general = make_layout(make_shape(M, N, K), make_stride(s0, s1, s2));

// Auto-calculate stride (packed, compact)
auto packed = make_layout(make_shape(M, N));  // stride = (N, 1)
```

---

## 2. Tensor (`tensor_impl.hpp`, ~800 lines)

A `Tensor` combines a `Layout` with an `Engine` (the actual storage).

### Tensor Types

```cpp
// From: include/cute/tensor_impl.hpp

// Tensor<Engine, Layout> is the core type
// Engines:
//   - GlobalPtr<T>       : Points to global memory
//   - SharedPtr<T>       : Points to shared memory
//   - RegisterPtr<T>     : Points to registers
//   - Array<T, N>        : Register-backed array

// Making tensors
auto tensor = make_tensor(global_ptr, layout);
auto reg_tensor = make_tensor(reg_array, layout);
auto smem_tensor = make_tensor(smem_ptr, smem_layout);
```

### Tensor Access

```cpp
// From: include/cute/tensor_impl.hpp

// Logical access (using layout)
tensor(c, m, n);  // Access element at coordinate (c, m, n)

// Physical access (raw pointer offset)
tensor.data()[physical_index];

// Layout of tensor
tensor.layout();   // Returns Layout
tensor.stride();   // Returns stride

// Slice a tensor
auto sliced = tensor(make_coord(_, m), n);  // Slice mode-0, fix m, n
```

### Tensor Algebra

```cpp
// From: include/cute/tensor_impl.hpp

// Arithmetic (element-wise)
auto C = A + B;
auto C = A * B;
auto C = A / B;

// Scaling
auto C = alpha * A;

// Reduction
auto sum = reduce(A, plus{});
auto max_val = reduce(A, max{});

// Reshape (re-layout, no data move)
auto reshaped = make_tensor(A.data(), make_layout(new_shape, new_stride));

// Tile: partition tensor into tiles
auto tiled = tiled_divide(A, tile_shape);
```

---

## 3. Atoms - Thread-Level Operations

### MMA Atom (`atom/mma_atom.hpp`)

```cpp
// From: include/cute/atom/mma_atom.hpp

// An MMA atom is a thread-level matrix multiply operation
// It defines the shape and behavior of a single mma instruction

// SM80 MMA atom example:
//   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
MmaAtom<MmaOperator::MMA, 
        Shape<_16, _8, _16>,    // M16N8K16
        Float32,                // Accumulator type
        Layout<Shape<_2, _2, _1>>,  // Thread layout (4 threads)
        Layout<Shape<_2, _2, _1>>>   // Value layout
    sm80_mma_f16_f16_f32;

// The atom defines:
// 1. Instruction shape (M16N8K16)
// 2. Thread-to-data mapping (which thread holds what)
// 3. Data types (input/output)
```

### Copy Atom (`atom/copy_atom.hpp`)

```cpp
// From: include/cute/atom/copy_atom.hpp

// A copy atom is a thread-level copy operation
// Examples:
//   ldmatrix: Load matrix from shared memory to registers
//   cp.async: Asynchronous copy from global to shared memory
//   lds.128:  Load 128-bit from shared memory

CopyAtom<UniversalCopy<uint128_t>, float> sm80_ldg128;
CopyAtom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, float> sm80_cp_async;
CopyAtom<SM75_U32x4_LDSM_N, half_t> sm75_ldmatrix;
```

### Partitioner (`atom/partitioner.hpp`)

```cpp
// From: include/cute/atom/partitioner.hpp

// Partitioner distributes an atom across threads/warps
// Key abstraction: TiledMma, TiledCopy

// TiledMma: Distributes MMA across warps
TiledMma tiled_mma = make_tiled_mma(
    SM80_16x8x16_F32F16F16F32_TN{},  // Base MMA atom
    Layout<Shape<_1, _2, _1>>);       // Tile across 2 warps

// TiledCopy: Distributes copy across warps
TiledCopy tiled_copy = make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, float>{},
    Layout<Shape<_1, _32, _1>>{},     // Thread layout
    Layout<Shape<_1, _1, _4>>{});     // Value layout (4 elements/thread)
```

---

## 4. Architecture-Specific Atoms

### SM80 MMA (`arch/mma_sm80.hpp`)

```cpp
// From: include/cute/arch/mma_sm80.hpp

// SM80 mma.sync atoms:
//   m16n8k16  - Main workhorse (FP16/BF16/INT8)
//   m8n8k128  - For INT4
//   m16n8k32  - For INT8 (2x k)

// Example: FP16 GEMM atom
struct SM80_16x8x16_F32F16F16F32_TN {
    // Instruction: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
    using Shape = Shape<_16, _8, _16>;
    using AType = half_t;
    using BType = half_t;
    using CType = float;
    // Thread layout: 4 threads in 2x2 arrangement
    using ThreadLayoutA = Layout<Shape<_2, _2, _1>>;
    using ThreadLayoutB = Layout<Shape<_2, _2, _1>>;
    // Value layout: each thread holds 2 elements
    using ValueLayoutA = Layout<Shape<_2, _2, _1>>;
    using ValueLayoutB = Layout<Shape<_2, _1, _1>>;
};

// TF32 variant
struct SM80_16x8x8_F32TF32TF32F32_TN {
    using Shape = Shape<_16, _8, _8>;
    using AType = tfloat32_t;
    using BType = tfloat32_t;
    using CType = float;
};
```

### SM90 WGMMA (`arch/mma_sm90.hpp`)

```cpp
// From: include/cute/arch/mma_sm90.hpp

// SM90 introduces wgmma (Warp Group MMA)
// Uses TMA for shared memory access
// Warp group: 4 consecutive warps (128 threads)

// Key WGMMA atoms:
//   m64n8k16  - FP16 WGMMA
//   m64n8k32  - FP16 WGMMA (larger k)
//   m64n8k4   - FP8 WGMMA

// Example: FP16 WGMMA atom
struct SM90_64x8x16_F32F16F16F32_TN {
    // Instruction: wgmma.mma_async.m64n8k16.f32.f16
    using Shape = Shape<_64, _8, _16>;
    using AType = half_t;
    using BType = half_t;
    using CType = float;
    // Uses TMA descriptor for shared memory
    // Reads from smem_ptr via TMA
    // Accumulates across 128 threads (warp group)
};

// FP8 variant (SM90+)
struct SM90_64x8x32_F32E4M3E4M3F32_TN {
    using Shape = Shape<_64, _8, _32>;
    using AType = float_e4m3_t;
    using BType = float_e4m3_t;
    using CType = float;
};
```

### SM80 Copy (`arch/copy_sm80.hpp`)

```cpp
// From: include/cute/arch/copy_sm80.hpp

// SM80 copy atoms:
//   cp.async        - Async global→shared (with commit/wait)
//   lds/sts         - Shared memory load/store
//   ldg/stg         - Global memory load/store
//   ldmatrix        - Load matrix from shared to registers

// Example: cp.async atom
struct SM80_CP_ASYNC_CACHEGLOBAL<uint128_t> {
    // cp.async.ca.shared.global [smem], [gmem], 16
    // Copies 16 bytes asynchronously
    static void copy(uint128_t* smem_ptr, const uint128_t* gmem_ptr) {
        uint32_t smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem_ptr));
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 16;\n"
            :: "r"(smem_addr), "l"(gmem_ptr));
    }
};

// Example: ldmatrix atom
struct SM75_U32x4_LDSM_N {
    // ldmmatrix.sync.aligned.m8n8.x4.shared.b16
    // Loads 4x8 matrices from shared memory to registers
    // Used in warp-level GEMM
};
```

---

## 5. Swizzle (`swizzle.hpp`)

Swizzle functions avoid shared memory bank conflicts by XORing address bits.

```cpp
// From: include/cute/swizzle.hpp

// Swizzle<B, M, S> applies a bitwise swizzle:
//   result = x ^ ((x >> B) & mask)
// where mask depends on M and S

// B: base bit (start bit)
// M: number of bits to swizzle
// S: stride of swizzle

// Example: 3-bit swizzle starting at bit 3
Swizzle<3, 3, 3> swizzle;

// How it works:
// Original address bits:  [A6 A5 A4 A3 A2 A1 A0]
// After swizzle:          [A6 A5 A4 A1^A3 A0^A2 A1 A0]
// (bits are XORed based on swizzle pattern)

// Common swizzle patterns:
// For 8 banks (32-bit elements):
Swizzle<3, 3, 3> bank_swizzle;  // Standard 3-bit swizzle

// For 32 banks:
Swizzle<5, 3, 3> bank_swizzle_32;

// Application: tile swizzle on shared memory layout
auto swizzled_layout = tile(
    smem_layout,
    Layout<Shape<_32, _8>>{},     // 32 rows, 8 cols
    swizzle);
```

**Bank conflict avoidance**:
```
Without swizzle:
  Thread 0: addr 0   → bank 0
  Thread 1: addr 32  → bank 0  (CONFLICT!)
  Thread 2: addr 64  → bank 0  (CONFLICT!)

With swizzle<3,3,3>:
  Thread 0: addr 0   → bank 0
  Thread 1: addr 32  → bank 4  (NO CONFLICT)
  Thread 2: addr 64  → bank 2  (NO CONFLICT)
```

---

## 6. Algorithm (`algorithm/gemm.hpp`)

CuTe provides GEMM algorithms at multiple levels of abstraction.

### Thread-Level GEMM

```cpp
// From: include/cute/algorithm/gemm.hpp

// Thread GEMM: each thread computes a small tile
// Uses MMA atom directly

template <class MMA, class ATensor, class BTensor, class CTensor>
void gemm_mma(MMA mma, ATensor& A, BTensor& B, CTensor& C) {
    // A: thread's portion of A matrix (register tensor)
    // B: thread's portion of B matrix (register tensor)
    // C: thread's output tile (register tensor)
    
    // Each thread executes:
    for (int k = 0; k < K; k += K_atom) {
        mma.apply(A(make_coord(_, _, k)), 
                  B(make_coord(_, _, k)), 
                  C);
    }
}
```

### Warp-Level GEMM

```cpp
// From: include/cute/algorithm/gemm.hpp

// Warp GEMM: warp cooperates on a larger tile
// Uses TiledMma to partition across warp lanes

template <class TiledMma, class ATensor, class BTensor, class CTensor>
void gemm_warp(TiledMma tiled_mma, 
               ATensor& A,      // Warp's A tile (shared memory)
               BTensor& B,      // Warp's B tile (shared memory)  
               CTensor& C) {    // Warp's C tile (registers)
    
    // Partition A, B for this warp
    auto thr_mma = tiled_mma.get_slice(threadIdx.x);
    auto tCrA = thr_mma.partition_A(A);
    auto tCrB = thr_mma.partition_B(B);
    auto tCrC = thr_mma.partition_C(C);
    
    // Warp-level GEMM loop
    for (int k = 0; k < K; k += K_tile) {
        // Load A, B to registers (ldmatrix)
        // Execute mma.sync
        // Accumulate in registers
    }
}
```

### Cooperative GEMM (TiledMma)

```cpp
// From: include/cute/algorithm/gemm.hpp

// Cooperative GEMM: multiple warps cooperate on a tile
// This is the abstraction used in CUTLASS 3.x kernels

// Example: 16x16x16 tile across 4 warps
auto tiled_mma = make_tiled_mma(
    SM80_16x8x16_F32F16F16F32_TN{},
    Layout<Shape<_2, _2, _1>>{});  // 2x2 warp arrangement

// tiled_mma covers:
//   - 4 warps (128 threads)
//   - Each warp handles 8x8 of the 16x16 tile
//   - Each warp uses 2 mma instructions (k=16, m16n8k16)
```

---

## 7. Key Abstractions Summary

### TiledMma

```cpp
// TiledMma distributes MMA across warps/threads
// Created from an MMA atom + tile shape

auto tiled_mma = make_tiled_mma(
    MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>{},
    Layout<Shape<_1, _2, _1>>{});  // Tile across 2 warps in N dimension

// TiledMma provides:
// - get_slice(thread_idx) → MMA fragment for this thread
// - partition_A(A) → thread's portion of A
// - partition_B(B) → thread's portion of B
// - partition_C(C) → thread's portion of C
// - atom_shape_mma() → base MMA shape
// - tile_mma_n() → total tile covered
```

### TiledCopy

```cpp
// TiledCopy distributes copy across warps/threads
// Created from a copy atom + thread layout + value layout

auto tiled_copy = make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, float>{},
    Layout<Shape<_1, _32, _1>>{},     // 32 threads in N dim
    Layout<Shape<_1, _1, _4>>{});     // 4 elements per thread

// TiledCopy provides:
// - get_slice(thread_idx) → copy fragment
// - partition_S(src) → source partition
// - partition_D(dst) → destination partition
// - copy(src, dst) → execute the copy
```

### TiledLayout

```cpp
// TiledLayout is a layout with tiled structure
// Often used for shared memory layout

auto tiled_layout = make_tiled_layout(
    Layout<Shape<_64, _64>, Stride<_1, _64>>{},  // Base layout
    Layout<Shape<_32, _8>>{});  // Tile shape

// TiledLayout allows:
// - Tile-level access
// - Complement computation
// - Swizzle application
```

---

## 8. CuTe vs CUTLASS 2.x Comparison

| Concept | CUTLASS 2.x | CuTe |
|---------|-------------|------|
| Memory layout | `PitchLinear`, `RowMajor` | `Layout<Shape, Stride>` |
| Thread distribution | `ThreadMap` | `TiledMma`, `TiledCopy` |
| MMA abstraction | `threadblock::Mma`, `warp::Mma` | `MMA_Atom`, `TiledMma` |
| Copy abstraction | `Iterator`, `PredicatedTileIterator` | `Copy_Atom`, `TiledCopy` |
| Bank conflict | Manual swizzle in layout | `Swizzle<B,M,S>` |
| Tile shape | Static `GemmShape<M,N,K>` | Dynamic `Shape` |
| Accumulator | Separate register allocation | `Tensor<Register>` |

---

## 9. Reference: Key File Paths

| File | Lines | Content |
|------|-------|---------|
| `include/cute/layout.hpp` | 1931 | Layout algebra core |
| `include/cute/tensor_impl.hpp` | ~800 | Tensor implementation |
| `include/cute/atom/mma_atom.hpp` | ~600 | MMA atom definition |
| `include/cute/atom/copy_atom.hpp` | ~500 | Copy atom definition |
| `include/cute/atom/partitioner.hpp` | ~700 | TiledMma, TiledCopy |
| `include/cute/arch/mma_sm80.hpp` | ~400 | SM80 mma.sync atoms |
| `include/cute/arch/mma_sm90.hpp` | ~300 | SM90 wgmma atoms |
| `include/cute/arch/copy_sm80.hpp` | ~350 | SM80 cp.async atoms |
| `include/cute/swizzle.hpp` | ~200 | Swizzle functions |
| `include/cute/algorithm/gemm.hpp` | ~500 | GEMM algorithms |
