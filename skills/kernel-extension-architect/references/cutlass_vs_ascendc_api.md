# CUTLASS vs AscendC API Comparison

## 1. Overview

CUTLASS and AscendC provide high-level abstractions for tensor computation on GPU and NPU respectively. While both aim to efficiently map mathematical operations onto hardware, they differ significantly in their abstraction levels and API designs.

**Important**: These platforms have fundamentally different design philosophies. API comparisons are conceptual mappings, not direct equivalences.

## 2. Tensor Creation

### 2.1 CUTLASS: TensorRef / TensorView

CUTLASS uses CuTe's `Tensor` abstraction (Engine + Layout):

```cpp
// CuTe Tensor: Engine + Layout
auto layout = cute::make_layout(cute::make_shape(128, 128), cute::make_stride(128, 1));
auto tensor = cute::make_tensor(gmem_ptr, layout);

// TensorRef: Non-owning reference with pointer + layout
TensorRef ref_A(A_ptr, layout_A);

// TensorView: Non-owning view (similar to TensorRef)
TensorView view_A(A_ptr, shape_A, stride_A);
```

Key characteristics:
- **Engine + Layout separation**: Engine describes storage location (gmem/smem/rmem); Layout describes memory mapping
- **Template-based**: Strongly typed at compile time
- **Rich layout algebra**: Layouts participate in composition, product, divide operations

### 2.2 AscendC: MakeTensor

AscendC uses `Te::MakeTensor` with DataFormat-based memory management:

```cpp
// Basic tensor
auto tensor = Te::MakeTensor(data_ptr);

// Tensor with layout
auto shape = Te::MakeShape(128, 128);
auto stride = Te::MakeStride(128, 1);
auto layout = Te::MakeLayout(shape, stride);
auto tensor = Te::MakeTensor(data_ptr, layout);

// Tensor from another tensor
auto new_tensor = Te::MakeTensor(old_tensor, new_layout);
```

Key characteristics:
- **GlobalTensor / LocalTensor**: Explicit memory location awareness
- **DataFormat-driven**: FORMAT_ND, FORMAT_FRACTAL_NZ control actual memory layout
- **Layout as descriptor**: Layout is queried (Cosize, Rank, Size), not composed algebraically

### 2.3 Comparison Table

| Feature | CUTLASS (CuTe) | AscendC |
|---------|----------------|---------|
| Core Type | `Tensor<Engine, Layout>` | `MakeTensor(ptr, layout)` |
| Engine | gmem/smem/rmem (compile-time) | GlobalTensor/LocalTensor |
| Layout System | Full algebra (composition, product, divide) | Query operations (Cosize, Rank, Size) |
| Shape Creation | `make_shape(Int<M>{}, Int<N>{})` | `Te::MakeShape(M, N)` |
| Stride Creation | `make_stride(Int<S1>{}, Int<S2>{})` | `Te::MakeStride(S1, S2)` |
| Memory Binding | `make_tensor(pointer, layout)` | `MakeTensor(pointer, layout)` |

## 3. Layout System

### 3.1 CUTLASS: make_layout

CuTe provides a complete Layout algebra system:

```cpp
// Row-major
auto layout = cute::make_layout(
    cute::make_shape(128, 128),
    cute::make_stride(128, 1)
);

// Column-major
auto layout = cute::make_layout(
    cute::make_shape(128, 128),
    cute::make_stride(1, 128)
);

// Layout algebra operations
auto composed = layout_a(layout_b);          // Composition
auto product = layout_a * layout_b;          // Product
auto divided = layout_a / thread_layout;     // Divide
auto coalesced = cute::coalesce(layout);     // Coalesce
```

Layout algebra capabilities:
- **Composition**: `R(c) = A(B(c))` — function composition of layouts
- **Product**: Replicate one layout according to another
- **Divide**: Partition a layout by another
- **Coalesce**: Merge adjacent dimensions with stride-1
- **Rank / Depth / Size**: Query layout properties

### 3.2 AscendC: MakeLayout

AscendC provides basic layout construction and query:

```cpp
// Row-major layout
auto shape = Te::MakeShape(128, 128);
auto stride = Te::MakeStride(128, 1);
auto layout = Te::MakeLayout(shape, stride);

// Column-major layout
auto layout = Te::MakeLayout(
    Te::MakeShape(128, 128),
    Te::MakeStride(1, 128)
);

// Query operations
auto total = Te::Cosize(layout);       // Total elements
auto dims = Te::Rank(layout);          // Number of dimensions
auto dim0_size = Te::Size<0>(layout);  // Size of dimension 0
auto sub = Te::Select<0>(layout);      // Select sub-layout
auto idx = Te::Crd2Idx(coord, shape, stride);  // Coordinate to index
```

### 3.3 MakeFrameLayout (AscendC-specific)

AscendC provides `MakeFrameLayout` for hardware-specific patterns:

```cpp
// Frame layout for Cube Unit patterns
auto frame_layout = Te::MakeFrameLayout<LayoutPattern, TraitType>(args...);
```

This creates layouts that align with NPU hardware data formats (e.g., FRACTAL_NZ for Cube Unit).

### 3.4 Layout Comparison

| Operation | CUTLASS (CuTe) | AscendC |
|-----------|----------------|---------|
| Create | `make_layout(shape, stride)` | `Te::MakeLayout(shape, stride)` |
| Shape | `make_shape(...)` | `Te::MakeShape(...)` |
| Stride | `make_stride(...)` | `Te::MakeStride(...)` |
| Composition | `layout_a(layout_b)` | N/A (use DataFormat) |
| Product | `layout_a * layout_b` | N/A |
| Divide | `layout_a / layout_b` | N/A |
| Coalesce | `coalesce(layout)` | N/A |
| Cosize | `size(layout)` | `Te::Cosize(layout)` |
| Rank | `rank(layout)` | `Te::Rank(layout)` |
| Size | `size<Dim>(layout)` | `Te::Size<Dim>(layout)` |
| Select | `layout(group)` | `Te::Select<Dim>(layout)` |
| Frame Layout | N/A | `Te::MakeFrameLayout<>()` |

**Critical difference**: CUTLASS layouts are algebraic objects that participate in computation; AscendC layouts are memory descriptors that are queried.

## 4. Copy Operations

### 4.1 CUTLASS: CopyAtom

```cpp
// Define Copy Atom type
using GmemCopyAtom = cute::Copy_Atom<
    cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, float>;

// Create tiled copy
auto gmem_tiled_copy = cute::make_tiled_copy(
    GmemCopyAtom{},
    cute::Layout<cute::Shape<_32, _4>>{},  // Thread layout
    cute::Layout<cute::Shape<_1, _8>>{}    // Value layout
);

// Execute copy
cute::copy(gmem_tiled_copy, src_tensor, dst_tensor);
```

### 4.2 AscendC: CopyAtom + Copy

**Tensor API approach**:
```cpp
// Create copy atom
auto copy_atom = Te::MakeCopy(CopyOperation());

// Execute copy
Te::Copy(copy_atom, dst_tensor, src_tensor);

// Copy with quantization
Te::Copy(copy_atom, dst_tensor, src_tensor, quant_param);
```

**Basic API approach**:
```cpp
// Direct data copy
DataCopy(dst_local, src_global, count);

// Copy with padding/format conversion
DataCopy(dst_local, src_global, count, params);
```

### 4.3 Copy Comparison

| Feature | CUTLASS CopyAtom | AscendC Copy |
|---------|-----------------|--------------|
| Definition | `Copy_Atom<Operation, DataType>` | `Te::MakeCopy(CopyOperation())` |
| Execution | `cute::copy(atom, dst, src)` | `Te::Copy(atom, dst, src)` |
| Tiled Copy | `make_tiled_copy(atom, thread_layout, value_layout)` | N/A (DataCopy handles tiling) |
| Async | `cp.async` atom | `DataCopy` (hardware-managed) |
| Vectorized | Configurable via atom | `DataCopyPad` with params |
| Quantization | N/A | `Te::Copy(atom, dst, src, quant)` |

## 5. MMA Operations

### 5.1 CUTLASS: MmaAtom + TiledMma

```cpp
// Define MMA Atom
using MmaAtom = cute::MMA_Atom<
    cute::SM80_16x8x16_F16F16F32F16_TN>;

// Create Tiled MMA
auto tiled_mma = cute::make_tiled_mma(
    MmaAtom{},
    cute::Layout<cute::Shape<_2, _2, _1>>{}  // Thread layout
);

// Execute MMA
cute::gemm(tiled_mma, accumulator, tensor_a, tensor_b);
```

### 5.2 AscendC: MmadAtom + Mmad

**Tensor API approach**:
```cpp
// Create Mmad Atom
auto mmad_atom = Te::MakeMmad(MmadOperation());

// Execute Mmad
Te::Mmad(mmad_atom, dst_tensor, fm_tensor, filter_tensor);

// Mmad with bias
Te::Mmad(mmad_atom, dst_tensor, fm_tensor, filter_tensor, bias_tensor);
```

**Basic API approach**:
```cpp
// Direct Mmad
Mmad(dst_local, src0_local, src1_local, params);

// Mmad with bias
Mmad(dst_local, src0_local, src1_local, bias_local, params);

// Convolution
MmadConv(dst_local, input_local, weight_local, params);
```

### 5.3 MMA Comparison

| Feature | CUTLASS MmaAtom | AscendC MmadAtom |
|---------|-----------------|------------------|
| Definition | `MMA_Atom<SM80_16x8x16_F16F16F32F16_TN>` | `Te::MakeMmad(MmadOperation())` |
| Tiled MMA | `make_tiled_mma(atom, thread_layout)` | N/A (hardware-managed) |
| Execution | `cute::gemm(tiled_mma, D, A, B)` | `Te::Mmad(atom, dst, A, B)` |
| With Bias | Via epilogue fusion | `Te::Mmad(atom, dst, A, B, bias)` |
| Shapes | 16×8×16 (FP16), architecture-specific | Configurable M×N×K |
| Thread Mapping | Explicit via tiled_mma | Implicit (core-level) |

## 6. Epilogue / Vector Operations

### 6.1 CUTLASS: Epilogue

CUTLASS uses a dedicated epilogue system for output transformation:

```cpp
// Linear combination epilogue
using Epilogue = cutlass::epilogue::thread::LinearCombination<
    float, 4, 16, float>;

// Custom epilogue with activation
struct CustomEpilogue {
    template <typename T>
    __device__ T operator()(T accumulator, T input) {
        return activation(accumulator + input);
    }
};

// Epilogue fusion: bias + activation + quantization
// Applied after MMA accumulator
```

Epilogue capabilities:
- **LinearCombination**: `alpha * accumulator + beta * source`
- **Activation fusion**: ReLU, GELU, etc.
- **Bias addition**: Fuse bias add into epilogue
- **Quantization**: Int8 output conversion

### 6.2 AscendC: Vector Operations

AscendC uses Vector Unit for element-wise operations:

```cpp
// Binary operations
Add(dst_local, src0_local, src1_local, count);
Sub(dst_local, src0_local, src1_local, count);
Mul(dst_local, src0_local, src1_local, count);

// Unary operations
Relu(dst_local, src_local, count);
Exp(dst_local, src_local, count);
Cast(dst_local, src_local, RoundMode::CAST_NONE, count);

// Reduction
ReduceSum(dst_local, src_local, count);
ReduceMax(dst_local, src_local, count);
```

### 6.3 Epilogue/Vector Comparison

| Feature | CUTLASS Epilogue | AscendC Vector Ops |
|---------|-----------------|-------------------|
| Purpose | Output transformation after MMA | Element-wise operations |
| Architecture | Template-based functor system | Basic API function calls |
| Bias Add | Epilogue fusion | `Add(dst, acc, bias, count)` |
| Activation | Custom functor / LinearCombination | `Relu()`, `Exp()`, etc. |
| Quantization | Epilogue fusion | `Cast()` + `DataCopy` |
| Type Conversion | Via epilogue functor | `Cast(dst, src, mode, count)` |
| Reduction | Custom reduction kernels | `ReduceSum()`, `ReduceMax()` |

## 7. Pipeline / Synchronization

### 7.1 CUTLASS: pipeline.hpp

```cpp
// Pipeline with N stages
using Pipeline = cutlass::PipelineAsync<2>;  // 2-stage pipeline

// Pipeline usage in mainloop
Pipeline pipeline;
auto [state, slice] = pipeline.acquire();

// Load tile
cute::copy(...);

// Commit async group
cp_async.commit_group();

// Compute
cute::gemm(...);

// Wait for completion
cp_async.wait_group<0>();
pipeline.commit(state);
```

### 7.2 AscendC: PipeBarrier

```cpp
// Pipeline barrier
PipeBarrier();

// Barrier synchronization
barrier_sync(count);

// Pipeline pattern
DataCopy(ub_A, gm_A, count);  // Load
PipeBarrier();                  // Sync
Mmad(dst, A, B, params);       // Compute
PipeBarrier();                  // Sync
DataCopy(gm_C, dst, count);    // Store
```

### 7.3 Pipeline Comparison

| Feature | CUTLASS pipeline.hpp | AscendC PipeBarrier |
|---------|---------------------|---------------------|
| Type | Software pipeline | Hardware pipeline |
| Stages | Explicitly configured (2-5) | Implicit |
| Commit | `cp_async.commit_group()` | `PipeBarrier()` |
| Wait | `cp_async.wait_group<N>()` | `PipeBarrier()` |
| Double Buffer | Explicit buffer management | UB circular buffer |
| Latency Hiding | Async copy + pipeline | Cube/Vector overlap |

## 8. Slice and Sub-Tensor Operations

### 8.1 CUTLASS

```cpp
// CuTe tensor slicing
auto sub_tensor = cute::view(tensor, coord, shape);

// Layout-based slicing
auto tile = tensor(make_coord(i, j), cute::make_shape(tile_m, tile_n));
```

### 8.2 AscendC

```cpp
// Slice operation
auto coord = Te::MakeCoord(0, 0);
auto info = Te::MakeTile(64, 64);
auto sub_tensor = Te::Slice(tensor, coord, info);

// Squeeze operation
auto squeezed = Te::Squeeze<1>(tensor);
```

## 9. Extension Points Summary

### 9.1 CUTLASS Extension Points
- **Custom CopyAtom**: Define new data movement patterns
- **Custom MmaAtom**: Define new MMA operations
- **Custom Epilogue**: Add new output transformations
- **Custom Mainloop**: Modify computation pipeline
- **Layout algebra**: Compose new tensor mappings

### 9.2 AscendC Extension Points
- **Custom CopyAtom**: New data copy patterns
- **Custom MmadAtom**: New matrix operations
- **Custom Cube/Vector operations**: Extend compute capabilities
- **Custom Layout patterns**: Hardware-specific layouts
- **MakeFrameLayout**: NPU-specific layout patterns

## 10. API Translation Quick Reference

| CUTLASS API | AscendC API | Notes |
|-------------|-------------|-------|
| `make_tensor(ptr, layout)` | `Te::MakeTensor(ptr, layout)` | Tensor creation |
| `make_layout(shape, stride)` | `Te::MakeLayout(shape, stride)` | Layout creation |
| `make_shape(M, N)` | `Te::MakeShape(M, N)` | Shape creation |
| `make_stride(S1, S2)` | `Te::MakeStride(S1, S2)` | Stride creation |
| `Copy_Atom<>()` | `Te::MakeCopy()` | Copy atom creation |
| `cute::copy(atom, dst, src)` | `Te::Copy(atom, dst, src)` | Copy execution |
| `MMA_Atom<>()` | `Te::MakeMmad()` | MMA atom creation |
| `cute::gemm(mma, D, A, B)` | `Te::Mmad(atom, D, A, B)` | MMA execution |
| `LinearCombination<>` | `Add(dst, acc, bias, count)` | Bias addition |
| `cp_async` | `DataCopy(dst, src, count)` | Async copy |
| `__syncthreads()` | `barrier_sync(count)` | Synchronization |
| `PipelineAsync<N>` | `PipeBarrier()` | Pipeline sync |
| `layout_algebra operations` | `DataFormat + DataCopy` | Memory layout control |
