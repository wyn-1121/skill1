AscendC Tensor API Overview
1. Overview

AscendC is Huawei's programming framework for Ascend NPU.

Tensor API is the core abstraction for tensor operations on NPU.

Key features:

Tensor representation
Layout algebra
Copy operations
Matrix multiply accumulate (Mmad)
Hardware-specific optimizations

2. Architecture

2.1 Software Hierarchy

Application Layer

↓

Kernel Layer

↓

Tensor API Layer

↓

Basic API Layer

↓

Hardware Layer

2.2 Tensor API Components

Tensor Abstraction

tensor/ directory

Layout System

layout.h

Copy Operations

algorithm/copy.h

Matrix Operations

algorithm/mmad.h

Atom Layer

atom/ directory

3. Tensor Abstraction

3.1 Tensor Definition

Location: include/tensor_api/tensor/tensor.h

Core function:

template <typename Iterator, typename... Args>
__aicore__ inline constexpr auto MakeTensor(const Iterator& iter, const Args&... args);

A tensor contains:

Data pointer (Iterator)
Layout information
Shape and stride

3.2 Tensor Construction

Example:

auto tensor = Te::MakeTensor(data_ptr, layout);

3.3 Tensor Types

Global Tensor

Data in global memory

Local Tensor

Data in local memory (UB/L1)

4. Layout System

4.1 Layout Definition

Location: include/tensor_api/tensor/layout.h

Core functions:

// Create layout with shape and stride
template <typename T, typename U>
__aicore__ inline constexpr auto MakeLayout(const T& shape, const U& stride);

// Create shape
template <typename... Ts>
__aicore__ inline constexpr Shape<Ts...> MakeShape(const Ts&... t);

// Create stride
template <typename... Ts>
__aicore__ inline constexpr Stride<Ts...> MakeStride(const Ts&... t);

4.2 Layout Algebra

CuTe-inspired layout system:

Layout = Shape + Stride

Example:

// Row-major layout
auto shape = Te::MakeShape(128, 128);
auto stride = Te::MakeStride(128, 1);
auto layout = Te::MakeLayout(shape, stride);

// Column-major layout
auto layout = Te::MakeLayout(Te::MakeShape(128, 128), Te::MakeStride(1, 128));

4.3 Layout Operations

Cosize: Total elements in layout
Rank: Number of dimensions
Size: Elements in specific dimension
Select: Select sub-layout
Capacity: Total memory capacity

5. Copy Operations

5.1 Copy Atom

Location: include/tensor_api/algorithm/copy.h

Core function:

template <typename AtomType, typename DstTensor, typename SrcTensor>
__aicore__ inline void Copy(const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src);

5.2 Copy Construction

template <typename CopyOperationType>
__aicore__ inline constexpr auto MakeCopy(const CopyOperationType& copyOperation);

5.3 Copy with Quantization

template <typename AtomType, typename DstTensor, typename SrcTensor, typename QuantParam>
__aicore__ inline void Copy(
    const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src, const QuantParam& quant);

6. Matrix Multiply Accumulate

6.1 Mmad Atom

Location: include/tensor_api/algorithm/mmad.h

Core function:

template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst, const FmTensor& fm, const FilterTensor& filter);

6.2 Mmad with Bias

template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor, typename BiasTensor>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst, const FmTensor& fm, const FilterTensor& filter,
    const BiasTensor& bias);

6.3 Mmad Construction

template <typename MmadOperationType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation);

7. Atom Layer

7.1 Copy Atom

Location: include/tensor_api/atom/cube/copy_atom.h

Provides:

Data movement operations
Memory access patterns
Hardware instruction mapping

7.2 Mmad Atom

Location: include/tensor_api/atom/cube/mmad_atom.h

Provides:

Matrix multiply accumulate
Tensor Core operations
Hardware computation mapping

8. Memory Hierarchy

8.1 Memory Types

Global Memory (GM):

Large capacity
High latency
Used for input/output

Unified Buffer (UB):

Medium capacity
Low latency
Used for intermediate data

L1 Buffer:

Small capacity
Lowest latency
Used for registers

8.2 Data Flow

Global Memory

↓

Local Memory (UB)

↓

Compute Unit (Cube/Vector)

↓

Local Memory (UB)

↓

Global Memory

9. Basic API

9.1 Operator Types

Location: include/basic_api/

Key operators:

Data Copy: kernel_operator_data_copy_intf.h
Matrix Multiply: kernel_operator_mm_intf.h
Vector Operations: kernel_operator_vec_*.h
Binary Operations: kernel_operator_vec_binary_intf.h

9.2 Data Copy

Functions:

DataCopy: Global to local
Duplicate: Initialize tensor
Gather: Gather data
Scatter: Scatter data

9.3 Matrix Operations

Functions:

Mmad: Matrix multiply accumulate
MmadConv: Convolution operation

10. Examples

10.1 SIMD API Example

Location: examples/01_simd_cpp_api/

Demonstrates:

Basic SIMD operations
Tensor operations
Data movement

10.2 SIMD C API Example

Location: examples/02_simd_c_api/

Demonstrates:

C-style API usage
Low-level operations

10.3 SIMT API Example

Location: examples/03_simt_api/

Demonstrates:

SIMT programming model
Thread-level operations

10.4 Hybrid Example

Location: examples/05_simd_simt_hybrid/

Demonstrates:

SIMD + SIMT hybrid programming
Optimized kernel design

11. vs CUTLASS Comparison

11.1 Target Hardware

CUTLASS: NVIDIA GPU (CUDA)
AscendC: Huawei Ascend NPU (CANN)

11.2 Programming Model

CUTLASS:

CUDA kernels
Thread blocks, warps, threads
Tensor Cores

AscendC:

NPU kernels
Cube/Vector units
Tensor operators

11.3 Abstraction Level

CUTLASS:

Low-level template library
Explicit thread management
Hardware-specific optimizations

AscendC:

Higher-level API
Implicit parallelism
Hardware abstraction

11.4 Key Differences

Feature: CUTLASS vs AscendC
Hardware: NVIDIA GPU vs Huawei NPU
Language: CUDA C++ vs C/C++ for NPU
Tensor Core: mma.sync, wgmma vs Cube unit
Memory: Shared memory vs UB/L1
Programming: Thread-based vs Task-based

12. Extension Points

12.1 Custom Copy Operations

Define custom CopyAtom
Implement memory access patterns
Map to hardware instructions

12.2 Custom Mmad Operations

Define custom MmadAtom
Implement matrix operations
Map to Cube unit

12.3 Custom Layouts

Define custom layout patterns
Optimize for hardware
Map to memory hierarchy

13. Best Practices

13.1 Memory Management

Use appropriate memory types
Minimize data movement
Optimize data reuse

13.2 Computation

Use Cube unit for matrix ops
Use Vector unit for element-wise ops
Overlap computation and data movement

13.3 Optimization

Profile bottlenecks
Use appropriate tile sizes
Optimize memory access patterns

14. Expert Knowledge Summary

AscendC Tensor API provides:

Tensor abstraction for NPU
Layout algebra for memory mapping
Copy operations for data movement
Mmad operations for matrix computation
Hardware-specific optimizations

An AscendC expert should understand:

Tensor API structure
Layout system
Copy and Mmad operations
Memory hierarchy
Hardware-specific optimizations
