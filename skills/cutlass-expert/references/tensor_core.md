CUTLASS Tensor Core Guide
1. Overview

Tensor Cores are specialized hardware units for matrix multiplication.

Key features:

Accelerate matrix multiply-accumulate operations
Significantly higher throughput than CUDA cores
Support various data types
Available since Volta architecture

2. Tensor Core Evolution

2.1 Volta (SM70)

First generation Tensor Cores.

Instructions:

wmma (Warp Matrix Multiply Accumulate)

Features:

16x16x16 matrix operations
FP16 input, FP32 accumulator

2.2 Turing (SM75)

Enhanced Tensor Cores.

Instructions:

wmma (enhanced)
mma.sync

Features:

INT8 support
Higher throughput
More flexible shapes

2.3 Ampere (SM80)

Advanced Tensor Cores.

Instructions:

mma.sync
cp.async (async copy)

Features:

TF32 support
BF16 support
FP64 support
Sparse Tensor Cores

2.4 Hopper (SM90)

Latest generation Tensor Cores.

Instructions:

wgmma (Warp Group MMA)
TMA (Tensor Memory Accelerator)

Features:

FP8 support
Larger matrix shapes
Warp specialization
Distributed shared memory

3. Tensor Core Instructions

3.1 mma.sync (Ampere)

Synchronous matrix multiply-accumulate.

Operation:

D = A × B + C

Shapes:

16x8x16 (FP16)
16x8x32 (INT8)
etc.

Example:

mma.sync.aligned.m16n8k16.row.col.f16.f16.f32.f32
    {d0, d1, d2, d3},
    {a0, a1},
    {b0, b1},
    {c0, c1, c2, c3};

3.2 wgmma (Hopper)

Warp Group Matrix Multiply Accumulate.

Hierarchy:

Warp Group (4 warps)
wgmma instruction
Tensor Core

Advantages:

Larger matrix shapes
Higher throughput
Better utilization

Example:

wgmma.mma_async.sync.aligned.m64n128k32.f16.f16.f32
    {d0, d1, ...},
    {a0, a1, ...},
    {b0, b1, ...},
    {c0, c1, ...};

3.3 cp.async (Ampere)

Asynchronous memory copy.

Purpose:

Overlap memory and computation
Reduce synchronization overhead

Flow:

Global Memory

↓

cp.async

↓

Shared Memory

4. Data Types

4.1 Input Types

FP16:

16-bit floating point
Common for deep learning
Good precision/speed balance

BF16:

Brain Float 16
Better numerical stability than FP16
Used in training

TF32:

TensorFloat-32
32-bit with reduced mantissa
Fast but lower precision

INT8:

8-bit integer
High throughput
Used for quantized models

FP8:

8-bit floating point
Hopper support
Lowest precision

4.2 Accumulator Types

FP32:

32-bit floating point
High precision
Common accumulator type

FP16:

Lower precision
Faster but less accurate

4.3 Compute Types

float:

32-bit compute
High precision

half_t:

16-bit compute
Faster but less precise

5. CUTLASS Tensor Core Abstraction

5.1 OpClassTensorOp

Tag for Tensor Core operations.

Example:

using Gemm = cutlass::gemm::device::Gemm<
    half_t,                    // Input type
    cutlass::layout::RowMajor,
    half_t,
    cutlass::layout::ColumnMajor,
    float,                     // Accumulator type
    cutlass::layout::RowMajor,
    float,                     // Compute type
    cutlass::arch::OpClassTensorOp,  // Tensor Core
    cutlass::arch::Sm80        // Architecture
>;

5.2 MMA Atom

Lowest-level Tensor Core operation.

Provides:

Hardware instruction mapping
Data type support
Shape configuration

Example:

using MMA_Atom = cutlass::gemm::Mma <
    Shape<16, 8, 16>,  // MMA shape
    half_t,            // A type
    half_t,            // B type
    float              // C type
>;

5.3 Tiled MMA

Distributes MMA across threads.

Combines:

MMA instruction
Thread layout
Operand layout

Example:

using TiledMma = cutlass::gemm::TiledMma <
    MMA_Atom,
    Layout<Shape<_2, _2, _1>>  // Thread layout
>;

6. Tensor Core Configuration

6.1 Tile Shape

Thread Block Tile:

Larger tile → More data reuse
Larger tile → More register usage

Warp Tile:

Balanced warp workload
Optimal instruction efficiency

MMA Tile:

Hardware-defined shapes
Architecture-specific

6.2 Pipeline Stages

More stages:

Better latency hiding
More shared memory

Fewer stages:

Less shared memory
Less latency hiding

6.3 Shared Memory

Stores:

Input tiles
Pipeline buffers

Optimization:

Avoid bank conflicts
Use double buffering

7. Architecture-Specific Optimization

7.1 Ampere Optimization

Features:

mma.sync
cp.async
Shared memory pipeline

Optimization:

Async copy + Double buffer + mma.sync

7.2 Hopper Optimization

Features:

wgmma
TMA
Warp specialization
Thread Block Cluster

Optimization:

WGMMA + TMA + Warp specialization

7.3 Blackwell Optimization

Features:

Enhanced Tensor Cores
FP4 support
Improved sparse support

8. Tensor Core Utilization

8.1 Measuring Utilization

Check:

MMA instruction count
Tensor Core active cycles
Overall throughput

8.2 Improving Utilization

Increase tile size
Improve data layout
Optimize pipeline
Use appropriate data types

9. Data Type Selection

9.1 Training

Use BF16:

Better numerical stability
Good throughput
Widely supported

Use FP16:

If BF16 not available
Good precision/speed balance

9.2 Inference

Use INT8:

Highest throughput
Lowest latency
Requires quantization

Use FP8:

Hopper support
Low precision
High throughput

9.3 High Precision

Use FP32:

Highest precision
Slower throughput
For sensitive computations

Use TF32:

Faster than FP32
Reduced precision
Good for many applications

10. Sparse Tensor Cores

10.1 Concept

Sparsity:

Many matrix elements are zero
Can skip zero computations
Significant speedup

10.2 AMPere Sparse Support

2:4 sparsity:

Every 4 elements, 2 are zero
Hardware-accelerated
2x throughput improvement

10.3 CUTLASS Sparse GEMM

Example:

15_ampere_sparse_tensorop_gemm

11. Tensor Core Debugging

11.1 Common Issues

Compilation Error:

Check data type support
Check architecture flag
Check instruction selection

Runtime Error:

Check memory alignment
Check shared memory size
Check synchronization

11.2 Verification

Compare with reference implementation
Check numerical accuracy
Validate performance

12. Expert Tensor Core Analysis

When analyzing Tensor Core usage:

Step 1: Identify Instructions

mma.sync
wgmma
wmma

Step 2: Determine Data Types

Input types
Accumulator type
Compute type

Step 3: Analyze Shapes

MMA shape
Tile shape
Thread layout

Step 4: Measure Performance

Tensor Core utilization
Overall throughput
Comparison to peak

13. Expert Knowledge Summary

Tensor Core is the main computation engine in CUTLASS.

Key concepts:

MMA instructions
Data types
Tile configuration
Pipeline optimization
Architecture-specific features

A CUTLASS expert should understand:

Tensor Core evolution
Instruction set differences
Data type trade-offs
Optimization strategies
Performance measurement
