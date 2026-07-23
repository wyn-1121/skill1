AscendC Basic API Guide
1. Overview

Basic API provides low-level operations for AscendC programming.

Location: include/basic_api/

Categories:

Data Copy
Matrix Operations
Vector Operations
Binary Operations
Unary Operations
Reduction Operations

2. Data Copy Operations

2.1 DataCopy

Location: kernel_operator_data_copy_intf.h

Purpose:

Copy data between memory levels

Flow:

Global Memory (GM)

↓

Local Memory (UB)

↓

Local Memory (L1)

Functions:

DataCopy: Copy data
Duplicate: Initialize tensor
Gather: Gather data
Scatter: Scatter data

2.2 DataCopy Example

// Copy from GM to UB
DataCopy(dst_local, src_global, count);

// Copy with format conversion
DataCopy(dst_local, src_global, count, params);

2.3 Duplicate

Purpose:

Initialize tensor with constant value

Example:

// Initialize with zero
Duplicate(dst_local, 0.0f, count);

// Initialize with value
Duplicate(dst_local, 1.0f, count);

2.4 Gather

Purpose:

Gather data from multiple sources

Example:

Gather(dst_local, src_list, indices, count);

2.5 Scatter

Purpose:

Scatter data to multiple destinations

Example:

Scatter(dst_list, src_local, indices, count);

3. Matrix Operations

3.1 Mmad

Location: kernel_operator_mm_intf.h

Purpose:

Matrix multiply accumulate

Flow:

Input A (UB)

↓

Cube Unit

↓

Input B (UB)

↓

Accumulator

↓

Output C (UB)

3.2 Mmad Example

// Basic matrix multiply
Mmad(dst_local, src0_local, src1_local, params);

// Matrix multiply with bias
Mmad(dst_local, src0_local, src1_local, bias_local, params);

3.3 MmadConv

Purpose:

Convolution operation

Example:

MmadConv(dst_local, input_local, weight_local, params);

4. Vector Operations

4.1 Binary Operations

Location: kernel_operator_vec_binary_intf.h

Functions:

Add: Element-wise addition
Sub: Element-wise subtraction
Mul: Element-wise multiplication
Div: Element-wise division
Max: Element-wise maximum
Min: Element-wise minimum

Example:

// Addition
Add(dst_local, src0_local, src1_local, count);

// Multiplication
Mul(dst_local, src0_local, src1_local, count);

4.2 Unary Operations

Location: kernel_operator_vec_unary_intf.h

Functions:

Abs: Absolute value
Ceil: Ceiling
Floor: Floor
Exp: Exponential
Log: Natural logarithm
Sqrt: Square root
Reciprocal: Reciprocal
Relu: ReLU activation

Example:

// ReLU activation
Relu(dst_local, src_local, count);

// Exponential
Exp(dst_local, src_local, count);

4.3 Compare and Select

Location: kernel_operator_vec_cmpsel_intf.h

Functions:

Eq: Equal comparison
Ne: Not equal
Lt: Less than
Le: Less or equal
Gt: Greater than
Ge: Greater or equal
Sel: Select based on condition

Example:

// Select with condition
Sel(dst_local, cond_local, src0_local, src1_local, count);

4.4 Reduction Operations

Location: kernel_operator_vec_reduce_intf.h

Functions:

ReduceMax: Maximum reduction
ReduceMin: Minimum reduction
ReduceSum: Sum reduction
ReduceMean: Mean reduction

Example:

// Sum reduction
ReduceSum(dst_local, src_local, count);

5. Type Conversion

5.1 Cast Operations

Location: kernel_operator_vec_vconv_intf.h

Functions:

Cast: Type conversion

Example:

// Convert fp16 to fp32
Cast(dst_local, src_local, RoundMode::CAST_NONE, count);

// Convert fp32 to fp16
Cast(dst_local, src_local, RoundMode::CAST_ROUND, count);

5.2 Supported Conversions

fp16 ↔ fp32
int32 ↔ fp32
int8 ↔ fp16
uint8 ↔ fp16
etc.

6. Memory Management

6.1 Local Memory (UB)

Capacity:

~256KB per core

Usage:

Intermediate data
Pipeline buffers
Tile data

6.2 L1 Buffer

Capacity:

~256KB per core

Usage:

Register spill
Fast access data

6.3 Data Flow

Global Memory

↓

Local Memory (UB)

↓

Compute Unit

↓

Local Memory (UB)

↓

Global Memory

7. Synchronization

7.1 Barrier

Purpose:

Synchronize threads in block

Example:

barrier_sync(count);

7.2 Pipe Barrier

Purpose:

Synchronize pipeline stages

Example:

pipe_barrier();

8. Examples

8.1 Basic Vector Addition

// Initialize
Duplicate(dst_local, 0.0f, count);

// Addition
Add(dst_local, src0_local, src1_local, count);

// Copy to global
DataCopy(dst_global, dst_local, count);

8.2 Matrix Multiply

// Copy inputs to local memory
DataCopy(src0_local, src0_global, m * k);
DataCopy(src1_local, src1_global, k * n);

// Matrix multiply
Mmad(dst_local, src0_local, src1_local, params);

// Copy output to global
DataCopy(dst_global, dst_local, m * n);

8.3 Fused Operation

// Copy inputs
DataCopy(src0_local, src0_global, count);
DataCopy(src1_local, src1_global, count);

// Compute
Mul(temp_local, src0_local, src1_local, count);
Add(dst_local, temp_local, bias_local, count);
Relu(dst_local, dst_local, count);

// Copy output
DataCopy(dst_global, dst_local, count);

9. Performance Optimization

9.1 Memory Access

Use vectorized operations
Minimize global memory access
Overlap computation and data movement

9.2 Computation

Use appropriate tile sizes
Overlap operations
Use pipeline parallelism

9.3 Synchronization

Minimize barriers
Use pipeline parallelism
Overlap operations

10. vs CUTLASS Basic API

10.1 Similarities

Both provide low-level operations
Both focus on data movement and computation
Both optimize for hardware

10.2 Differences

Feature: CUTLASS vs AscendC
Hardware: GPU vs NPU
Memory: Shared Memory vs UB/L1
Computation: Tensor Core vs Cube Unit
Programming: CUDA vs C/C++

10.3 Mapping

CUTLASS: AscendC
DataCopy: DataCopy
Mmad: Mmad
Add: Add
Mul: Mul
Relu: Relu

11. Best Practices

11.1 Memory Management

Minimize global memory access
Use local memory efficiently
Overlap computation and data movement

11.2 Computation

Use appropriate data types
Optimize tile sizes
Use pipeline parallelism

11.3 Synchronization

Minimize barriers
Use pipeline parallelism
Overlap operations

12. Expert Knowledge Summary

Basic API provides:

Data copy operations (DataCopy, Duplicate, Gather, Scatter)
Matrix operations (Mmad, MmadConv)
Vector operations (Add, Sub, Mul, Div)
Unary operations (Abs, Relu, Exp, Log)
Type conversion (Cast)
Synchronization (barrier, pipe_barrier)

A Basic API expert should understand:

Memory hierarchy
Data copy operations
Matrix and vector operations
Type conversion
Synchronization
Performance optimization
