CUTLASS Memory Management Guide
1. Overview

CUTLASS provides sophisticated memory management for high-performance GPU computing.

Memory hierarchy:

Global Memory
L2 Cache
Shared Memory
Register

Optimization goal:

Maximize data reuse
Minimize memory traffic
Hide memory latency

2. Global Memory

2.1 Characteristics

Location:

Off-chip DRAM
Large capacity (GB range)
High latency (~200-400 cycles)
High bandwidth

Access pattern:

Coalesced access optimal
Vectorized load preferred
Avoid random access

2.2 CUTLASS Global Memory Usage

Input matrices A, B stored in global memory.

Output matrix C stored in global memory.

Data flow:

Global Memory

↓

Copy Operation

↓

Shared Memory

2.3 Optimization Strategies

Coalesced Access

Thread 0 → Address 0
Thread 1 → Address 1
Thread 2 → Address 2

Vectorized Load

Use float4 instead of float
Fewer instructions
Higher bandwidth

Asynchronous Copy

Ampere: cp.async
Overlap memory and computation

3. Shared Memory

3.1 Characteristics

Location:

On-chip SRAM
Small capacity (48-164 KB per SM)
Low latency (~20-30 cycles)
High bandwidth

Purpose:

Fast intermediate buffer
Data reuse within thread block
Pipeline staging area

3.2 CUTLASS Shared Memory Usage

Stores:

Input tiles (A, B)
Pipeline buffers
Intermediate results

Data flow:

Global Memory

↓

Shared Memory

↓

Register

↓

Tensor Core

3.3 Optimization Strategies

3.3.1 Double Buffering

Maintain multiple shared memory buffers:

Buffer A: Compute current tile
Buffer B: Load next tile

Benefit:

Overlap computation and memory access
Hide memory latency

3.3.2 Avoid Bank Conflict

Shared memory organized in banks.

Bad access pattern:

Multiple threads → Same bank → Conflict

Good access pattern:

Multiple threads → Different banks → No conflict

CuTe Layout helps avoid bank conflicts.

3.3.3 Shared Memory Layout

CuTe Layout controls:

Data arrangement
Thread access pattern
Bank conflict behavior

Example:

// Row-major layout
Layout layout = make_layout(Shape(M, N), Stride(N, 1));

// Column-major layout
Layout layout = make_layout(Shape(M, N), Stride(1, M));

4. Register Memory

4.1 Characteristics

Location:

On-chip per thread
Smallest capacity
Lowest latency (1 cycle)
Highest bandwidth

Purpose:

Store MMA operands
Store accumulator fragments

4.2 CUTLASS Register Usage

Stores:

A fragment
B fragment
Accumulator

Data flow:

Shared Memory

↓

Register

↓

Tensor Core

4.3 Optimization Strategies

4.3.1 Register Pressure

Problem:

Too many registers → Lower occupancy
Register overflow → Local memory (slow)

Solution:

Reduce tile size
Reduce accumulator size
Adjust warp configuration

4.3.2 Register Allocation

CUTLASS automatically manages register usage.

Key parameters:

Tile shape
Warp shape
MMA shape
Pipeline stages

5. Memory Access Patterns

5.1 Coalesced Access

Goal:

Maximize memory bandwidth utilization

Pattern:

Thread 0 → Address 0
Thread 1 → Address 1
Thread 2 → Address 2
Thread 3 → Address 3

Benefits:

Single memory transaction
Maximum bandwidth usage

5.2 Vectorized Load

Goal:

Reduce instruction count
Increase per-instruction bandwidth

Pattern:

Instead of loading 4 floats separately
Load 1 float4 (128 bits)

Example:

// Scalar load (4 transactions)
float a0 = A[idx0];
float a1 = A[idx1];
float a2 = A[idx2];
float a3 = A[idx3];

// Vectorized load (1 transaction)
float4 a = *reinterpret_cast<float4*>(&A[idx0]);

Benefits:

4x fewer instructions
Better memory pipeline utilization

5.3 Asynchronous Copy

Ampere feature: cp.async

Purpose:

Overlap memory and computation
Reduce synchronization overhead

Flow:

Global Memory

↓

Async Copy

↓

Shared Memory

Benefit:

Load Tile 0
Compute Tile 0 + Load Tile 1
Compute Tile 1 + Load Tile 2

6. Memory Layout

6.1 Row-Major vs Column-Major

Row-Major:

A[i][j] = base + i * N + j
stride = (N, 1)

Column-Major:

A[i][j] = base + i + j * M
stride = (1, M)

6.2 CUTLASS Layout System

CuTe provides flexible layout algebra:

Layout = Shape + Stride

Example:

// 128x128 matrix, row-major
Layout layout = make_layout(
    Shape(128, 128),
    Stride(128, 1)
);

// 128x128 matrix, column-major
Layout layout = make_layout(
    Shape(128, 128),
    Stride(1, 128)
);

6.3 Layout Transformations

CuTe supports layout transformations:

Composition
Permutation
Concatenation

Use case:

Map tensor to thread hierarchy
Optimize memory access patterns

7. Pipeline Memory Management

7.1 Software Pipelining

Purpose:

Hide memory latency
Overlap computation and memory access

Basic pipeline:

Load Tile 0
Compute Tile 0
Load Tile 1
Compute Tile 1

Optimized pipeline:

Stage 0: Load Tile 0
Stage 1: Compute Tile 0 + Load Tile 1
Stage 2: Compute Tile 1 + Load Tile 2

7.2 Pipeline Stages

More stages:

Better latency hiding
More shared memory usage

Fewer stages:

Less shared memory
Less latency hiding

Selection principle:

Small GEMM: Fewer stages
Large GEMM: More stages
Memory-bound: More stages
Compute-bound: Fewer stages

8. Memory Optimization Techniques

8.1 Tiling

Goal:

Fit working set in faster memory levels

Hierarchy:

Thread Block Tile
Warp Tile
MMA Tile

Principle:

Maximize data reuse
Minimize global memory access

8.2 Data Reuse

Within Thread Block:

Shared memory stores tiles
All threads in block reuse data

Within Warp:

Register stores fragments
All threads in warp reuse data

8.3 Prefetching

Goal:

Overlap memory access with computation

Technique:

Load next tile while computing current tile
Requires double buffering

9. Memory Bound vs Compute Bound

9.1 Memory Bound

Symptoms:

Low GPU utilization
High memory bandwidth usage
Computation waiting for data

Optimization:

Increase tiling
Improve data reuse
Use vectorized loads
Use asynchronous copy

9.2 Compute Bound

Symptoms:

High GPU utilization
Low memory bandwidth usage
Computation dominates

Optimization:

Increase tile size
Improve Tensor Core utilization
Use more pipeline stages

10. CUTLASS Memory Abstractions

10.1 Tensor Reference

Provides view into memory:

Pointer to data
Layout information
Shape and stride

Example:

TensorRef ref_A(A, layout_A);

10.2 Tensor View

Non-owning view of tensor:

No memory allocation
No ownership transfer

Use case:

Pass tensors to kernels
Avoid copies

10.3 Tensor Layout

Describes memory arrangement:

Shape
Stride
Coordinate mapping

Use case:

Define memory access patterns
Optimize thread mapping

11. Memory Management Best Practices

11.1 Allocation

Use CUDA memory allocation
Consider memory pool for frequent allocations
Align allocations for coalesced access

11.2 Transfer

Minimize host-device transfers
Use unified memory when appropriate
Overlap transfers with computation

11.3 Deallocation

Free memory when no longer needed
Avoid memory leaks
Consider memory reuse

12. Expert Memory Analysis

When analyzing memory behavior:

Step 1: Identify Memory Types

Global memory usage
Shared memory usage
Register usage

Step 2: Analyze Access Patterns

Coalesced vs uncoalesced
Vectorized vs scalar
Synchronous vs asynchronous

Step 3: Measure Memory Bandwidth

Compare to theoretical peak
Identify bottlenecks
Guide optimization

Step 4: Optimize Memory Hierarchy

Improve data reuse
Reduce memory traffic
Hide memory latency

13. Expert Knowledge Summary

CUTLASS memory management involves:

Global memory optimization
Shared memory optimization
Register usage management
Memory access pattern optimization
Pipeline scheduling

A CUTLASS expert should understand:

Memory hierarchy characteristics
Coalesced and vectorized access
Asynchronous copy mechanisms
Double buffering technique
Memory bound vs compute bound
