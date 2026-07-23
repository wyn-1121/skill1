AscendC Hardware Architecture Guide
1. Overview

AscendC targets Huawei Ascend NPU hardware.

Key components:

Cube Unit
Vector Unit
AI CPU
Memory hierarchy

2. Ascend NPU Architecture

2.1 Hardware Generations

Ascend 310:

Entry-level inference
Low power consumption

Ascend 910:

High-performance training
High throughput

Ascend 910B:

Enhanced version
Improved performance

2.2 Core Components

2.2.1 Cube Unit

Purpose:

Matrix operations
Tensor Core equivalent

Features:

Matrix multiply accumulate
High throughput
Data type support

2.2.2 Vector Unit

Purpose:

Element-wise operations
Vector operations

Features:

Add, Sub, Mul, Div
Activation functions
Reduction operations

2.2.3 AI CPU

Purpose:

Host-side operations
Data preprocessing

Features:

General-purpose CPU
Control flow
Data preparation

3. Memory Hierarchy

3.1 Global Memory (GM)

Location:

Off-chip HBM

Capacity:

Large (GB range)

Latency:

High (~100-200 cycles)

Usage:

Input/output data
Large tensors

3.2 Unified Buffer (UB)

Location:

On-chip SRAM

Capacity:

Medium (~256KB per core)

Latency:

Medium (~10-20 cycles)

Usage:

Intermediate data
Pipeline buffers

3.3 L1 Buffer

Location:

On-chip SRAM

Capacity:

Small (~256KB per core)

Latency:

Low (~1-5 cycles)

Usage:

Register spill
Fast access data

3.4 Data Flow

Global Memory (GM)

↓

Unified Buffer (UB)

↓

Cube/Vector Unit

↓

Unified Buffer (UB)

↓

Global Memory (GM)

4. Programming Model

4.1 Task Model

Host (AI CPU):

Data preparation
Kernel launch
Result collection

Device (NPU Core):

Kernel execution
Data movement
Computation

4.2 Kernel Execution

Single Core:

One kernel instance
One core execution

Multi-Core:

Multiple kernel instances
Multiple cores execution

4.3 Parallelism

Data Parallelism:

Split data across cores
Process in parallel

Pipeline Parallelism:

Overlap computation and data movement
Hide latency

5. Cube Unit

5.1 Matrix Operations

Operation:

D = A × B + C

Shapes:

M × N × K

Data Types:

fp16
fp32
int8
int32

5.2 Programming Interface

Function:

Mmad(dst, src0, src1, params)

Parameters:

dst: Output matrix
src0: Input matrix A
src1: Input matrix B
params: Operation parameters

5.3 Optimization

Tile sizes:

Appropriate for hardware
Balance register usage
Maximize throughput

Data types:

Choose for precision/speed trade-off
Consider hardware support

6. Vector Unit

6.1 Element-wise Operations

Functions:

Add, Sub, Mul, Div
Abs, Ceil, Floor
Exp, Log, Sqrt
Relu, Sigmoid, Tanh

6.2 Programming Interface

Functions:

Add(dst, src0, src1, count)
Mul(dst, src0, src1, count)
Relu(dst, src, count)

6.3 Optimization

Vectorization:

Use vector operations
Minimize scalar operations

Overlap:

Overlap with Cube operations
Hide latency

7. Memory Operations

7.1 DataCopy

Purpose:

Copy data between memory levels

Flow:

GM → UB
UB → GM
UB → UB

7.2 Programming Interface

Function:

DataCopy(dst, src, count)

Parameters:

dst: Destination
src: Source
count: Number of elements

7.3 Optimization

Vectorization:

Use vector copy
Minimize transaction count

Overlap:

Overlap with computation
Hide memory latency

8. Synchronization

8.1 Barrier

Purpose:

Synchronize threads in block

Function:

barrier_sync(count)

8.2 Pipe Barrier

Purpose:

Synchronize pipeline stages

Function:

pipe_barrier()

8.3 Optimization

Minimize barriers
Use pipeline parallelism
Overlap operations

9. vs GPU Architecture

9.1 Similarities

Both have compute units
Both have memory hierarchy
Both support parallelism

9.2 Differences

Feature: GPU vs Ascend NPU
Compute Unit: CUDA Core vs Cube/Vector Unit
Memory: Shared Memory vs UB/L1
Programming: CUDA vs C/C++
Parallelism: Thread-based vs Task-based

9.3 Mapping

GPU Concept: AscendC Equivalent
Warp: Core
Shared Memory: UB/L1
Tensor Core: Cube Unit
CUDA Core: Vector Unit

10. Performance Optimization

10.1 Memory Optimization

Minimize GM access
Use UB efficiently
Overlap computation and data movement

10.2 Computation Optimization

Use Cube for matrix ops
Use Vector for element-wise ops
Overlap Cube and Vector operations

10.3 Pipeline Optimization

Overlap stages
Hide latency
Maximize throughput

11. Hardware-Specific Features

11.1 Ascend 310

Features:

Inference optimized
Low power
Small form factor

11.2 Ascend 910

Features:

Training optimized
High throughput
Large memory

11.3 Ascend 910B

Features:

Enhanced performance
Improved efficiency
Better support

12. Expert Hardware Knowledge

An AscendC expert should understand:

NPU architecture components
Memory hierarchy
Cube and Vector units
Programming model
Performance optimization
Hardware-specific features

Hardware expertise enables:

Optimized kernel design
Performance tuning
Efficient resource usage
