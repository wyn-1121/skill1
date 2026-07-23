CUTLASS Kernel Architecture
1. Overview

CUTLASS Kernel is the core execution layer that converts high-level tensor operations into GPU executable code.

The Kernel layer connects:

Device API
Collective operations
CuTe tensor abstraction
Tensor Core instructions

The execution hierarchy:

Application

↓

Device API

↓

Kernel

↓

Collective

↓

Atom

↓

Hardware Instruction

↓

GPU Execution

A CUTLASS kernel expert must understand:

Kernel construction
Thread organization
Tile scheduling
Mainloop execution
Epilogue execution
Hardware mapping
2. CUTLASS Kernel Source Structure

Main kernel source:

include/cutlass/gemm/kernel/

Important files:

include/cutlass/gemm/kernel/

├── gemm_universal.hpp

├── gemm.hpp

├── default_gemm_configuration.hpp

└── default_gemm_universal.h

The kernel layer mainly defines:

Problem decomposition
Thread block execution
Collective invocation
Pipeline control
3. Kernel Execution Model

A GPU kernel execution follows:

Grid

↓

Thread Block

↓

Warp

↓

Thread

↓

Instruction

CUTLASS maps GEMM computation into this hierarchy.

Example:

Large Matrix C

↓

Multiple Thread Blocks

↓

Warp Groups

↓

Tensor Core Instructions
4. Thread Block Organization

A thread block is the basic scheduling unit.

A GEMM kernel divides output matrix:

C Matrix


┌───────────────┐
│ Block 0 Block1│
│               │
│ Block 2 Block3│
└───────────────┘

Each block computes one output tile.

Example:

Thread Block Tile

128 × 128 × 32

Meaning:

M dimension = 128

N dimension = 128

K iteration = 32
5. Warp Organization

A thread block contains multiple warps.

CUDA warp:

32 Threads

Example:

Thread Block

├── Warp 0

├── Warp 1

├── Warp 2

└── Warp 3

Each warp computes part of the output tile.

6. Thread Mapping

CUTLASS uses CuTe Layout to map:

Tensor Coordinates

↓

Thread IDs

↓

Memory Address

The mapping determines:

Which thread loads data
Which thread computes elements
How data is stored

Example:

Tensor Tile


↓

Thread Layout


↓

Thread Fragment
7. GemmKernel Structure

A simplified CUTLASS GEMM kernel:

GemmKernel

{

  CollectiveMainloop

  +

  CollectiveEpilogue

}

Execution:

Kernel Launch

↓

Initialize Shared Memory

↓

Execute Mainloop

↓

Execute Epilogue

↓

Store Output
8. CollectiveMainloop

The Mainloop performs matrix multiplication.

Responsibilities:

Load A tensor
Load B tensor
Perform data movement
Execute MMA

Structure:

CollectiveMainloop


├── Copy A

├── Copy B

├── Pipeline

└── MMA
9. CollectiveEpilogue

The Epilogue handles output transformation.

Responsibilities:

Convert accumulator
Apply activation
Apply bias
Store result

Structure:

CollectiveEpilogue


├── Accumulator Transform

├── Fusion Operation

└── Output Store
10. Kernel Pipeline

Modern CUTLASS kernels use software pipelines.

Basic pipeline:

Load

↓

Compute

↓

Store

Optimized pipeline:

Stage 0:

Load A/B


Stage 1:

Compute


Stage 2:

Load Next Tile

The goal:

Memory Operation

overlap

Computation
11. Persistent Kernel

Some CUTLASS kernels use persistent execution.

Traditional:

One Block

↓

One Tile

Persistent kernel:

One Block

↓

Multiple Tiles

Advantages:

Reduce kernel launch overhead
Better workload balance
Improve GPU utilization
12. Kernel Scheduling

CUTLASS kernel scheduling determines:

Which block computes which tile
Execution order
Load balancing

Common strategies:

Raster Scheduling

Process tiles sequentially.

Advantages:

Simple
Good locality
Stream-K Scheduling

Distributes K dimension work.

Advantages:

Better load balance
Useful for irregular workloads
13. GEMM Kernel Source Analysis

When reading kernel code:

Step 1: Locate Kernel Definition

Search:

struct GemmKernel

or:

struct GemmUniversal
Step 2: Identify Template Parameters

Important parameters:

Element Type

Layout

Tile Shape

Cluster Shape

Architecture

Mainloop

Epilogue
Step 3: Analyze Operator Function

Typical function:

operator()

Analyze:

Thread initialization
Shared memory allocation
Pipeline execution
Mainloop invocation
14. Shared Memory Management

Kernel manages shared memory:

Global Memory

↓

Shared Memory

↓

Register

Shared memory stores:

Input tiles
Pipeline buffers
Intermediate data

Important considerations:

Size
Layout
Bank conflict
15. Register Usage

Registers store:

MMA operands
Accumulator fragments

Example:

Register


├── A Fragment

├── B Fragment

└── Accumulator

High register usage:

Advantages:

Fast access

Disadvantages:

Reduced occupancy
16. Kernel Architecture Differences
CUTLASS 2.x Kernel

Structure:

Thread Block

↓

Warp

↓

Instruction

More explicit thread-level programming.

CUTLASS 3.x Kernel

Structure:

Kernel

↓

Collective

↓

Atom

Advantages:

Better modularity
Easier extension
Better hardware abstraction
17. Ampere Kernel Characteristics

Architecture:

SM80

Important features:

MMA

Instruction:

mma.sync
Async Copy

Instruction:

cp.async

Pipeline:

Global Memory

↓

cp.async

↓

Shared Memory

↓

MMA
18. Hopper Kernel Characteristics

Architecture:

SM90

Important features:

WGMMA

Execution:

Warp Group

↓

WGMMA

↓

Tensor Core
TMA

Tensor Memory Accelerator.

Flow:

Global Tensor

↓

TMA

↓

Shared Memory

Advantages:

Lower thread overhead
Efficient large tensor transfer
19. Kernel Extension Method

To extend an existing CUTLASS kernel:

Step 1: Understand Existing Kernel

Analyze:

Problem Shape

↓

Tile Configuration

↓

Mainloop

↓

Epilogue
Step 2: Modify Computation

Possible modifications:

New data type
New operation
New activation
New fusion operator
Step 3: Modify Mainloop

Change:

Copy strategy
MMA operation
Pipeline
Step 4: Modify Epilogue

Add:

Bias
Activation
Quantization
Custom transformation
20. Kernel Debugging

Common problems:

Compilation Error

Check:

Template parameters
Architecture flag
CUDA version
Runtime Error

Check:

Memory allocation
Tensor layout
Synchronization
Performance Issue

Check:

Tile size
Occupancy
Memory bandwidth
Tensor Core utilization
21. Kernel Analysis Workflow

A complete analysis process:

Application Code

↓

Device API

↓

Kernel Definition

↓

Collective

↓

CuTe Tensor

↓

MMA Atom

↓

CUDA Instruction
22. Expert Knowledge Summary

CUTLASS Kernel is the bridge between software abstraction and GPU hardware.

The core hierarchy:

Kernel

↓

Thread Block

↓

Warp

↓

Thread

↓

Tensor Core Instruction

A kernel expert should understand:

Kernel source structure
Thread organization
Tile scheduling
Mainloop design
Epilogue design
Pipeline optimization
Memory management
Hardware instruction mapping
Kernel extension methods

The ultimate goal of CUTLASS kernel design is:

High-Level Tensor Operation

↓

Efficient GPU Execution