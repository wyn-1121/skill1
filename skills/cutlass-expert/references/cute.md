    CuTe Tensor Abstraction
1. Overview

CuTe (CUDA Tensor) is the core tensor abstraction framework introduced in CUTLASS 3.x.

It provides a unified way to describe:

Tensor
Layout
Shape
Stride
Thread mapping
Memory mapping
Hardware computation mapping

The main goal of CuTe is:

Describe how data is organized and mapped to GPU hardware through compile-time tensor algebra.

CuTe separates:

What the data represents
How the data is stored
How threads access the data
How hardware executes the computation

2. Why CuTe Exists

Before CUTLASS 3.x, kernel development heavily depended on manually defining:

Thread arrangement
Warp mapping
Memory access pattern
Tensor Core instruction usage

This caused several problems:

Limited Portability

Different GPU architectures require different optimization strategies.

Examples:

Ampere:

mma.sync

Hopper:

wgmma

A kernel optimized for one architecture may not work efficiently on another.

Complex Thread Mapping

Developers need to manually map:

Matrix

↓

Thread Block

↓

Warp

↓

Thread

This increases implementation complexity.


CuTe Solution

CuTe introduces mathematical tensor abstraction:

Tensor

↓

Layout Algebra

↓

Thread Mapping

↓

Hardware Instruction
3. CuTe Tensor Model

A CuTe Tensor consists of:

Tensor

├── Engine

└── Layout

The general representation:

Tensor = Engine + Layout


3.1 Engine

Engine describes where data is stored.

Examples:

Global Memory
gmem
Shared Memory
smem
Register
rmem

Engine determines:

Memory location
Access method
Data storage behavior


3.2 Layout

Layout describes how logical tensor coordinates map to physical memory.

A layout contains:

Layout

├── Shape

└── Stride

Example:

Matrix:

M × N

can have:

Row Major:

stride = (N,1)

Column Major:

stride = (1,M)

4. Layout Algebra

Layout Algebra is the most important concept in CuTe.

CuTe treats layout as a mathematical object.

A Layout defines:

Coordinate

↓

Mapping Function

↓

Memory Address

Therefore:

Different layouts can represent different access strategies.

4.1 Shape

Shape describes tensor dimensions.

Example:

Matrix:

128 × 128

Tensor shape:

Shape(128,128)

4.2 Stride

Stride describes memory distance between elements.

Example:

Row-major matrix:

A[i][j]

address = i*N+j

Equivalent:

stride=(N,1)
4.3 Coordinate Mapping

CuTe maps logical coordinates:

(i,j)

to physical locations:

memory address

This mapping controls:

Memory coalescing
Data locality
Thread efficiency

5. Tensor Partitioning

GPU computation requires partitioning tensors.

CuTe performs:

Tensor

↓

Tile

↓

Thread Tile

↓

Register Fragment

Example:

Large Matrix:

4096 × 4096

Partition:

Thread Block Tile

↓

Warp Tile

↓

MMA Tile

6. Tiled Tensor

Tiled Tensor combines:

Tensor

+

Layout

+

Thread Mapping

It defines:

Which thread owns which data
How data is loaded
How computation is performed


7. Thread Layout

GPU execution hierarchy:

Thread Block

↓

Warp

↓

Thread

CuTe uses layouts to describe this hierarchy.

Example:

Thread Layout

(Threads, Values)

describes:

Number of threads
Data owned by each thread


8. MMA and CuTe

CuTe maps tensor computation to MMA instructions.

The hierarchy:

Tensor

↓

Tiled MMA

↓

MMA Atom

↓

Tensor Core Instruction

Example:

Ampere:

mma.sync

Hopper:

wgmma
9. Copy Operation in CuTe

CuTe also abstracts data movement.

Hierarchy:

Tensor

↓

Copy Operation

↓

Copy Atom

↓

Hardware Memory Instruction

Copy operations define:

Source tensor
Destination tensor
Thread participation
Vectorization strategy


10. CuTe in GEMM

A CUTLASS GEMM kernel usually follows:

Input Tensor

↓

Tensor Partition

↓

Copy Atom

↓

Shared Memory

↓

MMA Atom

↓

Accumulator

↓

Epilogue

CuTe controls:

Tensor layout
Thread mapping
Memory access
MMA mapping


11. Relationship Between CuTe and CUTLASS

Relationship:

CUTLASS

├── CuTe

│
│   ├── Tensor

│   ├── Layout

│   ├── Thread Mapping

│   └── Atom

│
├── Collective

│
└── Kernel

CuTe provides the low-level mathematical abstraction.

CUTLASS builds complete high-performance kernels on top of CuTe.

12. Expert Analysis Method

When analyzing CuTe code:

Step 1: Identify Tensor

Find:

Tensor type
Data location
Shape

Questions:

Where is data stored?
What is tensor dimension?
Step 2: Analyze Layout

Check:

Shape
Stride
Coordinate mapping

Questions:

How is memory accessed?
Is access coalesced?
Step 3: Analyze Thread Mapping

Determine:

Tensor

↓

Thread

↓

Warp

↓

Block

Questions:

Which thread owns data?
How much work does each thread perform?
Step 4: Analyze Atom

Identify:

Copy Atom
MMA Atom

Questions:

Which instruction is executed?
Which Tensor Core feature is used?

13. Expert Knowledge Summary

CuTe is the foundation of CUTLASS 3.x.

Its core idea:

Tensor Representation

↓

Layout Algebra

↓

Thread Mapping

↓

Hardware Mapping

A CUTLASS expert must understand:

Tensor abstraction
Layout algebra
Tensor partitioning
Thread mapping
Copy Atom
MMA Atom
Hardware instruction mapping

CuTe is the bridge between high-level tensor computation and GPU hardware execution.