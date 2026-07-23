1. Overview

CUTLASS (CUDA Templates for Linear Algebra Subroutines) is an NVIDIA open-source template library designed for building high-performance GPU linear algebra kernels.

CUTLASS provides reusable and extensible building blocks for:

GEMM (General Matrix Multiplication)
Convolution
Attention
Tensor Core accelerated operations
Custom GPU kernels

Unlike traditional linear algebra libraries that only provide optimized operators, CUTLASS is a kernel construction framework.

Its main purpose is to provide abstractions for:

Tensor representation
Memory layout
Thread organization
Data movement
Hardware instruction mapping
Tensor Core computation

The fundamental design philosophy of CUTLASS is:

Map high-level mathematical operations onto GPU hardware efficiently through hierarchical abstraction.

The overall execution hierarchy is:

Mathematical Operation

↓

Tensor Abstraction

↓

Tile Partition

↓

Thread Mapping

↓

Hardware Instruction

↓

GPU Execution

2. CUTLASS Software Architecture

CUTLASS 3.x introduces a hierarchical software architecture:

Application

↓

Device API

↓

Kernel

↓

Collective

↓

Tiled Copy / Tiled MMA

↓

Atom

↓

GPU Instruction

↓

Tensor Core

Each layer has a specific responsibility.

3. Application Layer

The Application Layer is the user-facing interface.

It is responsible for:

Preparing input tensors
Configuring computation parameters
Launching GPU operations
Managing results

Typical usage:

Gemm::Arguments args;

The application layer does not directly control GPU hardware.

Instead, it uses CUTLASS abstractions to select and execute optimized kernels.

4. Device API Layer

Source location:

include/cutlass/gemm/device/

The Device API provides high-level interfaces for users.

Typical example:

cutlass::gemm::device::Gemm

Responsibilities:

Encapsulate GEMM configuration
Select appropriate kernel implementation
Manage CUDA kernel invocation

Execution flow:

Device API

↓

Kernel Configuration

↓

CUDA Kernel Launch


5. Kernel Layer

Source location:

include/cutlass/gemm/kernel/

The Kernel Layer defines the actual GPU execution behavior.

Main responsibilities:

Thread block organization
Warp scheduling
Mainloop execution
Epilogue execution
Coordination between computation and memory operations

Typical structure:

GemmKernel

├── Mainloop
│
└── Epilogue

The Kernel layer connects high-level GEMM operations with low-level GPU instructions.

6. Collective Layer

Collective is an important abstraction introduced in CUTLASS 3.x.

It separates complex kernel implementation into reusable components.

The main components are:

6.1 CollectiveMainloop

CollectiveMainloop is responsible for the main computation process.

Responsibilities:

Loading input matrices
Moving data between memory levels
Performing MMA computation

Typical execution:

Global Memory

↓

Shared Memory

↓

Register

↓

Tensor Core MMA

6.2 CollectiveEpilogue

CollectiveEpilogue handles output processing.

Responsibilities:

Accumulator conversion
Bias addition
Activation functions
Quantization
Writing results back

Execution flow:

Accumulator

↓

Epilogue

↓

Output Tensor

7. Atom Layer

Atom represents the lowest-level hardware operation abstraction.

The two most important atoms are:

Copy Atom
MMA Atom
7.1 Copy Atom

Copy Atom represents data movement operations.

Its responsibility:

Describe how data is copied
Define thread participation
Map memory access patterns

Example:

Global Memory

↓

Shared Memory

↓

Register

Copy Atom abstracts GPU memory movement instructions.

7.2 MMA Atom

MMA means:

Matrix Multiply Accumulate.

MMA Atom represents the smallest matrix computation unit.

It maps directly to Tensor Core instructions.

Examples:

Ampere architecture:

mma.sync

Hopper architecture:

wgmma

The MMA Atom determines:

Matrix shape
Data type
Instruction behavior
Tensor Core utilization

8. CUTLASS Core Abstractions

CUTLASS is built around four fundamental concepts:

Tensor

Layout

Thread Mapping

Hardware Instruction

8.1 Tensor

Tensor represents computational data.

A Tensor contains:

Shape
Data type
Layout
Memory location

Example:

Matrix A

M × K


Matrix B

K × N

In CUTLASS 3.x, Tensor abstraction is mainly provided by CuTe.

8.2 Layout

Layout describes how tensor elements are mapped to memory and threads.

A Layout contains:

Shape
Stride
Coordinate mapping

Layout determines:

Memory arrangement
Thread access pattern
Data locality
Computation efficiency

Example:

Row Major

Column Major

Different layouts can represent the same mathematical tensor but have different performance characteristics.

8.3 Thread Mapping

GPU computation requires mapping tensors onto GPU execution hierarchy.

Mapping relationship:

Tensor

↓

Thread Block

↓

Warp

↓

Thread

↓

Instruction

CUTLASS uses layout algebra to describe these mappings.

8.4 Hardware Instruction

The final computation is executed by GPU instructions.

Examples:

Ampere Tensor Core:

mma.sync

Hopper Tensor Core:

wgmma

CUTLASS abstracts these instructions so developers can construct portable high-performance kernels.


9. CUTLASS Source Structure

Main source directory:

include/cutlass/

Important modules:

9.1 gemm

Location:

include/cutlass/gemm/

Contains:

GEMM device interface
Kernel implementation
Collective components

Important subdirectories:

gemm/

├── device/

├── kernel/

└── collective/


9.2 cute

Location:

include/cute/

CuTe is the core tensor abstraction framework in CUTLASS 3.x.

Main responsibilities:

Tensor abstraction
Layout algebra
Tensor manipulation
Thread mapping
9.3 arch

Location:

include/cutlass/arch/

Responsible for GPU architecture abstraction.

Includes:

CUDA architecture definitions
Tensor Core instruction mapping
Hardware capability detection
9.4 epilogue

Location:

include/cutlass/epilogue/

Responsible for output transformation.

Includes:

Activation
Bias
Quantization
Output conversion

9.5 pipeline

Location:

include/cutlass/pipeline/

Responsible for asynchronous execution.

Includes:

Pipeline scheduling
Synchronization
Memory latency hiding
10. Hardware Mapping

CUTLASS maps mathematical computation onto GPU hardware through multiple abstraction levels.

The mapping hierarchy:

Matrix Operation

↓

Tile

↓

Thread Block

↓

Warp

↓

MMA

↓

Tensor Core

Optimization targets:

Increase Tensor Core utilization
Improve memory bandwidth usage
Reduce synchronization overhead
Hide memory latency


11. CUTLASS 2.x vs CUTLASS 3.x
CUTLASS 2.x

The main abstraction hierarchy:

Thread Block

↓

Warp

↓

Instruction

Kernel design focuses on:

Thread arrangement
Warp scheduling
Instruction selection
CUTLASS 3.x

CUTLASS 3.x introduces CuTe-based abstraction:

Tensor

↓

Layout Algebra

↓

Collective

↓

Atom

Advantages:

Better hardware abstraction
Easier support for new GPU architectures
More flexible kernel composition
Improved extensibility


12. Expert Source Code Analysis Method

When analyzing CUTLASS source code, follow this process.

Step 1: Identify API Entry

Locate the high-level API.

Example:

cutlass::gemm::device::Gemm

Understand:

Arguments
Configuration
Kernel selection
Step 2: Trace Kernel Implementation

Navigate to:

include/cutlass/gemm/kernel/

Analyze:

Kernel structure
Thread block organization
Execution flow
Step 3: Analyze Collective Components

Navigate to:

include/cutlass/gemm/collective/

Analyze:

Mainloop
Epilogue
Pipeline design
Step 4: Analyze CuTe and Atom

Navigate to:

include/cute/

Analyze:

Tensor definition
Layout mapping
MMA operation
Copy operation
Step 5: Map to Hardware

Determine:

Tensor Core instruction
Memory movement strategy
Thread mapping
Pipeline optimization


13. Expert Knowledge Summary

CUTLASS can be viewed as a hierarchy:

High Level Algorithm

↓

Tensor Abstraction

↓

Layout Mapping

↓

Thread Organization

↓

Hardware Instruction

↓

GPU Execution

A CUTLASS expert should understand:

CUTLASS software architecture
CuTe Tensor abstraction
GEMM execution pipeline
Kernel source structure
Memory optimization strategy
Tensor Core instruction mapping
GPU architecture differences
Kernel extension methodology

CUTLASS is essentially a framework that transforms mathematical computation into hardware-efficient GPU execution through layered abstraction.