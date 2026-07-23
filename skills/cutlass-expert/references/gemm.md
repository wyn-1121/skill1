. Overview

GEMM (General Matrix Multiplication) is one of the most important computation patterns in CUTLASS.

The mathematical definition is:

C = A × B

For matrices:

A: M × K

B: K × N

C: M × N

The computation is:

C[m,n] = Σ A[m,k] × B[k,n]

CUTLASS does not directly compute the entire matrix at once.

Instead, it decomposes GEMM into a hierarchical tiled computation:

Large Matrix

↓

Thread Block Tile

↓

Warp Tile

↓

MMA Tile

↓

Tensor Core Instruction

2. High-Level GEMM Architecture

A typical CUTLASS 3.x GEMM execution hierarchy is:

Host Application

↓

Device API

↓

GemmKernel

↓

CollectiveMainloop

↓

Tiled Copy

↓

Shared Memory

↓

Tiled MMA

↓

MMA Atom

↓

Tensor Core

The output path is:

Accumulator

↓

CollectiveEpilogue

↓

Output Tensor

The complete flow is:

Input A

+

Input B

↓

Mainloop

↓

MMA Computation

↓

Accumulator

↓

Epilogue

↓

Output C

3. GEMM Execution Phases

A CUTLASS GEMM kernel is generally divided into two major phases:

Mainloop

↓

Epilogue

The Mainloop performs the repeated matrix multiplication.

The Epilogue processes and stores the final accumulated results.

4. Mainloop

The Mainloop is the core computation stage.

Its responsibilities include:

Loading matrix A
Loading matrix B
Moving data through the memory hierarchy
Performing matrix multiplication
Accumulating partial results

The general process is:

Global Memory

↓

Load Tile A

↓

Load Tile B

↓

Shared Memory

↓

Register Fragment

↓

MMA

↓

Accumulator

5. GEMM Tiling

The full GEMM problem is divided into tiles.

For:

C = A × B

The matrices are divided into:

A: M × K

B: K × N

C: M × N

The computation is divided into:

M Dimension

↓

M Tile


N Dimension

↓

N Tile


K Dimension

↓

K Tile

A Thread Block computes a region of output matrix C:

C

┌───────────────┐
│               │
│ Thread Block  │
│     Tile      │
│               │
└───────────────┘


6. Thread Block Tile

The Thread Block Tile is the largest computation tile handled by a thread block.

Example:

Thread Block Tile

128 × 128

The thread block computes:

C_tile = A_tile × B_tile

The data required is:

A_tile: 128 × K_tile

B_tile: K_tile × 128

The result is:

C_tile: 128 × 128

7. Warp Tile

A Thread Block Tile is further divided among warps.

Example:

Thread Block Tile

128 × 128

↓

Warp Tiles

64 × 64

The mapping is:

Thread Block

├── Warp 0

├── Warp 1

├── Warp 2

└── Warp 3

Each warp computes a subregion of the output tile.


8. MMA Tile

The Warp Tile is further decomposed into MMA operations.

The hierarchy is:

Thread Block Tile

↓

Warp Tile

↓

MMA Tile

↓

MMA Atom

For example:

128 × 128

↓

64 × 64

↓

16 × 16

↓

Tensor Core Instruction

The actual tile sizes depend on:

GPU architecture
Data type
MMA instruction
CUTLASS configuration


9. K-Dimension Mainloop

GEMM computation requires iterating over the K dimension.

For:

C = A × B

The K dimension is divided into tiles:

K

↓

K0

↓

K1

↓

K2

↓

K3

The computation becomes:

C = A0 × B0

  + A1 × B1

  + A2 × B2

  + A3 × B3

The Mainloop repeatedly performs:

Load A_tile

Load B_tile

↓

MMA

↓

Accumulate

↓

Next K Tile

10. Mainloop Pseudocode

A simplified GEMM Mainloop is:

for (int k_tile = 0; k_tile < K; ++k_tile) {

    load(A_tile);

    load(B_tile);

    synchronize();

    accumulator += MMA(A_tile, B_tile);
}

A high-performance implementation uses asynchronous pipelining:

Load Tile 0

↓

Compute Tile 0

Load Tile 1

↓

Compute Tile 1

Load Tile 2

↓

Compute Tile 2

The goal is to overlap:

Memory Movement

+

Computation

11. GEMM Memory Hierarchy

A typical GEMM data path is:

Global Memory

↓

Shared Memory

↓

Register

↓

Tensor Core

Input matrix data follows:

Global Memory

↓

Copy Operation

↓

Shared Memory

↓

MMA Operand

↓

Tensor Core

The accumulator is usually held in registers:

Tensor Core

↓

Register Accumulator

12. Copy Operation

The Copy operation moves data between memory levels.

Typical flow:

Global Memory

↓

Shared Memory

↓

Register

The Copy operation is responsible for:

Address calculation
Thread participation
Vectorized memory access
Synchronization
Memory layout transformation

CUTLASS uses CuTe Copy Atom to describe these operations.


13. Tiled Copy

Tiled Copy defines how a tensor is distributed across threads.

Conceptually:

Tensor

↓

Copy Atom

↓

Thread Layout

↓

Memory Transfer

For example:

Global Tensor

↓

Thread 0 → Element 0

Thread 1 → Element 1

Thread 2 → Element 2

Thread 3 → Element 3

A good Tiled Copy should provide:

Coalesced global memory access
Efficient vectorization
Minimal redundant loads


14. Tiled MMA

Tiled MMA defines how matrix multiplication is distributed across threads.

The hierarchy is:

Tensor

↓

Tiled MMA

↓

MMA Atom

↓

Tensor Core Instruction

A Tiled MMA combines:

MMA instruction
Thread layout
Operand layout
Accumulator layout

It determines:

Which Thread

↓

Computes Which Matrix Elements


15. Accumulator

The accumulator stores partial GEMM results.

For:

C = A × B

The partial computation is:

Accumulator

+=

A_tile × B_tile

The accumulator is usually stored in registers.

The complete process is:

A_tile

×

B_tile

↓

MMA

↓

Register Accumulator

↓

Next MMA

↓

Register Accumulator

The accumulator remains alive throughout the Mainloop.


16. GEMM Kernel Structure

A simplified CUTLASS GEMM Kernel can be represented as:

GemmKernel

├── Mainloop
│
│   ├── Load A
│   │
│   ├── Load B
│   │
│   ├── Copy
│   │
│   ├── MMA
│   │
│   └── Accumulate
│
└── Epilogue
    │
    ├── Transform
    │
    ├── Activation
    │
    └── Store


    17. Device GEMM API

A high-level GEMM invocation typically follows:

Gemm gemm_op;

Gemm::Arguments args{
    problem_size,
    tensor_A,
    tensor_B,
    tensor_C,
    tensor_D
};

gemm_op.initialize(args);

gemm_op();

The Device API hides the detailed kernel implementation.

Internally, the execution path is conceptually:

Gemm::Arguments

↓

Kernel Configuration

↓

GemmKernel

↓

CollectiveMainloop

↓

CollectiveEpilogue

↓

CUDA Launch


18. CUTLASS 3.x GEMM Composition

CUTLASS 3.x typically composes GEMM from:

GemmUniversal

+

CollectiveMainloop

+

CollectiveEpilogue

The Mainloop defines:

How data is loaded

+

How MMA is performed

The Epilogue defines:

How accumulators are transformed

+

How output is stored


19. Mainloop and Epilogue Separation

The separation between Mainloop and Epilogue is important.

Mainloop:

A

+

B

↓

MMA

↓

Accumulator

Epilogue:

Accumulator

↓

Bias

↓

Activation

↓

Conversion

↓

Output

This design allows the same Mainloop to be reused with different Epilogues.

For example:

Same GEMM Mainloop

+

ReLU Epilogue

or:

Same GEMM Mainloop

+

GELU Epilogue

or:

Same GEMM Mainloop

+

Quantization Epilogue

20. GEMM Performance Parameters

Important parameters include:

Tile Shape

Controls the amount of work per thread block.

Larger Tile

↓

More Data Reuse

However:

Larger Tile

↓

Higher Register Usage
Cluster Shape

Controls cooperation between thread blocks.

This is especially important for newer GPU architectures.

Warp Shape

Controls how work is distributed among warps.

MMA Shape

Determines the hardware matrix instruction shape.

Pipeline Stages

Controls the number of in-flight memory operations.

Conceptually:

Stage 0

↓

Stage 1

↓

Stage 2

↓

Stage 3

More stages can better hide memory latency but require more shared memory.

21. GEMM Expert Analysis Method

When analyzing a CUTLASS GEMM implementation, follow this process.

Step 1: Identify the GEMM API

Find:

cutlass::gemm::device::Gemm

or:

GemmUniversal
Step 2: Determine the Problem Shape

Identify:

M

N

K

Also identify:

Batch

Data Type

Layout
Step 3: Identify the Thread Block Tile

Determine:

Thread Block Tile Shape

For example:

128 × 128 × 32
Step 4: Analyze the Mainloop

Determine:

How A is loaded
How B is loaded
Where data is stored
How the K dimension is iterated
Which MMA operation is used
Step 5: Analyze the Pipeline

Determine:

Number of stages
Async copy mechanism
Synchronization mechanism
Compute and memory overlap
Step 6: Analyze the MMA

Determine:

MMA instruction
Operand data type
Accumulator data type
Tensor Core architecture
Step 7: Analyze the Epilogue

Determine:

Accumulator conversion
Bias
Activation
Quantization
Output storage
22. GEMM Execution Summary

The complete CUTLASS GEMM pipeline is:

Host API

↓

Device API

↓

GemmKernel

↓

Thread Block Tile

↓

CollectiveMainloop

↓

Tiled Copy

↓

Shared Memory

↓

Tiled MMA

↓

MMA Atom

↓

Tensor Core

↓

Register Accumulator

↓

CollectiveEpilogue

↓

Output Tensor

The central optimization principle is:

Efficient Data Movement

+

Efficient Tensor Core Computation

+

Overlapped Pipeline

A CUTLASS GEMM expert must understand not only the matrix multiplication itself, but also:

How the matrix is tiled
How data is moved
How threads are mapped
How MMA instructions are selected
How computation and memory movement overlap
How the accumulator is transformed and written back