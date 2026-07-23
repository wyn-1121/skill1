CUTLASS Examples Guide
1. Overview

CUTLASS provides extensive examples demonstrating various GEMM configurations and use cases.

Example location:

/examples/

Categories:

Basic GEMM
Tensor Core GEMM
Convolution
Special operations
Architecture-specific examples

2. Basic GEMM Examples

2.1 00_basic_gemm

Simplest CUTLASS GEMM example.

Key code:

using ColumnMajor = cutlass::layout::ColumnMajor;

using CutlassGemm = cutlass::gemm::device::Gemm<
    float,           // Data-type of A matrix
    ColumnMajor,     // Layout of A matrix
    float,           // Data-type of B matrix
    ColumnMajor,     // Layout of B matrix
    float,           // Data-type of C matrix
    ColumnMajor      // Layout of C matrix
>;

CutlassGemm gemm_operator;

CutlassGemm::Arguments args(
    {M, N, K},       // Gemm Problem dimensions
    {A, lda},        // Tensor-ref for source matrix A
    {B, ldb},        // Tensor-ref for source matrix B
    {C, ldc},        // Tensor-ref for source matrix C
    {C, ldc},        // Tensor-ref for destination matrix D
    {alpha, beta}    // Scalars used in the Epilogue
);

cutlass::Status status = gemm_operator(args);

Takeaways:

Template parameters define data types and layouts
Arguments object encapsulates all GEMM parameters
Operator() launches the kernel

2.2 05_batched_gemm

Batched GEMM for multiple matrix multiplications.

Use case:

Multiple independent GEMM operations
Batch size can be large

2.3 06_splitK_gemm

Split-K GEMM for large K dimension.

Purpose:

Parallelize across K dimension
Better load balancing for large K

3. Tensor Core Examples

3.1 07_volta_tensorop_gemm

Volta architecture (SM70) Tensor Core GEMM.

Architecture:

Volta (SM70)
Tensor Core instructions

3.2 08_turing_tensorop_gemm

Turing architecture (SM75) Tensor Core GEMM.

Architecture:

Turing (SM75)
Enhanced Tensor Core support

3.3 14_ampere_tf32_tensorop_gemm

Ampere (SM80) TF32 Tensor Core GEMM.

Features:

TF32 data type
Fast but lower precision

3.4 48_hopper_warp_specialized_gemm

Hopper (SM90) warp-specialized GEMM.

Features:

Warp specialization
WGMMA instructions
TMA (Tensor Memory Accelerator)

4. Fused Operations

4.1 12_gemm_bias_relu

GEMM with bias and ReLU activation.

Flow:

C = A × B
C = C + bias
C = ReLU(C)

4.2 13_two_tensor_op_fusion

Fusing two tensor operations.

Use case:

Fused multi-head attention
Transformer inference

4.3 113_hopper_gemm_activation_fusion

Hopper-specific GEMM + activation fusion.

5. Convolution Examples

5.1 09_turing_tensorop_conv2dfprop

2D convolution forward propagation.

5.2 16_ampere_tensorop_conv2dfprop

Ampere architecture convolution.

5.3 34_transposed_conv2d

Transposed convolution (deconvolution).

6. Sparse GEMM

6.1 15_ampere_sparse_tensorop_gemm

Sparse matrix multiplication.

Use case:

Model compression
Sparse neural networks

6.2 43_ell_block_sparse_gemm

ELL format block sparse GEMM.

7. Grouped GEMM

7.1 24_gemm_grouped

Grouped GEMM for multiple problem sizes.

Use case:

Mixture of Experts (MoE)
Variable-size batches

8. Advanced Examples

8.1 41_fused_multi_head_attention

Fused multi-head attention implementation.

Use case:

Transformer models
Self-attention mechanism

8.2 44_multi_gemm_ir_and_codegen

Multi-GEMM IR and code generation.

Use case:

Fused kernels
Custom code generation

8.3 65_distributed_gemm

Distributed GEMM across multiple GPUs.

9. Example Structure

Each example typically contains:

example_name.cu    Main source file
CMakeLists.txt     Build configuration
README.md          Documentation

10. Building Examples

Build commands:

mkdir build && cd build
cmake .. -DCUTLASS_ENABLE_TESTS=OFF
make -j$(nproc)

Or build specific example:

make 00_basic_gemm

11. Running Examples

./examples/00_basic_gemm/00_basic_gemm 128 128 128 1.0 0.0

Parameters:

M N K: Matrix dimensions
alpha: Scalar for A × B
beta: Scalar for C

12. Example Selection Guide

For beginners:

Start with 00_basic_gemm
Understand template parameters
Study Arguments construction

For Tensor Core:

Study 08_turing_tensorop_gemm
Learn MMA instructions
Understand data type requirements

For Hopper:

Study 48_hopper_warp_specialized_gemm
Learn WGMMA and TMA
Understand warp specialization

For fusion:

Study 12_gemm_bias_relu
Learn epilogue fusion
Extend to custom operations

13. Expert Example Analysis

When analyzing examples:

Step 1: Identify Template Parameters

Data types
Layouts
Architecture
Tile sizes

Step 2: Understand Arguments

Problem dimensions
Tensor references
Scalar parameters

Step 3: Analyze Kernel Selection

Default vs custom kernel
Architecture-specific optimizations
Performance considerations

Step 4: Study Verification

Reference implementation
Correctness checking
Performance measurement

14. Common Patterns

Pattern: Simple GEMM

using Gemm = cutlass::gemm::device::Gemm<
    DataType, Layout, DataType, Layout, DataType, Layout
>;
Gemm gemm_op;
gemm_op(args);

Pattern: Tensor Core GEMM

using Gemm = cutlass::gemm::device::Gemm<
    cutlass::half_t,           // FP16
    cutlass::layout::RowMajor,
    cutlass::half_t,
    cutlass::layout::ColumnMajor,
    float,                     // FP32 accumulator
    cutlass::layout::RowMajor,
    float,                     // Compute type
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80        // Ampere
>;

Pattern: Fused GEMM

using Epilogue = cutlass::epilogue::thread::LinearCombination<
    OutputType, 1, AccumulatorType, ComputeType
>;

using Gemm = cutlass::gemm::device::Gemm<
    InputType, InputLayout,
    InputType, InputLayout,
    OutputType, OutputLayout,
    ComputeType,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    ThreadBlockShape,
    WarpShape,
    InstructionShape,
    Epilogue
>;

15. Expert Knowledge Summary

CUTLASS examples demonstrate:

Template-based kernel construction
Flexible configuration options
Architecture-specific optimizations
Fused operations and epilogues
Verification and testing patterns

A CUTLASS expert should:

Study all example categories
Understand template parameter choices
Learn from verification approaches
Apply patterns to custom kernels
