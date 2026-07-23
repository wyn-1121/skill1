AscendC Examples Guide
1. Overview

AscendC provides examples demonstrating various programming patterns.

Location: examples/

Categories:

SIMD C++ API
SIMD C API
SIMT API
AICPU
SIMD-SIMT Hybrid

2. SIMD C++ API Examples

2.1 Location

examples/01_simd_cpp_api/

2.2 Description

Demonstrates SIMD (Single Instruction Multiple Data) programming using C++ API.

2.3 Key Features

Tensor operations
Data movement
Basic computation
C++ style programming

2.4 Example Structure

Each example contains:

main.cpp: Main entry point
Makefile: Build configuration
README.md: Documentation

2.5 Running Examples

cd examples/01_simd_cpp_api
make
./example_name

3. SIMD C API Examples

3.1 Location

examples/02_simd_c_api/

3.2 Description

Demonstrates SIMD programming using C-style API.

3.3 Key Features

Low-level operations
C-style functions
Direct memory access

3.4 Example Structure

Similar to SIMD C++ API examples.

4. SIMT API Examples

4.1 Location

examples/03_simt_api/

4.2 Description

Demonstrates SIMT (Single Instruction Multiple Threads) programming.

4.3 Key Features

Thread-level operations
Parallel programming
Thread synchronization

4.4 Example Structure

Similar to other examples.

5. AICPU Examples

5.1 Location

examples/04_aicpu/

5.2 Description

Demonstrates AI CPU programming.

5.3 Key Features

CPU-side operations
Data preprocessing
Host-device interaction

5.4 Example Structure

Similar to other examples.

6. SIMD-SIMT Hybrid Examples

6.1 Location

examples/05_simd_simt_hybrid/

6.2 Description

Demonstrates hybrid SIMD and SIMT programming.

6.3 Key Features

Combined programming models
Optimized kernel design
Flexible execution

6.4 Example Structure

Similar to other examples.

7. Example Categories

7.1 Basic Operations

Data copy
Vector addition
Matrix multiplication

7.2 Advanced Operations

Fused operations
Optimized kernels
Hybrid programming

7.3 Real-world Applications

Neural network layers
Image processing
Signal processing

8. Building Examples

8.1 Prerequisites

Ascend CANN toolkit
Ascend NPU hardware
Build tools (cmake, make)

8.2 Build Commands

cd examples/01_simd_cpp_api
mkdir build && cd build
cmake ..
make

8.3 Running Examples

./example_name [args]

9. Example Analysis

9.1 Basic GEMM Example

// Copy inputs to local memory
DataCopy(src0_local, src0_global, m * k);
DataCopy(src1_local, src1_global, k * n);

// Matrix multiply
Mmad(dst_local, src0_local, src1_local, params);

// Copy output to global
DataCopy(dst_global, dst_local, m * n);

Key concepts:

Data movement (DataCopy)
Matrix operation (Mmad)
Memory hierarchy (GM ↔ UB)

9.2 Fused Operation Example

// Copy inputs
DataCopy(src0_local, src0_global, count);
DataCopy(src1_local, src1_global, count);

// Compute
Mul(temp_local, src0_local, src1_local, count);
Add(dst_local, temp_local, bias_local, count);
Relu(dst_local, dst_local, count);

// Copy output
DataCopy(dst_global, dst_local, count);

Key concepts:

Fused operations
Intermediate buffers
Pipeline optimization

10. vs CUTLASS Examples

10.1 Similarities

Both provide example-based learning
Both demonstrate key operations
Both show optimization patterns

10.2 Differences

Feature: CUTLASS vs AscendC
Hardware: GPU vs NPU
Language: CUDA vs C/C++
Tensor Core: mma.sync vs Cube unit
Memory: Shared Memory vs UB/L1

10.3 Mapping

CUTLASS Example: AscendC Equivalent
00_basic_gemm: Basic GEMM example
12_gemm_bias_relu: Fused operation
41_fused_multi_head_attention: Advanced fusion

11. Example Selection Guide

11.1 For Beginners

Start with 01_simd_cpp_api
Understand basic operations
Learn data movement

11.2 For SIMD Programming

Study 01_simd_cpp_api
Understand tensor operations
Learn vector operations

11.3 For SIMT Programming

Study 03_simt_api
Understand thread-level operations
Learn parallel programming

11.4 For Hybrid Programming

Study 05_simd_simt_hybrid
Understand combined models
Learn optimized design

12. Example Best Practices

12.1 Study Approach

Read README first
Understand code structure
Run and observe output

12.2 Code Analysis

Identify data flow
Understand operations
Analyze performance

12.3 Modification

Try variations
Optimize parameters
Measure impact

13. Expert Example Analysis

When analyzing examples:

Step 1: Understand Purpose

What operation is performed
What optimization is shown
What hardware is targeted

Step 2: Analyze Code

Data movement patterns
Computation structure
Synchronization

Step 3: Measure Performance

Identify bottlenecks
Compare alternatives
Optimize critical paths

Step 4: Apply to Custom Code

Extract patterns
Adapt to requirements
Test thoroughly

14. Expert Knowledge Summary

AscendC examples demonstrate:

Basic SIMD operations
SIMT programming
Hybrid programming patterns
Real-world applications

An AscendC expert should:

Study all example categories
Understand key patterns
Apply to custom development
Optimize for performance
