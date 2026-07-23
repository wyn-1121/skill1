# CMake Build System

## Overview

CUTLASS uses CMake as its build system. This document covers the root CMakeLists.txt, build options, and how to build examples and custom kernels.

**Root**: `/Users/wyn/kernel-agent/source/cutlass/CMakeLists.txt` (1215 lines)

---

## 1. Root CMakeLists.txt Structure

```cmake
# From: CMakeLists.txt (lines 1-50)

cmake_minimum_required(VERSION 3.18)

project(cutlass VERSION 3.5.0 LANGUAGES CXX CUDA)

# ────────────────────────────────────────────────────────────────
# CUDA Architecture Support
# ────────────────────────────────────────────────────────────────

# Supported architectures:
# - SM70: V100 (Volta)
# - SM75: T4 (Turing)
# - SM80: A100 (Ampere)
# - SM86: RTX 3090 (Ampere)
# - SM89: RTX 4090 (Ada Lovelace)
# - SM90: H100 (Hopper)
# - SM100: B100/B200 (Blackwell)

# Default architectures:
set(CUTLASS_NVCC_ARCHS_DEFAULT "70;75;80;86;89;90" CACHE STRING
    "Default CUDA architectures")

# Architecture-specific flags:
set(CUDA_ARCH_LIST "")
foreach(arch IN LISTS CUTLASS_NVCC_ARCHS_DEFAULT)
    list(APPEND CUDA_ARCH_LIST "-gencode arch=compute_${arch},code=sm_${arch}")
endforeach()
```

---

## 2. Key Build Options

```cmake
# From: CMakeLists.txt (lines 50-150)

# ────────────────────────────────────────────────────────────────
# Build Options
# ────────────────────────────────────────────────────────────────

# Examples
option(CUTLASS_ENABLE_EXAMPLES "Build CUTLASS examples" ON)

# Tests
option(CUTLASS_ENABLE_TESTS "Build CUTLASS tests" OFF)

# Library
option(CUTLASS_ENABLE_LIBRARY "Build CUTLASS library" ON)

# Library kernels
option(CUTLASS_LIBRARY_KERNELS "Comma-separated list of kernels to build" 
    "all")

# CuTe
option(CUTLASS_ENABLE_CUTE "Enable CuTe library" ON)

# Tensor Core support
option(CUTLASS_ENABLE_TENSOR_CORE_MMA "Enable Tensor Core MMA" ON)

# Profiler
option(CUTLASS_ENABLE_PROFILER "Build CUTLASS profiler" ON)

# Python bindings
option(CUTLASS_ENABLE_PYTHON "Build Python bindings" OFF)

# Documentation
option(CUTLASS_ENABLE_DOCS "Build documentation" OFF)
```

---

## 3. Architecture Detection

```cmake
# From: CMakeLists.txt (lines 150-300)

# ────────────────────────────────────────────────────────────────
# Architecture Detection
# ────────────────────────────────────────────────────────────────

# Detect available architectures
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER_LOADED)
    # Query CUDA capabilities
    execute_process(
        COMMAND ${CMAKE_CUDA_COMPILER} --list-gpu-arch
        OUTPUT_VARIABLE CUDA_ARCH_LIST
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    
    # Parse output
    string(REPLACE "\n" ";" CUDA_ARCH_LIST "${CUDA_ARCH_LIST}")
    
    # Set architecture flags
    foreach(arch IN LISTS CUDA_ARCH_LIST)
        string(REGEX MATCH "sm_([0-9]+)" match ${arch})
        if(match)
            set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES};${CMAKE_MATCH_1}")
        endif()
    endforeach()
endif()

# Architecture-specific compile flags:
# SM70+: --threads 0 (multi-threaded compilation)
# SM80+: --ptxas-options=-v (verbose ptxas)
# SM90+: --expt-relaxed-constexpr (constexpr extensions)
```

---

## 4. Include Paths and Libraries

```cmake
# From: CMakeLists.txt (lines 300-500)

# ────────────────────────────────────────────────────────────────
# Include Paths
# ────────────────────────────────────────────────────────────────

# CUTLASS headers
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/tools/util/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

# CuTe headers (part of CUTLASS)
# include/cute/ is included via include/cutlass/cute/...

# ────────────────────────────────────────────────────────────────
# Dependencies
# ────────────────────────────────────────────────────────────────

# CUB (part of Thrust, included in CUDA Toolkit)
# Thrust (included in CUDA Toolkit)
# CUB and Thrust are header-only

# Optional: cuDNN for reference
option(CUTLASS_ENABLE_CUDNN "Enable cuDNN for reference" OFF)
if(CUTLASS_ENABLE_CUDNN)
    find_package(cuDNN REQUIRED)
endif()
```

---

## 5. Target Configuration

```cmake
# From: CMakeLists.txt (lines 500-700)

# ────────────────────────────────────────────────────────────────
# CUTLASS Library Target
# ────────────────────────────────────────────────────────────────

add_library(cutlass INTERFACE)

target_include_directories(cutlass INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(cutlass INTERFACE
    cxx_std_17
    cuda_std_17
)

# CUDA architecture flags
target_compile_options(cutlass INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_ARCH_FLAGS}>
)

# ────────────────────────────────────────────────────────────────
# CuTe Target
# ────────────────────────────────────────────────────────────────

add_library(cute INTERFACE)

target_include_directories(cute INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# ────────────────────────────────────────────────────────────────
# Utility Library
# ────────────────────────────────────────────────────────────────

add_library(cutlass_utils STATIC
    ${CMAKE_SOURCE_DIR}/tools/util/src/tensor_io.cpp
    ${CMAKE_SOURCE_DIR}/tools/util/src/random_init.cpp
)

target_link_libraries(cutlass_utils PUBLIC cutlass)
```

---

## 6. Examples Build System

```cmake
# From: CMakeLists.txt (lines 700-900)

# ────────────────────────────────────────────────────────────────
# Examples
# ────────────────────────────────────────────────────────────────

if(CUTLASS_ENABLE_EXAMPLES)
    # Auto-discover examples
    file(GLOB EXAMPLE_DIRS 
        ${CMAKE_SOURCE_DIR}/examples/[0-9]*
    )
    
    foreach(example_dir IN LISTS EXAMPLE_DIRS)
        get_filename_component(example_name ${example_dir} NAME)
        
        # Check for CMakeLists.txt
        if(EXISTS ${example_dir}/CMakeLists.txt)
            add_subdirectory(${example_dir})
        endif()
    endforeach()
endif()

# Example CMakeLists.txt pattern (e.g., 00_basic_gemm):
# ─────────────────────────────────────────────────────────────
# add_executable(cutlass_gemm_example
#     cutlass_gemm_example.cu
# )
# 
# target_link_libraries(cutlass_gemm_example
#     cutlass
#     cutlass_utils
# )
# 
# target_include_directories(cutlass_gemm_example PRIVATE
#     ${CMAKE_SOURCE_DIR}/include
#     ${CMAKE_SOURCE_DIR}/tools/util/include
# )
# ─────────────────────────────────────────────────────────────
```

---

## 7. Library Build System

```cmake
# From: CMakeLists.txt (lines 900-1050)

# ────────────────────────────────────────────────────────────────
# CUTLASS Library
# ────────────────────────────────────────────────────────────────

if(CUTLASS_ENABLE_LIBRARY)
    # Library kernels are pre-instantiated GEMM configurations
    # Used by CUTLASS profiler and CUTLASSFunc (Python)
    
    # Kernel list parsing
    string(REPLACE "," ";" KERNEL_LIST "${CUTLASS_LIBRARY_KERNELS}")
    
    # Generate kernel instantiations
    # Each kernel is a specific combination of:
    # - Element types (FP16, FP32, INT8, etc.)
    # - Tile sizes (128x128x64, 256x128x64, etc.)
    # - Architecture (SM80, SM90, SM100)
    # - Epilogue (linear, relu, etc.)
    
    # Example: Generate SM80 FP16 GEMM kernels
    add_library(cutlass_kernels STATIC
        # Auto-generated kernel files
    )
    
    target_link_libraries(cutlass_kernels PUBLIC cutlass)
endif()
```

---

## 8. Profiler Build System

```cmake
# From: CMakeLists.txt (lines 1050-1150)

# ────────────────────────────────────────────────────────────────
# CUTLASS Profiler
# ────────────────────────────────────────────────────────────────

if(CUTLASS_ENABLE_PROFILER)
    add_executable(cutlass_profiler
        tools/profiler/main.cpp
        tools/profiler/GemmOperationProfiler.cu
        tools/profiler/ConvolutionOperationProfiler.cu
    )
    
    target_link_libraries(cutlass_profiler
        cutlass
        cutlass_utils
        cutlass_kernels
    )
    
    target_include_directories(cutlass_profiler PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/tools/profiler
        ${CMAKE_SOURCE_DIR}/tools/util/include
    )
endif()

# Usage:
# ./build/tools/profiler/cutlass_profiler --operation=Gemm \
#     --m=4096 --n=4096 --k=4096 \
#     --tile_shape=128,128,64 \
#     --data_type=fp16
```

---

## 9. Build Commands

### Basic Build

```bash
# Configure
cd /Users/wyn/kernel-agent/source/cutlass
mkdir -p build && cd build

# Configure CMake
cmake .. \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCUTLASS_NVCC_ARCHS_DEFAULT="80;89;90" \
    -DCUTLASS_ENABLE_EXAMPLES=ON \
    -DCUTLASS_ENABLE_TESTS=OFF

# Build (all examples)
make -j$(nproc)

# Build specific example
make cutlass_gemm_example

# Build profiler
make cutlass_profiler
```

### Build with Specific Architecture

```bash
# SM80 only (A100)
cmake .. -DCUTLASS_NVCC_ARCHS_DEFAULT="80"

# SM90 only (H100)
cmake .. -DCUTLASS_NVCC_ARCHS_DEFAULT="90"

# SM100 only (Blackwell)
cmake .. -DCUTLASS_NVCC_ARCHS_DEFAULT="100"

# Multiple architectures
cmake .. -DCUTLASS_NVCC_ARCHS_DEFAULT="80;89;90;100"
```

### Build Specific Examples

```bash
# Build all examples
make -j$(nproc)

# Build specific example
make cutlass_gemm_example
make cutlass_flash_attention

# Build profiler
make cutlass_profiler

# Build library kernels
make cutlass_kernels
```

---

## 10. Custom Kernel Build

### CMakeLists.txt for Custom Project

```cmake
# CMakeLists.txt for custom CUTLASS project

cmake_minimum_required(VERSION 3.18)
project(my_cutlass_project LANGUAGES CXX CUDA)

# Find CUTLASS
find_package(cutlass REQUIRED)

# Or use CUTLASS as subdirectory
add_subdirectory(path/to/cutlass)

# Custom kernel
add_executable(my_gemm
    my_gemm.cu
)

target_link_libraries(my_gemm
    cutlass
    cutlass_utils
)

target_include_directories(my_gemm PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

# Architecture flags
set_target_properties(my_gemm PROPERTIES
    CUDA_ARCHITECTURES "80;90"
    CUDA_SEPARABLE_COMPILATION ON
)
```

### Example Custom Kernel Build

```bash
# Build custom kernel
mkdir build && cd build
cmake .. \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCUTLASS_NVCC_ARCHS_DEFAULT="80"
make -j$(nproc)
./my_gemm
```

---

## 11. Build Issues and Solutions

### Issue 1: Architecture Not Supported

```bash
# Error: Unsupported GPU architecture 'compute_XX'
# Solution: Check CUDA version supports the architecture

# SM80 requires CUDA 11.0+
# SM90 requires CUDA 12.0+
# SM100 requires CUDA 12.4+

# Check CUDA version
nvcc --version

# Use compatible architecture
cmake .. -DCUTLASS_NVCC_ARCHS_DEFAULT="80"  # For CUDA 11+
```

### Issue 2: Missing Headers

```bash
# Error: cutlass/cute.hpp not found
# Solution: Ensure include path is correct

cmake .. -DCMAKE_INCLUDE_PATH=/path/to/cutlass/include
```

### Issue 3: Compilation Time

```bash
# Build takes very long
# Solution: Use fewer architectures, parallel build

cmake .. -DCUTLASS_NVCC_ARCHS_DEFAULT="80"  # Single arch
make -j$(nproc)  # Parallel build

# Or build specific targets
make cutlass_gemm_example -j8
```

### Issue 4: Shared Memory Size

```bash
# Error: requested shared memory exceeds limit
# Solution: Check shared memory requirements

# SM80: 48KB default, 96KB opt-in
# SM90: 228KB default (TMA)

# Use dynamic shared memory
# extern __shared__ float smem[];  // Dynamic allocation
```

---

## 12. Reference File Paths

| File | Lines | Description |
|------|-------|-------------|
| `CMakeLists.txt` | 1215 | Root build file |
| `examples/00_basic_gemm/CMakeLists.txt` | ~30 | Basic GEMM example |
| `examples/41_fused_multi_head_attention/CMakeLists.txt` | ~50 | Flash Attention |
| `examples/48_hopper_warp_specialized_gemm/CMakeLists.txt` | ~40 | SM90 GEMM |
| `tools/profiler/CMakeLists.txt` | ~100 | Profiler build |
| `tools/library/CMakeLists.txt` | ~80 | Library build |
| `test/CMakeLists.txt` | ~200 | Test build |

---

## 13. Quick Reference

| Command | Description |
|---------|-------------|
| `cmake .. -DCUTLASS_NVCC_ARCHS_DEFAULT="80"` | Set architecture |
| `make cutlass_gemm_example` | Build specific example |
| `make cutlass_profiler` | Build profiler |
| `./cutlass_profiler --operation=Gemm` | Profile GEMM |
| `cmake .. -DCUTLASS_ENABLE_EXAMPLES=ON` | Enable examples |
| `cmake .. -DCUTLASS_ENABLE_LIBRARY=ON` | Enable library |
| `cmake .. -DCUTLASS_LIBRARY_KERNELS="all"` | Build all kernels |
