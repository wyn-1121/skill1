# Build and Compilation Guide

> Source: `source/ascendc/asc-devkit-master/`
> Build System: CMake + asc-devkit framework

---

## 1. Build System Overview

### 1.1 Directory Structure

```
asc-devkit-master/
├── cmake/                          # CMake modules
│   ├── CMakeLists.txt              # Root cmake
│   ├── config.cmake                # Build configuration
│   ├── dependencies.cmake          # External dependencies
│   ├── fetch_cann_cmake.cmake      # Fetch CANN SDK
│   ├── func.cmake                  # Utility functions
│   ├── package.cmake               # Packaging
│   ├── version_info.cmake          # Version info
│   └── modules/                    # Sub-modules
├── CMakeLists.txt                  # Top-level CMake
├── impl/                           # Implementation headers
│   └── tensor_api/
│       └── CMakeLists.txt          # Installs impl/tensor_api
├── include/                        # Public headers
│   └── tensor_api/
├── examples/                       # Example code
├── tests/                          # Test suites
│   ├── CMakeLists.txt
│   └── api/
│       └── tensor_api/
│           └── CMakeLists.txt
└── build.sh                        # Build script
```

### 1.2 CMake Targets

| Target | Description |
|--------|-------------|
| `asc-devkit` | Main library (installs headers + impl) |
| `ascendc_ut_tensor_api_NPU_ARCH_3510_AIC` | Tensor API tests (AIC) |
| `ascendc_ut_tensor_api_NPU_ARCH_3510_AIV` | Tensor API tests (AIV) |
| `ascendc_tensor_api_header_checker` | Header compilation check |

---

## 2. Architecture Targets

### 2.1 NPU_ARCH_3510_AIC

- **Architecture:** Ascend 3510 AIC (AI Core)
- **Compile define:** `__NPU_ARCH__=3510`
- **Core type:** Cube Unit + Vector Unit
- **Use case:** Matrix operations, general compute

### 2.2 NPU_ARCH_3510_AIV

- **Architecture:** Ascend 3510 AIV (AI Vector)
- **Compile define:** `__NPU_ARCH__=3510`
- **Core type:** Vector Unit only
- **Use case:** Vector operations, data movement

### 2.3 Build Configuration

```cmake
# From tests/api/tensor_api/CMakeLists.txt
set(ASCENDC_UT_PRODUCT_TYPE_LIST
    NPU_ARCH_3510_AIC
    NPU_ARCH_3510_AIV
)

# Per-target defines
target_compile_definitions(ascendc_ut_tensor_api_${product_type} PRIVATE
    UT_TEST
    ASCENDC_OOM=1
    ASCENDC_DUMP=0
    $<$<STREQUAL:${product_type},NPU_ARCH_3510_AIC>:__NPU_ARCH__=3510>
    $<$<STREQUAL:${product_type},NPU_ARCH_3510_AIV>:__NPU_ARCH__=3510>
    __disable_kernel_type_autoinfer__=
)
```

---

## 3. Compilation

### 3.1 .asc File Compilation

AscendC kernel files use `.asc` extension:

```bash
# Compile a single .asc file
# The asc-devkit build system handles .asc files via the NPU compiler

# Example: copy_in_tensor_api.asc
# The file includes:
# - tensor_api/tensor.h (Tensor API)
# - acl/acl.h (ACL runtime)
# - kernel_basic_intf.h (kernel interface)
```

### 3.2 Build Script

```bash
# Full build
./build.sh

# The build script:
# 1. Configures CMake
# 2. Builds all targets
# 3. Runs tests
```

### 3.3 CMake Build Commands

```bash
# Configure
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build specific target
make ascendc_ut_tensor_api_NPU_ARCH_3510_AIC

# Build all
make -j$(nproc)
```

---

## 4. Test Execution

### 4.1 Test Structure

```
tests/api/tensor_api/
├── basic_struct/           # Basic structure tests (no hardware)
│   ├── layout/             # Layout tests
│   ├── pointer/            # Pointer tests
│   └── tensor/             # Tensor tests
├── npu_arch_3510/          # Hardware-specific tests
│   ├── aic/                # AIC tests (Cube)
│   └── aiv/                # AIV tests (Vector)
└── ascendc_tensor_api_header_checker/  # Header compilation check
```

### 4.2 Running Tests

```bash
# Run all tensor API tests
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC

# Run specific test suite
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC --gtest_filter="Tensor_Api_Layout_Struct.*"

# Run with verbose output
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC --gtest_print_time=1
```

### 4.3 Test Categories

| Category | Binary Suffix | Description |
|----------|--------------|-------------|
| `basic_struct` | (included in both) | Layout, pointer, tensor structure tests |
| `npu_arch_3510_aic` | `_NPU_ARCH_3510_AIC` | AIC copy, MMAD tests |
| `npu_arch_3510_aiv` | `_NPU_ARCH_3510_AIV` | AIV vector copy tests |

### 4.4 Test Dependencies

```cmake
# From tests/api/tensor_api/CMakeLists.txt
target_link_libraries(ascendc_ut_tensor_api_${product_type} PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub_basic>
    $<$<STREQUAL:${product_type},NPU_ARCH_3510_AIC>:tikicpulib::ascend950pr_9599>
    $<$<STREQUAL:${product_type},NPU_ARCH_3510_AIV>:tikicpulib::ascend950pr_9599>
    -Wl,--no-as-needed
    error_manager
    mmpa
    c_sec
    -Wl,--as-needed
)
```

---

## 5. Header Installation

### 5.1 Install Locations

```cmake
# From impl/tensor_api/CMakeLists.txt
install(DIRECTORY ${ASCENDC_INCLUDE_DIR}/tensor_api
    DESTINATION ${INSTALL_LIBRARY_DIR}/asc/include
    COMPONENT asc-devkit
)

install(DIRECTORY ${ASCENDC_IMPL_DIR}/tensor_api
    DESTINATION ${INSTALL_LIBRARY_DIR}/asc/impl
    COMPONENT asc-devkit
)
```

After installation:
```
<prefix>/asc/include/tensor_api/     # Public headers
<prefix>/asc/impl/tensor_api/        # Implementation headers
```

### 5.2 Include Paths

```cmake
# Test include paths
set(ASCENDC_UT_HEADER
    ${CMAKE_CURRENT_LIST_DIR}/..
    ${ASCENDC_DIR}/
    ${ASCENDC_DIR}/include
    ${ASCENDC_DIR}/include/c_api
    ${ASCENDC_DIR}/include/utils
    ${ASCENDC_DIR}/impl
    ${ASCENDC_DIR}/impl/c_api
)
```

---

## 6. Compiler Flags

### 6.1 Required Flags

```cmake
# C++ standard
set(CMAKE_CXX_STANDARD 17)

# Test-specific flags
target_compile_options(ascendc_ut_tensor_api_${product_type} PRIVATE
    -fno-access-control    # Allow access to private members in tests
    -Werror                # Treat warnings as errors
)
```

### 6.2 Important Macros

| Macro | Purpose |
|-------|---------|
| `__NPU_ARCH__=3510` | Target architecture |
| `UT_TEST` | Enable test mode |
| `ASCENDC_OOM=1` | OOM detection |
| `ASCENDC_DUMP=0` | Disable dump |
| `__disable_kernel_type_autoinfer__=` | Disable type inference |
| `ASCENDC_CPU_DEBUG` | CPU debug mode |

---

## 7. Example Build Workflow

### 7.1 Full Build from Source

```bash
# 1. Clone or navigate to source
cd source/ascendc/asc-devkit-master

# 2. Build the library
./build.sh

# 3. Run tests
cd build
ctest -R "tensor_api" --output-on-failure
```

### 7.2 Using in External Project

```cmake
# CMakeLists.txt
cmake_minimum_required(VERSION 3.16)
project(my_ascendc_kernel)

set(CMAKE_CXX_STANDARD 17)

# Find installed asc-devkit
find_package(asc-devkit REQUIRED)

# Include paths
include_directories(
    ${ASCENDC_INCLUDE_DIR}
    ${ASCENDC_IMPL_DIR}
)

# Add kernel source
add_executable(my_kernel kernel.asc)
```

### 7.3 Kernel Compilation

```bash
# Compile .asc kernel file
# The asc-devkit build system uses the NPU compiler (ncc)
# ncc handles:
# - Header inclusion
# - Template instantiation
# - Hardware instruction generation
# - Binary output
```

---

## 8. Debug Build

### 8.1 CPU Debug Mode

```cmake
# Enable CPU debug for testing without hardware
add_definitions(-DASCENDC_CPU_DEBUG)

# With CPU debug, you can run on CPU for logic testing
# (No actual hardware instructions generated)
```

### 8.2 Debug Macros

```cpp
// In kernel code
#ifdef ASCENDC_CPU_DEBUG
    // CPU simulation mode
    #include "cpu_debug_launch.h"
#endif
```

### 8.3 Platform Selection

```cpp
// Host-side platform selection
#if defined(ASCENDC_CPU_DEBUG) && (__NPU_ARCH__ == 3510)
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend950PR_9589");
#else
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
#endif
```
