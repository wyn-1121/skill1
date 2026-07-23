AscendC Build and Test Guide
1. Overview

AscendC uses CMake build system for compilation.

Build components:

Source code
Examples
Tests
Tools

2. Prerequisites

2.1 Software Requirements

Ascend CANN toolkit
CMake (3.16+)
GCC (7.3+)
Python (3.7+)

2.2 Hardware Requirements

Ascend NPU (310, 910, etc.)
Sufficient memory
Storage space

3. Build System

3.1 Location

Root: CMakeLists.txt
Tools: scripts/
Tests: tests/

3.2 Build Commands

3.2.1 Basic Build

mkdir build && cd build
cmake ..
make -j$(nproc)

3.2.2 Build Specific Component

# Build examples
make examples

# Build tests
make tests

# Build tools
make tools

3.2.3 Installation

make install

4. Build Configuration

4.1 CMake Options

CUTLASS_ENABLE_TESTS: Enable tests
CUTLASS_ENABLE_EXAMPLES: Enable examples
CUTLASS_ENABLE_TOOLS: Enable tools
CMAKE_BUILD_TYPE: Release/Debug

4.2 Example Configuration

cmake .. -DCUTLASS_ENABLE_TESTS=ON \
         -DCUTLASS_ENABLE_EXAMPLES=ON \
         -DCMAKE_BUILD_TYPE=Release

5. Examples Build

5.1 Location

examples/

5.2 Build Commands

cd examples
mkdir build && cd build
cmake ..
make -j$(nproc)

5.3 Running Examples

./example_name [args]

Example:

./01_simd_cpp_api/vector_add 128

6. Tests

6.1 Location

tests/

6.2 Test Categories

Unit tests
Integration tests
Performance tests

6.3 Running Tests

cd tests
mkdir build && cd build
cmake ..
make -j$(nproc)
ctest

6.4 Test Examples

# Run all tests
ctest

# Run specific test
ctest -R test_name

# Run with verbose output
ctest -V

7. Tools

7.1 Location

tools/

7.2 Tool Categories

Build tools
Analysis tools
Optimization tools

7.3 Using Tools

cd tools
./tool_name [options]

8. Common Build Issues

8.1 CMake Errors

Issue: CMake version too old
Solution: Upgrade CMake to 3.16+

Issue: Missing dependencies
Solution: Install required packages

8.2 Compilation Errors

Issue: GCC version incompatible
Solution: Use GCC 7.3+

Issue: Missing headers
Solution: Check include paths

8.3 Link Errors

Issue: Missing libraries
Solution: Check library paths

9. Build Optimization

9.1 Parallel Build

make -j$(nproc)

Use multiple cores for faster build.

9.2 Incremental Build

Only rebuild changed files.

make

9.3 Clean Build

make clean
make

10. Cross-Compilation

10.1 Target Platform

Ascend NPU (ARM architecture)

10.2 Cross-Compilation Setup

Set toolchain file
Configure cross-compiler
Build for target

11. vs CUTLASS Build System

11.1 Similarities

Both use CMake
Both have similar structure
Both support examples and tests

11.2 Differences

Feature: CUTLASS vs AscendC
Hardware: GPU vs NPU
Compiler: nvcc vs g++
Libraries: CUDA vs CANN

11.3 Build Commands Comparison

CUTLASS: AscendC
mkdir build: mkdir build
cmake ..: cmake ..
make: make

12. Build Best Practices

12.1 Clean Build

Start with clean build directory
Remove build artifacts
Ensure fresh configuration

12.2 Incremental Build

Use incremental builds for development
Only rebuild changed files
Save build time

12.3 Parallel Build

Use parallel builds
Optimize build time
Use appropriate core count

13. Troubleshooting

13.1 Build Fails

Check CMake output
Verify dependencies
Check compiler version

13.2 Tests Fail

Check test output
Verify hardware availability
Check environment setup

13.3 Performance Issues

Profile build process
Optimize build configuration
Use caching

14. Expert Build Knowledge

An AscendC expert should understand:

Build system structure
CMake configuration
Build optimization
Troubleshooting
Cross-compilation

Build expertise enables:

Efficient development
Rapid iteration
Performance optimization
