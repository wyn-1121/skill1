# Build and Test Process

## Overview

编译测试流程定义了完整的构建和测试过程。

---

## 1. 项目结构

### 源码目录

```
asc-devkit-master/
├── CMakeLists.txt              # 顶层构建
├── include/tensor_api/         # 公开 API 头文件
├── impl/tensor_api/            # 实现文件
├── tests/api/tensor_api/       # 测试代码
│   ├── basic_struct/           # 基础结构测试
│   │   ├── layout/             # Layout 测试
│   │   ├── pointer/            # Pointer 测试
│   │   └── tensor/             # Tensor 测试
│   ├── npu_arch_3510/          # 硬件测试
│   │   ├── aic/                # AIC 测试 (Cube)
│   │   └── aiv/                # AIV 测试 (Vector)
│   └── ascendc_tensor_api_header_checker/
└── examples/01_simd_cpp_api/   # 示例代码
```

### 构建输出

```
build/
├── tests/
│   └── api/tensor_api/
│       ├── ascendc_ut_tensor_api_NPU_ARCH_3510_AIC
│       └── ascendc_ut_tensor_api_NPU_ARCH_3510_AIV
```

---

## 2. 编译流程

### 2.1 全量编译

```bash
# 进入项目目录
cd /path/to/asc-devkit

# 创建构建目录
mkdir -p build && cd build

# 配置 CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# 编译所有目标
make -j$(nproc)
```

### 2.2 特定目标编译

```bash
# 编译 AIC 测试
make ascendc_ut_tensor_api_NPU_ARCH_3510_AIC

# 编译 AIV 测试
make ascendc_ut_tensor_api_NPU_ARCH_3510_AIV

# 编译示例
make copy_in_tensor_api_example
make matmul_tensor_api_example
```

### 2.3 优化代码集成

```bash
# 如果优化 Agent 修改了 impl/tensor_api/，只需重新编译测试
make ascendc_ut_tensor_api_NPU_ARCH_3510_AIC -j$(nproc)
```

---

## 3. 测试流程

### 3.1 运行测试

```bash
# 运行所有 AIC 测试
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC

# 运行所有 AIV 测试
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIV

# 运行特定测试套件
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="Tensor_Api_Layout_Struct.*"

# 运行特定测试用例
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="Tensor_Api_Layout_Struct.LayoutCreationTest"

# 打印测试时间
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_print_time=1
```

### 3.2 测试结果

```
[==========] Running 15 tests from 5 test suites.
[----------] Global test environment set-up.
[----------] 3 tests from Tensor_Api_Layout_Struct
[ RUN      ] Tensor_Api_Layout_Struct.LayoutCreationTest
[       OK ] Tensor_Api_Layout_Struct.LayoutCreationTest (0 ms)
[ RUN      ] Tensor_Api_Layout_Struct.ShapeQueryTest
[       OK ] Tensor_Api_Layout_Struct.ShapeQueryTest (0 ms)
[ RUN      ] Tensor_Api_Layout_Struct.CoordinateTest
[       OK ] Tensor_Api_Layout_Struct.CoordinateTest (0 ms)
[----------] 3 tests from Tensor_Api_Layout_Struct (1 ms total)

[----------] 4 tests from Tensor_Api_Copy_Atom
[ RUN      ] Tensor_Api_Copy_Atom.GM2L1Basic
[       OK ] Tensor_Api_Copy_Atom.GM2L1Basic (2 ms)
[ RUN      ] Tensor_Api_Copy_Atom.L1L0ABasic
[       OK ] Tensor_Api_Copy_Atom.L1L0ABasic (1 ms)
[ RUN      ] Tensor_Api_Copy_Atom.GM2UBVector
[       OK ] Tensor_Api_Copy_Atom.GM2UBVector (3 ms)
[ RUN      ] Tensor_Api_Copy_Atom.UBA2GMFixpipe
[       OK ] Tensor_Api_Copy_Atom.UBA2GMFixpipe (2 ms)
[----------] 4 tests from Tensor_Api_Copy_Atom (8 ms total)

[----------] 2 tests from Tensor_Api_Mmad_Atom
[ RUN      ] Tensor_Api_Mmad_Atom.BasicMmad
[       OK ] Tensor_Api_Mmad_Atom.BasicMmad (5 ms)
[ RUN      ] Tensor_Api_Mmad_Atom.KAccumulation
[       OK ] Tensor_Api_Mmad_Atom.KAccumulation (8 ms)
[----------] 2 tests from Tensor_Api_Mmad_Atom (13 ms total)

[----------] Global test environment tear-down.
[==========] 15 tests from 5 test suites ran (22 ms total)
[  PASSED  ] 15 tests.
```

---

## 4. 测试类别

### 4.1 布局测试 (Layout)

```bash
# 测试 Layout 构造
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="Layout_Struct.*"

# 测试 FrameLayout
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="FrameLayout.*"
```

### 4.2 搬运测试 (Copy)

```bash
# 测试 GM→L1
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="CopyAtom.GM2L1*"

# 测试 L1→L0
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="CopyAtom.L1L0*"

# 测试 GM→UB
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIV \
    --gtest_filter="CopyAtom.GM2UB*"
```

### 4.3 计算测试 (Mmad)

```bash
# 测试基本 Mmad
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="MmadAtom.BasicMmad"

# 测试 K 累加
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="MmadAtom.KAccumulation"

# 测试带 Bias 的 Mmad
./ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="MmadAtom.BiasMmad"
```

---

## 5. 编译错误诊断

### 常见错误

| 错误信息 | 可能原因 | 解决方案 |
|---------|---------|---------|
| `error: no instance of overloaded function "Te::MakeLayout"` | 参数类型错误 | 检查 MakeShape/MakeStride |
| `error: identifier "DataCopy" is undefined` | 头文件缺失 | 添加 `#include "tensor_api.h"` |
| `error: cannot convert "T*" to "__gm__ T*"` | 指针限定符错误 | 使用 `(__gm__ T*)` 转换 |
| `error: template argument deduction/substitution failed` | 模板参数不匹配 | 检查模板参数 |

### 解决步骤

```bash
# 1. 检查头文件
grep -r "MakeLayout" include/tensor_api/

# 2. 检查命名空间
grep -r "namespace.*Te" include/tensor_api/impl/tensor_api/

# 3. 检查类型推导
g++ -std=c++17 -E -I include/ -I impl/ test.cpp 2>&1 | grep error
```

---

## 6. 测试报告输出

### 6.1 成功测试

```json
{
  "compilation": "success",
  "correctness": "pass",
  "test_cases_passed": 15,
  "test_cases_total": 15,
  "test_duration_ms": 22
}
```

### 6.2 失败测试

```json
{
  "compilation": "success",
  "correctness": "fail",
  "test_cases_passed": 14,
  "test_cases_total": 15,
  "failed_tests": [
    {
      "name": "MmadAtom.KAccumulation",
      "error": "Expected: 256.0, Actual: 255.5",
      "line": 42
    }
  ]
}
```

### 6.3 编译失败

```json
{
  "compilation": "fail",
  "errors": [
    {
      "file": "impl/tensor_api/atom/tiled_copy_impl.h",
      "line": 88,
      "message": "no matching function for call to 'partition_S'"
    }
  ]
}
```
