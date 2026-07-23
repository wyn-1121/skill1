# AscendC Tensor API Official Documentation Index

> 官方文档地址:
> - 矩阵计算（TensorAPI）: https://gitcode.com/cann/asc-devkit/tree/master/docs/zh/api/SIMD-API/基础API/矩阵计算（TensorAPI）
> - 数据结构（BasicStructure）: https://gitcode.com/cann/asc-devkit/tree/master/docs/zh/api/SIMD-API/基础API/数据结构/TensorAPI-BasicStructure

---

## 一、矩阵计算（TensorAPI）

### 1.1 文档结构

| 章节 | 描述 |
|------|------|
| 概述 | 矩阵计算单元（Cube Unit）和矩阵计算流程 |
| 矩阵计算分形介绍 | 背景与核心概念、关键分形格式详解（NZ/ZN）、辅助矩阵分形格式 |
| 矩阵计算的搬入 (Copy In) | GM→L1, L1→L0A/L0B, L1→L0ScaleA/ScaleB 数据搬运 |
| Mmad计算 | Mmad 核心 API，关键特性说明，寄存器配置 |
| 矩阵计算的搬出 (Copy Out) | L0C→UB, L0C→GM 数据搬运 |

### 1.2 Mmad 核心 API

**头文件**: `#include "tensor_api/tensor.h"`

**数学表达式**:
```
C = A * B         (无 bias)
C = A * B + Bias  (有 bias)
```

**矩阵布局**:
| 矩阵 | 物理位置 | 维度 | 数据格式 |
|------|---------|------|---------|
| 左矩阵A | L0A Buffer | m × k | NZ |
| 右矩阵B | L0B Buffer | k × n | ZN |
| 结果矩阵C | L0C Buffer | m × n | NZ |

**函数原型**:
```cpp
// 无 bias
template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst,
    const FmTensor& fm, const FilterTensor& filter)

// 有 bias
template <typename AtomType, typename DstTensor, typename FmTensor,
          typename FilterTensor, typename BiasTensor, ...>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst,
    const FmTensor& fm, const FilterTensor& filter, const BiasTensor& bias)

// 构造 MmadAtom
template <typename MmadOperationType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation)

template <typename MmadOperationType, typename MmadTraitType>
__aicore__ inline constexpr auto MakeMmad(
    const MmadOperationType& mmadOperation, const MmadTraitType& mmadTrait)
```

**MmadParams 参数**:
| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| m | uint16_t | 0 | 左矩阵A高度，结果矩阵C高度 |
| n | uint16_t | 0 | 右矩阵B宽度，结果矩阵C宽度 |
| k | uint16_t | 0 | 左矩阵A宽度，右矩阵B高度 |
| unitFlag | uint8_t | 0 | 细粒度并行控制 (0/2/3) |
| cmatrixInitVal | bool | false | 是否初始化C矩阵为0 |

**MmadTrait 参数**:
| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| fmOffset | int32_t | 0 | 左矩阵offset（兼容参数）|
| kDirectionAlign | bool | false | K方向对齐控制（兼容参数）|
| cmatrixSource | bool | false | C矩阵初始值是否来源BT Buffer |
| disableGemv | bool | true | M=1时关闭GEMV模式 |
| mmadType | MmadType | NORMAL | 矩阵计算类型 (NORMAL/MX) |

**支持的数据类型组合**:
| 左矩阵A | 右矩阵B | 结果矩阵C |
|---------|---------|-----------|
| int8_t | int8_t | int32_t |
| half | half | float |
| float | float | float |
| bfloat16_t | bfloat16_t | float |
| fp8_e4m3fn_t | fp8_e4m3fn_t | float |
| fp8_e4m3fn_t | fp8_e5m2_t | float |
| fp8_e5m2_t | fp8_e4m3fn_t | float |
| fp8_e5m2_t | fp8_e5m2_t | float |
| hifloat8_t | hifloat8_t | float |

**约束说明**:
- dst 必须位于 L0C Buffer，fm 必须位于 L0A Buffer，filter 必须位于 L0B Buffer
- 结果矩阵C 起始地址 64Byte 对齐
- 左矩阵A/右矩阵B 起始地址 512Byte 对齐
- m/n/k 需与实际数据尺寸一致
- M/K/N 非16倍数时，硬件仍以 16×16 分形块组织数据

**调用示例**:
```cpp
#include "tensor_api/tensor.h"

__aicore__ inline void NormalMmadExample() {
    using namespace AscendC::Te;
    constexpr uint16_t m = 16, n = 16, k = 16;

    __ca__ half l0aBuf[m * k];
    __cb__ half l0bBuf[k * n];
    __cc__ float l0cBuf[m * n];

    auto l0A = MakeTensor(MakeMemPtr(l0aBuf), MakeFrameLayout<NZLayoutPtn, half>(m, k));
    auto l0B = MakeTensor(MakeMemPtr(l0bBuf), MakeFrameLayout<ZNLayoutPtn, half>(k, n));
    auto l0C = MakeTensor(MakeMemPtr(l0cBuf), MakeFrameLayout<NZLayoutPtn, 16>(m, n));

    MmadParams params(m, n, k, 0, true);
    auto atom = MakeMmad(MmadOperation{}, MmadTraitDefault{}).with(params);
    Mmad(atom, l0C, l0A, l0B);
}
```

### 1.3 MX Mmad 模式

通过 `MmadTrait::mmadType = MmadType::MX` 设置。

```cpp
struct MmadTraitMX {
    using TraitType = AscendC::Te::MmadTrait;
    static constexpr const TraitType value =
        AscendC::Te::MmadTrait(0, false, false, true, AscendC::Te::MmadType::MX);
};
```

支持 fp4x2 和 fp8 数据类型。

---

## 二、数据结构（TensorAPI-BasicStructure）

### 2.1 文档结构

| 章节 | 内容 |
|------|------|
| **tensor_structure** | Tensor 数据结构、Pointer、ViewEngine |
|  | MakeTensor、MakeMemPtr、Slice |
| **layout_structure** | Layout 和层次化表述法、Layout、Shape、Stride、Coord |
|  | MakeLayout、MakeFrameLayout、MakeShape、MakeStride、MakeCoord |
|  | GetShape、GetStride、Get、Select、Capacity、Size、Coshape、Cosize、Rank |
| **utils** | 工具类 API |

### 2.2 MakeLayout API

**头文件**: `#include "tensor_api/tensor.h"`

```cpp
// 显式指定 Shape 和 Stride
template <typename T, typename U>
__aicore__ inline constexpr auto MakeLayout(const T& shape, const U& stride)

// 仅指定 Shape，自动推导 Stride（行优先紧凑布局）
template <typename ShapeType>
__aicore__ inline constexpr auto MakeLayout(const ShapeType& shape)
```

**返回值**: `Layout<Shape, Stride>` 类型对象

**调用示例**:
```cpp
// 显式 Shape + Stride
auto layout1 = MakeLayout(MakeShape(8, 16), MakeStride(16, 1));

// 仅 Shape，自动推导: MakeShape(8, 16, 32) → Stride = (512, 32, 1)
auto layout2 = MakeLayout(MakeShape(8, 16, 32));

// 嵌套 Shape → 嵌套 Stride (FrameLayout)
auto layout3 = MakeLayout(MakeShape(MakeShape(2, 4), MakeShape(8, 16)));
```

**注意**: MakeLayout 不显式携带 LayoutPattern 信息，可用 `GetLayoutPattern` 自动推导，或使用 `MakePatternLayout` 显式指定。

### 2.3 MakeTensor API

**头文件**: `#include "tensor_api/tensor.h"`

```cpp
template <typename Iterator, typename... Args>
__aicore__ inline constexpr auto MakeTensor(const Iterator& iter, const Args&... args)
```

**参数**:
- `iter`: ViewEngine 对象（由 MakeMemPtr 生成）
- `args`: 可变参数，支持 1 个 Layout 对象或 2 个参数构建 Layout

**返回值**: 根据内存位置自动推导：
- GM 位置 → `GlobalTensor<TensorAttribute<Engine, Layout>>`
- Local Memory → `LocalTensor<TensorAttribute<Engine, Layout>>`

**调用示例**:
```cpp
// GlobalTensor: GM 指针 + Layout
auto gmPtr = MakeMemPtr<Location::GM, half>(gmAddr);
auto gmLayout = MakeLayout(MakeShape(32, 32), MakeStride(32, 1));
auto gmTensor = MakeTensor(gmPtr, gmLayout);

// LocalTensor: Local Memory 指针 + FrameLayout
constexpr int tileNum = 4;
__cbuf__ half dataPtr[tileNum];
auto ptr = MakeMemPtr(dataPtr);
auto layout = MakeFrameLayout<NZLayoutPnt, half>(32, 32);
auto tensor = MakeTensor(ptr, layout);

// 指针 + Shape + Stride
auto tensor2 = MakeTensor(ptr, MakeShape(32, 32), MakeStride(32, 32));
```

### 2.4 Layout Structure API 清单

| API | 描述 |
|-----|------|
| MakeLayout | 构造 Layout 对象 |
| MakeFrameLayout | 构造 FrameLayout（带 LayoutPattern）|
| MakeShape | 构造 Shape 元组 |
| MakeStride | 构造 Stride 元组 |
| MakeCoord | 构造 Coord 坐标 |
| GetShape | 获取 Layout 的 Shape |
| GetStride | 获取 Layout 的 Stride |
| Get | 获取 Layout 子维度 |
| Select | 选择 Layout 子维度 |
| Capacity | 获取 Layout 容量（含对齐填充）|
| Size | 获取 Layout 逻辑大小 |
| Coshape | 获取 Layout 的 Coshape |
| Cosize | 获取 Layout 的 Cosize |
| Rank | 获取 Layout 维数 |

### 2.5 Tensor Structure API 清单

| API | 描述 |
|-----|------|
| MakeTensor | 绑定指针和 Layout，生成 Tensor |
| MakeMemPtr | 创建内存指针（底层 ViewEngine）|
| Slice | Tensor 切片操作 |

---

## 三、矩阵计算流程

```
GM (Global Memory)
  │
  ▼ Copy (DataCopy)
UB (Unified Buffer) / L1
  │
  ▼ Copy (DataCopy)
L0A / L0B
  │
  ▼ Mmad (Cube Unit)
L0C
  │
  ▼ Copy (Fixpipe)
UB / GM
```

## 四、产品支持情况

文档中 API "产品支持情况" 标注为 `Ascend 950PR/Ascend 950DT：支持`，Atlas A2/A3 系列标注为不支持。

## 五、内存位置常量

| 位置 | 地址限定符 | 描述 |
|------|-----------|------|
| Location::GM | `__gm__` | Global Memory |
| Location::UB | `__ubuf__` | Unified Buffer |
| Location::L1 | `__cbuf__` | L1 Buffer |
| Location::L0A | `__ca__` | L0A Buffer (左矩阵) |
| Location::L0B | `__cb__` | L0B Buffer (右矩阵) |
| Location::L0C | `__cc__` | L0C Buffer (累加器) |
| Location::BIAS | - | Bias Buffer |
