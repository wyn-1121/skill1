# Layout 系统源码深度分析

> **核心文件**: `impl/tensor_api/tensor/layout_definition.h`, `layout_method.h`, `layout_pattern.h`, `layout_frame.h`, `layout_impl.h`, `layout_fractal.h`
> **公开 API**: `include/tensor_api/tensor.h` → `using namespace AscendC::Te`

---

## 1. Layout 核心类型 (`layout_definition.h:48-133`)

### Layout `<T, U, Info>` — 三参数模板

```cpp
template <typename T, typename U, typename Info = Std::ignore_t>
struct Layout : private Std::tuple<T, U>
{
    static constexpr auto depth = NestingDepthV<T>;  // shape 嵌套深度
    static constexpr auto rank  = Std::tuple_size_v<T>; // 顶层维度数

    // 构造
    __aicore__ inline constexpr Layout(const T& shape={}, const U& stride={});

    // 查询
    template <size_t... I> __aicore__ inline constexpr decltype(auto) Shape();
    template <size_t... I> __aicore__ inline constexpr decltype(auto) Stride() const;

    // 坐标→索引
    template <typename S>
    __aicore__ inline constexpr auto operator()(const S& coord) const;
    // → Crd2Idx(coord, Shape(), Stride())

    // 度量
    template <size_t... I> auto Rank() const;
    template <size_t... I> auto Size() const;     // 元素个数
    template <size_t... I> auto Capacity() const; // 含对齐填充的容量

    // 提取
    template <size_t... I> auto Get();  // 按索引提取子 Layout
};
```

**与共享 tuple 的关系**: `Layout` 通过 `private Std::tuple<T,U>` 存储 shape+stride，`Shape()`/`Stride()` 通过 `GetValue<0,I...>(tuple)` / `GetValue<1,I...>(tuple)` 访问。

### 类型别名 (`layout_definition.h:36-46`)

```cpp
template <typename... Shapes>  using Shape  = Std::tuple<Shapes...>;
template <typename... Strides> using Stride = Std::tuple<Strides...>;
template <typename... Layouts> using Tile   = Std::tuple<Layouts...>;
template <typename... Coords>  using Coord  = Std::tuple<Coords...>;
```

### Info 提取 (`layout_definition.h:135-162`)

```cpp
// 主模板 — 非 tuple<Pattern,Trait> 的 Info
template <typename T>
struct GetLayoutInfo { using type = Std::tuple<Std::ignore_t, Std::ignore_t>; };

// 特化 — tuple<Pattern, Trait>
template <typename T, typename U, typename LayoutPattern, typename TraitType>
struct GetLayoutInfo<Layout<T, U, Std::tuple<LayoutPattern, TraitType>>> {
    using type = Std::tuple<LayoutPattern, TraitType>;
};

template <typename T>
using GetLayoutTrait  = typename GetTraitType<Std::remove_cvref_t<T>>::type;
template <typename T>
using GetLayoutPattern = typename GetPattern<Std::remove_cvref_t<T>>::type;
```

关键：只有通过 `MakePatternLayout` / `MakeFrameLayout` 构造的 Layout 才返回真正的 Pattern+Trait，`MakeLayout` 构造的返回 `Std::ignore_t`。

---

## 2. Layout 构造工厂 (`layout_method.h`)

### MakeLayout — 两个重载

**重载 1**: 显式 shape+stride (`:58-66`)
```cpp
template <typename T, typename U>
__aicore__ inline constexpr auto MakeLayout(const T& shape, const U& stride)
{
    static_assert(Std::is_tuple_v<T> && Std::is_tuple_v<U>);
    static_assert(NestingDepthV<T> == NestingDepthV<U>
               && Std::tuple_size_v<T> == Std::tuple_size_v<U>);
    return Layout<T, U>(shape, stride);  // Info=Std::ignore_t
}
```

**重载 2**: 仅 shape，自动 stride (`:149-159`)
```cpp
template <typename ShapeType>
__aicore__ inline constexpr auto MakeLayout(const ShapeType& shape)
{
    using ElemT = Std::remove_cvref_t<decltype(Std::get<0>(shape))>;
    if constexpr (Std::is_tuple_v<ElemT>) {
        return MakeLayout(shape, ComputeStride(shape));   // 嵌套/fractal
    } else {
        return MakeLayout(shape, ComputeFlatStride(shape)); // 平坦
    }
}
```

### ComputeFlatStride — 平坦 shape 的 stride 推导 (`:141-147`)

```cpp
// shape = (x1, x2, ..., xn) → stride = (x2*...*xn, ..., xn, 1)
// 即：默认行优先（右端连续）
template <typename ShapeType>
__aicore__ inline constexpr auto ComputeFlatStride(const ShapeType& shape) {
    constexpr size_t N = Std::tuple_size_v<ShapeType>;
    return BuildFlatStrideImpl(shape, Std::make_index_sequence<N>{});
}
// stride[N-1] = 1, stride[i] = stride[i+1] * shape[i+1]
```

例：`MakeLayout(MakeShape(3,4))` → stride = `(4, 1)` — 行优先。

### ComputeStride — 嵌套/fractal shape 的 stride 推导 (`:102-118`)

```cpp
// shape = ((row0,row1,...), (col0,col1,...))  — 必须恰好两层嵌套
// stride[0][0] = 1
// stride[0][i] = shape[0][i-1] * shape[1][i-1] * stride[0][i-1]
// stride[1][i] = shape[0][i] * stride[0][i]
template <typename ShapeType>
__aicore__ inline constexpr auto ComputeStride(const ShapeType& shape) {
    const auto& row = Std::get<0>(shape);
    const auto& col = Std::get<1>(shape);
    // BuildStrideRowImpl + BuildStrideColImpl
    auto stride0 = BuildStrideRowImpl(row, col, Seq{});
    auto stride1 = BuildStrideColImpl(row, col, Seq{});
    return MakeStride(stride0, stride1);
}
```

### MakeShape / MakeStride / MakeCoord / MakeTile

```cpp
MakeShape(x1, x2, ...) → Std::tuple<T, Ts...>
MakeStride(s1, s2, ...) → Std::tuple<T, Ts...>
MakeCoord(c1, c2, ...)  → Std::tuple<T, Ts...>
MakeTile(layouts...)    → Std::tuple<Layouts...>
```

---

## 3. LayoutPattern 系统 (`layout_pattern.h:30-41`)

### 12 种 LayoutPattern 标签

```cpp
struct ZNLayoutPtn {};        // Fractal ZN — B 矩阵
struct ZZLayoutPtn {};        // Fractal ZZ — 特殊转置
struct NNLayoutPtn {};        // Fractal NN — FP8 专用
struct NZLayoutPtn {};        // Fractal NZ — A 矩阵, C 输出
struct NDLayoutPtn {};        // ND — 行优先连续
struct DNLayoutPtn {};        // DN — 列优先连续
struct NDExtLayoutPtn {};     // ND + 前导 _1 (Slice 场景)
struct DNExtLayoutPtn {};     // DN + 前导 _1
struct ScaleANDLayoutPtn {};  // Scale A ND (MX 量化)
struct ScaleADNLayoutPtn {};  // Scale A DN
struct ScaleBNDLayoutPtn {};  // Scale B ND
struct ScaleBDNLayoutPtn {};  // Scale B DN
```

### MakePatternLayout (`:43-48`)

```cpp
template <typename LayoutPattern, typename TraitType,
          typename ShapeType, typename StrideType>
__aicore__ inline constexpr auto
MakePatternLayout(const ShapeType& shape, const StrideType& stride) {
    return Layout<ShapeType, StrideType, Std::tuple<LayoutPattern, TraitType>>(shape, stride);
}
```

这是所有带 Pattern 的 Layout 的底层工厂。所有 FrameLayout maker 最终都调用它。

---

## 4. FrameLayout 生成器 (`layout_pattern.h:57-285`)

12 种 Pattern 各有自己的 maker struct，在 `LayoutFormatSet` (`layout_frame.h:30-36`) 中注册为 TupleMap。

### NZ (最常用 — A 矩阵)

```cpp
// MakeNzFrameLayout::Make<TraitType>(row, column)
// C0 = TraitType::C0_ELEMENT (默认 16), FRACTAL = 16
auto shape = MakeShape(
    MakeShape(FRACTAL_FIXED, ceil_div(row, FRACTAL_FIXED)),    // (16, ceil(M/16))
    MakeShape(C0,          ceil_div(col, C0)));                 // (16, ceil(N/16))
auto stride = MakeStride(
    MakeStride(C0, C0 * FRACTAL_FIXED),                         // (16, 256)
    MakeStride(1,  C0 * ceil_align(row, FRACTAL_FIXED)));      // (1,  16*ceil_align(M,16))
// → Layout<..., tuple<NZLayoutPtn, TraitType>>
```

例：`(M=64, N=128)`, C0=16 → `Shape=((16,4), (16,8))`, `Stride=((16,256), (1,1024))`

### ZN (B 矩阵 — NZ 的转置对偶)

```cpp
// MakeZnFrameLayout::Make<TraitType>(row, column)
// row ↔ col 交换，stride 公式反转
auto shape = MakeShape(
    MakeShape(C0,          ceil_div(row, C0)),                 // (16, ceil(M/16))
    MakeShape(FRACTAL_FIXED, ceil_div(col, FRACTAL_FIXED)));   // (16, ceil(N/16))
auto stride = MakeStride(
    MakeStride(1,  C0 * ceil_align(col, FRACTAL_FIXED)),       // (1,  16*ceil_align(N,16))
    MakeStride(C0, C0 * FRACTAL_FIXED));                        // (16, 256)
```

### ND (行优先连续)

```cpp
// MakeNDFrameLayout::Make<TraitType>(row, column)
auto shape  = MakeShape(row, column);
auto stride = MakeStride(column, 1);  // 行优先
// Layout<..., tuple<NDLayoutPtn, TraitType>>
```

### DN (列优先连续)

```cpp
// MakeDNFrameLayout::Make<TraitType>(row, column)
auto shape  = MakeShape(row, column);
auto stride = MakeStride(1, row);  // 列优先
// Layout<..., tuple<DNLayoutPtn, TraitType>>
```

### NDExt / DNExt (带前导 _1)

```cpp
// MakeNDExtFrameLayout: 在 ND 前加 (_1,0) 维度
auto shape  = MakeShape(MakeShape(_1{}, row), MakeShape(_1{}, column));
auto stride = MakeStride(MakeStride(_0{}, column), MakeStride(_0{}, 1));
// 前导维 stride=0 (expanded mode) — 用于 Slice 后保持维度数
```

### NN (FP8 专用，C0=2)

```cpp
// MakeNnFrameLayout: FRACTAL=16, C0=2
auto shape = MakeShape(
    MakeShape(C0, row / C0),                                    // (2, M/2)
    MakeShape(FRACTAL_FIXED, ceil_div(col, FRACTAL_FIXED)));    // (16, ceil(N/16))
auto stride = MakeStride(
    MakeStride(1, C0 * FRACTAL_FIXED),                          // (1, 32)
    MakeStride(C0, row * FRACTAL_FIXED));                       // (2, M*16)
```

### Scale* 家族 (MX 量化 scale 矩阵)

```cpp
// ScaleANDLayoutPtn: 类似 NDExt，C0=2 (仅 fp8_e8m0_t)
// ScaleADNLayoutPtn: 类似 DNExt，C0=2
// ScaleBNDLayoutPtn: C0=2, 带 batch 维度
// ScaleBDNLayoutPtn: 类似 DNExt，支持 batch
```

---

## 5. Trait 系统 (`layout_frame.h:38-59`)

### LayoutTrait

```cpp
template <typename T, typename C0>
struct LayoutTrait {
    using type = T;
    static constexpr auto C0_ELEMENT = C0{};
};
```

### 预定义 Trait

| Trait | type | C0_ELEMENT | 适用 Pattern |
|-------|------|------------|-------------|
| `LayoutTraitDefault<>` | `uint16_t` | 16 | NZ, ZN, ZZ |
| `LayoutTrait<Std::ignore_t, _1>` | `ignore_t` | 1 | ND, DN, NDExt, DNExt |
| `LayoutTrait<fp8_e8m0_t, _2>` | `fp8_e8m0_t` | 2 | NN, Scale* |
| `LayoutTraitDefault<fp4x2_e2m1_t>` | `fp4x2_e2m1_t` | 类型推导 | — |

`C0_ELEMENT` 表示 Fractal 布局中内部块的第一维大小（如 NZ 中 `(C0, ceil_div(N,C0))` 的 C0）。

### TraitConversion (`layout_frame.h:71-93`)

`MakeFrameLayout<P,T>(args...)` 内部的 trait 推导：

```
TraitType = Std::ignore_t  → 查 FormatTraitSet，获取 Pattern 的默认 Trait
TraitType = Int<N>         → LayoutTrait<Std::ignore_t, Int<N>>（仅设 C0）
TraitType = DataType       → LayoutTraitDefault<DataType>（类型推导 C0）
TraitType = LayoutTrait    → 直接使用
```

---

## 6. MakeFrameLayout — 高层入口 (`layout_frame.h:95-108`)

```cpp
// 重载 1: 默认或显式 TraitType
template <typename LayoutPattern, typename TraitType = Std::ignore_t, typename... Args>
__aicore__ inline constexpr decltype(auto) MakeFrameLayout(const Args&... args) {
    using Trait = typename TraitConversion<LayoutPattern, TraitType>::type;
    using LayoutMaker = typename LayoutFormatSet::template Get<LayoutPattern>;
    return LayoutMaker::template Make<Trait>(args...);
}

// 重载 2: 仅指定 C0 整数值
template <typename LayoutPattern, size_t C0Element, typename... Args>
__aicore__ inline constexpr decltype(auto) MakeFrameLayout(const Args&... args) {
    return MakeFrameLayout<LayoutPattern, Std::Int<C0Element>>(args...);
}
```

### 调用链示例

```
MakeFrameLayout<NZLayoutPtn>(64, 128)
  → TraitConversion<NZ,Ptn, Std::ignore_t>
    → FormatTraitSet::Get<NZLayoutPtn> → LayoutTraitDefault<> (uint16_t, C0=16)
  → LayoutFormatSet::Get<NZLayoutPtn> → MakeNzFrameLayout
  → MakeNzFrameLayout::Make<LayoutTraitDefault<>>(64, 128)
    → shape = ((16,4), (16,8))
    → stride = ((16,256), (1,1024))
    → Layout<..., tuple<NZLayoutPtn, LayoutTraitDefault<>>>
```

---

## 7. Fractal Shape (`layout_fractal.h:30-42`)

```cpp
template <typename T, typename U>
__aicore__ inline decltype(auto) MakeFractalShape(T originShape, U innerShape) {
    static_assert(Std::tuple_size_v<T> == Std::tuple_size_v<U>);
    // originShape = (M,N), innerShape = (FRACTAL, C0)
    // → ((FRACTAL, ceil_div(M,FRACTAL)), (C0, ceil_div(N,C0)))
    auto outerShape = Std::make_tuple(
        Std::ceil_division(Std::get<Is>(originShape), Std::get<Is>(innerShape))...);
    return MakeShape(
        MakeShape(Std::get<Is>(innerShape), Std::get<Is>(outerShape))...);
}
```

---

## 8. 高阶 Layout 运算 (`layout_impl.h`)

### MakeCoordLayout (`:52-65`)

从偏移坐标产生子 Layout，保留 Pattern+Trait：
```cpp
auto coordLayout = MakeCoordLayout(coord, layout);
// 新 shape = 原 shape - coord，stride 不变
// Pattern + Trait 从 layout 继承
```

### MakeSliceLayout — 三个重载

| 重载 | 行号 | 功能 |
|------|------|------|
| `MakeSliceLayout(coord, layout, sliceShape)` | 119 | shape 为 tuple 的 slice |
| `MakeSliceLayout(coord, layout, dstLayout)` | 149 | shape 从 dstLayout 取 |
| 内部: `MakeFourDimSliceLayout` | 85 | 4D→2D 降维 slice |
| 内部: `MakeFiveDimSliceLayout` | 100 | 5D→3D 降维 slice |

所有 Slice 操作都保留原 Layout 的 Pattern+Trait。

### SqueezeLayout — 两个重载

```cpp
// 模式 1: 按索引消除 size=1 的维度
template <size_t... SqueezeDims, typename LayoutType>
auto SqueezeLayout(const LayoutType& layout);

// 模式 2: 按 pattern 递归消除 _1 标记的维度
template <typename Pattern, typename LayoutType>
auto SqueezeLayout(const LayoutType& layout, const Pattern& pattern);
```

### RemoveBatchDim (`:162-172`)

```cpp
template <typename LayoutType>
auto RemoveBatchDim(const LayoutType& layout) {
    // 从 3D/5D Layout 去掉 batch 维度 (Get<0>)
    return MakePatternLayout<P,T>(Get<1>(layout.Shape()), Get<1>(layout.Stride()));
}
```

---

## 9. 查询/探测函数 (`layout_method.h`)

| 函数 | 用途 |
|------|------|
| `GetShape<I...>(layout)` | free fn: 同 `layout.Shape<I...>()` |
| `GetStride<I...>(layout)` | free fn: 同 `layout.Stride<I...>()` |
| `Rank(layout)` | 维数 |
| `Size(layout)` | 元素总数 |
| `Capacity(layout)` | 含对齐填充的容量 |
| `Cosize(layout)` | 补集大小 = (shape-1)*abs(stride)+1 |
| `Select<I...>(layout)` | 选取维度 → 新 Layout |
| `Get<I...>(layout)` | 提取单个维度 → 新 Layout |

---

## 10. 与 CUTLASS 的关键差异

| 维度 | CUTLASS | AscendC |
|------|---------|---------|
| Layout 模板参数 | 2 (`<Shape,Stride>`) | 3 (`<Shape,Stride,Info>`) |
| 默认 stride | 列优先 (LayoutLeft) | **行优先** (ND) |
| 显式内存序 | `LayoutLeft` / `LayoutRight` 标签 | `NDLayoutPtn` (行优先) / `DNLayoutPtn` (列优先) |
| Fractal 布局 | 无原生概念（通过 Swizzle 间接） | 原生 12 种 Pattern + 自动 stride 公式 |
| C0 对齐 | 无 | `LayoutTrait::C0_ELEMENT` |
| Layout 拼接 | `make_layout(l0, l1)` | 无直接对应 |
| 布局作为路由标签 | 无（Layout 是纯代数对象） | LayoutPattern 是 Copy/Mmad 的分派标签 |
