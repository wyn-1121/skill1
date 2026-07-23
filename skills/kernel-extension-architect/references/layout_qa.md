# CUTLASS `make_layout` vs AscendC `MakeLayout` 精确差异分析

> **目标**: 精确指出 CUTLASS `make_layout` 和 AscendC `MakeLayout` 在接口设计、模板参数、默认语义、操作集合上的所有差异。
> **使用方式**: 写 `impl/tensor_api` 的 Layout 接口时参考。

---

## 1. 核心类型定义

### CUTLASS

**文件**: `include/cute/layout.hpp:98`

```cpp
template <class Shape, class Stride = LayoutLeft::Apply<Shape>>
struct Layout;
```

### AscendC

**文件**: `impl/tensor_api/tensor/layout_definition.h:49`

```cpp
template <typename T, typename U, typename Info = Std::ignore_t>
struct Layout : Std::tuple<T, U>;
```

### 差异

| 维度 | CUTLASS | AscendC |
|------|---------|---------|
| 模板参数数量 | 2：`<Shape, Stride>` | 3：`<T, U, Info>` |
| Stride 默认值 | `LayoutLeft::Apply<Shape>` — 列优先紧凑 | 无 Stride 默认（由 `MakeLayout` 工厂推导） |
| Info 参数 | 无 | `tuple<LayoutPattern, TraitType>` 或 `Std::ignore_t` |
| 语义 | 纯代数对象，Layout 不知道自己是 ND/NZ | Info 携带 Pattern+Trait tag，用于 Copy/Mmad 路由分派 |
| 存储方式 | `private cute::tuple<Shape, Stride>` (EBO 优化) | `private Std::tuple<T, U>` |

---

## 2. 构造函数重载对比

### CUTLASS — 7 个重载

**文件**: `include/cute/layout.hpp:332-409`

| # | 行号 | 签名 | 行为 |
|---|------|------|------|
| 1 | **332** | `make_layout(shape, stride)` | 直接构造 `Layout<Shape, Stride>` |
| 2 | **342** | `make_layout(shape)` | **默认列优先**：`compact_major<LayoutLeft>(shape)` → stride=(1, M, M×N, ...) |
| 3 | **355** | `make_layout(shape, LayoutLeft)` | 同 #2，显式列优先 |
| 4 | **363** | `make_layout(shape, LayoutRight)` | **行优先**：`compact_major<LayoutRight>(shape)` → stride=(N×K, K, 1) |
| 5 | **376** | `make_layout(layout)` | 单 Layout 重包装（no-op） |
| 6 | **386** | `make_layout(l0, l1)` | 两个 Layout **拼接**：shape 串联 + stride 串联 |
| 7 | **398** | `make_layout(l0, l1, ...)` | 多个 Layout **拼接**（变参） |

### AscendC — 2 个重载

**文件**: `impl/tensor_api/tensor/layout_method.h:58-159`

| # | 行号 | 签名 | 行为 |
|---|------|------|------|
| 1 | **58** | `MakeLayout(shape, stride)` | 直接构造 `Layout<T, U, Std::ignore_t>` |
| 2 | **149** | `MakeLayout(shape)` | **默认行优先**：`ComputeFlatStride(shape)` → stride=(N, 1) 或 `ComputeStride(shape)` (嵌套) |

### 额外工厂（CUTLASS 无对应）

| 函数 | 文件:行 | 行为 |
|------|---------|------|
| `MakePatternLayout<P,T>(shape, stride)` | `layout_pattern.h:43` | 构造带 Pattern+Trait 的 Layout |
| `MakeFrameLayout<P,T>(rows, cols)` | `layout_frame.h:95` | 自动计算 fractal shape+stride + 内置 Pattern+Trait |

---

## 3. 默认 stride 语义 — **相反**

```cpp
// CUTLASS: make_layout(shape) → 列优先 -> stride[0] = 1
make_layout(make_shape(3, 4));
// Shape  = (3, 4)
// Stride = (1, 3)   — 第 0 维 stride=1，第 1 维 stride=3
// compute: compact_major<LayoutLeft> → stride[i-1] * shape[i-1]

// AscendC: MakeLayout(shape) → 行优先 -> stride[N-1] = 1
MakeLayout(MakeShape(3, 4));
// Shape  = (3, 4)
// Stride = (4, 1)   — 第 1 维 stride=1，第 0 维 stride=4
// compute: ComputeFlatStride → stride[i] = stride[i+1] * shape[i+1]
```

**验证公式**:
```
CUTLASS 默认: stride[0] = 1, stride[i] = stride[i-1] × shape[i-1]    (左端连续)
AscendC 默认: stride[N-1] = 1, stride[i] = stride[i+1] × shape[i+1]  (右端连续)
```

### 嵌套 shape 的 stride 推导

**CUTLASS**: 无内置嵌套 shape 概念（通过 `composition` 表达分块）。

**AscendC** (`layout_method.h:102-118`): 当 shape 是嵌套 tuple 时（如 `((row0, row1), (col0, col1))`），用 fractal 公式计算 stride：
```
stride[0][0] = 1
stride[0][i] = shape[0][i-1] × shape[1][i-1] × stride[0][i-1]
stride[1][i] = shape[0][i] × stride[0][i]
```

---

## 4. LayoutPattern 与 LayoutLeft/LayoutRight 的关系

| CUTLASS 概念 | AscendC 等价 |
|-------------|-------------|
| `LayoutRight` (`stride.hpp:385`) — 行优先 tag | `NDLayoutPtn` — 通过 `MakeFrameLayout<NDLayoutPtn>(M,N)` |
| `LayoutLeft` (`stride.hpp:367`) — 列优先 tag | `DNLayoutPtn` — 通过 `MakeFrameLayout<DNLayoutPtn>(M,N)` |
| `GenRowMajor` (`stride.hpp:281`) — LayoutRight 别名 | 同上 NDLayoutPtn |
| `GenColMajor` (`stride.hpp:278`) — LayoutLeft 别名 | 同上 DNLayoutPtn |
| (无) | `NZLayoutPtn` — Fractal NZ，A 矩阵 / C 输出格式 |
| (无) | `ZNLayoutPtn` — Fractal ZN，B 矩阵格式 |
| (无) | `ZZLayoutPtn`, `NNLayoutPtn`, 等 8 种 | CUTLASS 没有 Fractal 格式概念 |

**关键差异**: CUTLASS 用 LayoutLeft/LayoutRight tag 仅控制默认 stride 计算，Layout 构造完成后 tag 不保存在类型里。AscendC 的 LayoutPattern 是 Layout **类型的一部分**（通过 Info 参数），在编译期为 CopyAtom/MmadAtom 提供路由分派。

---

## 5. CUTLASS 有而 AscendC 没有的 Layout 操作

这些操作使 CUTLASS 的 Layout 成为一个**完整的代数闭包系统**：

| 操作 | 文件:行 | 语义 | 可用于 AscendC? |
|------|---------|------|----------------|
| `composition(a, b)` | `layout.hpp:1136` | `a(b(x))` — Layout 嵌套复合 | ✅ 可加 `MakeComposedLayout` |
| `coalesce(layout)` | `layout.hpp:868` | 合并连续 stride 的 mode | ✅ 可加 `CoalesceLayout` |
| `filter(layout)` | `layout.hpp:937` | 移除 stride=0 和 size=1 的 mode | ⚠️ 部分由 Squeeze 覆盖 |
| `flatten(layout)` | `layout.hpp:532` | 展平嵌套层次 | ✅ 可加 `FlattenLayout` |
| `unflatten(layout, dims)` | `layout.hpp:544` | 从展平形式恢复 | ✅ |
| `complement(layout)` | `layout.hpp:1241` | 找出 Tile 之间的"空隙" | ✅ 分块场景 |
| `right_inverse(layout)` | `layout.hpp:1265` | 右逆 Layout（坐标反算） | ✅ |
| `left_inverse(layout)` | `layout.hpp:1325` | 左逆 Layout | ✅ |
| `max_common_layout(a,b)` | `layout.hpp:1384` | 最大公共连续区域 | ✅ copy 优化 |
| `max_common_vector(a,b)` | `layout.hpp:1414` | 最大公共向量化区域 | ✅ 向量化搬运 |
| `domain_offset(coord, layout)` | `layout.hpp:719` | 坐标→指针偏移 | ✅ AscendC 已有 `Crd2Idx` |

---

## 6. AscendC 有而 CUTLASS 没有的 Layout 概念

| 概念 | 文件 | 说明 |
|------|------|------|
| `LayoutPattern` 12 种标签 | `layout_pattern.h:30-41` | ND, DN, NZ, ZN, ZZ, NN, NDExt, DNExt, ScaleAND, ScaleADN, ScaleBND, ScaleBDN |
| `MakeFrameLayout<P,T>(m,n)` | `layout_frame.h:95` | 自动计算 fractal shape+stride + 内置 Pattern |
| `LayoutTrait` | `layout_frame.h:38-42` | 携带 `C0_ELEMENT` 对齐信息 |
| `MakeFractalShape` | `layout_fractal.h:38` | `(M,N)` → `((F,ceil(M/F)),(C0,ceil(N/C0)))` |
| `Capacity(layout)` | `layout_definition.h:62` | 含对齐填充的容量（CUTLASS 无） |
| `SqueezeLayout` | `layout_impl.h:236/295` | 按索引或 pattern 标记消除维度 |

---

## 7. 查询/探测操作对照

| 操作 | CUTLASS | AscendC | 差异 |
|------|---------|---------|------|
| 获取 Shape | `layout.shape<Is...>()` (成员方法) | `layout.Shape<Is...>()` (成员方法) / `GetShape<Is...>(layout)` (自由函数) | AscendC 多一种 free fn |
| 获取 Stride | `layout.stride<Is...>()` | `layout.Stride<Is...>()` / `GetStride<Is...>(layout)` | 同上 |
| 维数 | `Layout::rank` (static 成员常量) | `Layout::rank` (static) / `Rank(layout)` (free fn) | 同上 |
| 深度 | `depth(shape)` (free fn) | `Layout::depth` = `NestingDepthV<T>` | 不同命名 |
| 元素数 | `size(shape)` (free fn) | `Size(layout)` (free fn) | 命名不同 |
| 补集大小 | `cosize(layout)` | `Cosize(layout)` | 一致 |
| 子维度选择 | `select<Is...>(layout)` | `Select<I...>(layout)` | 一致 |
| 单维提取 | `get<I>(tuple)` | `Get<I...>(layout)` | 命名不同 |
| 含对齐容量 | **无** | `Capacity(layout)` | AscendC 独有 |
| 坐标→索引 | `crd2idx(coord, shape, stride)` | `Crd2Idx(coord, shape, stride)` | 一致 |

---

## 8. Layout 拼接 — CUTLASS 核心优势

CUTLASS 的 Layout 拼接 (`make_layout(l0, l1, ...)`) 是最常用的操作之一：

```cpp
// CUTLASS: 将两个 Layout 拼接成更高维 Layout
auto layout_KMN = make_layout(make_layout(make_shape(K), make_stride(Int<1>{})),
                              make_layout(make_shape(M,N), make_stride(N, Int<1>{})));
// 结果: ((K), (M,N)):((1), (N,1))
```

**AscendC 无直接对应**。用户必须手动：
```cpp
auto shape  = MakeShape(kShape, mnShape);
auto stride = MakeStride(kStride, mnStride);
auto layout = MakeLayout(shape, stride);
```

---

## 9. 接口编写建议

| # | 建议 | 说明 |
|---|------|------|
| 1 | 不改变 `MakeLayout(shape)` 默认行优先 | 这是 AscendC/CANN 生态的一致性要求 |
| 2 | 增加 `MakeLayout(shape, DNLayoutPtn{})` 显式列优先重载 | 对标 CUTLASS `make_layout(shape, LayoutLeft)` |
| 3 | 增加 `MakeLayout(l0, l1, ...)` Layout 拼接 | 对标 CUTLASS 重载 6/7，常用操作 |
| 4 | 补 `MakeComposedLayout` / `CoalesceLayout` / `FlattenLayout` | 对标 CUTLASS Layout 代数体系 |
| 5 | AscendC 保留 `MakeFrameLayout<P,T>()` 作为高层 Fractal 入口 | 这是 AscendC 的优势，CUTLASS 没有 |
| 6 | 不照抄 CUTLASS 的 `LayoutLeft`/`LayoutRight` tag | AscendC 已有 ND/DN LayoutPattern 体系 |
