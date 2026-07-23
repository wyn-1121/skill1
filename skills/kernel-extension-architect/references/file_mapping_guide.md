# `impl/tensor_api/` → CUTLASS 源码对照学习指南

> **目标**: 打开 `impl/tensor_api` 的任何一个源文件，本文直接告诉你应该阅读 CUTLASS 的哪些文件、哪些行来学习对应的设计。
> **格式**: `AscendC 文件` → `CUTLASS 文件:行号` (学习重点)

---

## 1. `impl/tensor_api/tensor/`

### `layout_definition.h` — Layout 核心定义

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| Layout 结构体设计 | `include/cute/layout.hpp` | 98-180 | `Layout<Shape, Stride>` 2 参数 vs AscendC 3 参数 |
| Shape / Stride tuple 定义 | `include/cute/layout.hpp` | 48-53 | `using Shape = cute::tuple<...>` |
| operator()(coord) → 索引 | `include/cute/layout.hpp` | 600-620 | `Crd2Idx` 对应 |
| Layout 拼接 (make_layout 多参) | `include/cute/layout.hpp` | 376-409 | AscendC 缺此功能 |

### `layout_method.h` — Layout 构造工厂

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| make_layout(shape) 默认 stride | `include/cute/layout.hpp` | 342-349 | 默认列优先 — AscendC 默认**行优先**，相反 |
| make_layout(shape, LayoutLeft) | `include/cute/layout.hpp` | 355-361 | AscendC DNLayoutPtn 等价 |
| make_layout(shape, LayoutRight) | `include/cute/layout.hpp` | 363-369 | AscendC NDLayoutPtn 等价 |
| compact_major / compact_col_major | `include/cute/stride.hpp` | 291-350 | AscendC ComputeFlatStride 的对比参照 |

### `layout_pattern.h` — LayoutPattern + FrameLayout

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| (无直接对应) | — | — | LayoutPattern 是 AscendC 独有概念 |
| Fractal 布局的设计理由 | `include/cute/layout.hpp` | 787-840 | Swizzle 对比 Fractal |
| LayoutLeft::Apply / LayoutRight::Apply | `include/cute/stride.hpp` | 367-388 | 与 MakeFrameLayout<ND/DN> 对比 |

### `layout_impl.h` — 高阶 Layout 运算

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| composition (Layout 复合) | `include/cute/layout.hpp` | 1136-1190 | **AscendC 缺失，值得加入** |
| coalesce (合并可合并 mode) | `include/cute/layout.hpp` | 868-920 | |
| filter (移除 stride-0/size-1) | `include/cute/layout.hpp` | 937-980 | 部分对应 AscendC Squeeze |
| flatten / unflatten | `include/cute/layout.hpp` | 532-580 | |
| complement (补 Layout) | `include/cute/layout.hpp` | 1241-1300 | 分块场景有用 |
| right_inverse / left_inverse | `include/cute/layout.hpp` | 1265-1350 | |
| max_common_layout / vector | `include/cute/layout.hpp` | 1384-1440 | copy 优化用 |
| domain_offset | `include/cute/layout.hpp` | 719-740 | AscendC Crd2Idx 已覆盖 |

### `tensor_impl.h` — BaseTensor / GlobalTensor / LocalTensor

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| Tensor 结构体设计 | `include/cute/tensor_impl.hpp` | 136-200 | Engine+Layout 正交分离 |
| ArrayEngine (owning) | `include/cute/engine.hpp` | 50-100 | AscendC 的 `__ca__` / `__ubuf__` 声明 |
| ViewEngine (non-owning) | `include/cute/engine.hpp` | 120-170 | AscendC 的 `MakeMemPtr(ptr)` |
| make_tensor(ptr, layout) | `include/cute/tensor.hpp` | 70-100 | AscendC `MakeTensor` 对应 |
| operator()(coord) 切片 | `include/cute/tensor_impl.hpp` | 190-220 | AscendC `Slice` 对比 |

---

## 2. `impl/tensor_api/atom/`

### `copy_atom_impl.h` — CopyAtom 核心

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| Copy_Atom 设计 | `include/cute/atom/copy_atom.hpp` | 51-176 | **与 AscendC CopyAtom 的接口差异** |
| Copy_Traits 概念定义 | `include/cute/atom/copy_traits.hpp` | 40-48 | ThrID/SrcLayout/DstLayout/RefLayout |
| copy_unpack 内部实现 | `include/cute/atom/copy_traits.hpp` | 108-149 | CopyAtom::Call 的底层分派 |
| SM80 cp.async 特化 | `include/cute/atom/copy_traits_sm80.hpp` | 42-165 | AscendC CopyGM2UB 对比 |
| SM90 TMA 特化 | `include/cute/atom/copy_traits_sm90_tma.hpp` | 98-665 | AscendC CopyGM2L1 对比 |

### `copy_traits_impl.h` — CopyTraits 模板

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| 4 参数特化 vs 2 参数链 | `include/cute/atom/copy_traits.hpp` | 59-78 | 对比 `CopyOp/CopyOpWith` 模式 |

### `mmad_atom_impl.h` — MmadAtom 核心

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| MMA_Atom 设计 | `include/cute/atom/mma_atom.hpp` | 48-196 | **与 AscendC MmadAtom 的接口差异** |
| MMA_Traits 概念定义 | `include/cute/atom/mma_traits.hpp` | 41-61 | ValTypeD/A/B/C, Shape_MNK, ThrID, ALayout/BLayout/CLayout |
| call() 实现 | `include/cute/atom/mma_atom.hpp` | 88-118 | AscendC Mmad::Call 对比 |
| make_fragment_C/A/B | `include/cute/atom/mma_atom.hpp` | 129-195 | **AscendC 缺失，建议借鉴** |
| SM80 MMA 特化 | `include/cute/atom/mma_traits_sm80.hpp` | 63-688 | 65 条指令的 ALayout/BLayout/CLayout 模式 |
| SM90 GMMA 特化 | `include/cute/atom/mma_traits_sm90.hpp` | 47-143 | wgmma 指令概念 |

### `mmad_traits_impl.h` — MmadTraits 模板

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| MMA_Traits 参数化 | `include/cute/atom/mma_traits.hpp` | 63-91 | `UniversalFMA` 作为 fallback |

---

## 3. CUTLASS 的三层不在 `impl/tensor_api/atom/` 中，需新增

| AscendC 缺失概念 | CUTLASS 学习文件 | 关键行号 | 建议新增文件 |
|-----------------|-----------------|---------|------------|
| TiledCopy | `include/cute/atom/copy_atom.hpp` | 185-354 | `impl/tensor_api/atom/tiled_copy_atom.h` |
| ThrCopy | `include/cute/atom/copy_atom.hpp` | 357-401 | 同上 |
| TiledMMA | `include/cute/atom/mma_atom.hpp` | 208-456 | `impl/tensor_api/atom/tiled_mmad_atom.h` |
| ThrMMA | `include/cute/atom/mma_atom.hpp` | 460-519 | 同上 |
| make_tiled_copy_A/B/C | CUTLASS gemm collective | — | `impl/tensor_api/algorithm/make_tiled.h` |

---

## 4. `impl/tensor_api/arch/cube/` — 硬件指令层

### `gm_to_l1/` — CopyGM2L1

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| GM→L1 = GMEM→SMEM | `include/cute/arch/copy_sm90_tma.hpp` | — | TMA instruction structs |
| Routing 路由表设计 | CUTLASS 无 (Layout 代数替代) | — | 对比 `CopyGM2L1Routing` TupleMap 设计 |

### `l1_to_l0a/` / `l1_to_l0b/` — CopyL12L0A/B

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| SMEM→RF (LDSM) | `include/cute/arch/copy_sm80.hpp` | — | cp.async.bulk 或 LDSM 指令 |
| CopyMode NORMAL/TRANS | CUTLASS 无 (Layout 代数替代) | — | |

### `mmad/` — MmadOperation

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| MMA 指令封装 | `include/cute/arch/mma_sm80.hpp` | 59-2241 | 65 条 mma.sync 指令 |
| MMA 指令封装 (SM90) | `include/cute/arch/mma_sm90.hpp` | 52-335 | wgmma 指令 |

### `l0c_to_gm/` / `l0c_to_ub/` — CopyL0C2GM/UB

| 学习目标 | CUTLASS 文件 | 行号 | 重点 |
|---------|-------------|------|------|
| RF→SMEM (STSM) | `include/cute/arch/copy_sm80.hpp` | — | 6 种 STSM 变体 |
| SMEM→GMEM (TMA Store) | `include/cute/arch/copy_sm90_tma.hpp` | 359-542 | TMA Store + Reduction |

---

## 5. CUTLASS 额外参考 — AscendC 无对应但值得学习

| CUTLASS 文件 | 内容 | 可用于 AscendC 的什么 |
|-------------|------|---------------------|
| `include/cutlass/pipeline/sm90_pipeline.hpp` | PipelineTmaAsync 完整抽象 | `impl/tensor_api/algorithm/pipeline.h` |
| `include/cutlass/epilogue/thread/linear_combination.h` | LinearCombination | `impl/tensor_api/algorithm/epilogue.h` |
| `include/cutlass/epilogue/fusion/` | Visitor 模式 Fusion | `impl/tensor_api/algorithm/epilogue.h` |
| `include/cutlass/gemm/collective/` | Collective 架构 | `impl/tensor_api/algorithm/gemm.h` |
| `include/cutlass/gemm/kernel/` | GemmUniversal kernel | GEMM kernel 自动生成 |

---

## 快速查阅: 按需求索引

| 你想写什么 | 先看 CUTLASS | 再看本文件的 § |
|-----------|------------|-------------|
| 新的 Copy 操作 | `copy_atom.hpp:51-176` + `copy_traits_sm90_tma.hpp` | §2 copy_atom_impl.h + §3 TiledCopy |
| 新的 MMA 操作 | `mma_atom.hpp:48-196` + `mma_traits_sm80.hpp` | §2 mmad_atom_impl.h + §3 TiledMMA |
| 自动匹配 Copy↔MMA | CUTLASS gemm `make_tiled_copy_A` | §3 缺失需新增 |
| Layout 操作扩展 | `layout.hpp:868-1440` (coalesce/complement/composition) | §1 layout_impl.h |
| Pipeline 管理 | `sm90_pipeline.hpp:270-642` | §5 Pipeline |
| Epilogue 后处理 | `epilogue/fusion/sm90_visitor_*.hpp` | §5 Epilogue |
| 完整的 GEMM kernel | `collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` | §5 GemmKernel |
