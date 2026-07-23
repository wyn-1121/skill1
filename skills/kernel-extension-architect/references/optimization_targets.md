# Optimization Targets

## Overview

优化目标清单定义了所有需要补齐的 CUTLASS 概念，按优先级 (P0/P1/P2) 分类。

---

## P0 优先级（必须完成）

### 1. TiledCopy 抽象

**CUTLASS 参照**: `include/cute/atom/copy_atom.hpp:188`

**当前状态**: AscendC 无对应

**用户代码简化**:
```
优化前: 手动管理线程分块，约 20 行
优化后: 自动分块，约 5 行
```

**预估性能提升**: 20-30%

**实现文件**:
- `impl/tensor_api/atom/tiled_copy_impl.h`

---

### 2. TiledMmad 抽象

**CUTLASS 参照**: `include/cute/atom/mma_atom.hpp`

**当前状态**: AscendC 无对应

**用户代码简化**:
```
优化前: 手动管理 Fragment，约 15 行
优化后: 自动 Fragment 管理，约 5 行
```

**预估性能提升**: 20-30%

**实现文件**:
- `impl/tensor_api/atom/tiled_mmad_impl.h`

---

### 3. K 累加自动管理

**CUTLASS 参照**: `gemm()` 算法

**当前状态**: AscendC 需要手动管理 K 循环 + cmatrixInitVal

**用户代码简化**:
```
优化前: 手动管理 K 累加逻辑，约 20 行
优化后: 自动管理 K 累加，约 3 行
```

**预估性能提升**: 15-25%

**实现文件**:
- `impl/tensor_api/algorithm/gemm_runner.h`

---

### 4. make_tiled_copy_A/B/C 工厂函数

**CUTLASS 参照**: `include/cute/atom/copy_atom.hpp`

**当前状态**: AscendC 无对应

**用户代码简化**:
```
优化前: 手动匹配 TiledCopy 参数，约 10 行
优化后: 自动从 TiledMMA 推导，约 1 行
```

**预估性能提升**: 10-20%

**实现文件**:
- `impl/tensor_api/atom/tiled_copy.h`（扩充）

---

## P1 优先级（重要）

### 5. Pipeline 抽象

**CUTLASS 参照**: `include/cutlass/pipeline/sm90_pipeline.hpp`

**当前状态**: AscendC 只有 PipeBarrier 原语

**用户代码简化**:
```
优化前: 手动管理 Pipeline 同步，约 15 行
优化后: 使用高等级 Pipeline API，约 5 行
```

**预估性能提升**: 15-25%

**实现文件**:
- `impl/tensor_api/algorithm/pipeline.h`

---

### 6. Epilogue Builder

**CUTLASS 参照**: `include/cutlass/epilogue/fusion/`

**当前状态**: AscendC 无 Epilogue 抽象

**用户代码简化**:
```
优化前: 手动实现 Epilogue，约 20 行
优化后: 使用 Epilogue Builder，约 5 行
```

**预估性能提升**: 10-20%

**实现文件**:
- `impl/tensor_api/algorithm/epilogue.h`

---

### 7. GemmKernel Builder

**CUTLASS 参照**: `include/cutlass/gemm/collective/collective_builder_decl.hpp`

**当前状态**: AscendC 无对应

**用户代码简化**:
```
优化前: 手动实现完整 GEMM Kernel，约 100 行
优化后: 使用 GemmKernel Builder，约 10 行
```

**预估性能提升**: 20-30%

**实现文件**:
- `impl/tensor_api/algorithm/gemm_kernel_builder.h`

---

## P2 优先级（可选）

### 8. Layout 代数扩展

**CUTLASS 参照**: `include/cute/layout.hpp`

**当前状态**: AscendC 部分缺失

**需要补充的操作**:
- `composition(a, b)` — Layout 复合
- `coalesce(layout)` — 合并 mode
- `filter(layout)` — 过滤 mode
- `flatten/unflatten` — 展平/恢复
- `complement(layout)` — 补 Layout
- `right_inverse/left_inverse` — 逆变换

**预估性能提升**: 5-10%

---

### 9. Swizzle 支持

**CUTLASS 参照**: `Swizzle<B,M,S>` + `SwizzleLayout`

**当前状态**: AscendC 无对应

**实现方案**: 提供 Bank Conflict 避免的 Swizzle 模式

**预估性能提升**: 5-10%

---

## 实施路线图

### 路线 1: 快速见效（推荐）

```
阶段 1 (2 周):
  1. TiledCopy 抽象
  2. K 累加自动管理
  → 预估提升: 30-40%

阶段 2 (2 周):
  3. TiledMmad 抽象
  4. make_tiled_copy_A/B/C 工厂
  → 预估提升: 40-60%
```

### 路线 2: 全面优化

```
阶段 1 (2 周):
  P0 全部（4 项）

阶段 2 (2 周):
  P1 全部（3 项）

阶段 3 (2 周):
  P2 全部（2 项）

→ 预估提升: 70-90%
```
