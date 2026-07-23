# CUTLASS 模板参数 → AscendC 精确映射表

> **目标**: 逐个 CUTLASS 模板参数，给出 AscendC 中的精确对应（或明确指出无法映射）。
> **使用方式**: 写接口时遇到"这个参数在 AscendC 里怎么表达"，查此表。

---

## 1. Layout 系统

### Layout `<Shape, Stride>`

| CUTLASS 参数 | 行号 | 含义 | AscendC 等价 | 映射方式 |
|-------------|------|------|-------------|---------|
| `Shape` | `layout.hpp:98` | 维度 tuple | `T` (第 1 参数) | 直接映射 |
| `Stride` | `layout.hpp:98` | 步长 tuple | `U` (第 2 参数) | 直接映射 |
| (无) | — | — | `Info` (第 3 参数) | CUTLASS 无此概念，AscendC 独有 |
| `LayoutLeft` | `stride.hpp:367` | 默认列优先 stride 标签 | `DNLayoutPtn` | 通过 `MakeFrameLayout<DNLayoutPtn>()` |
| `LayoutRight` | `stride.hpp:385` | 行优先 stride 标签 | `NDLayoutPtn` | 通过 `MakeFrameLayout<NDLayoutPtn>()` |
| `GenColMajor` | `stride.hpp:278` | `LayoutLeft` 别名 | 同上 | |
| `GenRowMajor` | `stride.hpp:281` | `LayoutRight` 别名 | 同上 | |

### 默认 Stride 语义

| CUTLASS | AscendC | 差异 |
|---------|---------|------|
| `make_layout(shape)` → 列优先 (`LayoutLeft`) | `MakeLayout(shape)` → **行优先** | **相反！** |
| stride 由 `compact_major<LayoutLeft>(shape)` 推导 | stride 由 `ComputeFlatStride(shape)` 推导 | |

---

## 2. Tensor 系统

### Tensor `<Engine, Layout>`

| CUTLASS 参数 | 行号 | 含义 | AscendC 等价 | 映射方式 |
|-------------|------|------|-------------|---------|
| `Engine` | `tensor_impl.hpp:136` | 存储后端 (ArrayEngine/ViewEngine) | `EngineType` (在 BaseTensor 中) | 类型不同但职责相同 |
| `Layout` | `tensor_impl.hpp:136` | 张量布局 | `LayoutType` | 直接映射 |
| (无) | — | — | `GlobalTensor` / `LocalTensor` | CUTLASS 不区分，AscendC 显式区分 |
| `ArrayEngine<T,N>` | — | owning 存储（N 个 T） | `__ca__ T buf[N]` + `MakeMemPtr` | 声明方式不同 |
| `ViewEngine<Iterator>` | — | non-owning 视图 | `MakeMemPtr(ptr)` | 映射为 `HardwareMemPtr` |

### CUTLASS 独有的 Tensor 操作 (AscendC 没有的)

| 操作 | 文件:行 | 语义 | 建议加入 AscendC? |
|------|---------|------|-----------------|
| `make_fragment_like<T>(tensor)` | `tensor.hpp` | 从已有 tensor 推导 fragment 类型 | ✅ 建议 `MakeFragmentLike` |
| `make_counting_tensor(layout)` | `tensor.hpp` | 迭代器模式 tensor | 低优先级 |
| `recast_ptr<T>(ptr)` | `pointer.hpp` | 指针类型转换 | — 用 `MakeMemPtr` 替代 |
| `make_identity_tensor(layout)` | `tensor.hpp` | identity tensor | 低优先级 |

### AscendC 独有的 Tensor 操作 (CUTLASS 没有的)

| 操作 | 文件 | 语义 |
|------|------|------|
| `SetL2CacheHint(cacheMode)` | `GlobalTensor` | L2 缓存策略 |
| `GetMemLocation` | — | 从 Tensor 恢复 Location 类型 |
| `Slice(coord, info)` | `tensor_impl.h` | 函数式切片 |

---

## 3. Copy 系统

### Copy_Traits 模板参数

| CUTLASS 参数 | 行号 | 语义 | AscendC 等价 |
|-------------|------|------|-------------|
| `CopyOperation` | `copy_traits.hpp:59` | 指令类型 (SM80_CP_ASYNC_*, SM90_TMA_*) | `CopyOperation` (CopyGM2L1, CopyL12L0A, etc.) |
| `ThrID` | `copy_traits.hpp:42` | 线程 ID 分布 Layout | **无** — AscendC 不暴露线程映射 |
| `SrcLayout` | `copy_traits.hpp:43` | (tid,vid)→bit 源布局 | **无** |
| `DstLayout` | `copy_traits.hpp:44` | (tid,vid)→bit 目标布局 | **无** |
| `RefLayout` | `copy_traits.hpp:45` | 参考布局 | **无** |

### Copy_Atom 成员（CUTLASS 有，AscendC 无）

| CUTLASS 成员 | 行号 | 语义 | 可加入 AscendC? |
|-------------|------|------|----------------|
| `ValLayoutSrc` | `copy_atom.hpp:65` | value-level (tid,vid)→坐标 | ✅ TiledCopy 层 |
| `ValLayoutDst` | `copy_atom.hpp:66` | 同上 | ✅ TiledCopy 层 |
| `NumValSrc` | `copy_atom.hpp:73` | 单次 copy 的值数 | ✅ TiledCopy 层 |
| `NumValDst` | `copy_atom.hpp:74` | 同上 | ✅ TiledCopy 层 |

### TiledCopy 模板参数

| CUTLASS 参数 | 行号 | 语义 | AscendC 等价 |
|-------------|------|------|-------------|
| `Copy_Atom` | `copy_atom.hpp:185` | 要分块的 Atom | `CopyAtomType` |
| `LayoutCopy_TV` | `copy_atom.hpp:186` | Atom 的 (tid,vid) 映射 | **无** — 需新增 |
| `ShapeTiler_MN` | `copy_atom.hpp:187` | MN 分块形状 | **无** — 需新增 |
| `Tiler_MN` | `copy_atom.hpp:200` | 同 ShapeTiler_MN | |
| `AtomNumThr` | `copy_atom.hpp:196` | Atom 线程数 | |
| `AtomNumVal` | `copy_atom.hpp:197` | Atom 值数 | |
| `TiledLayout_TV` | `copy_atom.hpp:201` | 组合后的 (Thr,Val)→坐标 | |
| `TiledNumThr` | `copy_atom.hpp:202` | 总分块线程数 | |
| `TiledNumVal` | `copy_atom.hpp:203` | 每线程值数 | |

### TiledCopy 方法（AscendC 全缺）

| CUTLASS 方法 | 行号 | 建议新增 |
|-------------|------|---------|
| `tidfrg_S(STensor)` | `copy_atom.hpp:218` | `TiledCopyAtom::TidFrgSrc` |
| `tidfrg_D(DTensor)` | `copy_atom.hpp:239` | `TiledCopyAtom::TidFrgDst` |
| `retile(Tensor)` | `copy_atom.hpp:284` | `TiledCopyAtom::Retile` |
| `get_slice(ThrIdx)` | `copy_atom.hpp:338` | `TiledCopyAtom::GetSlice` |

### ThrCopy 方法（AscendC 全缺）

| CUTLASS 方法 | 行号 | 建议新增 |
|-------------|------|---------|
| `partition_S(STensor)` | `copy_atom.hpp:365` | `ThrCopyAtom::PartitionSrc` |
| `partition_D(DTensor)` | `copy_atom.hpp:375` | `ThrCopyAtom::PartitionDst` |
| `retile_S/D(Tensor)` | `copy_atom.hpp:385/394` | `ThrCopyAtom::RetileSrc/Dst` |

---

## 4. MMA 系统

### MMA_Traits 模板参数

| CUTLASS 参数 | 行号 | 语义 | AscendC 等价 |
|-------------|------|------|-------------|
| `ValTypeD/A/B/C` | `mma_traits.hpp:46-49` | 操作数类型 | `float`, `half`, `int8_t` 等 — 直接对应 |
| `FrgTypeA/B/C` | `mma_traits.hpp:51-53` | 寄存器类型 (可能与 ValType 不同) | AscendC 不暴露 fragment 概念 |
| `Shape_MNK` | `mma_traits.hpp:56` | 指令形状 `Shape<_M,_N,_K>` | `MmadParams{m,n,k}` — **运行时 vs 编译期** |
| `ThrID` | `mma_traits.hpp:57` | 线程分布 Layout | **无** — AscendC 不暴露 |
| `ALayout/BLayout/CLayout` | `mma_traits.hpp:58-60` | (tid,vid)→(m,k)/(n,k)/(m,n) | **无** |

### TiledMMA 模板参数

| CUTLASS 参数 | 行号 | 语义 | AscendC 等价 |
|-------------|------|------|-------------|
| `MMA_Atom` | `mma_atom.hpp:208` | 要分块的 MMA Atom | `MmadAtomType` |
| `AtomLayoutMNK` | `mma_atom.hpp:209` | (thr_m, thr_n, thr_k) 线程布局 | **无** — 需新增 |
| `PermutationMNK` | `mma_atom.hpp:210` | MNK 排列 | **无** — AscendC 无排列概念 |

### TiledMMA 方法（AscendC 全缺）

| CUTLASS 方法 | 行号 | 建议新增 |
|-------------|------|---------|
| `thrfrg_C/A/B(Tensor)` | `mma_atom.hpp:249/288/327` | `TiledMmadAtom::ThrFrgC/A/B` |
| `get_slice(ThrIdx)` | `mma_atom.hpp:355` | `TiledMmadAtom::GetSlice` |
| `get_layoutC_TV/A_TV/B_TV` | `mma_atom.hpp:398/414/436` | 供工厂函数使用 |
| `tile_size_mnk<I>()` | `mma_atom.hpp:389` | `TiledMmadAtom::TileSizeM/N/K` |

### ThrMMA 方法（AscendC 全缺）

| CUTLASS 方法 | 行号 | 建议新增 |
|-------------|------|---------|
| `partition_C/A/B(Tensor)` | `mma_atom.hpp:464/475/486` | `ThrMmadAtom::PartitionC/A/B` |
| `partition_fragment_C/A/B(Tensor)` | `mma_atom.hpp:497/505/513` | Fragment 维度分区 |

### Mmad 特有参数对照

| CUTLASS | AscendC MmadParams/Trait | 差异 |
|---------|-------------------------|------|
| `Shape_MNK` (编译期) | `m,n,k` (运行时) | AscendC 更灵活但无编译期保证 |
| 无 | `unitFlag` (0/2/3) | AscendC 特有：控制 Cube/Vector 并行度 |
| 无 | `cmatrixInitVal` (bool) | AscendC 特有：控制累加器是否清零 |
| 无 | `fmOffset` (int32_t) | AscendC 特有：L0A 偏移 |
| 无 | `disableGemv` (bool) | AscendC 特有：GEMV 模式禁用 |
| 无 | `kDirectionAlign` (bool) | AscendC 特有：K 方向对齐 |
| `PermutationMNK` (编译期) | 无 | AscendC 无排列概念 |
| Bias (Epilogue 独立) | bias 参数内建于 `Mmad()` | AscendC 更简洁但也更耦合 |
| `M/N/K` 编译期常数 | `uint16_t m,n,k` 运行时值 | 不同范式 |

---

## 5. Pipeline 系统

### PipelineTmaAsync 模板参数

| CUTLASS 参数 | 行号 | 语义 | AscendC 等价 |
|-------------|------|------|-------------|
| `Stages_` | `sm90_pipeline.hpp:270` | 流水线阶段数 | **无高级抽象** |
| `FullBarrier` | `:273` | 数据就绪 barrier | `PipeBarrier<PIPE_MTE2>()` (底层) |
| `EmptyBarrier` | `:274` | stage 可复用 barrier | `PipeBarrier<PIPE_M>()` (底层) |
| `ThreadCategory` | `:285` | 线程角色枚举 | **无** |

### Params 对照

| CUTLASS Params | 行号 | AscendC 等价 |
|---------------|------|-------------|
| `transaction_bytes` | `:293` | 无（AscendC 不跟踪传输字节） |
| `role` | `:294` | 无 |
| `is_leader` | `:295` | 无 |
| `num_consumers` | `:296` | 无 |
| `num_producers` | `:297` | 无 |

---

## 6. Epilogue 系统

| CUTLASS 参数 | 行号 | AscendC 等价 |
|-------------|------|-------------|
| `FusionCallbacks<Policy, Operation, ...>` | epilogue fusion visitor | **无** |
| `ScaledAcc<D, Accum, Scalar>` | linear_combination.h | 手动 `Mul + Add` (Vector) |
| `LinearCombination<D, Accum, Src, Scalar>` | linear_combination.h | 手动 Vector 操作 |
| `Bias` | fusion operations | `Mmad(bias=...)` 内建 ✅ |
| `Activation<Op>` | fusion callbacks | 手动 Vector 指令 |
| `AuxOut` | fusion callbacks | 无 |
| `BlockScale` | fusion callbacks | MX 通过 Fixpipe (部分支持) |

---

## 总结: CUTLASS 参数 → AscendC 状态分布

| 状态 | 数量 | 示例 |
|------|------|------|
| ✅ 直接映射 | ~30% | Shape, Stride, ValTypeD/A/B/C, CopyOperation |
| ⚠️ 不同形式 | ~20% | LayoutLeft→DNLayoutPtn, Shape_MNK(编译期)→MmadParams(运行时) |
| ❌ 完全缺失 | ~50% | ThrID, ALayout/BLayout/CLayout, TiledCopy, ThrCopy, Pipeline, Epilogue |

**AscendC 最大的参数缺口**: 缺少所有与线程/值/坐标映射相关的编译期 Layout 参数。
