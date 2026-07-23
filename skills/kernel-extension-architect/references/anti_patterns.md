# AscendC `impl/tensor_api` 不应照抄的 CUTLASS 设计

> **目标**: CUTLASS 有些设计在 AscendC 上下文里照搬会出问题。本文列出这些反模式及其替代方案。

---

## 反模式 1: 照搬 CUTLASS 的 `LayoutLeft` 默认语义

### 问题

CUTLASS `make_layout(shape)` 默认列优先（`LayoutLeft::Apply<Shape>`），而 AscendC `MakeLayout(shape)` 默认行优先（`ComputeFlatStride` → 右端 stride=1）。

### 照抄后果

把 CUTLASS API 设计直接复制到 AscendC 会导致默认 stride 计算相反，发生静默错误（数据在内存中位置全部错位）。

### 正确做法

```cpp
// ❌ 错误: 模仿 CUTLASS 默认列优先
auto layout = MakeLayout(shape);  // AscendC 这样是行优先！

// ✅ 正确: 如果要列优先，显式使用 DNLayoutPtn
auto layout = MakeFrameLayout<DNLayoutPtn>(rows, cols);

// ✅ 正确: 如果要行优先，显式使用 NDLayoutPtn
auto layout = MakeFrameLayout<NDLayoutPtn>(rows, cols);
```

AscendC 接口应保持 `MakeLayout(shape)` 的现有默认值（行优先），这是 CANN 生态的一致性要求。

---

## 反模式 2: 照搬 CUTLASS 的编译期 Shape_MNK

### 问题

CUTLASS 的 `Shape_MNK` 是编译期 `Shape<_16,_8,_8>`，所有分块大小必须在编译时确定。

AscendC 的 `MmadParams{m, n, k}` 是 `uint16_t` 运行时值，更灵活。

### 照抄后果

如果强制 AscendC 接口使用编译期 Shape，用户无法写"运行时根据 problem size 动态选择分块"的 kernel。

### 正确做法

```cpp
// ❌ 错误: 照抄 CUTLASS 编译期 Shape
template <int M, int N, int K>  // 强制编译期常数
void Mmad(...);

// ✅ 正确: 保留 AscendC 运行时参数
struct MmadParams {
    uint16_t m, n, k;  // 运行时值
};
```

但 CUTLASS 的编译期 Shape 有一个好处：编译器可以做更强的优化和类型检查。可以在 AscendC 提供**两种接口**：

```cpp
// 运行时版本（已有）— 灵活
MmadParams{m, n, k, unitFlag, initVal};

// 编译期版本（新增，性能优化用）— 安全
template <int M, int N, int K>
struct CompileTimeMmadParams {};
```

---

## 反模式 3: 照搬 CUTLASS 的 `CollectiveBuilder` 完整链

### 问题

CUTLASS 的 `CollectiveBuilder` 链在 host 端运行：
```cpp
// CUTLASS 的 host 端 Builder
using Collective = CollectiveBuilder<
    ArchTag, OpClass, TileShape, ClusterShape,
    StageCount, KernelSchedule, EpilogueSchedule
>::CollectiveMma;
```

这在 AscendC 上不合理：AscendC 的 kernel 全部在 AI Core 上运行，没有 host/device 分离。

### 照抄后果

在 AI Core 上运行模板密集型 Builder 会严重增加编译时间，且 AscendC 没有 `__host__` 代码路径。

### 正确做法

只做 kernel 内的 Builder，不做 host 端 Builder：

```cpp
// ✅ 正确: AI Core 内的轻量 Builder
auto gemm = MakeGemm<MmaAtomType, CopyAtomType>(
    TileShape<128, 128, 16>{},
    Pipeline<2>{}
);
gemm.Run(a_gm, b_gm, c_gm);
```

不要照抄 CUTLASS 的 `CollectiveBuilder` 完整链 — 那是为 CUDA host API 设计的。

---

## 反模式 4: 照搬 CUTLASS 的 SMEM 作为统一中间缓冲

### 问题

CUTLASS 在 GPU 上只用 Shared Memory (SMEM) 作为中间缓冲区，数据经 SMEM 在 GMEM 和 Register 之间中转。

AscendC 有**两层**中间缓冲：L1 + UB + L0A/L0B/L0C，且不同操作走不同的硬件路径。

### 照抄后果

设计一个"统一的 CopyGM2UB 中间层"可能会绕过 Cube Unit 的 DMA 引擎，导致性能下降。
- Cube 路径 (DMA): GM → L1 → L0A/L0B → Mmad → L0C → L1 → UB → GM
- Vector 路径: GM → UB (直接 Vector 指令) → GM

### 正确做法

保持 AscendC 现有架构中的 Cube/Vector 路径分离，不强行统一。

---

## 反模式 5: 照搬 CUTLASS 的 `ThrID` 暴露

### 问题

CUTLASS 的 `ThrID` 是 Compile-time Layout，描述哪个线程操作哪部分数据：
```cpp
using ThrID = Layout<_32>;  // 32 个线程参与
```

AscendC 的 AI Core 没有 CUDA 的 thread/warp 概念，硬件以 Block 为单位调度。

### 照抄后果

在 AscendC 接口中暴露线程概念会让用户困惑。AI Core 的并行度由 `unitFlag` 和硬件调度控制，不需要用户管理。

### 正确做法

`TiledCopyAtom` / `TiledMmadAtom` 中的线程布局应该是**内部实现细节**，不在公开 API 中暴露：

```cpp
// ❌ 错误: 让用户指定 ThrID
template <typename ThrID, typename CopyAtomType>
struct TiledCopyAtom { ... };

// ✅ 正确: ThrID 由 TiledCopyAtom 内部从 CopyAtom 推导
template <typename CopyAtomType, typename ShapeTilerMN>
struct TiledCopyAtom {
    // Thr 布局自动推导，用户不感知
};
```

---

## 反模式 6: 照搬 CUTLASS 的 bit→value `recast_layout`

### 问题

CUTLASS 的 `ValLayoutSrc = recast_layout<uint1_t, ValType>(BitLayoutSrc{})` 把 bit 级布局提升为 value 级。这是为了精确控制 PTX 指令的寄存器分配。

### 照抄后果

AscendC 的硬件已经有内置的 register layout 管理，不需要 API 层暴露 bit 级抽象。

### 正确做法

AscendC 的 CopyAtom 直接处理 Tensor（隐式依赖 Layout 的 shape/stride），不需要 bit 级映射层。

---

## 反模式 7: 照搬 CUTLASS 的 `FullBarrier` / `EmptyBarrier` 对

### 问题

CUTLASS `PipelineTmaAsync` 使用 `ClusterTransactionBarrier` (FullBarrier) + `ClusterBarrier` (EmptyBarrier) 对。

### 照抄后果

AscendC 的 barrier 原语 (`PipeBarrier`, `SetFlag`, `WaitFlag`) 与 CUDA mbarrier 机制完全不同。

### 正确做法

AscendC 的 Pipeline 抽象应基于 `PipeBarrier` 封装，不引入 CUDA barrier 概念：

```cpp
// ✅ 正确: 基于 AscendC 原生 barrier
template <int Stages>
struct Pipeline {
    // Producer: ProducerAcquire → 内部用 PipeBarrier<PIPE_MTE2>
    // Consumer: ConsumerWait  → 内部用 PipeBarrier<PIPE_M>
};
```

---

## 总结: 设计取舍对照

| CUTLASS 设计 | AscendC 应不应该照抄 | 理由 |
|-------------|-------------------|------|
| LayoutLeft 默认列优先 | ❌ | AscendC 生态默认行优先 |
| 编译期 Shape_MNK | ⚠️ 部分 | 保留运行时但增加编译期选项 |
| 统一 SMEM 中间缓冲 | ❌ | AscendC 有两层中间缓冲 |
| ThrID 暴露给用户 | ❌ | AI Core 无 thread 概念 |
| bit→value recast_layout | ❌ | AI Core 内置硬件管理 |
| CollectiveBuilder host 端 | ❌ | AscendC 无 host/device 分离 |
| FullBarrier/EmptyBarrier 对 | ❌ | 基于 AscendC PipeBarrier |
| **TiledCopy / ThrCopy 三层** | ✅ | 核心设计模式，应借鉴 |
| **TiledMMA / ThrMMA 三层** | ✅ | 核心设计模式，应借鉴 |
| **make_tiled_copy_A/B/C 工厂** | ✅ | 最精巧的抽象，应借鉴 |
| **Pipeline 阶段管理** | ✅ | 简化用户代码，应借鉴 |
| **Epilogue Visitor 模式** | ✅ | 后处理标准化，应借鉴 |
| **Fragment 管理 (make_fragment_*)** | ✅ | 简化 L0 buffer 声明 |

**总原则**: 借鉴设计模式，不抄硬件绑定细节。Tiled 三层架构 + 工厂函数 + Fragment 管理是核心价值。
