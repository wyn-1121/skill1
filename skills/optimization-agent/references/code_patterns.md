# Code Patterns

## Overview

代码模式库定义了 AscendC 和 CUTLASS 的标准代码模式，供 Optimization Agent 生成代码时参考。

---

## 1. AscendC 代码模式

### 1.1 Kernel 基本结构

```cpp
#include "tensor_api/tensor.h"

__global__ __cube__ void kernel_name(
    __gm__ float* input_a,
    __gm__ float* input_b,
    __gm__ float* output_c,
    int32_t M, int32_t N, int32_t K) {
    
    using namespace AscendC::Te;
    
    // 1. 核心索引
    int32_t blockIdx = GetBlockIdx();
    int32_t coreNum = GetBlockNum();
    
    // 2. 创建 Layout
    auto layout = MakeFrameLayout<NDExtLayoutPtn>(M, N);
    
    // 3. 创建 Tensor
    auto gmTensor = MakeTensor(MakeMemPtr(ptr), layout);
    
    // 4. 搬运/计算
    auto copyAtom = MakeCopy(CopyGM2L1{});
    Copy(dstTensor, srcTensor, copyAtom);
    
    auto mmadAtom = MakeMmad(MmadParams{M, N, K, 0});
    Mmad(mmadAtom, l0CTensor, l0ATensor, l0BTensor);
    
    // 5. 结果输出
    auto copyL0C2GM = MakeCopy(CopyL0C2GM{});
    Copy(gmCOutput, l0CTensor, copyL0C2GM);
}
```

### 1.2 Layout 模式

```cpp
// ND 布局（标准连续）
auto ndLayout = MakeLayout(MakeShape(M, N), MakeStride(N, 1));
auto ndExtLayout = MakeFrameLayout<NDExtLayoutPtn>(M, N);  // 带 padding

// NZ 布局（Cube A 输入）
auto nzLayout = MakeFrameLayout<NZLayoutPtn, half>(M, K);
// Shape: ((16, M/16), (C0, K/C0))
// Stride: ((C0, C0*16), (1, C0*ceil_align(M, 16)))

// ZN 布局（Cube B 输入）
auto znLayout = MakeFrameLayout<ZNLayoutPtn, half>(K, N);
// Shape: ((C0, K/C0), (16, N/16))
// Stride: ((1, C0*ceil_align(N, 16)), (C0, C0*16))

// DN 布局（列优先）
auto dnLayout = MakeFrameLayout<DNLayoutPtn>(M, N);
```

### 1.3 CopyAtom 模式

```cpp
// GM → L1 (Cube 搬运)
auto copyGM2L1 = MakeCopy(CopyGM2L1{});
PipeBarrier<PIPE_MTE2>();
Copy(l1ATensor, gmA, copyGM2L1);
PipeBarrier<PIPE_MTE2>();

// L1 → L0A (Cube 输入 A)
auto copyL12L0A = MakeCopy(CopyL12L0A{});
PipeBarrier<PIPE_MTE1>();
Copy(l0ATensor, l1ATensor, copyL12L0A);
PipeBarrier<PIPE_MTE1>();

// L1 → L0B (Cube 输入 B)
auto copyL12L0B = MakeCopy(CopyL12L0B{});
PipeBarrier<PIPE_MTE1>();
Copy(l0BTensor, l1BTensor, copyL12L0B);
PipeBarrier<PIPE_MTE1>();

// GM → UB (Vector 搬运)
auto copyGM2UB = MakeCopy(CopyGM2UB{});
PipeBarrier<PIPE_MTE2>();
Copy(ubTensor, gmTensor, copyGM2UB);
PipeBarrier<PIPE_MTE2>();

// UB → GM (Vector 输出)
auto copyUB2GM = MakeCopy(CopyUB2GM{});
PipeBarrier<PIPE_MTE3>();
Copy(gmOutput, ubTensor, copyUB2GM);
PipeBarrier<PIPE_MTE3>();

// L0C → GM (Cube 输出)
auto copyL0C2GM = MakeCopy(CopyL0C2GM{});
PipeBarrier<PIPE_FIX>();
Copy(gmOutput, l0CTensor, copyL0C2GM);
PipeBarrier<PIPE_FIX>();
```

### 1.4 MmadAtom 模式

```cpp
// 标准 Mmad
auto mmadAtom = MakeMmad(MmadParams{M, N, K, 0, true});
PipeBarrier<PIPE_M>();
Mmad(mmadAtom, l0CTensor, l0ATensor, l0BTensor);
PipeBarrier<PIPE_M>();

// 带 Bias 的 Mmad
auto mmadAtom = MakeMmad(MmadParams{M, N, K, 0, true});
PipeBarrier<PIPE_M>();
Mmad(mmadAtom, l0CTensor, l0ATensor, l0BTensor, l0BiasTensor);
PipeBarrier<PIPE_M>();

// K 累加循环
for (int k_step = 0; k_step < K; k_step += BLOCK_K) {
    // 首次: init C
    Mmad(atom.with(MmadParams{M, N, BLOCK_K, 0, true}),
         l0CTensor, l0ATensor, l0BTensor);
    
    // 后续: accumulate
    Mmad(atom.with(MmadParams{M, N, BLOCK_K, 0, false}),
         l0CTensor, l0ATensor, l0BTensor);
}
```

### 1.5 Pipeline 同步模式

```cpp
// 完整 Pipeline
PipeBarrier<PIPE_MTE2>();  // 等待 GM→L1 完成
PipeBarrier<PIPE_MTE1>();  // 等待 L1→L0 完成
PipeBarrier<PIPE_M>();     // 等待 Cube 计算完成
PipeBarrier<PIPE_V>();     // 等待 Vector 计算完成
PipeBarrier<PIPE_FIX>();   // 等待 Fixpipe 搬出完成

// Cube/Vector 重叠
DataCopy(ubB, gmB, count);  // Vector 搬运 B
Mmad(l0C, l0A, l0B, params);  // Cube 计算 A×B
PipeBarrier<PIPE_M>();  // 等待 Cube 完成
DataCopy(ubC, gmC, count);  // Vector 输出 C
```

---

## 2. CUTLASS 代码模式

### 2.1 CuTe Layout 模式

```cpp
// 行优先布局
auto row_major = make_layout(make_shape(M, N), make_stride(N, 1));

// 列优先布局
auto col_major = make_layout(make_shape(M, N), make_stride(1, M));

// 分块布局
auto tiled = make_layout(make_shape(Int<16>{}, Int<16>{}));
auto composed = composition(row_major, tiled);

// 编译期布局
using Shape = Shape<_16, _16>;
using Stride = Stride<_16, _1>;
using Layout = Layout<Shape, Stride>;
```

### 2.2 TiledCopy 模式

```cpp
// 创建 TiledCopy
auto tiled_copy = make_tiled_copy_A(
    Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS, float>{},
    tiled_mma
);

// 线程分区
auto thr_copy = tiled_copy.get_slice(thread_idx);

// 分区源和目标
auto src = thr_copy.partition_S(src_tensor);
auto dst = thr_copy.partition_D(dst_tensor);

// 执行 Copy
cute::copy(tiled_copy, src, dst);
```

### 2.3 TiledMMA 模式

```cpp
// 创建 TiledMMA
auto tiled_mma = make_tiled_mma(
    MMA_Atom<SM80_16x8x8_F32F32F32F32_TN>{},
    Layout<Shape<_2,_2,_1>>{},  // thread layout
    Tile<_64,_64,_16>{}        // tile size
);

// 线程分区
auto thr_mma = tiled_mma.get_slice(thread_idx);

// 创建 Fragment
auto frag_C = thr_mma.partition_fragment_C(acc_tensor);
auto frag_A = thr_mma.partition_fragment_A(a_tensor);
auto frag_B = thr_mma.partition_fragment_B(b_tensor);

// 执行 GEMM
cute::gemm(tiled_mma, frag_C, frag_A, frag_B);
```

### 2.4 Pipeline 模式 (SM90)

```cpp
// Pipeline 声明
PipelineTmaAsync<Stages> pipeline;

// Producer
auto state = pipeline.producer_acquire();
pipeline.producer_commit(state, bytes);

// Consumer
auto state = pipeline.consumer_wait();
pipeline.consumer_release(state);
```

### 2.5 Epilogue 模式

```cpp
// LinearCombination
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    float,      // ElementD
    float,      // ElementAccum
    float,      // ElementC
    float,      // ElementScalar
    cutlass::epilogue::thread::ScaleType::Default
>;

// Fusion
using FusionOp = cutlass::epilogue::fusion::LinearCombination<
    ElementD, ElementAccum, ElementSrc, ElementScalar, Round
>;

// Visitor Pattern
struct MyVisitor {
    void load(CallbackArguments args);
    void store(CallbackArguments args);
    bool is_supported();
};
```

---

## 3. AscendC → CUTLASS 模式映射

| AscendC 模式 | CUTLASS 等效模式 | 说明 |
|-------------|-----------------|------|
| `MakeLayout(shape, stride)` | `make_layout(shape, stride)` | Layout 构造 |
| `MakeTensor(ptr, layout)` | `make_tensor(ptr, layout)` | Tensor 构造 |
| `MakeCopy(CopyGM2L1{})` | `Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS>` | Copy Atom |
| `Copy(dst, src, atom)` | `cute::copy(tiled_copy, src, dst)` | Copy 执行 |
| `Mmad(atom, dst, a, b)` | `cute::gemm(tiled_mma, frag_C, frag_A, frag_B)` | MMA 执行 |
| `PipeBarrier<PIPE_M>()` | `__syncthreads()` + `cp_async_wait_group` | 同步 |

## 4. 代码生成规则

### 命名规范

| 元素 | AscendC | CUTLASS |
|------|---------|---------|
| Layout | `MakeLayout`, `MakeFrameLayout` | `make_layout` |
| Tensor | `MakeTensor` | `make_tensor` |
| Copy | `MakeCopy`, `Copy` | `make_tiled_copy`, `cute::copy` |
| MMA | `MakeMmad`, `Mmad` | `make_tiled_mma`, `cute::gemm` |
| Pipeline | `PipeBarrier` | `PipelineTmaAsync` |

### 内存位置映射

| AscendC | CUTLASS | 说明 |
|---------|---------|------|
| `__gm__` | `T*` (GMEM) | 全局内存 |
| `__ubuf__` | `__shared__ T*` (SMEM) | 共享内存 |
| `__ca__` | N/A | L0A (Ascend 特有) |
| `__cb__` | N/A | L0B (Ascend 特有) |
| `__cc__` | N/A | L0C (Ascend 特有) |
| `__cbuf__` | N/A | L1 (Ascend 特有) |
