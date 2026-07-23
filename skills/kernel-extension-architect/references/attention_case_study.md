# Transformer Attention: Cross-Platform Case Study

## 1. Overview

Scaled Dot-Product Attention is a fundamental operation in Transformers:

```
Attention(Q, K, V) = softmax(Q × K^T / √d_k) × V
```

This document walks through implementing attention on both CUTLASS (GPU) and AscendC (NPU), highlighting architectural differences and optimization strategies.

## 2. Mathematical Decomposition

Attention decomposes into three stages:

```
Stage 1: S = Q × K^T     (GEMM1: M×K × K×N → M×N)
Stage 2: P = softmax(S)   (Element-wise: max + exp + sum + div)
Stage 3: O = P × V        (GEMM2: M×N × N×d_v → M×d_v)
```

Where:
- Q: Query matrix (M × d_k)
- K: Key matrix (N × d_k)
- V: Value matrix (N × d_v)
- S: Attention scores (M × N)
- P: Attention weights (M × N)
- O: Output (M × d_v)

## 3. CUTLASS GPU Implementation

### 3.1 High-Level Architecture

```
Attention Kernel
├── GEMM1: S = Q × K^T
│   ├── CollectiveMainloop
│   │   ├── Copy Q tile (cp.async GM → SM)
│   │   ├── Copy K tile (cp.async GM → SM)
│   │   └── MMA (Tensor Core mma.sync)
│   └── CollectiveEpilogue
│       └── Write S to GM
├── Softmax: P = softmax(S)
│   ├── Row-wise max reduction
│   ├── Exp and sum
│   └── Normalize
└── GEMM2: O = P × V
    ├── CollectiveMainloop
    │   ├── Copy P tile (cp.async GM → SM)
    │   ├── Copy V tile (cp.async GM → SM)
    │   └── MMA (Tensor Core mma.sync)
    └── CollectiveEpilogue
        └── Write O to GM
```

### 3.2 GEMM1: Q × K^T

```cpp
// CUTLASS GEMM1: S = Q × K^T
// Q: M × d_k (RowMajor)
// K: N × d_k (ColumnMajor for K^T)
// S: M × N (RowMajor)

using Gemm1Kernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<128, 128, 32>,       // Thread block tile
    float,                      // Accumulator type
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,       // Ampere
    CollectiveMainloop_1,      // Mainloop for Q × K^T
    CollectiveEpilogue_1       // Epilogue: write S
>;

// Or using CuTe directly:
using MmaAtom = cute::MMA_Atom<cute::SM80_16x8x16_F16F16F32F16_TN>;
auto tiled_mma = cute::make_tiled_mma(MmaAtom{},
    cute::Layout<cute::Shape<_2, _2, _1>>{});

// K-dimension mainloop
for (int k = 0; k < d_k; k += TILE_K) {
    // Load Q tile: Q[m:m+TILE_M, k:k+TILE_K]
    cp.async.cg.shared.global [smem_Q], [gm_Q + k], bytes;
    
    // Load K tile: K[n:n+TILE_N, k:k+TILE_K]
    cp.async.cg.shared.global [smem_K], [gm_K + k], bytes;
    
    cp_async_commit_group();
    cp_async_wait_group<0>();
    __syncthreads();
    
    // MMA: S accumulator += Q_tile × K_tile^T
    cute::gemm(tiled_mma, accumulator, smem_Q, smem_K);
    
    __syncthreads();
}
// Write S to global memory
```

### 3.3 Softmax

```cpp
// Softmax kernel (Vector operations on GPU)
__global__ void softmax_kernel(float* S, float* P, int M, int N) {
    int row = blockIdx.x;
    if (row >= M) return;
    
    extern __shared__ float shared[];
    float* sdata = shared;
    
    // Step 1: Find row-wise max
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        local_max = fmaxf(local_max, S[row * N + i]);
    }
    sdata[threadIdx.x] = local_max;
    __syncthreads();
    
    // Reduce max across threads
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], 
                                        sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }
    float row_max = sdata[0];
    
    // Step 2: Compute exp(x - max) and sum
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float val = expf(S[row * N + i] - row_max);
        P[row * N + i] = val;
        local_sum += val;
    }
    sdata[threadIdx.x] = local_sum;
    __syncthreads();
    
    // Reduce sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    float row_sum = sdata[0];
    
    // Step 3: Normalize
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        P[row * N + i] /= row_sum;
    }
}
```

### 3.4 GEMM2: P × V

```cpp
// CUTLASS GEMM2: O = P × V
// P: M × N (RowMajor, after softmax)
// V: N × d_v (RowMajor)
// O: M × d_v (RowMajor)

// Similar structure to GEMM1
// Mainloop loads P and V tiles
// MMA computes O = P × V
// Epilogue writes O to GM
```

### 3.5 Pipeline for Attention

```
Stage 0: Load Q tile 0, K tile 0
Stage 1: MMA GEMM1 (Q₀×K₀) | Load Q tile 1, K tile 1
Stage 2: MMA GEMM1 (Q₁×K₁) | Softmax on S₀
Stage 3: MMA GEMM1 (Q₂×K₂) | Load P tile 0, V tile 0
Stage 4: MMA GEMM2 (P₀×V₀) | Load P tile 1, V tile 1
...
```

### 3.6 Layout Design (GPU)

```cpp
// Q tensor layout
auto q_layout = cute::make_layout(
    cute::make_shape(M, d_k),
    cute::make_stride(d_k, 1)  // Row-major
);

// K^T layout (K transposed for GEMM1)
auto kT_layout = cute::make_layout(
    cute::make_shape(d_k, N),
    cute::make_stride(1, d_k)  // Column-major for K^T
);

// S accumulator layout
auto s_layout = cute::make_layout(
    cute::make_shape(M, N),
    cute::make_stride(N, 1)  // Row-major
);
```

## 4. AscendC NPU Implementation

### 4.1 High-Level Architecture

```
Attention Kernel
├── GEMM1: S = Q × K^T (Cube Unit)
│   ├── DataCopy Q tile GM → UB
│   ├── DataCopy K tile GM → UB
│   └── Mmad S = Q × K^T
├── Softmax: P = softmax(S) (Vector Unit)
│   ├── ReduceMax (Vector)
│   ├── Sub + Exp (Vector)
│   ├── ReduceSum (Vector)
│   └── Div (Vector)
└── GEMM2: O = P × V (Cube Unit)
    ├── DataCopy P tile GM → UB
    ├── DataCopy V tile GM → UB
    └── Mmad O = P × V
```

### 4.2 GEMM1: Q × K^T

```cpp
// AscendC GEMM1: S = Q × K^T
void Gemm1_QxK(const T* gm_Q, const T* gm_K, T* gm_S,
                int M, int N, int d_k) {
    
    // UB allocation
    // ub_Q: TILE_M × TILE_K
    // ub_K: TILE_N × TILE_K (K transposed)
    // ub_S: TILE_M × TILE_N
    
    // Initialize S accumulator
    Duplicate(ub_S, 0.0f, TILE_M * TILE_N);
    PipeBarrier();
    
    // K-dimension loop
    for (int k = 0; k < d_k; k += TILE_K) {
        // Load Q tile: Q[m:m+TILE_M, k:k+TILE_K]
        DataCopy(ub_Q, gm_Q + k * TILE_M, TILE_M * TILE_K);
        PipeBarrier();
        
        // Load K tile: K[n:n+TILE_N, k:k+TILE_K]
        // K is stored row-major, we need K^T
        DataCopyPad(ub_K, gm_K + k * TILE_N,
                    TILE_N * TILE_K,
                    {1, TILE_K, d_k, 1});  // Transpose via stride
        PipeBarrier();
        
        // Mmad: S += Q × K^T
        Mmad(ub_S, ub_Q, ub_K, params);
        PipeBarrier();
    }
    
    // Scale by 1/sqrt(d_k)
    float scale = 1.0f / sqrtf(d_k);
    Duplicate(ub_scale, scale, 1);
    Mul(ub_S, ub_S, ub_scale, TILE_M * TILE_N);
    PipeBarrier();
    
    // Write S to GM
    DataCopy(gm_S, ub_S, TILE_M * TILE_N);
}
```

### 4.3 Softmax

```cpp
// AscendC Softmax (Vector Unit)
void Softmax(const T* gm_S, T* gm_P, int M, int N) {
    
    for (int row = 0; row < M; row++) {
        // Load row to UB
        DataCopy(ub_S, gm_S + row * N, N);
        PipeBarrier();
        
        // Step 1: Find row-wise max
        ReduceMax(ub_max, ub_S, N);
        PipeBarrier();
        
        // Step 2: Subtract max and compute exp
        Sub(ub_temp, ub_S, ub_max, N);
        Exp(ub_exp, ub_temp, N);
        PipeBarrier();
        
        // Step 3: Compute sum of exp values
        ReduceSum(ub_sum, ub_exp, N);
        PipeBarrier();
        
        // Step 4: Normalize
        Div(ub_P, ub_exp, ub_sum, N);
        PipeBarrier();
        
        // Write row to GM
        DataCopy(gm_P + row * N, ub_P, N);
    }
}
```

### 4.4 GEMM2: P × V

```cpp
// AscendC GEMM2: O = P × V
void Gemm2_PxV(const T* gm_P, const T* gm_V, T* gm_O,
                int M, int N, int d_v) {
    
    // Similar structure to GEMM1
    Duplicate(ub_O, 0.0f, TILE_M * d_v);
    PipeBarrier();
    
    // N-dimension loop (instead of K-dimension)
    for (int n = 0; n < N; n += TILE_N) {
        // Load P tile: P[m:m+TILE_M, n:n+TILE_N]
        DataCopy(ub_P, gm_P + n * TILE_M, TILE_M * TILE_N);
        PipeBarrier();
        
        // Load V tile: V[n:n+TILE_N, d:d+d_v]
        DataCopy(ub_V, gm_V + n * d_v, TILE_N * d_v);
        PipeBarrier();
        
        // Mmad: O += P × V
        Mmad(ub_O, ub_P, ub_V, params);
        PipeBarrier();
    }
    
    // Write O to GM
    DataCopy(gm_O, ub_O, TILE_M * d_v);
}
```

### 4.5 Pipeline with Cube/Vector Overlap (NPU)

```
Cycle 0: DataCopy Q₀ (Vector) → UB
Cycle 1: DataCopy K₀ (Vector) | [no Cube yet]
Cycle 2: Mmad S₀ = Q₀×K₀ (Cube) | DataCopy Q₁ (Vector)
Cycle 3: [Cube idle] | DataCopy K₁ (Vector)
Cycle 4: Mmad S₁ = Q₁×K₁ (Cube) | ReduceMax S₀ (Vector)
Cycle 5: [Cube idle] | Exp S₀ (Vector)
Cycle 6: Mmad S₂ = Q₂×K₂ (Cube) | ReduceSum S₀ (Vector)
Cycle 7: [Cube idle] | Normalize S₀ → P₀ (Vector)
Cycle 8: DataCopy P₀ (Vector) | [no Cube yet]
Cycle 9: DataCopy V₀ (Vector) | [no Cube yet]
Cycle 10: Mmad O₀ = P₀×V₀ (Cube) | DataCopy P₁ (Vector)
...
```

### 4.6 Layout Design (NPU)

```cpp
// Q layout (FORMAT_ND for GM storage)
auto q_layout = Te::MakeLayout(
    Te::MakeShape(TILE_M, TILE_K),
    Te::MakeStride(TILE_K, 1)
);

// K^T: Need transpose for Mmad
// Option 1: DataCopyPad with stride params
auto kT_params = {1, TILE_K, d_k, 1};  // Transpose stride

// Option 2: Store K in transposed format in GM
auto kT_layout = Te::MakeLayout(
    Te::MakeShape(TILE_N, TILE_K),
    Te::MakeStride(TILE_K, 1)  // Stored transposed
);

// S accumulator layout
auto s_layout = Te::MakeLayout(
    Te::MakeShape(TILE_M, TILE_N),
    Te::MakeStride(TILE_N, 1)
);

// For Cube Unit: Use FORMAT_FRACTAL_NZ
// DataCopyPad converts ND → FRACTAL_NZ for Mmad
```

## 5. Layout Design Comparison

### 5.1 GPU Layout Strategy

GPU uses CuTe layout algebra to:
1. **Map Q/K/V to thread blocks**: Layout division partitions tiles
2. **Map tiles to warps**: Further division within thread block
3. **Map to Tensor Core**: MMA Atom expects specific operand layout
4. **Handle K^T transpose**: Layout composition for transposed access

```cpp
// GPU: Layout handles transpose algebraically
auto kT_layout = composition(
    make_layout(make_shape(N, d_k), make_stride(1, N)),  // K layout
    make_layout(make_shape(d_k, N), make_stride(N, 1))   // K^T logical
);
```

### 5.2 NPU Layout Strategy

NPU uses DataFormat and DataCopyPad for:
1. **GM storage**: FORMAT_ND for standard layout
2. **Cube input**: FORMAT_FRACTAL_NZ for Mmad alignment
3. **Transpose**: DataCopyPad stride parameters
4. **Tiling**: MakeTile for hardware-specific tiling

```cpp
// NPU: DataFormat controls Cube input format
// FRACTAL_NZ arranges data in 16×16 tiles matching Cube hardware
DataCopyPad(ub_K, gm_K, count, {1, TILE_K, d_k, 1});
// Converts ND → FRACTAL_NZ during copy
```

### 5.3 Layout Comparison Table

| Aspect | GPU (CuTe) | NPU (AscendC) |
|--------|-----------|---------------|
| Transpose | Layout composition/algebra | DataCopyPad stride params |
| Tiling | Layout division (partition) | MakeTile + DataFormat |
| Thread Mapping | Layout divide by thread_layout | Implicit (core-level) |
| Format | Engine-based (gmem/smem/rmem) | DataFormat (ND/FRACTAL_NZ) |
| Bank Conflict | Layout stride padding | UB access pattern |
| MMA Alignment | Tiled MMA layout | FRACTAL_NZ format |

## 6. Performance Considerations

### 6.1 GEMM Performance

| Aspect | GPU (CUTLASS) | NPU (AscendC) |
|--------|-------------|---------------|
| Tile Size | 128×128×32 (typical) | 64×64×32 to 256×256×32 |
| Pipeline Stages | 2-5 (software) | Cube/Vector overlap |
| Throughput | TFLOPS (Tensor Core) | TFLOPS (Cube Unit) |
| Memory | Shared Memory (48-164KB) | UB (~256KB) |

### 6.2 Softmax Performance

**GPU**:
- Warp-level reduction (32 threads cooperate)
- Shared memory for inter-thread communication
- __syncthreads() for block-level sync
- High parallelism within thread block

**NPU**:
- Vector Unit reduction (single core)
- UB for intermediate storage
- PipeBarrier for pipeline sync
- Sequential within core; parallel across cores

### 6.3 End-to-End Attention

**GPU Advantages**:
- Massive thread parallelism for softmax
- Mature CUTLASS templates for GEMM
- Well-optimized pipeline

**NPU Advantages**:
- Cube/Vector overlap for pipeline
- Larger UB for bigger tiles
- Hardware-managed L1 cache

### 6.4 Optimization Strategies

**GPU**:
1. Fuse GEMM1 + Softmax into single kernel (reduce GM traffic)
2. Use persistent kernel for small sequences
3. Tune pipeline stages for sequence length
4. Use flash attention tiling (O(N) memory instead of O(N²))

**NPU**:
1. Fuse Cube and Vector operations via overlap
2. Use DataCopyPad to avoid format conversion overhead
3. Maximize UB utilization for tile size
4. Parallelize across cores for batch processing

## 7. Flash Attention on Both Platforms

### 7.1 Flash Attention Concept

Standard attention is O(N²) in memory. Flash Attention tiles the computation:

```
For each tile of Q:
    For each tile of K, V:
        Compute local S = Q_tile × K_tile^T
        Compute local P = softmax(S)
        Accumulate O += P × V_tile
    Normalize O by row-sum
```

### 7.2 GPU Flash Attention (CUTLASS)

```cpp
// Tiled attention kernel
for (int j = 0; j < N; j += TILE_N) {
    // Load K_j, V_j to shared memory
    // For each Q tile
    for (int i = 0; i < M; i += TILE_M) {
        // Load Q_i to shared memory
        // Compute S_ij = Q_i × K_j^T
        // Online softmax update
        // O_i += P_ij × V_j
    }
}
```

CUTLASS uses:
- Shared memory for Q, K, V tiles
- Register for accumulator and softmax state
- Pipeline for overlapping tiles

### 7.3 NPU Flash Attention (AscendC)

```cpp
// Tiled attention on NPU
for (int j = 0; j < N; j += TILE_N) {
    // DataCopy K_j, V_j to UB
    for (int i = 0; i < M; i += TILE_M) {
        // DataCopy Q_i to UB
        // Mmad S_ij = Q_i × K_j^T (Cube)
        // Vector softmax update (Vector)
        // Mmad O_i += P_ij × V_j (Cube)
    }
}
```

NPU uses:
- UB for Q, K, V tiles
- Cube/Vector overlap for pipeline
- DataCopyPad for format conversion

### 7.4 Flash Attention Comparison

| Aspect | GPU | NPU |
|--------|-----|-----|
| Tile Buffer | Shared Memory | UB |
| Pipeline | Software stages | Cube/Vector overlap |
| Softmax State | Registers | UB |
| Online Update | Thread-level | Core-level |
| Memory Complexity | O(N) | O(N) |

## 8. Summary

### Key Takeaways

1. **GEMM is universal**: Both platforms use tiled GEMM with MMA operations
2. **Softmax differs**: GPU uses thread-level parallelism; NPU uses Vector Unit
3. **Pipeline strategies differ**: GPU software pipeline vs NPU Cube/Vector overlap
4. **Layout handling differs**: GPU algebra vs NPU DataFormat
5. **Memory management differs**: GPU shared memory vs NPU UB
6. **Both support Flash Attention**: Same algorithm, different implementation details
7. **Performance depends on**: Tile sizes, pipeline efficiency, memory bandwidth utilization
