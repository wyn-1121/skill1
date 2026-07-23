# Cross-Platform Code Porting Guide

## 1. Overview

This guide covers porting kernels between CUTLASS (NVIDIA GPU) and AscendC (Huawei NPU). Due to fundamental architectural differences, porting requires understanding both platforms deeply — it is not a mechanical translation.

## 2. CUTLASS to AscendC Porting

### 2.1 Porting Steps

#### Step 1: Analyze the CUTLASS Kernel

Before porting, understand the source kernel:

1. **Problem Shape**: Identify M, N, K dimensions and data types
2. **Tile Configuration**: Thread block tile, warp tile, MMA tile sizes
3. **Mainloop Strategy**: How data is loaded and MMA is performed
4. **Epilogue**: Output transformations (bias, activation, quantization)
5. **Pipeline**: Number of stages, async copy pattern
6. **Memory Usage**: Shared memory size, register pressure

#### Step 2: Map to NPU Concepts

| CUTLASS Concept | AscendC Equivalent | Action Required |
|-----------------|-------------------|-----------------|
| Thread Block Tile | AI Core Tile | Redesign for core-level execution |
| Warp Tile | N/A | Eliminate (NPU is task-based) |
| MMA Tile | Mmad Tile | Use Mmad() with appropriate shapes |
| Shared Memory | UB (Unified Buffer) | Map to ~256KB per core |
| cp.async | DataCopy | Replace with DataCopy(dst, src, count) |
| __syncthreads() | barrier_sync() / PipeBarrier | Replace with appropriate barrier |
| Epilogue functor | Vector operations | Replace with Add/Mul/Relu etc. |
| Pipeline stages | Cube/Vector overlap | Redesign pipeline strategy |

#### Step 3: Restructure Memory Management

**GPU Pattern**:
```
Global Memory → cp.async → Shared Memory → Register → Tensor Core
```

**NPU Pattern**:
```
Global Memory → DataCopy → UB → L0A/L0B → Cube Unit
```

Key changes:
- Remove shared memory bank conflict avoidance (different banking)
- Use UB instead of shared memory for tile staging
- Use DataCopy for GM → UB transfers
- Use L0A/L0B for Cube Unit input

#### Step 4: Rewrite Compute Sections

Replace CUTLASS MMA with AscendC Mmad:

```cpp
// CUTLASS: CuTe MMA
auto tiled_mma = cute::make_tiled_mma(MmaAtom{}, thread_layout);
cute::gemm(tiled_mma, accumulator, tensor_a, tensor_b);

// AscendC: Tensor API Mmad
auto mmad_atom = Te::MakeMmad(MmadOperation());
Te::Mmad(mmad_atom, dst_tensor, fm_tensor, filter_tensor);
```

#### Step 5: Rewrite Epilogue

Replace CUTLASS epilogue with AscendC Vector operations:

```cpp
// CUTLASS: Epilogue functor
LinearCombination epilogue;
epilogue(accumulator, source, bias);

// AscendC: Vector operations
Add(dst_local, acc_local, bias_local, count);
Relu(dst_local, dst_local, count);
```

#### Step 6: Add Pipeline Synchronization

```cpp
// CUTLASS pipeline
cp_async.commit_group();
cp_async.wait_group<0>();
__syncthreads();

// AscendC pipeline
DataCopy(dst, src, count);
PipeBarrier();
```

### 2.2 CUTLASS → AscendC Template

```cpp
// AscendC kernel structure
void Compute(const int M, const int N, const int K,
             const T* gm_A, const T* gm_B, T* gm_C) {
    
    // 1. Allocate UB tiles
    // UB_A: TILE_M × TILE_K
    // UB_B: TILE_K × TILE_N
    // UB_C: TILE_M × TILE_N
    
    // 2. Initialize output
    Duplicate(ub_C, 0.0f, M * N);
    
    // 3. K-dimension loop
    for (int k = 0; k < K; k += TILE_K) {
        // Load A tile: GM → UB
        DataCopy(ub_A, gm_A + k * TILE_M, TILE_M * TILE_K);
        PipeBarrier();
        
        // Load B tile: GM → UB
        DataCopy(ub_B, gm_B + k * TILE_N, TILE_K * TILE_N);
        PipeBarrier();
        
        // Compute: UB → Cube → UB
        Mmad(ub_C, ub_A, ub_B, params);
        PipeBarrier();
    }
    
    // 4. Store result: UB → GM
    DataCopy(gm_C, ub_C, M * N);
}
```

## 3. AscendC to CUTLASS Porting

### 3.1 Porting Steps

#### Step 1: Analyze the AscendC Kernel

1. **Problem Shape**: M, N, K dimensions
2. **Data Movement**: DataCopy patterns, GM → UB → GM flow
3. **Compute**: Mmad shapes and parameters
4. **Vector Ops**: Element-wise operations after Mmad
5. **Synchronization**: PipeBarrier and barrier_sync usage

#### Step 2: Map to GPU Concepts

| AscendC Concept | CUTLASS Equivalent | Action Required |
|-----------------|-------------------|-----------------|
| AI Core | Thread Block | Map to thread block execution |
| Task-based | Thread-based | Introduce thread organization |
| UB (Unified Buffer) | Shared Memory | Use shared memory with bank management |
| L0A/L0B/L0C | Register File | Use register fragments |
| DataCopy | cp.async / Copy Atom | Use CuTe Copy Atoms |
| Mmad | MMA Atom + Tiled MMA | Use CuTe MMA Atoms |
| PipeBarrier | Pipeline stages | Use CUTLASS pipeline.hpp |
| Vector ops | Epilogue | Use CUTLASS epilogue system |
| DataFormat | Layout algebra | Use CuTe layout composition |

#### Step 3: Design Thread Organization

NPU executes single-threaded per core; GPU uses threads, warps, and blocks:

```
NPU: 1 core → 1 task → sequential execution
GPU: 1 block → 128 threads → 4 warps → cooperative execution
```

Design thread mapping:
- Thread block tile determines output region
- Warp tile distributes work within block
- MMA tile maps to Tensor Core instruction

#### Step 4: Implement Memory Management

```cpp
// AscendC: UB management
DataCopy(ub_A, gm_A, count);

// CUTLASS: Shared memory management
__shared__ float smem_A[TILE_M][TILE_K];
// Use cp.async for async loading
cp.async.cg.shared.global [smem_addr], [gmem_addr], bytes;
```

#### Step 5: Implement MMA

```cpp
// AscendC: Mmad
Mmad(dst, src0, src1, params);

// CUTLASS: CuTe MMA
using MmaAtom = cute::MMA_Atom<cute::SM80_16x8x16_F16F16F32F16_TN>;
auto tiled_mma = cute::make_tiled_mma(MmaAtom{}, thread_layout);
cute::gemm(tiled_mma, accumulator, tensor_a, tensor_b);
```

### 3.2 AscendC → CUTLASS Template

```cpp
// CUTLASS kernel structure
__global__ void gemm_kernel(const float* A, const float* B, float* C,
                            int M, int N, int K) {
    // Thread identification
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int block_m = blockIdx.y * TILE_M;
    int block_n = blockIdx.x * TILE_N;
    
    // Shared memory allocation
    __shared__ float smem_A[TILE_M][TILE_K];
    __shared__ float smem_B[TILE_K][TILE_N];
    
    // Accumulator (register)
    float accumulator[TILE_M][TILE_N] = {0.0f};
    
    // K-dimension loop
    for (int k = 0; k < K; k += TILE_K) {
        // Load tiles via cp.async
        cp_async_cg(smem_A, &A[block_m * K + k], TILE_M * TILE_K);
        cp_async_cg(smem_B, &B[k * N + block_n], TILE_K * TILE_N);
        cp_async_commit_group();
        cp_async_wait_group<0>();
        __syncthreads();
        
        // MMA compute
        for (int mk = 0; mk < TILE_K; mk++) {
            for (int mi = 0; mi < TILE_M; mi++) {
                for (int ni = 0; ni < TILE_N; ni++) {
                    accumulator[mi][ni] += smem_A[mi][mk] * smem_B[mk][ni];
                }
            }
        }
        __syncthreads();
    }
    
    // Store result
    for (int mi = 0; mi < TILE_M; mi++) {
        for (int ni = 0; ni < TILE_N; ni++) {
            C[(block_m + mi) * N + block_n + ni] = accumulator[mi][ni];
        }
    }
}
```

## 4. Layout Conversion Patterns

### 4.1 Row-Major Layout

Both platforms support row-major. The conversion is straightforward:

**CUTLASS**:
```cpp
auto layout = cute::make_layout(
    cute::make_shape(M, N),
    cute::make_stride(N, 1)
);
```

**AscendC**:
```cpp
auto layout = Te::MakeLayout(
    Te::MakeShape(M, N),
    Te::MakeStride(N, 1)
);
```

### 4.2 Column-Major Layout

**CUTLASS**:
```cpp
auto layout = cute::make_layout(
    cute::make_shape(M, N),
    cute::make_stride(1, M)
);
```

**AscendC**:
```cpp
auto layout = Te::MakeLayout(
    Te::MakeShape(M, N),
    Te::MakeStride(1, M)
);
```

### 4.3 Tiled Layout Conversion

**CUTLASS** (using layout algebra):
```cpp
// Thread block tile layout
auto tile_layout = cute::make_layout(
    cute::make_shape(TILE_M, TILE_N),
    cute::make_stride(TILE_N, 1)
);
// Compose with thread layout
auto thread_tile = tile_layout / thread_layout;
```

**AscendC** (using DataFormat):
```cpp
// NPU uses DataFormat for tiling
// FORMAT_ND: standard layout
// FORMAT_FRACTAL_NZ: Cube-friendly layout
// Tiling is handled by DataCopy and Mmad parameters
```

### 4.4 Key Layout Differences

| Aspect | CUTLASS | AscendC |
|--------|---------|---------|
| Tiling | Layout algebra composition | DataFormat + MakeTile |
| Thread mapping | Layout divide | Implicit (core-level) |
| Bank conflict | Layout stride manipulation | UB access pattern |
| Format | Flexible via Engine | DataFormat (ND, FRACTAL_NZ) |

## 5. Memory Management Differences

### 5.1 Allocation

**GPU**:
```cpp
// Host
float* d_A;
cudaMalloc(&d_A, M * K * sizeof(float));

// Shared memory (automatic)
__shared__ float smem_A[TILE_M][TILE_K];
```

**NPU**:
```cpp
// GM allocation (via CANN runtime)
// UB allocation (via AscendC API)
// Both managed by runtime
```

### 5.2 Data Transfer

**GPU**:
```cpp
// Host → Device
cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);

// Device → Shared Memory (kernel)
cp.async.cg.shared.global [smem_addr], [gmem_addr], bytes;
```

**NPU**:
```cpp
// GM → UB (kernel)
DataCopy(ub_local, gm_global, count);
```

### 5.3 Memory Size Constraints

| Memory | GPU (Ampere) | NPU (Ascend 910) |
|--------|-------------|-------------------|
| Global Memory | ~80 GB HBM | ~64 GB HBM |
| Per-SM/Per-Core Fast Memory | 48-164 KB Shared | ~256 KB UB |
| Register/L0 | 64KB per SM | Per Cube Unit |
| L2/L1 Cache | ~40-80 MB | ~512 KB per core |

## 6. Synchronization Patterns

### 6.1 Block Synchronization

**GPU**:
```cpp
__syncthreads();  // Synchronize all threads in block
```

**NPU**:
```cpp
barrier_sync(count);  // Synchronize cores in task group
```

### 6.2 Pipeline Synchronization

**GPU**:
```cpp
cp_async.commit_group();
cp_async.wait_group<0>();
__syncthreads();
```

**NPU**:
```cpp
DataCopy(dst, src, count);
PipeBarrier();
```

### 6.3 Thread/Warp Synchronization

**GPU**:
```cpp
__syncwarp();  // Warp-level sync (no NPU equivalent)
```

**NPU**: No equivalent — single thread per core.

## 7. Common Pitfalls

### 7.1 Assuming 1:1 Concept Mapping

**Wrong**: "Shared Memory maps directly to UB"
**Right**: Shared Memory has bank conflicts, 48-164KB per SM. UB is ~256KB per core with different access patterns.

**Wrong**: "Warp maps to core"
**Right**: Warps are 32-thread groups with lockstep execution. NPU cores are single-threaded task executors.

### 7.2 Ignoring DataFormat

**Pitfall**: Using ND format everywhere in AscendC
**Solution**: Use FORMAT_FRACTAL_NZ for Cube Unit operations — it arranges data in tiles that align with Mmad hardware.

### 7.3 Incorrect Tile Sizes

**Pitfall**: Using GPU tile sizes (128×128) on NPU
**Solution**: NPU tile sizes depend on UB capacity (~256KB) and Cube Unit constraints. Optimal sizes differ.

### 7.4 Ignoring Pipeline Overlap

**Pitfall**: Sequential DataCopy → Mmad → DataCopy without overlap
**Solution**: Use Cube/Vector overlap — run Mmad on Cube while DataCopy runs on Vector unit.

### 7.5 Missing Synchronization

**Pitfall**: Forgetting PipeBarrier between DataCopy and Mmad
**Solution**: Always synchronize after DataCopy before Mmad to ensure data is in UB.

### 7.6 Layout Algebra Mismatch

**Pitfall**: Trying to use CuTe layout algebra in AscendC
**Solution**: AscendC uses DataFormat and DataCopy strides for layout control, not layout algebra composition.

### 7.7 Thread Count Mismatch

**Pitfall**: Assuming NPU has thread-level parallelism like GPU
**Solution**: NPU parallelism is at the core/task level. Each core runs one thread.

### 7.8 Register Spill

**Pitfall**: Large tile sizes causing register overflow
**Solution**: Monitor register usage; reduce tile size if overflow occurs.

## 8. Porting Checklist

### CUTLASS → AscendC
- [ ] Identify problem shape (M, N, K) and data types
- [ ] Map thread block tile to AI Core execution
- [ ] Remove warp-level concepts
- [ ] Replace Shared Memory with UB
- [ ] Replace cp.async with DataCopy
- [ ] Replace MMA Atom with Mmad
- [ ] Replace epilogue with Vector operations
- [ ] Replace __syncthreads() with barrier_sync()/PipeBarrier
- [ ] Add Cube/Vector overlap for pipeline
- [ ] Verify DataFormat (ND vs FRACTAL_NZ)
- [ ] Adjust tile sizes for UB capacity
- [ ] Test correctness against reference

### AscendC → CUTLASS
- [ ] Identify problem shape (M, N, K) and data types
- [ ] Design thread block and warp organization
- [ ] Replace UB with Shared Memory (manage bank conflicts)
- [ ] Replace DataCopy with cp.async / CuTe Copy Atoms
- [ ] Replace Mmad with CuTe MMA Atoms + Tiled MMA
- [ ] Replace Vector operations with Epilogue
- [ ] Replace PipeBarrier with Pipeline stages
- [ ] Add thread-level parallelism
- [ ] Add warp-level organization
- [ ] Optimize shared memory layout for bank conflicts
- [ ] Tune pipeline stages (2-5)
- [ ] Test correctness against reference
