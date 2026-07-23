# GPU vs NPU Hardware Mapping

## 1. Overview

CUTLASS targets NVIDIA GPU (Tensor Core) and AscendC targets Huawei Ascend NPU (Cube Unit). These are fundamentally different hardware architectures with distinct memory hierarchies, compute units, and programming models.

This document provides a comprehensive mapping between the two platforms to guide cross-platform kernel development.

## 2. Core Hardware Component Mapping

| CUTLASS (GPU) | AscendC (NPU) | Notes |
|---------------|---------------|-------|
| Tensor Core (mma.sync, wgmma) | Cube Unit (Mmad) | Both perform matrix multiply-accumulate |
| Shared Memory (48-164KB per SM) | UB (Unified Buffer, ~256KB per core) | On-chip fast memory for intermediate data |
| L2 Cache | L1 Buffer (~512KB per core) | Second-level on-chip buffer |
| Thread Block | AI Core | Basic scheduling unit |
| Warp (32 threads) | N/A (task-based execution) | GPU uses warp; NPU uses task model |
| Thread | N/A (single thread per core) | GPU has massive thread parallelism; NPU runs one thread per core |
| CUDA Core | Vector Unit | Element-wise / vector operations |
| Register File (per thread) | L0A/L0B/L0C (per Mmad) | Closest storage to compute units |
| cp.async (GM → SM) | DataCopy / DataCopyPad (GM → UB) | Asynchronous data movement |
| __syncthreads() | barrier_sync() / PipeBarrier | Thread/core synchronization |
| Global Memory (HBM/GDDR) | Global Memory (HBM) | Off-chip DRAM |
| Grid | Task Group | Kernel-level parallelism |
| BlockIdx | Task Index | Block/core identification |

## 3. Memory Hierarchy Comparison

### 3.1 GPU Memory Hierarchy (CUTLASS)

```
Global Memory (HBM/GDDR, ~80GB, ~2TB/s bandwidth)
    │
    ▼
L2 Cache (~40-80MB, shared across SMs)
    │
    ▼
Shared Memory (48-164KB per SM, ~19TB/s bandwidth)
    │
    ▼
Register File (64KB per SM, 255 registers per thread, ~instant latency)
    │
    ▼
Tensor Core (FMA units)
```

Characteristics:
- **Global Memory**: High capacity, high latency (~200-400 cycles), accessed via coalesced loads
- **L2 Cache**: Medium capacity, acts as victim cache for shared memory overflow
- **Shared Memory**: Bank-structured (32 banks), software-managed, double-buffering for pipeline
- **Register File**: Per-thread private storage, spill to local memory if exceeded

### 3.2 NPU Memory Hierarchy (AscendC)

```
Global Memory (HBM, ~64GB, ~1.6TB/s bandwidth)
    │
    ▼
L1 Buffer (~512KB per core, hardware-managed)
    │
    ▼
Unified Buffer / UB (~256KB per core, ~10-20 cycle latency)
    │
    ▼
L0A / L0B / L0C (Register-level, per Cube Unit, ~1 cycle latency)
    │
    ▼
Cube Unit (Mmad)
```

Characteristics:
- **Global Memory (GM)**: Large HBM capacity, high latency (~100-200 cycles)
- **L1 Buffer**: Hardware-managed second-level buffer, ~512KB per AI core
- **Unified Buffer (UB)**: Software-managed on-chip buffer, ~256KB per core, used for tile staging
- **L0A/L0B/L0C**: Register-level buffers feeding the Cube Unit directly

### 3.3 Hierarchy Mapping

```
GPU Concept         NPU Equivalent        Key Difference
─────────────────────────────────────────────────────────────
Global Memory    →  Global Memory (GM)    Both use HBM, similar semantics
L2 Cache         →  L1 Buffer             GPU L2 shared; NPU L1 per-core
Shared Memory    →  UB (Unified Buffer)   Both are on-chip, software-managed
Register File    →  L0A/L0B/L0C           GPU registers per-thread;
                                          NPU L0 per-compute-unit
```

## 4. Compute Unit Mapping

### 4.1 Tensor Core vs Cube Unit

| Feature | GPU Tensor Core | NPU Cube Unit |
|---------|----------------|---------------|
| Operation | mma.sync / wgmma | Mmad() |
| Shapes | 16×8×16 (FP16) | Configurable M×N×K |
| Data Types | FP16, BF16, TF32, INT8, FP8 | FP16, FP32, INT8, INT32 |
| Accumulator | FP32 (typically) | FP32 |
| Synchronization | Warp-level (32 threads) | Core-level (single core) |
| Pipeline | Software pipelining | Hardware pipeline |
| Programming | CuTe MmaAtom | MmadAtom / Mmad() |

### 4.2 CUDA Core vs Vector Unit

| Feature | GPU CUDA Core | NPU Vector Unit |
|---------|--------------|-----------------|
| Purpose | Scalar/vector math | Element-wise operations |
| Operations | FMA, add, mul | Add, Sub, Mul, Div, Relu, Exp, etc. |
| Parallelism | Massively parallel (thousands) | Per-core SIMD |
| Throughput | High aggregate | High per-core |
| Programming | CUDA intrinsics | Basic API functions |

### 4.3 Thread Block vs AI Core

| Feature | GPU Thread Block | NPU AI Core |
|---------|-----------------|-------------|
| Scheduling | SM hardware scheduler | Task-based dispatch |
| Threads | 1-1024 threads per block | Single thread per core |
| Shared Memory | Shared among block threads | UB shared among pipeline stages |
| Synchronization | __syncthreads() | barrier_sync() |
| Cooperation | Thread cooperation via shared memory | Pipeline cooperation via UB |

## 5. Synchronization Mapping

| CUTLASS (GPU) | AscendC (NPU) | Purpose |
|---------------|---------------|---------|
| `__syncthreads()` | `barrier_sync(count)` | Synchronize all threads/cores in block |
| `__syncwarp()` | N/A | Warp-level sync (no NPU equivalent) |
| `atomicAdd()` | N/A (task-based) | Atomic operations |
| `cp.async.commit_group()` | `PipeBarrier()` | Pipeline stage synchronization |
| `cp.async.wait_group<N>()` | `PipeBarrier()` | Wait for async operations |
| Fence / Memory Fence | `PipeBarrier()` | Memory ordering guarantee |

### Synchronization Patterns

**GPU Pattern (CUTLASS)**:
```
// Load tile via cp.async
cp.async.cg.shared.global [smem_addr], [gmem_addr], bytes;
cp.async.commit_group();

// Compute while loading next
mma.sync(...);

// Wait for next load
cp.async.wait_group<0>();
__syncthreads();
```

**NPU Pattern (AscendC)**:
```
// Load tile via DataCopy
DataCopy(ub_local, gm_global, count);

// Synchronize pipeline
PipeBarrier();

// Compute
Mmad(dst, src0, src1, params);

// Synchronize before next iteration
PipeBarrier();
```

## 6. Data Movement Mapping

### 6.1 Global → On-Chip Transfer

| CUTLASS | AscendC | Notes |
|---------|---------|-------|
| `cp.async` | `DataCopy(dst, src, count)` | GM → SM (GPU) / GM → UB (NPU) |
| `cp.async.cg` | `DataCopyPad(dst, src, count, params)` | With cache hints / padding |
| `ld.global` (via copy atom) | `DataCopy(dst, src, count)` | Synchronous load |

### 6.2 On-Chip → Compute Transfer

| CUTLASS | AscendC | Notes |
|---------|---------|-------|
| Shared Memory → Register | UB → L0A/L0B | Via MMA atom |
| Register → Shared Memory | L0C → UB | Accumulator writeback |

### 6.3 Copy Atom Comparison

**CUTLASS Copy Atom**:
```cpp
// CuTe Copy Atom for global → shared
using GmemCopyAtom = cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, float>;
cute::copy(smem_tiled_copy, gmem_tensor, smem_tensor);
```

**AscendC Copy Atom**:
```cpp
// Tensor API Copy Atom
auto copy_atom = Te::MakeCopy(CopyOperation());
Te::Copy(copy_atom, dst_tensor, src_tensor);
// Or Basic API
DataCopy(dst_local, src_global, count);
```

## 7. Pipeline Architecture

### 7.1 GPU Pipeline (CUTLASS)

```
Stage 0: Load Tile A₀, B₀
Stage 1: Compute Tile A₀×B₀ | Load Tile A₁, B₁
Stage 2: Compute Tile A₁×B₁ | Load Tile A₂, B₂
...
```

Key parameters:
- **Pipeline Stages**: 2-5 (more stages = better latency hiding, more shared memory)
- **Double Buffering**: Two shared memory buffers alternating
- **Async Copy**: cp.async overlaps load with compute

### 7.2 NPU Pipeline (AscendC)

```
Stage 0: DataCopy tile to UB
Stage 1: Mmad compute | DataCopy next tile
Stage 2: Mmad compute | DataCopy next tile
...
```

Key parameters:
- **Pipeline Parallelism**: Overlap Cube and Vector operations
- **Cube/Vector Overlap**: Run Mmad (Cube) and element-wise (Vector) simultaneously
- **Buffer Management**: UB acts as circular buffer

### 7.3 Pipeline Mapping

| Aspect | GPU Pipeline | NPU Pipeline |
|--------|-------------|--------------|
| Stage Control | Software (CUTLASS pipeline.hpp) | Hardware + PipeBarrier |
| Buffer Location | Shared Memory | UB (Unified Buffer) |
| Stage Count | Explicitly configured | Implicit in pipeline |
| Overlap Granularity | Warp-level | Core-level |
| Latency Hiding | Async copy + double buffer | Cube/Vector overlap |

## 8. Programming Model Comparison

### 8.1 Execution Model

| Aspect | CUTLASS (GPU) | AscendC (NPU) |
|--------|---------------|---------------|
| Launch | `kernel<<<grid, block>>>()` | Task model dispatch |
| Thread Organization | Grid → Block → Warp → Thread | Task Group → Core → Thread |
| Parallelism | Massive thread parallelism | Core-level parallelism |
| Memory Model | Per-thread register + shared + global | Per-core UB + L1 + global |
| Synchronization | Thread-level barriers | Core-level barriers |

### 8.2 Kernel Structure

**CUTLASS Kernel**:
```cpp
__global__ void gemm_kernel(...) {
    // Thread identification
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    
    // Shared memory allocation
    __shared__ float smem_A[TILE_M][TILE_K];
    
    // Mainloop
    for (int k = 0; k < K; k += TILE_K) {
        // Load via cp.async
        // Synchronize
        // MMA compute
    }
    
    // Epilogue
    // Write output
}
```

**AscendC Kernel**:
```cpp
void Compute(... ) {
    // Data preparation on AI CPU
    
    // NPU kernel execution
    PipeBarrier();  // Pipeline sync
    
    // Load data
    DataCopy(ub_A, gm_A, M * K);
    DataCopy(ub_B, gm_B, K * N);
    
    PipeBarrier();
    
    // Compute
    Mmad(ub_C, ub_A, ub_B, params);
    
    PipeBarrier();
    
    // Write back
    DataCopy(gm_C, ub_C, M * N);
}
```

## 9. Optimization Strategy Mapping

| GPU Optimization | NPU Equivalent | Notes |
|-----------------|----------------|-------|
| Tile size tuning | Tile size tuning | Both use tiling, but different constraints |
| Shared memory bank conflict avoidance | UB access pattern optimization | Different bank structures |
| Register pressure management | L0 buffer management | GPU per-thread; NPU per-core |
| Pipeline stages (2-5) | Cube/Vector overlap | Different latency hiding mechanisms |
| Asynchronous copy (cp.async) | DataCopy + PipeBarrier | Both overlap load/compute |
| Warp-level scheduling | Task-level scheduling | Different granularity |
| Occupancy tuning | Core utilization tuning | GPU: many warps; NPU: core count |
| Vectorized load (float4) | DataCopyPad with params | Both use vectorized transfers |

## 10. Data Type Support

| Data Type | GPU Tensor Core | NPU Cube Unit | Notes |
|-----------|----------------|---------------|-------|
| FP32 | TF32 mode | Supported | Full precision |
| FP16 | Native | Native | Common for deep learning |
| BF16 | Native | Check HW gen | Brain float format |
| INT8 | Native | Native | Quantized inference |
| INT32 | Supported | Native | Accumulator type |
| FP8 | Hopper+ | Check HW gen | Low precision |

## 11. Key Takeaways for Cross-Platform Development

1. **No 1:1 mapping**: GPU thread model has no NPU equivalent; NPU task model has no GPU equivalent
2. **Memory hierarchy is analogous but not identical**: Shared Memory ≈ UB, but capacity and banking differ
3. **Tensor Core ≈ Cube Unit**: Both perform MMA, but instruction interfaces differ
4. **Pipeline strategies differ**: GPU uses software pipeline stages; NPU uses Cube/Vector overlap
5. **Synchronization granularity differs**: GPU syncs threads; NPU syncs cores/pipelines
6. **Data movement is conceptually similar**: Both move GM → on-chip → compute → on-chip → GM
7. **Tiling is universal**: Both platforms benefit from proper tiling, but optimal sizes differ
