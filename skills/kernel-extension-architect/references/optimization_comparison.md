# Performance Optimization Comparison: GPU vs NPU

## 1. Overview

GPU (CUTLASS) and NPU (AscendC) optimization strategies share the same goal — maximizing hardware utilization — but differ significantly due to architectural differences.

## 2. GPU Optimization Strategies (CUTLASS)

### 2.1 Tile Size Tuning

Tile size is the most critical CUTLASS optimization parameter.

**Hierarchy**:
```
Thread Block Tile (e.g., 128×128×32)
  └── Warp Tile (e.g., 64×64)
       └── MMA Tile (e.g., 16×8×16)
```

**Trade-offs**:

| Larger Tiles | Smaller Tiles |
|-------------|---------------|
| + Higher data reuse | + Lower register pressure |
| + Better Tensor Core utilization | + Higher occupancy |
| - More registers | - Lower data reuse |
| - More shared memory | - Lower Tensor Core utilization |
| - Lower occupancy | - More global memory accesses |

**Tuning Process**:
1. Start with architecture-default tile sizes
2. Profile to identify bottleneck (compute vs memory)
3. Increase tile size if compute-bound (more reuse)
4. Decrease tile size if register-limited (more occupancy)
5. Balance across SM occupancy and per-SM throughput

### 2.2 Shared Memory Bank Conflict Avoidance

Shared memory has 32 banks. Concurrent access to the same bank causes serialization.

**Bank conflict detection**:
```
Thread 0 → Address 0 (Bank 0)
Thread 1 → Address 32 (Bank 0)  // CONFLICT!
Thread 2 → Address 64 (Bank 0)  // CONFLICT!
```

**Solutions**:
1. **Padding**: Add stride offset to break conflict patterns
```cpp
// Without padding: stride = N
__shared__ float smem[TILE_M][TILE_N];
// With padding: stride = TILE_N + 1
__shared__ float smem[TILE_M][TILE_N + 1];
```

2. **CuTe Layout**: Use layout algebra to design conflict-free layouts
```cpp
// Layout with padding for bank conflict avoidance
auto layout = make_layout(
    make_shape(TILE_M, TILE_N),
    make_stride(TILE_N + 1, 1)  // +1 padding
);
```

3. **Thread Layout**: Design thread layout so concurrent accesses hit different banks

### 2.3 Register Pressure Management

Each SM has 65,536 registers. More registers per thread → fewer threads per SM → lower occupancy.

**Register budget**:
```
Registers per SM: 65,536
Max threads per SM: 2,048 (Ampere)
Registers per thread (theoretical max): 255
Typical optimal: 64-128 registers per thread
```

**Strategies**:
1. **Reduce tile size**: Fewer elements → fewer registers
2. **Use smaller accumulator type**: FP16 accumulator instead of FP32
3. **Unroll control**: Limit loop unrolling
4. **Compiler hints**: `__launch_bounds__` to limit register usage

### 2.4 Pipeline Stages

Software pipelining overlaps memory loads with computation.

**Stage configuration**:
```
2 stages: 1 in-flight tile (minimum latency hiding)
3 stages: 2 in-flight tiles (good balance)
4-5 stages: 3-4 in-flight tiles (maximum latency hiding)
```

**Selection criteria**:

| Scenario | Optimal Stages | Reason |
|----------|---------------|--------|
| Small GEMM | 2-3 | Less shared memory needed |
| Large GEMM | 3-5 | Better latency hiding |
| Memory-bound | 4-5 | Maximize load overlap |
| Compute-bound | 2-3 | Less shared memory overhead |

**Shared memory per stage**:
```
Per stage: TILE_M × TILE_K × sizeof(T) + TILE_K × TILE_N × sizeof(T)
2 stages: 2 × per_stage
3 stages: 3 × per_stage
```

### 2.5 Asynchronous Copy Optimization

`cp.async` enables overlapping global memory loads with computation.

**Pattern**:
```cpp
// Load Tile N+1 while computing Tile N
cp.async.cg.shared.global [smem_B], [gmem_B], bytes;
cp_async_commit_group();

// Compute Tile N
mma.sync(...);

// Wait for Tile N+1
cp_async_wait_group<0>();
__syncthreads();
```

**Benefits**:
- Hides global memory latency (~200-400 cycles)
- Enables effective double/triple buffering
- Reduces idle cycles

### 2.6 Occupancy Optimization

Occupancy = active warps / maximum warps per SM.

**Factors affecting occupancy**:
1. Register usage per thread
2. Shared memory usage per block
3. Threads per block
4. Block size constraints

**Target occupancy**: 50-75% for most GEMM kernels (not always 100%).

### 2.7 Warp Specialization (Hopper)

SM90 introduces warp specialization:
- **Producer warps**: Handle data loading via TMA
- **Consumer warps**: Handle MMA computation
- Benefit: Dedicated loading avoids contention

### 2.8 Stream-K Scheduling

Distributes K-dimension work across blocks for better load balance:

```
Traditional: Block 0 → K tiles 0-3, Block 1 → K tiles 4-7
Stream-K: Block 0 → K tiles 0,2,4, Block 1 → K tiles 1,3,5
```

Benefit: Better load balance for irregular workloads.

## 3. NPU Optimization Strategies (AscendC)

### 3.1 Tiling Strategy

NPU tiling is constrained by UB capacity (~256KB per core).

**Tile size calculation**:
```
UB available: ~256 KB
UB per tile: TILE_M × TILE_K × sizeof(T) + TILE_K × TILE_N × sizeof(T)
Constraint: TILE_M × TILE_K + TILE_K × TILE_N ≤ 256KB / sizeof(T)
```

**Optimal tile sizes** (FP16):
- Small core: 64×64×32 (8KB + 8KB = 16KB)
- Medium core: 128×128×32 (32KB + 32KB = 64KB)
- Large core: 256×256×32 (128KB + 128KB = 256KB)

**Trade-offs**: Same principle as GPU — larger tiles = more reuse but more memory.

### 3.2 DataCopyPad Optimization

`DataCopyPad` handles format conversion and padding for Cube Unit alignment.

**When to use**:
- Data needs to be in FRACTAL_NZ format for Mmad
- Padding is needed for Cube Unit input alignment
- Format conversion between ND and FRACTAL_NZ

**Optimization**:
```cpp
// Use DataCopyPad for Cube-ready format
DataCopyPad(ub_A, gm_A, count, {1, TILE_K, N, 1});
// Avoids separate format conversion step
```

### 3.3 L2 Cache Reuse

L1 Buffer (~512KB per core) provides hardware-managed caching.

**Optimization strategies**:
1. **Temporal reuse**: Keep frequently accessed data in L1
2. **Spatial reuse**: Tile data access patterns for L1 line efficiency
3. **Tiling**: Ensure working set fits in L1 for maximum reuse

**Key difference from GPU**: NPU L1 is per-core and hardware-managed; GPU L2 is shared and requires explicit cache management.

### 3.4 Cube/Vector Overlap

The most important NPU optimization — overlapping Cube and Vector unit execution.

**Pattern**:
```
Cycle 1: DataCopy (Vector) → Load Tile A to UB
Cycle 2: Mmad (Cube) on Tile A | DataCopy (Vector) → Load Tile B
Cycle 3: Mmad (Cube) on Tile B | DataCopy (Vector) → Load Tile C
```

**Implementation**:
```cpp
// Overlap Cube and Vector
DataCopy(ub_B, gm_B, count);  // Vector unit
Mmad(ub_C, ub_A, ub_B_prev, params);  // Cube unit
PipeBarrier();
```

**Benefits**:
- Hides memory latency
- Maximizes hardware utilization
- Overlaps two independent compute paths

### 3.5 Pipeline Parallelism

NPU supports multi-stage pipeline within a single core.

**Pattern**:
```
Stage 0: DataCopy → UB
Stage 1: Mmad (Cube) | DataCopy (Vector)
Stage 2: DataCopy → UB
Stage 3: Mmad (Cube) | DataCopy (Vector)
```

**Key difference**: GPU pipeline stages are software-managed via shared memory buffers; NPU pipeline is hardware-assisted with PipeBarrier synchronization.

### 3.6 DataFormat Optimization

NPU uses hardware-specific data formats for Cube Unit efficiency.

**FORMAT_ND**: Standard N-dimensional layout
```
Use case: Vector operations, general data storage
Layout: Row-major or column-major
```

**FORMAT_FRACTAL_NZ**: Cube-friendly tiled format
```
Use case: Cube Unit Mmad input
Layout: Data arranged in tiles matching Mmad hardware
Benefit: Eliminates format conversion during Mmad
```

**Optimization**: Keep data in FRACTAL_NZ format when it will be consumed by Cube Unit. Use FORMAT_ND for Vector operations.

### 3.7 Memory Bandwidth Optimization

NPU HBM bandwidth (~1.6TB/s) is similar to GPU but with different access patterns.

**Strategies**:
1. **Vectorized DataCopy**: Use wide data transfers (128-bit)
2. **Minimize GM access**: Maximize UB data reuse
3. **Overhide latency**: Cube/Vector overlap for memory-compute overlap
4. **DataFormat alignment**: Ensure data layout matches hardware transfer units

### 3.8 Multi-Core Parallelism

Ascend 910 has multiple AI cores that can execute independently.

**Strategies**:
1. **Data Parallelism**: Split input across cores
2. **Pipeline Parallelism**: Each core processes different pipeline stages
3. **Task Parallelism**: Different cores handle different operations

## 4. Cross-Platform Optimization Strategies

### 4.1 Universal Principles

These apply to both GPU and NPU:

| Principle | GPU Implementation | NPU Implementation |
|-----------|-------------------|-------------------|
| Maximize data reuse | Large tile sizes, shared memory | Large tiles, UB reuse |
| Minimize global memory access | Tiling, prefetching | Tiling, DataCopy overlap |
| Overhide memory latency | cp.async + pipeline | Cube/Vector overlap |
| Balance compute and memory | Tile size tuning | Tile size tuning |
| Use specialized hardware | Tensor Core for MMA | Cube Unit for Mmad |

### 4.2 Tile Size Selection

**GPU**:
```
Register budget: 255 registers/thread
Shared memory budget: 48-164KB per SM
Typical tile: 128×128×32 (FP16)
```

**NPU**:
```
UB budget: ~256KB per core
Register budget: Per Cube Unit
Typical tile: 64×64×32 to 256×256×32 (FP16)
```

### 4.3 Pipeline Design

**GPU**: 2-5 software pipeline stages using shared memory buffers
**NPU**: Hardware-assisted pipeline with Cube/Vector overlap

### 4.4 Memory Layout Optimization

**GPU**: CuTe layout algebra for bank conflict avoidance
**NPU**: DataFormat (ND/FRACTAL_NZ) for Cube Unit alignment

### 4.5 Synchronization Overhead

**GPU**: __syncthreads() has hardware cost; minimize barrier count
**NPU**: PipeBarrier has hardware cost; minimize barrier count

### 4.6 Occupancy vs Throughput

**GPU**: Higher occupancy → more latency hiding; but too many blocks reduce per-block resources
**NPU**: Each core runs independently; occupancy is fixed at hardware level

## 5. Performance Measurement

### 5.1 GPU Profiling

**Tools**: NVIDIA Nsight Compute, nvprof

**Key metrics**:
- Tensor Core utilization (%)
- SM occupancy (%)
- Shared memory throughput (GB/s)
- Register usage per thread
- Pipeline stall cycles

### 5.2 NPU Profiling

**Tools**: CANN Profiler, Ascend Profiler

**Key metrics**:
- Cube Unit utilization (%)
- Vector Unit utilization (%)
- UB bandwidth (GB/s)
- DataCopy efficiency
- Pipeline overlap ratio

### 5.3 Cross-Platform Comparison

| Metric | GPU Target | NPU Target |
|--------|-----------|-----------|
| Compute utilization | >80% Tensor Core | >80% Cube Unit |
| Memory bandwidth | >70% peak HBM | >70% peak HBM |
| Pipeline overlap | >50% overlap | >50% Cube/Vector overlap |
| Occupancy | 50-75% | Fixed (hardware) |

## 6. Common Optimization Mistakes

### 6.1 GPU-Side Mistakes

1. **Over-tiling**: Too large tiles → register spill → performance drop
2. **Bank conflicts**: Naive shared memory layout → serialization
3. **Insufficient pipeline**: 2 stages for large GEMM → poor latency hiding
4. **Ignoring warp divergence**: Conditional code in warps → reduced throughput

### 6.2 NPU-Side Mistakes

1. **No Cube/Vector overlap**: Sequential execution → wasted Vector cycles
2. **Wrong DataFormat**: Using ND for Cube input → format conversion overhead
3. **Insufficient DataCopy vectorization**: Scalar copies → low bandwidth
4. **Exceeding UB**: Tiles too large → UB overflow → performance drop
5. **Missing PipeBarrier**: No sync after DataCopy → data hazard

### 6.3 Cross-Platform Mistakes

1. **Direct code translation**: Ignoring architectural differences
2. **Same tile sizes**: GPU tiles ≠ NPU optimal tiles
3. **Missing pipeline overlap**: GPU async ≠ NPU Cube/Vector overlap
4. **Ignoring DataFormat**: GPU layout ≠ NPU DataFormat
