# GEMM Kernel Source Analysis

## Overview

This document analyzes CUTLASS GEMM kernel implementations across versions (2.x, 3.x) and architectures (SM80, SM90, SM100).

---

## 1. CUTLASS 2.x GEMM

### Device Layer: `gemm/device/gemm.h`

```cpp
// From: include/cutlass/gemm/device/gemm.h

// Legacy CUTLASS 2.x GEMM interface
// SimpleGemm<M, N, K, ThreadblockShape, WarpShape, GemmShape, EpilogueFunctor>

template <
    typename Shape,           // GemmShape<M, N, K>
    typename ElementA,
    typename LayoutA,
    typename ElementB,
    typename LayoutB,
    typename ElementC,
    typename LayoutC,
    typename ArchTag,
    typename ThreadblockShape,
    typename WarpShape,
    typename GemmShape,      // Thread-level shape
    int Stages,
    typename Operator,
    typename AccumulatorTrait
>
class Gemm {
public:
    Status run(cudaStream_t stream = nullptr) {
        // 1. Launch kernel
        // 2. Kernel: gemm_kernel<GemmTraits>
        //    - Threadblock-level GEMM (MmaMultistage)
        //    - Epilogue (threadblock epilogue)
    }
};
```

### Universal GEMM: `gemm/device/gemm_universal.h`

```cpp
// From: include/cutlass/gemm/device/gemm_universal.h

// CUTLASS 2.x universal GEMM
// Supports GEMM, GEMM with bias, split-K, grouped GEMM

template <
    typename Kernel,
    typename GemmKernel_     // The actual kernel
>
class GemmUniversalAdapter {
public:
    // GemmUniversalMode
    enum class GemmUniversalMode {
        kGemm,                    // Standard GEMM: C = A * B
        kGemmWithBias,            // C = A * B + bias
        kGemmSplitKParallel,      // Split-K parallel reduction
        kGemmSplitKSequential,    // Split-K sequential reduction
        kGroupedGemm,             // Multiple GEMMs
        kTranspose,               // Transpose variant
    };

    struct Arguments {
        GemmUniversalMode mode;
        int batch_count;
        GemmCoord problem_size;
        int64_t batch_stride_A, batch_stride_B, batch_stride_C;
        ElementA const *ptr_A;
        ElementB const *ptr_B;
        ElementC const *ptr_C;
        ElementD *ptr_D;
        float alpha, beta;
        // For grouped GEMM:
        int const *host_problem_sizes;
    };

    Status run(Params const &params, cudaStream_t stream) {
        // Kernel launch: gemm_kernel<GemmUniversalKernel>
        // - gridDim.x = ceil(N / TileN)
        // - gridDim.y = ceil(M / TileM)  
        // - gridDim.z = batch_count (or 1 for non-batched)
    }
};
```

### Threadblock MMA: `gemm/threadblock/mma_multistage.h`

```cpp
// From: include/cutlass/gemm/threadblock/mma_multistage.h

// Multi-stage threadblock GEMM
// Uses shared memory double/triple buffering
// Pipeline: load → compute → load → compute → ...

template <
    typename Shape,
    typename WarpArrangement,    // e.g., 2x2x1 warps
    typename MmaCore,            // Thread-level GEMM config
    int Stages                    // Number of pipeline stages (2, 3, 4)
>
class MmaMultistage {
public:
    // Shared memory layout (with swizzle to avoid bank conflicts)
    // smem_A: (Stage, WarpM * WarpK, TileM/WarpM * K/WarpK)
    // smem_B: (Stage, WarpN * WarpK, TileN/WarpN * K/WarpK)
    
    // Pipeline stages:
    // Stage 0: Load K=0→16, Compute K=0
    // Stage 1: Load K=16→32, Compute K=16
    // Stage 2: Load K=32→48, Compute K=32 (if 3 stages)
    
    void operator()() {
        // 1. Initialize pipeline barriers (mbarrier)
        // 2. For each K tile:
        //    a. Issue cp.async for next K tile (if not last)
        //    b. Wait for current K tile to be loaded
        //    c. Execute warp-level GEMM on current K tile
        //    d. Commit async operations
        // 3. Final warp-level GEMM
    }
};
```

**Key code pattern** (simplified):
```cpp
// From: include/cutlass/gemm/threadblock/mma_multistage.h

// Pipeline main loop
for (int k = 0; k < K_tiles; k++) {
    // Prefetch next tile (async)
    if (k + 1 < K_tiles) {
        // Load A, B tiles to smem
        // Using cp.async
    }
    
    // Wait for current tile
    __syncthreads();
    
    // Execute warp GEMM on current tile
    for (int warp_m = 0; warp_m < Warps_M; warp_m++) {
        for (int warp_n = 0; warp_n < Warps_N; warp_n++) {
            // Load from smem to registers (ldmatrix)
            // Execute mma.sync
            // Accumulate
        }
    }
    
    __syncthreads();
}
```

---

## 2. CUTLASS 3.x GEMM

### Collective Builder: `gemm/collective/collective_builder.hpp`

```cpp
// From: include/cutlass/gemm/collective/collective_builder.hpp

// CUTLASS 3.x builder pattern
// Constructs CollectiveMma and Epilogue from configuration

template <
    typename ElementA,
    typename LayoutA,
    typename ElementB,
    typename LayoutB,
    typename ElementAccumulator,
    typename TileShape,
    typename ClusterShape,
    typename StageCount,
    typename KernelSchedule
>
struct CollectiveBuilder {
    // Auto-selects best collective implementation
    // based on architecture, types, and tile shape
    
    // Example usage:
    using CollectiveMma = typename CollectiveBuilder<
        half_t, LayoutRowMajor,      // A
        half_t, LayoutColumnMajor,   // B
        float,                        // Accumulator
        Shape<_128, _128, _64>,       // Tile shape
        Shape<_1, _1, _1>,           // Cluster shape (no clustering)
        Int<4>,                       // 4 pipeline stages
        Sm80KernelTmaGemm            // Kernel schedule
    >::CollectiveMma;
    
    using CollectiveEpilogue = typename CollectiveBuilder<
        // ... same config
    >::CollectiveEpilogue;
};
```

### SM80 Collective MMA: `gemm/collective/sm80_mma_multistage.hpp`

```cpp
// From: include/cutlass/gemm/collective/sm80_mma_multistage.hpp

// SM80 multi-stage collective GEMM
// Uses cp.async for global→shared memory
// Uses mma.sync for compute

template <
    typename ElementA,
    typename LayoutA,
    typename ElementB,
    typename LayoutB,
    typename ElementAccumulator,
    typename TileShape,
    typename ClusterShape,
    int Stages,
    typename KernelSchedule
>
class Sm80MmaMultistage {
    // Shared memory layout:
    // - Tile A: (Stages, TileM, TileK) with swizzle
    // - Tile B: (Stages, TileN, TileK) with swizzle
    // - Barrier: Stages barriers for pipeline sync
    
    // Main loop:
    // 1. For each K tile:
    //    - Issue cp.async for A, B tiles
    //    - Wait on mbarrier
    //    - Load from smem to registers
    //    - Execute mma.sync
    //    - Accumulate
    // 2. Return accumulator
    
    struct SharedStorage {
        // Shared memory with swizzle
        cute::uint128_t smem_A[Stages][TileM][TileK/128];
        cute::uint128_t smem_B[Stages][TileN][TileK/128];
        // Pipeline barriers
        uint64_t mbarrier[Stages];
    };
    
    // Kernel flow:
    // 1. Issue initial loads (K=0, K=1)
    // 2. Main loop:
    //    a. Wait on mbarrier[k]
    //    b. Load from smem_A[k], smem_B[k] to registers
    //    c. Execute mma.sync for current K tile
    //    d. Issue load for K=k+2 (if exists)
    //    e. Commit async operations
    // 3. Final K tile computation
};
```

### SM90 WGMMA: `gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp`

```cpp
// From: include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp

// SM90 warp-specialized collective GEMM
// Uses TMA (Tensor Memory Accelerator) for global→shared
// Uses WGMMA (Warp Group MMA) for compute
// Warp specialization: producer warps (load) + consumer warps (compute)

template <
    typename ElementA,
    typename LayoutA,
    typename ElementB,
    typename LayoutB,
    typename ElementAccumulator,
    typename TileShape,
    typename ClusterShape,
    int Stages,
    typename KernelSchedule
>
class Sm90MmaTmaGmmaSsWarpspecialized {
    // Key differences from SM80:
    // 1. TMA descriptors for global memory access
    // 2. WGMMA: 128 threads (warp group) execute together
    // 3. Warp specialization: 4 producer warps, 8 consumer warps
    // 4. mbarrier with arrive/wait semantics
    
    struct SharedStorage {
        // Shared memory: (TileM, TileK) for A, (TileN, TileK) for B
        // Layout with swizzle for bank conflict avoidance
        cute::uint128_t smem_A[TileM][TileK/128];
        cute::uint128_t smem_B[TileN][TileK/128];
        // TMA barriers
        uint64_t mbarrier[Stages];
    };
    
    // Warp specialization:
    // - Producer warps (0-3): Issue TMA loads
    // - Consumer warps (4-11): Execute WGMMA
    
    // Main loop:
    // 1. Producer: Issue TMA load for K=0, K=1
    // 2. Consumer: Wait on mbarrier, load to registers, execute wgmma
    // 3. Producer: Issue TMA load for K=2
    // 4. Consumer: Execute wgmma for K=0
    // ... (overlapped)
    
    // TMA load pattern:
    void producer_load(int k) {
        // TMA descriptor → shared memory
        // Uses cp_async_bulk (SM90 TMA instruction)
        tma_load(smem_A, gmem_A, descriptor_A, mbarrier[k]);
        tma_load(smem_B, gmem_B, descriptor_B, mbarrier[k]);
    }
    
    // Consumer compute:
    void consumer_compute(int k) {
        // Wait for current K tile
        mbarrier_wait(mbarrier[k]);
        
        // Load A, B from smem to registers
        // Using ldmatrix (SM80) or TMA (SM90)
        
        // Execute WGMMA
        // wgmma.mma_async.m64n8k16.f32.f16
        wgmma(smem_A[k], smem_B[k], accumulator);
    }
};
```

### SM100: `gemm/collective/sm100_mma_warpspecialized.hpp`

```cpp
// From: include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp

// SM100 (Blackwell) collective GEMM
// Uses new TMA features and MMA instructions
// Similar warp specialization as SM90

template <
    typename ElementA,
    typename LayoutA,
    typename ElementB,
    typename LayoutB,
    typename ElementAccumulator,
    typename TileShape,
    typename ClusterShape,
    int Stages,
    typename KernelSchedule
>
class Sm100MmaWarpspecialized {
    // SM100 adds:
    // - New MMA instructions (m64n8k32, m128n8k16)
    // - Enhanced TMA (multicast, barrier)
    // - Improved warp scheduling
    // - FP8 support with better throughput
    
    // Key instruction: mma.sync.aligned.m64n8k32.row.col.f32.f16.f16.f32
    // 4x larger K dimension than SM80's m16n8k16
};
```

---

## 3. Pipeline Management

### SM90 Pipeline: `pipeline/sm90_pipeline.hpp`

```cpp
// From: include/cutlass/pipeline/sm90_pipeline.hpp

// SM90 pipeline with mbarrier synchronization
// Uses hardware barriers for producer-consumer synchronization

class Sm90Pipeline {
    // mbarrier operations:
    // - arrive(group)  : Signal arrival (producer or consumer)
    // - wait()         : Wait for expected arrivals
    // - try_wait()     : Non-blocking wait check
    
    // Pipeline pattern:
    // 1. Initialize barriers
    for (int stage = 0; stage < Stages; stage++) {
        mbarrier[stage].init(producer_count, consumer_count);
    }
    
    // 2. Producer loop
    for (int k = 0; k < K_tiles; k++) {
        int stage = k % Stages;
        mbarrier[stage].arrive();  // Signal: tile ready
    }
    
    // 3. Consumer loop  
    for (int k = 0; k < K_tiles; k++) {
        int stage = k % Stages;
        mbarrier[stage].wait();    // Wait for tile
        // Compute on tile
        mbarrier[stage].arrive();  // Signal: tile consumed
    }
    
    // SM90 barrier semantics:
    // - arrive(producer_group): Increments producer count
    // - arrive(consumer_group): Increments consumer count
    // - wait(): Blocks until producer count = expected
    // - try_wait(): Returns true if producer count = expected
};
```

### Pipeline Stages

```cpp
// From: include/cutlass/pipeline/multi_stage.hpp

// Double buffering (Stages=2):
// Stage 0: Load K=0, Compute K=-1 (dummy)
// Stage 1: Load K=1, Compute K=0
// Stage 0: Load K=2, Compute K=1
// ...

// Triple buffering (Stages=3):
// Stage 0: Load K=0
// Stage 1: Load K=1
// Stage 2: Load K=2, Compute K=0
// Stage 0: Load K=3, Compute K=1
// ...

// Benefits:
// - Double: Hides global memory latency (2x overlap)
// - Triple: Better overlap, more shared memory usage
// - More stages: Diminishing returns, more shared memory
```

---

## 4. Complete GEMM Flow

### CUTLASS 2.x Flow

```
device::GemmUniversal
  → GemmUniversalAdapter::run()
    → Kernel launch: gemm_kernel<GemmUniversalKernel>
      → Grid: (ceil(N/TileN), ceil(M/TileM), batch_count)
      → Block: (32 * num_warps, 1, 1)
      
Inside kernel:
  1. Shared memory allocation (tile_A, tile_B)
  2. Threadblock GEMM: MmaMultistage
     a. Initialize pipeline (mbarrier)
     b. Main loop:
        - Issue cp.async for next K tile
        - Wait for current K tile
        - Warp GEMM: MmaTensorOp
          - Load A, B from smem (ldmatrix)
          - Execute mma.sync
          - Accumulate
     c. Final K tile
  3. Epilogue: EpilogueThreadblock
     a. Load accumulator from registers
     b. Apply linear combination (alpha * acc + beta * C)
     c. Write to global memory
```

### CUTLASS 3.x Flow

```
device::GemmUniversalAdapter
  → GemmUniversalAdapter::run()
    → Kernel launch: gemm_kernel<GemmUniversalKernel>
      → Grid: (ceil(N/TileN), ceil(M/TileM), batch_count)
      → Block: (num_threads, 1, 1)
      
Inside kernel:
  1. Shared memory allocation (tile_A, tile_B with swizzle)
  2. TMA descriptor creation (SM90)
  3. Collective GEMM: CollectiveMma
     a. Producer warps: Issue TMA loads
     b. Consumer warps: Execute WGMMA
     c. Pipeline: mbarrier synchronization
  4. Epilogue: CollectiveEpilogue
     a. Load accumulator from registers
     b. Apply epilogue functor
     c. Write to global memory (via TMA or global store)
```

---

## 5. Key Code Patterns

### Swizzle for Bank Conflicts

```cpp
// From: include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp

// Shared memory layout with swizzle
// Original: smem[row][col] → bank = (row * stride + col) % 32
// Swizzled: smem[row][col] → bank = swizzle(row * stride + col) % 32

// For SM90 WGMMA:
using SmemLayoutA = decltype(
    tile_to_shape(
        Layout<Shape<_128, _64>, Stride<_64, _1>>{},  // Base layout
        Layout<Shape<_64, _64>>{},                       // Tile shape
        Swizzle<3, 3, 3>{}));                            // 3-bit swizzle

// This ensures:
// - 32 banks (for 32-bit elements)
// - No bank conflicts during ldmatrix or wgmma
```

### Async Copy

```cpp
// From: include/cutlass/arch/copy_sm80.hpp

// cp.async pattern (SM80):
// 1. Issue: cp.async.ca.shared.global [smem], [gmem], 16
// 2. Commit: cp.async.commit_group
// 3. Wait: cp.async.wait_group <N>
// 4. Barrier: __syncthreads (or mbarrier)

// Example:
auto gmem_ptr = reinterpret_cast<uint128_t*>(ptr_A);
auto smem_ptr = reinterpret_cast<uint128_t*>(smem_A);

// Issue 4 loads
for (int i = 0; i < 4; i++) {
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr + i);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr + i));
}

// Commit and wait
asm volatile("cp.async.commit_group;\n");
asm volatile("cp.async.wait_group 0;\n");

// Barrier
__syncthreads();
```

### WGMMA (SM90)

```cpp
// From: include/cute/arch/mma_sm90.hpp

// WGMMA pattern (SM90):
// 1. Load A from smem to registers (via TMA or ldmatrix)
// 2. Load B from smem to registers (via TMA)
// 3. Execute wgmma.mma_async
// 4. Accumulate

// Example: m64n8k16 FP16 WGMMA
// wgmma.mma_async.m64n8k16.row.col.f32.f16.f16.f32
// - 128 threads (warp group)
// - Each thread: 2 A elements, 1 B element
// - Output: 128 accumulation elements

// Register layout:
// A: Each thread holds 2 × fp16 values (m16k16 across threads)
// B: Each thread holds 1 × fp16 value (n8k16 across threads)
// C: Each thread holds 4 × fp32 values (m16n8 across threads)
```

---

## 6. Tile Sizes Reference

| Architecture | MMA Instruction | Tile Shape | Notes |
|-------------|----------------|------------|-------|
| SM80 | m16n8k16 (FP16) | 128x128x64 | 8 warps, 2 stages |
| SM80 | m16n8k16 (FP16) | 256x128x64 | 16 warps, 2 stages |
| SM90 | m64n8k16 (FP16) | 128x128x64 | 4 warp groups, 4 stages |
| SM90 | m64n8k16 (FP16) | 256x128x64 | 8 warp groups, 4 stages |
| SM100 | m64n8k32 (FP16) | 128x128x128 | 4 warp groups, 4 stages |

---

## 7. Reference File Paths

| File | Description |
|------|-------------|
| `include/cutlass/gemm/device/gemm.h` | Legacy CUTLASS 2.x GEMM |
| `include/cutlass/gemm/device/gemm_universal.h` | CUTLASS 2.x universal GEMM |
| `include/cutlass/gemm/device/gemm_universal_adapter.h` | Unified adapter |
| `include/cutlass/gemm/kernel/default_gemm.h` | Default kernel |
| `include/cutlass/gemm/threadblock/mma_multistage.h` | Multi-stage threadblock MMA |
| `include/cutlass/gemm/warp/mma_tensor_op.h` | Warp-level MMA |
| `include/cutlass/gemm/collective/collective_builder.hpp` | 3.x builder |
| `include/cutlass/gemm/collective/sm80_mma_multistage.hpp` | SM80 collective |
| `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` | SM90 WGMMA |
| `include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp` | SM100 collective |
| `include/cutlass/pipeline/sm90_pipeline.hpp` | SM90 pipeline |
