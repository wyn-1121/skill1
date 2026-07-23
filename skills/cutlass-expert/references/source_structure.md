# CUTLASS Source Code Structure Map

## Overview

CUTLASS (CUDA Templates for Linear Algebra Subroutines) is NVIDIA's open-source library for high-performance dense linear algebra on GPUs. This document maps the complete source hierarchy.

**Root**: `/Users/wyn/kernel-agent/source/cutlass/`

---

## Top-Level Directory Layout

```
cutlass/
├── include/
│   ├── cutlass/          # Core CUTLASS headers (C++ templates)
│   └── cute/             # CuTe (Core Templates) library
├── tools/
│   ├── profiler/         # CUTLASS profiler & benchmarks
│   └── library/          # CUTLASS library for CUTLASSFunc
├── examples/             # 00-95 numbered examples
├── test/                 # Unit tests
├── media/                # Documentation images
├── python/               # Python bindings
└── CMakeLists.txt        # Root build file (1215 lines)
```

---

## include/cutlass/ Hierarchy

### `cutlass/` Root Files
- **`cutlass.h`** - Master include, defines `CUTLASS_VERSION`, arch tags, common macros
- **`layout/`** - Layout classes (see below)
- **`gemm/`** - GEMM operations (see below)
- **`epilogue/`** - Epilogue operations (see below)
- **`conv/`** - Convolution operations
- **`pipeline/`** - Pipeline orchestration for multistage kernels
- **`reduction/`** - Reduction operations
- **`transform/`** - Data transformations (pack_gemm, threadmap)
- **`detail/`** - Implementation details

### `cutlass/arch/` - Architecture Tags & Intrinsics
```
arch/
├── arch.h                    # Arch tags: ArchTag, Sm80, Sm90, Sm100
├── sm80.h                    # SM80 intrinsics wrapper
├── sm90.h                    # SM90 intrinsics wrapper (wgmma, tma)
├── sm100.h                   # SM100 intrinsics wrapper
├──mma_sm80.h                 # mma.sync.* for SM80
├── mma_sm90.h                # wgmma for SM90
├── mma_sm100.h               # SM100 matrix multiply
├── memory_alignment.h        # Alignment constants
├── predication.h             # Predicate computation
└── instructions.h            # PTX instruction wrappers
```

### `cutlass/layout/` - Memory Layouts
```
layout/
├── matrix.h                   # RowMajor, ColumnMajor, RowMajorInterleaved
├── pitch_linear.h             # PitchLinear (pitch, contiguous stride)
├── tensor_op_multiplicand_sm80.h  # SM80 threadblock layouts
├── tile_iterator.h            # Tile iteration patterns
├── crosswise.h                # Crosswise swizzle layouts
└── punnet_square.h            # Punnet square for tiling
```

**Key patterns**:
- `layout::RowMajor` - Standard row-major (fast dim = cols)
- `layout::ColumnMajor` - Standard column-major (fast dim = rows)
- `layout::PitchLinear` - Generalized 2D layout (contiguous, strided)
- `layout::ColumnMajorTensorOpMultiplicandCongruous` - SM80 tensor core layouts

### `cutlass/gemm/` - GEMM Operations
```
gemm/
├── gemm.h                     # Basic GEMM traits
├── gemm_shape.h               # GemmShape<M, N, K>
├── device/
│   ├── gemm.h                 # Legacy CUTLASS 2.x GEMM (SimpleGemm)
│   ├── gemm_universal.h       # CUTLASS 2.x universal GEMM (GemmUniversalMode)
│   ├── gemm_universal_adapter.h  # Unified adapter for all GEMM flavors
│   └── default_gemm.h         # Auto-selects best GEMM config
├── kernel/
│   ├── default_gemm.h         # Default kernel (multi-stage)
│   ├── gemm_multistage.h      # Multi-stage kernel
│   └── gemm_pipelined.h       # Pipelined kernel
├── threadblock/
│   ├── mma_multistage.h       # Multi-stage threadblock-level GEMM
│   ├── mma_pipelined.h        # Pipelined threadblock GEMM
│   ├── mma_single_stage.h     # Single-stage threadblock GEMM
│   ├── mma_traits.h           # Thread-level GEMM traits
│   ├── mma_planar_complex.h   # Planar complex GEMM
│   ├── thread_mma.h           # Thread-level GEMM (warp inner loop)
│   └── iterator_thread.h      # Thread-level tile iterator
├── warp/
│   ├── default_mma.h          # Warp-level GEMM (MmaSm80)
│   ├── mma_tensor_op.h        # Warp-level Tensor Core GEMM
│   └── warp_level_gemm.h      # Warp GEMM traits
└── collective/
    ├── collective_builder.hpp # CUTLASS 3.x builder pattern
    ├── collective_gemm.hpp    # Collective GEMM abstraction
    ├── sm80_mma_multistage.hpp       # SM80 collective MMA
    ├── sm90_mma_tma_gmma_ss_warpspecialized.hpp  # SM90 WGMMA
    └── sm100_mma_warpspecialized.hpp  # SM100 collective MMA
```

**GEMM flow (CUTLASS 2.x)**:
```
device::GemmUniversal
  → kernel::DefaultGemm
    → threadblock::MmaMultistage (main loop)
      → warp::MmaTensorOp (inner loop)
        → arch::Mma (PTX mma.sync)
```

**GEMM flow (CUTLASS 3.x)**:
```
CollectiveBuilder::build()
  → CollectiveMmainloop (e.g., Sm90MmaTmaGmmaSsWarpspecialized)
    → CUTE: TiledMma + shared memory
  → Epilogue
```

### `cutlass/epilogue/` - Epilogue Operations
```
epilogue/
├── thread/
│   ├── linear_combination.h          # Basic linear combination
│   ├── linear_combination_relu.h     # Linear + ReLU
│   ├── linear_combination_clamp.h    # Linear + clamp
│   └── linear_combination_gelu.h     # Linear + GELU
├── threadblock/
│   ├── epilogue.h                    # Threadblock epilogue
│   ├── epilogue_with_visitor.h       # Visitor-pattern epilogue
│   ├── predicated_tile_iterator.h    # Predicated memory access
│   └── shared_memory_iterator.h      # Shared memory read
├── collective/
│   ├── epilogue_universal.hpp        # CUTLASS 3.x epilogue
│   └── default_epilogue.hpp          # Auto-configured epilogue
└── fusion/
    ├── activation_function.h         # Fused activation functions
    └── epilogue_with_relu.h          # Fused ReLU epilogue
```

### `cutlass/conv/` - Convolution Operations
```
conv/
├── convolution.h                     # Convolution traits
├── device/
│   ├── implicit_gemm_convolution.h   # Implicit GEMM conv
│   └── direct_convolution.h          # Direct convolution
├── kernel/
│   └── implicit_gemm_convolution.h   # Conv kernel
└── threadblock/
    └── implicit_gemm_pipelined.h     # Pipelined conv
```

### `cutlass/pipeline/` - Pipeline Management
```
pipeline/
├── pipeline.hpp              # Generic pipeline
├── async_pipeline.hpp        # Async pipeline with barriers
├── single_stage.hpp          # Single-stage pipeline
├── multi_stage.hpp           # Multi-stage (double/triple buffer)
└── sm90_pipeline.hpp         # SM90 TMA pipeline (see gemm_source.md)
```

### `cutlass/transform/` - Data Transformations
```
transform/
├── pack_gemm_with_reduction.h    # Pack for GEMM + reduction
├── thread_map.h                   # Thread-level data distribution
├── threadblock_iterator.h         # Threadblock tile iteration
└── predicated_tile_iterator.h     # Predicated tile access
```

---

## include/cute/ Hierarchy (CuTe Library)

**CuTe** is CUTLASS's core tensor abstraction library. It is the foundation for CUTLASS 3.x kernels.

```
cute/
├── cute.hpp                    # Master include
├── layout.hpp                  # Layout<Shape, Stride> (1931 lines)
├── tensor.hpp                  # Tensor<Engine, Layout> (alias)
├── tensor_impl.hpp             # Tensor implementation (Engine, Layout)
├── make_tensor.hpp             # make_tensor() factory functions
├── atom/
│   ├── mma_atom.hpp            # MMA atom (thread-level MMA)
│   ├── copy_atom.hpp           # Copy atom (thread-level copy)
│   └── partitioner.hpp         # Tiled partitioning (TiledMma, TiledCopy)
├── arch/
│   ├── arch.h                  # Arch tags for CuTe
│   ├── mma_sm80.hpp            # SM80 mma.sync atoms
│   ├── mma_sm90.hpp            # SM90 wgmma atoms
│   ├── mma_sm100.hpp           # SM100 atoms
│   ├── copy_sm80.hpp           # SM80 cp.async atoms
│   ├── copy_sm90.hpp           # SM90 TMA copy atoms
│   └── copy_sm100.hpp          # SM100 copy atoms
├── algorithm/
│   ├── gemm.hpp                # GEMM algorithms (thread, warp, cooperative)
│   ├── copy.hpp                # Copy algorithms
│   └── reduce.hpp              # Reduction algorithms
├── swizzle.hpp                 # Bank conflict swizzle (Swizzle<B,M,S>)
├── matrix_shape.hpp            # MatrixShape<M, N, K>
├── coordinate.hpp              # Coord, Coor, Shape
├── stride.hpp                  # Stride, make_stride
├── layout.hpp                  # Layout algebra (compose, complement, divide, product)
└── numeric.hpp                 # Type traits, saturate_cast
```

**Key CuTe concepts**:
- `Layout<Shape, Stride>` - Every memory access is a Layout
- `TiledMma` - Distributes MMA across warps/threads
- `TiledCopy` - Distributes copy across warps/threads
- `Swizzle<B,M,S>` - Bank conflict avoidance

---

## tools/ Directory

### tools/profiler/
- **`main.cpp`** - Profiler entry point
- **`cutlass_profiler.h`** - Profiler CLI parser
- **`GemmOperationProfiler.h`** - GEMM benchmarking
- **`ConvolutionOperationProfiler.h`** - Conv benchmarking
- **`performance_result.h`** - Result storage

### tools/library/
- **`cutlass_library.h`** - Library interface (C API)
- **`library_internal.h`** - Internal library helpers
- **`manifest.h`** - Kernel manifest registration
- **`GemmOperationProfiler.h`** - GEMM kernel catalog

---

## examples/ Directory

Examples are numbered 00-95, with architecture-specific subdirectories:

```
examples/
├── 00_basic_gemm/                   # Simplest CUTLASS 2.x GEMM
├── 01_cutlass_utilities/            # CUTLASS utility functions
├── 02_gemm_splitk/                  # Split-K GEMM
├── 03_gemm_streamk/                 # Stream-K GEMM
├── 04_gemm_with_broadcast/          # GEMM + bias broadcast
├── 05_gemm_with_epilogue/           # Custom epilogue
├── 06_splitK_gemm/                  # Split-K variant
├── 07_gemm_strided_batched/         # Batched GEMM
├── 08_tiled_gemm/                   # Tiled GEMM (manual)
├── 11_gemm_with_fused_bias/         # Fused bias epilogue
├── 13_tensorop_gemm/                # Tensor Core GEMM
├── 15_gemm_with_relu/               # ReLU fusion
├── 18_gemm_f16_sm80/                # FP16 SM80 GEMM
├── 22_simple_gemm_with_cutlass_api/ # Using CUTLASS API
├── 27_gemm_layernorm/               # GEMM + LayerNorm
├── 35_gemm_softmax/                 # GEMM + Softmax (Flash-like)
├── 40_cutlass_py/                   # Python bindings
├── 41_fused_multi_head_attention/   # Flash Attention (full impl)
├── 48_hopper_warp_specialized_gemm/ # SM90 WGMMA GEMM
├── 50_hopper_gemm_with_tma/         # SM90 TMA GEMM
├── 51_hopper_gemm_tma_multicast/    # SM90 multicast
├── 52_hopper_grouped_gemm/          # SM90 grouped GEMM
├── 53_hopper_gemm_permute/          # SM90 permute
├── 54_hopper_gemm_universal/        # SM90 universal GEMM
├── 55_hopper_gemm_streamk/          # SM90 stream-K
├── 56_hopper_gemm_splitk/           # SM90 split-K
├── 57_hopper_gemm_fp8/              # SM90 FP8 GEMM
├── 58_hopper_grouped_gemm_tma/      # SM90 grouped TMA GEMM
├── 60_hopper_gemm_3x/               # SM90 3x API
├── 70_blackwell_gemm/               # SM100 GEMM
├── 71_blackwell_gemm_tma/           # SM100 TMA GEMM
├── 80_tensorop_gemm/                # SM80 Tensor Op GEMM
├── 81_tensorop_grouped_gemm/        # SM80 grouped GEMM
├── 90_tensorop_gemm_f16/            # SM80 FP16 Tensor Op
├── 91_tensorop_gemm_tf32/           # SM80 TF32 Tensor Op
└── 95_tensorop_gemm_planar_complex/ # Planar complex GEMM
```

---

## Key Cross-References

| Concept | CUTLASS 2.x Location | CUTLASS 3.x Location |
|---------|---------------------|---------------------|
| GEMM kernel | `gemm/kernel/gemm_multistage.h` | `gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp` |
| Threadblock MMA | `gemm/threadblock/mma_multistage.h` | `gemm/collective/sm80_mma_multistage.hpp` |
| Warp MMA | `gemm/warp/mma_tensor_op.h` | CuTe `TiledMma` |
| Epilogue | `epilogue/threadblock/epilogue.h` | `epilogue/collective/epilogue_universal.hpp` |
| Pipeline | `pipeline/multi_stage.hpp` | `pipeline/sm90_pipeline.hpp` |
| Device launcher | `gemm/device/gemm_universal.h` | `gemm/device/gemm_universal_adapter.h` |
| Data layout | `layout/pitch_linear.h` | `cute::Layout` |

---

## File Size Reference (approximate lines)

| File | Lines | Description |
|------|-------|-------------|
| `include/cutlass/layout/` | ~5000 total | All layout headers |
| `include/cutlass/gemm/` | ~15000 total | GEMM abstractions |
| `include/cutlass/epilogue/` | ~8000 total | Epilogue abstractions |
| `include/cutlass/arch/` | ~3000 total | Architecture intrinsics |
| `include/cute/layout.hpp` | 1931 | Layout algebra core |
| `include/cute/tensor_impl.hpp` | ~800 | Tensor implementation |
| `CMakeLists.txt` | 1215 | Build system |
| `examples/41_fused_multi_head_attention/` | ~2000 | Flash Attention impl |
