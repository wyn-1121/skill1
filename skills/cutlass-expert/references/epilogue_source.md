# Epilogue Source Analysis

## Overview

Epilogues in CUTLASS handle the post-GEMM computation: applying bias, activation functions, and writing results to global memory. This document analyzes epilogue implementations across CUTLASS versions.

---

## 1. Thread Epilogue (`epilogue/thread/`)

### Linear Combination: `epilogue/thread/linear_combination.h`

```cpp
// From: include/cutlass/epilogue/thread/linear_combination.h

// Thread-level epilogue: C = alpha * accumulator + beta * source
// Applied per-thread (element-wise)

template <
    typename ElementOutput,
    int Count,                  // Number of elements per thread
    typename ElementAccumulator,
    typename ElementCompute = float
>
class LinearCombination {
public:
    // Output: alpha * accumulator + beta * source
    // If source is null: alpha * accumulator
    
    CUTLASS_DEVICE
    void operator()(
        ElementOutput *ptr_output,
        ElementAccumulator const *accumulator,
        ElementOutput const *ptr_source) {
        
        // Per-element computation:
        for (int i = 0; i < Count; i++) {
            ElementCompute scaled_accum = 
                alpha_ * static_cast<ElementCompute>(accumulator[i]);
            
            if (ptr_source) {
                scaled_accum += beta_ * 
                    static_cast<ElementCompute>(ptr_source[i]);
            }
            
            ptr_output[i] = 
                static_cast<ElementOutput>(scaled_accum);
        }
    }
    
private:
    ElementCompute alpha_;
    ElementCompute beta_;
};
```

### With Activation Functions

```cpp
// From: include/cutlass/epilogue/thread/linear_combination_relu.h

// LinearCombinationRelu: C = ReLU(alpha * accumulator + beta * source)

template <
    typename ElementOutput,
    int Count,
    typename ElementAccumulator,
    typename ElementCompute = float
>
class LinearCombinationRelu {
public:
    CUTLASS_DEVICE
    void operator()(
        ElementOutput *ptr_output,
        ElementAccumulator const *accumulator,
        ElementOutput const *ptr_source) {
        
        for (int i = 0; i < Count; i++) {
            ElementCompute scaled_accum = 
                alpha_ * static_cast<ElementCompute>(accumulator[i]);
            
            if (ptr_source) {
                scaled_accum += beta_ * 
                    static_cast<ElementCompute>(ptr_source[i]);
            }
            
            // ReLU activation
            ElementCompute activated = 
                (scaled_accum > ElementCompute(0)) ? 
                scaled_accum : ElementCompute(0);
            
            ptr_output[i] = static_cast<ElementOutput>(activated);
        }
    }
};

// Similar patterns for:
// - LinearCombinationClamp: Clamp output to [min, max]
// - LinearCombinationGelu: Apply GELU activation
// - LinearCombinationSigmoid: Apply sigmoid activation
// - LinearCombinationTanh: Apply tanh activation
```

### Available Activation Epilogues

| Class | Function | Formula |
|-------|----------|---------|
| `LinearCombination` | Identity | α*acc + β*C |
| `LinearCombinationRelu` | ReLU | max(0, α*acc + β*C) |
| `LinearCombinationClamp` | Clamp | clamp(α*acc + β*C, min, max) |
| `LinearCombinationGelu` | GELU | gelu(α*acc + β*C) |
| `LinearCombinationSigmoid` | Sigmoid | σ(α*acc + β*C) |
| `LinearCombinationTanh` | Tanh | tanh(α*acc + β*C) |

---

## 2. Threadblock Epilogue (`epilogue/threadblock/`)

### Main Epilogue: `epilogue/threadblock/epilogue.h`

```cpp
// From: include/cutlass/epilogue/threadblock/epilogue.h

// Threadblock-level epilogue
// Manages shared memory, thread distribution, and output writes

template <
    typename Shape_,
    typename WarpMmaShape_,
    typename ThreadBlockEpilogue_,
    typename OutputTileIterator_,
    typename AccumulatorTileIterator_,
    int FragmentSize = 4
>
class Epilogue {
public:
    using Shape = Shape_;
    using WarpMmaShape = WarpMmaShape_;
    using ElementOutput = typename OutputTileIterator::Element;
    using ElementAccumulator = typename AccumulatorTileIterator::Element;
    
    struct SharedStorage {
        // Shared memory for epilogue (if needed)
        // - For activation functions that need shared memory
        // - For reduction operations
    };
    
    CUTLASS_DEVICE
    Epilogue(
        SharedStorage &shared_storage,
        int thread_idx,
        int warp_idx,
        int lane_idx) {
        // Initialize iterators for this thread
        // - OutputTileIterator: Writes to global memory
        // - AccumulatorTileIterator: Reads from accumulator registers
    }
    
    CUTLASS_DEVICE
    void operator()(
        ThreadBlockEpilogue const &epilogue,
        OutputTileIterator output_iterator,
        AccumulatorTileIterator accumulator_iterator,
        ElementOutput const *ptr_C = nullptr,
        ElementOutput *ptr_D = nullptr) {
        
        // 1. Load accumulator tile from registers
        typename AccumulatorTileIterator::Fragment accum_fragment;
        accumulator_iterator.load(accum_fragment);
        
        // 2. Apply epilogue functor (alpha*acc + beta*C)
        typename OutputTileIterator::Fragment output_fragment;
        epilogue.thread_epilogue(
            output_fragment,
            accum_fragment,
            ptr_C);
        
        // 3. Store to global memory
        output_iterator.store(output_fragment);
    }
};
```

### Predicated Tile Iterator: `epilogue/threadblock/predicated_tile_iterator.h`

```cpp
// From: include/cutlass/epilogue/threadblock/predicated_tile_iterator.h

// Predicated tile iterator for epilogue
// Handles boundary conditions (non-multiple-of-tile sizes)

template <
    typename ThreadMap_,
    typename Element_,
    int Alignment = sizeof_bits<Element_>::value
>
class PredicatedTileIterator {
public:
    // Thread map defines which threads handle which elements
    using ThreadMap = ThreadMap_;
    
    // Predicate: whether this thread's element is in bounds
    CUTLASS_DEVICE
    bool predicate(int row, int col) {
        return row < M_ && col < N_;
    }
    
    // Store with predicate
    CUTLASS_DEVICE
    void store(
        Fragment const &fragment,
        int row,
        int col) {
        if (predicate(row, col)) {
            // Compute physical address
            int64_t offset = 
                static_cast<int64_t>(row) * ldm_ + col;
            
            // Write element
            ptr_[offset] = fragment.element;
        }
    }
    
    // Increment to next tile
    CUTLASS_DEVICE
    void advance(int tiles_m, int tiles_n) {
        ptr_ += tiles_m * tile_m_ * ldm_ + 
                tiles_n * tile_n_;
    }
};
```

### Shared Memory Iterator: `epilogue/threadblock/shared_memory_iterator.h`

```cpp
// From: include/cutlass/epilogue/threadblock/shared_memory_iterator.h

// Shared memory iterator for epilogue
// Used when epilogue needs shared memory (e.g., reduction)

template <
    typename Element_,
    int Alignment = sizeof_bits<Element_>::value
>
class SharedMemoryIterator {
public:
    // Load from shared memory
    CUTLASS_DEVICE
    void load(Fragment &fragment) {
        // Read from smem pointer
        fragment = *smem_ptr_;
    }
    
    // Store to shared memory
    CUTLASS_DEVICE
    void store(Fragment const &fragment) {
        *smem_ptr_ = fragment;
    }
    
    // Advance
    CUTLASS_DEVICE
    void advance(int offset) {
        smem_ptr_ += offset;
    }
};
```

---

## 3. Visitor Pattern Epilogue (`epilogue/threadblock/epilogue_with_visitor.h`)

```cpp
// From: include/cutlass/epilogue/threadblock/epilogue_with_visitor.h

// Visitor-pattern epilogue
// Allows composable epilogue operations

// Concept: Epilogue Visitor
// A visitor is a callable that:
// 1. Receives accumulator fragment
// 2. Applies transformation
// 3. Returns output fragment

// Example: ReLU visitor
struct ReLUVisitor {
    template <typename Element>
    CUTLASS_DEVICE
    Element operator()(Element x) const {
        return (x > Element(0)) ? x : Element(0);
    }
};

// Example: Scale + Bias visitor
struct ScaleBiasVisitor {
    float scale;
    float bias;
    
    template <typename Element>
    CUTLASS_DEVICE
    Element operator()(Element x) const {
        return static_cast<Element>(
            scale * static_cast<float>(x) + bias);
    }
};

// Chaining visitors
// C = ReLU(alpha * acc + bias)
struct FusedEpilogueVisitor {
    float alpha;
    float bias;
    
    template <typename Element>
    CUTLASS_DEVICE
    Element operator()(Element accum) const {
        // Step 1: Scale
        float scaled = alpha * static_cast<float>(accum);
        
        // Step 2: Bias
        float biased = scaled + bias;
        
        // Step 3: ReLU
        return static_cast<Element>(
            (biased > 0.0f) ? biased : 0.0f);
    }
};

// Using with epilogue
template <
    typename EpilogueVisitor,
    typename OutputIterator,
    typename AccumulatorIterator
>
CUTLASS_DEVICE
void epilogue_with_visitor(
    EpilogueVisitor visitor,
    OutputIterator output,
    AccumulatorIterator accum) {
    
    typename AccumulatorIterator::Fragment acc_fragment;
    accum.load(acc_fragment);
    
    typename OutputIterator::Fragment out_fragment;
    for (int i = 0; i < acc_fragment.num_elements; i++) {
        out_fragment[i] = visitor(acc_fragment[i]);
    }
    
    output.store(out_fragment);
}
```

---

## 4. Collective Epilogue (`epilogue/collective/`)

### Universal Epilogue: `epilogue/collective/epilogue_universal.hpp`

```cpp
// From: include/cutlass/epilogue/collective/epilogue_universal.hpp

// CUTLASS 3.x collective epilogue
// Works with collective GEMM abstractions

template <
    typename TileShape,
    typename ElementAccumulator,
    typename ElementOutput,
    typename LayoutOutput,
    typename EpilogueFunctor,
    typename CopyOpGlobal,
    typename SmemLayoutAtom,
    typename Swizzle
>
class CollectiveEpilogue {
    // Collective epilogue:
    // 1. Load accumulator from registers
    // 2. Apply epilogue functor (linear combination, activation)
    // 3. Write to shared memory (if needed)
    // 4. Write to global memory via TMA or global store
    
    struct SharedStorage {
        // Shared memory for epilogue
        // - Output tile: (TileM, TileN)
        // - Swizzled for bank conflict avoidance
        cute::uint128_t smem_output[TileM][TileN / 128];
    };
    
    CUTLASS_DEVICE
    void operator()(
        SharedStorage &smem,
        int thread_idx,
        OutputTileIterator output,
        AccumulatorIterator accum,
        ElementAccumulator const alpha,
        ElementAccumulator const beta,
        void *ptr_C) {
        
        // 1. Load accumulator
        typename AccumulatorIterator::Fragment acc_frag;
        accum.load(acc_frag);
        
        // 2. Apply epilogue functor
        typename OutputIterator::Fragment out_frag;
        epilogue_functor_(out_frag, acc_frag, alpha, beta, ptr_C);
        
        // 3. Store to shared memory
        // (if epilogue needs smem, e.g., for TMA output)
        store_to_shared(smem, out_frag);
        
        // 4. Write to global memory
        // Option A: Global store (SM80)
        output.store(out_frag);
        
        // Option B: TMA store (SM90)
        tma_store(smem, output_descriptor);
    }
};
```

### Default Epilogue: `epilogue/collective/default_epilogue.hpp`

```cpp
// From: include/cutlass/epilogue/collective/default_epilogue.hpp

// Auto-configured epilogue
// Selects best epilogue based on architecture and types

template <
    typename ElementAccumulator,
    typename ElementOutput,
    typename LayoutOutput,
    typename TileShape,
    typename EpilogueSchedule
>
struct DefaultEpilogue {
    // Schedule types:
    // - Sm80EpilogueSchedule: SM80 global store
    // - Sm90EpilogueSchedule: SM90 TMA store
    // - Sm100EpilogueSchedule: SM100 enhanced store
    
    using CollectiveEpilogue = typename CollectiveEpilogueBuilder<
        ElementAccumulator,
        ElementOutput,
        LayoutOutput,
        TileShape,
        EpilogueSchedule
    >::CollectiveEpilogue;
};
```

---

## 5. Fusion Patterns (`epilogue/fusion/`)

```cpp
// From: include/cutlass/epilogue/fusion/activation_function.h

// Fused activation functions for epilogue
// Applied after linear combination

// Pattern 1: Fused ReLU
struct FusedRelu {
    CUTLASS_DEVICE
    float operator()(float x) const {
        return (x > 0.0f) ? x : 0.0f;
    }
};

// Pattern 2: Fused GELU
struct FusedGelu {
    CUTLASS_DEVICE
    float operator()(float x) const {
        // GELU approximation: x * 0.5 * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
        float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
        return x * 0.5f * (1.0f + tanhf(inner));
    }
};

// Pattern 3: Fused Softmax (requires reduction)
struct FusedSoftmax {
    // Note: Full softmax requires row-wise reduction
    // Typically done in separate kernel or with shared memory reduction
    
    CUTLASS_DEVICE
    float operator()(float x, float max_val, float sum_exp) const {
        return expf(x - max_val) / sum_exp;
    }
};

// Pattern 4: Fused LayerNorm (requires reduction)
struct FusedLayerNorm {
    CUTLASS_DEVICE
    float operator()(float x, float mean, float rstd) const {
        return (x - mean) * rstd;
    }
};
```

### Fused Epilogue Examples

```cpp
// From: include/cutlass/epilogue/fusion/

// C = ReLU(alpha * acc + bias)
// Implementation:
// 1. Load accumulator
// 2. Scale by alpha
// 3. Add bias (broadcast)
// 4. Apply ReLU
// 5. Store

// C = Softmax(alpha * acc)
// Implementation:
// 1. Load accumulator
// 2. Scale by alpha
// 3. Row-wise reduction (max, sum of exp)
// 4. Normalize
// 5. Store

// C = LayerNorm(alpha * acc + bias, gamma, beta)
// Implementation:
// 1. Load accumulator
// 2. Scale by alpha, add bias
// 3. Row-wise reduction (mean, variance)
// 4. Normalize: (x - mean) * rstd
// 5. Scale by gamma, add beta
// 6. Store
```

---

## 6. Complete Epilogue Flow

### CUTLASS 2.x Epilogue

```
Threadblock Epilogue (epilogue.h):
  1. Initialize output iterator (predicated)
  2. Initialize accumulator iterator
  3. For each output tile:
     a. Load accumulator fragment from registers
     b. Apply thread epilogue (linear_combination.h):
        - output = alpha * accumulator + beta * source
     c. Store to global memory (via predicated iterator)
  
  Key files:
  - epilogue/threadblock/epilogue.h
  - epilogue/thread/linear_combination.h
  - epilogue/threadblock/predicated_tile_iterator.h
```

### CUTLASS 3.x Epilogue

```
Collective Epilogue (epilogue_universal.hpp):
  1. Load accumulator from registers
  2. Apply epilogue functor:
     - Linear combination: alpha * acc + beta * source
     - Activation: ReLU, GELU, etc.
  3. Write to shared memory (if TMA output)
  4. Write to global memory:
     - SM80: Global store
     - SM90: TMA store
  
  Key files:
  - epilogue/collective/epilogue_universal.hpp
  - epilogue/collective/default_epilogue.hpp
```

---

## 7. Thread Distribution in Epilogue

```
Threadblock (128 threads, 4 warps):
  ┌─────────────────────────────────────────┐
  │  Warp 0  │  Warp 1  │  Warp 2  │  Warp 3  │
  │ (0-31)   │ (32-63)  │ (64-95)  │ (96-127) │
  └─────────────────────────────────────────┘
  
Each thread handles a tile of output:
  - Thread 0: rows [0, stride_m), cols [0, stride_n)
  - Thread 1: rows [0, stride_m), cols [stride_n, 2*stride_n)
  - ...
  
Example (128x128 tile, 32x32 thread map):
  - 32 threads in M dimension: each handles 4 rows (128/32=4)
  - 4 threads in N dimension: each handles 8 cols (128/4=32? No, 32/4=8)
  
Actually, with 128 threads:
  - 32 rows, 4 cols per thread
  - Total: 32*4 = 128 threads ✓
  - Each thread writes 4*8 = 32 elements (if output tile is 128x32)
```

---

## 8. Reference File Paths

| File | Description |
|------|-------------|
| `include/cutlass/epilogue/thread/linear_combination.h` | Basic linear combination |
| `include/cutlass/epilogue/thread/linear_combination_relu.h` | ReLU activation |
| `include/cutlass/epilogue/thread/linear_combination_clamp.h` | Clamp activation |
| `include/cutlass/epilogue/thread/linear_combination_gelu.h` | GELU activation |
| `include/cutlass/epilogue/threadblock/epilogue.h` | Threadblock epilogue |
| `include/cutlass/epilogue/threadblock/epilogue_with_visitor.h` | Visitor pattern |
| `include/cutlass/epilogue/threadblock/predicated_tile_iterator.h` | Predicated access |
| `include/cutlass/epilogue/threadblock/shared_memory_iterator.h` | Shared memory |
| `include/cutlass/epilogue/collective/epilogue_universal.hpp` | 3.x universal |
| `include/cutlass/epilogue/collective/default_epilogue.hpp` | Auto-configured |
| `include/cutlass/epilogue/fusion/activation_function.h` | Fused activations |
