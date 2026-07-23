# Te Namespace API Deep Dive

> Namespace: `AscendC::Te` (aliased via `using namespace AscendC::Te`)
> Source: `include/tensor_api/` + `impl/tensor_api/`

---

## 1. Layout System

### 1.1 Core Types (`impl/tensor_api/tensor/layout_definition.h`)

```cpp
namespace Te {

// Type aliases (all are Std::tuple wrappers)
template <typename... Shapes>
using Shape = Std::tuple<Shapes...>;

template <typename... Strides>
using Stride = Std::tuple<Strides...>;

template <typename... Layouts>
using Tile = Std::tuple<Layouts...>;

template <typename... Coords>
using Coord = Std::tuple<Coords...>;

// Core Layout struct
template <typename T, typename U, typename Info = Std::ignore_t>
struct Layout : private Std::tuple<T, U> {
    static constexpr auto depth = NestingDepthV<T>;  // nesting depth of shape
    static constexpr auto rank = Std::tuple_size_v<T>; // number of top-level dims

    // Constructors
    __aicore__ inline constexpr Layout(const T& shape = {}, const U& stride = {});

    // Accessors
    template <size_t... I> __aicore__ inline constexpr decltype(auto) Shape();
    template <size_t... I> __aicore__ inline constexpr decltype(auto) Stride() const;

    // Coordinate to index mapping
    template <typename S>
    __aicore__ inline constexpr auto operator()(const S& coord) const;

    // Metrics
    template <size_t... I> __aicore__ inline constexpr decltype(auto) Rank() const;
    template <size_t... I> __aicore__ inline constexpr decltype(auto) Size() const;
    template <size_t... I> __aicore__ inline constexpr decltype(auto) Capacity() const;
};
} // namespace Te
```

### 1.2 Layout Construction Functions

**`MakeShape`** - Create shape tuples:
```cpp
auto s1 = MakeShape(4, 8);           // 2D: (4, 8)
auto s2 = MakeShape(4, 8, 16);       // 3D: (4, 8, 16)
auto s3 = MakeShape(MakeShape(2, 3), MakeShape(4, 5));  // Nested: ((2,3),(4,5))
auto s4 = MakeShape(Int<4>{}, Int<8>{});  // Compile-time constants
```

**`MakeStride`** - Create stride tuples:
```cpp
auto st1 = MakeStride(8, 1);         // Row-major for (4,8)
auto st2 = MakeStride(1, 4);         // Column-major for (4,8)
auto st3 = MakeStride(MakeStride(1, 8), MakeStride(2, 24));  // Nested strides
```

**`MakeLayout`** - Create layout from shape+stride or auto-stride:
```cpp
// Explicit stride
auto layout1 = MakeLayout(MakeShape(4, 8), MakeStride(8, 1));

// Auto stride (row-major for flat, recursive for nested)
auto layout2 = MakeLayout(MakeShape(4, 8));  // stride = (8, 1)
auto layout3 = MakeLayout(MakeShape(MakeShape(2, 3), MakeShape(4, 5)));
// stride = ((1, 8), (2, 24))
```

**`MakePatternLayout`** - Create layout with pattern tag:
```cpp
auto nzLayout = MakePatternLayout<NZLayoutPtn, LayoutTraitDefault<>>(
    MakeShape(MakeShape(16, 2), MakeShape(16, 3)),
    MakeStride(MakeStride(16, 256), MakeStride(1, 512)));
```

**`MakeCoord`, `MakeTile`** - Coordinate and tile construction:
```cpp
auto coord = MakeCoord(1, 2, 3);
auto tile = MakeTile(8, 16);
```

### 1.3 Layout Operations

```cpp
auto layout = MakeLayout(MakeShape(3, 4), MakeStride(7, 1));

// Metrics
Rank(layout);      // 2 (number of dimensions)
Size(layout);      // 12 (product of shape dims)
Capacity(layout);  // 21 (max index + 1)
Cosize(layout);    // same as Capacity for flat layouts
Coshape(layout);   // co-shape metric

// Coordinate to index
auto coord = MakeCoord(MakeCoord(1, 2), MakeCoord(3, 4));
auto idx = Crd2Idx(coord, layout.Shape(), layout.Stride());
// or equivalently: layout(coord)

// Select sub-layout
auto sub = Select<0>(layout);  // select first dimension

// Get element from tuple
Get<0>(layout.Shape());
Get<0, 0>(layout.Shape());  // nested access
```

### 1.4 Slice Operation

Extract a sub-tensor by specifying a coordinate and shape:

```cpp
auto tensor = MakeTensor(ptr, MakeLayout(MakeShape(100, 100), MakeStride(100, 1)));

// Slice from coord (10, 10) with shape (32, 32)
auto sub = tensor.Slice(MakeCoord(10, 10), MakeShape(32, 32));

// The Slice operation:
// 1. Offsets the engine pointer by layout(coord)
// 2. Creates a new layout with min(remaining, sliceShape)
auto subLayout = MakeSliceLayout(coord, layout, sliceShape);
```

Slice supports 3 modes:
1. **Same-shape slice**: Original shape depth == slice shape depth → `MakeSameShapeSliceLayout`
2. **Four-dim slice**: 4D layout, 2D slice → `MakeFourDimSliceLayout`
3. **Five-dim slice**: 5D layout, 3D slice → `MakeFiveDimSliceLayout`

### 1.5 Squeeze Operation

Remove size-1 dimensions:

**Mode 1 (by index):**
```cpp
auto layout = MakeLayout(MakeShape(_1{}, _4{}, _1{}));
auto squeezed = Squeeze<0, 2>(layout);  // Remove dims 0 and 2
// Result: rank 1, shape = (4,)
```

**Mode 2 (by pattern):**
```cpp
auto squeezed = Squeeze(layout, MakeCoord(_1{}, _, _1{}));
// _1{} marks squeeze, _ marks keep
// Result: same as mode 1
```

Key rules:
- Compile-time `Int<1>` → always squeezed
- Runtime value 1 → squeezed (trusts caller)
- Compile-time non-1 → kept (no error)
- Pattern is preserved through squeeze (NZLayoutPtn stays NZLayoutPtn)

### 1.6 Tuple Get Operations

```cpp
auto layout = MakeLayout(MakeShape(4, 8), MakeStride(8, 1));

// Get top-level elements
Get<0>(layout);       // shape element 0
Get<1>(layout);       // stride element 0

// Nested access
auto nested = MakeLayout(MakeShape(MakeShape(2, 3), MakeShape(4, 5)));
Get<0, 0>(nested.Shape());  // 2
Get<0, 1>(nested.Shape());  // 3
Get<1, 0>(nested.Shape());  // 4
Get<1, 1>(nested.Shape());  // 5
```

---

## 2. Layout Patterns

### 2.1 Pattern Tags (`impl/tensor_api/tensor/layout_pattern.h`)

| Pattern | Description | Shape Structure | Typical Use |
|---------|-------------|-----------------|-------------|
| `NDLayoutPtn` | Normal-Dense | `(M, N)` | GM data, UB data |
| `DNLayoutPtn` | Dense-Normal | `(M, N)` | Column-major GM |
| `NZLayoutPtn` | Normal-16x16 | `((16, ceil(M/16)), (C0, ceil(N/C0)))` | L0A, L1 (Cube input) |
| `ZNLayoutPtn` | 16x16-Normal | `((C0, ceil(M/C0)), (16, ceil(N/16)))` | L0B, L1 (Cube input) |
| `ZZLayoutPtn` | 16x16-16x16 | `((16, ceil(M/16)), (C0, ceil(N/C0)))` | L1 (alternate) |
| `NNLayoutPtn` | C0-C0 | `((C0, ceil(M/C0)), (16, ceil(N/16)))` | Scale layout |
| `NDExtLayoutPtn` | ND Extended | `((1, M), (1, N))` | GM with padding |
| `DNExtLayoutPtn` | DN Extended | `((1, M), (1, N))` | GM column-major |
| `ScaleANDLayoutPtn` | Scale A ND | `((1, M), (1, N))` | MX scale for A |
| `ScaleADNLayoutPtn` | Scale A DN | `((1, M), (C0, N/C0))` | MX scale for A |
| `ScaleBNDLayoutPtn` | Scale B ND | `((C0, M/C0), (1, N))` | MX scale for B |
| `ScaleBDNLayoutPtn` | Scale B DN | `((1, M), (1, N))` | MX scale for B |

### 2.2 Pattern Detection

```cpp
#include "impl/tensor_api/tensor/layout_pattern.h"

auto nzLayout = MakeFrameLayout<NZLayoutPtn>(32, 64);
static_assert(Std::is_same_v<GetLayoutPattern<decltype(nzLayout)>, NZLayoutPtn>);

auto ndLayout = MakeLayout(MakeShape(4, 5), MakeStride(5, 1));
static_assert(Std::is_same_v<GetLayoutPattern<decltype(ndLayout)>, NDLayoutPtn>);

// Invalid layouts get ignore_t pattern
auto invalid = MakeLayout(MakeShape(4, 5), MakeStride(4, 5));
static_assert(Std::is_same_v<GetLayoutPattern<decltype(invalid)>, Std::ignore_t>);
```

### 2.3 NZ Layout Structure

NZ (Normal-16x16) is the primary layout for Cube operations:

```
NZ Shape: ((16, M_blocks), (C0, N_blocks))
  where M_blocks = ceil(M / 16)
        C0 = 32 / sizeof(T)  (e.g., 16 for half, 8 for float)
        N_blocks = ceil(N / C0)

NZ Stride: ((C0, C0 * 16), (1, C0 * ceil_align(M, 16)))
```

Example for `half` (C0=16), M=32, N=48:
```
Shape: ((16, 2), (16, 3))
  → 2 M-blocks of 16 rows, 3 N-blocks of 16 columns

Stride: ((16, 256), (1, 512))
  → Within a 16x16 block: row stride=16, col stride=1
  → Between M-blocks: stride=256 (16*16)
  → Between N-blocks: stride=512 (256*2, aligned to 16*16*2)
```

---

## 3. Frame Layout

### 3.1 MakeFrameLayout

Creates hardware-friendly layouts with automatic shape/stride computation:

```cpp
// Auto-deduce trait from pattern
auto nzLayout = MakeFrameLayout<NZLayoutPtn>(M, N);
// Equivalent to: MakeNzFrameLayout::Make<LayoutTraitDefault<>>(M, N)

// Explicit data type
auto l1Layout = MakeFrameLayout<NZLayoutPtn, half>(M, N);
// C0 = 32 / sizeof(half) = 16

// With explicit C0
auto customLayout = MakeFrameLayout<NZLayoutPtn, LayoutTrait<half, Int<16>>>(M, N);

// Batched (3-arg form)
auto batchedLayout = MakeFrameLayout<NZLayoutPtn>(B, M, N);
// Shape: (B, ((16, M/16), (C0, N/C0)))
// Stride: (M*N, frameStride)
```

### 3.2 Frame Layout Builders

Each pattern has a corresponding builder:

```cpp
// NZ Frame Layout
struct MakeNzFrameLayout {
    template <typename TraitType, typename T, typename U>
    static auto Make(T row, U column);  // shape=((16,M/16),(C0,N/C0)), stride=((C0,C0*16),(1,C0*align(M,16)))

    template <typename TraitType, typename Batch, typename T, typename U>
    static auto Make(Batch batch, T row, U column);  // batched version
};

// ND Frame Layout
struct MakeNDFrameLayout {
    template <typename TraitType, typename T, typename U>
    static auto Make(T row, U column);  // shape=(row,col), stride=(col,1)
};

// ZN Frame Layout
struct MakeZnFrameLayout {
    template <typename TraitType, typename T, typename U>
    static auto Make(T row, U column);  // shape=((C0,M/C0),(16,N/16)), stride=((1,C0*align(N,16)),(C0,C0*16))
};

// DN Frame Layout
struct MakeDNFrameLayout {
    template <typename TraitType, typename T, typename U>
    static auto Make(T row, U column);  // shape=(row,col), stride=(1,row) [column-major]
};

// NDExt Frame Layout
struct MakeNDExtFrameLayout {
    template <typename TraitType, typename T, typename U>
    static auto Make(T row, U column);  // shape=((1,row),(1,col)), stride=((0,col),(0,1))
};

// DNExt Frame Layout
struct MakeDNExtFrameLayout {
    template <typename TraitType, typename T, typename U>
    static auto Make(T row, U column);  // shape=((1,row),(1,col)), stride=((0,1),(0,row))
};
```

### 3.3 LayoutTrait

Controls data type and C0 size:

```cpp
template <typename T = uint16_t, typename C0 = Int<C0_ELEMENT<T>>>
struct LayoutTrait {
    using type = T;
    static constexpr auto C0_ELEMENT = C0{};
};

// Default trait (uint16_t, C0=16)
using LayoutTraitDefault = LayoutTrait<>;

// Scale trait (fp8_e8m0_t, C0 = MX_SCALE_K0 / sizeof(fp8_e8m0_t))
struct LayoutTraitScale;

// FP4 trait (fp4x2_e2m1_t)
struct LayoutTraitFP4;
```

### 3.4 LayoutFormatSet

Maps patterns to their frame layout builders:

```cpp
using LayoutFormatSet = TupleMap<
    Std::tuple<NZLayoutPtn, MakeNzFrameLayout>,
    Std::tuple<NDLayoutPtn, MakeNDFrameLayout>,
    Std::tuple<DNLayoutPtn, MakeDNFrameLayout>,
    Std::tuple<NDExtLayoutPtn, MakeNDExtFrameLayout>,
    Std::tuple<DNExtLayoutPtn, MakeDNExtFrameLayout>,
    Std::tuple<NNLayoutPtn, MakeNnFrameLayout>,
    Std::tuple<ZZLayoutPtn, MakeZzFrameLayout>,
    Std::tuple<ZNLayoutPtn, MakeZnFrameLayout>,
    Std::tuple<ScaleANDLayoutPtn, MakeScaleANDFrameLayout>,
    Std::tuple<ScaleADNLayoutPtn, MakeScaleADNFrameLayout>,
    Std::tuple<ScaleBNDLayoutPtn, MakeScaleBNDFrameLayout>,
    Std::tuple<ScaleBDNLayoutPtn, MakeScaleBDNFrameLayout>
>;
```

---

## 4. Tensor

### 4.1 BaseTensor (`impl/tensor_api/tensor/tensor_impl.h`)

```cpp
namespace Te {
template <typename EngineType, typename LayoutType>
struct BaseTensor {
    using iterator = typename EngineType::iterator;
    using valueType = typename EngineType::valueType;
    using engineType = EngineType;
    using layoutType = LayoutType;

    static constexpr int rank = LayoutType::rank;

    // Accessors
    __aicore__ inline constexpr decltype(auto) Engine() const;
    __aicore__ inline constexpr decltype(auto) Layout() const;
    __aicore__ inline constexpr decltype(auto) Data() const;
    __aicore__ inline constexpr decltype(auto) Shape() const;
    __aicore__ inline constexpr decltype(auto) Stride() const;
    __aicore__ inline constexpr auto Size() const;
    __aicore__ inline constexpr auto Capacity() const;

    // Element access by coordinate
    template <typename Coord>
    __aicore__ inline constexpr decltype(auto) operator[](const Coord& coord);

    // Sub-tensor by coordinate (returns tensor at that position)
    template <typename Coord>
    __aicore__ inline constexpr decltype(auto) operator()(const Coord& coord);

    // Sub-tensor by coordinate + shape
    template <typename Coord, typename Info>
    __aicore__ inline constexpr decltype(auto) Slice(const Coord& coord, const Info& info);
};
} // namespace Te
```

### 4.2 GlobalTensor and LocalTensor

```cpp
namespace AscendC {

template <typename EngineType, typename LayoutType>
struct GlobalTensor<TensorAttribute<EngineType, LayoutType>> : public Te::BaseTensor<EngineType, LayoutType> {
    __aicore__ inline GlobalTensor() = default;
    __aicore__ inline constexpr void SetL2CacheHint(Te::CacheMode mode);
};

template <typename EngineType, typename LayoutType>
struct LocalTensor<TensorAttribute<EngineType, LayoutType>> : public Te::BaseTensor<EngineType, LayoutType> {
    __aicore__ inline LocalTensor() = default;
};

} // namespace AscendC
```

### 4.3 MakeTensor

```cpp
// From hardware pointer + layout
auto ptr = MakeMemPtr(gmPtr);
auto tensor = MakeTensor(ptr, MakeFrameLayout<NZLayoutPtn>(M, N));

// From hardware pointer + shape + stride
auto tensor2 = MakeTensor(ptr, MakeShape(M, N), MakeStride(N, 1));

// The MakeTensor function:
// 1. Wraps the pointer in a ViewEngine
// 2. Creates a Layout from the arguments
// 3. Returns GlobalTensor (for GM pointers) or LocalTensor (for other locations)
```

### 4.4 Location Tags

```cpp
namespace Location {
    struct GM;   // Global Memory
    struct UB;   // Unified Buffer
    struct L1;   // L1 Cache Buffer (cbuf)
    struct L0A;  // L0 Matrix A
    struct L0B;  // L0 Matrix B
    struct L0C;  // L0 Matrix C (accumulator)
}
```

---

## 5. Engine

### 5.1 ViewEngine (`impl/tensor_api/tensor/engine_impl.h`)

```cpp
namespace Te {
template <typename Iterator>
struct ViewEngine {
    using iterator = Iterator;
    using reference = typename IterRef<iterator>::type;
    using elementType = typename IterEle<iterator>::type;
    using valueType = typename IterVal<iterator>::type;

    __aicore__ inline constexpr iterator const& Begin() const;
    __aicore__ inline constexpr iterator& Begin();

    __aicore__ inline constexpr ViewEngine(iterator storage = {});
    __aicore__ inline constexpr ViewEngine(iterator storage, CacheMode mode);

    __aicore__ inline constexpr uint8_t GetCacheMode() const;
    __aicore__ inline constexpr void SetCacheMode(CacheMode mode);

    template <typename Index>
    __aicore__ inline constexpr ViewEngine operator+(const Index& i) const;

private:
    iterator storage;
    CacheMode mode = CacheMode::CACHE_MODE_NORMAL;
};
} // namespace Te
```

### 5.2 CacheMode

```cpp
enum class CacheMode : uint8_t {
    CACHE_MODE_NORMAL = 0,      // Default caching
    CACHE_MODE_DISABLE = 4,     // No caching (streaming)
    CACHE_MODE_LAST,            // Last access hint
    CACHE_MODE_PERSISTENT       // Persistent data
};
```

Usage:
```cpp
auto tensor = MakeTensor(gmPtr, layout);
tensor.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
```

---

## 6. Pointer System

### 6.1 HardwareMemPtr

```cpp
namespace Te {
template <typename PtrPattern, typename Pointer>
struct HardwareMemPtr : IterAdaptor<Pointer, HardwareMemPtr<PtrPattern, Pointer>> {
    using ptrPattern = PtrPattern;
};

// Type trait to extract location from pointer
template <typename T>
using GetMemLocation = typename T::iterator::ptrPattern;
} // namespace Te
```

### 6.2 IterAdaptor (CRTP base)

```cpp
namespace Te {
template <typename Iterator, typename DerivedType>
struct IterAdaptor {
    using iterator = Iterator;
    using reference = typename IterRef<iterator>::type;
    using valueType = typename IterVal<iterator>::type;

    __aicore__ inline constexpr IterAdaptor(iterator ptr = {});
    __aicore__ inline constexpr reference operator*() const;

    template <typename Index>
    __aicore__ inline constexpr reference operator[](const Index& i) const;

    template <typename Index>
    __aicore__ inline constexpr DerivedType operator+(const Index& i) const;

    __aicore__ inline constexpr DerivedType operator&(uint64_t mask) const;
    __aicore__ inline constexpr DerivedType operator|(uint64_t mask) const;

    __aicore__ inline constexpr iterator Get() const;

    // Comparison operators
    __aicore__ inline constexpr friend bool operator==(const DerivedType& x, const DerivedType& y);
    __aicore__ inline constexpr friend bool operator!=(const DerivedType& x, const DerivedType& y);
    __aicore__ inline constexpr friend bool operator<(const DerivedType& x, const DerivedType& y);
    // ... etc

private:
    // Index correction for B4 types (divides by 2)
    template <typename Index>
    __aicore__ inline constexpr Index IndexCorrect(const Index& i) const;

    iterator ptr;
};
} // namespace Te
```

### 6.3 MakeMemPtr Usage

```cpp
// From GM pointer
auto gmPtr = MakeMemPtr(gmArray);  // deduces Location::GM from __gm__ qualifier

// From UB pointer
auto ubPtr = MakeMemPtr(ubArray);  // deduces Location::UB from __ubuf__ qualifier

// From L1 pointer
auto l1Ptr = MakeMemPtr(l1Array);  // deduces Location::L1 from __cbuf__ qualifier

// From L0 pointers
auto l0APtr = MakeMemPtr(l0AArray);  // deduces Location::L0A from __ca__ qualifier
auto l0BPtr = MakeMemPtr(l0BArray);  // deduces Location::L0B from __cb__ qualifier
auto l0CPtr = MakeMemPtr(l0CArray);  // deduces Location::L0C from __cc__ qualifier

// Explicit location tag
auto gmPtr = MakeMemPtr<Location::GM>(rawPtr);
```

---

## 7. Complete Usage Example

```cpp
#include "tensor_api/tensor.h"

__aicore__ void kernel() {
    using namespace AscendC::Te;

    // 1. Create GM tensors
    __gm__ half gmA[M * K];
    __gm__ half gmB[K * N];
    __gm__ float gmC[M * N];

    auto ptrA = MakeMemPtr(gmA);
    auto ptrB = MakeMemPtr(gmB);
    auto ptrC = MakeMemPtr(gmC);

    auto gmATensor = MakeTensor(ptrA, MakeFrameLayout<NZLayoutPtn, half>(M, K));
    auto gmBTensor = MakeTensor(ptrB, MakeFrameLayout<ZNLayoutPtn, half>(K, N));
    auto gmCTensor = MakeTensor(ptrC, MakeFrameLayout<NZLayoutPtn, float>(M, N));

    // 2. Create L1 buffers
    __cbuf__ half l1A[M * K];
    __cbuf__ half l1B[K * N];
    auto l1APtr = MakeMemPtr(l1A);
    auto l1BPtr = MakeMemPtr(l1B);
    auto l1ATensor = MakeTensor(l1APtr, MakeFrameLayout<NZLayoutPtn, half>(M, K));
    auto l1BTensor = MakeTensor(l1BPtr, MakeFrameLayout<ZNLayoutPtn, half>(K, N));

    // 3. Create L0 buffers
    __ca__ half l0A[M * K];
    __cb__ half l0B[K * N];
    __cc__ float l0C[M * N];
    auto l0APtr = MakeMemPtr(l0A);
    auto l0BPtr = MakeMemPtr(l0B);
    auto l0CPtr = MakeMemPtr(l0C);
    auto l0ATensor = MakeTensor(l0APtr, MakeFrameLayout<NZLayoutPtn, half>(M, K));
    auto l0BTensor = MakeTensor(l0BPtr, MakeFrameLayout<ZNLayoutPtn, half>(K, N));
    auto l0CTensor = MakeTensor(l0CPtr, MakeFrameLayout<NZLayoutPtn, float>(M, N));

    // 4. Create copy atoms
    auto copyGM2L1 = MakeCopy(CopyGM2L1{}, CopyGM2L1TraitDefault{});
    auto copyL12L0A = MakeCopy(CopyL12L0A{}, CopyL12L0ATraitDefault{});
    auto copyL12L0B = MakeCopy(CopyL12L0B{}, CopyL12L0BTraitDefault{});
    auto copyL0C2GM = MakeCopy(CopyL0C2GM{}, CopyL0C2GMTraitDefault{});

    // 5. Create MMAD atom
    auto mmadAtom = MakeMmad(MmadOperation{}, MmadTraitDefault{});

    // 6. Data movement: GM → L1
    Copy(copyGM2L1, l1ATensor, gmATensor);
    Copy(copyGM2L1, l1BTensor, gmBTensor);

    // 7. Data movement: L1 → L0
    Copy(copyL12L0A, l0ATensor, l1ATensor);
    Copy(copyL12L0B, l0BTensor, l1BTensor);

    // 8. MMAD compute
    Mmad(mmadAtom, l0CTensor, l0ATensor, l0BTensor);

    // 9. Data movement: L0C → GM
    Copy(copyL0C2GM, gmCTensor, l0CTensor);
}
```
