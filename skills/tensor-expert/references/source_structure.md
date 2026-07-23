# AscendC Tensor API Source Map

> Source root: `source/ascendc/asc-devkit-master/`
> Namespace: `AscendC::Te`

## 1. Public Headers (`include/tensor_api/`)

### 1.1 Top-level Entry

```
include/tensor_api/
  tensor.h          # Main include, pulls in all sub-headers
```

`tensor.h` is the single entry point. Including it brings in:
- `tensor_api/algorithm/copy.h`
- `tensor_api/algorithm/mmad.h`
- `tensor_api/arch/arch.h`
- `tensor_api/atom/atom.h`
- `tensor_api/tensor/layout.h`
- `tensor_api/tensor/tensor.h`
- `tensor_api/tensor/pointer.h`
- `tensor_api/utils/utils.h`

Guard macro: `INCLUDE_TENSOR_API_TENSOR_H`. Cannot be used with `--enable-simt`.

### 1.2 Tensor Sub-headers (`include/tensor_api/tensor/`)

| File | Purpose | Key Declarations |
|------|---------|-----------------|
| `layout.h` | Layout construction API | `MakeLayout`, `MakeShape`, `MakeStride`, `MakeTile`, `MakeCoord`, `MakePatternLayout`, `MakeFrameLayout`, `Crd2Idx`, `Cosize`, `Rank`, `Size`, `Select`, `Capacity`, `Get`, `Slice`, `Squeeze` |
| `tensor.h` | Tensor construction API | `MakeTensor` |
| `pointer.h` | Memory pointer construction | `MakeMemPtr` (3 overloads) |

**`layout.h` API signatures:**
```cpp
// Layout construction
template <typename LayoutPattern, typename TraitType, typename ShapeType, typename StrideType>
__aicore__ inline constexpr auto MakePatternLayout(const ShapeType& shape, const StrideType& stride);

template <typename... Ts>
__aicore__ inline constexpr Shape<Ts...> MakeShape(const Ts&... t);

template <typename... Ts>
__aicore__ inline constexpr Stride<Ts...> MakeStride(const Ts&... t);

template <typename... Ts>
__aicore__ inline constexpr Tile<Ts...> MakeTile(const Ts&... t);

template <typename... Ts>
__aicore__ inline constexpr Coord<Ts...> MakeCoord(const Ts&... t);

// Layout from shape+stride or auto-strided from shape
template <typename T, typename U>
__aicore__ inline constexpr auto MakeLayout(const T& shape, const U& stride);
template <typename T>
__aicore__ inline constexpr auto MakeLayout(const T& shape);

// Frame layout (hardware-friendly)
template <typename LayoutPattern, typename TraitType, typename... Args>
__aicore__ inline constexpr decltype(auto) MakeFrameLayout(const Args&... args);

// Layout metrics
template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Cosize(const LayoutType& layout);
template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Rank(const LayoutType& layout);
template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Size(const LayoutType& layout);
template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Capacity(const LayoutType& layout);
template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Select(const LayoutType& layout);

// Coordinate to index
template <typename T, typename Shape, typename Stride>
__aicore__ inline constexpr auto Crd2Idx(const T& coord, const Shape& shape, const Stride& stride);

// Slice and Squeeze
template <typename Tensor, typename Coord, typename Info>
__aicore__ inline constexpr decltype(auto) Slice(Tensor&& tensor, const Coord& coord, const Info& info);

template <size_t... SqueezeDims, typename T, typename Enable>
__aicore__ inline constexpr auto Squeeze(const T& x);

template <typename Pattern, typename T, typename Enable>
__aicore__ inline constexpr auto Squeeze(const T& x, const Pattern& pattern);
```

**`tensor.h` API signatures:**
```cpp
template <typename Iterator, typename... Args>
__aicore__ inline constexpr auto MakeTensor(const Iterator& iter, const Args&... args);
```

**`pointer.h` API signatures:**
```cpp
// From address (typed)
template <typename PtrPattern, typename DataType, typename Addr, EnableMakePtrByTrait<PtrPattern, Addr> Enable>
__aicore__ inline auto MakeMemPtr(Addr addr);

// From iterator (hardware pointer)
template <typename PtrPattern, typename Iterator, EnableMakeHardwarePtr<PtrPattern, Iterator> Enable>
__aicore__ inline constexpr auto MakeMemPtr(Iterator iterator);

// Auto-deduce from iterator
template <typename Iterator, EnableMakePtrByIter<Iterator> Enable>
__aicore__ inline constexpr auto MakeMemPtr(Iterator iterator);
```

### 1.3 Algorithm Sub-headers (`include/tensor_api/algorithm/`)

| File | Purpose | Key Declarations |
|------|---------|-----------------|
| `copy.h` | Copy algorithm API | `Copy` (with atom), `Copy` (with quant), `MakeCopy` (2 overloads) |
| `mmad.h` | Matrix multiplication API | `Mmad` (with atom, with bias), `MakeMmad` (2 overloads) |

**`copy.h` API signatures:**
```cpp
template <typename AtomType, typename DstTensor, typename SrcTensor>
__aicore__ inline void Copy(const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src);

template <typename AtomType, typename DstTensor, typename SrcTensor, typename QuantParam,
    Std::enable_if_t<IsCopyQuantParamV<QuantParam>, int> Enable>
__aicore__ inline void Copy(const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src, const QuantParam& quant);

template <typename CopyOperationType>
__aicore__ inline constexpr auto MakeCopy(const CopyOperationType& copyOperation);

template <typename CopyOperationType, typename CopyTraitType>
__aicore__ inline constexpr auto MakeCopy(const CopyOperationType& copyOperation, const CopyTraitType& copyTrait);
```

**`mmad.h` API signatures:**
```cpp
template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor>
__aicore__ inline void Mmad(const MmadAtom<AtomType>& atomMmad, const DstTensor& dst, const FmTensor& fm, const FilterTensor& filter);

template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor, typename BiasTensor,
    Std::enable_if_t<IsAttrTensorV<BiasTensor>, int> Enable>
__aicore__ inline void Mmad(const MmadAtom<AtomType>& atomMmad, const DstTensor& dst, const FmTensor& fm, const FilterTensor& filter, const BiasTensor& bias);

template <typename MmadOperationType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation);

template <typename MmadOperationType, typename MmadTraitType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation, const MmadTraitType& mmadTrait);
```

### 1.4 Arch Sub-headers (`include/tensor_api/arch/`)

| File | Purpose | Key Declarations |
|------|---------|-----------------|
| `arch.h` | Aggregates all arch ops | Includes `cube/mmad_op.h`, `cube/copy_op.h`, `vector/copy_op.h` |
| `cube/copy_op.h` | Cube copy operation tags | `CopyGM2L1`, `CopyL12UB`, `CopyL12L0B`, `CopyL12L0A`, `CopyL12L0ScaleA`, `CopyL12L0ScaleB`, `CopyL12FB`, `CopyL12BT`, `CopyL0C2GM`, `CopyL0C2GMWith`, `CopyL0C2UB`, `CopyL0C2UBWith` |
| `cube/mmad_op.h` | MMAD operation tags | `MmadTraitDefault`, `MmadOperation` |
| `vector/copy_op.h` | Vector copy operation tags | `CopyGM2UB`, `CopyUB2L1`, `CopyUB2GM` |

All are empty structs serving as type tags.

### 1.5 Atom Sub-headers (`include/tensor_api/atom/`)

| File | Purpose | Key Declarations |
|------|---------|-----------------|
| `atom.h` | Aggregates atoms | Includes `cube/copy_atom.h`, `cube/mmad_atom.h` |
| `cube/copy_atom.h` | CopyAtom template | `CopyTraits<CopyOperation, ...>`, `CopyAtom<Args...>`, `CopyAtom<CopyOperation>`, `CopyAtom<CopyTraits<Args...>>` |
| `cube/mmad_atom.h` | MmadAtom template | `MmadTraits<MmadOperation, ...>`, `MmadAtom<Args...>`, `MmadAtom<MmadOperation>`, `MmadAtom<MmadTraits<MmadOperation, Args...>>` |

### 1.6 Utils (`include/tensor_api/utils/`)

| File | Purpose | Key Declarations |
|------|---------|-----------------|
| `utils.h` | Enums and params | `CacheMode`, `MmadType`, `MmadTrait`, `MmadParams`, `RoundMode`, `DualDstMode`, `FixpipeParams` |

**`utils.h` key types:**
```cpp
enum class CacheMode : uint8_t {
    CACHE_MODE_NORMAL = 0,
    CACHE_MODE_DISABLE = 4,
    CACHE_MODE_LAST,
    CACHE_MODE_PERSISTENT
};

enum class MmadType : uint8_t { NORMAL = 0, MX = 1 };

struct MmadTrait {
    int32_t fmOffset = 0;
    bool kDirectionAlign = false;
    bool cmatrixSource = false;
    bool disableGemv = true;
    MmadType mmadType = MmadType::NORMAL;
};

struct MmadParams {
    uint16_t m = 0;
    uint16_t n = 0;
    uint16_t k = 0;
    uint8_t unitFlag = 0;
    bool cmatrixInitVal = false;
};

enum class RoundMode : uint8_t { DEFAULT = 0, HYBRID };
enum DualDstMode : uint8_t { DUAL_DST_DISABLE = 0, DUAL_DST_SPLIT_M, DUAL_DST_SPLIT_N };

struct FixpipeParams {
    uint8_t unitFlag = 0;
    bool subBlockId = false;
};
```

---

## 2. Implementation Headers (`impl/tensor_api/`)

### 2.1 Tensor Implementation (`impl/tensor_api/tensor/`)

| File | Purpose |
|------|---------|
| `layout_definition.h` | Core `Layout<T,U,S>` struct, `Shape`, `Stride`, `Tile`, `Coord` type aliases, `IsLayout`, `GetLayoutPattern`, `GetLayoutTrait` |
| `layout_pattern.h` | Layout pattern tags: `ZNLayoutPtn`, `ZZLayoutPtn`, `NNLayoutPtn`, `NZLayoutPtn`, `NDLayoutPtn`, `DNLayoutPtn`, `NDExtLayoutPtn`, `DNExtLayoutPtn`, `ScaleANDLayoutPtn`, `ScaleADNLayoutPtn`, `ScaleBNDLayoutPtn`, `ScaleBDNLayoutPtn`. Frame layout builders: `MakeNzFrameLayout`, `MakeNDExtFrameLayout`, `MakeNDFrameLayout`, `MakeZnFrameLayout`, `MakeDNFrameLayout`, `MakeDNExtFrameLayout`, `MakeZzFrameLayout`, `MakeNnFrameLayout`, `MakeScaleANDFrameLayout`, `MakeScaleADNFrameLayout`, `MakeScaleBNDFrameLayout`, `MakeScaleBDNFrameLayout` |
| `layout_frame.h` | `LayoutFormatSet` (pattern→builder map), `LayoutTrait<T,C0>`, `LayoutTraitDefault`, `LayoutTraitScale`, `LayoutTraitFP4`, `FormatTraitSet`, `TraitConversion`, `MakeFrameLayout`, `FrameLayoutFormat` |
| `layout_impl.h` | Layout operations: `MakeCoordLayout`, `MakeSlicePatternLayout`, `MakeSliceLayout` (3 overloads), `RemoveBatchDim`, `SqueezeLayout` (2 modes), `MakeSqueezedLayout` |
| `layout_method.h` | Low-level layout helpers |
| `layout_fractal.h` | Fractal layout construction (`MakeFractalShape`) |
| `layout_infer.h` | Layout inference utilities |
| `layout_size.h` | `Coshape`, `Cosize`, `GetCapacity` |
| `tensor_impl.h` | `BaseTensor<Engine,Layout>`, `GlobalTensor`, `LocalTensor`, `MakeTensor`, `MakeSingleBatchSubTensor`, `Squeeze` (2 modes), `IsAttrTensor` |
| `engine_impl.h` | `ViewEngine<Iterator>`, `ConstViewEngine<Iterator>` |
| `pointer_mem_impl.h` | `HardwareMemPtr<PtrPattern,Pointer>`, `GetMemLocation`, `IsHardwareMem`, `IsHardwareMemPtr` |
| `pointer_adaptor_impl.h` | `IterAdaptor<Iterator,DerivedType>` (CRTP base for typed pointers) |
| `pointer_pattern.h` | Pointer pattern helpers and SFINAE traits |
| `coord_index.h` | Coordinate index utilities |
| `tuple_impl.h` | Tuple utilities (wraps internal Std::tuple) |

### 2.2 Algorithm Implementation (`impl/tensor_api/algorithm/`)

| File | Purpose |
|------|---------|
| `copy_impl.h` | `Copy` function implementations, `MakeCopy` implementations, `IsQuantScalarV`, `IsCopyQuantParamV` |
| `mmad_impl.h` | `Mmad` function implementations, `MakeMmad` implementations |
| `experiment/` | Experimental/advanced transform implementations |

### 2.3 Atom Implementation (`impl/tensor_api/atom/`)

| File | Purpose |
|------|---------|
| `copy_atom_impl.h` | `CopyAtom<CopyTraits<Args...>>` with `Call()` and `with()` methods |
| `copy_traits_impl.h` | `CopyTraits` base template with `CopyUnpack` and `with` |
| `mmad_atom_impl.h` | `MmadAtom<MmadTraits<...>>` with `Call()` and `with()` methods |
| `mmad_traits_impl.h` | `MmadTraits` base template with `MmadUnpack` and `with` |

**CopyAtom specializations (`impl/tensor_api/atom/cube/`):**
| File | Specialization |
|------|---------------|
| `copy_gm2l1.h` | `CopyTraits<CopyGM2L1>`, `CopyTraits<CopyGM2L1, Traits>` |
| `copy_l12l0a.h` | `CopyTraits<CopyL12L0A>`, `CopyTraits<CopyL12L0A, Traits>` |
| `copy_l12l0b.h` | `CopyTraits<CopyL12L0B>`, `CopyTraits<CopyL12L0B, Traits>` |
| `copy_l12ub.h` | `CopyTraits<CopyL12UB>` |
| `copy_l0c2gm.h` | `CopyTraits<CopyL0C2GM>`, `CopyTraits<CopyL0C2GMWith, TraitStruct>` (with FixpipeParams) |
| `copy_l0c2ub.h` | `CopyTraits<CopyL0C2UB>`, `CopyTraits<CopyL0C2UBWith, TraitStruct>` |
| `copy_l12bt.h` | `CopyTraits<CopyL12BT>` |
| `copy_l12fb.h` | `CopyTraits<CopyL12FB>` |
| `copy_l12l0scalea.h` | `CopyTraits<CopyL12L0ScaleA>` |
| `copy_l12l0scaleb.h` | `CopyTraits<CopyL12L0ScaleB>` |
| `mmad.h` | `MmadTraits<MmadOpWith, MmadTraitsType>`, `MmadTraits<MmadOperation, MmadTraitsType>` |

**CopyAtom specializations (`impl/tensor_api/atom/vector/`):**
| File | Specialization |
|------|---------------|
| `copy_gm2ub.h` | `CopyTraits<CopyGM2UB>` |
| `copy_ub2gm.h` | `CopyTraits<CopyUB2GM>` |
| `copy_ub2l1.h` | `CopyTraits<CopyUB2L1>` |

### 2.4 Arch Implementation (`impl/tensor_api/arch/`)

**Cube arch (`impl/tensor_api/arch/cube/`):**
| Directory | Purpose |
|-----------|---------|
| `gm_to_l1/` | GM→L1 copy implementation (ND2NZ, DN2NZ, align, etc.) |
| `l1_to_l0a/` | L1→L0A copy implementation |
| `l1_to_l0b/` | L1→L0B copy implementation |
| `l1_to_l0scalea/` | L1→L0 ScaleA copy |
| `l1_to_l0scaleb/` | L1→L0 ScaleB copy |
| `l1_to_ub/` | L1→UB copy |
| `l1_to_fb/` | L1→FixBuf copy |
| `l1_to_bt/` | L1→BiasBuf copy |
| `l0c_to_gm/` | L0C→GM copy (fixpipe) |
| `l0c_to_ub/` | L0C→UB copy |
| `mmad/` | Matrix multiply-accumulate implementation |
| `utils/` | Cube arch utilities |

**Vector arch (`impl/tensor_api/arch/vector/`):**
| Directory | Purpose |
|-----------|---------|
| `gm_to_ub/` | GM→UB copy implementation |
| `ub_to_gm/` | UB→GM copy implementation |
| `ub_to_l1/` | UB→L1 copy implementation |
| `unary/` | Unary vector operations |
| `binary/` | Binary vector operations |
| `binary_scalar/` | Binary scalar operations |
| `cast/` | Type cast operations |
| `transform/` | Transform operations |
| `axpy/` | AXPY operation |
| `dual/` | Dual destination operations |
| `utils/` | Vector arch utilities |

### 2.5 Utils Implementation (`impl/tensor_api/utils/`)

| File | Purpose |
|------|---------|
| `utils_impl.h` | Core utilities, type traits, `Std` namespace wrappers |
| `constant_impl.h` | Constants (`_0`, `_1`, `_2`, `_4`, `_5`, `_8`, `_16`, `_32`, `_64`, etc.) |
| `int_impl.h` | `Std::Int<N>` integral constant template |
| `location_impl.h` | Location tags: `Location::GM`, `Location::UB`, `Location::L1`, `Location::L0A`, `Location::L0B`, `Location::L0C` |
| `macro_impl.h` | Internal macros |
| `extra_impl.h` | Extra utilities |
| `map_impl.h` | `TupleMap` for pattern→builder mapping |

---

## 3. Tests (`tests/api/tensor_api/`)

### 3.1 Basic Structure Tests (`tests/api/tensor_api/basic_struct/`)

| Directory | Files | Purpose |
|-----------|-------|---------|
| `layout/` | `test_tensor_api_layout.cpp`, `test_tensor_api_metrics.cpp`, `test_tensor_api_get.cpp`, `test_tensor_api_frame.cpp`, `test_tensor_api_select.cpp`, `test_tensor_api_squeeze.cpp` | Layout construction, metrics, pattern detection, squeeze |
| `pointer/` | `test_tensor_api_pointer*.cpp` | Pointer construction and operations |
| `tensor/` | `test_tensor_api_tensor*.cpp` | Tensor construction and operations |

### 3.2 NPU Arch 3510 Tests (`tests/api/tensor_api/npu_arch_3510/`)

**AIC tests (`aic/`):**
| File | Purpose |
|------|---------|
| `test_tensor_api_gm2l1.cpp` | GM→L1 copy (ND2ND, ND2NZ, ND2ZN, DN2NZ, DN2ZN, NZ2NZ, ZN2ZN, batched) |
| `test_tensor_api_l0c2gm.cpp` | L0C→GM copy |
| `test_tensor_api_l0c2ub.cpp` | L0C→UB copy |
| `test_tensor_api_l12bt.cpp` | L1→BiasBuf copy |
| `test_tensor_api_l12fb.cpp` | L1→FixBuf copy |
| `test_tensor_api_l12l0a.cpp` | L1→L0A copy |
| `test_tensor_api_l12l0b.cpp` | L1→L0B copy |
| `test_tensor_api_l12l0scalea.cpp` | L1→L0 ScaleA copy |
| `test_tensor_api_l12l0scaleb.cpp` | L1→L0 ScaleB copy |
| `test_tensor_api_l12ub.cpp` | L1→UB copy |
| `test_tensor_api_mmad.cpp` | Matrix multiply-accumulate |
| `test_tensor_api_mmad_bias.cpp` | MMAD with bias |

**AIV tests (`aiv/`):**
Vector unit tests for GM→UB, UB→GM, UB→L1 operations.

---

## 4. Examples (`examples/01_simd_cpp_api/`)

### 4.1 Data Movement Examples (`03_basic_api/00_data_movement/`)

| Directory | Purpose |
|-----------|---------|
| `copy_in_tensor_api/` | Full matmul using Tensor API (GM→L1→L0A/L0B→Mmad→L0C→GM) |
| `copy_out_tensor_api/` | Data movement out using Tensor API |
| `data_copy_gm2l1/` | Basic GM→L1 copy |
| `data_copy_gm2ub_nddma/` | GM→UB via NDDMA |
| `data_copy_gm2ub_slice/` | GM→UB with slicing |
| `data_copy_l0c2gm/` | L0C→GM copy |
| `data_copy_pad_gm2ub_ub2gm/` | Padded GM→UB copy |
| `data_copy_ub2l1/` | UB→L1 copy |
| `copy_ub2ub/` | UB→UB copy |
| `broadcast_ub2l0c/` | Broadcast UB→L0C |

### 4.2 Advanced API Examples (`04_advanced_api/00_matmul/`)

Over 40 matmul variants including: `matmul/`, `matmul_quant/`, `matmul_splitk/`, `matmul_splitm/`, `batch_matmul/`, `matmul_fp8/`, `matmul_int4/`, `matmul_l0cache/`, `matmul_l2cache/`, `matmul_tscm/`, `matmul_mx/`, etc.

---

## 5. Include Dependency Tree

```
tensor.h
├── algorithm/copy.h          → impl/algorithm/copy_impl.h
│   └── impl/atom/copy_atom_impl.h
│       ├── impl/atom/cube/copy_gm2l1.h
│       ├── impl/atom/cube/copy_l12l0a.h
│       ├── impl/atom/cube/copy_l12l0b.h
│       ├── impl/atom/cube/copy_l0c2gm.h
│       ├── impl/atom/cube/copy_l0c2ub.h
│       ├── impl/atom/cube/copy_l12ub.h
│       ├── impl/atom/cube/copy_l12bt.h
│       ├── impl/atom/cube/copy_l12fb.h
│       ├── impl/atom/cube/copy_l12l0scalea.h
│       ├── impl/atom/cube/copy_l12l0scaleb.h
│       ├── impl/atom/vector/copy_gm2ub.h
│       ├── impl/atom/vector/copy_ub2gm.h
│       └── impl/atom/vector/copy_ub2l1.h
├── algorithm/mmad.h          → impl/algorithm/mmad_impl.h
│   └── impl/atom/mmad_atom_impl.h
│       └── impl/atom/cube/mmad.h
├── arch/arch.h
│   ├── arch/cube/mmad_op.h
│   ├── arch/cube/copy_op.h
│   └── arch/vector/copy_op.h
├── atom/atom.h
│   ├── atom/cube/copy_atom.h  → impl/atom/copy_atom_impl.h
│   └── atom/cube/mmad_atom.h  → impl/atom/mmad_atom_impl.h
├── tensor/layout.h            → impl/tensor/layout_impl.h
│   ├── impl/tensor/layout_method.h
│   ├── impl/tensor/coord_index.h
│   ├── impl/tensor/layout_fractal.h
│   ├── impl/tensor/layout_frame.h
│   │   └── impl/tensor/layout_pattern.h
│   └── impl/tensor/layout_infer.h
├── tensor/tensor.h            → impl/tensor/tensor_impl.h
│   ├── impl/tensor/layout_impl.h (→ above)
│   ├── impl/tensor/engine_impl.h
│   └── impl/tensor/pointer_pattern.h
├── tensor/pointer.h           → impl/tensor/pointer_pattern.h
│   └── impl/tensor/pointer_mem_impl.h
│       └── impl/tensor/pointer_adaptor_impl.h
└── utils/utils.h              → impl/utils/utils_impl.h
    ├── impl/utils/constant_impl.h
    ├── impl/utils/int_impl.h
    ├── impl/utils/location_impl.h
    ├── impl/utils/macro_impl.h
    ├── impl/utils/extra_impl.h
    └── impl/utils/map_impl.h
```
