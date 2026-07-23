AscendC Tensor API Detailed Guide
1. Tensor Construction

1.1 MakeTensor Function

Location: include/tensor_api/tensor/tensor.h

Template:

template <typename Iterator, typename... Args>
__aicore__ inline constexpr auto MakeTensor(const Iterator& iter, const Args&... args);

Parameters:

iter: Data pointer (Iterator type)
args: Additional arguments (layout, etc.)

Returns:

Tensor object

1.2 Tensor Examples

Example 1: Basic Tensor

auto tensor = Te::MakeTensor(data_ptr);

Example 2: Tensor with Layout

auto layout = Te::MakeLayout(Te::MakeShape(128, 128), Te::MakeStride(128, 1));
auto tensor = Te::MakeTensor(data_ptr, layout);

Example 3: Tensor from Another Tensor

auto new_tensor = Te::MakeTensor(old_tensor, new_layout);

2. Layout Construction

2.1 MakeLayout Function

Location: include/tensor_api/tensor/layout.h

Template:

template <typename T, typename U>
__aicore__ inline constexpr auto MakeLayout(const T& shape, const U& stride);

2.2 MakeShape Function

Template:

template <typename... Ts>
__aicore__ inline constexpr Shape<Ts...> MakeShape(const Ts&... t);

Example:

auto shape = Te::MakeShape(128, 128);  // 2D shape
auto shape = Te::MakeShape(128, 128, 32);  // 3D shape

2.3 MakeStride Function

Template:

template <typename... Ts>
__aicore__ inline constexpr Stride<Ts...> MakeStride(const Ts&... t);

Example:

auto stride = Te::MakeStride(128, 1);  // Row-major
auto stride = Te::MakeStride(1, 128);  // Column-major

2.4 MakeTile Function

Template:

template <typename... Ts>
__aicore__ inline constexpr Tile<Ts...> MakeTile(const Ts&... t);

Example:

auto tile = Te::MakeTile(128, 128, 32);  // Tile dimensions

2.5 MakeCoord Function

Template:

template <typename... Ts>
__aicore__ inline constexpr Coord<Ts...> MakeCoord(const Ts&... t);

Example:

auto coord = Te::MakeCoord(0, 0);  // 2D coordinate

3. Layout Operations

3.1 Cosize

Total number of elements in layout.

template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Cosize(const LayoutType& layout);

Example:

auto cosize = Te::Cosize(layout);  // Returns total elements

3.2 Rank

Number of dimensions in layout.

template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Rank(const LayoutType& layout);

Example:

auto rank = Te::Rank(layout);  // Returns number of dimensions

3.3 Size

Number of elements in specific dimension.

template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Size(const LayoutType& layout);

Example:

auto size_0 = Te::Size<0>(layout);  // Size of dimension 0

3.4 Capacity

Total memory capacity.

template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Capacity(const LayoutType& layout);

3.5 Select

Select sub-layout.

template <size_t... Is, typename LayoutType, typename Enable>
__aicore__ inline constexpr auto Select(const LayoutType& layout);

Example:

auto sub_layout = Te::Select<0>(layout);  // Select dimension 0

3.6 Crd2Idx

Convert coordinate to index.

template <typename T, typename Shape, typename Stride>
__aicore__ inline constexpr auto Crd2Idx(const T& coord, const Shape& shape, const Stride& stride);

Example:

auto index = Te::Crd2Idx(coord, shape, stride);

4. Copy Operations

4.1 Copy Function

Location: include/tensor_api/algorithm/copy.h

Basic Copy:

template <typename AtomType, typename DstTensor, typename SrcTensor>
__aicore__ inline void Copy(const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src);

Copy with Quantization:

template <typename AtomType, typename DstTensor, typename SrcTensor, typename QuantParam>
__aicore__ inline void Copy(
    const CopyAtom<AtomType>& atomCopy, const DstTensor& dst, const SrcTensor& src, const QuantParam& quant);

4.2 MakeCopy Function

Basic:

template <typename CopyOperationType>
__aicore__ inline constexpr auto MakeCopy(const CopyOperationType& copyOperation);

With Trait:

template <typename CopyOperationType, typename CopyTraitType>
__aicore__ inline constexpr auto MakeCopy(const CopyOperationType& copyOperation, const CopyTraitType& copyTrait);

4.3 Copy Examples

Example 1: Basic Copy

auto copy_atom = Te::MakeCopy(CopyOperation());
Te::Copy(copy_atom, dst_tensor, src_tensor);

Example 2: Copy with Quantization

auto quant = Te::MakeTensor(quant_data, quant_layout);
Te::Copy(copy_atom, dst_tensor, src_tensor, quant);

5. Mmad Operations

5.1 Mmad Function

Location: include/tensor_api/algorithm/mmad.h

Basic Mmad:

template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst, const FmTensor& fm, const FilterTensor& filter);

Mmad with Bias:

template <typename AtomType, typename DstTensor, typename FmTensor, typename FilterTensor, typename BiasTensor>
__aicore__ inline void Mmad(
    const MmadAtom<AtomType>& atomMmad, const DstTensor& dst, const FmTensor& fm, const FilterTensor& filter,
    const BiasTensor& bias);

5.2 MakeMmad Function

Basic:

template <typename MmadOperationType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation);

With Trait:

template <typename MmadOperationType, typename MmadTraitType>
__aicore__ inline constexpr auto MakeMmad(const MmadOperationType& mmadOperation, const MmadTraitType& mmadTrait);

5.3 Mmad Examples

Example 1: Basic Mmad

auto mmad_atom = Te::MakeMmad(MmadOperation());
Te::Mmad(mmad_atom, dst_tensor, fm_tensor, filter_tensor);

Example 2: Mmad with Bias

auto bias = Te::MakeTensor(bias_data, bias_layout);
Te::Mmad(mmad_atom, dst_tensor, fm_tensor, filter_tensor, bias);

6. Slice Operation

6.1 Slice Function

template <typename Tensor, typename Coord, typename Info>
__aicore__ inline constexpr decltype(auto) Slice(Tensor&& tensor, const Coord& coord, const Info& info);

Purpose:

Extract sub-tensor from tensor

Example:

auto coord = Te::MakeCoord(0, 0);
auto info = Te::MakeTile(64, 64);
auto sub_tensor = Te::Slice(tensor, coord, info);

7. Frame Layout

7.1 MakeFrameLayout Function

Basic:

template <typename LayoutPattern, typename TraitType, typename... Args>
__aicore__ inline constexpr decltype(auto) MakeFrameLayout(const Args&... args);

With C0 Element:

template <typename LayoutPattern, size_t C0Element, typename... Args>
__aicore__ inline constexpr decltype(auto) MakeFrameLayout(const Args&... args);

Purpose:

Create frame layout for specific hardware patterns

8. Squeeze Operation

8.1 Squeeze Function

Basic:

template <size_t... SqueezeDims, typename T, typename Enable>
__aicore__ inline constexpr auto Squeeze(const T& x);

With Pattern:

template <typename Pattern, typename T, typename Enable>
__aicore__ inline constexpr auto Squeeze(const T& x, const Pattern& pattern);

Purpose:

Remove dimensions from tensor

Example:

auto squeezed = Te::Squeeze<1>(tensor);  // Remove dimension 1

9. Tuple Operations

9.1 Get Function

template <size_t I, typename Tuple, typename Enable>
__aicore__ inline constexpr auto Get(Tuple&& t);

Purpose:

Get element from tuple

Example:

auto element = Te::Get<0>(tuple);  // Get first element

10. Advanced Examples

10.1 Complete Copy Example

// Create source tensor
auto src_layout = Te::MakeLayout(Te::MakeShape(128, 128), Te::MakeStride(128, 1));
auto src_tensor = Te::MakeTensor(src_data, src_layout);

// Create destination tensor
auto dst_layout = Te::MakeLayout(Te::MakeShape(128, 128), Te::MakeStride(128, 1));
auto dst_tensor = Te::MakeTensor(dst_data, dst_layout);

// Create copy atom
auto copy_atom = Te::MakeCopy(CopyOperation());

// Perform copy
Te::Copy(copy_atom, dst_tensor, src_tensor);

10.2 Complete Mmad Example

// Create matrices
auto fm_layout = Te::MakeLayout(Te::MakeShape(128, 64), Te::MakeStride(64, 1));
auto fm_tensor = Te::MakeTensor(fm_data, fm_layout);

auto filter_layout = Te::MakeLayout(Te::MakeShape(64, 128), Te::MakeStride(128, 1));
auto filter_tensor = Te::MakeTensor(filter_data, filter_layout);

auto dst_layout = Te::MakeLayout(Te::MakeShape(128, 128), Te::MakeStride(128, 1));
auto dst_tensor = Te::MakeTensor(dst_data, dst_layout);

// Create mmad atom
auto mmad_atom = Te::MakeMmad(MmadOperation());

// Perform matrix multiply
Te::Mmad(mmad_atom, dst_tensor, fm_tensor, filter_tensor);

11. Best Practices

11.1 Layout Design

Use appropriate stride for memory coalescing
Consider hardware constraints
Optimize for data reuse

11.2 Tensor Construction

Use correct data types
Match layout to hardware
Minimize memory allocation

11.3 Copy Optimization

Use vectorized copy
Overlap with computation
Minimize data movement

11.4 Mmad Optimization

Use appropriate tile sizes
Consider data types
Optimize for throughput

12. Expert Knowledge Summary

Tensor API provides:

Tensor construction (MakeTensor)
Layout algebra (MakeLayout, Shape, Stride)
Copy operations (Copy, MakeCopy)
Mmad operations (Mmad, MakeMmad)
Slice and Squeeze operations

A Tensor API expert should understand:

Tensor and Layout construction
Copy and Mmad operations
Memory hierarchy
Hardware-specific optimizations
Best practices for performance
