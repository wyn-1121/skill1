/*
 * AscendC Layout Template
 * ========================
 * 
 * This template provides examples of different layout configurations.
 * Choose the appropriate layout for your data access patterns.
 */

#include "tensor_api/tensor.h"

using namespace AscendC;
using namespace Te;

// ============================================================================
// Basic Layouts
// ============================================================================

// 1. Row-Major Layout
// A[i][j] = base + i * N + j
// stride = (N, 1)
auto row_major_layout = MakeLayout(
    MakeShape(128, 128),
    MakeStride(128, 1)
);

// 2. Column-Major Layout
// A[i][j] = base + i + j * M
// stride = (1, M)
auto col_major_layout = MakeLayout(
    MakeShape(128, 128),
    MakeStride(1, 128)
);

// 3. Batched Layout
// A[b][i][j] = base + b * M * N + i * N + j
auto batched_layout = MakeLayout(
    MakeShape(4, 128, 128),
    MakeStride(128 * 128, 128, 1)
);

// ============================================================================
// Advanced Layouts
// ============================================================================

// 4. Tiled Layout
// Useful for tiling operations
auto tiled_layout = MakeLayout(
    MakeShape(8, 8, 16, 16),  // Tile shape
    MakeStride(16, 1, 128, 8)  // Stride within tiles
);

// 5. Swizzled Layout
// Avoids bank conflicts in shared memory
// Example: XOR swizzle
auto swizzled_layout = MakeLayout(
    MakeShape(128, 128),
    MakeStride(128, 1)
);

// 6. Padded Layout
// Adds padding to avoid bank conflicts
auto padded_layout = MakeLayout(
    MakeShape(128, 128),
    MakeStride(129, 1)  // 129 instead of 128 for padding
);

// ============================================================================
// Layout Operations
// ============================================================================

void layout_operations() {
    auto layout = MakeLayout(
        MakeShape(128, 128),
        MakeStride(128, 1)
    );
    
    // Get layout properties
    auto cosize = Cosize(layout);      // Total elements
    auto rank = Rank(layout);          // Number of dimensions
    auto size_0 = Size<0>(layout);     // Size of dimension 0
    auto size_1 = Size<1>(layout);     // Size of dimension 1
    auto capacity = Capacity(layout);  // Total memory capacity
    
    // Coordinate to index conversion
    auto coord = MakeCoord(10, 20);
    auto index = Crd2Idx(coord, MakeShape(128, 128), MakeStride(128, 1));
    
    // Select sub-layout
    auto sub_layout = Select<0>(layout);  // Select first dimension
    
    std::cout << "Cosize: " << cosize << std::endl;
    std::cout << "Rank: " << rank << std::endl;
    std::cout << "Size<0>: " << size_0 << std::endl;
    std::cout << "Size<1>: " << size_1 << std::endl;
    std::cout << "Capacity: " << capacity << std::endl;
    std::cout << "Index(10,20): " << index << std::endl;
}

// ============================================================================
// Layout with Tensor
// ============================================================================

void layout_with_tensor() {
    // Create layout
    auto layout = MakeLayout(
        MakeShape(128, 128),
        MakeStride(128, 1)
    );
    
    // Allocate memory
    float data[128 * 128];
    
    // Create tensor with layout
    auto tensor = MakeTensor(data, layout);
    
    // Create sub-tensor using Slice
    auto coord = MakeCoord(0, 0);
    auto tile_info = MakeTile(64, 64);
    auto sub_tensor = Slice(tensor, coord, tile_info);
    
    // The sub_tensor represents a 64x64 tile
}

// ============================================================================
// Layout for Specific Hardware
// ============================================================================

// Layout for Cube Unit (matrix multiply)
auto cube_layout_a = MakeLayout(
    MakeShape(16, 16),  // 16x16 matrix
    MakeStride(16, 1)
);

auto cube_layout_b = MakeLayout(
    MakeShape(16, 16),
    MakeStride(16, 1)
);

auto cube_layout_c = MakeLayout(
    MakeShape(16, 16),
    MakeStride(16, 1)
);

// Layout for Vector Unit (element-wise)
auto vector_layout = MakeLayout(
    MakeShape(1024),  // 1024 elements
    MakeStride(1)
);

// ============================================================================
// Notes
// ============================================================================

/*
 * Layout Selection Guide:
 * 
 * 1. Row-Major:
 *    - Default for most operations
 *    - Good for row-wise access
 * 
 * 2. Column-Major:
 *    - Good for column-wise access
 *    - Common in BLAS libraries
 * 
 * 3. Tiled Layout:
 *    - Optimize for cache
 *    - Improve data reuse
 * 
 * 4. Swizzled/Padded:
 *    - Avoid bank conflicts
 *    - Improve memory throughput
 * 
 * 5. Consider hardware:
 *    - Cube Unit: Matrix layout
 *    - Vector Unit: Contiguous layout
 */
