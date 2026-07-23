/*
 * AscendC Tensor API Kernel Template
 * ===================================
 * 
 * This template provides a starting point for AscendC kernel implementation.
 * Customize the template for your specific use case.
 */

#include "tensor_api/tensor.h"

using namespace AscendC;
using namespace Te;

// ============================================================================
// Configuration
// ============================================================================

// Problem dimensions
constexpr int M = 1024;
constexpr int N = 1024;
constexpr int K = 1024;

// Memory sizes (in bytes)
constexpr int UB_SIZE = 256 * 1024;  // 256KB Unified Buffer

// ============================================================================
// Kernel Function
// ============================================================================

__global__ __aicore__ void matmul_kernel(
    GM_ADDR gm_A, GM_ADDR gm_B, GM_ADDR gm_C
) {
    // 1. Allocate UB memory
    __ubuf__ uint8_t ubA[UB_SIZE / 2];
    __ubuf__ uint8_t ubB[UB_SIZE / 2];
    __ubuf__ uint8_t ubC[UB_SIZE];
    
    // 2. Create global tensors
    auto tensorA = MakeTensor(
        gm_A, 
        MakeLayout(MakeShape(M, K), MakeStride(K, 1))
    );
    
    auto tensorB = MakeTensor(
        gm_B, 
        MakeLayout(MakeShape(K, N), MakeStride(N, 1))
    );
    
    auto tensorC = MakeTensor(
        gm_C, 
        MakeLayout(MakeShape(M, N), MakeStride(N, 1))
    );
    
    // 3. Create local tensors (in UB)
    auto localA = MakeTensor(
        ubA, 
        MakeLayout(MakeShape(M, K), MakeStride(K, 1))
    );
    
    auto localB = MakeTensor(
        ubB, 
        MakeLayout(MakeShape(K, N), MakeStride(N, 1))
    );
    
    auto localC = MakeTensor(
        ubC, 
        MakeLayout(MakeShape(M, N), MakeStride(N, 1))
    );
    
    // 4. Create copy atom
    auto copyAtom = MakeCopy(CopyOperation());
    
    // 5. Copy data from GM to UB
    Copy(copyAtom, localA, tensorA);
    Copy(copyAtom, localB, tensorB);
    
    // 6. Create mmad atom
    auto mmadAtom = MakeMmad(MmadOperation());
    
    // 7. Perform matrix multiply
    Mmad(mmadAtom, localC, localA, localB);
    
    // 8. Copy result from UB to GM
    Copy(copyAtom, tensorC, localC);
}

// ============================================================================
// Host Function
// ============================================================================

void launch_matmul() {
    // Allocate device memory
    float *d_A, *d_B, *d_C;
    
    AscendMemAlloc(&d_A, M * K * sizeof(float));
    AscendMemAlloc(&d_B, K * N * sizeof(float));
    AscendMemAlloc(&d_C, M * N * sizeof(float));
    
    // Initialize matrices (host code)
    // ...
    
    // Launch kernel
    matmul_kernel<<<1, 1>>>(d_A, d_B, d_C);
    
    // Copy result back (host code)
    // ...
    
    // Free device memory
    AscendMemFree(d_A);
    AscendMemFree(d_B);
    AscendMemFree(d_C);
}

// ============================================================================
// Main
// ============================================================================

int main() {
    std::cout << "AscendC Tensor API Kernel" << std::endl;
    std::cout << "Problem size: " << M << "x" << N << "x" << K << std::endl;
    
    launch_matmul();
    
    return 0;
}

// ============================================================================
// Notes
// ============================================================================

/*
 * Key concepts:
 * 
 * 1. Tensor Construction:
 *    - MakeTensor(pointer, layout)
 *    - Layout = Shape + Stride
 * 
 * 2. Copy Operations:
 *    - MakeCopy(operation)
 *    - Copy(atom, dst, src)
 * 
 * 3. Matrix Operations:
 *    - MakeMmad(operation)
 *    - Mmad(atom, dst, fm, filter)
 * 
 * 4. Memory Hierarchy:
 *    - GM: Global Memory (off-chip)
 *    - UB: Unified Buffer (on-chip)
 *    - L1: L1 Buffer (on-chip, fastest)
 * 
 * 5. Data Flow:
 *    GM -> UB -> Compute -> UB -> GM
 */
