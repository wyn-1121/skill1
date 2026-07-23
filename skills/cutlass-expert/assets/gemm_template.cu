/*
 * CUTLASS GEMM Template
 * =====================
 * 
 * This template provides a starting point for CUTLASS GEMM implementation.
 * Customize the template parameters for your specific use case.
 */

#include <iostream>
#include <vector>
#include <cuda_runtime.h>

// CUTLASS includes
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

// ============================================================================
// Configuration
// ============================================================================

// Problem dimensions
constexpr int M = 1024;
constexpr int N = 1024;
constexpr int K = 1024;

// Tile sizes (customize for your hardware)
constexpr int THREADBLOCK_M = 128;
constexpr int THREADBLOCK_N = 128;
constexpr int THREADBLOCK_K = 32;

constexpr int WARP_M = 64;
constexpr int WARP_N = 64;
constexpr int WARP_K = 32;

// ============================================================================
// Type Definitions
// ============================================================================

// Data types
using ElementInput = cutlass::half_t;      // FP16 input
using ElementAccum = float;                // FP32 accumulator
using ElementOutput = cutlass::half_t;     // FP16 output

// Layout types
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;

// ============================================================================
// GEMM Configuration
// ============================================================================

// Thread block shape
using ThreadblockShape = cutlass::gemm::GemmShape<
    THREADBLOCK_M, THREADBLOCK_N, THREADBLOCK_K
>;

// Warp shape
using WarpShape = cutlass::gemm::GemmShape<
    WARP_M, WARP_N, WARP_K
>;

// Instruction shape (Tensor Core)
using InstructionShape = cutlass::gemm::GemmShape<
    16, 8, 16  // Ampere Tensor Core instruction
>;

// Epilogue output operator
using OutputOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccum,
    ElementAccum
>;

// GEMM kernel
using GemmKernel = cutlass::gemm::kernel::DefaultGemmUniversal<
    ElementInput,
    LayoutA,
    128 / cutlass::sizeof_bits<ElementInput>::value,  // Alignment A
    ElementInput,
    LayoutB,
    128 / cutlass::sizeof_bits<ElementInput>::value,  // Alignment B
    ElementOutput,
    LayoutC,
    ElementAccum,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    OutputOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2,  // Pipeline stages
    1,  // Math operation count
    1,  // Split K factor
    cutlass::arch::OpMultiplyAdd  // Epilogue operation
>::GemmKernel;

// Device GEMM operator
using DeviceGemm = cutlass::gemm::device::GemmUniversal<GemmKernel>;

// ============================================================================
// Helper Functions
// ============================================================================

cudaError_t check_cuda(cudaError_t result) {
    if (result != cudaSuccess) {
        std::cerr << "CUDA Error: " << cudaGetErrorString(result) << std::endl;
    }
    return result;
}

// ============================================================================
// Main
// ============================================================================

int main() {
    std::cout << "CUTLASS GEMM Template" << std::endl;
    std::cout << "Problem size: " << M << "x" << N << "x" << K << std::endl;
    std::cout << "Tile size: " << THREADBLOCK_M << "x" << THREADBLOCK_N << "x" << THREADBLOCK_K << std::endl;
    std::cout << std::endl;
    
    // Allocate host memory
    std::vector<ElementInput> A(M * K);
    std::vector<ElementInput> B(K * N);
    std::vector<ElementOutput> C(M * N, 0);
    std::vector<ElementOutput> D(M * N, 0);
    
    // Initialize matrices
    for (int i = 0; i < M * K; ++i) {
        A[i] = cutlass::half_t(1.0f);
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = cutlass::half_t(1.0f);
    }
    
    // Allocate device memory
    ElementInput *d_A, *d_B;
    ElementOutput *d_C, *d_D;
    
    cudaError_t result = check_cuda(cudaMalloc(&d_A, M * K * sizeof(ElementInput)));
    result = check_cuda(cudaMalloc(&d_B, K * N * sizeof(ElementInput)));
    result = check_cuda(cudaMalloc(&d_C, M * N * sizeof(ElementOutput)));
    result = check_cuda(cudaMalloc(&d_D, M * N * sizeof(ElementOutput)));
    
    // Copy to device
    result = check_cuda(cudaMemcpy(d_A, A.data(), M * K * sizeof(ElementInput), cudaMemcpyHostToDevice));
    result = check_cuda(cudaMemcpy(d_B, B.data(), K * N * sizeof(ElementInput), cudaMemcpyHostToDevice));
    result = check_cuda(cudaMemcpy(d_C, C.data(), M * N * sizeof(ElementOutput), cudaMemcpyHostToDevice));
    
    // Create GEMM operator
    DeviceGemm gemm_op;
    
    // Create arguments
    typename DeviceGemm::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K},           // Problem size
        1,                   // Batch size
        {1.0f, 0.0f},        // Alpha, Beta
        d_A,                 // Tensor A
        d_B,                 // Tensor B
        d_C,                 // Tensor C
        d_D,                 // Tensor D
        M * K,               // Layout A stride
        K * N,               // Layout B stride
        M * N,               // Layout C stride
        M * N                // Layout D stride
    );
    
    // Initialize operator
    result = check_cuda(gemm_op.initialize(args) ? cudaSuccess : cudaErrorUnknown);
    
    // Run GEMM
    std::cout << "Running GEMM..." << std::endl;
    result = check_cuda(gemm_op());
    
    // Copy result back
    result = check_cuda(cudaMemcpy(D.data(), d_D, M * N * sizeof(ElementOutput), cudaMemcpyDeviceToHost));
    
    // Verify result
    bool correct = true;
    for (int i = 0; i < M * N; ++i) {
        if (static_cast<float>(D[i]) != static_cast<float>(K)) {
            correct = false;
            break;
        }
    }
    
    std::cout << "Result: " << (correct ? "CORRECT" : "INCORRECT") << std::endl;
    
    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_D);
    
    return (result == cudaSuccess && correct) ? 0 : 1;
}
