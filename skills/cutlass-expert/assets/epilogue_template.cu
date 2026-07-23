/*
 * CUTLASS Epilogue Template
 * ==========================
 * 
 * This template provides a starting point for custom CUTLASS epilogue implementation.
 * Customize the epilogue operation for your specific use case.
 */

#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/epilogue/thread/linear_combination_gelu.h"
#include "cutlass/epilogue/thread/linear_combination_sigmoid.h"

// ============================================================================
// Custom Epilogue Operations
// ============================================================================

// 1. Linear Combination (default)
// D = alpha * accumulator + beta * C
using LinearCombination = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccum,
    ElementAccum
>;

// 2. Linear Combination with ReLU
// D = ReLU(alpha * accumulator + beta * C)
using LinearCombinationRelu = cutlass::epilogue::thread::LinearCombinationRelu<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccum,
    ElementAccum
>;

// 3. Linear Combination with GELU
// D = GELU(alpha * accumulator + beta * C)
using LinearCombinationGelu = cutlass::epilogue::thread::LinearCombinationGelu<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccum,
    ElementAccum
>;

// 4. Linear Combination with Sigmoid
// D = Sigmoid(alpha * accumulator + bias)
using LinearCombinationSigmoid = cutlass::epilogue::thread::LinearCombinationSigmoid<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccum,
    ElementAccum
>;

// ============================================================================
// Custom Epilogue Functor
// ============================================================================

// Example: Custom activation function (LeakyReLU)
template <
    typename ElementOutput,
    int Count,
    typename ElementAccumulator,
    typename ElementCompute
>
struct LeakyReLU {
    static constexpr const char* name = "leaky_relu";
    
    using FragmentOutput = cutlass::Array<ElementOutput, Count>;
    using FragmentAccumulator = cutlass::Array<ElementAccumulator, Count>;
    using FragmentCompute = cutlass::Array<ElementCompute, Count>;
    
    CUTLASS_HOST_DEVICE
    FragmentOutput operator()(
        FragmentAccumulator const &accumulator,
        FragmentOutput const &fragmentC,
        FragmentCompute const &alpha,
        FragmentCompute const &beta
    ) const {
        // Convert accumulator to output type
        FragmentOutput result;
        
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < Count; ++i) {
            ElementCompute value = static_cast<ElementCompute>(accumulator[i]);
            ElementCompute bias = static_cast<ElementCompute>(fragmentC[i]);
            
            // Linear combination
            value = alpha * value + beta * bias;
            
            // LeakyReLU: max(0.01 * value, value)
            result[i] = static_cast<ElementOutput>(
                value > 0 ? value : 0.01f * value
            );
        }
        
        return result;
    }
};

// ============================================================================
// Usage Example
// ============================================================================

// To use a custom epilogue, define it in the GEMM configuration:

/*
using CustomOutputOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,
    ElementAccum,
    ElementAccum,
    cutlass::epilogue::thread::ScaleType::NoBetaScaling  // Custom scaling
>;

using GemmKernel = cutlass::gemm::kernel::DefaultGemmUniversal<
    ElementInput,
    LayoutA,
    128 / cutlass::sizeof_bits<ElementInput>::value,
    ElementInput,
    LayoutB,
    128 / cutlass::sizeof_bits<ElementInput>::value,
    ElementOutput,
    LayoutC,
    ElementAccum,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    CustomOutputOp,  // Use custom epilogue
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2
>::GemmKernel;
*/

// ============================================================================
// Notes
// ============================================================================

/*
 * Key points for custom epilogues:
 * 
 * 1. The epilogue operates on the accumulator after MMA computation
 * 2. It can apply element-wise transformations (activation, bias, etc.)
 * 3. The output is written to global memory
 * 
 * Common operations:
 * - Linear combination: D = alpha * acc + beta * C
 * - Activation functions: ReLU, GELU, Sigmoid, etc.
 * - Bias addition: D = acc + bias
 * - Quantization: Convert to lower precision
 * 
 * Performance considerations:
 * - Epilogue runs on CUDA cores (not Tensor Cores)
 * - Keep operations simple for best performance
 * - Consider vectorized operations for better throughput
 */
