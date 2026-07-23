CUTLASS Kernel Extension Guide
1. Overview

CUTLASS provides extensible building blocks for custom kernel development.

Extension points:

Custom data types
Custom operations
Custom epilogues
Custom mainloops
Custom memory access patterns

2. Extension Architecture

2.1 Hierarchical Extension

Application Layer

↓

Device API Layer

↓

Kernel Layer

↓

Collective Layer

↓

Atom Layer

Each layer can be extended independently.

2.2 Template-Based Design

CUTLASS uses C++ templates for:

Compile-time configuration
Type-safe compositions
Zero-overhead abstractions

3. Custom Data Types

3.1 Defining Custom Types

Example: Custom floating point type

struct MyFloat {
    float value;

    CUTLASS_HOST_DEVICE
    MyFloat() : value(0) {}

    CUTLASS_HOST_DEVICE
    MyFloat(float v) : value(v) {}

    CUTLASS_HOST_DEVICE
    operator float() const {
        return value;
    }
};

3.2 Type Traits

Define type properties:

template <>
struct NumericTraits<MyFloat> {
    using type = MyFloat;
    using storage_type = float;
    static constexpr int bits = 32;
    static constexpr bool is_signed = true;
};

3.3 Arithmetic Operations

Define operations:

CUTLASS_HOST_DEVICE
MyFloat operator+(MyFloat a, MyFloat b) {
    return MyFloat(a.value + b.value);
}

CUTLASS_HOST_DEVICE
MyFloat operator*(MyFloat a, MyFloat b) {
    return MyFloat(a.value * b.value);
}

4. Custom Operations

4.1 Functor Approach

Define operation as functor:

struct MyOperation {
    CUTLASS_HOST_DEVICE
    float operator()(float a, float b) const {
        return a * b + 1.0f;  // Custom operation
    }
};

4.2 Using Custom Operation

In GEMM configuration:

using Gemm = cutlass::gemm::device::Gemm<
    float,
    cutlass::layout::RowMajor,
    float,
    cutlass::layout::ColumnMajor,
    float,
    cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 8>,
    cutlass::gemm::GemmShape<64, 64, 8>,
    cutlass::gemm::GemmShape<1, 1, 1>,
    MyEpilogue  // Custom epilogue with custom operation
>;

5. Custom Epilogues

5.1 Epilogue Structure

Epilogue components:

OutputOp: Core computation
ThreadMap: Thread to element mapping
TileIterator: Tile access pattern

5.2 Custom LinearCombination

Example: Custom scaling and bias

template <
    typename OutputTileShape,
    int Rank,
    typename ElementAccumulator,
    typename ComputeType
>
struct MyLinearCombination {
    using OutputOp = cutlass::epilogue::thread::LinearCombination<
        float,
        Rank,
        float,
        ComputeType
    >;
};

5.3 Custom Activation

Example: Custom activation function

struct MyActivation {
    CUTLASS_HOST_DEVICE
    float operator()(float x) const {
        return x > 0 ? x : 0.1f * x;  // Leaky ReLU
    }
};

Use in epilogue:

using Epilogue = cutlass::epilogue::thread::LinearCombinationRelu<
    float,
    1,
    float,
    float,
    MyActivation
>;

6. Custom Mainloops

6.1 Mainloop Components

Mainloop components:

Copy operations
MMA operations
Pipeline control
Memory access patterns

6.2 Custom Copy Strategy

Example: Custom memory access

struct MyCopy {
    CUTLASS_DEVICE
    void operator()(
        void const *shared_ptr,
        void *register_ptr,
        int thread_idx
    ) {
        // Custom copy implementation
    }
};

6.3 Custom MMA Operation

Example: Custom matrix multiply

struct MyMMA {
    CUTLASS_DEVICE
    void operator()(
        int m, int n, int k,
        float const *A,
        float const *B,
        float *C
    ) {
        // Custom MMA implementation
    }
};

7. Custom Memory Layouts

7.1 Layout Definition

Example: Custom memory layout

struct MyLayout {
    using Shape = cutlass::Shape<128, 128, 8>;
    using Stride = cutlass::Stride<128, 1>;

    CUTLASS_HOST_DEVICE
    static int get_offset(int m, int n) {
        return m * Stride::kStride[0] + n * Stride::kStride[1];
    }
};

7.2 Layout Transformation

Example: Layout with swizzling

struct SwizzledLayout {
    CUTLASS_DEVICE
    static int swizzle(int m, int n) {
        return ((m & 0x7) << 2) ^ (n & 0x3);
    }

    CUTLASS_HOST_DEVICE
    static int get_offset(int m, int n) {
        int base = m * 128 + n;
        return base ^ swizzle(m, n);
    }
};

8. Custom Kernel Structure

8.1 Kernel Definition

Example: Custom GEMM kernel

template <
    typename GemmShape,
    typename WarpShape,
    typename InstructionShape,
    typename Mainloop,
    typename Epilogue
>
struct MyGemmKernel {
    // Kernel implementation
};

8.2 Kernel Launch

Example: Custom kernel launch

MyGemmKernel kernel;
kernel.run(params);

9. Collective Extension

9.1 Custom CollectiveMainloop

Example: Custom mainloop

struct MyCollectiveMainloop {
    // Mainloop implementation
};

9.2 Custom CollectiveEpilogue

Example: Custom epilogue

struct MyCollectiveEpilogue {
    // Epilogue implementation
};

10. Device API Extension

10.1 Custom Device Kernel

Example: Custom device API

template <typename Kernel>
struct MyDeviceGemm {
    using Arguments = typename Kernel::Arguments;

    cutlass::Status initialize(Arguments const &args) {
        // Initialization
        return cutlass::Status::kSuccess;
    }

    cutlass::Status operator()() {
        // Launch kernel
        return cutlass::Status::kSuccess;
    }
};

10.2 Using Custom Device API

MyDeviceGemm<MyGemmKernel> gemm_op;
gemm_op.initialize(args);
gemm_op();

11. Extension Best Practices

11.1 Start with Existing Examples

Study CUTLASS examples
Understand template structure
Identify extension points

11.2 Maintain Compatibility

Follow CUTLASS conventions
Use existing type traits
Maintain API compatibility

11.3 Test Thoroughly

Verify correctness
Test performance
Check edge cases

11.4 Document Changes

Explain modifications
Provide usage examples
Document limitations

12. Common Extension Patterns

12.1 Custom Data Type + Operation

Define custom type
Implement arithmetic
Create custom epilogue

12.2 Custom Memory Access

Define custom layout
Implement copy strategy
Optimize for hardware

12.3 Custom Computation

Define custom MMA
Implement in mainloop
Integrate with pipeline

13. Debugging Extensions

13.1 Compilation Issues

Check template instantiation
Verify type traits
Validate syntax

13.2 Runtime Issues

Check memory access
Verify synchronization
Validate data flow

13.3 Performance Issues

Profile bottlenecks
Compare to baseline
Optimize critical paths

14. Expert Extension Analysis

When extending CUTLASS:

Step 1: Understand Existing Code

Study kernel structure
Identify extension points
Understand template parameters

Step 2: Define Extension Goals

What to modify
What to add
Performance targets

Step 3: Implement Extension

Follow CUTLASS conventions
Maintain compatibility
Test thoroughly

Step 4: Validate

Verify correctness
Measure performance
Document changes

15. Expert Knowledge Summary

CUTLASS extension involves:

Custom data types and operations
Custom memory layouts
Custom mainloops and epilogues
Custom device APIs
Template-based composition

A CUTLASS expert should:

Understand extension architecture
Follow existing patterns
Maintain compatibility
Test thoroughly
Document changes

The goal is to extend CUTLASS capabilities while maintaining its design principles of performance, flexibility, and portability.
