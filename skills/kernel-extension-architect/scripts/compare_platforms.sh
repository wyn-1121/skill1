#!/bin/bash
# Cross-Platform Comparison Script
# Compares CUTLASS and AscendC implementations

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_DIR="$(dirname "$SCRIPT_DIR")"
REFERENCES_DIR="$SKILL_DIR/references"

echo "=== CUTLASS vs AscendC Comparison ==="
echo ""

# Function to extract concepts from files
extract_concepts() {
    local file="$1"
    local pattern="$2"
    
    grep -i "$pattern" "$file" 2>/dev/null | head -5 || echo "  Not found"
}

# Compare Architecture
echo "1. Architecture Comparison"
echo "--------------------------"
echo ""
echo "CUTLASS (NVIDIA GPU):"
extract_concept() {
    grep -i "architecture\|tensor core\|cuda" "$REFERENCES_DIR/cutlass/architecture.md" 2>/dev/null | head -3
}
extract_concept

echo ""
echo "AscendC (Huawei NPU):"
grep -i "architecture\|cube unit\|vector unit" "$REFERENCES_DIR/ascendc/hardware.md" 2>/dev/null | head -3

echo ""

# Compare Compute Units
echo "2. Compute Unit Comparison"
echo "--------------------------"
echo ""
echo "CUTLASS Tensor Core:"
grep -i "tensor core\|mma.sync\|wgmma" "$REFERENCES_DIR/cutlass/tensor_core.md" 2>/dev/null | head -3

echo ""
echo "AscendC Cube Unit:"
grep -i "cube unit\|mmad\|matrix" "$REFERENCES_DIR/ascendc/hardware.md" 2>/dev/null | head -3

echo ""

# Compare Memory
echo "3. Memory Hierarchy Comparison"
echo "--------------------------"
echo ""
echo "CUTLASS Memory:"
grep -i "shared memory\|global memory\|register" "$REFERENCES_DIR/cutlass/memory.md" 2>/dev/null | head -3

echo ""
echo "AscendC Memory:"
grep -i "unified buffer\|ub\|l1\|global memory" "$REFERENCES_DIR/ascendc/hardware.md" 2>/dev/null | head -3

echo ""

# Compare Programming Model
echo "4. Programming Model Comparison"
echo "--------------------------"
echo ""
echo "CUTLASS:"
grep -i "cuda\|kernel\|thread" "$REFERENCES_DIR/cutlass/kernel.md" 2>/dev/null | head -3

echo ""
echo "AscendC:"
grep -i "task\|kernel\|core" "$REFERENCES_DIR/ascendc/overview.md" 2>/dev/null | head -3

echo ""

# Compare Operations
echo "5. Operation Comparison"
echo "--------------------------"
echo ""
echo "CUTLASS GEMM:"
grep -i "gemm\|mainloop\|epilogue" "$REFERENCES_DIR/cutlass/gemm.md" 2>/dev/null | head -3

echo ""
echo "AscendC Mmad:"
grep -i "mmad\|matrix multiply" "$REFERENCES_DIR/ascendc/tensor_api.md" 2>/dev/null | head -3

echo ""

# Summary Table
echo "=== Comparison Summary ==="
echo ""
echo "| Feature              | CUTLASS (GPU)          | AscendC (NPU)          |"
echo "|----------------------|------------------------|------------------------|"
echo "| Hardware             | NVIDIA GPU             | Huawei Ascend NPU      |"
echo "| Compute Unit         | Tensor Core            | Cube Unit              |"
echo "| Memory               | Shared Memory          | UB/L1                  |"
echo "| Programming          | CUDA C++               | C/C++                  |"
echo "| Parallelism          | Thread-based           | Task-based             |"
echo "| Matrix Operation     | mma.sync/wgmma         | Mmad()                 |"
echo "| Data Movement        | cp.async               | DataCopy()             |"
echo "| Synchronization      | __syncthreads()        | barrier_sync()         |"
echo ""
echo "=== Comparison Complete ==="
