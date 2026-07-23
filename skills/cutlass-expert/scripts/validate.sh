#!/bin/bash
# CUTLASS Knowledge Validation Script
# Validates the completeness and correctness of CUTLASS knowledge base

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_DIR="$(dirname "$SCRIPT_DIR")"
REFERENCES_DIR="$SKILL_DIR/references"

echo "=== CUTLASS Knowledge Validation ==="
echo ""

# Check required files
REQUIRED_FILES=(
    "architecture.md"
    "cute.md"
    "gemm.md"
    "kernel.md"
    "optimization.md"
    "memory.md"
    "tensor_core.md"
    "examples.md"
    "extension.md"
    "mma_source.md"
    "copy_source.md"
    "pipeline_source.md"
)

echo "Checking required files..."
MISSING_FILES=()

for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$REFERENCES_DIR/$file" ]; then
        MISSING_FILES+=("$file")
        echo "  MISSING: $file"
    else
        # Check if file is not empty
        if [ ! -s "$REFERENCES_DIR/$file" ]; then
            echo "  EMPTY: $file"
        else
            echo "  OK: $file"
        fi
    fi
done

echo ""

# Check file sizes
echo "Checking file sizes..."
TOTAL_SIZE=0
for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$REFERENCES_DIR/$file" ]; then
        SIZE=$(wc -c < "$REFERENCES_DIR/$file")
        TOTAL_SIZE=$((TOTAL_SIZE + SIZE))
        echo "  $file: $SIZE bytes"
    fi
done
echo "  Total: $TOTAL_SIZE bytes"

echo ""

# Check for key concepts
echo "Checking key concepts..."

check_concept() {
    local file="$1"
    local concept="$2"
    
    if grep -qi "$concept" "$REFERENCES_DIR/$file" 2>/dev/null; then
        echo "  FOUND: $concept in $file"
        return 0
    else
        echo "  MISSING: $concept in $file"
        return 1
    fi
}

# Check architecture concepts
check_concept "architecture.md" "CuTe"
check_concept "architecture.md" "Collective"
check_concept "architecture.md" "Atom"

# Check GEMM concepts
check_concept "gemm.md" "Mainloop"
check_concept "gemm.md" "Epilogue"
check_concept "gemm.md" "Tiled MMA"

# Check optimization concepts
check_concept "optimization.md" "Pipeline"
check_concept "optimization.md" "Shared Memory"
check_concept "optimization.md" "Register"

echo ""

# Summary
echo "=== Validation Summary ==="
if [ ${#MISSING_FILES[@]} -eq 0 ]; then
    echo "Status: PASSED"
    echo "All required files present."
else
    echo "Status: FAILED"
    echo "Missing files: ${MISSING_FILES[*]}"
fi

echo ""
echo "=== Validation Complete ==="
