#!/bin/bash
# AscendC Tensor API Knowledge Validation Script
# Validates the completeness and correctness of AscendC knowledge base

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_DIR="$(dirname "$SCRIPT_DIR")"
REFERENCES_DIR="$SKILL_DIR/references"

echo "=== AscendC Tensor API Knowledge Validation ==="
echo ""

# Check required files
REQUIRED_FILES=(
    "overview.md"
    "tensor_api.md"
    "basic_api.md"
    "examples.md"
    "hardware.md"
    "build.md"
    "layout_source.md"
    "mmad_source.md"
    "copyatom_source.md"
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

# Check Tensor API concepts
check_concept "tensor_api.md" "MakeTensor"
check_concept "tensor_api.md" "MakeLayout"
check_concept "tensor_api.md" "Copy"
check_concept "tensor_api.md" "Mmad"

# Check Basic API concepts
check_concept "basic_api.md" "DataCopy"
check_concept "basic_api.md" "Mmad"
check_concept "basic_api.md" "Add"
check_concept "basic_api.md" "Relu"

# Check Hardware concepts
check_concept "hardware.md" "Cube Unit"
check_concept "hardware.md" "Vector Unit"
check_concept "hardware.md" "Unified Buffer"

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
