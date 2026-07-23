#!/bin/bash
# One-click deploy kernel-agent to Ascend environment
# Usage: ./deploy.sh [target_dir]
# Default target: /mnt/workspace/kernel-agent

TARGET="${1:-/mnt/workspace/kernel-agent}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
AGENT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=== Kernel Agent Deploy ==="
echo "Target: $TARGET"

# Phase 1: Detect environment
echo "[1/5] Detecting environment..."
source "$SCRIPT_DIR/env_detector.sh"
source /tmp/kernel_agent_env.sh 2>/dev/null

# Phase 2: Create directory structure
echo "[2/5] Creating directory structure..."
mkdir -p "$TARGET"/{skills,agents,output,test_samples}

# Phase 3: Copy skills (only the execution-layer ones, knowledge is in .opencode)
echo "[3/5] Deploying skills..."
for skill in optimization-agent testing-agent orchestrator; do
    if [ -d "$AGENT_DIR/skills/$skill" ]; then
        cp -r "$AGENT_DIR/skills/$skill" "$TARGET/skills/"
        echo "  + $skill"
    fi
done

# Phase 4: Copy agent configs and env detector
echo "[4/5] Deploying agents..."
cp "$SCRIPT_DIR/env_detector.sh" "$TARGET/agents/"
cp "$SCRIPT_DIR"/kernel-*.json "$TARGET/agents/" 2>/dev/null

# Phase 5: Generate environment-specific config
echo "[5/5] Generating environment config..."
cat > "$TARGET/kernel_agent_config.json" << EOF
{
  "detected_environment": {
    "npu_arch": "${KERNEL_AGENT_NPU_ARCH:-unknown}",
    "cann_version": "${KERNEL_AGENT_CANN_VERSION:-unknown}",
    "cmake_arch": "${KERNEL_AGENT_CMAKE_ARCH:-unknown}",
    "available_apis": "${KERNEL_AGENT_AVAILABLE_APIS:-basic_api}",
    "cann_home": "${KERNEL_AGENT_CANN_HOME:-/usr/local/Ascend}"
  },
  "optimization_strategies": {
    "910B_dav2201_basic_api": [
      "tile_shape_tuning",
      "l2_cache_split",
      "mdl_mode",
      "unit_flag_overlap",
      "constant_tiling"
    ],
    "950_dav3510_tensor_api": [
      "pipe_barrier",
      "double_buffering",
      "unit_flag_overlap",
      "tile_shape_tuning",
      "l2_cache_hints"
    ]
  },
  "build_params": {
    "dav-2201": {"cmake_flag": "-DCMAKE_ASC_ARCHITECTURES=dav-2201"},
    "dav-3510": {"cmake_flag": "-DCMAKE_ASC_ARCHITECTURES=dav-3510"}
  }
}
EOF

echo ""
echo "=== Deploy Complete ==="
echo "Agent directory: $TARGET"
echo ""
echo "Next Steps:"
echo "  source $TARGET/agents/env_detector.sh"
echo "  cd $TARGET"
echo "  cat kernel_agent_config.json"
echo ""
echo "To optimize a kernel:"
echo "  1. Place kernel source in $TARGET/test_samples/"
echo "  2. Run: opcode analysis $TARGET/test_samples/your_kernel"
