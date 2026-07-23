#!/bin/bash
# Environment Detector - identifies NPU arch, CANN version, available APIs
# Run on any Ascend environment

ENV_FILE="${1:-/tmp/kernel_agent_env.sh}"

detect_npu_arch() {
    local arch="unknown"
    if command -v npu-smi &>/dev/null; then
        local info=$(npu-smi info 2>/dev/null | head -5)
        if echo "$info" | grep -q "910B"; then arch="910B"; fi
        if echo "$info" | grep -q "910B3"; then arch="910B3"; fi
        if echo "$info" | grep -q "910B4"; then arch="910B4"; fi
        if echo "$info" | grep -q "950"; then arch="950"; fi
    fi
    echo "$arch"
}

detect_cann_version() {
    local ver="unknown"
    for p in /usr/local/Ascend/cann-* /home/developer/Ascend/cann-* $ASCEND_HOME_PATH; do
        if [ -d "$p" ]; then
            ver=$(basename "$p" | sed 's/cann-//')
            break
        fi
    done
    echo "$ver"
}

detect_cmake_arch() {
    local npu=$(detect_npu_arch)
    case "$npu" in
        910B|910B3|910B4) echo "dav-2201" ;;
        950) echo "dav-3510" ;;
        *) echo "unknown" ;;
    esac
}

detect_available_apis() {
    local apis="basic_api"
    for api in tensor_api highlevel_api; do
        for inc in /usr/local/Ascend/cann*/asc/include/$api \
                   /home/developer/Ascend/cann*/asc/include/$api; do
            if [ -d "$inc" ]; then
                apis="$apis $api"
                break
            fi
        done
    done
    echo "$apis"
}

detect_cann_home() {
    for p in $ASCEND_HOME_PATH /usr/local/Ascend /home/developer/Ascend; do
        if [ -d "$p" ]; then
            echo "$p"
            return
        fi
    done
    echo "/usr/local/Ascend"
}

NPU_ARCH=$(detect_npu_arch)
CANN_VERSION=$(detect_cann_version)
CMAKE_ARCH=$(detect_cmake_arch)
AVAILABLE_APIS=$(detect_available_apis)
CANN_HOME=$(detect_cann_home)

cat > "$ENV_FILE" << EOF
export KERNEL_AGENT_NPU_ARCH="$NPU_ARCH"
export KERNEL_AGENT_CANN_VERSION="$CANN_VERSION"
export KERNEL_AGENT_CMAKE_ARCH="$CMAKE_ARCH"
export KERNEL_AGENT_AVAILABLE_APIS="$AVAILABLE_APIS"
export KERNEL_AGENT_CANN_HOME="$CANN_HOME"
EOF

echo "=== Kernel Agent Environment ==="
echo "NPU:        $NPU_ARCH"
echo "CANN:       $CANN_VERSION"
echo "CMake Arch: $CMAKE_ARCH"
echo "APIs:       $AVAILABLE_APIS"
echo "CANN Home:  $CANN_HOME"
echo "Config:     $ENV_FILE"
