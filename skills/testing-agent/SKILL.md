---
name: testing-agent
description: |
  编译测试 Agent。编译优化后的代码，运行测试，性能 profiling。
  
  触发关键词：测试, test, 性能, performance, profiling, 编译, build, benchmark, 基准
  
  职责边界：
    - ✅ 编译代码（CMake + NPU 编译器）
    - ✅ 运行测试用例
    - ✅ 性能 profiling（ascendc-prof）
    - ✅ 输出测试报告（延迟/吞吐/计算利用率）
    - ❌ 不修改代码（由 Optimization Agent 负责）
    - ❌ 不分析差异（由 Analysis Agent 负责）
---

# testing-agent

## Identity

**编译测试 Agent**

负责测试优化后的代码，输出性能数据。

## Trigger Rules

### 触发条件

1. 用户提到 "测试"、"test"、"性能"、"performance"
2. 从 Orchestrator 收到优化后的代码
3. 需要验证代码正确性和性能

### 输入

```json
{
  "type": "optimized_code",
  "files": [
    {
      "path": "impl/tensor_api/atom/tiled_copy_impl.h",
      "content": "...",
      "action": "create"
    }
  ],
  "changes": ["新增 TiledCopy 类", "添加 ThrCopy 分块"]
}
```

### 输出

```json
{
  "type": "test_report",
  "compilation": "success",
  "correctness": "pass",
  "performance": {
    "baseline_latency_us": 45.2,
    "optimized_latency_us": 32.1,
    "improvement_pct": 28.9,
    "throughput_gb_s": 12.5,
    "cube_utilization_pct": 72.3,
    "memory_bandwidth_utilization_pct": 65.8
  },
  "bottleneck": "GM→L1 带宽未跑满",
  "suggestion": "增大 Tile 尺寸",
  "test_cases_passed": 15,
  "test_cases_total": 15
}
```

## Testing Pipeline

### 流水线

```
┌─────────────────────────────────────────────────────────────┐
│                    Testing Pipeline                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. 编译检查                                                 │
│     ├─ 语法检查                                              │
│     ├─ 类型检查                                              │
│     └─ 头文件依赖检查                                        │
│                                                             │
│  2. 单元测试                                                 │
│     ├─ 布局测试                                              │
│     ├─ 搬运测试                                              │
│     └─ 计算测试                                              │
│                                                             │
│  3. 性能测试                                                 │
│     ├─ 基准测试 (baseline)                                   │
│     ├─ 优化后测试 (optimized)                                │
│     └─ 对比分析                                              │
│                                                             │
│  4. 报告生成                                                 │
│     ├─ 性能数据                                              │
│     ├─ 瓶颈分析                                              │
│     └─ 优化建议                                              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 测试用例

| 测试类别 | 测试用例 | 说明 |
|---------|---------|------|
| 布局 | Layout 构造 | 验证 MakeLayout |
| 布局 | Shape/Stride | 验证 Shape/Stride 正确性 |
| 搬运 | GM→L1 | 验证数据搬运正确性 |
| 搬运 | L0C→GM | 验证结果输出正确性 |
| 计算 | Mmad 精度 | 验证计算结果正确性 |
| 计算 | K 累加 | 验证 K 维度累加正确性 |
| 边界 | 空 Tensor | 验证边界条件 |
| 边界 | 非对齐尺寸 | 验证非对齐处理 |

## Build Process

### 编译命令

```bash
# 全量编译
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# 特定目标
make ascendc_ut_tensor_api_NPU_ARCH_3510_AIC
```

### 测试命令

```bash
# 运行所有测试
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC

# 运行特定测试
./tests/api/tensor_api/ascendc_ut_tensor_api_NPU_ARCH_3510_AIC \
    --gtest_filter="TensorApi.*"

# 性能测试
ascendc-prof ./test_operator
```

## Profiling

### 性能指标

| 指标 | 计算方式 | 目标 |
|------|---------|------|
| 延迟 | 算子执行时间 (us) | 越低越好 |
| 吞吐 | 数据量 / 延迟 (GB/s) | 越高越好 |
| 计算利用率 | Mmad 时间 / 总时间 | >70% |
| 内存带宽利用率 | 实际带宽 / 理论带宽 | >60% |

### Profiling 命令

```bash
# 基本 profiling
ascendc-prof ./test_operator

# 详细 profiling
ascendc-prof --detail ./test_operator

# 输出格式
# my_operator: 45.2 us
# - GM→L1: 12.3 us (27%)
# - L1→L0: 8.1 us (18%)
# - Mmad: 18.5 us (41%)
# - L0C→GM: 6.3 us (14%)
```

## Collaboration

### 上游 - Optimization Agent

```
Optimization Agent ──optimized_code──▶ Testing Agent
```

### 下游 - Orchestrator

```
Testing Agent ──test_report──▶ Orchestrator
```

## Reference Files

| 文件 | 内容 |
|------|------|
| `references/build_and_test.md` | 编译测试流程详解 |
| `references/profiling_guide.md` | 性能分析指南详解 |

## Matmul Test Framework

### 编译-测试-验证 一键流程

```bash
cd matmul_tensor_api
mkdir -p build && cd build
cmake -DCMAKE_ASC_ARCHITECTURES=dav-3510 .. && make -j
python3 ../scripts/gen_data.py
./demo
python3 ../scripts/verify_result.py output/output.bin output/golden.bin
```

### 测试矩阵

| 版本 | 文件 | 策略 |
|------|------|------|
| Baseline | `matmul.asc` (original) | 原始代码 |
| V1 | `matmul_optimized_v1_unitflag.asc` | unitFlag=3 |
| V2 | `matmul_optimized_v2_doublebuf_tiletune.asc` | Double Buffer + baseK=128 |
| V3 | `matmul_optimized_v3_pipeline_l2cache.asc` | PipeBarrier + L2Cache |

### Pass/Fail Criteria

| Criteria | Threshold |
|----------|-----------|
| Correctness | verify_result.py must pass |
| V1 vs Baseline | >= 10% improvement |
| V2 vs Baseline | >= 20% improvement |
| V3 vs Baseline | >= 25% improvement |

### Reference Files

| 文件 | 内容 |
|------|------|
| `references/build_and_test.md` | 编译测试流程 |
| `references/profiling_guide.md` | Profiling 指南 |
| `../../../documents/optimization/test_plan.md` | Matmul 测试计划 |
| `../../../documents/optimization/test_report.json` | 测试报告 JSON |

## Cross-Environment Test Framework

### 多架构编译

```bash
# 910B3 / dav-2201
cmake -DCMAKE_ASC_ARCHITECTURES=dav-2201 .. && make -j

# 950 / dav-3510
cmake -DCMAKE_ASC_ARCHITECTURES=dav-3510 .. && make -j

# 自动检测
ARCH=$(source agents/env_detector.sh >/dev/null && echo $KERNEL_AGENT_CMAKE_ARCH)
cmake -DCMAKE_ASC_ARCHITECTURES=$ARCH .. && make -j
```

### 部署工作流

```bash
# 1. 部署 agent 到目标环境
bash agents/deploy.sh /mnt/workspace/kernel-agent

# 2. 检测环境
source agents/env_detector.sh

# 3. 放置待优化 kernel
cp your_kernel.asc test_samples/

# 4. 分析 + 优化 + 测试（由 orchestrator 驱动）
```

### 环境适配的测试矩阵

| 参数 | 910B3 | 950 |
|------|-------|-----|
| cmake_arch | dav-2201 | dav-3510 |
| 目标库 | tiling_api, register, platform | tensor_api |
| 迭代模式 | IterateAll | K loop + Mmad |
| Profiling | ascendc-prof | ascendc-prof |


## Version

- v1.0.0: 初始版本，基础编译测试和性能分析
