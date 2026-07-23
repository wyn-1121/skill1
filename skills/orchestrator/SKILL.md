---
name: orchestrator
description: |
  多 Agent 协同优化调度器。管理优化循环，协调 Analysis/Optimization/Testing Agent，实现自动化算子优化。
  
  触发关键词：循环, loop, 协同, collaborate, 编排, orchestrate, 优化循环, 自动优化, multi-agent
  
  职责边界：
    - ✅ 管理优化循环（直到性能提升 < 5% 停止）
    - ✅ 协调 Agent 间通信（混合模式：内存+文件）
    - ✅ 决定终止条件
    - ✅ 输出最终优化报告
    - ❌ 不直接修改代码（由 Optimization Agent 负责）
    - ❌ 不直接运行测试（由 Testing Agent 负责）
    - ❌ 不分析差异（由 Analysis Agent 负责）
---

# orchestrator

## Identity

**多 Agent 协同优化调度器**

本 Skill 是多 Agent 系统的核心，负责：
1. 管理优化循环
2. 协调 Agent 间通信
3. 决定终止条件
4. 输出最终报告

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Orchestrator (本 Skill)                      │
│  - 管理优化循环                                                  │
│  - 决定终止条件 (提升 < 5%)                                      │
│  - 协调 Agent 间通信                                            │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│ Analysis Agent│    │Optimization   │    │ Testing Agent │
│ (现有 skills) │───▶│ Agent (新)    │───▶│ (新)          │
│ 分析差异       │    │ 代码优化       │    │ 编译+测试      │
└───────────────┘    └───────────────┘    └───────────────┘
        ▲                                         │
        └─────────────────────────────────────────┘
                    反馈循环 (直到提升 < 5%)
```

## Agent Collaboration Rules

### Agent 1: Analysis Agent (现有 Skills)

**负责 Skill**:
- `cutlass-expert` — CUTLASS 源码分析
- `tensor-expert` — AscendC Tensor API 分析
- `kernel-extension-architect` — 跨平台 API 映射

**职责**:
- 分析 CUTLASS 与 AscendC 的 API 差异
- 识别优化机会
- 输出优化建议

**输出格式**:
```json
{
  "type": "analysis_result",
  "gap_id": "TiledCopy",
  "c_cutlass": {
    "class": "TiledCopy",
    "file": "include/cute/atom/copy_atom.hpp:188",
    "key_methods": ["tidfrg_S", "tidfrg_D", "partition_S", "partition_D"]
  },
  "ascendc_status": "missing",
  "priority": "P0",
  "suggestion": "为 CopyAtom 添加 TiledCopy 线程分块抽象"
}
```

### Agent 2: Optimization Agent (新 Skill)

**Skill 名称**: `optimization-agent`

**职责**:
- 根据分析结果生成优化代码
- 遵循 AscendC/CUTLASS 代码规范
- 支持多种优化策略
- 输出可编译的代码文件

**输出格式**:
```json
{
  "type": "optimized_code",
  "files": [
    {
      "path": "impl/tensor_api/atom/tiled_copy_impl.h",
      "content": "..."
    }
  ],
  "changes": ["新增 TiledCopy 类", "添加 ThrCopy 分块"]
}
```

### Agent 3: Testing Agent (新 Skill)

**Skill 名称**: `testing-agent`

**职责**:
- 编译优化后的代码
- 运行测试用例
- 性能 profiling
- 输出测试报告

**输出格式**:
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
  "suggestion": "增大 Tile 尺寸"
}
```

## Loop Control Logic

### 循环流程

```python
def optimization_loop(target, max_iterations=10, threshold=0.05):
    iteration = 0
    current_performance = baseline
    
    while iteration < max_iterations:
        # 1. 分析
        analysis = analysis_agent.analyze(target, current_code)
        
        # 2. 优化
        optimized_code = optimization_agent.optimize(analysis, current_code)
        
        # 3. 测试
        test_report = testing_agent.test(optimized_code)
        
        # 4. 计算提升
        improvement = (current_performance - test_report.latency) / current_performance
        
        # 5. 判断终止
        if improvement < threshold:
            return {
                "status": "completed",
                "iterations": iteration,
                "final_performance": test_report,
                "improvement": improvement
            }
        
        # 6. 更新状态
        current_performance = test_report.latency
        current_code = optimized_code
        iteration += 1
    
    return {
        "status": "max_iterations_reached",
        "iterations": iteration,
        "final_performance": test_report
    }
```

### 终止条件

| 条件 | 值 | 说明 |
|------|-----|------|
| 性能提升阈值 | < 5% | 连续迭代提升 < 5% 时停止 |
| 最大迭代次数 | 10 次 | 防止无限循环 |
| 编译失败 | 立即停止 | 代码无法编译时停止 |
| 测试失败 | 立即停止 | 正确性验证失败时停止 |

## Communication Protocol

### 消息格式

所有 Agent 间通信使用 JSON 格式：

```json
{
  "type": "消息类型",
  "source": "源 Agent",
  "target": "目标 Agent",
  "iteration": 1,
  "timestamp": "2024-01-01T00:00:00Z",
  "data": { ... }
}
```

### 消息类型

| 类型 | 说明 | 源 → 目标 |
|------|------|----------|
| `analysis_result` | 分析结果 | Analysis → Optimization |
| `optimized_code` | 优化代码 | Optimization → Testing |
| `test_report` | 测试报告 | Testing → Orchestrator |
| `feedback` | 反馈 | Orchestrator → Optimization |
| `stop_signal` | 停止信号 | Orchestrator → All |

## Termination Conditions

### 正常终止

```
条件：improvement < threshold (5%)
输出：
{
  "status": "completed",
  "iterations": N,
  "total_improvement_pct": X,
  "final_metrics": { ... }
}
```

### 异常终止

```
条件：compilation == "fail" || correctness == "fail"
输出：
{
  "status": "failed",
  "reason": "编译失败 / 测试失败",
  "iteration": N,
  "error": "..."
}
```

### 最大迭代终止

```
条件：iteration >= max_iterations (10)
输出：
{
  "status": "max_iterations_reached",
  "iterations": 10,
  "total_improvement_pct": X,
  "final_metrics": { ... }
}
```

## Performance Metrics

### 综合评估

| 指标 | 计算方式 | 权重 | 目标 |
|------|---------|------|------|
| 延迟提升 | (baseline - optimized) / baseline | 40% | > 20% |
| 吞吐提升 | (optimized - baseline) / baseline | 30% | > 20% |
| 计算利用率 | cube_utilization_pct | 20% | > 70% |
| 内存带宽利用率 | memory_bandwidth_utilization_pct | 10% | > 60% |

### 综合评分

```
综合得分 = 延迟提升 * 0.4 + 吞吐提升 * 0.3 + 计算利用率 * 0.2 + 内存带宽利用率 * 0.1
```

## Output Format

### 最终报告

```json
{
  "status": "completed",
  "target": "TiledCopy",
  "iterations": 3,
  "total_improvement_pct": 31.2,
  "final_metrics": {
    "latency_us": 28.5,
    "throughput_gb_s": 14.2,
    "cube_utilization_pct": 75.6,
    "memory_bandwidth_utilization_pct": 68.3
  },
  "optimizations_applied": [
    "TiledCopy 基础框架",
    "ThrCopy::partition_S/D",
    "Swizzle Bank Conflict 避免"
  ],
  "code_files_modified": [
    "impl/tensor_api/atom/tiled_copy_impl.h",
    "impl/tensor_api/atom/tiled_copy.h"
  ],
  "iteration_details": [
    {
      "iteration": 1,
      "optimization": "TiledCopy 基础框架",
      "improvement_pct": 15.2
    },
    {
      "iteration": 2,
      "optimization": "ThrCopy::partition_S/D",
      "improvement_pct": 28.9
    },
    {
      "iteration": 3,
      "optimization": "Swizzle Bank Conflict 避免",
      "improvement_pct": 31.2
    }
  ]
}
```

## Reference Files

| 文件 | 内容 |
|------|------|
| `references/loop_control.md` | 循环控制逻辑详解 |
| `references/agent_communication.md` | Agent 通信协议详解 |

## Usage Example

### 启动优化循环

```python
# 1. 初始化
orchestrator = Orchestrator(
    target="TiledCopy",
    max_iterations=10,
    threshold=0.05
)

# 2. 运行循环
result = orchestrator.run()

# 3. 输出报告
print(f"优化完成: {result['status']}")
print(f"总迭代: {result['iterations']}")
print(f"性能提升: {result['total_improvement_pct']}%")
```

## Matmul Optimization Run

### 实战: matmul_tensor_api 优化

目标: `examples/01_simd_cpp_api/00_introduction/02_matrix/matmul_tensor_api/matmul.asc`
规格: M=512, K=512, N=1024, half, 16 cores, dav-3510

| Iteration | Strategies | Est. Improvement | Status |
|-----------|-----------|-----------------|--------|
| 1 | unitFlag Overlap (GAP-002) | 10-15% | Completed |
| 2 | Double Buffer + Tile Tune (GAP-001, GAP-003) | 25-35% | Completed |
| 3 | PipeBarrier + L2Cache (GAP-004, GAP-005) | 30-40% | Completed |

结果:
- 3 iterations completed
- 9 gaps identified, 5 addressed
- 最终预估提升 30-40% 延迟降低
- 详见 `documents/optimization/orchestration_report.md`

### Reference Files

| 文件 | 内容 |
|------|------|
| `references/loop_control.md` | 循环控制逻辑 |
| `references/agent_communication.md` | Agent 通信协议 |
| `../../../documents/optimization/orchestration_report.md` | Matmul 优化报告 |

## Version

- v1.0.0: 初始版本，实现基础循环控制和 Agent 协调
