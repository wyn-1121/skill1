# Agent Communication Protocol

## Overview

Agent 间通信协议定义了：
1. 消息格式
2. 消息类型
3. 通信流程
4. 错误处理

---

## 1. 通信架构

### 混合模式

```
┌─────────────────────────────────────────────────────────────┐
│                   混合通信模式                                │
├─────────────────────────────────────────────────────────────┤
│  内存传递 (快速)                                             │
│  - 核心数据结构                                              │
│  - 分析结果                                                  │
│  - 优化代码                                                  │
│                                                             │
│  文件传递 (持久化)                                           │
│  - 日志文件                                                  │
│  - 测试报告                                                  │
│  - 性能数据                                                  │
└─────────────────────────────────────────────────────────────┘
```

### 通信流程

```
Analysis Agent
      │
      ├─ 内存传递 ─▶ Optimization Agent
      │
      └─ 文件传递 ─▶ logs/analysis_result.json

Optimization Agent
      │
      ├─ 内存传递 ─▶ Testing Agent
      │
      └─ 文件传递 ─▶ logs/optimized_code.json

Testing Agent
      │
      ├─ 内存传递 ─▶ Orchestrator
      │
      └─ 文件传递 ─▶ logs/test_report.json
```

---

## 2. 消息格式

### 基础消息结构

```json
{
  "type": "消息类型",
  "source": "源 Agent",
  "target": "目标 Agent",
  "iteration": 1,
  "timestamp": "2024-01-01T00:00:00Z",
  "request_id": "uuid",
  "data": { ... }
}
```

### 消息字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| type | string | 消息类型 |
| source | string | 源 Agent 名称 |
| target | string | 目标 Agent 名称 |
| iteration | int | 当前迭代次数 |
| timestamp | string | ISO 8601 时间戳 |
| request_id | string | 唯一请求 ID |
| data | object | 消息数据 |

---

## 3. 消息类型

### 3.1 Analysis Result

**从**: Analysis Agent  
**到**: Optimization Agent

```json
{
  "type": "analysis_result",
  "source": "analysis_agent",
  "target": "optimization_agent",
  "iteration": 1,
  "timestamp": "2024-01-01T00:00:00Z",
  "request_id": "uuid",
  "data": {
    "gap_id": "TiledCopy",
    "c_cutlass": {
      "class": "TiledCopy",
      "file": "include/cute/atom/copy_atom.hpp:188",
      "key_methods": ["tidfrg_S", "tidfrg_D", "partition_S", "partition_D"],
      "template_params": ["CopyAtom", "LayoutCopy_TV", "ShapeTiler_MN"]
    },
    "ascendc_status": "missing",
    "priority": "P0",
    "suggestion": "为 CopyAtom 添加 TiledCopy 线程分块抽象",
    "estimated_improvement_pct": 20
  }
}
```

### 3.2 Optimized Code

**从**: Optimization Agent  
**到**: Testing Agent

```json
{
  "type": "optimized_code",
  "source": "optimization_agent",
  "target": "testing_agent",
  "iteration": 1,
  "timestamp": "2024-01-01T00:00:00Z",
  "request_id": "uuid",
  "data": {
    "files": [
      {
        "path": "impl/tensor_api/atom/tiled_copy_impl.h",
        "content": "// 新增 TiledCopy 实现...",
        "action": "create"
      },
      {
        "path": "impl/tensor_api/atom/tiled_copy.h",
        "content": "// 新增 TiledCopy 头文件...",
        "action": "create"
      }
    ],
    "changes": [
      "新增 TiledCopy 类",
      "添加 ThrCopy 分块",
      "实现 partition_S/D 方法"
    ],
    "dependencies": ["copy_atom_impl.h", "layout_impl.h"]
  }
}
```

### 3.3 Test Report

**从**: Testing Agent  
**到**: Orchestrator

```json
{
  "type": "test_report",
  "source": "testing_agent",
  "target": "orchestrator",
  "iteration": 1,
  "timestamp": "2024-01-01T00:00:00Z",
  "request_id": "uuid",
  "data": {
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
}
```

### 3.4 Feedback

**从**: Orchestrator  
**到**: Optimization Agent

```json
{
  "type": "feedback",
  "source": "orchestrator",
  "target": "optimization_agent",
  "iteration": 2,
  "timestamp": "2024-01-01T00:00:00Z",
  "request_id": "uuid",
  "data": {
    "current_code": {
      "files": [...]
    },
    "performance_history": [
      {
        "iteration": 1,
        "improvement_pct": 28.9,
        "latency_us": 32.1
      }
    ],
    "next_suggestion": "增大 Tile 尺寸以提高数据复用",
    "constraints": {
      "max_tile_size": 128,
      "ub_limit_kb": 192
    }
  }
}
```

### 3.5 Stop Signal

**从**: Orchestrator  
**到**: All Agents

```json
{
  "type": "stop_signal",
  "source": "orchestrator",
  "target": "all",
  "iteration": 3,
  "timestamp": "2024-01-01T00:00:00Z",
  "request_id": "uuid",
  "data": {
    "reason": "optimization_completed",
    "final_improvement_pct": 31.2,
    "status": "completed"
  }
}
```

---

## 4. 通信流程

### 4.1 完整流程

```
┌─────────────────────────────────────────────────────────────┐
│                    完整通信流程                               │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. Orchestrator → Analysis Agent                           │
│     ├─ 消息类型: start_analysis                             │
│     └─ 数据: { target: "TiledCopy" }                       │
│                                                             │
│  2. Analysis Agent → Optimization Agent                     │
│     ├─ 消息类型: analysis_result                            │
│     └─ 数据: { gap_id: "TiledCopy", priority: "P0" }       │
│                                                             │
│  3. Optimization Agent → Testing Agent                      │
│     ├─ 消息类型: optimized_code                             │
│     └─ 数据: { files: [...], changes: [...] }               │
│                                                             │
│  4. Testing Agent → Orchestrator                            │
│     ├─ 消息类型: test_report                                │
│     └─ 数据: { improvement_pct: 28.9 }                      │
│                                                             │
│  5. Orchestrator → Optimization Agent (反馈)                │
│     ├─ 消息类型: feedback                                   │
│     └─ 数据: { next_suggestion: "..." }                     │
│                                                             │
│  6. 重复 2-5 直到终止条件满足                                │
│                                                             │
│  7. Orchestrator → All Agents                               │
│     ├─ 消息类型: stop_signal                                │
│     └─ 数据: { reason: "completed" }                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 简化流程

```python
def run_optimization_loop():
    """运行优化循环"""
    
    # 1. 分析
    analysis = analysis_agent.analyze(target)
    
    # 2. 优化
    optimized_code = optimization_agent.optimize(analysis)
    
    # 3. 测试
    test_report = testing_agent.test(optimized_code)
    
    # 4. 评估
    if test_report.improvement < threshold:
        # 终止
        return generate_report()
    
    # 5. 反馈
    feedback = generate_feedback(test_report)
    optimization_agent.receive_feedback(feedback)
    
    # 6. 继续循环
    goto 1
```

---

## 5. 错误处理

### 5.1 超时处理

```python
def send_with_timeout(agent, message, timeout=30):
    """带超时的消息发送"""
    try:
        response = agent.receive(message)
        return response
    except TimeoutError:
        log_warning(f"Agent {agent.name} 响应超时")
        return None
```

### 5.2 重试机制

```python
def send_with_retry(agent, message, max_retries=3):
    """带重试的消息发送"""
    for attempt in range(max_retries):
        try:
            response = agent.receive(message)
            return response
        except Exception as e:
            log_warning(f"尝试 {attempt + 1} 失败: {e}")
            if attempt == max_retries - 1:
                raise
```

### 5.3 错误恢复

```python
def handle_communication_error(error, agent, message):
    """处理通信错误"""
    if isinstance(error, TimeoutError):
        # 超时：跳过当前迭代
        log_error(f"Agent {agent.name} 超时，跳过迭代")
        return None
    
    elif isinstance(error, CompilationError):
        # 编译错误：停止优化
        log_error(f"编译错误: {error.message}")
        return stop_signal("compilation_failed")
    
    elif isinstance(error, TestFailureError):
        # 测试失败：停止优化
        log_error(f"测试失败: {error.message}")
        return stop_signal("test_failed")
    
    else:
        # 其他错误：重试
        log_error(f"未知错误: {error}")
        return send_with_retry(agent, message)
```

---

## 6. 日志与监控

### 6.1 日志格式

```json
{
  "timestamp": "2024-01-01T00:00:00Z",
  "level": "INFO",
  "agent": "orchestrator",
  "event": "message_sent",
  "details": {
    "type": "analysis_result",
    "source": "analysis_agent",
    "target": "optimization_agent",
    "iteration": 1
  }
}
```

### 6.2 监控指标

| 指标 | 说明 |
|------|------|
| message_count | 消息总数 |
| average_response_time | 平均响应时间 |
| error_rate | 错误率 |
| timeout_rate | 超时率 |

### 6.3 调试命令

```bash
# 查看通信日志
tail -f logs/communication.log

# 过滤特定 Agent
grep "orchestrator" logs/communication.log

# 过滤特定消息类型
grep "analysis_result" logs/communication.log
```

---

## 7. 配置

### 7.1 通信配置

```python
COMMUNICATION_CONFIG = {
    "timeout": 30,  # 秒
    "max_retries": 3,
    "retry_delay": 5,  # 秒
    "log_level": "INFO",
    "enable_file_logging": True,
    "log_dir": "logs"
}
```

### 7.2 Agent 配置

```python
AGENT_CONFIG = {
    "analysis_agent": {
        "name": "analysis_agent",
        "skills": ["cutlass-expert", "tensor-expert", "kernel-extension-architect"],
        "timeout": 60
    },
    "optimization_agent": {
        "name": "optimization_agent",
        "skills": ["optimization-agent"],
        "timeout": 120
    },
    "testing_agent": {
        "name": "testing_agent",
        "skills": ["testing-agent"],
        "timeout": 180
    }
}
```

---

## 8. 安全考虑

### 8.1 输入验证

```python
def validate_message(message):
    """验证消息格式"""
    required_fields = ["type", "source", "target", "iteration", "timestamp"]
    for field in required_fields:
        if field not in message:
            raise ValueError(f"缺少必需字段: {field}")
    
    # 验证类型
    valid_types = [
        "analysis_result", "optimized_code", "test_report",
        "feedback", "stop_signal", "start_analysis"
    ]
    if message["type"] not in valid_types:
        raise ValueError(f"无效的消息类型: {message['type']}")
    
    return True
```

### 8.2 权限控制

```python
def check_permission(source, target, message_type):
    """检查权限"""
    permissions = {
        "analysis_agent": ["optimized_code", "analysis_result"],
        "optimization_agent": ["test_report", "optimized_code"],
        "testing_agent": ["test_report"],
        "orchestrator": ["feedback", "stop_signal", "start_analysis"]
    }
    
    if source not in permissions:
        return False
    
    if message_type not in permissions[source]:
        return False
    
    return True
```
