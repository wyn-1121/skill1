# Loop Control Logic

## Overview

循环控制逻辑是 Orchestrator 的核心，负责：
1. 管理优化循环
2. 决定终止条件
3. 跟踪迭代状态
4. 输出最终报告

---

## 1. 循环状态机

### 状态定义

```
┌─────────────────────────────────────────────────────────────┐
│                      State Machine                          │
├─────────────────────────────────────────────────────────────┤
│  INIT → ANALYZING → OPTIMIZING → TESTING → EVALUATING      │
│    ↑                                               │       │
│    └───────────────────────────────────────────────┘       │
│                    (continue if improvement >= 5%)         │
│                                                             │
│  EVALUATING → COMPLETED (if improvement < 5%)              │
│  EVALUATING → FAILED (if compilation/test fails)           │
│  EVALUATING → MAX_ITERATIONS (if iteration >= 10)          │
└─────────────────────────────────────────────────────────────┘
```

### 状态转换

| 当前状态 | 下一个状态 | 条件 |
|---------|-----------|------|
| INIT | ANALYZING | 开始优化 |
| ANALYZING | OPTIMIZING | 分析完成 |
| OPTIMIZING | TESTING | 优化完成 |
| TESTING | EVALUATING | 测试完成 |
| EVALUATING | ANALYZING | improvement >= 5% |
| EVALUATING | COMPLETED | improvement < 5% |
| EVALUATING | FAILED | 编译/测试失败 |
| EVALUATING | MAX_ITERATIONS | iteration >= 10 |

---

## 2. 循环控制算法

### 主循环

```python
class LoopController:
    def __init__(self, target, max_iterations=10, threshold=0.05):
        self.target = target
        self.max_iterations = max_iterations
        self.threshold = threshold
        self.iteration = 0
        self.state = "INIT"
        self.history = []
        self.current_code = None
        self.baseline_performance = None
        
    def run(self):
        """运行优化循环"""
        while True:
            # 根据状态执行相应操作
            if self.state == "INIT":
                self._init()
            elif self.state == "ANALYZING":
                self._analyze()
            elif self.state == "OPTIMIZING":
                self._optimize()
            elif self.state == "TESTING":
                self._test()
            elif self.state == "EVALUATING":
                should_continue = self._evaluate()
                if not should_continue:
                    break
            
            # 检查最大迭代次数
            if self.iteration >= self.max_iterations:
                self.state = "MAX_ITERATIONS"
                break
        
        return self._generate_report()
    
    def _init(self):
        """初始化"""
        self.iteration = 0
        self.state = "ANALYZING"
        
    def _analyze(self):
        """调用 Analysis Agent"""
        analysis = analysis_agent.analyze(
            target=self.target,
            current_code=self.current_code
        )
        self.current_analysis = analysis
        self.state = "OPTIMIZING"
        
    def _optimize(self):
        """调用 Optimization Agent"""
        optimized = optimization_agent.optimize(
            analysis=self.current_analysis,
            current_code=self.current_code
        )
        self.current_code = optimized
        self.state = "TESTING"
        
    def _test(self):
        """调用 Testing Agent"""
        test_report = testing_agent.test(self.current_code)
        self.current_test_report = test_report
        self.state = "EVALUATING"
        
    def _evaluate(self):
        """评估是否继续"""
        self.iteration += 1
        
        # 计算提升
        if self.baseline_performance is None:
            self.baseline_performance = self.current_test_report.performance
        
        improvement = self._calculate_improvement()
        
        # 记录历史
        self.history.append({
            "iteration": self.iteration,
            "improvement": improvement,
            "performance": self.current_test_report.performance
        })
        
        # 检查终止条件
        if improvement < self.threshold:
            self.state = "COMPLETED"
            return False
        
        if self.current_test_report.compilation == "fail":
            self.state = "FAILED"
            return False
        
        if self.current_test_report.correctness == "fail":
            self.state = "FAILED"
            return False
        
        # 继续优化
        self.state = "ANALYZING"
        return True
    
    def _calculate_improvement(self):
        """计算性能提升"""
        baseline = self.baseline_performance.latency_us
        current = self.current_test_report.performance.latency_us
        return (baseline - current) / baseline
```

---

## 3. 终止条件详解

### 条件 1: 性能提升阈值

```python
def check_improvement_threshold(self, improvement):
    """检查性能提升是否低于阈值"""
    return improvement < self.threshold  # 默认 5%
```

**触发场景**:
- 优化已达到瓶颈
- 进一步优化空间有限
- 边际收益递减

### 条件 2: 编译失败

```python
def check_compilation(self, test_report):
    """检查编译是否成功"""
    return test_report.compilation == "fail"
```

**触发场景**:
- 语法错误
- 类型不匹配
- 依赖缺失

### 条件 3: 测试失败

```python
def check_correctness(self, test_report):
    """检查测试是否通过"""
    return test_report.correctness == "fail"
```

**触发场景**:
- 结果错误
- 精度不达标
- 边界条件失败

### 条件 4: 最大迭代次数

```python
def check_max_iterations(self):
    """检查是否达到最大迭代次数"""
    return self.iteration >= self.max_iterations  # 默认 10
```

**触发场景**:
- 防止无限循环
- 资源限制
- 时间限制

---

## 4. 状态跟踪

### 迭代历史

```python
class IterationRecord:
    def __init__(self):
        self.iteration = 0
        self.analysis = None
        self.optimization = None
        self.test_report = None
        self.improvement = 0.0
        self.timestamp = None
        
    def to_dict(self):
        return {
            "iteration": self.iteration,
            "analysis": self.analysis,
            "optimization": self.optimization,
            "test_report": self.test_report,
            "improvement": self.improvement,
            "timestamp": self.timestamp
        }
```

### 累计统计

```python
class Statistics:
    def __init__(self):
        self.total_iterations = 0
        self.total_improvement = 0.0
        self.best_iteration = None
        self.worst_iteration = None
        self.average_improvement = 0.0
        
    def update(self, iteration_record):
        self.total_iterations += 1
        self.total_improvement += iteration_record.improvement
        
        if self.best_iteration is None or \
           iteration_record.improvement > self.best_iteration.improvement:
            self.best_iteration = iteration_record
            
        if self.worst_iteration is None or \
           iteration_record.improvement < self.worst_iteration.improvement:
            self.worst_iteration = iteration_record
            
        self.average_improvement = \
            self.total_improvement / self.total_iterations
```

---

## 5. 输出报告

### 报告结构

```python
class OptimizationReport:
    def __init__(self):
        self.status = None  # completed / failed / max_iterations
        self.target = None
        self.iterations = 0
        self.total_improvement_pct = 0.0
        self.final_metrics = {}
        self.optimizations_applied = []
        self.code_files_modified = []
        self.iteration_details = []
        
    def to_json(self):
        return {
            "status": self.status,
            "target": self.target,
            "iterations": self.iterations,
            "total_improvement_pct": self.total_improvement_pct,
            "final_metrics": self.final_metrics,
            "optimizations_applied": self.optimizations_applied,
            "code_files_modified": self.code_files_modified,
            "iteration_details": self.iteration_details
        }
```

### 报告生成

```python
def _generate_report(self):
    """生成最终报告"""
    report = OptimizationReport()
    report.status = self.state
    report.target = self.target
    report.iterations = self.iteration
    report.total_improvement_pct = self.history[-1]["improvement"] * 100
    report.final_metrics = self.current_test_report.performance
    report.iteration_details = self.history
    
    # 收集所有优化
    for record in self.history:
        if "optimization" in record:
            report.optimizations_applied.append(record["optimization"])
    
    # 收集所有修改的文件
    for record in self.history:
        if "files" in record:
            report.code_files_modified.extend(record["files"])
    
    return report
```

---

## 6. 错误处理

### 异常类型

| 异常 | 处理方式 |
|------|---------|
| 分析失败 | 重试 1 次，失败则停止 |
| 优化失败 | 回退到上一个版本，继续循环 |
| 编译失败 | 立即停止，输出错误信息 |
| 测试失败 | 立即停止，输出错误信息 |
| 超时 | 停止当前迭代，继续下一个 |

### 回退机制

```python
def _rollback(self):
    """回退到上一个版本"""
    if len(self.history) > 1:
        self.current_code = self.history[-2]["code"]
        self.state = "ANALYZING"
    else:
        self.state = "FAILED"
```

---

## 7. 配置参数

### 默认配置

```python
DEFAULT_CONFIG = {
    "max_iterations": 10,
    "threshold": 0.05,  # 5%
    "timeout_per_iteration": 300,  # 5 分钟
    "retry_analysis": 1,
    "rollback_on_optimization_failure": True
}
```

### 自定义配置

```python
class LoopConfig:
    def __init__(self, **kwargs):
        self.max_iterations = kwargs.get("max_iterations", 10)
        self.threshold = kwargs.get("threshold", 0.05)
        self.timeout_per_iteration = kwargs.get("timeout_per_iteration", 300)
        self.retry_analysis = kwargs.get("retry_analysis", 1)
        self.rollback_on_optimization_failure = \
            kwargs.get("rollback_on_optimization_failure", True)
```

---

## 8. 调试与日志

### 日志级别

```python
LOG_LEVELS = {
    "DEBUG": 0,
    "INFO": 1,
    "WARNING": 2,
    "ERROR": 3,
    "CRITICAL": 4
}
```

### 日志输出

```python
def _log(self, level, message):
    """输出日志"""
    if level >= self.log_level:
        timestamp = datetime.now().isoformat()
        print(f"[{timestamp}] [{level}] {message}")
```

### 调试信息

```python
def _debug_state(self):
    """输出调试信息"""
    self._log(LOG_LEVELS["DEBUG"], f"State: {self.state}")
    self._log(LOG_LEVELS["DEBUG"], f"Iteration: {self.iteration}")
    self._log(LOG_LEVELS["DEBUG"], f"History length: {len(self.history)}")
```
