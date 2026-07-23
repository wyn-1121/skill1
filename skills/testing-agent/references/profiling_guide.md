# Profiling Guide

## Overview

性能分析指南定义了如何 profiling AscendC 算子的性能。

---

## 1. Profiling 工具

### 1.1 ascendc-prof

```bash
# 基本 profiling
ascendc-prof ./test_operator

# 详细 profiling（各阶段时间）
ascendc-prof --detail ./test_operator

# 输出到文件
ascendc-prof --output profiling_result.json ./test_operator

# 多轮 profiling 求平均
ascendc-prof --iterations 5 ./test_operator
```

### 1.2 npu-smi

```bash
# 查看 NPU 状态
npu-smi info

# 实时监控
watch -n 1 npu-smi info

# 查看所有 NPU
npu-smi info -l

# 查看 NPU 详细信息
npu-smi info -t board -i 0
```

### 1.3 CANN Profiler

```bash
# 使能 Profiling
export PROFILING_MODE=true
export PROFILING_OPTIONS=output=./profiling_data

# 运行算子
./test_operator

# 生成报告
profiling_data/*.json
```

---

## 2. 性能指标

### 2.1 指标定义

| 指标 | 计算方式 | 说明 | 目标 |
|------|---------|------|------|
| 延迟 | `end_time - start_time` | 算子执行总时间 | 越低越好 |
| 计算时间 | Mmad 执行时间 | Cube 计算时间 | 占比越高越好 |
| 搬运时间 | Copy 总时间 | GM↔L1↔L0 时间 | 占比越低越好 |
| 带宽利用率 | `data_size / transfer_time / theoretical_bandwidth` | 内存带宽使用率 | >60% |
| 计算利用率 | `compute_time / total_time` | Cube 使用率 | >70% |

### 2.2 指标收集

```bash
# 收集延迟数据
ascendc-prof ./test_operator | grep "latency"

# 收集各阶段时间
ascendc-prof --detail ./test_operator

# 输出示例
# my_operator total latency: 45.2 us
# - GM→L1: 12.3 us (27.2%)
# - L1→L0: 8.1 us (17.9%)
# - Mmad: 18.5 us (40.9%)
# - L0C→GM: 6.3 us (13.9%)
# - Cube utilization: 40.9%
# - Memory bandwidth utilization: 52.3%
```

### 2.3 基准测试

```bash
# 运行基准测试
./test_operator

# 收集基线数据
ascendc-prof --iterations 10 --output baseline.json ./test_operator_baseline

# 收集优化后数据
ascendc-prof --iterations 10 --output optimized.json ./test_operator_optimized

# 对比
ascendc-prof --compare baseline.json optimized.json
```

---

## 3. 瓶颈分析

### 3.1 瓶颈类型

| 瓶颈类型 | 特征 | 原因 | 解决方案 |
|---------|------|------|---------|
| 计算瓶颈 | Cube 利用率高 (>80%)，但总延迟长 | Tile 太小 | 增大 Tile |
| 内存瓶颈 | 搬运时间长 (>50%) | 数据搬运慢 | 向量化、Pipeline |
| 同步瓶颈 | PipeBarrier 等待时间长 | 同步过多 | 重叠计算与搬运 |
| 资源瓶颈 | 寄存器/UB 溢出 | 资源不足 | 减小 Tile |

### 3.2 瓶颈诊断

```python
def diagnose_bottleneck(profile_data):
    """诊断性能瓶颈"""
    total = profile_data["total_latency_us"]
    compute = profile_data["mmad_latency_us"]
    copy_gm_l1 = profile_data["copy_gm_l1_latency_us"]
    copy_l1_l0 = profile_data["copy_l1_l0_latency_us"]
    copy_result = profile_data["copy_result_latency_us"]
    
    results = {}
    
    # 计算瓶颈检测
    if compute / total > 0.7:
        results["type"] = "compute_bound"
        results["suggestion"] = "增大 Tile 尺寸以提高计算密度"
    
    # 内存瓶颈检测
    copy_total = copy_gm_l1 + copy_l1_l0 + copy_result
    if copy_total / total > 0.5:
        results["type"] = "memory_bound"
        results["suggestion"] = "优化数据搬运 (Pipeline/向量化)"
    
    # 同步瓶颈检测
    sync_time = total - compute - copy_total
    if sync_time / total > 0.3:
        results["type"] = "sync_bound"
        results["suggestion"] = "使用 Pipeline 重叠计算和搬运"
    
    return results
```

### 3.3 瓶颈分析示例

```bash
# 案例 1: 计算瓶颈
ascendc-prof ./small_tile_test
# Output:
# - Mmad: 42.1 us (82.3%)
# - Copy: 7.5 us (14.7%)
# - Other: 1.5 us (2.9%)
# → 瓶颈: 计算
# → 建议: 增大 Tile (128→256)

# 案例 2: 内存瓶颈
ascendc-prof ./large_copy_test
# Output:
# - Mmad: 8.5 us (18.8%)
# - Copy: 35.2 us (77.9%)
# - Other: 1.5 us (3.3%)
# → 瓶颈: 内存
# → 建议: Pipeline 重叠搬运和计算
```

---

## 4. 优化验证

### 4.1 A/B 测试

```bash
# 基线版本
ascendc-prof --iterations 10 --output baseline.json ./test_baseline

# 优化版本
ascendc-prof --iterations 10 --output optimized.json ./test_optimized

# 对比
echo "Baseline: $(cat baseline.json | jq '.latency_us') us"
echo "Optimized: $(cat optimized.json | jq '.latency_us') us"
echo "Improvement: $(echo "scale=2; ($(cat baseline.json | jq '.latency_us') - $(cat optimized.json | jq '.latency_us')) / $(cat baseline.json | jq '.latency_us') * 100" | bc)%"
```

### 4.2 稳定性验证

```bash
# 多轮测试
for i in {1..10}; do
    ascendc-prof ./test_operator | grep "total latency" | awk '{print $4}'
done | awk '{sum+=$1; n++} END {print "avg:", sum/n, "us"}'
```

### 4.3 正确性验证

```bash
# 验证结果正确
./test_operator --verify

# 验证边界条件
./test_operator --M=1 --N=1 --K=1
./test_operator --M=1025 --N=1025 --K=1025
./test_operator --M=0 --N=0 --K=0
```

---

## 5. 性能报告

### 5.1 报告格式

```json
{
  "operator_name": "my_operator",
  "timestamp": "2024-01-01T00:00:00Z",
  "test_config": {
    "M": 128,
    "N": 128,
    "K": 128,
    "dtype": "float16",
    "iterations": 10
  },
  "results": {
    "baseline": {
      "latency_us": 45.2,
      "throughput_gb_s": 8.5,
      "cube_utilization_pct": 40.9,
      "memory_bandwidth_utilization_pct": 52.3
    },
    "optimized": {
      "latency_us": 32.1,
      "throughput_gb_s": 12.5,
      "cube_utilization_pct": 72.3,
      "memory_bandwidth_utilization_pct": 65.8
    },
    "improvement": {
      "latency_pct": 28.9,
      "throughput_pct": 47.1,
      "cube_utilization_pct": 31.4,
      "memory_bandwidth_utilization_pct": 13.5
    }
  },
  "bottleneck": {
    "type": "memory_bound",
    "details": "GM→L1 搬运占总时间的 45%",
    "suggestion": "使用 Pipeline 重叠搬运和计算"
  },
  "phase_breakdown": {
    "GM→L1": {
      "baseline_us": 12.3,
      "optimized_us": 8.1
    },
    "L1→L0": {
      "baseline_us": 8.1,
      "optimized_us": 4.2
    },
    "Mmad": {
      "baseline_us": 18.5,
      "optimized_us": 15.3
    },
    "L0C→GM": {
      "baseline_us": 6.3,
      "optimized_us": 4.5
    }
  }
}
```

### 5.2 报告生成

```python
def generate_performance_report(baseline, optimized):
    """生成性能报告"""
    report = {
        "benchmark_date": datetime.now().isoformat(),
        "test_config": {
            "M": baseline["M"],
            "N": baseline["N"],
            "K": baseline["K"],
            "dtype": "float16"
        },
        "baseline": {
            "latency_us": baseline["latency_us"],
            "throughput_gb_s": baseline["throughput_gb_s"],
            "cube_utilization_pct": baseline["cube_utilization_pct"],
            "memory_bandwidth_utilization_pct": baseline["mem_bw_util_pct"]
        },
        "optimized": {
            "latency_us": optimized["latency_us"],
            "throughput_gb_s": optimized["throughput_gb_s"],
            "cube_utilization_pct": optimized["cube_utilization_pct"],
            "memory_bandwidth_utilization_pct": optimized["mem_bw_util_pct"]
        }
    }
    
    # 计算提升
    for metric in ["latency_us", "throughput_gb_s", 
                   "cube_utilization_pct", "memory_bandwidth_utilization_pct"]:
        baseline_val = baseline[metric]
        optimized_val = optimized[metric]
        improvement = (optimized_val - baseline_val) / baseline_val * 100
        report["improvement"][metric.replace("_us", "_pct").replace("_gb_s", "_pct")] = improvement
    
    return report
```
