# Optimization Benchmarks

## Overview

性能基准测试用例，用于验证优化效果。

---

## 测试用例 1: 基础 GEMM

### 配置

| 参数 | 值 |
|------|-----|
| M | 128 |
| N | 128 |
| K | 128 |
| 数据类型 | float16 |
| Layout A | NZ |
| Layout B | ZN |
| Layout C | NZ |
| 核心数 | 1 |

### 基线

| 指标 | 值 |
|------|-----|
| 延迟 | 45.2 us |
| 吞吐 | 8.5 GB/s |
| Cube 利用率 | 40.9% |
| 内存带宽利用率 | 52.3% |

### 分阶段时间

| 阶段 | 时间 (us) | 占比 |
|------|-----------|------|
| GM→L1 | 12.3 | 27.2% |
| L1→L0 | 8.1 | 17.9% |
| Mmad | 18.5 | 40.9% |
| L0C→GM | 6.3 | 13.9% |

### 目标

| 指标 | 目标值 | 提升 |
|------|--------|------|
| 延迟 | < 35 us | > 22% |
| 吞吐 | > 11 GB/s | > 29% |
| Cube 利用率 | > 60% | +19% |
| 内存带宽利用率 | > 60% | +8% |

---

## 测试用例 2: 大规模 GEMM

### 配置

| 参数 | 值 |
|------|-----|
| M | 1024 |
| N | 1024 |
| K | 1024 |
| 数据类型 | float16 |
| Layout A | NZ |
| Layout B | ZN |
| Layout C | NZ |
| 核心数 | 20 |

### 基线

| 指标 | 值 |
|------|-----|
| 延迟 | 850 us |
| 吞吐 | 12.5 GB/s |
| Cube 利用率 | 55.2% |
| 内存带宽利用率 | 58.7% |

### 分阶段时间

| 阶段 | 时间 (us) | 占比 |
|------|-----------|------|
| GM→L1 | 212.5 | 25.0% |
| L1→L0 | 127.5 | 15.0% |
| Mmad | 382.5 | 45.0% |
| L0C→GM | 127.5 | 15.0% |

### 目标

| 指标 | 目标值 | 提升 |
|------|--------|------|
| 延迟 | < 600 us | > 29% |
| 吞吐 | > 18 GB/s | > 44% |
| Cube 利用率 | > 70% | +15% |
| 内存带宽利用率 | > 65% | +6% |

---

## 测试用例 3: Attention

### 配置

| 参数 | 值 |
|------|-----|
| seq_len | 512 |
| head_dim | 64 |
| num_heads | 8 |
| 数据类型 | float16 |
| 核心数 | 20 |

### 基线

| 指标 | 值 |
|------|-----|
| 延迟 | 120 us |
| 吞吐 | 22.4 GB/s |
| Cube 利用率 | 48.5% |
| 内存带宽利用率 | 55.1% |

### 分阶段时间

| 阶段 | 时间 (us) | 占比 |
|------|-----------|------|
| Q×K^T | 35.0 | 29.2% |
| Softmax | 22.0 | 18.3% |
| P×V | 32.0 | 26.7% |
| 搬运 | 31.0 | 25.8% |

### 目标

| 指标 | 目标值 | 提升 |
|------|--------|------|
| 延迟 | < 90 us | > 25% |
| 吞吐 | > 30 GB/s | > 34% |
| Cube 利用率 | > 65% | +17% |
| 内存带宽利用率 | > 60% | +5% |

---

## 测试用例 4: Softmax

### 配置

| 参数 | 值 |
|------|-----|
| N | 1024 |
| 数据类型 | float16 |
| 核心数 | 20 |

### 基线

| 指标 | 值 |
|------|-----|
| 延迟 | 8.5 us |
| 吞吐 | 48.2 GB/s |
| Cube 利用率 | N/A (Vector 操作) |
| 内存带宽利用率 | 62.5% |

### 分阶段时间

| 阶段 | 时间 (us) | 占比 |
|------|-----------|------|
| Load S | 2.1 | 24.7% |
| ReduceMax | 1.2 | 14.1% |
| Sub+Exp | 2.8 | 32.9% |
| ReduceSum | 1.2 | 14.1% |
| Div | 0.6 | 7.1% |
| Store P | 0.6 | 7.1% |

### 目标

| 指标 | 目标值 | 提升 |
|------|--------|------|
| 延迟 | < 6.5 us | > 23% |
| 吞吐 | > 63 GB/s | > 31% |
| 内存带宽利用率 | > 70% | +8% |

---

## 测试用例 5: 向量加法 A+B

### 配置

| 参数 | 值 |
|------|-----|
| N | 1024 |
| 数据类型 | float32 |
| 核心数 | 1 |

### 基线

| 指标 | 值 |
|------|-----|
| 延迟 | 3.2 us |
| 吞吐 | 12.8 GB/s |
| 内存带宽利用率 | 35.2% |

### 目标

| 指标 | 目标值 | 提升 |
|------|--------|------|
| 延迟 | < 2.5 us | > 22% |
| 吞吐 | > 16 GB/s | > 25% |
| 内存带宽利用率 | > 50% | +15% |

---

## 测试执行

### 基准测试脚本

```bash
#!/bin/bash
# run_benchmarks.sh

BENCHMARKS=(
    "gemm_basic"
    "gemm_large"
    "attention"
    "softmax"
    "vector_add"
)

RESULTS_DIR="benchmark_results"
mkdir -p $RESULTS_DIR

for benchmark in "${BENCHMARKS[@]}"; do
    echo "Running benchmark: $benchmark"
    
    # 基线
    ./test_${benchmark}_baseline > $RESULTS_DIR/${benchmark}_baseline.log
    ascendc-prof --iterations 10 \
        --output $RESULTS_DIR/${benchmark}_baseline.json \
        ./test_${benchmark}_baseline
    
    # 优化后
    ./test_${benchmark}_optimized > $RESULTS_DIR/${benchmark}_optimized.log
    ascendc-prof --iterations 10 \
        --output $RESULTS_DIR/${benchmark}_optimized.json \
        ./test_${benchmark}_optimized
    
    # 对比
    echo "--- ${benchmark} ---"
    echo "Baseline: $(cat $RESULTS_DIR/${benchmark}_baseline.json | jq '.latency_us') us"
    echo "Optimized: $(cat $RESULTS_DIR/${benchmark}_optimized.json | jq '.latency_us') us"
    echo ""
done
```

### 通过标准

```python
PASS_THRESHOLDS = {
    "gemm_basic": {
        "latency_us": 35.0,
        "throughput_gb_s": 11.0,
        "cube_utilization_pct": 60.0
    },
    "gemm_large": {
        "latency_us": 600.0,
        "throughput_gb_s": 18.0,
        "cube_utilization_pct": 70.0
    },
    "attention": {
        "latency_us": 90.0,
        "throughput_gb_s": 30.0,
        "cube_utilization_pct": 65.0
    },
    "softmax": {
        "latency_us": 6.5,
        "throughput_gb_s": 63.0
    },
    "vector_add": {
        "latency_us": 2.5,
        "throughput_gb_s": 16.0
    }
}

def check_pass(benchmark_name, results):
    """检查是否通过"""
    thresholds = PASS_THRESHOLDS[benchmark_name]
    for metric, threshold in thresholds.items():
        if results[metric] > threshold:
            return False
    return True
```
