# 独立优化策略详解

## 策略优先级决策树

```
analyse_kernel()
  ├── 是否包含 Matmul/Cube 计算？
  │   ├── YES → 是否 K 循环 > 2 次？
  │   │   ├── YES → S2(K展开) + S1(Tile寻优)
  │   │   └── NO  → S1(Tile寻优)
  │   ├── 是否多核 + A 矩阵复读？
  │   │   ├── YES → S4(L2Cache)
  │   │   └── NO  → skip
  │   ├── 是否 Copy 和 Mmad 串行？
  │   │   ├── YES → S5(UnitFlag)
  │   │   └── NO  → skip
  │   ├── 是否 GM→L1 搬运占比 > 30%？
  │   │   ├── YES → S3(DoubleBuffer)
  │   │   └── NO  → skip
  │   └── 是否可融合激活函数？
  │       ├── YES → C3(EpilogueFusion)
  │       └── NO  → skip
  └── 是否纯 Vector 计算？
      ├── YES → Vector-specific strategies
      └── NO  → skip
```

## 各策略详细实现

### S1: Tile 形状自动寻优

**算法**:
```python
def find_optimal_tile(M, N, K, dtype_size, arch):
    constraints = ARCH_CONSTRAINTS[arch]
    best = None
    best_metric = 0
    
    for bM in [64, 128, 256, 512]:
        for bN in [64, 128, 256, 512]:
            for bK in [32, 64, 128, 256]:
                if bM * bK * dtype_size > constraints['L0A']: continue
                if bK * bN * dtype_size > constraints['L0B']: continue
                if bM * bN * 4 > constraints['L0C']: continue
                if M % bM != 0 or N % bN != 0 or K % bK != 0: continue
                
                metric = bM * bN * bK  # 单次计算量
                cores = (M // bM) * (N // bN)
                if cores > constraints['max_cores']: continue
                
                if metric > best_metric:
                    best_metric = metric
                    best = (bM, bN, bK, cores)
    return best
```

### S3: 双缓冲策略选择

| 环境 | 策略 | 实现 |
|------|------|------|
| 910B3 + basic_api | A 矩阵 M 轴切半 | 两次 IterateAll，B 复用 |
| 910B3 + basic_api + MDL | L1 split | depthA1=2, stepKa=2 |
| 950 + tensor_api | L1 阶段交错 | 双 L1 buffer，PipeBarrier 控制 |

### S4: L2 Cache 驻留

**原理**: A 矩阵 [M, K] 被多个 core 沿 N 方向重复读取。
将 singleCoreM 减半 → A 数据量减半 → 更容易驻留 L2。

**910B3 实现**:
```cpp
// 关键参数变化
singleCoreM = SINGLE_M / 2;  // 2048 → 1024
numBlocks *= 2;  // core 数翻倍，每个 core 处理数据减半

// Process() 中
for (int i = 0; i < 2; i++) {
    matmulObj.SetTensorA(aGlobal[offsetA + i * (M/2) * K], IS_TRANS_A);
    matmulObj.SetTensorB(bGlobal[offsetB], IS_TRANS_B);  // B 不变
    matmulObj.IterateAll(cGlobal[offsetC + i * (M/2) * N]);
}
```

### S5: UnitFlag 重叠

**910B3**:
```cpp
mmCFG.enUnitFlag = true;  // MatmulConfig 中设置
```

**950**:
```cpp
MmadParams para{baseM, baseN, baseK, 3, kIter == 0};
// unitFlag=3 → CopyL0C→GM 可与后续 Mmad 重叠
```

### S7: 同步原语选择

| 场景 | 推荐 | 原因 |
|------|------|------|
| 同一 pipe 的 producer→consumer | PipeBarrier | 语义清晰，开销小 |
| 多 pipe 协同 (MTE2→MTE1→M) | Mutex | 控制粒度更细 |
| 热循环中 | PipeBarrier | 避免 Lock/Unlock 开销 |
| 非热路径 | Mutex | 灵活性高 |

## 硬件约束速查

| 约束 | 910B3 | 950 |
|------|-------|-----|
| L0A max | 16 KB | 16 KB |
| L0B max | 48 KB | 48 KB |
| L0C max | 64 KB | 64 KB |
| L1 max | 1 MB | 1 MB |
| UB max | 192 KB | 192 KB |
| AI Core total | 20 | 32 |
| NZ/ZN 对齐 | M%16==0, N%16==0, K%16==0 | 同 |
| C0 (fp16) | 16 | 16 |
