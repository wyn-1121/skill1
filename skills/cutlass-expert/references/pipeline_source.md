# Pipeline 源码深度分析

> **核心文件**: `include/cutlass/pipeline/sm90_pipeline.hpp` (1388 行)
> **Barrier 基础**: `include/cutlass/arch/barrier.h`

---

## 1. 设计架构

CUTLASS 3.x 的 Pipeline 系统对标 Hopper (SM90) 的异步拷贝 TMA，核心目标是隐藏 Global Memory → Shared Memory 的数据搬运延迟。

```
生产者 (Producer WGM)              消费者 (Consumer WGM)
  │                                     │
  ├─ producer_try_acquire(index)        ├─ consumer_try_wait(index)
  │   → 等待 empty_barrier[index]       │   → 等待 full_barrier[index]
  │      (确认该 stage 可被写入)         │      (确认数据已就绪)
  │                                     │
  ├─ TMA Load (async copy)             ├─ cp.async.bulk (SMEM→RF)
  │                                     │
  ├─ producer_commit(index, bytes)      ├─ consumer_release(index)
  │   → 通知 full_barrier[index]        │   → 通知 empty_barrier[index]
  │      (数据就绪)                      │      (stage 可复用)
  │                                     │
  ├─ pipeline_state++                   ├─ pipeline_state++
      下一 stage                         下一 stage
```

---

## 2. PipelineState `<Stages>` (`sm90_pipeline.hpp:171-250`)

管理 Pipeline 中的"当前在哪个 stage"和"当前 phase"。

```cpp
template <uint32_t Stages_>
struct PipelineState {
    static constexpr uint32_t Stages = Stages_;

    int index_ = 0;       // 当前 stage 索引 [0, Stages-1]
    uint32_t phase_ = 0;  // 当前 phase (0 或 1)
    uint32_t count_ = 0;  // 已完成的迭代计数

    int     index() const;     // 返回当前 index
    uint32_t phase() const;    // 返回当前 phase
    uint32_t count() const;    // 返回当前 count

    void operator++() {
        // index 递增; 当 index == Stages 时:
        //   index 归零, phase 翻转 (0↔1)
        // count 累加
    }
};
```

### Phase 机制

Phase 解决"同一 stage 写入多次后 barrier 计数不清零"的问题。Barrier 本身的值是一维的，靠 phase bit 区分"第 N 轮写入"和"第 N+1 轮写入"。

```
Stages=4:
  index:  0 → 1 → 2 → 3 → 0 → 1 → ...
  phase:  0   0   0   0   1   1   ...
  count:  0   1   2   3   4   5   ...
```

---

## 3. PipelineTmaAsync `<Stages>` (`sm90_pipeline.hpp:270-642`)

### 模板参数

```cpp
template <int Stages_>
class PipelineTmaAsync;
```

### 类型别名

```cpp
using FullBarrier  = cutlass::arch::ClusterTransactionBarrier;  // 生产者写完后通知
using EmptyBarrier = cutlass::arch::ClusterBarrier;              // 消费者读完后通知
```

- `ClusterTransactionBarrier`: 支持 `arrive()` 携带 transaction byte count，硬件用字节数判断 DMA 完成
- `ClusterBarrier`: 标准的 CUDA mbarrier，支持 `arrive()` 和 `wait()`

### SharedStorage (`:280-283`)

```cpp
struct SharedStorage {
    FullBarrier  full_barrier_[Stages];
    EmptyBarrier empty_barrier_[Stages];
};
```

每个 stage 一对 barrier，共 2×Stages 个。

### ThreadCategory (`:285-290`)

```cpp
enum class ThreadCategory {
    NonParticipant,    // 不参与 pipeline 的线程
    Producer,          // 仅生产者
    Consumer,          // 仅消费者
    ProducerConsumer   // 既是生产者也是消费者
};
```

### Params (`:292-299`)

```cpp
struct Params {
    uint32_t transaction_bytes = 0;                       // TMA 每次传输的字节数
    ThreadCategory role = ThreadCategory::NonParticipant; // 线程角色
    uint32_t is_leader = 0;                              // 是否为 leader 线程
    uint32_t num_consumers = 0;                          // 消费者线程数
    uint32_t num_producers = 1;                          // 生产者线程数
    int initializing_warp = 0;                           // 初始化 warp ID
};
```

### Producer API

| 方法 | 行号 | 签名 | 说明 |
|------|------|------|------|
| `producer_try_acquire` | 419-422 | `ProducerToken producer_try_acquire(PipelineState, uint32_t skip_wait=false)` | 尝试获取 stage，可选跳过等待 |
| `producer_acquire` | 424-427 | `void producer_acquire(PipelineState)` | 阻塞等待 stage 可用 |
| `producer_acquire` | 429-432 | `void producer_acquire(PipelineState, ProducerToken)` | 用之前 try_acquire 的 token 确认 |
| `producer_commit` | 434-437 | `void producer_commit(PipelineState, uint32_t bytes)` | 通知 DMA 完成 (bytes 字节) |
| `producer_commit` | 439-443 | `void producer_commit(PipelineState, UserDefinedArriveOp&&)` | 自定义 arrive 操作 |
| `producer_tail` | 447-454 | `void producer_tail(PipelineState)` | 最后一个 producer stage 的标记 |
| `producer_get_barrier` | 456-459 | `ProducerBarrierType* producer_get_barrier(PipelineState)` | 获取底层 barrier 指针 |
| `producer_expect_transaction` | 461-464 | `void producer_expect_transaction(PipelineState, uint32_t)` | 预声明传输字节数 |

### Consumer API

| 方法 | 行号 | 签名 | 说明 |
|------|------|------|------|
| `consumer_try_wait` | 469-472 | `ConsumerToken consumer_try_wait(PipelineState, uint32_t skip_wait=false)` | 尝试等待数据就绪 |
| `consumer_test_wait` | 474-477 | `ConsumerToken consumer_test_wait(PipelineState, uint32_t skip_wait=false)` | 非阻塞测试 |
| `consumer_wait` | 479-482 | `void consumer_wait(PipelineState)` | 阻塞等待数据就绪 |
| `consumer_wait` | 484-487 | `void consumer_wait(PipelineState, ConsumerToken)` | 用 token 确认等待 |
| `consumer_release` | 489-492 | `void consumer_release(PipelineState)` | 释放 stage（通知 empty_barrier） |

### ArrivalToken / ProducerToken / ConsumerToken (`:118-166`)

```cpp
class ArrivalToken {         // producer_try_acquire 返回值
    BarrierStatus status;    // WaitAgain | WaitDone
};
using ProducerToken = ArrivalToken;   // 生产者 token
using ConsumerToken = ArrivalToken;   // 消费者 token

enum class BarrierStatus : uint32_t {
    WaitAgain = 0,   // barrier 尚未满足条件，需要 wait
    WaitDone  = 1,   // barrier 已满足，无需额外等待
};
```

---

## 4. 使用模式

### 基本 Producer-Consumer 循环

```cpp
using Pipeline = cutlass::PipelineTmaAsync<2>;  // 2 stages (double buffering)

// 初始化 SharedStorage
__shared__ Pipeline::SharedStorage smem_pipe;

Pipeline pipeline(smem_pipe, params, cluster_shape);
PipelineState state;

// === Producer ===
if (pipeline_is_producer(role)) {
    pipeline.producer_acquire(state);                       // 等 empty_barrier
    // TMA Load: cp.async.bulk.tensor...
    pipeline.producer_commit(state, transaction_bytes);     // 通知 full_barrier
    ++state;
}

// === Consumer ===
if (pipeline_is_consumer(role)) {
    pipeline.consumer_wait(state);                          // 等 full_barrier
    // 消费数据: cp.async.bulk (SMEM→RF)
    //          mma.call(...)
    pipeline.consumer_release(state);                       // 通知 empty_barrier
    ++state;
}
```

### 预交易 (producer_expect_transaction)

```cpp
// 在 TMA 发射前预声明字节数，允许消费者提前计算预期
pipeline.producer_expect_transaction(state, transaction_bytes);
// ... 发射 TMA ...
pipeline.producer_commit(state, transaction_bytes);
```

### 非阻塞模式 (try 系列)

```cpp
auto token = pipeline.producer_try_acquire(state);
if (token == BarrierStatus::WaitDone) {
    // barrier 已满足，可以直接走 fast path
    pipeline.producer_acquire(state, token);
} else {
    // 需要等待
    pipeline.producer_acquire(state);
}
```

---

## 5. 其他 Pipeline 变体

### PipelineTmaStore `<Stages, UnacquiredStages>` (`:650-757`)

TMA Store 专用，管理 Epilogue 写出到 GMEM 的 pipeline。
- `UnacquiredStages` 默认 `Stages-1`，预分配未获取的 stage

### PipelineTransactionAsync `<Stages>` (`:765-992`)

用于 TMA 操作但没有 Transaction Barrier 的场景（如 SM90 Bulk Copy G2S/S2G）。

### PipelineAsync `<Stages>` (`:1014-1240`)

使用普通 `ClusterBarrier`（非 Transaction Barrier），用于不带 TMA 的 async copy（如 cp.async）。

### OrderedSequenceBarrier `<SequenceDepth, SequenceLength>` (`:1262-1357`)

有序序列 barrier，用于保持多操作间的严格顺序（如 persistent kernel 的 tile 调度）。

---

## 6. 生产者/消费者判断工具函数

```cpp
bool pipeline_is_producer(ThreadCategory role);  // role ∈ {Producer, ProducerConsumer}
bool pipeline_is_consumer(ThreadCategory role);  // role ∈ {Consumer, ProducerConsumer}

// spread_arrivals: 将 arrive 操作分散到 warp 内所有线程
void spread_arrivals_to_warp(int lane_id);
void spread_arrivals_to_warpgroup(int lane_id, int signal_warp);
```

---

## 7. 与 CUTLASS 2.x (SM80) 的 Pipeline 差异

| 维度 | SM80 Pipeline (cp.async) | SM90 Pipeline (TMA) |
|------|-------------------------|---------------------|
| Barrier 类型 | `__syncthreads()` + producer/consumer 计数变量 | `ClusterTransactionBarrier` + `ClusterBarrier` |
| DMA 完成通知 | 隐式（`cp.async.commit_group` + `cp.async.wait_group`） | 显式 (`producer_commit(bytes)`) |
| Transaction 字节 | 不跟踪 | `producer_expect_transaction(bytes)` 精确跟踪 |
| 线程角色 | 非显式（手动管理） | `ThreadCategory` 枚举显式标记 |
| Phase 管理 | 手动 | `PipelineState` 自动翻转 |

---

## 8. AscendC 侧对照

AscendC 没有高级 Pipeline 抽象，只有底层 `PipeBarrier` 原语：
- `PipeBarrier<PIPE_MTE2>()` — 等待 GM→UB 完成
- `PipeBarrier<PIPE_MTE3>()` — 等待 UB→GM 完成
- `PipeBarrier<PIPE_V>()`  — Vector 管道同步
- `PipeBarrier<PIPE_M>()`  — Cube/矩阵管道同步

CUTLASS 的 `PipelineTmaAsync` 把屏障轮转、阶段索引、phase 翻转、producer/consumer 角色分离全部封装在一个类型里，而 AscendC 用户需要手动管理所有这些。
