# Kernel Agent Skills

昇腾 AI 处理器算子开发的多 Agent 协同 Skills 集合。基于 opencode 框架，覆盖 CUTLASS 源码分析、AscendC Tensor API 开发、跨平台接口对比、算子优化、自动化测试等场景。

## Skills 列表

| Skill | 职责 | 触发场景 |
|-------|------|---------|
| `cutlass-expert` | NVIDIA CUTLASS/CuTe 源码级专家 | GEMM Kernel、Tensor Core MMA、Copy Atom、Pipeline、Epilogue |
| `tensor-expert` | AscendC Tensor API 内核专家 | LocalTensor/GlobalTensor、Mmad、Copy、Layout、Cube/Vector |
| `kernel-extension-architect` | CUTLASS ↔ AscendC 精确 API 级对照 | 接口迁移、跨平台对比、API 设计 |
| `optimization-agent` | AscendC 算子独立优化引擎 | 源码分析、瓶颈识别、硬件感知优化、910B3/950 |
| `orchestrator` | 多 Agent 协同优化调度器 | 优化循环管理、Agent 协同、自动优化 |
| `testing-agent` | 编译测试 Agent | 编译、性能 profiling、测试报告 |

## 目录结构

```
.
├── skills/                     # 6 个 Skill 定义
│   ├── cutlass-expert/
│   ├── tensor-expert/
│   ├── kernel-extension-architect/
│   ├── optimization-agent/
│   ├── orchestrator/
│   └── testing-agent/
├── agents/                     # Agent 配置文件
│   ├── kernel-optimizer.json
│   ├── kernel-orchestrator.json
│   ├── kernel-tester.json
│   ├── deploy.sh
│   └── env_detector.sh
└── README.md
```

## 使用方式

将本仓库的 `skills/` 和 `agents/` 目录放入 opencode 的 `.opencode/` 配置目录下即可使用。

## License

Internal Use
