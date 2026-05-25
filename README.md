# mini-vllm learning workspace

这个文件夹用于从 vLLM 入门 AI Infra。当前目标不是复刻完整 vLLM，而是按
`REQUIREMENTS.md` 做一个约 500 行的 mini-vllm，重点理解推理引擎的控制平面：

- Sequence 状态机
- 分页 KV Cache 和 block table
- Scheduler 与 continuous batching
- Prefix cache、抢占、chunked prefill、流式输出
- 后续再探索 EAGLE 投机解码

## 当前学习背景

你目前是 AI Infra 初学者，了解基础 NLP、ML、NN，但还没有系统做过推理引擎。
所以这个仓库的默认工作方式是：先搭脚手架、写测试、跑 baseline，再逐个里程碑自己实现核心逻辑。

## 项目结构

```text
.
├── HARNESS.md              # 给后续协作和自学用的项目 harness
├── REQUIREMENTS.md         # 需求与里程碑说明
├── docs/                   # vLLM / AI Infra 学习路线和资料索引
├── mini_vllm/              # 未来实现 mini-vllm 的核心模块
├── tests/                  # 正确性与调度测试
├── benchmarks/             # 吞吐 benchmark
├── examples/               # 最小运行示例
└── notes/                  # 里程碑复盘
```

## 推荐启动顺序

0. 先读 `docs/00_START_HERE.md` 和 `docs/01_LEARNING_PATH.md`
1. 建环境：`uv sync --extra dev`，或用 `pip install -e ".[dev]"`
2. 先在 `examples/basic.py` 里跑通纯 HF `generate()` baseline
3. 在 `tests/test_correctness.py` 里建立 HF vs HF 的对比框架
4. 开始 M1：`sequence.py` -> `block_manager.py` -> `model_runner.py` -> `engine.py`
5. 每完成一个小文件就跑一次测试，不把错误攒到最后

## 学习原则

核心算法自己写。后续可以让 AI 帮你 review、解释概念、定位 bug、设计测试和追问关键选择，
但不要直接让 AI 生成完整 `BlockManager`、`Scheduler` 或 attention patch 实现。
