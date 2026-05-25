# vLLM / AI Infra 学习路径

这条路线按每天 1-2 小时设计。你可以用 3 周稳扎稳打完成；如果想压缩成 2 周，就把第 0 阶段和第 1 阶段合并。

## 总览

| 阶段 | 时间 | 目标 | 产出 |
|---|---:|---|---|
| 0. 预热 | 1-2 天 | 知道 LLM 推理在做什么 | 跑通 HF baseline |
| 1. 会用 vLLM | 2 天 | 从用户视角理解 vLLM | 跑通 vLLM offline batch |
| 2. 推理基础 | 3-4 天 | 理解 prefill、decode、KV cache | 画出 KV cache 数据流 |
| 3. PagedAttention | 3-4 天 | 理解 block、slot、block table | 手算 slot mapping |
| 4. mini-vllm M1 | 3-4 天 | 单序列 prefill + decode | 通过 HF 对齐测试 |
| 5. mini-vllm M2 | 4-5 天 | 多序列 continuous batching | 吞吐比串行 HF 高 |
| 6. 进阶 | 按需 | prefix cache、抢占、EAGLE | benchmark + 复盘 |

## 阶段 0：预热，先跑起来

目标：不要先学系统名词，先看见一个模型怎么从 prompt 生成 token。

要做：

- 在 `examples/basic.py` 里先写纯 Hugging Face baseline。
- 输入 1 个 prompt，输出 generated text。
- 打印 token IDs，观察输入 token 和输出 token 的区别。

你要能回答：

- `input_ids` 是什么？
- `max_new_tokens` 和 prompt 长度是什么关系？
- 为什么同一个 prompt 多次运行可能输出不同？

过关标准：

- 能运行本地 `~/huggingface/Qwen3-0.6B/`。
- 能解释 “prompt tokens + generated tokens” 组成完整序列。

## 阶段 1：从用户视角会用 vLLM

目标：先把 vLLM 当黑盒用起来，知道它对外暴露什么接口。

要读：

- vLLM Basic offline inference
- vLLM Examples overview

要做：

- 用 vLLM `LLM` 和 `SamplingParams` 跑 4 条 prompt。
- 对比 HF 串行 generate 和 vLLM batch generate 的调用方式。
- 记录输出对象里有哪些字段。

你要能回答：

- vLLM 的 `LLM.generate()` 输入是什么，输出是什么？
- offline inference 和 online serving 的区别是什么？
- `SamplingParams` 管的是什么，和模型权重有什么区别？

过关标准：

- 不看资料也能写出最小 vLLM offline inference。
- 知道 vLLM 的第一层抽象是“批量请求的推理引擎”。

## 阶段 2：LLM 推理基础

目标：理解为什么 LLM serving 不是简单 for-loop。

要读：

- Hugging Face KV cache explanation
- PyTorch `scaled_dot_product_attention`

要做：

- 手画一层 self-attention 的 Q/K/V。
- 画 prefill：prompt 的所有 token 一起算。
- 画 decode：新 token 的 Q 去 attend 历史 K/V。
- 用一个长度为 5 的 toy sequence 写出每步 cache 增长。

你要能回答：

- KV cache 缓存的是哪些张量？
- decode 时为什么不用重新算所有历史 token？
- causal mask 在 prefill 和 decode 中分别保护什么？
- 为什么输出越长，KV cache 越大？

过关标准：

- 能口头解释 prefill 和 decode 的性能差异。
- 能说明 “KV cache 是按 layer 存 K/V，不是存 token 文本”。

## 阶段 3：PagedAttention 和 vLLM 核心思想

目标：理解 vLLM 为什么需要 block manager。

要读：

- PagedAttention 论文摘要、图 1、核心设计部分
- vLLM prefix caching design 中的 block/hash/free queue 例子

要做：

- 设 `block_size=4`，手算 token `[A B C D E F G H I]` 的 block table。
- 给两个共享前缀的请求，画出哪些 block 能共享。
- 设总共只有 4 个 block，推演哪个请求会被 preempt。

你要能回答：

- block table 是逻辑地址到物理 block 的映射吗？
- slot mapping 为什么容易算错？
- PagedAttention 和操作系统分页像在哪里？
- prefix cache 为什么只加速 prefill，不加速很长的 decode？

过关标准：

- 能不用代码解释 `block_table=[0, 3, 7]` 代表什么。
- 能手算某个 token 在物理 KV cache 里的 slot。

## 阶段 4：mini-vllm M1，单序列跑通

目标：一个请求能 prefill + decode，对齐 HF 输出。

建议顺序：

1. `sequence.py`
2. `block_manager.py` 的 allocate/deallocate
3. `tests/test_block_manager.py`
4. `model_runner.py`
5. `attention_patch.py`
6. `engine.py`
7. `tests/test_correctness.py`

你要能回答：

- 每个 sequence 需要保存哪些状态？
- 为什么 decode 的 position id 不是 0？
- KV cache dtype 为什么必须和模型 dtype 对齐？
- rotary embedding 漏掉会出现什么现象？

过关标准：

- 单 prompt 输出 token IDs 和 HF 对齐。
- 打印 `block_table` 和 `slot_mapping` 能解释每个数字。

## 阶段 5：mini-vllm M2，多序列 continuous batching

目标：理解 serving engine 的“引擎感”：请求不是一个一个跑，而是在每步动态组 batch。

建议顺序：

1. 写 scheduler 的 waiting/running 队列。
2. 先实现简单策略：有 waiting 就 prefill，否则 decode running。
3. prefill 多条 prompt 时先用 padding 方案。
4. decode 时 batch 多条 last token。
5. finish 后释放 KV blocks。
6. 写 batch vs single 一致性测试。

你要能回答：

- continuous batching 和普通 batch 有什么区别？
- 为什么不同长度请求也可以一起 decode？
- 一个请求 EOS 了，其他请求为什么不该受影响？
- KV block 不够时 scheduler 应该怎么办？

过关标准：

- 8 条不同长度 prompt 能一起完成。
- batch 输出和逐条输出一致。
- benchmark 能看到吞吐提升。

## 阶段 6：进阶功能

目标：把 vLLM 的几个关键工程点串起来。

学习顺序：

1. Prefix cache：共享 system prompt 或长文档前缀。
2. Preemption：KV 不够时牺牲哪个请求，如何恢复。
3. Chunked prefill：长 prompt 不一次占满 batch token budget。
4. Streaming：每个 token 生成后立刻返回。
5. EAGLE/spec decode：用 draft model 提前猜 token，再由 target model 验证。

先做前 4 个。EAGLE 放最后，因为它会同时碰到 draft model、tree attention、验证逻辑和 KV 复用。

