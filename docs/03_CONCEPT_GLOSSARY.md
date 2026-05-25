# 概念速查表

## LLM Serving

把语言模型作为服务运行。重点不是训练，而是让很多请求以较低延迟、较高吞吐完成推理。

## Offline Inference

在 Python 进程里直接调用模型生成，不启动 HTTP server。这个项目优先做 offline inference，因为它更适合学习引擎内部。

## Online Serving

把模型包装成 API server，外部通过 HTTP/OpenAI-compatible API 调用。现在先不做。

## Prompt Tokens

输入文本经过 tokenizer 后得到的 token IDs。

## Generated Tokens

模型在 prompt 后继续生成的新 token IDs。

## Prefill

处理整个 prompt 的阶段。模型一次性看到 prompt 内所有 token，并为每层 attention 写入 K/V cache。

关键特征：

- 计算量大，但可以并行处理 prompt 的多个 token。
- 对首 token 延迟影响很大。
- prefix cache 主要优化 prefill。

## Decode

逐 token 生成的阶段。每一步输入通常只有刚生成的 last token，但 attention 会读取历史所有 K/V。

关键特征：

- 每步计算小，但要重复很多次。
- 输出越长，decode 时间占比越大。
- KV cache 主要让 decode 不必重算历史 token。

## KV Cache

每层 attention 中历史 token 的 Key 和 Value 张量缓存。decode 新 token 时，只需要计算新 token 的 Q/K/V，然后用 Q attend 历史 K/V。

KV cache 不是文本缓存，也不是 logits 缓存。

## Block

mini-vllm/vLLM 中 KV cache 的固定大小物理页。比如 `block_size=16` 表示一个 block 存 16 个 token 位置的 K/V。

## Slot

物理 KV cache 里的一个 token 位置。可以粗略理解为：

```text
slot = block_id * block_size + offset_in_block
```

真实实现还会乘 layer/head/head_dim 等维度。

## Block Table

每个 sequence 自己的逻辑 block 到物理 block 的映射。

例子：

```text
block_size = 4
tokens = A B C D E F G H I
block_table = [2, 7, 1]
```

含义：

- 逻辑第 0 个 block `A B C D` 放在物理 block 2
- 逻辑第 1 个 block `E F G H` 放在物理 block 7
- 逻辑第 2 个 block `I` 放在物理 block 1

## Slot Mapping

一次 forward 中，每个输入 token 应该写入哪个物理 slot。

slot mapping 是 mini-vllm M1 最重要的调试对象之一。算错不会总是立刻报错，但输出会变乱。

## PagedAttention

vLLM 的核心思想：像操作系统分页一样，把 KV cache 拆成固定大小 blocks，让每个请求通过 block table 找到自己的 K/V。

它解决：

- 请求长度不同导致的显存碎片
- 为最大长度预留空间导致的浪费
- prefix 共享时的 KV 复用

## Continuous Batching

传统 batch 是一批请求一起开始、一起结束。continuous batching 是每个 step 动态调整 batch：完成的请求退出，新请求加入，running 请求继续 decode。

它让 GPU 不用等最慢请求。

## Scheduler

决定每一步跑哪些 sequence，以及跑 prefill 还是 decode。

mini-vllm 里它至少要管理：

- waiting queue
- running queue
- batch token budget
- max running sequence 数
- KV block 是否够用
- finish / preempt / resume

## Prefix Cache

如果新请求和旧请求有相同前缀，可以复用旧请求已经算好的 KV blocks，跳过共享前缀的 prefill。

最有用场景：

- 多轮对话复用历史
- 很长 system prompt
- 很长文档 + 多个问题

收益小的场景：

- 请求之间没有共享前缀
- 输出特别长，时间主要花在 decode

## Ref Count

一个物理 block 当前被多少个 sequence 使用。共享 prefix cache 时，多个请求可能指向同一个 block。只有 ref count 变成 0，block 才能被释放或进入可驱逐状态。

## Eviction

KV block 不够时，从缓存中移除暂时不用的 block。常见策略是 LRU。

## Preemption

KV block 不够继续服务所有请求时，暂时中断某些 running sequence，释放它们的 KV，之后再重算或恢复。

## Chunked Prefill

长 prompt 不一次性 prefill 完，而是切成 chunk，让 decode 请求也能穿插执行，降低长 prompt 对其他请求的阻塞。

## TTFT

Time To First Token。用户从发请求到收到第一个输出 token 的时间。Prefill 对 TTFT 影响很大。

## TPOT

Time Per Output Token。生成阶段平均每个输出 token 的耗时。Decode 对 TPOT 影响很大。

## Throughput

单位时间内处理的 token 数或请求数。Serving 系统经常在吞吐和延迟之间做 tradeoff。

## SamplingParams

控制生成策略的参数，比如 temperature、top_p、top_k、max_tokens。它不改变模型权重，只改变如何从 logits 选择下一个 token。

## Greedy Decoding

每一步选概率最高的 token。适合做正确性对齐，因为随机性最少。

## Rotary Embedding

一种把位置信息注入 Q/K 的方式。Qwen 类模型常用。mini-vllm patch attention 时如果漏掉 rotary embedding，通常不会报 shape 错，但输出会很不对。

