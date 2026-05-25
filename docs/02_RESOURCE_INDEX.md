# 资料索引

这些资料按阅读顺序排列。原则：先官方文档和论文，再补博客；先用法，再机制；先 mini-vllm，再生产 vLLM 源码。

## 0. 项目内文档

| 资料 | 读法 |
|---|---|
| `REQUIREMENTS.md` | 主需求文档。先完整读一遍，之后每个 milestone 开始前重读对应段落。 |
| `HARNESS.md` | 协作规则。提醒自己核心模块要自己写，AI 主要做 mentor/reviewer。 |
| `README.md` | 项目入口。看目录结构和推荐启动顺序。 |

## 1. 先会用 vLLM

| 资料 | 链接 | 重点 |
|---|---|---|
| vLLM Basic offline inference | https://docs.vllm.ai/en/stable/examples/offline_inference/basic.html | `LLM`、`SamplingParams`、`generate()` |
| vLLM Examples overview | https://docs.vllm.ai/en/stable/examples/index.html | vLLM 示例按 basic、features、deployment 等分类 |
| vLLM Installation | https://docs.vllm.ai/en/stable/getting_started/installation/ | 知道 vLLM 支持哪些硬件后端即可，先不用深读 |

阅读目标：

- 能写出一个最小 vLLM batch inference。
- 知道 offline inference 是 Python 内调用，不是 HTTP server。

## 2. 理解 Transformer 推理与 KV cache

| 资料 | 链接 | 重点 |
|---|---|---|
| Hugging Face Caching explanation | https://huggingface.co/docs/transformers/cache_explanation | KV cache 的基本接口和为什么能复用历史 K/V |
| Hugging Face KV cache strategies | https://huggingface.co/docs/transformers/kv_cache | cache 是性能和显存瓶颈 |
| PyTorch SDPA docs | https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html | attention 输入 shape、mask、`is_causal` |
| Hugging Face Qwen3 model docs | https://huggingface.co/docs/transformers/model_doc/qwen3 | Qwen3 在 Transformers 里的模型入口 |

阅读目标：

- 能解释 prefill 和 decode。
- 能解释 K/V cache 的 shape 大概和 batch、heads、seq_len、head_dim 有关。
- 知道 mini-vllm 为什么要 patch attention，而不是直接用 HF 的 cache 格式。

## 3. vLLM 核心论文与设计

| 资料 | 链接 | 重点 |
|---|---|---|
| PagedAttention paper | https://arxiv.org/abs/2309.06180 | KV cache 动态增长、碎片、分页管理、吞吐提升 |
| vLLM Automatic Prefix Caching feature | https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/ | prefix cache 适合什么 workload，不适合什么 workload |
| vLLM Prefix Caching design | https://docs.vllm.ai/en/v0.15.0/design/prefix_caching/ | block pool、free queue、ref count、hash、eviction |

阅读目标：

- PagedAttention：读懂问题，不用读懂 CUDA kernel。
- Prefix caching：读懂 block 粒度共享和 ref count。
- 能把论文里的 OS paging 类比讲清楚。

## 4. 源码阅读建议

先读轻量实现，不要先读 vLLM 原版 scheduler/block manager。

推荐顺序：

1. nano-vllm 的 `sequence.py`
2. nano-vllm 的 `block_manager.py`
3. nano-vllm 的 `scheduler.py`
4. nano-vllm 的 `model_runner.py`
5. Transformers 中 Qwen3 attention forward

暂时不要读：

- vLLM 原版 scheduler
- vLLM 原版 block manager
- CUDA/Triton kernels
- distributed serving
- speculative decoding 的完整生产实现

等 mini-vllm M2 做完后，再回头读生产 vLLM，才会看得懂它为什么复杂。

## 5. 推荐关键词

遇到问题时优先搜这些关键词：

- LLM inference prefill decode
- KV cache transformer generation
- continuous batching LLM serving
- PagedAttention block table
- vLLM prefix caching
- slot mapping KV cache
- rotary embedding position ids
- PyTorch scaled dot product attention causal mask

