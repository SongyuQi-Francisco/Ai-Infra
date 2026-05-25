# 从这里开始

你现在的目标不是“学完 vLLM”，而是先建立一条能跑通的主线：

> 一个请求进来以后，prompt 怎么被 prefill，生成 token 怎么被 decode，KV cache 怎么放进显存，多个请求怎么被 scheduler 拼成 batch。

只要这条线清楚了，vLLM 后面的高级功能都会变得可解释。

## 你的学习定位

当前背景：

- AI Infra 零基础
- 了解基础 NLP、ML、NN
- 还不熟悉 LLM serving、KV cache、continuous batching、PagedAttention

因此学习顺序要避开两个坑：

- 不要一上来读完整 vLLM 源码。它是生产系统，细节会把主线淹没。
- 不要一上来碰 CUDA kernel、distributed serving、OpenAI server、quantization。这些现在不是核心。

## 推荐学习循环

每个主题都按 4 步走：

1. 读一份短资料，知道词是什么意思。
2. 跑一个最小 demo，确认现象。
3. 画一张小图，把 token、block、slot、batch 的关系画出来。
4. 在 mini-vllm 里实现或写测试。

如果读完资料但不能画图，就说明还没真的懂。

## 你要先建立的心智模型

LLM 推理分两段：

- Prefill：一次性处理 prompt，写入每层的 K/V。
- Decode：每次只处理新 token，但要读取历史所有 K/V。

vLLM 解决的核心问题：

- KV cache 很大，而且每个请求长度不同。
- 如果用连续大数组给每个请求预留空间，会浪费显存。
- PagedAttention 把 KV cache 切成固定大小 block，像操作系统分页一样管理。
- Scheduler 持续把可运行请求组成 batch，让 GPU 尽量忙起来。

## 当前项目主线

这个仓库里的 `REQUIREMENTS.md` 已经把实现边界定得很好。你的主线是：

1. 先会用 Hugging Face `generate()`。
2. 再会用真正 vLLM 的 `LLM.generate()`。
3. 理解 KV cache 为什么能加速 decode。
4. 理解 PagedAttention 为什么能降低 KV cache 浪费。
5. 回到 mini-vllm，实现自己的 sequence、block manager、scheduler。

## 本目录文档怎么用

- `01_LEARNING_PATH.md`：每天学什么、做到什么程度算过关。
- `02_RESOURCE_INDEX.md`：资料清单，按阶段排序。
- `03_CONCEPT_GLOSSARY.md`：术语表，忘了词就查这里。
- `04_EXERCISES_AND_CHECKPOINTS.md`：每阶段小练习和自测问题。

