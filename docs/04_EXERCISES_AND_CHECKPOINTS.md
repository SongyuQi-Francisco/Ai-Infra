# 练习与检查点

这些练习是为了让你从“看懂词”变成“能实现”。每个练习都很小，做完再进入下一步。

## 练习 0：HF baseline

位置：`examples/basic.py`

要求：

- 加载 `~/huggingface/Qwen3-0.6B/`
- 输入一个 prompt
- 打印 input token IDs
- 打印 generated token IDs
- 打印 decoded text

检查点：

- 你能指出哪些 token 属于 prompt，哪些 token 是新生成的吗？
- 改 `max_new_tokens` 后，输出 token 数如何变化？
- 固定随机种子后，输出是否稳定？

## 练习 1：vLLM 黑盒体验

新建临时脚本即可，不一定放进项目主线。

要求：

- 用官方 `from vllm import LLM, SamplingParams`
- 同时输入 4 条 prompt
- 打印每条输出

检查点：

- vLLM 是一次传入 list of prompts，还是你手写 for-loop？
- 输出对象里 prompt、generated text、token IDs 分别在哪里？
- vLLM 的 batch generate 和 HF 串行 generate 调用感受有什么差别？

## 练习 2：手算 KV cache 增长

设 prompt 是 5 个 token：

```text
A B C D E
```

再生成 3 个 token：

```text
F G H
```

画出：

- prefill 后 cache 里有几个 token 的 K/V
- decode F 时读哪些 K/V，写哪个新 K/V
- decode G 时读哪些 K/V，写哪个新 K/V
- decode H 时读哪些 K/V，写哪个新 K/V

检查点：

- 你能说清楚“decode 只算新 token，但 attend 所有历史 token”吗？
- 你能说清楚为什么 causal mask 不能让 token 看未来吗？

## 练习 3：手算 block table 和 slot mapping

设：

```text
block_size = 4
physical blocks = 10
tokens = A B C D E F G H I
block_table = [2, 7, 1]
```

手算每个 token 的 slot：

```text
A -> 2 * 4 + 0 = 8
B -> 2 * 4 + 1 = 9
C -> 2 * 4 + 2 = 10
D -> 2 * 4 + 3 = 11
E -> 7 * 4 + 0 = 28
...
```

检查点：

- token I 的 slot 是多少？
- 如果再生成 J，应该写到哪个 slot？
- 如果 `block_size` 改成 8，block table 长度会怎么变？

## 练习 4：BlockManager 单元测试先行

位置：`tests/test_block_manager.py`

先写测试，再写实现。

最小测试：

- allocate 一个空 sequence
- append 3 个 token，不跨 block
- append 到跨 block
- deallocate 后 free blocks 数恢复

检查点：

- block 不够时函数返回什么？
- deallocate 是否重复释放？
- sequence 的 block table 是否只保存物理 block id？

## 练习 5：Sequence 状态机

位置：`mini_vllm/sequence.py`

建议先定义状态：

- waiting
- running
- finished
- preempted

检查点：

- 一个 sequence 什么时候进入 running？
- EOS 时状态怎么变？
- 达到 `max_tokens` 时状态怎么变？
- preempt 后是否保留 token IDs？

## 练习 6：M1 正确性对齐

位置：`tests/test_correctness.py`

要求：

- 先让 HF vs HF pass
- 再替换一边为 mini-vllm
- 使用接近 greedy 的设置
- 对比 token IDs，不只对比 text

检查点：

- 如果 token IDs 不同但 text 类似，算不算通过？不算。
- 如果第一步 token 就不同，优先查什么？position id、rotary、mask、dtype。
- 如果前几步相同后面不同，优先查什么？KV 写入和读取位置。

## 练习 7：Scheduler 纸面推演

设：

```text
max_num_seqs = 2
waiting = [S1(prompt 10), S2(prompt 30), S3(prompt 5)]
running = []
```

推演每一步：

- 哪些 sequence 被放入 running？
- 是 prefill 还是 decode？
- 如果 S1 先结束，S3 什么时候进入？

检查点：

- scheduler 是否会等待一个 batch 全部结束才接新请求？不应该。
- running 中不同长度 sequence 能否一起 decode？可以。

## 练习 8：每个 milestone 的复盘

每完成一个 milestone，用 `notes/milestone_template.md` 写复盘。

必须写：

- 做了什么
- 最难的 3 个 bug
- 当时最纠结的设计选择
- 如果重来，会怎么改

这个复盘不是形式主义。AI Infra 的学习靠的是你把“错过的坑”变成自己的调试地图。

