"""Model execution bridge between Transformers and mini-vllm KV cache.

TODO for M1:
- Load the HF model/tokenizer.
- Allocate the physical KV cache.
- Drive prefill and decode.
- Keep attention implementation in `attention_patch.py`.
"""

