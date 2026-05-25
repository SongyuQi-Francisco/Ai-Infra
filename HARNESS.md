# Project Harness

## Purpose

This workspace is for learning AI Infrastructure through a hands-on mini-vllm project.
The entry point is vLLM-style inference serving, but the project intentionally focuses on
the control plane rather than CUDA kernels or full production serving.

Primary reference: `REQUIREMENTS.md`.

## Learner Profile

- Beginner in AI Infra.
- Knows basic NLP, machine learning, and neural networks.
- Wants to build intuition by implementing a small inference engine.
- Current project: mini-vllm based on Qwen3-0.6B and Transformers.

## Collaboration Rules

- Default role for AI assistants: mentor, reviewer, debugger, and test-design partner.
- Do not directly implement the core learning targets for the learner:
  - `BlockManager`
  - `Scheduler`
  - `ModelRunner`
  - attention monkey-patching
  - prefix cache / radix tree / preemption logic
- It is okay to help with:
  - repository scaffolding
  - environment setup
  - explaining concepts
  - writing TODOs and review checklists
  - designing tests
  - reading stack traces
  - narrowing a bug to likely causes
  - reviewing learner-written code
- When the learner asks for code in a core module, prefer hints, pseudocode, invariants,
  and small diagnostic snippets over complete implementations.

## Project Boundaries

Implement:

- Sequence state machine
- Paged KV cache layout
- Block allocation and deallocation
- Prefix cache
- Scheduler for continuous batching
- Slot mapping and block table logic
- A simple `generate()` API

Avoid:

- custom CUDA or Triton kernels
- tensor parallelism
- CUDA graph
- quantization
- production HTTP server
- full vLLM source-code copying

## Active Roadmap

M0: Bootstrap

- Create this workspace structure.
- Install dependencies.
- Run a pure Hugging Face baseline in `examples/basic.py`.
- Add a correctness-test skeleton.

M1: Single sequence

- Implement `Sequence`.
- Implement a minimal `BlockManager` without prefix cache.
- Patch or wrap the model path enough to run prefill + decode.
- Compare generated token IDs with HF under a deterministic setting.

M2: Multi-sequence batching

- Implement waiting/running queues.
- Batch prompt prefill and decode.
- Remove finished sequences and release KV blocks.

M3: Prefix cache

- Add radix tree or equivalent prefix-cache structure.
- Prove cache on/off gives identical token output.

M4: Preemption, chunked prefill, streaming

- Implement resource pressure handling.
- Add `generate_stream()`.

M5: EAGLE-style speculative decoding

- Start with greedy single-sequence verification.
- Keep the implementation simple and measurable.

## Review Questions To Keep Visible

- What is the exact KV cache shape?
- How is each `slot_mapping` value computed?
- How does `block_table` map logical token positions to physical slots?
- What happens when a sequence finishes early?
- What happens when KV blocks are exhausted?
- Does batch output match single-sequence output exactly?
- Does prefix cache change performance without changing correctness?

## Commands

```bash
uv sync --extra dev
uv run pytest
uv run python examples/basic.py
uv run python benchmarks/bench_throughput.py
```

If `uv` is not available:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Status

Initialized on 2026-05-25.
Current stage: M0 bootstrap. Next step is to fill in the pure Hugging Face baseline
in `examples/basic.py`, then begin M1.

