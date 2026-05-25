"""Correctness tests against Hugging Face generate.

The first version can compare HF against itself to prove the fixture is deterministic.
After M1, compare mini-vllm token IDs against HF token IDs for the same prompt.
"""

import pytest


pytestmark = pytest.mark.skip(reason="M1 TODO: add HF baseline and mini-vllm engine.")


def test_correctness_placeholder() -> None:
    assert True

