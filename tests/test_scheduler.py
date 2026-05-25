"""Tests for Scheduler.

Start with queue behavior before touching the real model:
- waiting sequence enters running
- finished sequence is removed
- max_num_seqs is respected
- later, KV pressure triggers preemption
"""

import pytest


pytestmark = pytest.mark.skip(reason="M2 TODO: implement Scheduler first.")


def test_scheduler_placeholder() -> None:
    assert True

