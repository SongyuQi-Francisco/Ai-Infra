"""Tests for BlockManager.

Start with small deterministic cases:
- one sequence fills one block
- one sequence crosses a block boundary
- deallocate returns blocks to the free pool
- later, shared prefix blocks are reference-counted correctly
"""

import pytest


pytestmark = pytest.mark.skip(reason="M1 TODO: implement BlockManager first.")


def test_block_manager_placeholder() -> None:
    assert True

