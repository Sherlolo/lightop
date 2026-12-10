# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Checks for the categorized preallocated MoE alignment API."""

from unittest.mock import patch

import pytest
import torch

from lightop.moe import routing


def test_moe_align_block_size_out_forwards_ep_and_fill_flags() -> None:
    arguments = [object() for _ in range(9)]
    expected = object()

    with patch.object(
        routing.op,
        "moe_align_block_size",
        return_value=expected,
    ) as native_api:
        result = routing.moe_align_block_size_out(
            *arguments,
            is_ep=True,
            is_fuse_fill=False,
        )

    assert result is expected
    native_api.assert_called_once_with(*arguments, True, False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("num_tokens", [0, 6])
def test_moe_align_block_size_out_small_block_48(num_tokens: int) -> None:
    # 225 experts and at most 256 routing entries select the small kernel.
    num_experts = 225
    block_size = 48
    topk = 16
    routed_experts = ([0] + [1] * 47 + [224] * 48) if num_tokens else []
    topk_ids = torch.tensor(routed_experts, dtype=torch.int32, device="cuda").reshape(
        num_tokens, topk
    )
    max_blocks = max(1, topk_ids.numel())
    sorted_ids = torch.full((max_blocks * block_size,), -1, dtype=torch.int32, device="cuda")
    expert_ids = torch.full((max_blocks,), -1, dtype=torch.int32, device="cuda")
    num_tokens_post_pad = torch.full((1,), -1, dtype=torch.int32, device="cuda")

    routing.moe_align_block_size_out(
        topk_ids, num_experts, block_size, sorted_ids, expert_ids, num_tokens_post_pad
    )

    if not num_tokens:
        assert num_tokens_post_pad.item() == 0
        assert sorted_ids.tolist() == [0] * sorted_ids.numel()
        return

    assert num_tokens_post_pad.item() == 3 * block_size
    assert expert_ids[:3].tolist() == [0, 1, 224]
    blocks = sorted_ids[: 3 * block_size].reshape(3, block_size).tolist()
    padding = topk_ids.numel()
    assert sorted(blocks[0]) == [0] + [padding] * 47
    assert sorted(blocks[1]) == list(range(1, 48)) + [padding]
    assert sorted(blocks[2]) == list(range(48, 96))
