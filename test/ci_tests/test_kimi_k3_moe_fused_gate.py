# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.moe import moe_fused_gate


def k3_reference(logits, bias, routed_scaling_factor, apply_scale):
    probabilities = torch.sigmoid(logits.float())
    selection_scores = probabilities + bias.float().unsqueeze(0)
    selection_scores = torch.where(selection_scores.isnan(), -1e30, selection_scores)
    topk_ids = torch.argsort(selection_scores, dim=-1, descending=True, stable=True)[:, :16]
    topk_weights = probabilities.gather(1, topk_ids)
    weight_sum = topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights / torch.where(weight_sum > 0.0, weight_sum, 1.0)
    if apply_scale:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights.float(), topk_ids.int()


@pytest.mark.parametrize("tokens", [0, 1, 7, 32, 48, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("apply_scale", [False, True])
def test_kimi_k3_896_group1_top16(tokens, dtype, apply_scale):
    torch.manual_seed(1234 + tokens)
    logits = torch.randn(tokens, 896, device="cuda", dtype=dtype)
    bias = torch.randn(896, device="cuda", dtype=dtype)
    scale = 2.5

    expected_weights, expected_ids = k3_reference(
        logits, bias, scale, apply_scale
    )
    actual_weights, actual_ids = moe_fused_gate(
        logits,
        bias,
        num_expert_group=1,
        topk_group=1,
        topk=16,
        n_share_experts_fusion=0,
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=apply_scale,
    )

    assert torch.equal(actual_ids, expected_ids)
    torch.testing.assert_close(
        actual_weights,
        expected_weights,
        rtol=5e-3 if dtype is torch.bfloat16 else 2e-5,
        atol=5e-3 if dtype is torch.bfloat16 else 2e-6,
    )


def test_kimi_k3_896_group1_top16_ties_and_zero_weights():
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
        pytest.skip("Parallel K3 gate is enabled on gfx938")
    logits = torch.full((1, 896), float("-inf"), device="cuda")
    bias = torch.full((896,), float("-inf"), device="cuda")
    bias[[63, 64, 895]] = -0.0
    bias[[31, 32, 128]] = 0.0
    bias[65] = float("nan")

    weights, ids = moe_fused_gate(logits, bias, 1, 1, 16, 0, 1.0, False)

    # Ties cross wave and merge-group boundaries. Keep -inf experts eligible
    # for the last slots once all higher scores have been selected.
    expected_ids = [31, 32, 63, 64, 128, 895, 65, *range(9)]
    assert ids.tolist() == [expected_ids]
    assert torch.equal(weights, torch.zeros_like(weights))


if __name__ == "__main__":
    pytest.main([__file__])
