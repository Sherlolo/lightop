# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from lightop.gemm_ops import (
    kimi_kda_output_decode,
    kimi_kda_output_decode_pack_weight,
    kimi_qkvg_decode,
    kimi_qkvg_decode_pack_weight,
)


@pytest.fixture(scope="module")
def qkvg_weights():
    if not torch.cuda.is_available():
        pytest.skip("Kimi QKVG decode requires gfx938")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":", 1)[0] != "gfx938":
        pytest.skip("Kimi QKVG decode requires gfx938")

    torch.manual_seed(54)
    weight = torch.randn(6144, 7168, device="cuda", dtype=torch.bfloat16)
    return weight, kimi_qkvg_decode_pack_weight(weight)


@pytest.mark.parametrize("rows", [4, 6, 8, 12, 16, 24, 32, 48])
def test_kimi_qkvg_decode(rows, qkvg_weights):
    weight, packed = qkvg_weights
    x = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, weight)
    actual = kimi_qkvg_decode(x, packed)
    torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.008)


def test_kimi_qkvg_decode_rejects_invalid_inputs(qkvg_weights):
    weight, packed = qkvg_weights
    x = torch.empty(4, 7168, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requires M"):
        kimi_qkvg_decode(x[:3], packed)
    with pytest.raises(RuntimeError, match="weight packed for that projection"):
        kimi_qkvg_decode(x, weight)
    with pytest.raises(RuntimeError, match="weight packed for that projection"):
        kimi_qkvg_decode(x, packed.transpose(2, 5))
    with pytest.raises(RuntimeError, match="contiguous BF16"):
        kimi_qkvg_decode(x.float(), packed)
    with pytest.raises(RuntimeError, match="contiguous BF16"):
        kimi_qkvg_decode(torch.empty_like(x, device="cpu"), packed)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        misaligned = torch.empty(x.numel() + 1, device="cuda", dtype=torch.bfloat16)
        kimi_qkvg_decode(misaligned[1:].view_as(x), packed)
    with pytest.raises(RuntimeError, match="weight must be contiguous"):
        kimi_qkvg_decode_pack_weight(weight.t())


def test_kimi_qkvg_decode_replay_and_streams(qkvg_weights):
    weight, packed = qkvg_weights
    x = torch.randn(48, 7168, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(32, 7168, device="cuda", dtype=torch.bfloat16)
    first = torch.cuda.Stream()
    second = torch.cuda.Stream()
    first.wait_stream(torch.cuda.current_stream())
    second.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(first):
        kimi_qkvg_decode(x, packed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=first):
            result_x = kimi_qkvg_decode(x, packed)
    with torch.cuda.stream(second):
        result_y = kimi_qkvg_decode(y, packed)
    with torch.cuda.stream(first):
        x.normal_()
        graph.replay()

    torch.cuda.current_stream().wait_stream(first)
    torch.cuda.current_stream().wait_stream(second)
    torch.testing.assert_close(result_x, torch.nn.functional.linear(x, weight), atol=0.125, rtol=0.008)
    torch.testing.assert_close(result_y, torch.nn.functional.linear(y, weight), atol=0.125, rtol=0.008)


@pytest.fixture(scope="module")
def kda_output_weights(qkvg_weights):
    weight = torch.randn(7168, 1536, device="cuda", dtype=torch.bfloat16)
    return weight, kimi_kda_output_decode_pack_weight(weight)


@pytest.mark.parametrize("rows", [4, 6, 8, 12, 16, 24, 32])
def test_kimi_kda_output_decode(rows, kda_output_weights):
    weight, packed = kda_output_weights
    x = torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, weight)
    actual = kimi_kda_output_decode(x, packed)
    torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.008)


def test_kimi_kda_output_decode_rejects_unqualified_shapes(kda_output_weights, qkvg_weights):
    _, packed = kda_output_weights
    _, qkvg_packed = qkvg_weights
    x = torch.empty(48, 1536, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requires M"):
        kimi_kda_output_decode(x, packed)
    with pytest.raises(RuntimeError, match="weight packed for that projection"):
        kimi_kda_output_decode(x[:32], qkvg_packed)


def test_kimi_kda_output_decode_replays_fresh_input(kda_output_weights):
    weight, packed = kda_output_weights
    x = torch.randn(32, 1536, device="cuda", dtype=torch.bfloat16)
    kimi_kda_output_decode(x, packed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = kimi_kda_output_decode(x, packed)
    x.normal_()
    graph.replay()
    torch.testing.assert_close(result, torch.nn.functional.linear(x, weight), atol=0.125, rtol=0.008)
