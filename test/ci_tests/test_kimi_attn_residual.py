# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Kimi attention residual correctness and opt-in latency comparison.

Run the CI cases with pytest. For timing, pass the deployed Triton entry as
`python test/ci_tests/test_kimi_attn_residual.py --baseline module:attn_res_hip`.
The benchmark and comparison use the same device, buffers and CUDA Graph size.
"""

import argparse
from functools import partial
from importlib import import_module
import json
import statistics

import pytest
import torch

from lightop.attention import kimi_attn_residual_out, supports_kimi_attn_residual


HIDDEN = 7168
SCORE_EPS = 1e-6
OUT_EPS = 1e-5


def _on_gfx938():
    return (
        torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        == "gfx938"
    )


def _reference(prefix, bank, cw, ow, nvb, addend):
    materialized = prefix if addend is None else (prefix.float() + addend.float()).bfloat16()
    values = torch.cat((bank[:, :nvb], materialized[:, None]), dim=1).float()
    scores = (values * cw).sum(dim=-1)
    scores = scores * (values.square().mean(dim=-1) + SCORE_EPS).rsqrt()
    mixed = (scores.softmax(dim=1)[..., None] * values).sum(dim=1)
    if ow is not None:
        mixed = mixed * (mixed.square().mean(dim=-1, keepdim=True) + OUT_EPS).rsqrt()
        mixed = mixed * ow.float()
    return mixed.bfloat16(), materialized


def _case(tokens, nvb, has_add, write_prefix, norm_dtype, row_padding=0):
    torch.manual_seed(23)
    device = "cuda"
    prefix = torch.randn(
        tokens, HIDDEN + row_padding, device=device, dtype=torch.bfloat16
    )[:, :HIDDEN]
    # Leave one untouched row after an optional snapshot to check its bounds.
    bank = torch.randn(
        tokens, nvb + 2, HIDDEN + row_padding, device=device, dtype=torch.bfloat16
    )[..., :HIDDEN]
    cw = torch.randn(HIDDEN, device=device) * HIDDEN**-0.5
    ow = torch.randn(HIDDEN, device=device, dtype=norm_dtype) if norm_dtype else None
    addend = torch.randn_like(prefix) if has_add else None
    materialized = torch.full_like(prefix, float("nan")) if has_add else prefix
    out = torch.full_like(prefix, float("nan"))
    args = (prefix, bank, cw, ow, out, nvb, SCORE_EPS, OUT_EPS)
    kwargs = dict(addend=addend, prefix_out=materialized, write_prefix=write_prefix)
    return args, kwargs


def _check(args, kwargs, expected, bank_before):
    _, bank, _, _, out, nvb, _, _ = args
    correct_out, correct_prefix = expected
    torch.testing.assert_close(out, correct_out, atol=0.008, rtol=0.012)
    if kwargs["addend"] is not None:
        assert torch.equal(kwargs["prefix_out"], correct_prefix)
    if kwargs["write_prefix"]:
        assert torch.equal(bank[:, :nvb], bank_before[:, :nvb])
        assert torch.equal(bank[:, nvb], correct_prefix)
        assert torch.equal(bank[:, nvb + 1 :], bank_before[:, nvb + 1 :])
    else:
        assert torch.equal(bank, bank_before)


@pytest.mark.skipif(not _on_gfx938(), reason="requires gfx938")
@pytest.mark.parametrize(
    "tokens,nvb,has_add,write_prefix,norm_dtype,row_padding",
    [
        (0, 1, False, False, None, 0),
        (8, 1, False, False, torch.bfloat16, 0),
        (8, 4, True, False, torch.bfloat16, 8),
        (12, 5, True, True, torch.float32, 0),
        (12, 8, False, True, None, 8),
        (24, 7, True, True, torch.bfloat16, 0),
        (32, 5, False, False, torch.bfloat16, 0),
        (48, 6, True, True, torch.bfloat16, 0),
        (64, 3, False, True, torch.bfloat16, 0),
    ],
)
def test_kimi_attn_residual_out(tokens, nvb, has_add, write_prefix, norm_dtype, row_padding):
    args, kwargs = _case(tokens, nvb, has_add, write_prefix, norm_dtype, row_padding)
    prefix, bank, cw, ow, _, _, _, _ = args
    assert supports_kimi_attn_residual(*args, **kwargs)
    bank_before = bank.clone()
    expected = _reference(prefix, bank, cw, ow, nvb, kwargs["addend"])
    kimi_attn_residual_out(*args, **kwargs)
    _check(args, kwargs, expected, bank_before)
    if tokens == 0:
        return

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kimi_attn_residual_out(*args, **kwargs)
    prefix.add_(0.25)
    bank.copy_(bank_before)
    expected = _reference(prefix, bank, cw, ow, nvb, kwargs["addend"])
    graph.replay()
    _check(args, kwargs, expected, bank_before)


@pytest.mark.skipif(not _on_gfx938(), reason="requires gfx938")
def test_kimi_attn_residual_rejects_output_alias():
    args, kwargs = _case(8, 2, True, True, torch.bfloat16)
    aliased = (*args[:4], args[0], *args[5:])
    assert not supports_kimi_attn_residual(*aliased, **kwargs)
    with pytest.raises(RuntimeError, match="unsupported Kimi attention residual"):
        kimi_attn_residual_out(*aliased, **kwargs)


def _graph(call, launches):
    for _ in range(10):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            call()
    return graph


def _timing(graph, launches):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / launches


def _benchmark(baseline, launches, repeats, token_counts, bank_rows):
    for tokens in token_counts:
        for nvb in bank_rows:
            for has_add, write_prefix, norm_dtype in (
                (False, False, torch.bfloat16),
                (True, False, torch.bfloat16),
                (True, True, torch.bfloat16),
                (False, False, None),
            ):
                args, kwargs = _case(tokens, nvb, has_add, write_prefix, norm_dtype)
                prefix, bank, cw, ow, _, _, _, _ = args
                bank_before = bank.clone()
                expected = _reference(prefix, bank, cw, ow, nvb, kwargs["addend"])
                triton_call = partial(baseline, *args, **kwargs)
                lightop_call = partial(kimi_attn_residual_out, *args, **kwargs)
                for call in (triton_call, lightop_call):
                    bank.copy_(bank_before)
                    call()
                    _check(args, kwargs, expected, bank_before)
                graphs = [_graph(call, launches) for call in (triton_call, lightop_call)]
                samples = [[], []]
                for index in range(repeats):
                    for side in (index % 2, 1 - index % 2):
                        samples[side].append(_timing(graphs[side], launches))
                triton_us, lightop_us = map(statistics.median, samples)
                print(json.dumps(dict(
                    tokens=tokens, bank_rows=nvb, has_add=has_add,
                    write_prefix=write_prefix, has_norm=norm_dtype is not None,
                    triton_us=triton_us, lightop_us=lightop_us,
                    speedup=triton_us / lightop_us, triton_samples_us=samples[0],
                    lightop_samples_us=samples[1],
                )), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", required=True, help="module:function of the deployed Triton implementation"
    )
    parser.add_argument("--launches", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4, 6, 8, 12, 16, 24, 32, 48])
    parser.add_argument("--bank-rows", type=int, nargs="+", default=list(range(1, 9)))
    cli = parser.parse_args()
    if not _on_gfx938():
        parser.error("the benchmark requires gfx938")
    if min(cli.launches, cli.repeats) < 1:
        parser.error("launches and repeats must be positive")
    if any(t < 1 or t > 64 for t in cli.tokens) or any(n < 1 or n > 8 for n in cli.bank_rows):
        parser.error("tokens must be 1–64 and bank rows 1–8")
    module, function = cli.baseline.rsplit(":", 1)
    _benchmark(
        getattr(import_module(module), function), cli.launches, cli.repeats,
        cli.tokens, cli.bank_rows,
    )
