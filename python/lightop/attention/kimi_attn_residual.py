# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fused Kimi attention residual aggregation for small decode batches."""

from .. import op


def supports_kimi_attn_residual(
    prefix_sum, bank, cw, ow, out, nvb, score_eps, out_eps,
    *, addend=None, prefix_out=None, write_prefix=False,
):
    """Return whether the native kernel accepts this invocation."""
    supports = getattr(op, "supports_kimi_attn_residual", None)
    return supports is not None and supports(
        prefix_sum, bank, cw, ow, out, nvb, score_eps, out_eps,
        addend, prefix_out, write_prefix,
    )


def kimi_attn_residual_out(
    prefix_sum, bank, cw, ow, out, nvb, score_eps, out_eps,
    *, addend=None, prefix_out=None, write_prefix=False,
):
    """Score prefix and bank rows, mix them with softmax and optionally apply RMSNorm.

    The native path takes BF16 residuals of width 7168 on gfx938, one through
    eight valid bank rows and at most 64 tokens. Feature columns are contiguous.
    The combined score weight `cw` is FP32. `ow` is a BF16/FP32 output RMSNorm
    weight or None for an unnormalized mixture. If `addend` is supplied,
    `prefix_out` receives the rounded BF16 sum. With `write_prefix=True`, the
    same prefix value is copied to `bank[:, nvb]`. Pass distinct output buffers.
    """
    kernel = getattr(op, "kimi_attn_residual_out", None)
    if kernel is None:
        raise RuntimeError("Kimi attention residual requires a LightOp build with the native kernel")
    kernel(
        prefix_sum, bank, cw, ow, out, nvb, score_eps, out_eps,
        addend, prefix_out, write_prefix,
    )
