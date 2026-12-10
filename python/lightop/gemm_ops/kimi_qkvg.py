# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""BF16 Kimi K3.1 linear projections for the gfx938 decode graph."""

from .. import op


def kimi_qkvg_decode_pack_weight(weight):
    """Pack contiguous BF16 [6144, 7168] weight once after loading on gfx938."""
    return op.kimi_qkvg_decode_pack_weight(weight)


def kimi_qkvg_decode(input, packed_weight):
    """Project BF16 [M, 7168] to [M, 6144] with a prepacked weight.

    The device must be gfx938 and M must be 4, 6, 8, 12, 16, 24, 32, or 48.
    Pass the result of kimi_qkvg_decode_pack_weight as packed_weight.
    """
    return op.kimi_qkvg_decode(input, packed_weight)


def kimi_kda_output_decode_pack_weight(weight):
    """Pack contiguous BF16 [7168, 1536] weight once after loading on gfx938."""
    return op.kimi_kda_output_decode_pack_weight(weight)


def kimi_kda_output_decode(input, packed_weight):
    """Project BF16 [M, 1536] to [M, 7168] with a prepacked weight.

    The device must be gfx938 and M must be 4, 6, 8, 12, 16, 24, or 32.
    Pass the result of kimi_kda_output_decode_pack_weight as packed_weight.
    """
    return op.kimi_kda_output_decode(input, packed_weight)
