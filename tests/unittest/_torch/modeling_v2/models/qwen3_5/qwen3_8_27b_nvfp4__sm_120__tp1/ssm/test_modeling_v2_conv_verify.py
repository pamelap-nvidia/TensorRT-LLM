# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen3.8-27b sm_120 tp1 verify-step conv in one launch (`conv_verify` in
`ops/ssm/_gdn_verify.py`).

It must equal, bitwise, the sequence it replaces in `_verify_gdn`: `conv_snapshots` (each
token's window snapshot) and then `p` single-token `causal_conv1d_update` launches (SiLU, no
bias) over the rows of an in_proj_qkvz column view:

* the conv output written over the rows,
* the snapshot buffer's `[:n, :p]` windows,
* the conv pool: each named slot advanced by `p` tokens, a padded request (slot -1) and every
  slot not named unchanged.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm._gdn_verify import (  # noqa: E501
    conv_snapshots,
    conv_verify,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm.causal_conv1d_update import (  # noqa: E501
    causal_conv1d_update,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the qwen3.8-27b sm_120 tp1 entries are certified on sm_120"
)

#: The model's conv geometry: conv channels (q|k|v), in_proj_qkvz width, kernel width.
D, QKVZ, W = 10240, 16384, 4
SLOTS = 24


def _split(x, conv, weight, slots, snap, n: int, p: int) -> None:
    conv_snapshots(x, conv, slots, snap, n, p)
    rows = x.view(n, p, x.shape[1])
    for t in range(p):
        causal_conv1d_update(rows[:, t], conv, weight, None, True, None, slots, -1)


def _inputs(n: int, p: int, pad: bool, scattered: bool, slot_stride_pad: bool, seed: int):
    gen = torch.Generator().manual_seed(seed)
    pool_slots = max(SLOTS, n + 8)
    proj = (torch.randn(n * p, QKVZ, generator=gen) * 2).to(torch.bfloat16).cuda()
    if slot_stride_pad:
        # A pool view whose slots are not adjacent (the manager's pools can carry a slot stride).
        conv = (torch.randn(pool_slots, D + 64, W - 1, generator=gen) * 2).to(torch.bfloat16).cuda()
        conv = conv[:, :D]
    else:
        conv = (torch.randn(pool_slots, D, W - 1, generator=gen) * 2).to(torch.bfloat16).cuda()
    weight = (torch.randn(D, W, generator=gen) * 0.5).to(torch.bfloat16).cuda()
    if scattered:
        slots = torch.randperm(pool_slots, generator=gen)[:n].to(torch.int32)
    else:
        slots = torch.arange(n, dtype=torch.int32)
    if pad:
        slots[n // 2] = -1
    snap = torch.full((n + 2, p + 1, D, W - 1), 7.0, dtype=torch.bfloat16).cuda()
    return proj, conv, weight, slots.cuda(), snap


@pytest.mark.parametrize(
    "n,p,pad,scattered,slot_stride_pad",
    [
        (1, 4, False, False, False),
        (2, 4, False, True, False),
        (3, 4, False, True, True),
        (4, 4, True, True, False),
        (16, 4, True, True, True),
        (32, 4, False, True, False),
        (4, 2, False, True, False),
        (8, 1, True, True, False),
        (3, 3, False, False, True),
    ],
)
def test_conv_verify_matches_split(n, p, pad, scattered, slot_stride_pad) -> None:
    ref = _inputs(n, p, pad, scattered, slot_stride_pad, seed=100 * n + p)
    out = tuple(t.clone() for t in ref)
    proj_r, conv_r, weight, slots, snap_r = ref
    proj_o, conv_o, _, _, snap_o = out
    _split(proj_r[:, :D], conv_r, weight, slots, snap_r, n, p)
    conv_verify(proj_o[:, :D], conv_o, weight, slots, snap_o, n, p)
    torch.cuda.synchronize()
    assert torch.equal(proj_o, proj_r), "conv output (and the untouched z columns)"
    assert torch.equal(conv_o, conv_r), "conv pool: advanced slots and untouched ones"
    assert torch.equal(snap_o, snap_r), "window snapshots (and the buffer beyond [:n, :p])"
    if pad:
        # Sanity: the split path leaves a padded request's rows as they were.
        orig = _inputs(n, p, pad, scattered, slot_stride_pad, seed=100 * n + p)[0]
        r = n // 2
        assert torch.equal(proj_o[r * p : (r + 1) * p], orig[r * p : (r + 1) * p])
