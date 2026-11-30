# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen3.8-27b sm_120 tp1 cached-replay GDN verify (`ops/ssm/_gdn_replay.py`).

The replay pair must reproduce the snapshot verify (`ops/ssm/_gdn_verify.py`) bitwise:

* `gdn_verify_save` writes the same outputs as `gdn_verify` and leaves the pool untouched;
* `gdn_replay` of a request's first `n_acc` saved tokens leaves its slot equal to the
  snapshot verify's state after token `n_acc - 1` (what the cache manager promotes);
* a padded request (slot -1), `n_acc = 0` and every slot not named stay bitwise unchanged.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm import (  # noqa: E501
    _gdn_replay as replay,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm import (  # noqa: E501
    _gdn_verify as snapshot,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the qwen3.8-27b sm_120 tp1 entries are certified on sm_120"
)

#: The model's GDN geometry: key heads, value heads, head widths.
H, HV, K, V = 16, 48, 128, 128


def _pool(slots: int, gen: torch.Generator) -> torch.Tensor:
    """Random int16 row codes and positive fp32 row scales in the int8-typed pool layout."""
    pool = torch.zeros(slots, HV, 2 * V + 4, K, dtype=torch.int8)
    flat = pool.view(slots, HV, (2 * V + 4) * K)
    codes = torch.randint(-32767, 32768, (slots, HV, V, K), generator=gen, dtype=torch.int32)
    flat[:, :, : 2 * V * K].view(torch.int16).view(slots, HV, V, K).copy_(codes.to(torch.int16))
    scales = torch.rand(slots, HV, V, generator=gen) * 1e-4
    flat[:, :, 2 * V * K :].view(torch.float32).copy_(scales)
    return pool.cuda()


@pytest.mark.parametrize("n,p", [(1, 4), (4, 4), (3, 2), (16, 4), (32, 4), (5, 5)])
def test_replay_matches_snapshot_verify(n: int, p: int) -> None:
    gen = torch.Generator().manual_seed(1000 * n + p)
    slots_n = n + 3
    pool = _pool(slots_n, gen)
    slots = torch.randperm(slots_n, generator=gen)[:n].to(torch.int32)  # distinct, scattered
    if n >= 4:
        slots[2] = -1  # a padded request
    slots = slots.cuda()
    rows = n * p
    mixed = torch.randn(rows, 2 * H * K + HV * V, generator=gen).to(torch.bfloat16).cuda()
    q = mixed[:, : H * K].view(1, rows, H, K)
    k = mixed[:, H * K : 2 * H * K].view(1, rows, H, K)
    v = mixed[:, 2 * H * K :].view(1, rows, HV, V)
    ab = torch.randn(rows, 2 * HV, generator=gen).to(torch.bfloat16).cuda()
    a, b = ab[:, :HV], ab[:, HV:]
    A_log = (torch.randn(HV, generator=gen) * 0.5).float().cuda()
    dt_bias = torch.randn(HV, generator=gen).float().cuda()

    snaps = torch.zeros(n, p, HV, 2 * V + 4, K, dtype=torch.int8, device="cuda")
    out_ref = torch.empty(rows, HV, V, dtype=torch.bfloat16, device="cuda")
    pool_ref = pool.clone()
    snapshot.gdn_verify(q, k, v, a, b, A_log, dt_bias, pool_ref, slots, snaps, out_ref, n, p)

    saved = replay.replay_buffers(n, p, H, HV, K, V, "cuda")
    out = torch.empty_like(out_ref)
    work = pool.clone()
    replay.gdn_verify_save(q, k, v, a, b, A_log, dt_bias, work, slots, saved, out, n, p)
    assert torch.equal(out, out_ref)
    assert torch.equal(work, pool), "the verify wrote the pool"

    # every acceptance count, 0 (nothing committed) included
    n_acc = torch.tensor([i % (p + 1) for i in range(n)], dtype=torch.int32, device="cuda")
    replay.gdn_replay(A_log, dt_bias, work, slots, n_acc, saved, n, p, H, K)
    torch.cuda.synchronize()
    named = set()
    for i in range(n):
        s, acc = int(slots[i]), int(n_acc[i])
        if s < 0:
            continue
        named.add(s)
        expect = pool[s] if acc == 0 else snaps[i, acc - 1]
        assert torch.equal(work[s], expect), (i, s, acc)
    for s in range(slots_n):
        if s not in named:
            assert torch.equal(work[s], pool[s]), f"slot {s} was not named but changed"


@pytest.mark.parametrize("layout", ["layer_major", "slot_major"])
def test_stacked_replay_matches_per_layer(layout: str) -> None:
    """`gdn_replay_layers` (every layer in one launch) against `gdn_replay` per layer, bitwise, for
    pools stacked layer-major and interleaved slot-major (the layer stride inside a slot)."""
    gen = torch.Generator().manual_seed(7)
    layers, n, p = 3, 6, 4
    slots_n = n + 2
    per = [_pool(slots_n, gen) for _ in range(layers)]
    if layout == "layer_major":
        pools = torch.stack(per)
    else:
        pools = torch.stack(per, dim=1).transpose(0, 1)
    ref = [x.clone() for x in per]
    slots = torch.randperm(slots_n, generator=gen)[:n].to(torch.int32).cuda()
    n_acc = torch.tensor([i % (p + 1) for i in range(n)], dtype=torch.int32, device="cuda")
    saved = replay.replay_buffers(n, p, H, HV, K, V, "cuda", layers=layers)
    for t in saved:
        t.copy_(torch.randn(t.shape, generator=gen).to(torch.bfloat16))
    A_log = (torch.randn(layers, HV, generator=gen) * 0.5).float().cuda()
    dt_bias = torch.randn(layers, HV, generator=gen).float().cuda()
    for j in range(layers):
        replay.gdn_replay(
            A_log[j], dt_bias[j], ref[j], slots, n_acc, tuple(t[j] for t in saved), n, p, H, K
        )
    replay.gdn_replay_layers(A_log, dt_bias, pools, slots, n_acc, saved, n, p, H, K)
    torch.cuda.synchronize()
    for j in range(layers):
        assert torch.equal(pools[j], ref[j]), f"layer {j}"
