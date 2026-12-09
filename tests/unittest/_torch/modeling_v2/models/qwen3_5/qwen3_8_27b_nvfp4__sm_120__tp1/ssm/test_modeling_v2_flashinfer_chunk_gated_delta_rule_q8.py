# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen3.8-27b sm_120 tp1 flashinfer_chunk_gated_delta_rule_q8 entry.

Each cell against the entry's float64 sequential reference from the same dequantized
states, inputs in the domain the one-pass front end emits (unit-norm bf16 q/k, log-space
g < 0, beta a sigmoid):

* `o` in the band the chunked kernels are certified at (rtol 1.6e-2, atol 2e-3): a
  64-token WY reformulation with bf16 MMA operands, the same class of sum on every
  architecture (measured against fp64 on sm_103 at 1 x 8192 tokens: max abs 1.26e-3).
* the final states per value row: each pool within `sqrt(K) * scale / 2` of
  its own fp32 row (one int16 rounding a side), and the two fp32 rows within
  `1.5e-2 * |row| + 1e-5` -- the chunk-versus-sequential slack of the bf16-MMA chunked
  recurrence against the fp64 sequential reference. Measured on sm_120 over these cells:
  0.71-0.94% of the row norm beyond the int16 rounding. (The earlier `1e-3` never held;
  the int8 pool's rounding band, ~2.2% of the row norm, hid it.)
* slots the call did not name bitwise; `out` written in place.

At 188 SMs the cell's kernel (V-split x2 / fully fused) is asserted from the host plan.
Then the properties: V-split bitwise the fully fused kernel, the plan's cut points (host
only), and the guards on shared slot ids and on host lengths that disagree with
`cu_seqlens`.
"""

import zlib

import pytest
import torch
from flashinfer.utils import get_device_sm_count

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm import (  # noqa: E501
    _fi_delta_rule_sm120 as fdr,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm import (  # noqa: E501
    _fi_gdn_prefill as fgp,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.ssm.flashinfer_chunk_gated_delta_rule_q8 import (  # noqa: E501
    flashinfer_chunk_gated_delta_rule_q8 as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../..", ".."]
from _gdn_checks import (  # noqa: E402
    DEV,
    HV,
    H,
    K,
    V,
    assert_q8_rows_close,
    assert_untouched,
    q8_pool,
)
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the qwen3.8-27b sm_120 tp1 entries are certified on sm_120"
)

RTOL, ATOL_OUTPUT = 1.6e-2, 2e-3
#: The SM count of the card the routes are written for (RTX PRO 6000 Blackwell Server Edition).
_RTX_PRO_6000_SMS = 188
_POOL_SLOTS = 102


def _build(spec, seed):
    """`(args, extras)`: `__call__`'s positional arguments, the step output `out` views, and
    the pool backing."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    seqlens = spec["seqlens"]
    n, total = len(seqlens), sum(seqlens)
    q = torch.randn(1, total, H, K, generator=gen, device=DEV)
    k = torch.randn(1, total, H, K, generator=gen, device=DEV)
    q = (q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    v = torch.randn(1, total, HV, V, generator=gen, device=DEV).to(torch.bfloat16)
    a_log = torch.log(torch.rand(HV, generator=gen, device=DEV) * 15 + 1)
    x = torch.randn(1, total, HV, generator=gen, device=DEV) + torch.randn(
        HV, generator=gen, device=DEV
    )
    g = (-torch.exp(a_log) * torch.nn.functional.softplus(x)).float()
    beta = torch.rand(1, total, HV, generator=gen, device=DEV).sigmoid().float()
    if spec.get("pool") == "coalesced":
        slots = [100] + [7 * i + 2 for i in range(n - 1)]
    else:
        slots = torch.randperm(_POOL_SLOTS, generator=gen, device=DEV)[:n].tolist()
    zero = {slots[0]} if spec.get("zero_slot") else set()
    filled = [s for s in slots if s not in zero] + [0, _POOL_SLOTS - 1]
    filled = [s for s in filled if s not in zero]
    backing, pool = q8_pool(_POOL_SLOTS, spec.get("pool", "compact"), filled, gen, std=0.1)
    cu = torch.tensor([0] + torch.tensor(seqlens).cumsum(0).tolist(), dtype=torch.long, device=DEV)
    slot_t = torch.tensor(slots, dtype=torch.int32, device=DEV)
    # The step output: these context rows, then 3 rider rows the call must not touch.
    step_out = torch.full((1, total + 3, HV, V), -7.0, dtype=torch.bfloat16, device=DEV)
    out = step_out[:, :total]
    args = [q, k, v, g, beta, pool, slot_t, cu, tuple(seqlens), out]
    return args, dict(
        backing=backing, neighbors=backing[:, 1:].clone(), step_out=step_out, slots=slots
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    args, extras = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    pool, out = args[5], args[9]
    seqlens = cell.spec["seqlens"]
    # The route this GPU takes for the cell, planned from its SM count as the op does.
    sms = get_device_sm_count(torch.device(DEV))
    route = fgp.plan(tuple(seqlens), HV, sms)
    if sms == _RTX_PRO_6000_SMS:  # the card the routes are written for: a wrong one fails
        assert route == cell.spec["route"], (route, cell.spec["route"])
    elif route != cell.spec["route"]:
        pytest.skip(
            f"the cell certifies the {cell.spec['route']!r} route, which plan() does not pick "
            f"at {sms} SMs ({route!r}); the routes are written for the 188-SM RTX PRO 6000"
        )
    pool_before = pool.clone()
    tail_before = extras["step_out"][:, sum(seqlens) :].clone()
    ref_o, ref_pool = op.reference(*args)

    o = op(*args)

    assert o is out, "out is written in place and returned"
    assert torch.equal(extras["step_out"][:, sum(seqlens) :], tail_before), "rider rows written"
    assert torch.isfinite(o.float()).all()
    torch.testing.assert_close(o.float(), ref_o.float(), rtol=RTOL, atol=ATOL_OUTPUT)
    assert_q8_rows_close(pool, ref_pool, extras["slots"], row_rel=1.5e-2, abs_slack=1e-5)
    assert_untouched(pool, pool_before, extras["slots"])
    if cell.spec.get("pool") == "coalesced":
        assert torch.equal(extras["backing"][:, 1:], extras["neighbors"]), (
            "another layer's states were written"
        )


def _refuse_fully_fused(*_args, **_kwargs) -> None:
    raise AssertionError("the V-split route fell back to the fully fused launcher")


@pytest.mark.parametrize(
    "seqlens",
    [(2048,), (100,), (6144, 2048), (700, 1300, 64, 1)],
    ids=["1x2048", "1x100", "6144+2048", "700+1300+64+1"],
)
def test_vsplit_is_bitwise_the_fully_fused_kernel(seqlens, monkeypatch) -> None:
    """The same call on both kernels, the plan's choice overridden: V is never a reduction
    dimension, so `o` and the pool are bitwise equal, for one sequence or several."""
    args, _ = _build(dict(seqlens=seqlens), seed=zlib.crc32(str(seqlens).encode()))
    pool = args[5]
    pristine = pool.clone()
    results = {}
    for route in ("vsplit", "fused"):
        pool.copy_(pristine)
        args[9].fill_(-7.0)  # rows one kernel leaves unwritten cannot pass as the other's
        with monkeypatch.context() as patch:
            patch.setattr(fgp, "plan", lambda *_a, _route=route: _route)
            if route == "vsplit":
                patch.setattr(fdr, "_fully_fused_prefill", _refuse_fully_fused)
            results[route] = (op(*args).clone(), pool.clone())
    (vsplit_o, vsplit_pool), (fused_o, fused_pool) = results["vsplit"], results["fused"]
    assert torch.equal(vsplit_o.view(torch.int16), fused_o.view(torch.int16)), "o differs"
    assert torch.equal(vsplit_pool, fused_pool), "the pool differs"


@pytest.mark.parametrize(
    "seqlens, route",
    [
        # Measured kernel ms (fully fused / V-split x2), RTX PRO 6000, cold L2, where known.
        ((1,), "vsplit"),
        ((100,), "vsplit"),
        ((2048,), "vsplit"),  # 0.194 / 0.143
        ((8192,), "vsplit"),  # 0.707 / 0.518
        ((8190, 2), "vsplit"),
        ((2, 8190), "vsplit"),
        ((8128, 2), "vsplit"),  # 0.712 / 0.520
        ((6144, 2048), "vsplit"),  # 0.547 / 0.410: 192 V-split CTAs, but one sequence leads
        ((5000, 3000), "vsplit"),  # 0.454 / 0.415
        ((7000, 1000, 64, 64), "vsplit"),  # 0.626 / 0.462
        ((4000, 2000, 1000, 1000), "vsplit"),  # 0.387 / 0.351
        ((4096, 4096), "fused"),  # 0.378 / 0.549: the doubled grid spills a second wave
        ((3000, 3000, 2000), "fused"),  # 0.296 / 0.414
        ((2048, 2048, 2048, 2048), "fused"),  # 0.408 / 0.438
        ((2048, 2048, 2048, 1920), "fused"),
        ((700, 1300, 64, 1), "fused"),
        ((1024,) * 8, "fused"),  # 0.348 / 0.383
        ((256,) * 4, "vsplit"),  # 0.098 / 0.095: short CTAs, V-split's halved fixed cost
        ((1,) * 8, "vsplit"),  # 0.065 / 0.053
    ],
)
def test_plan_cut_points(seqlens, route) -> None:
    """The host plan at 188 SMs (pure host arithmetic)."""
    assert fgp.plan(seqlens, HV, _RTX_PRO_6000_SMS) == route


def test_plan_keeps_vsplit_to_one_wave_per_sequence() -> None:
    """V-split x2 runs only where one sequence's doubled grid fits in a wave."""
    assert fgp.plan((8192,), HV, 2 * HV) == "vsplit"
    assert fgp.plan((8192,), HV, 2 * HV - 1) == "fused"


def test_guard_refuses_seqlens_off_cu_seqlens() -> None:
    """The host lengths choose the launch, so they must be `cu_seqlens`' own."""
    args, _ = _build(dict(seqlens=(64, 64)), seed=12)
    args[8] = (96, 32)
    with pytest.raises(AssertionError, match="cu_seqlens' lengths"):
        with validating(op):
            op(*args)


def test_guard_refuses_shared_slot_ids() -> None:
    """Two sequences scattering into one slot leave its final state nondeterministic
    (and both start from it); the guard refuses it."""
    args, _ = _build(dict(seqlens=(64, 64)), seed=11)
    args[6] = torch.tensor([4, 4], dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError, match="sharing a slot"):
        with validating(op):
            op(*args)
