# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mamba2 SSM state with float32 heads packed in a float16 pool (kv_cache_config.mamba_ssm_fp32_heads)."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

fp32_heads_state = pytest.importorskip("tensorrt_llm._torch.modules.mamba.fp32_heads_state")
Mamba2Fp32HeadsState = fp32_heads_state.Mamba2Fp32HeadsState

from tensorrt_llm._torch.modules.mamba import PAD_SLOT_ID  # noqa: E402
from tensorrt_llm._torch.pyexecutor.config_utils import (  # noqa: E402
    MAMBA2_FP32_HEADS_LAYOUT,
    Mamba2Fp32HeadsGeometry,
    local_fp32_heads,
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# nheads, head_dim, dstate, ngroups, float32 heads
_CASES = [
    (16, 64, 128, 2, (1, 4, 5, 11)),
    (64, 64, 128, 8, tuple(range(0, 64, 3))),
    (8, 32, 64, 1, ()),
    (8, 32, 64, 1, tuple(range(8))),
]


def _rows(n_fp32: int, nheads: int, head_dim: int) -> int:
    """Rows per head that Mamba2Fp32HeadsGeometry reserves for n_fp32 float32 heads."""
    return head_dim + -(-n_fp32 * head_dim // nheads)


def _pool(slots: int, nheads: int, rows: int, dstate: int, slot_pad: int = 0) -> torch.Tensor:
    """A random float16 pool whose slots are spaced like the V2 manager's coalesced pages."""
    elems = nheads * rows * dstate
    raw = torch.randn(slots, elems + slot_pad, device="cuda").half()
    return raw[:, :elems].view(slots, nheads, rows, dstate)


def _fp16_heads(nheads: int, fp32_heads: tuple[int, ...]) -> list[int]:
    return [h for h in range(nheads) if h not in fp32_heads]


def _reference_step(state, x, dt, A, B, C, D, dt_bias, fp16_heads):
    """One decode step in float32; the float16 heads' new state rounded to nearest."""
    heads_per_group = x.shape[1] // B.shape[1]
    dt = F.softplus(dt.float() + dt_bias)
    dA = torch.exp(A * dt)
    B = B.float().repeat_interleave(heads_per_group, dim=1)
    C = C.float().repeat_interleave(heads_per_group, dim=1)
    x = x.float()
    new = state * dA[..., None, None] + (dt[..., None] * B)[:, :, None, :] * x[..., None]
    out = (new * C[:, :, None, :]).sum(-1) + x * D[:, None]
    new[:, fp16_heads] = new[:, fp16_heads].half().float()
    return out, new


@needs_cuda
@pytest.mark.parametrize("case", _CASES)
def test_store_load_round_trip(case):
    nheads, head_dim, dstate, _, fp32 = case
    rows = _rows(len(fp32), nheads, head_dim)
    layout = Mamba2Fp32HeadsState(fp32, nheads, head_dim, dstate, rows).to("cuda")
    pool = _pool(12, nheads, rows, dstate, slot_pad=64)
    before = pool.clone()
    slots = torch.tensor([7, 2, 9], dtype=torch.int32, device="cuda")
    # Down to float16 subnormals: rounding to nearest keeps them.
    states = torch.randn(3, nheads, head_dim, dstate, device="cuda") * 1e-3

    layout.store(pool, slots, states)

    expected = states.clone()
    fp16 = _fp16_heads(nheads, fp32)
    expected[:, fp16] = expected[:, fp16].half().float()
    assert torch.equal(layout.load(pool, slots), expected)
    others = [s for s in range(12) if s not in (7, 2, 9)]
    assert torch.equal(pool[others], before[others])


@needs_cuda
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_decode_matches_float32_reference(case, out_dtype):
    nheads, head_dim, dstate, ngroups, fp32 = case
    batch, nslots = 6, 10
    rows = _rows(len(fp32), nheads, head_dim)
    layout = Mamba2Fp32HeadsState(fp32, nheads, head_dim, dstate, rows).to("cuda")
    gen = torch.Generator(device="cuda").manual_seed(0)
    pool = _pool(nslots, nheads, rows, dstate, slot_pad=32)
    all_slots = torch.arange(nslots, dtype=torch.int32, device="cuda")
    layout.store(
        pool, all_slots, torch.randn(nslots, nheads, head_dim, dstate, generator=gen, device="cuda")
    )
    before = layout.load(pool, all_slots)
    slots = torch.randperm(nslots, generator=gen, device="cuda")[:batch].int()
    x = torch.randn(batch, nheads, head_dim, generator=gen, device="cuda").bfloat16()
    dt = torch.randn(batch, nheads, generator=gen, device="cuda")
    A = -torch.rand(nheads, generator=gen, device="cuda") * 4
    B = torch.randn(batch, ngroups, dstate, generator=gen, device="cuda").bfloat16()
    C = torch.randn(batch, ngroups, dstate, generator=gen, device="cuda").bfloat16()
    D = torch.randn(nheads, generator=gen, device="cuda")
    dt_bias = torch.randn(nheads, generator=gen, device="cuda")
    out = torch.empty(batch, nheads, head_dim, dtype=out_dtype, device="cuda")

    layout.update(pool, x, dt, A, B, C, D, dt_bias, slots, out)

    fp16 = _fp16_heads(nheads, fp32)
    ref_out, ref_state = _reference_step(before[slots.long()], x, dt, A, B, C, D, dt_bias, fp16)
    tol = 1e-4 if out_dtype == torch.float32 else 1e-2
    torch.testing.assert_close(out.float(), ref_out, rtol=tol, atol=tol)
    after = layout.load(pool, all_slots)
    got = after[slots.long()]
    torch.testing.assert_close(got[:, list(fp32)], ref_state[:, list(fp32)], rtol=1e-5, atol=1e-6)
    # One float16 ulp: the kernel and torch may round a few ties differently.
    torch.testing.assert_close(got[:, fp16], ref_state[:, fp16], rtol=1e-3, atol=1e-6)
    untouched = [s for s in range(nslots) if s not in slots.tolist()]
    assert torch.equal(after[untouched], before[untouched])


@needs_cuda
def test_decode_skips_pad_slots():
    nheads, head_dim, dstate, ngroups, fp32 = _CASES[0]
    rows = _rows(len(fp32), nheads, head_dim)
    layout = Mamba2Fp32HeadsState(fp32, nheads, head_dim, dstate, rows).to("cuda")
    pool = _pool(6, nheads, rows, dstate)
    before = pool.clone()
    slots = torch.tensor([3, PAD_SLOT_ID, 5], dtype=torch.int32, device="cuda")
    x = torch.randn(3, nheads, head_dim, device="cuda").bfloat16()
    dt = torch.randn(3, nheads, device="cuda")
    B = torch.randn(3, ngroups, dstate, device="cuda").bfloat16()
    C = torch.randn(3, ngroups, dstate, device="cuda").bfloat16()
    A, D, dt_bias = (torch.randn(nheads, device="cuda") for _ in range(3))
    out = torch.empty(3, nheads, head_dim, dtype=torch.bfloat16, device="cuda")

    layout.update(pool, x, dt, A, B, C, D, dt_bias, slots, out)

    assert torch.equal(pool[[0, 1, 2, 4]], before[[0, 1, 2, 4]])
    assert not torch.equal(pool[3], before[3]) and not torch.equal(pool[5], before[5])
    assert torch.isfinite(out).all()


def test_rejects_float32_heads_that_do_not_fit():
    with pytest.raises(ValueError, match="do not fit"):
        Mamba2Fp32HeadsState((0, 1, 2), 8, 32, 64, rows=_rows(2, 8, 32))


@needs_cuda
def test_rejects_unpacked_pool():
    layout = Mamba2Fp32HeadsState((0,), 8, 32, 64, rows=_rows(1, 8, 32)).to("cuda")
    # The plain [slots, nheads, head_dim, dstate] pool of a manager that ignored the geometry.
    pool = torch.zeros(4, 8, 32, 64, dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="V2 KV cache manager"):
        layout.load(pool, torch.zeros(1, dtype=torch.int32, device="cuda"))


def test_local_fp32_heads_follow_tp_sharding():
    heads = (0, 5, 31, 32, 40, 63)
    assert local_fp32_heads(heads, 64, 1, 0) == list(heads)
    assert local_fp32_heads(heads, 64, 2, 0) == [0, 5, 31]
    assert local_fp32_heads(heads, 64, 2, 1) == [0, 8, 31]


@needs_cuda
def test_mamba2_mixer_decode_with_fp32_heads_matches_float32_state():
    """Mamba2Mixer decode on the packed pool against the same mixer on a float32 pool."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modules.mamba.mamba2_mixer import Mamba2Mixer
    from tensorrt_llm.models.modeling_utils import QuantConfig

    heads, head_dim, groups, dstate, dconv, layer = 16, 64, 2, 128, 4, 3
    fp32 = (1, 4, 5, 11)
    rows = _rows(len(fp32), heads, head_dim)
    geometry = Mamba2Fp32HeadsGeometry(
        layout=MAMBA2_FP32_HEADS_LAYOUT,
        dtype=torch.float16,
        shape=(rows, dstate),
        fp32_heads=((layer, fp32), (layer + 2, (0,))),
    )

    def make_mixer(cache_dtype, pool_geometry):
        quant_config = QuantConfig()
        quant_config.mamba_ssm_cache_dtype = cache_dtype
        config = ModelConfig(quant_config=quant_config, ssm_state_pool_geometry=pool_geometry)
        with torch.device("cuda"):
            mixer = Mamba2Mixer(
                d_model=256,
                d_state=dstate,
                d_conv=dconv,
                nheads=heads,
                n_groups=groups,
                head_dim=head_dim,
                chunk_size=128,
                layer_idx=layer,
                dtype=torch.bfloat16,
                config=config,
            )
        gen = torch.Generator(device="cuda").manual_seed(0)
        with torch.no_grad():
            for p in (mixer.conv1d.weight, mixer.conv1d.bias, mixer.D, mixer.dt_bias):
                p.copy_(torch.randn(p.shape, generator=gen, device="cuda") * 0.5)
            mixer.A.copy_(-0.5 - torch.rand(mixer.A.shape, generator=gen, device="cuda"))
        mixer.post_load_weights()
        return mixer

    mixed = make_mixer(torch.float16, geometry)
    reference = make_mixer(torch.float32, None)
    assert mixed._fp32_heads_state.fp32_heads == fp32
    assert mixed._prefill_state_dtype == torch.float32
    assert reference._fp32_heads_state is None

    batch, nslots = 6, 10
    d_inner = heads * head_dim
    conv_dim = d_inner + 2 * groups * dstate
    gen = torch.Generator(device="cuda").manual_seed(1)
    zxbcdt = torch.randn(batch, d_inner + conv_dim + heads, generator=gen, device="cuda").bfloat16()
    conv_state = torch.randn(nslots, conv_dim, dconv - 1, generator=gen, device="cuda").bfloat16()
    slots = torch.randperm(nslots, generator=gen, device="cuda")[:batch].int()
    pool = _pool(nslots, heads, rows, dstate)
    all_slots = torch.arange(nslots, dtype=torch.int32, device="cuda")
    mixed._fp32_heads_state.store(
        pool, all_slots, torch.randn(nslots, heads, head_dim, dstate, generator=gen, device="cuda")
    )
    # The same start for both: the float16 heads already rounded.
    ref_state = mixed._fp32_heads_state.load(pool, all_slots)

    def decode(mixer, temporal):
        out = torch.zeros(batch, d_inner, dtype=torch.bfloat16, device="cuda")
        layer_cache = SimpleNamespace(conv=conv_state.clone(), temporal=temporal)
        metadata = SimpleNamespace(
            num_contexts=0,
            seq_lens=torch.ones(batch, dtype=torch.int32),
            num_ctx_tokens=0,
            num_tokens=batch,
            kv_cache_manager=SimpleNamespace(
                mamba_layer_cache=lambda layer_idx: layer_cache, is_speculative=lambda: False
            ),
            mamba_metadata=SimpleNamespace(state_indices=slots),
        )
        mixer.forward_core(zxbcdt.clone(), metadata, metadata.mamba_metadata, None, out)
        torch.cuda.synchronize()
        return out

    ref_out = decode(reference, ref_state)
    out = decode(mixed, pool)

    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)
    fp16 = _fp16_heads(heads, fp32)
    ref_state[:, fp16] = ref_state[:, fp16].half().float()
    torch.testing.assert_close(
        mixed._fp32_heads_state.load(pool, all_slots), ref_state, rtol=1e-3, atol=1e-6
    )
