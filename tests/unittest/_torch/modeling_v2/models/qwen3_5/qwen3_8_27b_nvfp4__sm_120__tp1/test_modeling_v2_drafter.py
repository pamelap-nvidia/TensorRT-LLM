# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the qwen3_5 target's drafter reductions (modeling.py):

* `_DraftLMHead` over a vocabulary subset equals the full NVFP4 head (Marlin W4A16) at the subset's ids
  within the two kernels' bf16 rounding, with the same argmax, at the drafter's row counts (GEMV <= 4 rows,
  Marlin above);
* `_Nvfp4Proj(_bf16_to_nvfp4_values(W))` matches ``x @ W.T`` within NVFP4's error band at the MTP layer's
  projection shapes (GEMV-capable K and Marlin-only K);
* the drafter's MTP layer class takes the draft loop's step-0 ``pick_rows`` and hands them to the built-in
  layer as compact ``kept_rows`` (the rows it returns are the picked rows of the full output), and on that
  pass only its attention's backend call goes to the target's ``draft_attention`` (the engine's backend
  where that returns None), with the module's output gate applied after either;
* on a separate draft KV cache that attention reads the drafter's pool offset and the page table, pools and
  page size the draft loop swapped into the metadata, with the step's lengths, and declines pages the target's
  op does not read;
* on a prompt step that attention asks the op for each context's last q-tile only
  (``skip_leading_q_tiles``: the pass reads a context's last row), into an output whose other rows are zero;
* on a decode step, draft step 0's attention takes the verify step's SPEC_DEC launch with the step's lengths
  and per-row lengths, on the drafter's page table, pools and page size when it has its own cache (the
  per-row table rebuilt from it), and declines where that launch does not apply; the target core sends
  draft step 0 to the step's target.
"""

import inspect

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1 import (
    modeling as M,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the Qwen3.8-27B sm_120 tp1 entries are certified on sm_120"
)

DEV = "cuda"
VOCAB, HIDDEN = 248320, 5120


class _W:
    def __init__(self, t):
        self.data = t


def _head(seed: int):
    """Random checkpoint-like NVFP4 lm_head: E2M1 codes, normal E4M3 block scales, fp32 global."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randint(0, 256, (VOCAB, HIDDEN // 2), generator=g, device=DEV, dtype=torch.int32).to(
        torch.uint8
    )
    sf = torch.randint(
        0x30, 0x40, (VOCAB, HIDDEN // 16), generator=g, device=DEV, dtype=torch.int32
    )
    return w, sf.to(torch.uint8).view(torch.float8_e4m3fn), torch.tensor(1.0 / 64, device=DEV)


@pytest.mark.parametrize("rows", [1, 3, 4, 8, 32])
def test_draft_head_matches_full_head(rows):
    w, sf, ws2 = _head(rows)

    class Core:
        pass

    core = Core()
    core.w = {"lm_w": _W(w), "lm_sf": _W(sf), "lm_ws2": _W(ws2)}
    ids = M._draft_vocab_ids(None, VOCAB, DEV)
    head = M._DraftLMHead(core, ids)
    full = M._recipes.lm_head_marlin(w, sf, ws2)
    h = torch.randn(rows, HIDDEN, device=DEV, dtype=torch.bfloat16)
    ref = M._marlin(full, h, rows, launch_hint=0).float()[:, ids]
    out = head(h).float()
    assert out.shape == (rows, ids.numel())
    tol = 1e-2 * ref.abs().max().item()
    assert (out - ref).abs().max().item() <= tol
    assert torch.equal(out.argmax(-1), ref.argmax(-1))


@pytest.mark.parametrize("n,k", [(5120, 6144), (34816, 5120), (5120, 10240), (5120, 17408)])
@pytest.mark.parametrize("rows", [1, 4, 5, 32])
def test_nvfp4_proj_matches_bf16(n, k, rows):
    g = torch.Generator(device=DEV).manual_seed(n + k + rows)
    W = (torch.randn(n, k, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
    x = torch.randn(rows, k, generator=g, device=DEV).to(torch.bfloat16)
    proj = M._Nvfp4Proj(M._bf16_to_nvfp4_values(W))
    ref = x.float() @ W.float().t()
    out = proj(x).float()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.12, rel  # NVFP4 (E2M1, 16-element E4M3 block scales) on Gaussian weights: ~0.09


class _Attention(torch.nn.Module):
    """Stands in for the drafter's attention module: `forward_impl` is the backend call on the fused rows
    (here a per-row map that records its calls), `apply_output_gate` multiplies by the gate."""

    def __init__(self):
        super().__init__()
        self.backend_calls = 0

    def forward_impl(self, q, k, v, attn_metadata, *args, output_gate=None, **kwargs):
        self.backend_calls += 1
        out = q[:, :4] * 3
        return out if output_gate is None else self.apply_output_gate(out, output_gate)

    def apply_output_gate(self, out, gate):
        return out * gate

    def forward(self, x, attn_metadata=None, gate=None):
        return self.forward_impl(x, None, None, attn_metadata, None, output_gate=gate)


class _RowwiseLayer(torch.nn.Module):
    """Stands in for the built-in MTP layer: every row through its attention and a per-row map,
    ``kept_rows`` as Qwen3NextMTP.forward takes them (compact: only those rows, in their order)."""

    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()

    def forward(self, x, kept_rows=None, attn_metadata=None, gate=None, **kwargs):
        y = self.self_attn(x, attn_metadata, gate) * 2 + 1
        if kept_rows is None:
            return y
        assert kept_rows.compact and kept_rows.all_rank_counts is None
        return y.index_select(0, kept_rows.ids)


def test_draft_layer_picks_rows(monkeypatch):
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextMTP
    from tensorrt_llm._torch.speculative.interface import (
        DISABLE_DRAFT_ROW_PICK_ENV_VAR,
        draft_layer_picks_rows,
    )

    # The built-in layer still takes kept_rows, and the pick class puts its forward first.
    assert "kept_rows" in inspect.signature(Qwen3NextMTP.forward).parameters
    builtin = M._with_mixin(M._PickRowsMTPLayer, Qwen3NextMTP)
    assert M._with_mixin(M._PickRowsMTPLayer, Qwen3NextMTP) is builtin
    assert issubclass(builtin, Qwen3NextMTP) and builtin.__name__ == "Qwen3NextMTPPickRows"
    assert builtin.forward is M._PickRowsMTPLayer.forward and builtin.supports_pick_rows

    layer = _RowwiseLayer()
    assert not draft_layer_picks_rows(layer)
    layer.__class__ = M._with_mixin(M._PickRowsMTPLayer, _RowwiseLayer)
    assert draft_layer_picks_rows(layer)
    monkeypatch.setenv(DISABLE_DRAFT_ROW_PICK_ENV_VAR, "1")
    assert not draft_layer_picks_rows(layer)
    monkeypatch.delenv(DISABLE_DRAFT_ROW_PICK_ENV_VAR)

    x = torch.randn(37, 16, device=DEV)
    full = layer(x)
    # A context's last row, then two generation requests' last accepted rows.
    ids = torch.tensor([29, 31, 36], device=DEV, dtype=torch.long)
    torch.testing.assert_close(layer(x, pick_rows=ids), full[ids], rtol=0, atol=0)
    with pytest.raises(AssertionError):
        layer(x, pick_rows=ids, kept_rows=object())


def test_draft_attention_on_target():
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextAttention

    # The built-in attention still has the backend call this mixin overrides (Qwen3NextAttention
    # passes the gate on to Attention.forward_impl).
    assert issubclass(Qwen3NextAttention, Attention)
    assert "output_gate" in inspect.signature(Attention.forward_impl).parameters
    assert M._with_mixin(M._TargetAttentionDraft, Qwen3NextAttention).__name__ == (
        "Qwen3NextAttentionOnTarget"
    )

    layer = _RowwiseLayer()
    layer.__class__ = M._with_mixin(M._PickRowsMTPLayer, _RowwiseLayer)
    attn = layer.self_attn
    attn.__class__ = M._with_mixin(M._TargetAttentionDraft, _Attention)
    seen = []

    def target(qkv, md):
        seen.append((qkv.shape[0], md))
        return None if md == "decode" else qkv[:, :4] * 3 + 0.5

    layer._q27_step0_attention = target
    x = torch.randn(9, 8, device=DEV)
    gate = torch.rand(9, 4, device=DEV)
    ids = torch.tensor([4, 8], device=DEV, dtype=torch.long)
    engine = (x[:, :4] * 3 * gate) * 2 + 1
    on_target = ((x[:, :4] * 3 + 0.5) * gate) * 2 + 1
    # A picked pass of a prefill step: the target's attention, then the module's gate.
    torch.testing.assert_close(
        layer(x, pick_rows=ids, attn_metadata="prefill", gate=gate), on_target[ids]
    )
    assert attn.backend_calls == 0 and seen == [(9, "prefill")]
    # The target declines (a decode step): the engine's backend.
    torch.testing.assert_close(
        layer(x, pick_rows=ids, attn_metadata="decode", gate=gate), engine[ids]
    )
    assert attn.backend_calls == 1
    # Not a picked pass (draft steps 1+, or the pick off): the engine's backend, the hook untouched.
    torch.testing.assert_close(layer(x, attn_metadata="prefill", gate=gate), engine)
    assert attn.backend_calls == 2 and len(seen) == 2 and attn._q27_attention is None


def test_draft_attention_args_on_draft_cache():
    class _Manager:
        def __init__(self, offsets, dtype="fp8", window=None, high=None):
            self.layer_offsets = offsets
            self.dtype = dtype
            self.max_attention_window_vec = [window] * (max(offsets.values()) + 1)
            self.mixed_precision_high_layers = high

    target = _Manager({3: 0, 7: 1})
    assert M._draft_pool_offset(_Manager({64: 0}), target, 64, 4096) == 0
    assert M._draft_pool_offset(_Manager({64: 0}, window=4096), target, 64, 4096) == 0
    # Not the drafter's layer, no drafter layer, or pages the target's op does not read.
    assert M._draft_pool_offset(_Manager({64: 0}), target, 7, 4096) is None
    assert M._draft_pool_offset(_Manager({64: 0}), target, None, 4096) is None
    assert M._draft_pool_offset(_Manager({64: 0}, dtype="bf16"), target, 64, 4096) is None
    assert M._draft_pool_offset(_Manager({64: 0}, window=1024), target, 64, 4096) is None
    assert M._draft_pool_offset(_Manager({64: 0}, high=[64]), target, 64, 4096) is None

    class _Metadata:  # after the draft loop's swap (`draft_kv_cache_context`)
        kv_cache_block_offsets = torch.arange(2 * 5 * 2 * 3).reshape(2, 5, 2, 3)
        host_kv_cache_pool_pointers = torch.tensor([[11, 12]])
        host_kv_cache_pool_mapping = torch.tensor([[0, 0]])
        tokens_per_block = 32

    md = _Metadata()
    lens = torch.tensor([7, 9, 4])
    args = dict(
        num_contexts=2,
        sequence_length=lens,
        kv_cache_block_offsets=None,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        tokens_per_block=64,
    )
    full = M._on_manager(args, md)
    assert full["kv_cache_block_offsets"] is md.kv_cache_block_offsets
    assert full["host_kv_cache_pool_pointers"] is md.host_kv_cache_pool_pointers
    assert full["host_kv_cache_pool_mapping"] is md.host_kv_cache_pool_mapping
    assert full["tokens_per_block"] == 32
    assert full["sequence_length"] is lens and full["num_contexts"] == 2
    gen = M._on_manager(args, md, slice(2, 5))
    torch.testing.assert_close(gen["kv_cache_block_offsets"], md.kv_cache_block_offsets[:, 2:5])
    # The step's own arguments stay the target's.
    assert args["kv_cache_block_offsets"] is None and args["tokens_per_block"] == 64


def test_draft_attention_on_prefill_step(monkeypatch):
    calls = []

    def op(qkv, out, **kw):
        calls.append(dict(kw, rows=qkv.shape[0]))
        out[-1] = 5.0  # a context's last row; the rows before its last q-tile may stay unwritten

    monkeypatch.setattr(M, "attention_sm120", op)
    monkeypatch.setattr(M, "is_in_breakable_cuda_graph", lambda: False)

    class _Bound:
        cm = object()
        pool_idx = {3: 0, 7: 1, 64: 2}
        attn_buffers = "buffers"

    class _Core:
        _bound = _Bound()
        draft_attn_layer = 64
        q_width, kv_width = 12, 4
        kv_scale_orig_quant = kv_scale_quant_orig = "unit"

    class _Metadata:  # the drafter's layer in the target's KV cache
        num_contexts = 2
        kv_cache_manager = _Bound.cm
        max_seq_len = 4096

    # A prompt step of two contexts (5 and 3 rows), as `prepare` leaves it.
    n = 8
    attn = dict(num_contexts=2, num_ctx_tokens=n, sequence_length=torch.tensor([5, 3]))
    pt = M.PrefillTarget(_Core())
    pt._step = M._PrefillStep(
        num_tokens=n,
        physical_tokens=n,
        num_prefill_tokens=n,
        num_prefills=2,
        num_decodes=0,
        ctx_lens=(5, 3),
        attn=attn,
        verify=None,
        si_p=None,
        si_d=None,
        hi_p=None,
        all_initial_states=True,
        qsl_long_p=None,
        skip_leading_q_tiles=False,  # the target's final layer: every row (the drafter reads them)
        row_slice=None,
    )
    qkv = torch.randn(n, 12 + 2 * 4)
    out = pt.draft_attention(qkv, _Metadata())
    assert out.shape == (n, 12) and len(calls) == 1
    kw = calls[0]
    assert kw["skip_leading_q_tiles"] is True and kw["rows"] == n and kw["layer_idx"] == 2
    assert kw["num_contexts"] == 2 and kw["sequence_length"] is attn["sequence_length"]
    # What the op leaves unwritten is zero (it passes the gate, o_proj and the norm before the pick).
    assert (out[-1] == 5.0).all() and (out[:-1] == 0).all()


def test_draft_attention_on_decode_step(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "attention_sm120_verify", lambda qkv, out, **kw: calls.append(kw))
    monkeypatch.setattr(M, "_VERIFY_ATTN", "specdec")

    class _Manager:
        def __init__(self, dtype="fp8"):
            self.layer_offsets = {64: 0}
            self.dtype = dtype
            self.max_attention_window_vec = [None]
            self.mixed_precision_high_layers = None

    class _Bound:
        cm = _Manager()
        pool_idx = {3: 0, 7: 1, 64: 2}
        attn_buffers = "buffers"

    class _Core:
        _bound = _Bound()
        draft_attn_layer = 64
        q_width, kv_width = 12, 4
        kv_scale_orig_quant = kv_scale_quant_orig = "unit"

    class _Metadata:
        def __init__(self, cm, offsets, pointers, num_contexts=0):
            self.num_contexts = num_contexts
            self.max_seq_len = 4096
            self.kv_cache_manager = cm
            self.kv_cache_block_offsets = offsets
            self.host_kv_cache_pool_pointers = pointers
            self.host_kv_cache_pool_mapping = torch.tensor([[0, 0]])
            self.tokens_per_block = 32

    # A decode step of 2 requests (padded to 3), 4 verify rows each, as `prepare` and `forward` leave it.
    p, n = 4, 3
    rows = n * p
    lens = torch.tensor([30, 41, 1], dtype=torch.int32)
    target_offsets = torch.arange(1 * 5 * 2 * 4).reshape(1, 5, 2, 4)
    dt = M.DecodeTarget(_Core())
    dt._draft_on_target = True
    dt._p, dt._rows = p, rows
    dt._attn = dict(
        num_contexts=0,
        num_ctx_tokens=0,
        sequence_length=lens,
        host_past_key_value_lengths=lens.clone(),
        kv_cache_block_offsets=target_offsets,
        host_kv_cache_pool_pointers=torch.tensor([[1, 2]]),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]]),
        tokens_per_block=32,
        max_seq_len=4096,
    )
    seq_x, offsets_x = M.verify_rows_x(lens, target_offsets[:, :n], p)
    dt._attn_x = dict(dt._attn, sequence_length=seq_x, kv_cache_block_offsets=offsets_x)
    qkv = torch.randn(rows, 12 + 2 * 4)
    shared = _Metadata(_Bound.cm, target_offsets, torch.tensor([[1, 2]]))

    # The drafter's layer in the target's cache: the verify step's launch as the target's layers run it.
    out = dt.draft_attention(qkv, shared)
    assert out.shape == (rows, 12) and len(calls) == 1
    kw = calls[-1]
    assert kw["q_seq_len"] == p and kw["layer_idx"] == 2 and kw["buffers"] == "buffers"
    assert kw["sequence_length"] is lens and kw["sequence_length_x"] is seq_x
    assert (
        kw["kv_cache_block_offsets"] is target_offsets
        and kw["kv_cache_block_offsets_x"] is offsets_x
    )
    assert kw["host_kv_cache_pool_pointers"] is dt._attn["host_kv_cache_pool_pointers"]

    # A separate draft KV cache (swapped into the metadata): its pool offset, page table, pools and page
    # size, the per-row table rebuilt from its rows; the step's lengths and per-row lengths.
    draft_offsets = 1000 + torch.arange(1 * 5 * 2 * 4).reshape(1, 5, 2, 4)
    draft = _Metadata(_Manager(), draft_offsets, torch.tensor([[7, 8]]))
    out = dt.draft_attention(qkv, draft)
    assert out.shape == (rows, 12) and len(calls) == 2
    kw = calls[-1]
    assert kw["layer_idx"] == 0
    assert kw["kv_cache_block_offsets"] is draft_offsets
    torch.testing.assert_close(
        kw["kv_cache_block_offsets_x"], draft_offsets[:, :n].repeat_interleave(p, dim=1)
    )
    torch.testing.assert_close(kw["kv_cache_block_offsets_x"][:, 4], draft_offsets[:, 1])
    assert kw["host_kv_cache_pool_pointers"] is draft.host_kv_cache_pool_pointers
    assert kw["host_kv_cache_pool_mapping"] is draft.host_kv_cache_pool_mapping
    assert kw["sequence_length"] is lens and kw["sequence_length_x"] is seq_x
    assert kw["host_past_key_value_lengths"] is dt._attn["host_past_key_value_lengths"]
    # The step's own arguments stay the target's.
    assert dt._attn["kv_cache_block_offsets"] is target_offsets

    # Declines: the engine's backend runs.
    assert dt.draft_attention(qkv[:-1], draft) is None  # other rows
    assert dt.draft_attention(qkv.t().contiguous().t(), draft) is None  # not contiguous
    assert (
        dt.draft_attention(qkv, _Metadata(_Manager(), draft_offsets, None, num_contexts=1)) is None
    )
    assert dt.draft_attention(qkv, _Metadata(_Manager("bf16"), draft_offsets, None)) is None
    dt._p = 1
    assert dt.draft_attention(qkv, draft) is None  # no verify rows
    dt._p = p
    dt._draft_on_target = False  # TRTLLM_Q27_DRAFT_ATTN=prefill
    assert dt.draft_attention(qkv, draft) is None
    dt._draft_on_target = True
    monkeypatch.setattr(M, "_VERIFY_ATTN", "copies")
    assert dt.draft_attention(qkv, draft) is None
    assert len(calls) == 2
    assert M._DRAFT_ATTN_MODES == ("target", "prefill", "engine")

    # The core sends draft step 0 to the step's target.
    seen = []

    class _Target:
        def __init__(self, name):
            self.name = name

        def draft_attention(self, qkv, md):
            seen.append(self.name)
            return self.name

    core = M.Qwen3827BTp1ModelingV2.__new__(M.Qwen3827BTp1ModelingV2)
    core.__dict__.update(_prefill=_Target("prefill"), _decode=_Target("decode"))
    assert core.draft_attention(qkv, _Metadata(None, None, None, num_contexts=0)) == "decode"
    assert core.draft_attention(qkv, _Metadata(None, None, None, num_contexts=2)) == "prefill"
    core.__dict__.update(_decode=None)
    assert core.draft_attention(qkv, _Metadata(None, None, None)) is None
    assert seen == ["decode", "prefill"]
