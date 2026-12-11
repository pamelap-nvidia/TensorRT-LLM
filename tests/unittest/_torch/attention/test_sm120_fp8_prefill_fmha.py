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
"""Sm120Fp8PrefillFmha: FP8 paged context attention through FlashInfer's SM120 TMA prefill kernel."""

import math
from types import SimpleNamespace

import backend_case
import pytest
import torch
from backend_case import BackendCase, run_case

from tensorrt_llm._torch.attention.backends.fmha import DEFAULT_FMHA_LIBS, sm120_fp8_prefill
from tensorrt_llm._torch.attention.backends.fmha.prims_ts import (
    get_paged_kv_policy_unsupported_reason,
)
from tensorrt_llm._torch.attention.backends.fmha.sm120_fp8_prefill import (
    Sm120Fp8PrefillFmha,
    sm120_fp8_paged_prefill,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.quantization.mode import QuantMode

HEADS, KV_HEADS, HEAD_DIM = 32, 2, 128
# FP8 P @ V against the FP32 reference, relative to the output norm (as in test_fmha_paged_context_fp8).
MAX_REL_ERR = 6e-2
# Through TrtllmAttention against the BF16-cache golden, relative to the output norm: FP8 K / V rounding dominates.
MAX_REL_ERR_FP8_KV = 8e-2
# This library against fmha_v2's paged FP8 context FMHA on the same cache (the two round P to E4M3 differently).
MAX_REL_DIFF_FMHA_V2 = 5e-2
NAN_BYTE = 0x7F  # E4M3 NaN
# Dequantization scales of Q, K and V.
Q_SCALE, K_SCALE, V_SCALE = 1 / 16, 1 / 16, 1 / 32

requires_sm120_prefill = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_sm_version() != 120
    or sm120_fp8_prefill._load_prefill_kernel() is None,
    reason="needs an SM120 GPU and FlashInfer's SM120 FP8 paged prefill kernel",
)


def _to_fp8(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)


def _paged_case(q_lens, kv_lens, page, shared_tokens, seed=0):
    """FP8 K / V in a flat page pool laid out as the context preprocessing returns it.

    K page ``p`` is ``pool[p]`` and its V page ``pool[p + kv_page_offset]``; ``tables`` is the
    preprocessing's [batch, 2, max_blocks] table (row 0 K pages, row 1 V pages). Sequences 0 and
    1 share their first ``shared_tokens`` tokens' pages, a reused prefix. Each query attends
    sharply to one earlier key, so the outputs are V rows rather than a mean near zero. Every slot
    holding no token -- last-page tails, unused pages -- is NaN.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(q_lens)
    pages = [math.ceil(n / page) for n in kv_lens]
    shared_pages = shared_tokens // page
    num_k_pages = sum(pages) + 8
    kv_page_offset = num_k_pages + 5
    pool = torch.full(
        (kv_page_offset + num_k_pages, KV_HEADS, page, HEAD_DIM),
        NAN_BYTE,
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.float8_e4m3fn)
    free = torch.randperm(num_k_pages, generator=gen, device="cuda").tolist()
    max_blocks = max(pages) + 3
    tables = torch.full((batch, 2, max_blocks), -1, dtype=torch.int32)
    keys, values, queries = [], [], []
    for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        k = torch.randn(kv_len, KV_HEADS, HEAD_DIM, generator=gen, device="cuda")
        v = torch.randn(kv_len, KV_HEADS, HEAD_DIM, generator=gen, device="cuda")
        ids = []
        for i in range(pages[b]):
            if b == 1 and i < shared_pages:
                ids.append(int(tables[0, 0, i]))
            else:
                ids.append(free.pop())
        if b == 1 and shared_pages:
            k[: shared_pages * page] = keys[0][: shared_pages * page]
            v[: shared_pages * page] = values[0][: shared_pages * page]
        tables[b, 0, : pages[b]] = torch.tensor(ids, dtype=torch.int32)
        tables[b, 1, : pages[b]] = tables[b, 0, : pages[b]] + kv_page_offset
        k8, v8 = _to_fp8(k, K_SCALE), _to_fp8(v, V_SCALE)
        for i, pid in enumerate(ids):
            rows = slice(i * page, min((i + 1) * page, kv_len))
            n = rows.stop - rows.start
            pool[pid, :, :n] = k8[rows].transpose(0, 1)
            pool[pid + kv_page_offset, :, :n] = v8[rows].transpose(0, 1)
        keys.append(k)
        values.append(v)
        # Query j of the sequence sits at position kv_len - q_len + j: point it at a random visible key.
        pos = torch.arange(kv_len - q_len, kv_len, device="cuda")
        target = (
            torch.rand(q_len, HEADS, generator=gen, device="cuda") * (pos[:, None] + 1)
        ).long()
        kv_head = torch.arange(HEADS, device="cuda") // (HEADS // KV_HEADS)
        q = 1.5 * k[target, kv_head[None, :]] + 0.3 * torch.randn(
            q_len, HEADS, HEAD_DIM, generator=gen, device="cuda"
        )
        queries.append(q)
    q8 = _to_fp8(torch.cat(queries), Q_SCALE)
    return q8, pool, kv_page_offset, tables.cuda()


def _reference(q8, pool, kv_page_offset, tables, q_lens, kv_lens):
    page = pool.shape[2]
    out = torch.empty(q8.shape[0], HEADS, HEAD_DIM, device="cuda")
    q_start = 0
    for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        ids = tables[b, 0, : math.ceil(kv_len / page)].long()

        def gather(ids, scale):
            x = pool[ids].float().permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)[:, :kv_len]
            return x.repeat_interleave(HEADS // KV_HEADS, 0) * scale

        k = gather(ids, K_SCALE)
        v = gather(ids + kv_page_offset, V_SCALE)
        q = q8[q_start : q_start + q_len].float().transpose(0, 1) * Q_SCALE
        scores = q @ k.transpose(1, 2) / math.sqrt(HEAD_DIM)
        pos_q = torch.arange(kv_len - q_len, kv_len, device="cuda")[:, None]
        scores = scores.masked_fill(torch.arange(kv_len, device="cuda")[None, :] > pos_q, -math.inf)
        out[q_start : q_start + q_len] = (scores.softmax(-1) @ v).transpose(0, 1)
        q_start += q_len
    return out


@requires_sm120_prefill
@pytest.mark.parametrize("page", [32, 64])
@pytest.mark.parametrize(
    "q_lens,kv_lens,shared_tokens",
    [
        # Prefix-cached chunks, one query row, a sequence shorter than a page past its prefix.
        ([700, 129, 1, 64], [2748, 2177, 301, 64], 1024),
        # The serving shape at a smaller prefix: two 2k-token chunks over a shared 4k prefix.
        ([2048, 2048], [6157, 6157], 4096),
        # No cache: queries are the whole sequence, ending mid-page.
        ([77], [77], 0),
    ],
)
def test_paged_prefill_matches_reference(page, q_lens, kv_lens, shared_tokens):
    q8, pool, kv_page_offset, tables = _paged_case(q_lens, kv_lens, page, shared_tokens)
    batch = len(q_lens)
    usable = pool.shape[0] - kv_page_offset
    k_cache, v_cache = pool.narrow(0, 0, usable), pool.narrow(0, kv_page_offset, usable)
    before = pool.view(torch.uint8).clone()
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    cu_q = torch.zeros(batch + 1, dtype=torch.int32, device="cuda")
    cu_q[1:] = torch.tensor(q_lens, device="cuda").cumsum(0)
    out = torch.empty(q8.shape[0], HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    sm120_fp8_paged_prefill(
        q8,
        k_cache,
        v_cache,
        out,
        sm120_fp8_prefill._page_table_rows(tables, batch),
        kv_lens_t,
        cu_q,
        max(q_lens),
        Q_SCALE * K_SCALE / math.sqrt(HEAD_DIM),
        V_SCALE,
    )
    torch.cuda.synchronize()
    ref = _reference(q8, pool, kv_page_offset, tables, q_lens, kv_lens)
    got = out.float()
    assert torch.isfinite(got).all()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < MAX_REL_ERR, rel

    # Only the tails of the last pages changed, to zero; the tokens and the unused pages did not.
    after = pool.view(torch.uint8)
    expected = before.clone()
    for b, kv_len in enumerate(kv_lens):
        if kv_len % page:
            last = int(tables[b, 0, kv_len // page])
            expected[last, :, kv_len % page :] = 0
            expected[last + kv_page_offset, :, kv_len % page :] = 0
    assert torch.equal(after, expected)


def _backend_case(seq_lens, num_cached_tokens, num_contexts):
    return BackendCase(
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        seq_lens=seq_lens,
        num_cached_tokens=num_cached_tokens,
        num_contexts=num_contexts,
        dtype="bfloat16",
        kv_dtype="fp8",
        page_size=32,
        kv_layout="HND",
    )


def _paged_context_metadata(monkeypatch):
    """Metadata as the executor builds it with block reuse and chunked prefill.

    Then the native op reads a context request's cached prefix from the paged cache
    (use_paged_context_fmha), as in serving; without these runtime features it attends to the
    new tokens only.
    """
    init = TrtllmAttentionMetadata.__init__

    def patched(self, *args, **kwargs):
        if kwargs.get("runtime_features") is None:
            kwargs["runtime_features"] = AttentionRuntimeFeatures(
                chunked_prefill=True, cache_reuse=True
            )
        init(self, *args, **kwargs)

    monkeypatch.setattr(TrtllmAttentionMetadata, "__init__", patched)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def _spy_context_calls(monkeypatch):
    calls = []
    run_context = Sm120Fp8PrefillFmha.run_context

    def spy(self, params):
        calls.append(params.batch_size)
        return run_context(self, params)

    monkeypatch.setattr(Sm120Fp8PrefillFmha, "run_context", spy)
    return calls


CASES = [
    # Context only: prefix-cached chunks, a one-token chunk, a fresh prompt.
    ([700, 129, 1, 64], [2048, 0, 300, 37], 4),
    # Mixed: two contexts with this library, two generation rows with another library.
    ([300, 77, 1, 1], [1000, 0, 5000, 130], 2),
]


@requires_sm120_prefill
@pytest.mark.parametrize("seq_lens,num_cached_tokens,num_contexts", CASES)
def test_trtllm_attention_matches_golden(monkeypatch, seq_lens, num_cached_tokens, num_contexts):
    _paged_context_metadata(monkeypatch)
    monkeypatch.setattr(backend_case, "BACKENDS_UNDER_TEST", ("TRTLLM",))
    calls = _spy_context_calls(monkeypatch)
    run_case(_backend_case(seq_lens, num_cached_tokens, num_contexts))
    assert calls and set(calls) == {num_contexts}


@requires_sm120_prefill
@pytest.mark.parametrize("seq_lens,num_cached_tokens,num_contexts", CASES)
def test_trtllm_attention_matches_fmha_v2(monkeypatch, seq_lens, num_cached_tokens, num_contexts):
    """As accurate as the native op's paged FP8 context FMHA (fmha_v2 on SM120), and close to it."""
    _paged_context_metadata(monkeypatch)
    case = _backend_case(seq_lens, num_cached_tokens, num_contexts)
    inputs = backend_case.generate_inputs(case, 0)
    golden = backend_case.run_backend(
        case, "VANILLA", inputs, kv_dtype=case.compute_dtype, kv_layout="NHD"
    ).float()
    calls = _spy_context_calls(monkeypatch)

    def run():
        return backend_case.run_backend(
            case, "TRTLLM", inputs, kv_dtype=torch.float8_e4m3fn, kv_layout="HND"
        ).float()

    out = run()
    num_calls = len(calls)
    assert num_calls and set(calls) == {num_contexts}
    monkeypatch.setenv("TLLM_FMHA_LIBS", "-sm120_fp8_prefill")
    ref = run()
    assert len(calls) == num_calls
    assert torch.isfinite(out).all()
    err, ref_err = _rel(out, golden), _rel(ref, golden)
    assert err < MAX_REL_ERR_FP8_KV and err < 1.05 * ref_err, (err, ref_err)
    assert _rel(out, ref) < MAX_REL_DIFF_FMHA_V2, _rel(out, ref)


def _spec_decoding_metadata(monkeypatch):
    """Metadata of a runtime with linear (MTP / Eagle) speculative decoding turned on."""
    init = TrtllmAttentionMetadata.__init__

    def patched(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.is_spec_decoding_enabled = True
        self.use_spec_decoding = True

    monkeypatch.setattr(TrtllmAttentionMetadata, "__init__", patched)


@requires_sm120_prefill
@pytest.mark.parametrize("seq_lens,num_cached_tokens,num_contexts", CASES[:1])
def test_spec_decoding_context_rows_match_golden(
    monkeypatch, seq_lens, num_cached_tokens, num_contexts
):
    """Context rows of a speculative-decoding runtime still run here, with the same result."""
    _paged_context_metadata(monkeypatch)
    _spec_decoding_metadata(monkeypatch)
    monkeypatch.setattr(backend_case, "BACKENDS_UNDER_TEST", ("TRTLLM",))
    calls = _spy_context_calls(monkeypatch)
    run_case(_backend_case(seq_lens, num_cached_tokens, num_contexts))
    assert calls and set(calls) == {num_contexts}


def _policy_metadata(**overrides):
    fields = dict(
        beam_width=1,
        is_spec_dec_tree=False,
        is_spec_dec_dynamic_tree=False,
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_policy_admits_linear_spec_decoding_only_when_allowed():
    attn = SimpleNamespace(
        position_embedding_type=0, quant_mode=int(QuantMode.FP8_KV_CACHE), is_mla_enable=False
    )
    linear = _policy_metadata(is_spec_decoding_enabled=True, use_spec_decoding=True)
    tree = _policy_metadata(
        is_spec_decoding_enabled=True, use_spec_decoding=True, is_spec_dec_tree=True
    )
    dynamic_tree = _policy_metadata(is_spec_decoding_enabled=True, is_spec_dec_dynamic_tree=True)

    def reason(meta, **kw):
        return get_paged_kv_policy_unsupported_reason(attn, meta, allow_fp8_kv_cache=True, **kw)

    assert reason(_policy_metadata()) is None
    assert reason(linear) is not None
    assert reason(linear, allow_spec_decoding=True) is None
    assert reason(tree, allow_spec_decoding=True) is not None
    assert reason(dynamic_tree, allow_spec_decoding=True) is not None
    assert reason(_policy_metadata(beam_width=2), allow_spec_decoding=True) is not None


def test_default_order_precedes_the_native_libraries():
    order = list(DEFAULT_FMHA_LIBS)
    assert order.index("sm120_fp8_prefill") < order.index("xqa")
    assert order.index("sm120_fp8_prefill") < order.index("fmha_v2")
