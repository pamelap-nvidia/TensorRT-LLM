# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the MTP verify step's attention (`attention_sm120_verify`,
`csrc/xqaSpecDecSm120.cu`).

The op appends each verify row's K/V as the decode path does, then attends a request's `p`
draft-chain rows together with the XQA kernel built with SPEC_DEC. Over a synthetic
single-layer fp8 page pool (shuffled K and V pages), each case checks:

* the pool: every row's K/V is at its position, and no other page byte changed;
* the output against the decode path over the n * p single-token sequences
  (`attention_sm120`, what the target ran before), and against a float32 reference
  computed from the pool's contents (causal over the chain);
* a CUDA graph captured at one set of lengths and replayed at longer ones (the engine's
  decode graphs), against the reference at the replayed lengths;
* a mixed step (contexts, then verify chains) as the prefill target runs it: the context
  FMHA over the contexts' slices of the step's arrays, then the SPEC_DEC launch over the
  chains' slices, against the context FMHA over every chain as a short chunked context (the
  path it replaces): the same K/V bytes (the context append also zero-fills the V rows past a
  chain's end in its last page; the verify append leaves them, as in a decode step), and
  outputs at least as close to the reference.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the target's attention kernels are built for SM120",
)

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.attention.attention_sm120 import (  # noqa: E402,E501
    AttentionSm120Buffers,
    attention_sm120,
    attention_sm120_verify,
    verify_rows_x,
)

H_Q, H_KV, D, TPB = 24, 4, 256, 32
Q_W = H_Q * D
QKV_W = (H_Q + 2 * H_KV) * D


class _Pool:
    """One attention layer's fp8 pages ([page][4 heads][32 tokens][256], K and V pages from
    the same pool) and page tables for requests of up to `max_len` tokens."""

    def __init__(self, n: int, max_len: int, gen: torch.Generator) -> None:
        self.max_blocks = (max_len + TPB - 1) // TPB
        pages = 2 * n * self.max_blocks + 3
        vals = torch.randn(pages, H_KV, TPB, D, generator=gen) * 0.75
        self.pages = vals.to(torch.float8_e4m3fn).cuda()
        perm = torch.randperm(pages, generator=gen)[: 2 * n * self.max_blocks]
        self.table = perm.view(1, n, 2, self.max_blocks).to(torch.int32).cuda()
        self.pointers = torch.tensor([[self.pages.data_ptr(), 0]], dtype=torch.int64)
        self.mapping = torch.tensor([[0, 0]], dtype=torch.int32)

    def kv(self, r: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Request r's first `length` K and V as float32 [length, 4, 256]."""
        nb = (length + TPB - 1) // TPB
        out = []
        for kv in (0, 1):
            pages = self.pages[self.table[0, r, kv, :nb].long()].float()  # [nb, 4, 32, 256]
            out.append(pages.permute(0, 2, 1, 3).reshape(nb * TPB, H_KV, D)[:length])
        return out[0], out[1]


def _reference(
    pool: _Pool, qkv: torch.Tensor, lens: list[int], p: int, first: int = 0
) -> torch.Tensor:
    """float32 attention of each verify row over its request's keys 0 .. L - p + t (request r
    is the pool's request first + r)."""
    out = torch.empty(len(lens) * p, H_Q, D, dtype=torch.float32, device="cuda")
    scale = D**-0.5
    for r, length in enumerate(lens):
        k, v = pool.kv(first + r, length)
        k = k.repeat_interleave(H_Q // H_KV, dim=1)  # [L, 24, 256]
        v = v.repeat_interleave(H_Q // H_KV, dim=1)
        for t in range(p):
            row = r * p + t
            q = qkv[row, :Q_W].float().view(H_Q, D)
            keys = length - p + t + 1
            s = torch.einsum("hd,lhd->hl", q, k[:keys]) * scale
            out[row] = torch.einsum("hl,lhd->hd", s.softmax(-1), v[:keys])
    return out.view(-1, Q_W)


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = (out.float() - ref).abs()
    return (d.max() / ref.abs().max()).item(), (d.norm() / ref.norm()).item()


class _Case:
    def __init__(self, lens: list[int], p: int, seed: int, max_len: int | None = None) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.p, self.n = p, len(lens)
        self.pool = _Pool(self.n, max_len or max(lens), gen)
        self.qkv = (torch.randn(self.n * p, QKV_W, generator=gen) * 0.75).to(torch.bfloat16).cuda()
        self.buffers = AttentionSm120Buffers(
            max_tokens=256, max_seqs=self.n * p, device=torch.device("cuda"), spec_width=p
        )
        self.scale = torch.ones(1, dtype=torch.float32, device="cuda")
        self.seq = torch.zeros(self.n, dtype=torch.int32, device="cuda")
        self.seq_x = torch.zeros(self.n * p, dtype=torch.int32, device="cuda")
        self.host = torch.zeros(self.n, dtype=torch.int32)
        self.host_x = torch.zeros(self.n * p, dtype=torch.int32)
        self.table_x = self.pool.table.repeat_interleave(p, dim=1).contiguous()
        self.set_lens(lens)

    def set_lens(self, lens: list[int]) -> None:
        self.lens = lens
        p = self.p
        x = [length - p + 1 + t for length in lens for t in range(p)]
        self.seq.copy_(torch.tensor(lens, dtype=torch.int32))
        self.seq_x.copy_(torch.tensor(x, dtype=torch.int32))
        self.host.copy_(torch.tensor(lens, dtype=torch.int32))
        self.host_x.copy_(torch.tensor(x, dtype=torch.int32))

    def common(self) -> dict:
        return dict(
            host_kv_cache_pool_pointers=self.pool.pointers,
            host_kv_cache_pool_mapping=self.pool.mapping,
            layer_idx=0,
            tokens_per_block=TPB,
            max_seq_len=self.pool.max_blocks * TPB,
            kv_scale_orig_quant=self.scale,
            kv_scale_quant_orig=self.scale,
            buffers=self.buffers,
            q_scaling=1.0,
        )

    def verify(self, out: torch.Tensor) -> None:
        attention_sm120_verify(
            self.qkv,
            out,
            q_seq_len=self.p,
            sequence_length_x=self.seq_x,
            kv_cache_block_offsets_x=self.table_x,
            sequence_length=self.seq,
            host_past_key_value_lengths=self.host,
            kv_cache_block_offsets=self.pool.table,
            **self.common(),
        )

    def copies(self, out: torch.Tensor) -> None:
        rows = self.n * self.p
        attention_sm120(
            self.qkv,
            out,
            num_contexts=0,
            num_ctx_tokens=0,
            sequence_length=self.seq_x,
            host_past_key_value_lengths=self.host_x,
            context_lengths=torch.ones(rows, dtype=torch.int32, device="cuda"),
            host_context_lengths=torch.ones(rows, dtype=torch.int32),
            kv_cache_block_offsets=self.table_x,
            skip_leading_q_tiles=False,
            shared_prefix_min_batch=0,
            **self.common(),
        )

    def check_appended(self, before: torch.Tensor) -> None:
        """Each row's K/V landed at its position and nothing else changed."""
        expect = before.clone()
        p = self.p
        for r, length in enumerate(self.lens):
            for t in range(p):
                pos = length - p + t
                row = self.qkv[r * p + t].view(H_Q + 2 * H_KV, D)
                for kv in (0, 1):
                    page = self.pool.table[0, r, kv, pos // TPB].long()
                    vals = row[H_Q + kv * H_KV : H_Q + (kv + 1) * H_KV]
                    expect[page, :, pos % TPB] = (
                        vals.float().to(torch.float8_e4m3fn).view(torch.uint8)
                    )
        assert torch.equal(self.pool.pages.view(torch.uint8), expect)


#: (lengths, p): the decode graph's verify widths (MTP-1..4), short chains, page-boundary
#: lengths, long histories split over one CTA wave (up to 5 requests) or 4 waves (from 6, the
#: default split), and 47 requests (one CTA per request and KV head in each wave).
CASES = [
    ([37], 4),
    ([4, 33, 64, 65], 4),
    ([300, 2047], 4),
    ([5000, 33, 1000, 64000], 4),
    ([257 * k + 3 for k in range(1, 9)], 4),
    ([129, 4000, 777], 2),
    ([96, 6000], 3),
    ([200, 3001], 5),
    (
        [int(x) for x in torch.randint(8, 3000, (16,), generator=torch.Generator().manual_seed(3))],
        4,
    ),
    (
        [int(x) for x in torch.randint(8, 1500, (47,), generator=torch.Generator().manual_seed(4))],
        4,
    ),
]


@pytest.mark.parametrize(
    "lens,p", CASES, ids=[f"n{len(c[0])}_p{c[1]}_max{max(c[0])}" for c in CASES]
)
def test_verify_matches_copies_and_reference(lens, p) -> None:
    case = _Case(lens, p, seed=sum(lens) + p)
    before = case.pool.pages.view(torch.uint8).clone()
    out = torch.empty(case.n * p, Q_W, dtype=torch.bfloat16, device="cuda")
    case.verify(out)
    torch.cuda.synchronize()
    case.check_appended(before)
    ref = _reference(case.pool, case.qkv, lens, p)
    mx, rms = _rel_err(out, ref)
    assert mx < 2e-2 and rms < 6e-3, (mx, rms)

    out_copies = torch.empty_like(out)
    case.copies(out_copies)  # re-appends the same K/V, then the decode kernel over n * p rows
    torch.cuda.synchronize()
    mx_c, rms_c = _rel_err(out_copies, ref)
    # the spec-dec kernel is at least as close to the reference as the path it replaces
    assert rms < max(1.25 * rms_c, 2e-3), (rms, rms_c)
    d = _rel_err(out, out_copies.float())
    assert d[0] < 2e-2 and d[1] < 6e-3, d


def test_verify_cuda_graph_replays_at_new_lengths() -> None:
    p = 4
    short = [40, 100, 70]
    long = [3000, 129, 20000]
    case = _Case(short, p, seed=11, max_len=max(long))
    out = torch.empty(case.n * p, Q_W, dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        case.verify(out)  # warm up (kernel attributes, once-only setup) outside the capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            case.verify(out)
    case.set_lens(long)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    ref = _reference(case.pool, case.qkv, long, p)
    mx, rms = _rel_err(out, ref)
    assert mx < 2e-2 and rms < 6e-3, (mx, rms)


def test_fake_registered() -> None:
    from tensorrt_llm._torch.modeling_v2._native import namespace_of
    from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1 import (
        fake_ops,
    )

    ns = namespace_of(fake_ops.__name__)
    op = getattr(getattr(torch.ops, ns), "attention_sm120_verify")
    assert op.default._schema.arguments[2].name == "q_seq_len"


def _context_reference(
    pool: _Pool, qkv: torch.Tensor, r: int, cached: int, new: int
) -> torch.Tensor:
    """float32 causal attention of a context's `new` rows (positions cached ..) over the pool's
    request r."""
    k, v = pool.kv(r, cached + new)
    k = k.repeat_interleave(H_Q // H_KV, dim=1)
    v = v.repeat_interleave(H_Q // H_KV, dim=1)
    q = qkv[:, :Q_W].float().view(new, H_Q, D)
    out = torch.empty(new, H_Q, D, dtype=torch.float32, device="cuda")
    keys = torch.arange(cached + new, device="cuda")
    for j0 in range(0, new, 256):
        j1 = min(new, j0 + 256)
        s = torch.einsum("jhd,lhd->hjl", q[j0:j1], k) * D**-0.5
        rows = cached + torch.arange(j0, j1, device="cuda")
        s.masked_fill_((keys[None, :] > rows[:, None])[None], float("-inf"))
        out[j0:j1] = torch.einsum("hjl,lhd->jhd", s.softmax(-1), v)
    return out.view(new, Q_W)


class _MixedCase:
    """A mixed step as the engine hands it to the prefill target: contexts `(cached, new)`
    first, then requests decoding chains of `p` rows (`lens` are their KV lengths after the
    step), in one page pool and one set of per-sequence arrays."""

    def __init__(self, ctxs: list[tuple[int, int]], lens: list[int], p: int, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.ctxs, self.lens, self.p = ctxs, lens, p
        self.nc, self.nd = len(ctxs), len(lens)
        totals = [cached + new for cached, new in ctxs] + list(lens)
        self.pool = _Pool(self.nc + self.nd, max(totals), gen)
        self.ctx_tokens = sum(new for _, new in ctxs)
        rows = self.ctx_tokens + self.nd * p
        self.qkv = (torch.randn(rows, QKV_W, generator=gen) * 0.75).to(torch.bfloat16).cuda()
        self.buffers = AttentionSm120Buffers(
            max_tokens=rows,
            max_seqs=max(self.nc + self.nd, self.nd * p),
            device=torch.device("cuda"),
            spec_width=p,
        )
        self.scale = torch.ones(1, dtype=torch.float32, device="cuda")
        self.seq = torch.tensor(totals, dtype=torch.int32, device="cuda")
        self.host = torch.tensor(totals, dtype=torch.int32)
        # A generation request's prompt length is its prompt's, which no kernel reads.
        prompt = [new for _, new in ctxs] + [length // 2 for length in lens]
        self.ctx_len = torch.tensor(prompt, dtype=torch.int32, device="cuda")
        self.host_ctx_len = torch.tensor(prompt, dtype=torch.int32)

    def common(self) -> dict:
        return dict(
            host_kv_cache_pool_pointers=self.pool.pointers,
            host_kv_cache_pool_mapping=self.pool.mapping,
            layer_idx=0,
            tokens_per_block=TPB,
            max_seq_len=self.pool.max_blocks * TPB,
            kv_scale_orig_quant=self.scale,
            kv_scale_quant_orig=self.scale,
            buffers=self.buffers,
            q_scaling=1.0,
        )

    def chunked(self, out: torch.Tensor) -> None:
        """The replaced path: every chain a p-row chunked context beside the contexts."""
        p, nc, nd = self.p, self.nc, self.nd
        chain = torch.full((nd,), p, dtype=torch.int32)
        attention_sm120(
            self.qkv,
            out,
            num_contexts=nc + nd,
            num_ctx_tokens=self.qkv.shape[0],
            sequence_length=self.seq,
            host_past_key_value_lengths=self.host,
            context_lengths=torch.cat([self.ctx_len[:nc], chain.cuda()]),
            host_context_lengths=torch.cat([self.host_ctx_len[:nc], chain]),
            kv_cache_block_offsets=self.pool.table,
            skip_leading_q_tiles=False,
            shared_prefix_min_batch=8,
            **self.common(),
        )

    def split(self, out: torch.Tensor) -> None:
        """PrefillTarget._attention_core on a mixed step: the contexts' slices of the arrays,
        then the chains' slices (views at an offset, as `prepare` takes them)."""
        c = self.ctx_tokens
        ctx, gen = slice(0, self.nc), slice(self.nc, self.nc + self.nd)
        attention_sm120(
            self.qkv[:c],
            out[:c],
            num_contexts=self.nc,
            num_ctx_tokens=c,
            sequence_length=self.seq[ctx],
            host_past_key_value_lengths=self.host[ctx],
            context_lengths=self.ctx_len[ctx],
            host_context_lengths=self.host_ctx_len[ctx],
            kv_cache_block_offsets=self.pool.table[:, ctx],
            skip_leading_q_tiles=False,
            shared_prefix_min_batch=8,
            **self.common(),
        )
        seq_x, table_x = verify_rows_x(self.seq[gen], self.pool.table[:, gen], self.p)
        attention_sm120_verify(
            self.qkv[c:],
            out[c:],
            q_seq_len=self.p,
            sequence_length_x=seq_x,
            kv_cache_block_offsets_x=table_x,
            sequence_length=self.seq[gen],
            host_past_key_value_lengths=self.host[gen],
            kv_cache_block_offsets=self.pool.table[:, gen],
            **self.common(),
        )

    def reference(self) -> torch.Tensor:
        parts, row = [], 0
        for r, (cached, new) in enumerate(self.ctxs):
            parts.append(_context_reference(self.pool, self.qkv[row : row + new], r, cached, new))
            row += new
        parts.append(_reference(self.pool, self.qkv[row:], self.lens, self.p, first=self.nc))
        return torch.cat(parts)


#: (contexts as (cached, new rows), the decoding requests' KV lengths after the step, p): a
#: fresh context, the prompt-end snapshot's 2-row tail, two contexts (one under 64 rows), a
#: 1K chunk beside 8 decoders, and a short resume beside two decoders at 30K.
MIXED = [
    ([(0, 300)], [37, 4100], 4),
    ([(4094, 2)], [5000, 33, 1000], 4),
    ([(1000, 77), (0, 130)], [129, 20000], 4),
    ([(8192, 1024)], [257 * k + 3 for k in range(1, 9)], 4),
    ([(30000, 21)], [30007, 29000], 4),
    ([(100, 50)], [96, 6000], 3),
]


@pytest.mark.parametrize(
    "ctxs,lens,p",
    MIXED,
    ids=[f"c{len(c[0])}x{max(n for _, n in c[0])}_d{len(c[1])}_p{c[2]}" for c in MIXED],
)
def test_mixed_step_split_matches_chunked_contexts(ctxs, lens, p) -> None:
    case = _MixedCase(ctxs, lens, p, seed=sum(lens) + p)
    pages = case.pool.pages
    before = pages.clone()
    out_chunked = torch.empty(case.qkv.shape[0], Q_W, dtype=torch.bfloat16, device="cuda")
    case.chunked(out_chunked)
    torch.cuda.synchronize()
    appended = pages.clone()
    pages.copy_(before)
    out = torch.empty_like(out_chunked)
    case.split(out)
    torch.cuda.synchronize()
    # The same K/V bytes at the same positions. Past a chain's end its last page differs only
    # in the V rows the context append zero-fills; the split leaves them as they were.
    tail = torch.zeros(pages.shape, dtype=torch.bool, device="cuda")
    for r, length in enumerate(lens, start=case.nc):
        if length % TPB:
            tail[int(case.pool.table[0, r, 1, length // TPB]), :, length % TPB :] = True
    now, chunked, old = (x.view(torch.uint8) for x in (pages, appended, before))
    assert torch.equal(now[~tail], chunked[~tail])
    assert torch.equal(now[tail], old[tail])
    assert not chunked[tail].any()
    ref = case.reference()
    c = case.ctx_tokens
    # Contexts: the context FMHA either way (FP8 Q and P), the TMA kernel once no p-row chain
    # sits beside them. Chains: the SPEC_DEC launch against the 4-row contexts it replaces.
    mx, rms = _rel_err(out[:c], ref[:c])
    mx_c, rms_c = _rel_err(out_chunked[:c], ref[:c])
    print(f"contexts: split {mx:.2e} / {rms:.2e}, chunked {mx_c:.2e} / {rms_c:.2e}")
    assert mx < 6e-2 and rms < 4e-2 and rms < 1.1 * rms_c + 1e-3, (mx, rms, mx_c, rms_c)
    mx, rms = _rel_err(out[c:], ref[c:])
    mx_c, rms_c = _rel_err(out_chunked[c:], ref[c:])
    print(f"chains: split {mx:.2e} / {rms:.2e}, chunked {mx_c:.2e} / {rms_c:.2e}")
    assert mx < 2e-2 and rms < 6e-3 and rms < max(1.25 * rms_c, 2e-3), (mx, rms, mx_c, rms_c)
