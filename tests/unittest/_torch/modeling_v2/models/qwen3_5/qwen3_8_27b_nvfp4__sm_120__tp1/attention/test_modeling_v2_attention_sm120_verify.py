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
  decode graphs), against the reference at the replayed lengths.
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


def _reference(pool: _Pool, qkv: torch.Tensor, lens: list[int], p: int) -> torch.Tensor:
    """float32 attention of each verify row over its request's keys 0 .. L - p + t."""
    out = torch.empty(len(lens) * p, H_Q, D, dtype=torch.float32, device="cuda")
    scale = D**-0.5
    for r, length in enumerate(lens):
        k, v = pool.kv(r, length)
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
#: lengths, one-wave splits of long histories, and the largest batch of one CTA wave (47).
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
