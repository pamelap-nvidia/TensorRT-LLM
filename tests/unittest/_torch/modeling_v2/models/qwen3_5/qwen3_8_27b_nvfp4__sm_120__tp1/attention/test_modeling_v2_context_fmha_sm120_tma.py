# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the target's TMA prompt attention (csrc/fmha/contextFmhaSm120Tma.cu).

The kernel is driven through the test-only op ``context_fmha_sm120_tma_test``: FP8 Q ``[T, 24, 256]``,
FP8 paged KV (4 heads, 32 tokens per page, pages in a shuffled order), causal attention over a cached
prefix (query ``i`` of a sequence with KV length ``L`` and ``Lq`` new tokens sees keys
``[0, L - Lq + i]``), BF16 output.

Reference: fp32 softmax attention from the dequantized FP8 inputs. The kernel quantizes the
probabilities to e4m3 before the second GEMM (as the fmha_v2-derived kernel does), so the check is the
relative RMS over the whole output (< 0.03; measured 0.009 to 0.017, the fmha_v2-derived kernel's own
error on the same inputs is 0.012 to 0.017; a wrong mask, page, head, piece or scale is off by order 1)
and no more than 1.5x the fmha_v2-derived kernel's error plus 2e-3. Every row is written (the op presets
NaN). The cases cover single and batched sequences, 1- and 2-token chunks, chunks that are not a
multiple of the 128-row q-tile, and (on a 188-SM part) single long-prefix sequences whose last partial
wave runs as KV pieces plus the merge kernel. Each piece rounds P to e4m3 against its own running max,
so a split item is not bit-equal to the unsplit one: the two differ about as much as either differs
from the reference. Only the last partial wave splits there, so the whole outputs agree within 5e-3.

``last_only`` (the attention op's ``skip_leading_q_tiles`` on this kernel, for callers that read only
each sequence's last row): one work item per (sequence, head), the sequence's own last q-tile, split
along KV over one wave when the items fill less than one. Only those rows may be written. Unsplit, they
are the full run's rows bit for bit; split, they are as close to the reference (computed for those rows
alone) as the unsplit run.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5 import qwen3_8_27b_nvfp4__sm_120__tp1 as target
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the qwen3_5 family library is built for sm_120f only"
)

DEV = "cuda"
H, HKV, D = 24, 4, 256
TPB = 32
BM = 128  # the kernel's q-tile
DEFAULT_BMM1 = 1.0 / 16.0  # 1 / sqrt(256)


@pytest.fixture(autouse=True)
def _fp32_matmul():
    """The reference needs true fp32 GEMMs (no TF32)."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = prev


class _Case:
    def __init__(self, q_lens, prefixes, seed):
        self.q_lens = list(q_lens)
        self.kv_lens = [p + q for p, q in zip(prefixes, q_lens)]
        self.b = len(q_lens)
        self.s = max(q_lens)
        g = torch.Generator(device=DEV).manual_seed(seed)
        g_cpu = torch.Generator().manual_seed(seed)
        t = sum(q_lens)
        self.q = (torch.randn(t, H, D, generator=g, device=DEV) * 1.5).to(torch.float8_e4m3fn)
        self.k, self.v = [], []
        pages = [(L + TPB - 1) // TPB for L in self.kv_lens]
        num_blocks = 2 * sum(pages) + 3
        order = torch.randperm(num_blocks, generator=g_cpu)
        self.pool = torch.zeros(num_blocks, HKV, TPB, D, dtype=torch.uint8, device=DEV)
        self.block_offsets = torch.zeros(self.b, 2, max(pages), dtype=torch.int32)
        nxt = 0
        for i, L in enumerate(self.kv_lens):
            k = (torch.randn(L, HKV, D, generator=g, device=DEV) * 1.5).to(torch.float8_e4m3fn)
            v = torch.randn(L, HKV, D, generator=g, device=DEV).to(torch.float8_e4m3fn)
            self.k.append(k)
            self.v.append(v)
            for kv, x in enumerate((k, v)):
                ids = order[nxt : nxt + pages[i]]
                nxt += pages[i]
                self.block_offsets[i, kv, : pages[i]] = ids.to(torch.int32)
                # The unused tail of the last page is zero, as the KV append leaves it.
                padded = torch.zeros(pages[i] * TPB, HKV, D, dtype=torch.uint8, device=DEV)
                padded[:L] = x.view(torch.uint8)
                self.pool[ids.to(DEV)] = padded.view(pages[i], TPB, HKV, D).permute(0, 2, 1, 3)
        self.block_offsets = self.block_offsets.to(DEV)
        cq, ck = [0], [0]
        for lq, L in zip(self.q_lens, self.kv_lens):
            cq.append(cq[-1] + lq)
            ck.append(ck[-1] + L)
        self.cu_q = torch.tensor(cq, dtype=torch.int32, device=DEV)
        self.cu_kv = torch.tensor(ck, dtype=torch.int32, device=DEV)

    def tma(self, split=True, bmm1=DEFAULT_BMM1, bmm2=1.0, last_only=False):
        out = target.native_ops.context_fmha_sm120_tma_test(
            self.q.view(torch.uint8),
            self.pool,
            self.block_offsets,
            self.cu_q,
            self.cu_kv,
            self.s,
            bmm1,
            bmm2,
            split,
            last_only,
        )
        torch.cuda.synchronize()
        assert out.shape == (sum(self.q_lens), H, D) and out.dtype == torch.bfloat16
        return out

    def v2(self, bmm1=DEFAULT_BMM1, bmm2=1.0):
        out = target.native_ops.context_fmha_sm120_test(
            self.q.view(torch.uint8),
            self.pool,
            self.block_offsets,
            self.cu_q,
            self.cu_kv,
            self.s,
            bmm1,
            bmm2,
            True,
            False,
        )
        torch.cuda.synchronize()
        return out

    def reference(self, bmm1=DEFAULT_BMM1, bmm2=1.0, last_tile_only=False):
        """fp32 attention; with ``last_tile_only`` only each sequence's last q-tile (the other
        rows NaN)."""
        out = torch.full((sum(self.q_lens), H, D), float("nan"), dtype=torch.float32, device=DEV)
        q32 = self.q.float()
        row0 = 0
        for i, (lq, L) in enumerate(zip(self.q_lens, self.kv_lens)):
            k32, v32 = self.k[i].float(), self.v[i].float()
            first = BM * ((lq - 1) // BM) if last_tile_only else 0
            pos = (L - lq) + torch.arange(first, lq, device=DEV)
            masked = torch.arange(L, device=DEV)[None, :] > pos[:, None]
            for h in range(H):
                s = q32[row0 + first : row0 + lq, h] @ k32[:, h // (H // HKV)].T
                s.masked_fill_(masked, float("-inf"))
                out[row0 + first : row0 + lq, h] = (
                    torch.softmax(s * bmm1, dim=-1) @ v32[:, h // (H // HKV)] * bmm2
                )
            row0 += lq
        return out

    def last_tile_rows(self):
        """Rows of each sequence's last q-tile."""
        keep = torch.zeros(sum(self.q_lens), dtype=torch.bool, device=DEV)
        row0 = 0
        for lq in self.q_lens:
            keep[row0 + BM * ((lq - 1) // BM) : row0 + lq] = True
            row0 += lq
        return keep


def _rel_rms(a, b):
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


CASES = [
    # (q lengths, cached prefixes)
    ([128], [0]),
    ([200], [0]),
    ([1000], [37]),
    ([64], [5000]),
    ([1], [70000]),
    ([2], [12345]),
    ([300], [65536]),
    ([2048], [4096]),
    ([3000], [0]),
    ([4100], [8000]),
    ([700, 129, 1500], [9000, 0, 333]),
    ([2, 1, 64], [40000, 33, 4096]),
    # One long-prefix sequence, last wave partial: the KV pieces + merge (on 188 SMs).
    ([1000], [20000]),
    ([1024], [65536]),
    ([2048], [30000]),
    ([3200], [40000]),
]


@pytest.mark.parametrize("q_lens,prefixes", CASES)
def test_tma_matches_reference(q_lens, prefixes):
    c = _Case(q_lens, prefixes, seed=sum(q_lens) + sum(prefixes))
    ref = c.reference()
    out = c.tma()
    assert not torch.isnan(out.float()).any(), "rows left unwritten or NaN"
    assert not torch.isinf(out.float()).any()
    err = _rel_rms(out, ref)
    err_v2 = _rel_rms(c.v2(), ref)
    assert err < 0.03, f"relative RMS {err:.4f}"
    assert err < 1.5 * err_v2 + 2e-3, f"relative RMS {err:.4f} vs the fmha_v2 kernel's {err_v2:.4f}"


@pytest.mark.parametrize(
    "q_lens,prefixes", [([1024], [65536]), ([2048], [30000]), ([1000], [20000])]
)
def test_tma_split_matches_unsplit(q_lens, prefixes):
    c = _Case(q_lens, prefixes, seed=7)
    split = c.tma(split=True)
    whole = c.tma(split=False)
    # A split item rounds P against its pieces' own running maxima, so it differs from the unsplit
    # one about as much as either does from the reference; only the last partial wave's 4-8 of 192-384
    # items split here, which keeps the whole outputs within 5e-3.
    assert _rel_rms(split, whole) < 5e-3


def test_tma_scales():
    c = _Case([700], [3000], seed=3)
    ref = c.reference(bmm1=0.05, bmm2=0.5)
    out = c.tma(bmm1=0.05, bmm2=0.5)
    assert _rel_rms(out, ref) < 0.03


def test_tma_deterministic():
    c = _Case([1500, 300], [7000, 100], seed=11)
    a = c.tma()
    b = c.tma()
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


LAST_ONLY_CASES = [
    # (q lengths, cached prefixes)
    # An AgentX-sized chunk (8,128 rows: a last q-tile of 64) at prefix 0 and over long prefixes:
    # 24 items, 7 KV pieces each on 188 SMs.
    ([8128], [0]),
    ([8128], [65536]),
    ([8128], [100000]),
    ([128], [3000]),
    ([1], [70000]),
    # A KV too short for 2 pieces of 4 tiles: the items run whole.
    ([200], [100]),
    ([300], [0]),
    # 2 and 3 sequences (48 and 72 items: 3 and 2 pieces), lengths around the q-tile.
    ([8128, 64], [20000, 50000]),
    ([700, 129, 1500], [9000, 0, 333]),
    ([2, 1, 64], [40000, 33, 4096]),
    # 8 sequences: 192 items, more than one wave: no split.
    ([1000] * 8, [5000, 0, 100, 7000, 33, 64, 4096, 1]),
]


@pytest.mark.parametrize("q_lens,prefixes", LAST_ONLY_CASES)
def test_tma_last_q_tile_only(q_lens, prefixes):
    c = _Case(q_lens, prefixes, seed=sum(q_lens) + sum(prefixes) + 1)
    keep = c.last_tile_rows()
    out = c.tma(last_only=True)
    whole = c.tma(split=False, last_only=True)
    for o in (out, whole):
        assert torch.isnan(o[~keep].float()).all(), "a row before a sequence's last q-tile written"
        assert not torch.isnan(o[keep].float()).any(), "a last q-tile row left unwritten or NaN"
        assert not torch.isinf(o[keep].float()).any()
    # Unsplit, each item is the full run's CTA for that q-tile: the same arithmetic, bit for bit.
    full = c.tma(split=False)
    assert torch.equal(whole[keep].view(torch.int16), full[keep].view(torch.int16))
    # Split along KV, each piece rounds P to e4m3 against its own running max: not bit-equal to the
    # unsplit run (about as far from it as either is from the reference), but as close to the reference.
    ref = c.reference(last_tile_only=True)
    err = _rel_rms(out[keep], ref[keep])
    err_whole = _rel_rms(whole[keep], ref[keep])
    assert err < 0.03, f"relative RMS {err:.4f} (unsplit {err_whole:.4f})"
    assert err < 1.5 * err_whole + 2e-3, f"relative RMS {err:.4f} vs unsplit {err_whole:.4f}"
    # Every sequence's last row, the one the callers read.
    last = torch.tensor(q_lens, device=DEV).cumsum(0) - 1
    err_last = _rel_rms(out[last], ref[last])
    assert err_last < 0.03, f"last rows: relative RMS {err_last:.4f}"


def test_tma_last_q_tile_only_deterministic():
    c = _Case([8128], [30000], seed=13)
    a = c.tma(last_only=True)
    b = c.tma(last_only=True)
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
