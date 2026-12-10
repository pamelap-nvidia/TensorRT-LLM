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
"""Sm120SharedPrefixFmha: shared-prefix generation attention over an FP8 paged KV cache on SM120.

The host tables are checked on their own; the attention (prefix, tail and merge calls) against a
float reference on caches whose unused slots are NaN, eagerly and through CUDA graph replay across
groupings; the planner on fake metadata; and the library inside ``TrtllmAttention`` against the
BF16-cache golden and the regular generation kernel, with rows that map the same prompt pages.
"""

import math
from types import SimpleNamespace

import backend_case
import numpy as np
import pytest
import torch
from backend_case import BackendCase

from tensorrt_llm._torch.attention.backends.fmha import sm120_shared_prefix as lib
from tensorrt_llm._torch.attention.backends.fmha.sampling_shared_prefix import (
    _PADDING_REQUEST_ID_FLOOR,
    _build_grouping,
)
from tensorrt_llm._torch.attention.backends.fmha.sm120_shared_prefix import Sm120SharedPrefixFmha
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._utils import get_sm_version, torch_dtype_to_binding

HEADS, KV_HEADS, HEAD_DIM, PAGE = 32, 2, 128, 32
FP8 = torch.float8_e4m3fn
NAN_BYTE = 0x7F  # E4M3 NaN
# Dequantization scales of Q, K and V.
Q_SCALE, K_SCALE, V_SCALE = 1 / 16, 1 / 16, 1 / 32
# FP8 P @ V against the FP32 reference, relative to the output norm.
MAX_REL_ERR = 6e-2
# Through TrtllmAttention against the BF16-cache golden: FP8 K / V rounding dominates.
MAX_REL_ERR_FP8_KV = 8e-2
# Against the regular generation kernel (XQA) on the same FP8 cache. The SM120 kernel also rounds Q
# (with the KV scale) and P to E4M3, so its error against the golden is above XQA's (1.34x on these
# inputs, the same with and without shared prefixes).
MAX_REL_DIFF_REGULAR = 5e-2
MAX_ERR_RATIO_REGULAR = 1.5
# The shared-prefix split against the same kernel over each row's whole KV (FP32 merge of the
# partial states; P is rounded per chunk).
MAX_REL_DIFF_FLAT = 1e-2

requires_kernel = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 120 or lib._load_kernel() is None,
    reason="needs an SM120 GPU and FlashInfer's SM120 FP8 kernel with split-K/V ranges",
)


def _to_fp8(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x / scale).clamp(-448, 448).to(FP8)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


# --------------------------------------------------------------------------- #
# Host tables
# --------------------------------------------------------------------------- #
def _grouping(pages, kv_lens, *, max_groups=lib.DEFAULT_MAX_GROUPS, min_shared=256, groupable=None):
    pages = np.asarray(pages, dtype=np.int64)
    return _build_grouping(
        1,
        np.arange(pages.shape[0]),
        pages,
        np.asarray(kv_lens, dtype=np.int64),
        PAGE,
        max_sharing_groups=max_groups,
        padded_groups=None,
        q_len=1,
        group_pays=lib._group_filter(min_shared),
        groupable=groupable,
    )


def test_step_tables_cut_groups_into_q_tiles():
    """A group's rows go to prefix requests of one Q tile each, all reading the group's shared run in
    whole K/V tiles; the tails start after it, in batch order."""
    rows_per_request, chunks = 8, 4
    # Rows 1..20 share 42 pages (1344 tokens: 10 whole K/V tiles); rows 0, 21 and 22 share none.
    kv_lens = [2000] * 23
    pages = np.arange(23 * 63).reshape(23, 63) + 1000
    pages[1:21, :42] = np.arange(42)
    grouping = _grouping(pages, kv_lens)
    assert grouping.num_sharing == 1
    num_requests = math.ceil(23 / rows_per_request) + lib.DEFAULT_MAX_GROUPS
    tables = lib.build_step_tables(grouping, PAGE, rows_per_request, num_requests, chunks)

    perm = tables.perm.tolist()
    assert sorted(perm[:20]) == list(range(1, 21)) and sorted(perm[20:]) == [0, 21, 22]
    assert (tables.inv_perm[tables.perm] == np.arange(23)).all()
    assert tables.has_prefix.tolist() == [0] + [1] * 20 + [0, 0]
    assert tables.tail_start.tolist() == [0] + [10] * 20 + [0, 0]
    assert tables.prefix_cu_q.tolist() == [0, 8, 16, 20] + [20] * (num_requests - 3)
    assert tables.prefix_rows[:3].tolist() == [perm[0], perm[8], perm[16]]
    assert tables.prefix_kv.tolist() == [10 * 128] * 3 + [0] * (num_requests - 3)
    ranges = tables.prefix_ranges.reshape(chunks, num_requests, 2)
    for r in range(num_requests):
        bounds = ranges[:, r]
        if r < 3:
            assert bounds[0, 0] == 0 and bounds[-1, 1] == 10
            assert (bounds[1:, 0] == bounds[:-1, 1]).all()
        else:
            assert (bounds == 0).all()
    assert tables.shared_rows == 20 and tables.shared_tokens == 20 * 10 * 128


def test_chunk_counts(monkeypatch):
    # Prefix: 48 rows in Q tiles of 8 rows and 2 packed head groups, 12 CTAs per chunk on 188 SMs.
    assert lib.prefix_chunks(48, HEADS, 16, 188) == 15
    assert lib.prefix_chunks(512, HEADS, 16, 188) == 1
    # Tail: 96 CTAs per chunk at 48 rows; 2 chunks would leave 4 CTAs to a second wave.
    assert lib.tail_chunks(48, HEADS, 16, 188) == 3
    assert lib.tail_chunks(32, HEADS, 16, 188) == 2  # one wave of 128 CTAs
    assert lib.tail_chunks(8, HEADS, 16, 188) == lib.MAX_TAIL_CHUNKS
    monkeypatch.setenv(lib.PREFIX_CHUNKS_ENV, "7")
    monkeypatch.setenv(lib.TAIL_CHUNKS_ENV, "3")
    assert lib.prefix_chunks(48, HEADS, 16, 188) == 7
    assert lib.tail_chunks(48, HEADS, 16, 188) == 3


def test_gqa_pack_size():
    assert lib.gqa_pack_size(32, 2) == 16
    assert lib.gqa_pack_size(32, 8) == 4
    assert lib.gqa_pack_size(40, 8) == 1
    assert lib.gqa_pack_size(256, 1) == 128


# --------------------------------------------------------------------------- #
# Attention
# --------------------------------------------------------------------------- #
def _decode_case(kv_lens, groups, *, seed=0, num_k_pages=None, max_blocks=None):
    """One query per row over an FP8 paged cache laid out as the generation preprocessing returns it.

    K page ``p`` is ``pool[p]`` and its V page ``pool[p + kv_page_offset]``; ``tables`` is the
    preprocessing's [rows, 2, max_blocks] table, -1 past a row's pages. ``groups`` holds (rows,
    shared tokens): those rows map the same pages for the shared tokens' full pages and hold the
    same K / V there, as block reuse of a common prompt leaves them. Even query heads attend sharply
    to a key before the row's split point (its shared run, else half its length), odd heads to one
    after it, so both parts of the merge carry weight. Every slot holding no token is NaN.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = len(kv_lens)
    pages = [math.ceil(n / PAGE) for n in kv_lens]
    shared_pages = [0] * rows
    leader = list(range(rows))
    for members, shared_tokens in groups:
        for r in members:
            shared_pages[r] = shared_tokens // PAGE
            leader[r] = members[0]
            assert kv_lens[r] > shared_pages[r] * PAGE
    num_k_pages = num_k_pages or sum(pages) + 8
    max_blocks = max_blocks or max(pages) + 3
    kv_page_offset = num_k_pages + 5
    pool = torch.full(
        (kv_page_offset + num_k_pages, KV_HEADS, PAGE, HEAD_DIM),
        NAN_BYTE,
        dtype=torch.uint8,
        device="cuda",
    ).view(FP8)
    free = torch.randperm(num_k_pages, generator=gen, device="cuda").tolist()
    tables = torch.full((rows, 2, max_blocks), -1, dtype=torch.int32)
    keys, values = [None] * rows, [None] * rows
    for r in sorted(range(rows), key=lambda r: (leader[r] != r, r)):  # leaders first
        kv_len = kv_lens[r]
        k = torch.randn(kv_len, KV_HEADS, HEAD_DIM, generator=gen, device="cuda")
        v = torch.randn(kv_len, KV_HEADS, HEAD_DIM, generator=gen, device="cuda")
        borrowed = shared_pages[r] if leader[r] != r else 0
        ids = [
            int(tables[leader[r], 0, i]) if i < borrowed else free.pop() for i in range(pages[r])
        ]
        if borrowed:
            k[: borrowed * PAGE] = keys[leader[r]][: borrowed * PAGE]
            v[: borrowed * PAGE] = values[leader[r]][: borrowed * PAGE]
        tables[r, 0, : pages[r]] = torch.tensor(ids, dtype=torch.int32)
        tables[r, 1, : pages[r]] = tables[r, 0, : pages[r]] + kv_page_offset
        k8, v8 = _to_fp8(k, K_SCALE), _to_fp8(v, V_SCALE)
        for i, pid in enumerate(ids[borrowed:], start=borrowed):
            slots = slice(i * PAGE, min((i + 1) * PAGE, kv_len))
            n = slots.stop - slots.start
            pool[pid, :, :n] = k8[slots].transpose(0, 1)
            pool[pid + kv_page_offset, :, :n] = v8[slots].transpose(0, 1)
        keys[r], values[r] = k, v
    kv_head = torch.arange(HEADS, device="cuda") // (HEADS // KV_HEADS)
    queries = []
    for r in range(rows):
        kv_len = kv_lens[r]
        split = shared_pages[r] * PAGE or max(kv_len // 2, 1)
        u = torch.rand(HEADS, generator=gen, device="cuda")
        target = torch.where(
            torch.arange(HEADS, device="cuda") % 2 == 0,
            (u * split).long(),
            split + (u * (kv_len - split)).long(),
        ).clamp(max=kv_len - 1)
        q = 1.5 * keys[r][target, kv_head] + 0.3 * torch.randn(
            HEADS, HEAD_DIM, generator=gen, device="cuda"
        )
        queries.append(q)
    q8 = _to_fp8(torch.stack(queries), Q_SCALE)
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    return SimpleNamespace(
        q8=q8, pool=pool, kv_page_offset=kv_page_offset, tables=tables.cuda(), kv_lens=kv_lens_t
    )


def _reference(case) -> torch.Tensor:
    pool, offset = case.pool, case.kv_page_offset
    out = torch.empty(case.q8.shape[0], HEADS, HEAD_DIM, device="cuda")
    for r, kv_len in enumerate(case.kv_lens.tolist()):
        ids = case.tables[r, 0, : math.ceil(kv_len / PAGE)].long()

        def gather(ids, scale):
            x = pool[ids].float().permute(1, 0, 2, 3).reshape(KV_HEADS, -1, HEAD_DIM)[:, :kv_len]
            return x.repeat_interleave(HEADS // KV_HEADS, 0) * scale

        k, v = gather(ids, K_SCALE), gather(ids + offset, V_SCALE)
        q = case.q8[r].float()[:, None, :] * Q_SCALE  # [heads, 1, head_dim]
        scores = q @ k.transpose(1, 2) / math.sqrt(HEAD_DIM)
        out[r] = (scores.softmax(-1) @ v)[:, 0]
    return out


def _plan(case, *, max_groups=lib.DEFAULT_MAX_GROUPS, min_shared=256, groupable=None, buffers=None):
    rows = case.q8.shape[0]
    kv = case.kv_lens.cpu().numpy().astype(np.int64)
    width = int(((kv - 1) // PAGE).max()) + 1
    pages = case.tables[:, 0, :width].cpu().numpy()
    grouping = _grouping(
        pages, kv, max_groups=max_groups, min_shared=min_shared, groupable=groupable
    )
    if buffers is None:
        buffers = lib.StepBuffers.create(
            rows, (HEADS, KV_HEADS, HEAD_DIM), torch.bfloat16, max_groups, torch.device("cuda")
        )
    tables = lib.build_step_tables(
        grouping, PAGE, buffers.rows_per_request, buffers.num_requests, buffers.prefix_chunks
    )
    buffers.upload(tables)
    return tables, buffers


def _attend(case, buffers, out, first_layer=True):
    rows = case.q8.shape[0]
    usable = case.pool.shape[0] - case.kv_page_offset
    lib.shared_prefix_attention(
        lib._load_kernel(),
        case.q8,
        case.pool.narrow(0, 0, usable),
        case.pool.narrow(0, case.kv_page_offset, usable),
        case.tables.view(rows, -1),
        case.kv_lens,
        out,
        buffers,
        Q_SCALE * K_SCALE / math.sqrt(HEAD_DIM),
        V_SCALE,
        first_layer,
    )
    return out


def _check(case, out):
    got = out.float().view(-1, HEADS, HEAD_DIM)
    assert torch.isfinite(got).all()
    ref = _reference(case)
    rel = _rel(got, ref)
    assert rel < MAX_REL_ERR, rel


def _shuffle(kv_lens, groups, seed):
    """The rows in a random batch order (a group's rows spread over the batch)."""
    pos = np.random.default_rng(seed).permutation(len(kv_lens)).tolist()
    shuffled = [0] * len(kv_lens)
    for i, kv_len in enumerate(kv_lens):
        shuffled[pos[i]] = kv_len
    return shuffled, [([pos[r] for r in rows], tokens) for rows, tokens in groups]


# Two groups (2304 and 3000 shared tokens), a pair below the size gate (1000 shared tokens) and a
# lone row, shuffled; rows end mid-page and on page boundaries.
_TWO_GROUPS = _shuffle(
    [2400, 2305, 2337, 3020, 2500, 3040, 3001, 3100, 3008, 3500, 3333, 3022, 4000, 3031, 1100,
     1024, 3128],
    [(list(range(5)), 2304), (list(range(5, 14)), 3000), ([14, 15], 1000)],
    seed=3,
)  # fmt: skip
ATTENTION_CASES = {
    # One group of 12 rows (two prefix requests), its shared run 4128 tokens: 32 whole K/V tiles
    # in the prefix call, the rest of page 128 in every tail.
    "one_group": (
        [4137 + d for d in (0, 36, 63, 89, 100, 154, 221, 259, 299, 300, 332, 379)],
        [(list(range(12)), 4136)],
        lib.DEFAULT_MAX_GROUPS,
        1,
    ),
    "two_groups": (*_TWO_GROUPS, lib.DEFAULT_MAX_GROUPS, 2),
    # One sharing group allowed: the other group's rows attend through their tails.
    "group_limit": (*_TWO_GROUPS, 1, 1),
    # No row shares a page (a CUDA graph batch planned without groups): tails only.
    "no_sharing": ([50, 129, 2000, 31, 4097, 700], [], lib.DEFAULT_MAX_GROUPS, 0),
}


@requires_kernel
@pytest.mark.parametrize("name", list(ATTENTION_CASES))
def test_attention_matches_reference(name):
    kv_lens, groups, max_groups, num_sharing = ATTENTION_CASES[name]
    case = _decode_case(kv_lens, groups)
    before = case.pool.view(torch.uint8).clone()
    tables, buffers = _plan(case, max_groups=max_groups, min_shared=2048)
    assert tables.num_sharing == num_sharing
    out = torch.empty(len(kv_lens), HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _attend(case, buffers, out)
    torch.cuda.synchronize()
    _check(case, out)

    # Only the tails of the last pages changed, to zero; the tokens and the unused pages did not.
    expected = before.clone()
    for r, kv_len in enumerate(kv_lens):
        if kv_len % PAGE:
            last = int(case.tables[r, 0, kv_len // PAGE])
            expected[last, :, kv_len % PAGE :] = 0
            expected[last + case.kv_page_offset, :, kv_len % PAGE :] = 0
    assert torch.equal(case.pool.view(torch.uint8), expected)


@requires_kernel
def test_padding_rows_stay_out_of_groups():
    """CUDA graph padding rows share pages with the real rows but are attended through their tails."""
    kv_lens = [2600, 2700, 2650, 2611, 2620]
    case = _decode_case(kv_lens, [([0, 1, 2, 3, 4], 2560)])
    groupable = np.array([True, True, True, False, False])
    tables, buffers = _plan(case, min_shared=2048, groupable=groupable)
    assert tables.num_sharing == 1 and tables.shared_rows == 3
    assert tables.has_prefix.tolist() == [1, 1, 1, 0, 0]
    out = torch.empty(len(kv_lens), HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _attend(case, buffers, out)
    torch.cuda.synchronize()
    _check(case, out)


@requires_kernel
def test_later_layers_reuse_the_gathered_prefix_tables():
    """The step's first layer gathers the prefix requests' block tables; its other layers (their
    own K/V pools, the same block table) attend through them."""
    first = _decode_case([2600 + 41 * i for i in range(9)], [(list(range(9)), 2560)], seed=4)
    second = SimpleNamespace(**vars(first))
    second.pool = (-first.pool.float()).to(FP8)  # other values; slots without a token stay NaN
    second.q8 = first.q8.view(torch.uint8).flip(1).view(FP8)  # other queries: heads reversed
    tables, buffers = _plan(first, min_shared=2048)
    assert tables.num_sharing == 1
    out = torch.empty(9, HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _check(first, _attend(first, buffers, out.clone()))
    _check(second, _attend(second, buffers, out.clone(), first_layer=False))


@requires_kernel
def test_graph_replay_follows_new_groupings():
    """A graph captured on one grouping serves the next steps: new tables are uploaded into the
    fixed-address buffers, new lengths and pages are read on the device."""
    rows, num_k_pages, max_blocks = 10, 1400, 140
    shapes = dict(num_k_pages=num_k_pages, max_blocks=max_blocks)
    steps = [
        _decode_case(
            [2100 + 37 * i for i in range(rows)], [(list(range(rows)), 2080)], seed=1, **shapes
        ),
        _decode_case(
            [3000 + 91 * i for i in range(rows)],
            [([1, 3, 5, 7], 2900), ([0, 2, 4], 2600)],
            seed=2,
            **shapes,
        ),
        _decode_case([64 + 300 * i for i in range(rows)], [], seed=3, **shapes),
    ]
    static = steps[0]
    _, buffers = _plan(static, min_shared=2048)
    out = torch.empty(rows, HEADS * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _attend(static, buffers, out)  # warm up: compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _attend(static, buffers, out)
    for step in steps:
        for name in ("q8", "pool", "tables", "kv_lens"):
            getattr(static, name).copy_(getattr(step, name))
        _plan(static, min_shared=2048, buffers=buffers)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check(step, out)


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
class _Manager(SimpleNamespace):  # weak-referenceable, like the real managers
    pass


def _planner_meta(host, request_ids, slot_of, kv_lens, *, caches, num_contexts=0, ctx_tokens=0,
                  is_cuda_graph=False, beam_width=1, attention_layers=(0,), num_layers=1):  # fmt: skip
    """Metadata of a KV cache manager V2 whose attention layers' pool view is [512 pages, 2, 2, 32,
    128] FP8; its other layers (recurrent state of a hybrid model) own no K/V pages."""
    gen_rows = len(request_ids) - num_contexts

    def get_buffers(layer, kv_layout):
        if layer not in attention_layers:
            return None
        return torch.empty((512, 2, KV_HEADS, PAGE, HEAD_DIM), dtype=FP8, device="meta")

    manager = _Manager(
        layer_offsets={layer: layer for layer in range(num_layers)},
        kv_factor=2,
        max_beam_width=1,
        tokens_per_block=PAGE,
        dtype=torch_dtype_to_binding(FP8),
        index_mapper=SimpleNamespace(get_index=lambda rid: slot_of[rid]),
        layer_to_pool_mapping_dict={layer: 0 for layer in range(num_layers)},
        host_kv_cache_block_offsets=host,
        get_buffers=get_buffers,
    )
    return SimpleNamespace(
        fmha_plan_caches=caches,
        kv_cache_manager=manager,
        request_ids=request_ids,
        host_kv_cache_block_offsets=host,
        kv_cache_block_offsets=torch.empty((0,), device="cuda"),
        kv_cache_params=SimpleNamespace(use_cache=True),
        kv_lens_runtime=torch.tensor(kv_lens),
        tokens_per_block=PAGE,
        num_contexts=num_contexts,
        num_generations=gen_rows,
        num_ctx_tokens=ctx_tokens,
        num_tokens=ctx_tokens + gen_rows,
        is_cuda_graph=is_cuda_graph,
        max_num_heads_per_kv=HEADS // KV_HEADS,
        beam_width=beam_width,
        is_cross=False,
        enable_helix=False,
        is_spec_dec_tree=False,
        is_spec_dec_dynamic_tree=False,
    )


def _host_table(slot_pages, num_slots=8, max_blocks=12):
    host = torch.zeros(1, num_slots, 2, max_blocks, dtype=torch.int32)
    for slot, pages in slot_pages.items():
        host[0, slot, 0, : len(pages)] = torch.tensor(pages)
        host[0, slot, 1, : len(pages)] = torch.tensor(pages) + 1000
    return host


@pytest.fixture
def _small_gate(monkeypatch):
    monkeypatch.setenv(lib.MIN_SHARED_ENV, "128")


@requires_kernel
def test_planner_groups_the_generation_rows_of_a_mixed_batch(_small_gate):
    """Generation rows follow the context requests; their block-table rows come from the V2 slots."""
    # Requests 101 and 103 share five pages (160 tokens: one K/V tile in the prefix call).
    host = _host_table({
        6: [90, 91, 92],
        3: [10, 11, 12, 13, 14, 20, 21],
        0: [30, 31, 32, 33, 34, 35, 36],
        1: [10, 11, 12, 13, 14, 40, 41, 42, 43, 44],
        2: [50, 51, 52, 53, 54, 55, 56],
    })  # fmt: skip
    request_ids = [900, 101, 102, 103, 104]
    slot_of = {900: 6, 101: 3, 102: 0, 103: 1, 104: 2}
    caches = {}
    meta = _planner_meta(host, request_ids, slot_of, [80, 200, 210, 300, 199], caches=caches,
                         num_contexts=1, ctx_tokens=80)  # fmt: skip
    lib.plan_step(meta)
    state = caches[lib.PLAN_KEY]
    tables = state.plan.tables
    assert tables.perm.tolist() == [0, 2, 1, 3]
    assert tables.has_prefix.tolist() == [1, 0, 1, 0]
    assert tables.tail_start.tolist() == [1, 0, 1, 0]
    assert tables.prefix_cu_q[:2].tolist() == [0, 2] and tables.prefix_kv[0] == 128
    torch.cuda.synchronize()
    buffers = state.buffers
    assert buffers.perm.tolist() == [0, 2, 1, 3]
    assert buffers.inv_perm.tolist() == [0, 2, 1, 3]
    assert buffers.prefix_rows[0].item() == 0
    assert lib.has_active_plan(meta)


@requires_kernel
def test_planner_reads_the_attention_layers_of_a_hybrid_manager(_small_gate):
    """A hybrid model's manager lists its recurrent-state layers first; they own no K/V pages."""
    shared = [10, 11, 12, 13, 14]
    host = _host_table({0: shared + [20], 1: shared + [21]})
    caches = {}
    meta = _planner_meta(host, [1, 2], {1: 0, 2: 1}, [190] * 2, caches=caches,
                         attention_layers=(3, 7), num_layers=8)  # fmt: skip
    lib.plan_step(meta)
    state = caches[lib.PLAN_KEY]
    assert state.shape == (HEADS, KV_HEADS, HEAD_DIM)
    assert state.plan.tables.num_sharing == 1


@requires_kernel
def test_planner_declines_eager_batches_without_sharing(_small_gate):
    host = _host_table({0: [1, 2, 3, 4, 5], 1: [6, 7, 8, 9, 10], 2: [11, 12, 13, 14, 15]})
    ids, slots = [1, 2, 3], {1: 0, 2: 1, 3: 2}
    caches = {}
    lib.plan_step(_planner_meta(host, ids, slots, [150] * 3, caches=caches))
    assert caches[lib.PLAN_KEY].plan is None
    # A CUDA graph batch is planned without groups: every row attends through its tail.
    caches = {}
    meta = _planner_meta(host, ids, slots, [150] * 3, caches=caches, is_cuda_graph=True)
    lib.plan_step(meta)
    tables = caches[lib.PLAN_KEY].plan.tables
    assert tables.num_sharing == 0 and not tables.has_prefix.any()
    # Metadata captured with the library must not lose its preconditions.
    caches[lib.PLAN_KEY].captured = True
    with pytest.raises(RuntimeError, match="no longer satisfies"):
        lib.plan_step(_planner_meta(host, ids, slots, [150] * 3, caches=caches,
                                    is_cuda_graph=True, beam_width=2))  # fmt: skip


@requires_kernel
def test_planner_keeps_padding_rows_out_of_groups(_small_gate):
    pad = _PADDING_REQUEST_ID_FLOOR
    shared = [10, 11, 12, 13, 14]
    host = _host_table({0: shared + [20], 1: shared + [21], 2: shared + [22], 3: shared + [23]})
    ids = [7, 8, pad + 1, pad + 2]
    slots = {7: 0, 8: 1, pad + 1: 2, pad + 2: 3}
    caches = {}
    lib.plan_step(_planner_meta(host, ids, slots, [190] * 4, caches=caches, is_cuda_graph=True))
    tables = caches[lib.PLAN_KEY].plan.tables
    assert tables.has_prefix.tolist() == [1, 1, 0, 0]


@requires_kernel
def test_planner_follows_a_steady_step(_small_gate):
    """``prepare_steady_gen_step`` advances the KV lengths of the same metadata in place and plans
    again: the grouping follows a row onto its next page without being rebuilt."""
    assert Sm120SharedPrefixFmha.supports_steady_gen_step
    shared = [10, 11, 12, 13, 14]
    host = _host_table({0: shared + [20, 21], 1: shared + [22, 23]})
    caches = {}
    meta = _planner_meta(host, [1, 2], {1: 0, 2: 1}, [192, 200], caches=caches, is_cuda_graph=True)
    lib.plan_step(meta)
    state = caches[lib.PLAN_KEY]
    version = state.tables.version
    assert state.grouping.last_pages.tolist() == [5, 6]
    meta.kv_lens_runtime.add_(1)  # row 0 writes its first token on page 6
    lib.plan_step(meta)
    assert state.plan is not None and state.tables.version == version
    assert state.grouping.last_pages.tolist() == [6, 6]


@requires_kernel
def test_planner_follows_new_requests_in_recycled_slots(_small_gate):
    host = _host_table({0: [10, 11, 12, 13, 14, 20], 1: [10, 11, 12, 13, 14, 21]})
    caches = {}
    lib.plan_step(_planner_meta(host, [1, 2], {1: 0, 2: 1}, [190] * 2, caches=caches))
    state = caches[lib.PLAN_KEY]
    assert state.plan.tables.num_sharing == 1
    version = state.tables.version
    # Same requests, one token later: the grouping and its tables stay.
    lib.plan_step(_planner_meta(host, [1, 2], {1: 0, 2: 1}, [191] * 2, caches=caches))
    assert state.tables.version == version
    # New requests in the same slots with new pages: nothing is shared any more.
    host[0, 1, 0, :6] = torch.tensor([30, 31, 32, 33, 34, 35])
    lib.plan_step(_planner_meta(host, [3, 4], {3: 0, 4: 1}, [190] * 2, caches=caches))
    assert state.plan is None and state.grouping.num_sharing == 0


# --------------------------------------------------------------------------- #
# TrtllmAttention
# --------------------------------------------------------------------------- #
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
        page_size=PAGE,
        kv_layout="HND",
    )


def _serving_metadata(monkeypatch):
    """Metadata as the executor builds it: the model's query heads per KV head (the planner sizes
    its buffers by them), and block reuse with chunked prefill, so the context requests of a mixed
    batch read their cached prefix from the paged cache."""
    init = TrtllmAttentionMetadata.__init__

    def patched(self, *args, **kwargs):
        if kwargs.get("runtime_features") is None:
            kwargs["runtime_features"] = AttentionRuntimeFeatures(
                chunked_prefill=True, cache_reuse=True
            )
        kwargs.setdefault("max_num_heads_per_kv", HEADS // KV_HEADS)
        init(self, *args, **kwargs)

    monkeypatch.setattr(TrtllmAttentionMetadata, "__init__", patched)


def _share_prompt_pages(monkeypatch, inputs, groups):
    """Rows of a group get the same cached K / V for their first shared tokens, and their block
    tables map the same pages there after ``prepare`` (as block reuse of a common prompt leaves
    them); the step is planned again on those tables. Request ids equal batch rows."""
    for rows, shared_tokens in groups:
        for key in ("cached_k", "cached_v"):
            for r in rows[1:]:
                inputs[key][r][:shared_tokens] = inputs[key][rows[0]][:shared_tokens]
    prepare = TrtllmAttentionMetadata.prepare

    def patched(self, *args, **kwargs):
        result = prepare(self, *args, **kwargs)
        manager = self.kv_cache_manager
        host, device = self.host_kv_cache_block_offsets, self.kv_cache_block_offsets
        if manager is None or host is None or device is None:
            return result
        beams = int(manager.max_beam_width)
        for rows, shared_tokens in groups:
            pages = shared_tokens // PAGE
            lead = manager.index_mapper.get_index(rows[0]) * beams
            for r in rows[1:]:
                slot = manager.index_mapper.get_index(r) * beams
                host[:, slot, :, :pages] = host[:, lead, :, :pages]
                device[:, r, :, :pages] = device[:, rows[0], :, :pages]
        lib.plan_step(self)
        return result

    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare", patched)


def _spy_generation_calls(monkeypatch):
    calls = []
    run_generation = Sm120SharedPrefixFmha.run_generation

    def spy(self, params):
        state = params.meta.fmha_plan_caches[lib.PLAN_KEY]
        calls.append((params.batch_size, state.plan.tables.shared_rows))
        return run_generation(self, params)

    monkeypatch.setattr(Sm120SharedPrefixFmha, "run_generation", spy)
    return calls


BACKEND_CASES = {
    # Generation only; request 0 (the attention-DP dummy id) and request 5 share nothing.
    "generation": (
        [1] * 7,
        [700, 650, 1000, 333, 300, 515, 1200],
        0,
        [([1, 2, 6], 640), ([3, 4], 288)],
    ),
    # Two context requests (another library) and four generation rows, three of them sharing.
    "mixed": ([300, 77, 1, 1, 1, 1], [1000, 0, 900, 700, 650, 64], 2, [([2, 3, 4], 640)]),
}


@requires_kernel
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "cuda_graph"])
@pytest.mark.parametrize("name", list(BACKEND_CASES))
def test_trtllm_attention_matches_golden_and_regular_kernel(monkeypatch, _small_gate, name,
                                                            cuda_graph):  # fmt: skip
    seq_lens, num_cached, num_contexts, groups = BACKEND_CASES[name]
    if cuda_graph and num_contexts:
        pytest.skip("CUDA graphs serve generation-only batches")
    _serving_metadata(monkeypatch)
    case = _backend_case(seq_lens, num_cached, num_contexts)
    inputs = backend_case.generate_inputs(case, 0)
    _share_prompt_pages(monkeypatch, inputs, groups)
    golden = backend_case.run_backend(
        case, "VANILLA", inputs, kv_dtype=case.compute_dtype, kv_layout="NHD"
    ).float()
    calls = _spy_generation_calls(monkeypatch)

    def run():
        return backend_case.run_backend(
            case, "TRTLLM", inputs, kv_dtype=FP8, kv_layout="HND", cuda_graph=cuda_graph
        ).float()

    monkeypatch.setenv("TLLM_FMHA_LIBS", f"+{lib.LIB_NAME}")
    out = run()
    num_gen = len(seq_lens) - num_contexts
    shared_rows = sum(len(rows) for rows, _ in groups)
    assert calls and set(calls) == {(num_gen, shared_rows)}
    num_calls = len(calls)
    monkeypatch.delenv("TLLM_FMHA_LIBS")
    ref = run()
    assert len(calls) == num_calls
    assert torch.isfinite(out).all()
    err, ref_err, diff = _rel(out, golden), _rel(ref, golden), _rel(out, ref)
    assert err < MAX_REL_ERR_FP8_KV and err < MAX_ERR_RATIO_REGULAR * ref_err, (err, ref_err)
    assert diff < MAX_REL_DIFF_REGULAR, diff


@requires_kernel
def test_trtllm_attention_shared_prefix_matches_flat_attention(monkeypatch, _small_gate):
    """Through TrtllmAttention, the step with shared prefixes matches the library's own path over
    each row's whole KV (a CUDA graph batch planned without groups) on the same cache contents."""
    _serving_metadata(monkeypatch)
    seq_lens, num_cached, num_contexts, groups = BACKEND_CASES["generation"]
    case = _backend_case(seq_lens, num_cached, num_contexts)
    inputs = backend_case.generate_inputs(case, 0)
    for rows, shared_tokens in groups:
        for key in ("cached_k", "cached_v"):
            for r in rows[1:]:
                inputs[key][r][:shared_tokens] = inputs[key][rows[0]][:shared_tokens]
    calls = _spy_generation_calls(monkeypatch)
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"+{lib.LIB_NAME}")

    def run(cuda_graph):
        return backend_case.run_backend(
            case, "TRTLLM", inputs, kv_dtype=FP8, kv_layout="HND", cuda_graph=cuda_graph
        ).float()

    flat = run(cuda_graph=True)
    assert calls and {shared for _, shared in calls} == {0}
    _share_prompt_pages(monkeypatch, inputs, groups)
    shared = run(cuda_graph=False)
    assert calls[-1][1] == sum(len(rows) for rows, _ in groups)
    assert _rel(shared, flat) < MAX_REL_DIFF_FLAT, _rel(shared, flat)


@requires_kernel
def test_trtllm_attention_declines_eager_batches_without_sharing(monkeypatch, _small_gate):
    _serving_metadata(monkeypatch)
    case = _backend_case([1] * 4, [700, 650, 1000, 333], 0)
    inputs = backend_case.generate_inputs(case, 0)
    calls = _spy_generation_calls(monkeypatch)
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"+{lib.LIB_NAME}")
    golden = backend_case.run_backend(
        case, "VANILLA", inputs, kv_dtype=case.compute_dtype, kv_layout="NHD"
    ).float()
    out = backend_case.run_backend(case, "TRTLLM", inputs, kv_dtype=FP8, kv_layout="HND").float()
    assert not calls
    assert _rel(out, golden) < MAX_REL_ERR_FP8_KV
