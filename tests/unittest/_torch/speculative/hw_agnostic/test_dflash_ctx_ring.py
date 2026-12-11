# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The windowed ring layout of DFlash's private VANILLA context arena.

A drafter whose every layer attends a finite left window keeps a ring of
``dflash_ctx_ring_pages_per_slot`` pages per slot instead of ``max_seq_len``
positions. These tests replay a request's stores (prefill chunks, verified
rows with masked tails, block appends) through the ring helpers and check that
every read view returns exactly the window (CPU); check the drafter-side and
config-time eligibility (CPU); and run flash-attn 2 on the ring against the
dense arena and an fp32 oracle (CUDA with flash-attn).
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.modeling_dflash import dflash_apply_attention_sinks
from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM, MLADSparkForCausalLM
from tensorrt_llm._torch.speculative.dflash import (
    compute_dflash_ctx_buffer_bytes,
    validate_dflash_ctx_buffer_budget,
)
from tensorrt_llm._torch.speculative.dflash_ctx_ring import (
    DFLASH_CTX_RING_PAGE_SIZE,
    dflash_ctx_ring_block_index,
    dflash_ctx_ring_index,
    dflash_ctx_ring_pages_per_slot,
    dflash_ctx_ring_read_view,
    dflash_ctx_ring_store_start,
    dflash_ctx_ring_window_from_config,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

PAGE = DFLASH_CTX_RING_PAGE_SIZE
# Marks a block column in the simulated ring, to tell it from a context row.
BLOCK = 10**9
MASKED = -2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "window_left,block_size,max_draft_len,expected",
    [(1023, 4, 3, 6), (1023, 8, 7, 6), (1023, 1, 0, 5), (255, 8, 7, 3), (0, 1, 0, 1)],
)
def test_ring_pages_hold_the_window_and_the_step(window_left, block_size, max_draft_len, expected):
    pages = dflash_ctx_ring_pages_per_slot(window_left, block_size, max_draft_len)
    assert pages == expected
    # The read view reaches the block's end from the page below the window.
    assert (window_left + PAGE - 1 + block_size - 1) // PAGE <= pages - 1
    # A step's writes never land on a position it reads.
    assert pages * PAGE > window_left + max(max_draft_len, block_size - 1)


@pytest.mark.cpu_only
def test_ring_pages_reject_a_missing_window():
    with pytest.raises(ValueError, match="window_left >= 0"):
        dflash_ctx_ring_pages_per_slot(-1, 8, 7)


def _store(ring, slot, positions, values, pages):
    page_ids, offsets = dflash_ctx_ring_index(slot, positions, PAGE, pages)
    cells = set(zip(page_ids.tolist(), offsets.tolist()))
    assert len(cells) == positions.numel(), "one scatter wrote a ring cell twice"
    ring[page_ids, offsets] = values


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "window_left,block_size,max_draft_len", [(1023, 4, 3), (1023, 8, 7), (63, 8, 7), (0, 1, 0)]
)
def test_ring_reads_back_the_window_after_every_step(window_left, block_size, max_draft_len):
    """Replay the worker's stores for three interleaved requests and read every step's view.

    Prefill chunks store their tail (``dflash_ctx_ring_store_start``); each
    generation step writes ``K + 1`` verified rows, the ones past the accepted
    count masked but written, then appends the block through the read view's
    block table, as ``dflash_forward`` does. The view must hold the window's
    context rows and the block, in order.
    """
    pages = dflash_ctx_ring_pages_per_slot(window_left, block_size, max_draft_len)
    num_slots = 4
    ring = torch.full((num_slots * pages, PAGE), -1, dtype=torch.long)
    gen = torch.Generator().manual_seed(0)
    block_offsets = torch.arange(block_size, dtype=torch.int32)
    requests = {0: [700, 3000, 5, 1], 2: [1], 3: [PAGE * pages, PAGE - 1]}
    ctx_len = {}
    for slot, chunks in requests.items():
        cur = 0
        for chunk in chunks:
            end = cur + chunk
            start = dflash_ctx_ring_store_start(cur, end, PAGE, pages)
            positions = torch.arange(start, end)
            _store(ring, slot, positions, positions, pages)
            cur = end
        ctx_len[slot] = cur
    for _ in range(500):
        for slot in requests:
            c0 = ctx_len[slot]
            accepted = int(torch.randint(1, max_draft_len + 2, (1,), generator=gen))
            rows = torch.arange(c0, c0 + max_draft_len + 1)
            values = torch.where(rows < c0 + accepted, rows, torch.full_like(rows, MASKED))
            _store(ring, slot, rows, values, pages)
            c1 = ctx_len[slot] = c0 + accepted

            table, rebased = dflash_ctx_ring_read_view(
                torch.tensor([slot]), torch.tensor([c1]), window_left, PAGE, pages
            )
            assert table.dtype == torch.int32 and table.shape == (1, pages)
            base = c1 - int(rebased[0])
            first_key = max(0, c1 - window_left)
            assert base % PAGE == 0 and first_key - PAGE < base <= first_key
            page_ids, offsets = dflash_ctx_ring_block_index(
                table, rebased.to(torch.int32), block_offsets, PAGE
            )
            ring[page_ids, offsets] = BLOCK + torch.arange(c1, c1 + block_size)

            seq_len = int(rebased[0]) + block_size
            assert seq_len <= pages * PAGE
            view = ring[table[0].long()].reshape(-1)
            expected = torch.cat(
                [torch.arange(first_key, c1), BLOCK + torch.arange(c1, c1 + block_size)]
            )
            assert torch.equal(view[first_key - base : seq_len], expected)


def _wrapper(cls, config, layer_windows, num_layers=2):
    wrapper = cls.__new__(cls)
    torch.nn.Module.__init__(wrapper)
    wrapper.config = config
    wrapper._is_dflash2 = False
    wrapper._uses_lilicorr = False
    wrapper._sliding_layers_causal = False
    wrapper.dflash_attention_backend = "VANILLA"
    wrapper._layer_windows = list(layer_windows)
    wrapper.model = SimpleNamespace(layers=[None] * num_layers)
    return wrapper


def _lightning_like_config(layer_types=("sliding_attention", "sliding_attention"), window=1024):
    return SimpleNamespace(
        num_hidden_layers=len(layer_types),
        layer_types=list(layer_types),
        sliding_window=window,
        dflash_config={"causal": True, "use_swa": True, "swa_window_size": window},
    )


@pytest.mark.cpu_only
def test_the_base_block_decode_keeps_a_ring_of_its_widest_window():
    wrapper = _wrapper(GQADSparkForCausalLM, _lightning_like_config(), [(1023, 1023), (63, 63)])
    assert wrapper.ctx_ring_window_left() == 1023
    wrapper.dflash_attention_backend = "TRTLLM"
    assert wrapper.ctx_ring_window_left() is None


@pytest.mark.cpu_only
def test_an_unwindowed_layer_keeps_the_dense_arena():
    config = _lightning_like_config(layer_types=("sliding_attention", "full_attention"))
    wrapper = _wrapper(GQADSparkForCausalLM, config, [(1023, 1023), (-1, -1)])
    assert wrapper.ctx_ring_window_left() is None


@pytest.mark.cpu_only
def test_a_drafter_with_its_own_block_decode_keeps_the_dense_arena():
    wrapper = _wrapper(MLADSparkForCausalLM, _lightning_like_config(), [(1023, 1023)] * 2)
    assert wrapper.ctx_ring_window_left() is None


def _lightning_draft_config(**dflash_config):
    return {
        "num_hidden_layers": 6,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "hidden_size": 2688,
        "layer_types": ["sliding_attention"] * 6,
        "sliding_window": 1024,
        "max_position_embeddings": 1048576,
        "dflash_config": {
            "causal": True,
            "use_swa": True,
            "swa_window_size": 1024,
            **dflash_config,
        },
    }


@pytest.mark.cpu_only
def test_ring_window_from_config():
    assert dflash_ctx_ring_window_from_config(_lightning_draft_config()) == 1023
    assert dflash_ctx_ring_window_from_config(_lightning_draft_config(use_swa=False)) is None
    mixed = _lightning_draft_config()
    mixed["layer_types"] = ["sliding_attention"] * 5 + ["full_attention"]
    assert dflash_ctx_ring_window_from_config(mixed) is None
    assert dflash_ctx_ring_window_from_config(None) is None


@pytest.mark.cpu_only
def test_budget_check_sizes_a_windowed_drafter_by_its_ring():
    gib = 1 << 30
    kwargs = dict(
        max_batch_size=256,
        max_num_tokens=8192,
        max_seq_len=40960,
        max_draft_len=3,
        attention_backend="VANILLA",
        draft_config=_lightning_draft_config(),
        memory_budget_bytes=4 * gib,
    )
    ring_bytes = compute_dflash_ctx_buffer_bytes(256, 6 * PAGE, 0, 6, 2, 128)
    assert ring_bytes < 4 * gib < compute_dflash_ctx_buffer_bytes(256, 40960, 4, 6, 2, 128)
    validate_dflash_ctx_buffer_budget(**kwargs)
    with pytest.raises(ValueError, match=r"ring_pages x page_size .*= 2 x 257 x 6 x 6 x 256 x 2"):
        validate_dflash_ctx_buffer_budget(**{**kwargs, "memory_budget_bytes": gib})
    dense = _lightning_draft_config(use_swa=False)
    with pytest.raises(ValueError, match=r"\(max_ctx \+ block_size\).*\(40960 \+ 4\)"):
        validate_dflash_ctx_buffer_budget(**{**kwargs, "draft_config": dense})


def _flash_attn_with_kvcache():
    try:
        from flash_attn import flash_attn_with_kvcache
    except ImportError:
        pytest.skip("flash-attn is not installed")
    return flash_attn_with_kvcache


def _windowed_oracle(query, k_dense, v_dense, slots, ctx_lens, window_left, sinks):
    """fp32 block attention: query j at position C + j sees keys in [C + j - window_left, C + j], plus a sink."""
    batch, blk, num_heads, head_dim = query.shape
    group = num_heads // k_dense.shape[-2]
    out = torch.empty(batch, blk, num_heads, head_dim, dtype=torch.float32, device=query.device)
    for b in range(batch):
        for j in range(blk):
            pos = ctx_lens[b] + j
            lo = max(0, pos - window_left)
            keys = k_dense[slots[b], lo : pos + 1].float().repeat_interleave(group, dim=1)
            values = v_dense[slots[b], lo : pos + 1].float().repeat_interleave(group, dim=1)
            logits = torch.einsum("hd,khd->hk", query[b, j].float(), keys) / math.sqrt(head_dim)
            if sinks is not None:
                logits = torch.cat([logits, sinks.view(-1, 1)], dim=1)
            probs = torch.softmax(logits, dim=1)[:, : pos + 1 - lo]
            out[b, j] = torch.einsum("hk,khd->hd", probs, values)
    return out


@requires_cuda
@pytest.mark.parametrize("with_sinks", [True, False])
def test_ring_read_matches_the_dense_arena(with_sinks):
    """flash-attn 2 on the ring (paged through the read view) against the dense, slot-indexed arena.

    Context lengths straddle the window and page boundaries and reach 34k;
    both caches are one layer of a multi-layer arena, so the page stride is not
    the page size, as in the worker. Ring cells nobody stored hold noise.
    """
    flash_attn_with_kvcache = _flash_attn_with_kvcache()
    torch.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16
    num_heads, num_kv_heads, head_dim, blk, max_draft_len = 32, 2, 128, 8, 7
    window_left, layers, layer = 1023, 3, 1
    pages = dflash_ctx_ring_pages_per_slot(window_left, blk, max_draft_len)
    ctx_lens = [5, 700, 1023, 1024, 1279, 1500, 34077]
    slots = [2, 0, 3, 6, 1, 4, 5]
    num_slots = len(slots)
    capacity = max(ctx_lens) + blk
    shape = (num_slots, layers, capacity, num_kv_heads, head_dim)
    k_dense = torch.randn(shape, device=device, dtype=dtype)
    v_dense = torch.randn(shape, device=device, dtype=dtype)
    ring_shape = (num_slots * pages, layers, PAGE, num_kv_heads, head_dim)
    k_ring = torch.randn(ring_shape, device=device, dtype=dtype) * 50
    v_ring = torch.randn(ring_shape, device=device, dtype=dtype) * 50
    for slot, ctx_len in zip(slots, ctx_lens):
        end = ctx_len + blk
        start = dflash_ctx_ring_store_start(0, end, PAGE, pages)
        positions = torch.arange(start, end, device=device)
        page_ids, offsets = dflash_ctx_ring_index(slot, positions, PAGE, pages)
        k_ring[page_ids, :, offsets] = k_dense[slot, :, start:end].transpose(0, 1)
        v_ring[page_ids, :, offsets] = v_dense[slot, :, start:end].transpose(0, 1)

    query = (torch.randn(num_slots, blk, num_heads, head_dim, device=device) * 3).to(dtype)
    sinks = (torch.randn(num_heads, device=device) * 2 + 9).float() if with_sinks else None
    slots_t = torch.tensor(slots, device=device)
    ctx_t = torch.tensor(ctx_lens, device=device)
    table, rebased = dflash_ctx_ring_read_view(slots_t, ctx_t, window_left, PAGE, pages)
    common = dict(
        causal=True, window_size=(window_left, window_left), return_softmax_lse=with_sinks
    )
    ring_out = flash_attn_with_kvcache(
        q=query,
        k_cache=k_ring[:, layer],
        v_cache=v_ring[:, layer],
        cache_seqlens=(rebased + blk).to(torch.int32),
        block_table=table,
        **common,
    )
    dense_out = flash_attn_with_kvcache(
        q=query,
        k_cache=k_dense[:, layer],
        v_cache=v_dense[:, layer],
        cache_seqlens=(ctx_t + blk).to(torch.int32),
        cache_batch_idx=slots_t.to(torch.int32),
        **common,
    )
    if with_sinks:
        ring_out = dflash_apply_attention_sinks(*ring_out, sinks)
        dense_out = dflash_apply_attention_sinks(*dense_out, sinks)
    torch.testing.assert_close(ring_out.float(), dense_out.float(), atol=1e-2, rtol=1e-2)
    expected = _windowed_oracle(
        query, k_dense[:, layer], v_dense[:, layer], slots, ctx_lens, window_left, sinks
    )
    torch.testing.assert_close(ring_out.float(), expected, atol=2e-2, rtol=2e-2)
