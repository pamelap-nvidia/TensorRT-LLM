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
"""The single-launch W4A16 route pack against FlashInfer's own route packing."""

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe import b12x_route_pack
from tensorrt_llm._torch.moe.fused_moe.b12x_route_pack import (
    SMALL_ROUTE_PACK_MAX_ROUTES,
    install_flashinfer_w4a16_small_route_pack,
)

if not torch.cuda.is_available():
    pytest.skip("route packing needs a CUDA device", allow_module_level=True)

host = pytest.importorskip("flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_host")
kernel = pytest.importorskip("flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_kernel")
route_pack = pytest.importorskip(
    "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_route_pack"
)

UPSTREAM = route_pack.pack_topk_routes_by_expert


def _shim(upstream=UPSTREAM):
    return b12x_route_pack._make_small_route_pack_shim(
        upstream,
        host.route_pack_numel_capacity,
        host.max_packed_route_slots,
        route_pack._workspace_slice,
    )


def _topk_ids(num_tokens, top_k, num_experts, skewed, seed, dtype=torch.int32):
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, generator=gen)
    if skewed:
        # Most routes on a few experts: segments span several route blocks.
        logits[:, :4] += 6.0
    return logits.topk(top_k, dim=-1).indices.to(dtype).cuda()


def _pack(fn, ids, block_size, num_experts, **buffers):
    offsets = buffers.pop("expert_offsets", None)
    if offsets is None:
        offsets = torch.full((num_experts + 1,), -7, dtype=torch.int32, device=ids.device)
    packed, blocks, count = fn(ids, block_size, num_experts, expert_offsets=offsets, **buffers)
    torch.cuda.synchronize()
    return packed.clone(), blocks.clone(), count.clone(), offsets.clone()


def _assert_same_pack(ids, block_size, num_experts, ref, out):
    ref_packed, ref_blocks, ref_count, ref_offsets = ref
    packed, blocks, count, offsets = out
    num_routes = ids.numel()
    assert int(count) == int(ref_count)
    assert torch.equal(blocks, ref_blocks)
    assert torch.equal(offsets, ref_offsets)
    assert packed.shape == ref_packed.shape
    total = int(count)
    # Sentinels past the used slots, and in the same padding slots inside segments.
    assert bool((packed[total:] == num_routes).all())
    assert torch.equal(packed == num_routes, ref_packed == num_routes)
    # Each segment holds the same routes: compare after sorting within segments.
    owner = blocks.repeat_interleave(block_size)[:total].long()
    assert bool((owner >= 0).all())
    key = owner * (num_routes + 1) + packed[:total].long()
    ref_key = owner * (num_routes + 1) + ref_packed[:total].long()
    assert torch.equal(torch.sort(key).values, torch.sort(ref_key).values)
    # Every packed route sits in its expert's segment, ahead of the segment's padding.
    routes = packed[:total].long()
    live = routes < num_routes
    flat = ids.reshape(-1).long()
    assert torch.equal(flat[routes[live]], owner[live])
    same_owner = owner[1:] == owner[:-1]
    assert not bool((~live[:-1] & live[1:] & same_owner).any())


SHAPES = [1, 2, 3, 5, 8, 16, 33, 48, 64, 100, 128, 200, 256, 341]


@pytest.mark.parametrize("skewed", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("block_size", [8, 16, 32, 48, 64])
@pytest.mark.parametrize("num_tokens", SHAPES)
def test_matches_flashinfer_pack(num_tokens, block_size, skewed):
    num_experts, top_k = 128, 6
    ids = _topk_ids(num_tokens, top_k, num_experts, skewed, seed=num_tokens * 131 + block_size)
    ref = _pack(UPSTREAM, ids, block_size, num_experts)
    out = _pack(_shim(), ids, block_size, num_experts)
    _assert_same_pack(ids, block_size, num_experts, ref, out)


@pytest.mark.parametrize(
    "num_experts,top_k,num_tokens",
    [(64, 8, 48), (256, 8, 200), (160, 6, 77), (32, 4, 7)],
)
def test_matches_flashinfer_pack_other_shapes(num_experts, top_k, num_tokens):
    ids = _topk_ids(num_tokens, top_k, num_experts, False, seed=num_experts + top_k)
    block_size = host.select_route_block_size_m(num_tokens, top_k, num_experts)
    ref = _pack(UPSTREAM, ids, block_size, num_experts)
    out = _pack(_shim(), ids, block_size, num_experts)
    _assert_same_pack(ids, block_size, num_experts, ref, out)


def test_int64_ids_and_dropped_ids():
    num_experts, top_k = 128, 6
    ids = _topk_ids(40, top_k, num_experts, False, seed=3, dtype=torch.int64)
    ids[5, 2] = -1
    ids[9, 0] = num_experts + 3
    ref = _pack(UPSTREAM, ids, 8, num_experts)
    out = _pack(_shim(), ids, 8, num_experts)
    _assert_same_pack(ids, 8, num_experts, ref, out)


def test_buffers_sized_to_the_exact_batch():
    """FlashInfer degrades its capacity for buffers sized to the batch; so does the shim."""
    num_experts, top_k, num_tokens, block_size = 128, 6, 48, 8
    ids = _topk_ids(num_tokens, top_k, num_experts, True, seed=11)
    slots = host.max_packed_route_slots(ids.numel(), block_size, num_experts)
    blocks = (slots + block_size - 1) // block_size

    def buffers():
        return dict(
            packed_route_indices=torch.full((slots,), -5, dtype=torch.int32, device="cuda"),
            block_expert_ids=torch.full((blocks,), -5, dtype=torch.int32, device="cuda"),
            packed_route_count=torch.zeros(1, dtype=torch.int32, device="cuda"),
        )

    ref = _pack(UPSTREAM, ids, block_size, num_experts, **buffers())
    out = _pack(_shim(), ids, block_size, num_experts, **buffers())
    assert out[0].numel() == slots
    _assert_same_pack(ids, block_size, num_experts, ref, out)


def _workspace(num_tokens, top_k, block_size, num_experts):
    """Preallocated buffers, as the fused-MoE wrapper passes them (required under capture)."""
    numel = host.route_pack_numel_capacity(num_tokens * top_k, topk=top_k)
    slots = host.max_packed_route_slots(numel, block_size, num_experts)
    return dict(
        packed_route_indices=torch.empty(slots, dtype=torch.int32, device="cuda"),
        block_expert_ids=torch.empty(
            (slots + block_size - 1) // block_size, dtype=torch.int32, device="cuda"
        ),
        packed_route_count=torch.empty(1, dtype=torch.int32, device="cuda"),
        expert_offsets=torch.empty(num_experts + 1, dtype=torch.int32, device="cuda"),
    )


def test_cuda_graph_replay():
    num_experts, top_k, num_tokens, block_size = 128, 6, 48, 8
    shim = _shim()
    ids = _topk_ids(num_tokens, top_k, num_experts, False, seed=1)
    workspace = _workspace(num_tokens, top_k, block_size, num_experts)
    offsets = workspace["expert_offsets"]
    shim(ids, block_size, num_experts, **workspace)  # compile outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed, blocks, count = shim(ids, block_size, num_experts, **workspace)
    for seed in (2, 3):
        ids.copy_(_topk_ids(num_tokens, top_k, num_experts, seed == 3, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        out = (packed.clone(), blocks.clone(), count.clone(), offsets.clone())
        ref = _pack(UPSTREAM, ids, block_size, num_experts)
        _assert_same_pack(ids, block_size, num_experts, ref, out)


def test_large_batches_and_expert_maps_go_upstream():
    calls = []

    def upstream(*args, **kwargs):
        calls.append(args[0].numel())
        return UPSTREAM(*args, **kwargs)

    shim = _shim(upstream)
    num_experts, top_k = 128, 6
    large = _topk_ids(SMALL_ROUTE_PACK_MAX_ROUTES // top_k + 1, top_k, num_experts, False, seed=5)
    shim(large, 64, num_experts)
    small = _topk_ids(8, top_k, num_experts, False, seed=6)
    expert_map = torch.arange(num_experts, dtype=torch.int32, device="cuda")
    shim(small, 8, num_experts, expert_map=expert_map)
    shim(small, 8, num_experts)
    assert calls == [large.numel(), small.numel()]


def test_install_is_idempotent_and_can_be_disabled(monkeypatch):
    monkeypatch.setattr(kernel, "_pack_topk_routes_by_expert", UPSTREAM)
    monkeypatch.setenv("TRTLLM_B12X_SMALL_ROUTE_PACK", "0")
    assert not install_flashinfer_w4a16_small_route_pack()
    assert kernel._pack_topk_routes_by_expert is UPSTREAM
    monkeypatch.delenv("TRTLLM_B12X_SMALL_ROUTE_PACK")
    assert install_flashinfer_w4a16_small_route_pack()
    shim = kernel._pack_topk_routes_by_expert
    assert shim._trtllm_small_route_pack_shim and shim._trtllm_upstream is UPSTREAM
    assert install_flashinfer_w4a16_small_route_pack()
    assert kernel._pack_topk_routes_by_expert is shim
    # The launcher's public entry point reaches the shim.
    ids = _topk_ids(48, 6, 128, False, seed=9)
    ref = _pack(UPSTREAM, ids, 8, 128)
    out = _pack(kernel.pack_topk_routes_by_expert, ids, 8, 128)
    _assert_same_pack(ids, 8, 128, ref, out)
