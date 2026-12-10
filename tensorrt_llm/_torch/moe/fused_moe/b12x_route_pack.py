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
"""Single-launch route packing for decode-size calls of FlashInfer's SM12x W4A16 fused MoE.

Before its fused FC1 + FC2 kernel, FlashInfer's W4A16 MoE groups the top-k routes by expert, each
group padded to the route block (``pack_topk_routes_by_expert``). Its small-batch path (count,
prefix and block owners in one CTA, then an atomic scatter: two launches) is bounded at 128 route
blocks, which 128 experts exceed above 16 decode tokens: the 8-row blocks of a 48-token batch
give 160. Those calls take three launches instead, the second a loop over all experts per block:
14 us of a decode step's MoE layer on an RTX PRO 6000 at 48 tokens, 23 times per step on
Nemotron-3.5-Lightning.

``small_route_pack`` does the whole pack in one CTA and one launch: a histogram of routes per
expert, the padded prefix, the block owners from a histogram of where the segments end, then,
after a CTA barrier, FlashInfer's atomic scatter. It writes what FlashInfer writes: the
per-expert offsets (left at each expert's segment end by the scatter), the packed route count,
the block owners, and the route indices with the batch size as the sentinel of padding slots.
As in FlashInfer, routes within a segment are in atomic order; the expert kernel treats the
rows of a segment independently.
"""

from __future__ import annotations

import inspect
import os
from typing import Callable, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

# Batches up to this many padded routes (top-k ids) take the single launch; larger ones keep
# FlashInfer's multi-CTA count. 2048 covers 341 tokens at top-6, past the CUDA-graph decode sizes.
SMALL_ROUTE_PACK_MAX_ROUTES = 2048
# The kernel's per-expert vectors live in registers.
SMALL_ROUTE_PACK_MAX_EXPERTS = 256

# Route blocks the kernel's block-owner vector covers.
SMALL_ROUTE_PACK_MAX_BLOCKS = 1024

_BLOCK_FILL = 1024  # slots per step of the sentinel fill
_NUM_WARPS = 8

_UPSTREAM_PARAMS = (
    "topk_ids",
    "block_size",
    "num_experts",
    "expert_map",
    "packed_route_indices",
    "block_expert_ids",
    "packed_route_count",
    "expert_offsets",
)


@triton.jit
def _small_route_pack_kernel(
    topk_ids_ptr,
    packed_route_indices_ptr,
    block_expert_ids_ptr,
    packed_route_count_ptr,
    expert_offsets_ptr,
    num_routes,
    max_packed_routes,
    max_route_blocks,
    ROUTE_BOUND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_FILL: tl.constexpr,
):
    experts = tl.arange(0, BLOCK_E)
    expert_mask = experts < NUM_EXPERTS
    routes = tl.arange(0, ROUTE_BOUND)
    ids = tl.load(topk_ids_ptr + routes, mask=routes < num_routes, other=-1).to(tl.int32)
    valid = (routes < num_routes) & (ids >= 0) & (ids < NUM_EXPERTS)

    # Each expert's segment, its routes padded to whole route blocks.
    counts = tl.histogram(ids, BLOCK_E, mask=valid)
    padded = tl.where(expert_mask, ((counts + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE, 0)
    segment_end = tl.cumsum(padded, axis=0)
    segment_start = segment_end - padded
    total = tl.sum(padded, axis=0)

    # Each expert's next free slot; the scatter's atomics advance it past the expert's routes.
    tl.store(expert_offsets_ptr + experts, segment_start, mask=expert_mask)
    tl.store(expert_offsets_ptr + NUM_EXPERTS, total)
    tl.store(packed_route_count_ptr, total)

    # Padding slots hold the route count, as FlashInfer's pack writes them.
    fill_offsets = tl.arange(0, BLOCK_FILL)
    for start in tl.range(0, max_packed_routes, BLOCK_FILL):
        slots = start + fill_offsets
        tl.store(packed_route_indices_ptr + slots, num_routes, mask=slots < max_packed_routes)

    # Block b belongs to the expert whose segment holds row b * BLOCK_SIZE: that expert's index
    # is the number of experts whose segments end at or before the row. -1 past the last segment.
    end_blocks = segment_end // BLOCK_SIZE
    ends_per_block = tl.histogram(end_blocks, BLOCK_M, mask=expert_mask & (end_blocks < BLOCK_M))
    owner = tl.cumsum(ends_per_block, axis=0)
    blocks = tl.arange(0, BLOCK_M)
    owner = tl.where(blocks * BLOCK_SIZE < total, owner, -1)
    tl.store(block_expert_ids_ptr + blocks, owner, mask=blocks < max_route_blocks)

    # The scatter reads offsets and overwrites sentinels that other threads of this CTA stored.
    tl.debug_barrier()

    slots = tl.atomic_add(expert_offsets_ptr + ids, 1, sem="relaxed", mask=valid)
    tl.store(packed_route_indices_ptr + slots, routes, mask=valid)


def small_route_pack(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    *,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    expert_offsets: torch.Tensor,
    max_packed_routes: int,
    max_route_blocks: int,
) -> None:
    """Pack ``topk_ids`` routes by expert into the given buffers in one launch.

    Args:
        topk_ids: int32 / int64 expert ids of the routes, any shape (read flat, contiguous).
        block_size: Route block (GEMM M-block) each expert's segment is padded to.
        num_experts: Expert count; ids outside [0, num_experts) are dropped.
        packed_route_indices: int32, >= ``max_packed_routes``: route index per packed slot, the
            route count in padding slots.
        block_expert_ids: int32, >= ``max_route_blocks``: owning expert per route block, or -1.
        packed_route_count: int32, >= 1: packed slots in use.
        expert_offsets: int32, >= ``num_experts + 1``: on return, the end of each expert's
            routes in its segment, then the total.
        max_packed_routes: Slots of ``packed_route_indices`` to fill.
        max_route_blocks: Blocks of ``block_expert_ids`` to fill.
    """
    num_routes = int(topk_ids.numel())
    if (
        num_routes > SMALL_ROUTE_PACK_MAX_ROUTES
        or num_experts > SMALL_ROUTE_PACK_MAX_EXPERTS
        or max_route_blocks > SMALL_ROUTE_PACK_MAX_BLOCKS
    ):
        raise ValueError(
            f"small_route_pack takes up to {SMALL_ROUTE_PACK_MAX_ROUTES} routes over "
            f"{SMALL_ROUTE_PACK_MAX_EXPERTS} experts in {SMALL_ROUTE_PACK_MAX_BLOCKS} route "
            f"blocks; got {num_routes} over {num_experts} in {max_route_blocks}."
        )
    if not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous.")
    _small_route_pack_kernel[(1,)](
        topk_ids,
        packed_route_indices,
        block_expert_ids,
        packed_route_count,
        expert_offsets,
        num_routes,
        int(max_packed_routes),
        int(max_route_blocks),
        ROUTE_BOUND=max(triton.next_power_of_2(num_routes), 16),
        BLOCK_SIZE=int(block_size),
        NUM_EXPERTS=int(num_experts),
        BLOCK_E=triton.next_power_of_2(int(num_experts)),
        BLOCK_M=max(triton.next_power_of_2(int(max_route_blocks)), 16),
        BLOCK_FILL=_BLOCK_FILL,
        num_warps=_NUM_WARPS,
    )


def _make_small_route_pack_shim(
    upstream: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    route_pack_numel_capacity: Callable[..., int],
    max_packed_route_slots: Callable[[int, int, int], int],
    workspace_slice: Callable[..., torch.Tensor],
) -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """FlashInfer's ``pack_topk_routes_by_expert`` with decode-size calls on one launch.

    Buffer capacities and workspace slicing are FlashInfer's own, so the launch that consumes
    the pack sees the buffers it would have seen; other calls go to ``upstream``.
    """

    def pack_topk_routes_by_expert(
        topk_ids: torch.Tensor,
        block_size: int,
        num_experts: int,
        *,
        expert_map: Optional[torch.Tensor] = None,
        packed_route_indices: Optional[torch.Tensor] = None,
        block_expert_ids: Optional[torch.Tensor] = None,
        packed_route_count: Optional[torch.Tensor] = None,
        expert_offsets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        numel = int(topk_ids.numel())
        if (
            expert_map is not None
            or numel == 0
            or numel > SMALL_ROUTE_PACK_MAX_ROUTES
            or int(num_experts) > SMALL_ROUTE_PACK_MAX_EXPERTS
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or not topk_ids.is_cuda
            or not topk_ids.is_contiguous()
        ):
            return upstream(
                topk_ids,
                block_size,
                num_experts,
                expert_map=expert_map,
                packed_route_indices=packed_route_indices,
                block_expert_ids=block_expert_ids,
                packed_route_count=packed_route_count,
                expert_offsets=expert_offsets,
            )
        block_size = int(block_size)
        num_experts = int(num_experts)
        # FlashInfer's capacity rule, degraded the same way for buffers sized to the exact batch.
        topk = int(topk_ids.shape[-1]) if topk_ids.ndim >= 2 else 1
        numel_capacity = route_pack_numel_capacity(numel, topk=topk)
        packed_capacity = max_packed_route_slots(numel_capacity, block_size, num_experts)
        blocks_capacity = (packed_capacity + block_size - 1) // block_size
        if (
            packed_route_indices is not None and int(packed_route_indices.numel()) < packed_capacity
        ) or (block_expert_ids is not None and int(block_expert_ids.numel()) < blocks_capacity):
            packed_capacity = max_packed_route_slots(numel, block_size, num_experts)
            blocks_capacity = (packed_capacity + block_size - 1) // block_size
        max_packed_routes = max(packed_capacity, 1)
        max_route_blocks = max(blocks_capacity, 1)
        if max_route_blocks > SMALL_ROUTE_PACK_MAX_BLOCKS:
            return upstream(
                topk_ids,
                block_size,
                num_experts,
                packed_route_indices=packed_route_indices,
                block_expert_ids=block_expert_ids,
                packed_route_count=packed_route_count,
                expert_offsets=expert_offsets,
            )
        device = topk_ids.device
        packed_route_indices = workspace_slice(
            packed_route_indices,
            name="packed_route_indices",
            elements=max_packed_routes,
            dtype=torch.int32,
            device=device,
        )
        block_expert_ids = workspace_slice(
            block_expert_ids,
            name="block_expert_ids",
            elements=max_route_blocks,
            dtype=torch.int32,
            device=device,
        )
        packed_route_count = workspace_slice(
            packed_route_count,
            name="packed_route_count",
            elements=1,
            dtype=torch.int32,
            device=device,
        )
        expert_offsets = workspace_slice(
            expert_offsets,
            name="expert_offsets",
            elements=num_experts + 1,
            dtype=torch.int32,
            device=device,
        )
        small_route_pack(
            topk_ids,
            block_size,
            num_experts,
            packed_route_indices=packed_route_indices,
            block_expert_ids=block_expert_ids,
            packed_route_count=packed_route_count,
            expert_offsets=expert_offsets,
            max_packed_routes=max_packed_routes,
            max_route_blocks=max_route_blocks,
        )
        return packed_route_indices, block_expert_ids, packed_route_count

    pack_topk_routes_by_expert._trtllm_small_route_pack_shim = True
    pack_topk_routes_by_expert._trtllm_upstream = upstream
    return pack_topk_routes_by_expert


def install_flashinfer_w4a16_small_route_pack() -> bool:
    """Route decode-size W4A16 route packing of FlashInfer's SM12x fused MoE through
    ``small_route_pack``. Idempotent. Returns True when the shim is active; False when
    ``TRTLLM_B12X_SMALL_ROUTE_PACK=0``, flashinfer is absent, or its route packing is not the
    one this shim wraps.
    """
    if os.environ.get("TRTLLM_B12X_SMALL_ROUTE_PACK", "1") == "0":
        return False
    try:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_w4a16_host as host
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_w4a16_kernel as kernel
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_w4a16_route_pack as route_pack
    except ImportError:
        return False
    upstream = getattr(kernel, "_pack_topk_routes_by_expert", None)
    if upstream is None:
        return False
    if getattr(upstream, "_trtllm_small_route_pack_shim", False):
        return True
    if upstream is not getattr(route_pack, "pack_topk_routes_by_expert", None):
        return False
    if tuple(inspect.signature(upstream).parameters) != _UPSTREAM_PARAMS:
        return False
    numel_capacity = getattr(host, "route_pack_numel_capacity", None)
    max_slots = getattr(host, "max_packed_route_slots", None)
    workspace_slice = getattr(route_pack, "_workspace_slice", None)
    if numel_capacity is None or max_slots is None or workspace_slice is None:
        return False
    kernel._pack_topk_routes_by_expert = _make_small_route_pack_shim(
        upstream, numel_capacity, max_slots, workspace_slice
    )
    logger.info_once(
        "flashinfer W4A16 fused MoE: packing routes of calls with up to "
        f"{SMALL_ROUTE_PACK_MAX_ROUTES} routes in one launch.",
        key="flashinfer_w4a16_small_route_pack",
    )
    return True


__all__ = ["install_flashinfer_w4a16_small_route_pack", "small_route_pack"]
