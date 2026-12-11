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
"""Windowed ring layout for DFlash's private VANILLA context arena.

The dense private arena keeps every slot ``max_seq_len + block`` positions
long, although a drafter whose every layer attends a finite left window ``W``
reads at most the last ``W + 1`` context positions per query. For a 6-layer
drafter with 2 KV heads served at 34k positions that is ~225 MB per slot, which
caps ``max_batch_size`` long before the target's KV pool does.

The ring keeps ``pages_per_slot`` pages of ``page_size`` positions per slot.
Position ``p`` of slot ``s`` (numbered from the slot's start, as ``_ctx_len``
counts them) lives on page ``s * pages_per_slot + (p // page_size) %
pages_per_slot`` at offset ``p % page_size``. Positions, RoPE and ``_ctx_len``
stay absolute; only the storage wraps. flash-attn 2 reads the ring as a paged
cache: a request's block-table row starts at the page that holds the first key
its block can attend, and its ``cache_seqlens`` count from that page.

``dflash_ctx_ring_pages_per_slot`` sizes the ring so that, for a step whose
block starts at ``c`` (the context length after the step's accepted rows):

* the read view, pages ``b .. b + pages_per_slot - 1`` with ``b = max(0, c - W)
  // page_size``, reaches the block's last position ``c + block_size - 1``; and
* no write of the step -- the ``K + 1`` verified rows at ``c0 .. c0 + K``
  (``c0 >= c - K - 1``, masked rows included) and the block at ``c .. c +
  block_size - 1`` -- lands on the storage of a position the step still reads:
  ``pages_per_slot * page_size > W + max(K, block_size - 1)``.

A prefill chunk stores at most its last ``pages_per_slot * page_size``
positions (``dflash_ctx_ring_store_start``): earlier ones would be overwritten
by the chunk's own tail and are older than any window.
"""

from typing import Optional, Tuple, Union

import torch

# flash-attn 2 pages its KV cache only in multiples of 256 positions
# ("Paged KV cache block size must be divisible by 256").
DFLASH_CTX_RING_PAGE_SIZE = 256


def dflash_ctx_ring_pages_per_slot(
    window_left: int,
    block_size: int,
    max_draft_len: int,
    page_size: int = DFLASH_CTX_RING_PAGE_SIZE,
) -> int:
    """Pages per slot that serve a ``window_left`` window for ``block_size`` blocks.

    ``max_draft_len`` (K) bounds the verified rows a step writes past its
    starting context length. See the module docstring for the two conditions.
    """
    if window_left < 0 or block_size < 1 or max_draft_len < 0 or page_size < 1:
        raise ValueError(
            f"DFlash ctx ring needs window_left >= 0, block_size >= 1, max_draft_len >= 0 and "
            f"page_size >= 1; got {window_left}, {block_size}, {max_draft_len}, {page_size}."
        )
    # The read view starts up to page_size - 1 positions below the window and
    # ends at the block's last position.
    read_pages = (window_left + page_size + block_size - 2) // page_size + 1
    # A step writes up to max(K, block_size - 1) positions past the block start
    # and reads back to window_left before it.
    span = window_left + max(max_draft_len, block_size - 1) + 1
    clobber_pages = -(-span // page_size)
    return max(read_pages, clobber_pages)


def dflash_ctx_ring_index(
    slots: Union[int, torch.Tensor],
    positions: torch.Tensor,
    page_size: int,
    pages_per_slot: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ring page and in-page offset of ``positions`` of ``slots`` (broadcast together)."""
    pages = slots * pages_per_slot + torch.remainder(
        torch.div(positions, page_size, rounding_mode="floor"), pages_per_slot
    )
    return pages, torch.remainder(positions, page_size)


def dflash_ctx_ring_store_start(cur: int, end: int, page_size: int, pages_per_slot: int) -> int:
    """First position of a context chunk ``[cur, end)`` the ring stores.

    Storing more than ``pages_per_slot * page_size`` positions in one scatter
    would write some pages twice; everything below the chunk's last ring-full is
    outside every later window anyway.
    """
    return max(cur, end - page_size * pages_per_slot)


def dflash_ctx_ring_read_view(
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    window_left: int,
    page_size: int,
    pages_per_slot: int,
    page_cols: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block-table rows and rebased context lengths that read the ring with flash-attn 2.

    Row ``i`` maps pages ``b_i .. b_i + pages_per_slot - 1`` of slot
    ``slots[i]``, where ``b_i`` is the page of position ``max(0, ctx_len[i] -
    window_left)``, the first key the block's first query attends. The
    returned lengths count from position ``b_i * page_size``; queries keep
    their absolute positions for RoPE, and flash-attn aligns causal and window
    masks to the end of the key range, so both are unchanged. Device ops only,
    so a captured step replays it.

    Returns ``(block_table [B, pages_per_slot] int32, ctx_len - b * page_size)``.
    """
    first_page = torch.div((ctx_len - window_left).clamp(min=0), page_size, rounding_mode="floor")
    if page_cols is None:
        page_cols = torch.arange(pages_per_slot, dtype=first_page.dtype, device=first_page.device)
    table = slots.unsqueeze(1) * pages_per_slot + torch.remainder(
        first_page.unsqueeze(1) + page_cols, pages_per_slot
    )
    return table.to(torch.int32), ctx_len - first_page * page_size


def dflash_ctx_ring_block_index(
    block_table: torch.Tensor,
    ctx_len: torch.Tensor,
    block_offsets: torch.Tensor,
    page_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ring page and offset of every block column, flattened to ``[B * block]`` int64.

    ``block_table`` and ``ctx_len`` are the read view
    (``dflash_ctx_ring_read_view``); block column ``j`` of request ``i`` sits at
    position ``ctx_len[i] + j`` of that view.
    """
    cols = ctx_len.view(-1, 1) + block_offsets
    pages = block_table.gather(1, torch.div(cols, page_size, rounding_mode="floor").long())
    return pages.reshape(-1).long(), torch.remainder(cols, page_size).reshape(-1).long()


def dflash_ctx_ring_window_from_config(draft_config: Optional[dict]) -> Optional[int]:
    """Config-time estimate of the left window a ring serves for a drafter checkpoint, or None.

    Mirrors the windows the block decode resolves from ``dflash_config.use_swa``
    and ``swa_window_size`` (``dspark_layer_window_size``): a ring needs every
    draft layer windowed. The runtime decision (``ctx_ring_window_left`` on the
    drafter) also requires the base block decode; when it declines, the
    allocation-time arena check still sees the dense size.
    """
    from ..pyexecutor.config_utils import dspark_layer_window_size

    draft_config = draft_config or {}
    dflash_config = draft_config.get("dflash_config") or {}
    use_swa = bool(dflash_config.get("use_swa", False))
    swa_window = int(dflash_config.get("swa_window_size", 0) or 0)
    num_layers = draft_config.get("num_hidden_layers")
    if not use_swa or swa_window < 1 or not num_layers:
        return None
    layer_types = draft_config.get("layer_types")
    windows = [
        dspark_layer_window_size(use_swa, swa_window, layer_types, i) for i in range(num_layers)
    ]
    if any(left < 0 for left, _ in windows):
        return None
    return max(left for left, _ in windows)
