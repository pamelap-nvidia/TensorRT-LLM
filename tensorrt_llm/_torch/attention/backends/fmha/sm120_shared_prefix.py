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
"""Shared-prefix generation attention for an FP8 KV cache on SM120 (RTX PRO 6000).

With KV-cache block reuse, requests that start with the same prompt (a system prompt, tool
definitions, a document) map the same leading pages of the paged cache. The regular decode
kernel (XQA) reads those pages once per request: 48 requests decoding over a shared 32k-token
prompt read it 48 times per layer, and the attention of the step is bound by that traffic.

This library reads a shared prefix once per step and layer. A generation step is split in two
parts that are merged by their log-sum-exp:

* prefix: rows whose block tables start with the same full pages form a group (the grouping of
  ``sampling_shared_prefix``). One non-causal call of FlashInfer's SM120 FP8 kernel
  (``sm120_fmha_fp8_paged_prefill``) attends every group's shared pages once for all of its
  queries, gathered into grouped order: a group is cut into requests of one Q tile (the query
  heads of a KV head packed into it), and the shared pages into K/V chunks
  (``kv_tile_ranges``) so that the call fills the GPU.
* tail: every row attends its pages after its group's shared run (all of its pages when it
  shares none) in a second call of the same kernel, one query per row, split over K/V chunks.
* merge: a Triton kernel joins the prefix and tail chunks of every row and writes the output in
  batch order.

The native generation preprocessing (``thop.trtllm_gen_generation_preprocess``) appends the
step's K/V to the cache and quantizes Q to FP8 with the KV scale, as for ``PrimsTSFmha``; this
library replaces only the attention kernel.

Scope: SM120, an FP8 (E4M3) paged KV cache of KV cache manager V2, one query token per generation
row (no speculative decoding), no beam search, sliding window, sinks, custom masks, cross, Helix
or sparse attention, and an unquantized output. The generation rows of a mixed batch are served
as well (its context requests run on their own library). An eager batch without a sharing group
is declined, and the regular kernel runs.

Planning (grouping, the prefix tables) is host work in ``TrtllmAttentionMetadata.prepare``
(``plan_step``), redone only when the batch's requests or their shared pages change. The tables
live in fixed-address device buffers of each batch size, refreshed with asynchronous copies, so a
CUDA graph captured with this library serves any batch of its size. A CUDA graph batch is always
planned: rows without a shared prefix attend all of their pages through the tail call, which is
slower than XQA. Enable the library for serving whose decode batches share long prompts.

Opt in with ``TLLM_FMHA_LIBS=+sm120_shared_prefix``.
"""

from __future__ import annotations

import functools
import inspect
import os
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._utils import get_sm_version, prefer_pinned, torch_dtype_to_binding
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.quantization.mode import QuantMode

from .interface import FmhaPhase
from .phased import FmhaParams, PhasedFmha
from .prims_ts import (
    PrimsTSFmha,
    get_attention_feature_unsupported_reason,
    get_paged_kv_policy_unsupported_reason,
    get_paged_kv_storage_unsupported_reason,
)
from .registry import fmha_lib
from .sampling_shared_prefix import (
    _advance,
    _build_grouping,
    _Grouping,
    _is_v2_manager,
    _kv_manager_supported,
    _pages_unchanged,
    _real_row_mask,
)
from .sm120_fp8_prefill import _load_prefill_kernel
from .utils import get_bmm1_scale, get_kv_page_offset, get_multi_processor_count_for_device

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

LIB_NAME = "sm120_shared_prefix"
"""Registry name."""

PLAN_KEY = LIB_NAME
"""Key of the per-metadata plan state in ``TrtllmAttentionMetadata.fmha_plan_caches``."""

KV_TILE = 128
"""K/V tile of both calls; the prefix covers a group's shared run in whole tiles."""
PREFIX_Q_TILE = 128
TAIL_Q_TILE = 64
MAX_PREFIX_CHUNKS = 32
MAX_TAIL_CHUNKS = 8

MAX_GROUPS_ENV = "TLLM_SM120_SHARED_PREFIX_MAX_GROUPS"
DEFAULT_MAX_GROUPS = 4
"""Sharing groups a step keeps (those that save the most page reads); the rows of further groups
are attended through the tail call alone."""
MIN_SHARED_ENV = "TLLM_SM120_SHARED_PREFIX_MIN_SHARED_TOKENS"
DEFAULT_MIN_SHARED_TOKENS = 2048
"""Fewest shared tokens of a sharing group: a shorter prefix saves less than the extra launches
cost. Never below one K/V tile."""
MIN_GROUP = 2
"""Fewest rows of a sharing group."""
PREFIX_CHUNKS_ENV = "TLLM_SM120_SHARED_PREFIX_PREFIX_CHUNKS"
TAIL_CHUNKS_ENV = "TLLM_SM120_SHARED_PREFIX_TAIL_CHUNKS"
"""K/V chunks of the prefix and tail calls; unset or 0 sizes them to one wave of the GPU."""


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def check_env() -> None:
    """Parse the library's integer settings, so that a malformed value fails when the model is
    built rather than inside a forward."""
    for name in (MAX_GROUPS_ENV, MIN_SHARED_ENV, PREFIX_CHUNKS_ENV, TAIL_CHUNKS_ENV):
        try:
            _int_env(name, 0)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {os.environ[name]!r}.") from None


@functools.cache
def _load_kernel() -> Optional[Callable[..., None]]:
    """FlashInfer's SM120 FP8 paged kernel when it takes split-K/V ranges and packed GQA tiles."""
    kernel = _load_prefill_kernel()
    if kernel is None:
        return None
    try:
        parameters = inspect.signature(kernel).parameters
    except (TypeError, ValueError):
        return None
    if not {"kv_tile_ranges", "gqa_pack_size", "lse"} <= set(parameters):
        logger.debug(f"{LIB_NAME} needs a FlashInfer SM120 kernel with split-K/V ranges.")
        return None
    return kernel


@functools.cache
def _can_implement(
    out_dtype: torch.dtype, num_heads: int, num_kv_heads: int, head_dim: int, page_size: int
) -> bool:
    """Whether the kernel's paged path supports the layer's shape with both calls' tiles."""
    try:
        import cutlass
        from flashinfer.cute_dsl.attention.fmha.sm120 import (
            SM120FusedMultiHeadAttentionFP8ForwardTMA,
        )

        out_ct = {torch.float16: cutlass.Float16, torch.bfloat16: cutlass.BFloat16}[out_dtype]
        return all(
            SM120FusedMultiHeadAttentionFP8ForwardTMA.can_implement_paged(
                cutlass.Float8E4M3FN,
                out_ct,
                q_shape=(1, 1, num_heads, head_dim),
                k_shape=(1, 1, num_kv_heads, head_dim),
                num_tokens_per_page=page_size,
                kv_tile=KV_TILE,
                q_tile=q_tile,
            )
            for q_tile in (PREFIX_Q_TILE, TAIL_Q_TILE)
        )
    except Exception as error:  # noqa: BLE001 - availability probes must fail closed
        logger.debug(f"{LIB_NAME} cannot check its kernel configuration: {error}")
        return False


def gqa_pack_size(num_heads: int, num_kv_heads: int, q_tile: int = PREFIX_Q_TILE) -> int:
    """Query heads of a KV head packed into a Q tile: the largest power of two dividing the GQA
    group and the tile (FlashInfer's ``_gqa_pack_size``)."""
    group = num_heads // num_kv_heads
    return min(group & -group, q_tile)


def prefix_chunks(rows: int, num_heads: int, pack: int, num_sms: int) -> int:
    """K/V chunks of the prefix call of a batch size: as many as one wave holds when the rows
    form one group (a CTA per request, chunk and packed head group)."""
    fixed = _int_env(PREFIX_CHUNKS_ENV, 0)
    if fixed > 0:
        return min(fixed, MAX_PREFIX_CHUNKS)
    requests = ceil_div(rows, PREFIX_Q_TILE // pack)
    ctas = requests * (num_heads // pack)
    return max(1, min(MAX_PREFIX_CHUNKS, num_sms // ctas))


TAIL_REF_TILES = 16
"""K/V tiles of a typical tail (2k tokens) in the tail-chunk cost model."""


def tail_chunks(rows: int, num_heads: int, pack: int, num_sms: int) -> int:
    """K/V chunks of the tail call of a batch size (a CTA per row, chunk and packed head group).

    A CTA streams its rows' private pages; a last wave of few CTAs runs at the latency of one
    CTA, as long as a full wave. The count minimizes waves x (tiles per chunk + one tile of CTA
    overhead) for a tail of ``TAIL_REF_TILES`` tiles, the fewest chunks on ties.
    """
    fixed = _int_env(TAIL_CHUNKS_ENV, 0)
    if fixed > 0:
        return min(fixed, MAX_TAIL_CHUNKS)
    ctas = rows * (num_heads // pack)

    def cost(chunks: int) -> int:
        return ceil_div(ctas * chunks, num_sms) * (ceil_div(TAIL_REF_TILES, chunks) + 1)

    return min(range(1, MAX_TAIL_CHUNKS + 1), key=cost)


# --------------------------------------------------------------------------- #
# Kernels
# --------------------------------------------------------------------------- #
@triton.jit
def _tail_ranges_kernel(
    kv_lens_ptr,
    start_ptr,
    ranges_ptr,
    rows,
    CHUNKS: tl.constexpr,
    KV_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Row b attends K/V tiles [start[b], ceil(kv_len / KV_TILE)), cut into CHUNKS near-equal
    # ranges; range c of row b is ranges[c * rows + b] (FlashInfer's kv_tile_ranges layout).
    b = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = b < rows
    kv = tl.load(kv_lens_ptr + b, mask=mask, other=0)
    end = (kv + KV_TILE - 1) // KV_TILE
    start = tl.minimum(tl.load(start_ptr + b, mask=mask, other=0), end)
    n = end - start
    for c in tl.static_range(CHUNKS):
        lo = start + (n * c) // CHUNKS
        hi = start + (n * (c + 1)) // CHUNKS
        dst = ranges_ptr + (c * rows + b) * 2
        tl.store(dst, lo, mask=mask)
        tl.store(dst + 1, hi, mask=mask)


@triton.jit
def _gather_q_zero_tails_kernel(
    q_ptr,
    perm_ptr,
    q_grouped_ptr,
    k_ptr,
    v_ptr,
    page_stride,
    tables_ptr,
    table_stride,
    kv_lens_ptr,
    ROW_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # Program p: (1) grouped row p of the prefix call's queries is batch row perm[p] (FP8 bytes);
    # (2) the slots past batch row p's last token in its last K and V page are zeroed. The
    # kernel reads whole pages and gives those slots zero probability, but P @ V multiplies
    # their V by it, which is zero only for finite V (``sm120_fp8_prefill.zero_page_tails``).
    p = tl.program_id(0)
    src = tl.load(perm_ptr + p).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    for start in tl.static_range(0, ROW_BYTES, BLOCK):
        x = tl.load(q_ptr + src * ROW_BYTES + start + offs)
        tl.store(q_grouped_ptr + p.to(tl.int64) * ROW_BYTES + start + offs, x)
    kv_len = tl.load(kv_lens_ptr + p)
    used = kv_len % PAGE
    if used != 0:
        page = tl.load(tables_ptr + p.to(tl.int64) * table_stride + kv_len // PAGE).to(tl.int64)
        slots = tl.arange(0, PAGE)[:, None]
        cols = tl.arange(0, HEAD_DIM)[None, :]
        mask = (slots >= used) & (cols < HEAD_DIM)
        zeros = tl.zeros((PAGE, HEAD_DIM), dtype=tl.uint8)
        for head in tl.static_range(NUM_KV_HEADS):
            offsets = page * page_stride + (head * PAGE + slots) * HEAD_DIM + cols
            tl.store(k_ptr + offsets, zeros, mask=mask)
            tl.store(v_ptr + offsets, zeros, mask=mask)


@triton.jit
def _merge_kernel(
    out_ptr,
    out_stride,
    o_prefix_ptr,
    lse_prefix_ptr,
    o_tail_ptr,
    lse_tail_ptr,
    inv_perm_ptr,
    has_prefix_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    HB: tl.constexpr,
    PREFIX_CHUNKS: tl.constexpr,
    TAIL_CHUNKS: tl.constexpr,
):
    # Program (b, hb): heads [hb * HB, (hb + 1) * HB) of batch row b. The partial states are
    # normalized outputs with a base-2 LSE (FlashInfer's split layout: chunk c of token p at row
    # p * CHUNKS + c); the prefix states of row b sit at its grouped position. A chunk without
    # keys keeps LSE -inf and an unwritten output, which gets no weight.
    b = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HB + tl.arange(0, HB)
    dims = tl.arange(0, D)
    pos = tl.load(inv_perm_ptr + b).to(tl.int64)
    shared = tl.load(has_prefix_ptr + b) != 0
    peak = tl.full((HB,), float("-inf"), tl.float32)
    for c in tl.static_range(TAIL_CHUNKS):
        peak = tl.maximum(peak, tl.load(lse_tail_ptr + (b * TAIL_CHUNKS + c) * H + heads))
    for c in tl.static_range(PREFIX_CHUNKS):
        lse = tl.load(lse_prefix_ptr + (pos * PREFIX_CHUNKS + c) * H + heads)
        peak = tl.maximum(peak, tl.where(shared, lse, float("-inf")))
    acc = tl.zeros((HB, D), tl.float32)
    den = tl.zeros((HB,), tl.float32)
    for c in tl.static_range(TAIL_CHUNKS):
        lse = tl.load(lse_tail_ptr + (b * TAIL_CHUNKS + c) * H + heads)
        w = tl.where(lse == float("-inf"), 0.0, tl.exp2(lse - peak))
        rows = (b * TAIL_CHUNKS + c) * H + heads
        o = tl.load(
            o_tail_ptr + rows[:, None] * D + dims[None, :], mask=(w > 0)[:, None], other=0.0
        )
        acc += o.to(tl.float32) * w[:, None]
        den += w
    for c in tl.static_range(PREFIX_CHUNKS):
        lse = tl.load(lse_prefix_ptr + (pos * PREFIX_CHUNKS + c) * H + heads)
        w = tl.where(shared & (lse != float("-inf")), tl.exp2(lse - peak), 0.0)
        rows = (pos * PREFIX_CHUNKS + c) * H + heads
        o = tl.load(
            o_prefix_ptr + rows[:, None] * D + dims[None, :], mask=(w > 0)[:, None], other=0.0
        )
        acc += o.to(tl.float32) * w[:, None]
        den += w
    out = acc / den[:, None]
    tl.store(
        out_ptr + b * out_stride + heads[:, None] * D + dims[None, :],
        out.to(out_ptr.dtype.element_ty),
    )


# --------------------------------------------------------------------------- #
# Host tables
# --------------------------------------------------------------------------- #
@dataclass
class StepTables:
    """Host tables of one grouping, as the step buffers hold them.

    Grouped order puts the rows of each sharing group contiguously, the groups first; a prefix
    request is up to ``rows_per_request`` consecutive grouped rows of one group, reading the
    block table of one of its rows over the group's shared pages in whole K/V tiles.
    """

    version: int
    perm: np.ndarray
    """[rows] int32: batch row of each grouped position."""
    inv_perm: np.ndarray
    """[rows] int32: grouped position of each batch row."""
    has_prefix: np.ndarray
    """[rows] int8, batch order: the row attends a shared prefix."""
    tail_start: np.ndarray
    """[rows] int32, batch order: first K/V tile of the row's tail (its prefix's tile count)."""
    prefix_rows: np.ndarray
    """[requests] int64: batch row whose block table each prefix request reads."""
    prefix_cu_q: np.ndarray
    """[requests + 1] int32: grouped query rows of each prefix request."""
    prefix_kv: np.ndarray
    """[requests] int32: K/V tokens of each prefix request (whole tiles)."""
    prefix_ranges: np.ndarray
    """[chunks * requests, 2] int32: K/V tile range of chunk c of request r at row c * requests + r."""
    num_sharing: int
    shared_rows: int
    shared_tokens: int
    """Tokens read once per group instead of once per row, summed over the shared rows."""


def build_step_tables(
    grouping: _Grouping,
    tokens_per_block: int,
    rows_per_request: int,
    num_requests: int,
    chunks: int,
    kv_tile: int = KV_TILE,
) -> StepTables:
    """The prefix-call tables and per-row tail starts of ``grouping`` (q_len 1).

    Padding requests (past the groups' requests) attend nothing: an empty query range, no K/V.
    """
    rows = grouping.num_rows
    perm = grouping.perm.astype(np.int32)
    inv_perm = np.empty(rows, dtype=np.int32)
    inv_perm[perm] = np.arange(rows, dtype=np.int32)
    tiles_g = (grouping.shared_g * tokens_per_block) // kv_tile
    in_prefix_g = (~grouping.prefix_empty) & (tiles_g > 0)
    has_prefix = np.zeros(rows, dtype=np.int8)
    has_prefix[perm] = in_prefix_g
    tail_start = np.zeros(rows, dtype=np.int32)
    tail_start[perm] = np.where(in_prefix_g, tiles_g, 0)

    prefix_rows = np.zeros(num_requests, dtype=np.int64)
    prefix_cu_q = np.zeros(num_requests + 1, dtype=np.int32)
    prefix_kv = np.zeros(num_requests, dtype=np.int32)
    prefix_ranges = np.zeros((chunks * num_requests, 2), dtype=np.int32)
    request = 0
    qo = grouping.qo_indptr
    for group in range(grouping.num_sharing):
        q0, q1 = int(qo[group]), int(qo[group + 1])
        if q1 == q0 or not in_prefix_g[q0]:
            continue
        tiles = int(tiles_g[q0])
        bounds = [(tiles * c) // chunks for c in range(chunks + 1)]
        for start in range(q0, q1, rows_per_request):
            if request >= num_requests:
                raise RuntimeError(
                    f"{LIB_NAME}: the step needs more prefix requests than the {num_requests} "
                    "its buffers hold."
                )
            prefix_rows[request] = perm[start]
            prefix_cu_q[request] = start
            prefix_cu_q[request + 1] = min(start + rows_per_request, q1)
            prefix_kv[request] = tiles * kv_tile
            for c in range(chunks):
                prefix_ranges[c * num_requests + request] = (bounds[c], bounds[c + 1])
            request += 1
    # Padding requests: empty query ranges at the end of the covered rows.
    last = prefix_cu_q[request] if request else 0
    prefix_cu_q[request:] = last
    shared_rows = int(in_prefix_g.sum())
    return StepTables(
        version=grouping.version,
        perm=perm,
        inv_perm=inv_perm,
        has_prefix=has_prefix,
        tail_start=tail_start,
        prefix_rows=prefix_rows,
        prefix_cu_q=prefix_cu_q,
        prefix_kv=prefix_kv,
        prefix_ranges=prefix_ranges,
        num_sharing=int(grouping.num_sharing),
        shared_rows=shared_rows,
        shared_tokens=int((tiles_g * in_prefix_g).sum()) * kv_tile,
    )


@dataclass
class StepBuffers:
    """Fixed-address step inputs and scratch of one batch size.

    The grouping's tables live in device tensors a captured graph reads; ``upload`` stages them
    in page-locked buffers and copies them asynchronously whenever the grouping changes
    (``prepare`` issues it, so it precedes the replay on the stream). The tail ranges are
    rebuilt on the device once per step from the device KV lengths.
    """

    rows: int
    num_heads: int
    head_dim: int
    pack: int
    rows_per_request: int
    num_requests: int
    prefix_chunks: int
    tail_chunks: int
    perm: torch.Tensor
    inv_perm: torch.Tensor
    has_prefix: torch.Tensor
    tail_start: torch.Tensor
    prefix_rows: torch.Tensor
    prefix_cu_q: torch.Tensor
    prefix_kv: torch.Tensor
    prefix_ranges: torch.Tensor
    tail_cu_q: torch.Tensor
    tail_ranges: torch.Tensor
    q_grouped: torch.Tensor
    o_prefix: torch.Tensor
    lse_prefix: torch.Tensor
    o_tail: torch.Tensor
    lse_tail: torch.Tensor
    staging: tuple
    copied: torch.cuda.Event
    prefix_tables: Optional[torch.Tensor] = None
    pending: bool = False
    uploaded_version: int = -1

    @classmethod
    def create(
        cls,
        rows: int,
        shape: tuple,
        out_dtype: torch.dtype,
        max_groups: int,
        device: torch.device,
    ) -> "StepBuffers":
        num_heads, num_kv_heads, head_dim = shape
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        pack = gqa_pack_size(num_heads, num_kv_heads)
        rows_per_request = PREFIX_Q_TILE // pack
        num_requests = ceil_div(rows, rows_per_request) + max_groups
        c_p = prefix_chunks(rows, num_heads, pack, num_sms)
        c_t = tail_chunks(rows, num_heads, pack, num_sms)

        def i32(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=device)

        perm, inv_perm, tail_start = i32(rows), i32(rows), i32(rows)
        has_prefix = torch.zeros((rows,), dtype=torch.int8, device=device)
        prefix_rows = torch.zeros((num_requests,), dtype=torch.int64, device=device)
        prefix_cu_q, prefix_kv = i32(num_requests + 1), i32(num_requests)
        prefix_ranges = i32(c_p * num_requests, 2)
        pinned = prefer_pinned()
        staging = tuple(
            torch.zeros(t.shape, dtype=t.dtype, pin_memory=pinned)
            for t in (
                perm,
                inv_perm,
                has_prefix,
                tail_start,
                prefix_rows,
                prefix_cu_q,
                prefix_kv,
                prefix_ranges,
            )
        )
        return cls(
            rows=rows,
            num_heads=num_heads,
            head_dim=head_dim,
            pack=pack,
            rows_per_request=rows_per_request,
            num_requests=num_requests,
            prefix_chunks=c_p,
            tail_chunks=c_t,
            perm=perm,
            inv_perm=inv_perm,
            has_prefix=has_prefix,
            tail_start=tail_start,
            prefix_rows=prefix_rows,
            prefix_cu_q=prefix_cu_q,
            prefix_kv=prefix_kv,
            prefix_ranges=prefix_ranges,
            tail_cu_q=torch.arange(rows + 1, dtype=torch.int32, device=device),
            tail_ranges=i32(c_t * rows, 2),
            q_grouped=torch.zeros(
                (rows, num_heads, head_dim), dtype=torch.float8_e4m3fn, device=device
            ),
            o_prefix=torch.empty((rows * c_p, num_heads, head_dim), dtype=out_dtype, device=device),
            lse_prefix=torch.empty((rows * c_p, num_heads), dtype=torch.float32, device=device),
            o_tail=torch.empty((rows * c_t, num_heads, head_dim), dtype=out_dtype, device=device),
            lse_tail=torch.empty((rows * c_t, num_heads), dtype=torch.float32, device=device),
            staging=staging,
            copied=torch.cuda.Event(),
        )

    def device_tables(self) -> tuple:
        return (
            self.perm,
            self.inv_perm,
            self.has_prefix,
            self.tail_start,
            self.prefix_rows,
            self.prefix_cu_q,
            self.prefix_kv,
            self.prefix_ranges,
        )

    def upload(self, tables: StepTables) -> None:
        """Stage the grouping's tables and copy them to the device buffers."""
        if self.pending:
            # The previous copies out of the staging buffers must have run.
            self.copied.synchronize()
        host = (
            tables.perm,
            tables.inv_perm,
            tables.has_prefix,
            tables.tail_start,
            tables.prefix_rows,
            tables.prefix_cu_q,
            tables.prefix_kv,
            tables.prefix_ranges,
        )
        for staging, device, values in zip(self.staging, self.device_tables(), host):
            staging.numpy()[...] = values
            device.copy_(staging, non_blocking=True)
        self.copied.record()
        self.pending = True
        self.uploaded_version = tables.version

    def prefix_table_buffer(self, width: int, device: torch.device) -> torch.Tensor:
        """[requests, width] int32 block tables of the prefix requests (gathered every layer)."""
        table = self.prefix_tables
        if table is None or table.shape[1] != width:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"{LIB_NAME}: the block-table width changed to {width} under CUDA graph capture."
                )
            table = self.prefix_tables = torch.zeros(
                (self.num_requests, width), dtype=torch.int32, device=device
            )
        return table


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #
@dataclass
class _Plan:
    step: int
    tables: StepTables


@dataclass
class _State:
    pool_index: int
    shape: tuple
    """(heads, kv_heads, head_dim) the step buffers are sized for."""
    manager_ref: Optional[weakref.ref] = None
    buffers: Optional[StepBuffers] = None
    plan: Optional[_Plan] = None
    grouping: Optional[_Grouping] = None
    grouping_pages: Optional[np.ndarray] = None
    tables: Optional[StepTables] = None
    table_rows_key: Optional[tuple] = None
    table_rows: Optional[np.ndarray] = None
    step_counter: int = 0
    grouping_counter: int = 0
    captured: bool = False
    tables_step: int = -1
    tables_captured: bool = False
    logged: bool = False
    ran: bool = False


def has_active_plan(metadata: "TrtllmAttentionMetadata") -> bool:
    """Whether ``prepare`` planned the current batch for this library (part of the FMHA selection
    cache key: a selection made on a step without a plan must not serve one with a plan)."""
    state = metadata.fmha_plan_caches.get(PLAN_KEY)
    return state is not None and state.plan is not None


def metadata_eligible(metadata: "TrtllmAttentionMetadata") -> bool:
    """Batch-level preconditions; they depend only on the batch shape and the model, so they hold
    on every replay of a CUDA graph captured with this library."""
    rows = int(metadata.num_generations)
    return (
        metadata.beam_width == 1
        and rows >= MIN_GROUP
        and not metadata.is_cross
        and not metadata.enable_helix
        # Its CUDA graphs bind max_seq_len as every row's host KV length.
        and not getattr(metadata, "locality_domain_enabled", False)
        and not metadata.is_spec_dec_tree
        and not metadata.is_spec_dec_dynamic_tree
        and metadata.kv_cache_block_offsets is not None
        and metadata.host_kv_cache_block_offsets is not None
        and metadata.kv_cache_params is not None
        and metadata.kv_cache_params.use_cache
        and int(metadata.num_tokens) - int(metadata.num_ctx_tokens) == rows
        and _is_v2_manager(metadata.kv_cache_manager)
        and _kv_manager_supported(metadata.kv_cache_manager)
    )


def _group_filter(min_shared: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    def pays(rows: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        return (rows >= MIN_GROUP) & (tokens >= max(min_shared, KV_TILE))

    return pays


def _table_rows(metadata: "TrtllmAttentionMetadata", rows: int) -> np.ndarray:
    """Row of the host block table of each generation row (the V2 manager indexes it by the
    request's slot in its index mapper)."""
    manager = metadata.kv_cache_manager
    request_ids = metadata.request_ids
    start = int(metadata.num_contexts)
    if request_ids is None or len(request_ids) < start + rows:
        raise RuntimeError(f"{LIB_NAME}: the batch's request ids are required with KV manager V2.")
    beam_stride = int(manager.max_beam_width)
    return np.array(
        [manager.index_mapper.get_index(request_ids[start + i]) * beam_stride for i in range(rows)],
        dtype=np.int64,
    )


def _attention_layer(manager) -> Optional[tuple[int, torch.Tensor]]:
    """The manager's first layer that owns K/V pages, with its HND pool view
    [pages, 2, kv_heads, tokens_per_block, head_dim]. The manager of a hybrid model also lists its
    recurrent-state layers, which own none."""
    for layer in sorted(manager.layer_offsets):
        pool = manager.get_buffers(layer, kv_layout="HND")
        if pool is not None and pool.ndim == 5:
            return layer, pool
    return None


def _pool_index(manager, layer_idx: int) -> int:
    """Index of the layer's pool in the block-offset tables."""
    return int(manager.layer_to_pool_mapping_dict[manager.layer_offsets[layer_idx]])


def _state_for(metadata: "TrtllmAttentionMetadata") -> Optional[_State]:
    state = metadata.fmha_plan_caches.get(PLAN_KEY)
    if state is not None:
        return state
    manager = metadata.kv_cache_manager
    if manager.dtype != torch_dtype_to_binding(torch.float8_e4m3fn):
        return None
    found = _attention_layer(manager)
    if found is None:
        return None
    first_layer, pool = found
    pool_index = _pool_index(manager, first_layer)
    num_kv_heads, head_dim = int(pool.size(2)), int(pool.size(4))
    state = _State(
        pool_index=pool_index,
        shape=(num_kv_heads * int(metadata.max_num_heads_per_kv), num_kv_heads, head_dim),
        manager_ref=weakref.ref(manager),
    )
    metadata.fmha_plan_caches[PLAN_KEY] = state
    return state


def plan_step(metadata: "TrtllmAttentionMetadata") -> None:
    """Per-step host planning, called from ``TrtllmAttentionMetadata.prepare``.

    Groups the generation rows that share leading pages and derives the prefix tables from the
    host block offsets the manager just filled. Runs before any forward of the step, so under
    CUDA graphs it precedes capture and replay.
    """
    state = metadata.fmha_plan_caches.get(PLAN_KEY)
    if state is not None:
        state.plan = None
    if get_sm_version() == 120 and metadata_eligible(metadata):
        _plan(metadata)
        state = metadata.fmha_plan_caches.get(PLAN_KEY)
    if state is not None and state.captured and state.plan is None:
        # A graph captured with this library would replay stale tables.
        raise RuntimeError(
            f"{LIB_NAME}: CUDA graph metadata captured with the shared-prefix path no longer "
            "satisfies its preconditions."
        )


def _plan(metadata: "TrtllmAttentionMetadata") -> None:
    state = _state_for(metadata)
    if state is None or _load_kernel() is None:
        return
    rows = int(metadata.num_generations)
    start = int(metadata.num_contexts)
    device = metadata.kv_cache_block_offsets.device
    tokens_per_block = int(metadata.tokens_per_block)
    eager = not metadata.is_cuda_graph
    max_groups = max(_int_env(MAX_GROUPS_ENV, DEFAULT_MAX_GROUPS), 1)
    buffers = state.buffers
    if buffers is not None and rows != buffers.rows:
        if not eager:
            raise RuntimeError(
                f"{LIB_NAME}: CUDA graph metadata planned for {buffers.rows} rows got {rows}."
            )
        buffers = None  # an eager batch changed shape: new fixed-address buffers below
    if buffers is None:
        buffers = state.buffers = StepBuffers.create(
            rows, state.shape, torch.bfloat16, max_groups, device
        )
        state.grouping = None
        state.tables = None
    state.step_counter += 1

    kv_lens = np.maximum(metadata.kv_lens_runtime[start : start + rows].numpy(), 1).astype(np.int64)
    request_ids = metadata.request_ids
    key = tuple(request_ids[start : start + rows]) if request_ids is not None else None
    if key is None or key != state.table_rows_key:
        state.table_rows = _table_rows(metadata, rows)
        # Slots are recycled: new requests may sit in old rows with entries that compare equal.
        state.grouping = None
        state.table_rows_key = key
    table_rows = state.table_rows
    # q_len 1: the step's token is on the row's last page, which is private; pages before it
    # may be shared.
    private_from = (kv_lens - 1) // tokens_per_block
    last_pages = private_from
    offsets = metadata.host_kv_cache_block_offsets.numpy()[state.pool_index, :, 0, :]
    grouping = state.grouping
    same_rows = (
        grouping is not None
        and grouping.num_rows == rows
        and np.array_equal(grouping.table_rows, table_rows)
        and _pages_unchanged(state.grouping_pages, offsets, table_rows, grouping.last_pages)
    )
    if (
        not same_rows
        or not np.array_equal(grouping.private_from, private_from)
        or not np.array_equal(grouping.last_pages, last_pages)
    ):
        width = int(last_pages.max()) + 1
        # Fancy indexing copies: the snapshot does not follow later table writes.
        host_pages = offsets[table_rows, :width]
        advanced = _advance(grouping, private_from, last_pages) if same_rows else None
        if advanced is None:
            state.grouping_counter += 1
            advanced = _build_grouping(
                state.grouping_counter,
                table_rows,
                host_pages.astype(np.int64),
                kv_lens,
                tokens_per_block,
                max_sharing_groups=max_groups,
                padded_groups=None,
                q_len=1,
                group_pays=_group_filter(_int_env(MIN_SHARED_ENV, DEFAULT_MIN_SHARED_TOKENS)),
                groupable=_real_row_mask(metadata, rows),
            )
        grouping = state.grouping = advanced
        state.grouping_pages = host_pages
    if eager and grouping.num_sharing == 0:
        # No group passes the size gate: the library would only add its fixed cost.
        return
    tables = state.tables
    if tables is None or tables.version != grouping.version:
        tables = state.tables = build_step_tables(
            grouping,
            tokens_per_block,
            buffers.rows_per_request,
            buffers.num_requests,
            buffers.prefix_chunks,
        )
    state.plan = _Plan(step=state.step_counter, tables=tables)
    if tables.version != buffers.uploaded_version:
        buffers.upload(tables)
    if not state.logged and tables.shared_rows:
        state.logged = True
        logger.info(
            f"{LIB_NAME}: generation step with {rows} rows, {tables.shared_rows} of them in "
            f"{tables.num_sharing} sharing groups; {tables.shared_tokens} prompt tokens read "
            f"once per group ({buffers.prefix_chunks} prefix / {buffers.tail_chunks} tail chunks)"
        )


# --------------------------------------------------------------------------- #
# Library
# --------------------------------------------------------------------------- #
def shared_prefix_attention(
    kernel: Callable[..., None],
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    tables: torch.Tensor,
    kv_lens: torch.Tensor,
    out: torch.Tensor,
    buffers: StepBuffers,
    sm_scale: float,
    v_scale: float,
    first_layer: bool,
) -> None:
    """One layer of a planned step: gather, prefix, tail and merge.

    Args:
        kernel: ``sm120_fmha_fp8_paged_prefill``.
        q: [rows, heads, head_dim] FP8 queries, batch order (the step's tokens).
        k_cache, v_cache: [pages, kv_heads, page, head_dim] FP8 page views.
        tables: [rows, >= pages] int32 K-page tables of the rows (contiguous rows).
        kv_lens: [rows] int32 device KV lengths including the step's token.
        out: [rows, heads * head_dim] output, batch order.
        first_layer: the step's first layer, which builds the step's tail ranges and gathers
            the prefix requests' tables (the layers of the pool share the block table).
    """
    rows, num_heads, head_dim = q.shape
    page = k_cache.shape[2]
    prefix_tables = buffers.prefix_table_buffer(tables.shape[1], tables.device)
    if first_layer:
        block = 128
        _tail_ranges_kernel[(ceil_div(rows, block),)](
            kv_lens, buffers.tail_start, buffers.tail_ranges, rows,
            CHUNKS=buffers.tail_chunks, KV_TILE=KV_TILE, BLOCK=block, num_warps=4,
        )  # fmt: skip
        torch.index_select(tables, 0, buffers.prefix_rows, out=prefix_tables)
    row_bytes = num_heads * head_dim
    _gather_q_zero_tails_kernel[(rows,)](
        q.view(torch.uint8), buffers.perm, buffers.q_grouped.view(torch.uint8),
        k_cache.view(torch.uint8), v_cache.view(torch.uint8), k_cache.stride(0),
        tables, tables.stride(0), kv_lens,
        ROW_BYTES=row_bytes, BLOCK=min(row_bytes, 1024), NUM_KV_HEADS=k_cache.shape[1],
        PAGE=page, HEAD_DIM=head_dim, num_warps=4,
    )  # fmt: skip
    kernel(
        buffers.q_grouped,
        k_cache,
        v_cache,
        buffers.o_prefix,
        prefix_tables,
        buffers.prefix_kv,
        buffers.prefix_cu_q,
        is_causal=False,
        sm_scale=sm_scale,
        max_seqlen_q=buffers.rows_per_request,
        kv_tile=KV_TILE,
        q_tile=PREFIX_Q_TILE,
        lse=buffers.lse_prefix,
        v_scale=v_scale,
        kv_tile_ranges=buffers.prefix_ranges,
        gqa_pack_size=buffers.pack,
    )
    kernel(
        q,
        k_cache,
        v_cache,
        buffers.o_tail,
        tables,
        kv_lens,
        buffers.tail_cu_q,
        is_causal=False,
        sm_scale=sm_scale,
        max_seqlen_q=1,
        kv_tile=KV_TILE,
        q_tile=TAIL_Q_TILE,
        lse=buffers.lse_tail,
        v_scale=v_scale,
        kv_tile_ranges=buffers.tail_ranges,
        gqa_pack_size=buffers.pack,
    )
    heads_per_program = min(num_heads, 8)
    _merge_kernel[(rows, num_heads // heads_per_program)](
        out, out.stride(0), buffers.o_prefix, buffers.lse_prefix, buffers.o_tail,
        buffers.lse_tail, buffers.inv_perm, buffers.has_prefix,
        H=num_heads, D=head_dim, HB=heads_per_program,
        PREFIX_CHUNKS=buffers.prefix_chunks, TAIL_CHUNKS=buffers.tail_chunks, num_warps=4,
    )  # fmt: skip


@fmha_lib(LIB_NAME)
class Sm120SharedPrefixFmha(PhasedFmha):
    """Generation-phase library for decode batches sharing long prompts; see the module docstring."""

    SUPPORTED_DTYPES = frozenset({torch.float16, torch.bfloat16})
    supports_workspace_reclamation = False
    pairs_with_whole_batch_context = True
    # The plan reads the KV lengths, the request ids and the manager's host block table only;
    # without this, enabling the library would turn off the steady decode step and its
    # block-table copy skipping.
    supports_steady_gen_step = True

    @classmethod
    def plan_step(cls, metadata: "TrtllmAttentionMetadata") -> None:
        plan_step(metadata)

    @classmethod
    def selection_cache_key(cls, metadata: "TrtllmAttentionMetadata") -> bool:
        return has_active_plan(metadata)

    def serves_mixed_generation_rows(self, metadata: "TrtllmAttentionMetadata") -> bool:
        return has_active_plan(metadata)

    def __init__(self, attn: "TrtllmAttention") -> None:
        super().__init__(attn)
        check_env()
        self._kv_page_offset_cache: dict[tuple[int, int], int] = {}
        self._multi_processor_count: Optional[int] = None
        # Host (sm_scale, v_scale) of the layer's static KV scales, read once in eager warmup.
        self._host_scales: Optional[tuple[float, float]] = None
        self._host_scales_key: Optional[tuple[int, ...]] = None
        # (manager, pool index) of this layer; the executor replaces the manager after memory
        # estimation.
        self._pool_index: Optional[tuple[weakref.ref, Optional[int]]] = None

    def _layer_pool_index(self, metadata: "TrtllmAttentionMetadata") -> Optional[int]:
        manager = metadata.kv_cache_manager
        cached = self._pool_index
        if cached is None or cached[0]() is not manager:
            try:
                index = _pool_index(manager, self.attn.layer_idx)
            except (AttributeError, KeyError, TypeError):
                index = None
            cached = self._pool_index = (weakref.ref(manager), index)
        return cached[1]

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if get_sm_version() != 120 or attn.is_mla_enable:
            return False
        if getattr(attn, "sparse_params", None) is not None:
            return False
        if not QuantMode(attn.quant_mode).has_fp8_kv_cache():
            return False
        if attn.num_heads <= 0 or attn.num_kv_heads <= 0 or attn.num_heads % attn.num_kv_heads:
            return False
        # The query heads of a KV head must fill whole rows of a Q tile together.
        if gqa_pack_size(attn.num_heads, attn.num_kv_heads) != attn.num_heads // attn.num_kv_heads:
            return False
        if attn.head_dim not in (64, 128) or (attn.attention_chunk_size or 0) != 0:
            return False
        if getattr(attn, "predicted_tokens_per_seq", 1) != 1:
            return False
        if PrimsTSFmha._missing_fused_nanobind_ops():
            return False
        return _load_kernel() is not None

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        if phase == FmhaPhase.CONTEXT:
            return False
        input_type = forward_args.attention_input_type
        if input_type == AttentionInputType.context_only:
            return False
        has_context = metadata.num_contexts > 0 and input_type != AttentionInputType.generation_only
        if phase is None and has_context:
            return False  # only the generation rows of a mixed batch
        state: Optional[_State] = metadata.fmha_plan_caches.get(PLAN_KEY)
        if state is None or state.plan is None:
            return False  # prepare() declined the batch
        # The plan describes the target model's KV cache, not a draft manager swapped in.
        manager_ref = state.manager_ref
        if manager_ref is None or manager_ref() is not metadata.kv_cache_manager:
            return False
        attn = self.attn
        layer_shape = (attn.num_heads, attn.num_kv_heads, attn.head_dim)
        if layer_shape != state.shape:
            # The step buffers are sized for the model's attention shape (``max_num_heads_per_kv``
            # query heads per KV head of the KV cache); a layer of another shape takes the
            # regular kernel.
            logger.warning_once(
                f"{LIB_NAME}: layer {attn.layer_idx} has (heads, kv_heads, head_dim) "
                f"{layer_shape}, the plan {state.shape}; the regular kernel serves it.",
                key=f"{LIB_NAME}_shape_{layer_shape}_{state.shape}",
            )
            return False
        num_gen_tokens = (
            q.shape[0]
            if input_type == AttentionInputType.generation_only
            else q.shape[0] - int(metadata.num_ctx_tokens)
        )
        if num_gen_tokens != state.plan.tables.perm.shape[0]:
            return False
        # The grouping compares the block tables of the plan's pool; a layer reading another pool
        # (another lifecycle group) may not share the same pages.
        if self._layer_pool_index(metadata) != state.pool_index:
            logger.warning_once(
                f"{LIB_NAME}: layer {attn.layer_idx} reads another KV pool than the plan; the "
                "regular kernel serves it.",
                key=f"{LIB_NAME}_pool_{attn.layer_idx}",
            )
            return False
        reason = self._unsupported_reason(q, k, v, metadata, forward_args)
        if reason is not None:
            logger.debug(f"{type(self).__name__} does not support the request: {reason}")
            return False
        return True

    def _unsupported_reason(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        meta: "TrtllmAttentionMetadata",
        fwd: AttentionForwardArgs,
    ) -> Optional[str]:
        attn = self.attn
        if q.device.type != "cuda" or q.ndim != 2 or not q.is_contiguous():
            return "the fused QKV input must be a contiguous rank-2 CUDA tensor."
        if q.dtype not in self.SUPPORTED_DTYPES:
            return f"query dtype {q.dtype} is unsupported."
        if k is not None or v is not None or not fwd.is_fused_qkv:
            return "only fused QKV input is supported."
        if meta.is_cross or fwd.cross_kv is not None:
            return "cross attention is not supported."
        if not fwd.update_kv_cache:
            return "the step's K/V must be appended to the cache."
        output = fwd.output
        if output is None or output.device != q.device or not output.is_contiguous():
            return "a contiguous output tensor on the query device is required."
        if output.dtype != q.dtype:
            return f"output dtype must match query dtype, got {output.dtype} and {q.dtype}."
        if fwd.output_sf is not None or fwd.out_scale is not None:
            return "quantized attention output is not supported."
        if q.shape[1] != (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim:
            return "the fused QKV width does not match the layer's heads."
        if output.numel() != q.shape[0] * attn.num_heads * attn.head_dim:
            return "the attention output has an incompatible extent."
        sparse = fwd.sparse_runtime_params
        if (
            attn.sparse_params is not None
            or sparse.sparse_kv_indices is not None
            or sparse.sparse_attn_indices is not None
            or meta.num_sparse_topk > 0
        ):
            return "sparse attention is not supported."
        feature_reason = get_attention_feature_unsupported_reason(meta, fwd)
        if feature_reason is not None:
            return feature_reason
        if fwd.sage_attn_qk_dtype is not None:
            return "SageAttention is not supported."
        storage_reason = get_paged_kv_storage_unsupported_reason(attn, meta)
        if storage_reason is not None:
            return storage_reason
        try:
            mask_type = AttentionMaskType(fwd.mask_type)
        except (AttributeError, TypeError, ValueError):
            return "the attention mask is not causal."
        if mask_type != AttentionMaskType.causal:
            return f"attention mask type {mask_type} is not supported."
        policy_reason = get_paged_kv_policy_unsupported_reason(attn, meta, allow_fp8_kv_cache=True)
        if policy_reason is not None:
            return policy_reason
        if meta.kv_cache_manager.dtype != torch_dtype_to_binding(torch.float8_e4m3fn):
            return "an FP8 E4M3 KV cache is required."
        for name in ("kv_scale_orig_quant", "kv_scale_quant_orig"):
            scale = getattr(fwd, name)
            if (
                scale is None
                or scale.dtype != torch.float32
                or scale.device != q.device
                or scale.numel() != 1
            ):
                return f"a scalar float32 {name} on the query device is required."
        window = fwd.attention_window_size
        if not isinstance(window, int) or window < int(meta.max_seq_len):
            return "sliding-window attention is not supported."
        if not _can_implement(
            output.dtype, attn.num_heads, attn.num_kv_heads, attn.head_dim, meta.tokens_per_block
        ):
            return (
                f"the kernel does not support {attn.num_heads} / {attn.num_kv_heads} heads of "
                f"size {attn.head_dim} on {meta.tokens_per_block}-token pages."
            )
        if get_kv_page_offset(attn, meta, 0, cache=self._kv_page_offset_cache) is None:
            return "the K-to-V page displacement could not be resolved."
        return None

    def prepare_workspace(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
    ) -> None:
        del k, v
        if self._multi_processor_count is None:
            self._multi_processor_count = get_multi_processor_count_for_device(q.device.index)
        input_type = forward_args.attention_input_type
        if metadata.num_generations <= 0 or input_type == AttentionInputType.context_only:
            return
        num_gen_tokens = (
            q.shape[0]
            if input_type == AttentionInputType.generation_only
            else q.shape[0] - int(metadata.num_ctx_tokens)
        )
        attn = self.attn
        layout = thop.get_trtllm_gen_generation_workspace_layout(
            q.dtype,
            int(metadata.num_generations),
            num_gen_tokens,
            attn.num_heads,
            attn.head_dim,
            attn.rope_dim,
            attn.num_kv_heads,
            0,
            False,
            skip_fmha_workspace=True,
        )
        required_bytes = int(layout["total_size"])
        if workspace.numel() * workspace.element_size() < required_bytes:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "The QKV preprocessing workspace must be sized before CUDA graph capture."
                )
            workspace.resize_((ceil_div(required_bytes, workspace.element_size()),))

    def _get_host_scales(
        self, fwd: AttentionForwardArgs, bmm1_scale: torch.Tensor, bmm2_scale: torch.Tensor
    ) -> tuple[float, float]:
        """The kernel's host (sm_scale, v_scale): the preprocessing's device BMM1 / BMM2 scales.

        They depend only on the layer's static KV scales, so they are read (one synchronization)
        on the first call, in eager warmup, and again only if the scale tensor is replaced.
        """
        source = fwd.kv_scale_quant_orig
        key = (source.data_ptr(), source._version)
        if self._host_scales is None or key != self._host_scales_key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"{LIB_NAME}: scales must be read before CUDA graph capture.")
            scales = torch.stack((bmm1_scale.reshape(-1)[0], bmm2_scale.reshape(-1)[0])).tolist()
            self._host_scales = (float(scales[0]), float(scales[1]))
            self._host_scales_key = key
        return self._host_scales

    def _preprocess(self, params: FmhaParams) -> tuple:
        """The native generation QKV preprocessing: K/V append and FP8 Q (``PrimsTSFmha``'s)."""
        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        rope_params = attn.rope_params
        return thop.trtllm_gen_generation_preprocess(
            params.qkv_input,
            params.workspace,
            params.sequence_lengths,
            params.spec_decoding_generation_lengths,
            params.spec_decoding_position_offsets,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            fwd.out_scale,
            attn.rotary_inv_freq,
            attn.rotary_cos_sin,
            fwd.mrope_position_deltas,
            attn.local_layer_idx,
            params.seq_offset,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            params.tokens_per_block,
            attn.quant_mode,
            params.max_attention_window_size,
            params.cyclic_attention_window_size,
            params.num_tokens,
            params.batch_size,
            params.input_seq_length,
            params.max_past_kv_length,
            rope_params.dim,
            rope_params.theta,
            int(rope_params.scale_type),
            rope_params.scale,
            rope_params.max_positions,
            attn.position_embedding_type,
            get_bmm1_scale(attn),
            1.0,
            True,
            attn.predicted_tokens_per_seq,
            attn.attention_chunk_size or 0,
            self._multi_processor_count,
            params.total_num_blocks,
            params.kv_factor,
            True,
            False,
            skip_fmha_workspace=True,
        )

    @torch.compiler.disable
    def run_generation(self, params: FmhaParams) -> None:
        if params.qkv_input is None or params.output is None:
            raise RuntimeError(f"{type(self).__name__} requires QKV input and an output buffer.")
        if params.sequence_lengths is None:
            raise RuntimeError(f"{type(self).__name__} requires sequence lengths.")
        if self._multi_processor_count is None:
            raise RuntimeError(f"{type(self).__name__} workspace was not prepared.")
        metadata = params.meta
        state: Optional[_State] = metadata.fmha_plan_caches.get(PLAN_KEY)
        if state is None or state.plan is None or state.buffers is None:
            raise RuntimeError(
                f"{type(self).__name__}: no step plan; TrtllmAttentionMetadata.prepare() must run "
                "before the forward."
            )
        plan, buffers = state.plan, state.buffers
        attn = params.attn
        rows = params.batch_size
        if rows != buffers.rows or params.num_tokens != rows:
            raise RuntimeError(
                f"{type(self).__name__}: {params.num_tokens} generation tokens of {rows} rows do "
                f"not match the planned {buffers.rows} rows of one token."
            )
        (
            q_processed,
            kv_pool,
            block_tables,
            _kv_scale_pool,
            bmm1_scale,
            bmm2_scale,
            fmha_workspace,
            _cu_seqlens,
            _max_q_len,
            _max_kv_len,
            _window_left,
            is_multi_token_gen,
        ) = self._preprocess(params)
        if fmha_workspace.numel() != 0:
            raise RuntimeError("Generation preprocessing returned an FMHA workspace.")
        if is_multi_token_gen:
            raise RuntimeError(f"{type(self).__name__} was selected for speculative decoding.")
        if kv_pool is None or block_tables is None:
            raise RuntimeError("Generation preprocessing did not return the KV pool and table.")
        kv_page_offset = get_kv_page_offset(
            attn, metadata, params.seq_offset, cache=self._kv_page_offset_cache
        )
        if kv_page_offset is None:
            raise RuntimeError(f"{type(self).__name__} could not resolve the K-to-V displacement.")
        k_cache, v_cache = PrimsTSFmha._standard_kv_views(kv_pool, kv_page_offset)
        if k_cache.dtype != torch.float8_e4m3fn:
            k_cache = k_cache.view(torch.float8_e4m3fn)
            v_cache = v_cache.view(torch.float8_e4m3fn)
        num_q = rows * attn.num_heads * attn.head_dim
        # The preprocessing packs the FP8 queries at the front of a model-dtype buffer.
        q8 = (
            q_processed.view(torch.uint8)
            .reshape(-1)[:num_q]
            .view(torch.float8_e4m3fn)
            .view(rows, attn.num_heads, attn.head_dim)
        )
        # A row of the contiguous [rows, 2 * max_blocks] view starts with the row's K pages.
        tables = block_tables[:rows]
        tables = tables.view(rows, -1) if tables.is_contiguous() else tables[:, 0].contiguous()
        sm_scale, v_scale = self._get_host_scales(params.fwd, bmm1_scale, bmm2_scale)
        capturing = torch.cuda.is_current_stream_capturing()
        # Once per step, and recorded by the capture itself: an eager warmup forward of the same
        # step does not put it in the graph.
        build = state.tables_step != plan.step or (capturing and not state.tables_captured)
        if build:
            state.tables_step = plan.step
            state.tables_captured = capturing
        if capturing:
            state.captured = True
        shared_prefix_attention(
            _load_kernel(),
            q8,
            k_cache,
            v_cache,
            tables,
            params.sequence_lengths[:rows],
            params.output.view(rows, attn.num_heads * attn.head_dim),
            buffers,
            sm_scale,
            v_scale,
            build,
        )
        if not state.ran:
            state.ran = True
            logger.info(f"{LIB_NAME}: first shared-prefix attention call (layer {attn.layer_idx})")


__all__ = [
    "LIB_NAME",
    "Sm120SharedPrefixFmha",
    "StepBuffers",
    "StepTables",
    "build_step_tables",
    "gqa_pack_size",
    "has_active_plan",
    "metadata_eligible",
    "plan_step",
    "prefix_chunks",
    "shared_prefix_attention",
    "tail_chunks",
]
