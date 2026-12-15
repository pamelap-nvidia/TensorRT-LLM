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
"""Mamba2 SSM state that keeps chosen heads in float32 inside a float16 pool.

A float16 state rounded to nearest tracks a float32 one for heads that forget
quickly. It does not for heads that decay very slowly: their per-step decay is
below half a float16 ulp, rounding to nearest discards it, and the state stops
decaying. On long generations those heads drift and answers grow longer.

``kv_cache_config.mamba_ssm_fp32_heads`` lists such heads. Each pool slot of a
layer then holds that layer's listed heads in float32 and the rest in float16:

    slot = [float32 heads][float16 heads][unused]

The pool keeps its [slots, nheads, rows, dstate] float16 shape, with ``rows``
from ``Mamba2Fp32HeadsGeometry``, so slot copies, prefix snapshots and memory
accounting still move whole slots.
"""

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.mamba import PAD_SLOT_ID

from .softplus import softplus


@triton.jit
def _fp32_heads_state_update_kernel(
    state16_ptr,
    state32_ptr,
    x_ptr,
    dt_ptr,
    dt_bias_ptr,
    A_ptr,
    D_ptr,
    B_ptr,
    C_ptr,
    out_ptr,
    head_offset_ptr,
    head_is_fp32_ptr,
    slot_ptr,
    stride_slot16,
    stride_slot32,
    stride_x_batch,
    stride_x_head,
    stride_dt_batch,
    stride_dt_head,
    stride_B_batch,
    stride_B_group,
    stride_C_batch,
    stride_C_group,
    stride_out_batch,
    stride_out_head,
    pad_slot_id,
    DIM: tl.constexpr,
    DSTATE: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    """One decode step for BLOCK_SIZE_M rows of one head of one sequence.

    The math is that of ``selective_state_update`` with per-head A, dt, dt_bias
    and D and no z; the state is read and written in its head's precision.
    """
    pid_m = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)

    slot = tl.load(slot_ptr + pid_b).to(tl.int64)
    # Float32 heads are addressed in float32 elements, float16 heads in float16
    # elements; every head starts on a multiple of DIM * DSTATE elements.
    head_offset = tl.multiple_of(tl.load(head_offset_ptr + pid_h).to(tl.int64), 16)
    is_fp32 = tl.load(head_is_fp32_ptr + pid_h)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, DSTATE)
    tile = offs_m[:, None] * DSTATE + offs_n[None, :]
    mask = (offs_m[:, None] < DIM) & (slot != pad_slot_id)
    state16_ptrs = state16_ptr + slot * stride_slot16 + head_offset + tile
    state32_ptrs = state32_ptr + slot * stride_slot32 + head_offset + tile
    if is_fp32 != 0:
        state = tl.load(state32_ptrs, mask=mask, other=0.0)
    else:
        state = tl.load(state16_ptrs, mask=mask, other=0.0).to(tl.float32)

    x = tl.load(
        x_ptr + pid_b * stride_x_batch + pid_h * stride_x_head + offs_m,
        mask=offs_m < DIM,
        other=0.0,
    ).to(tl.float32)
    dt = tl.load(dt_ptr + pid_b * stride_dt_batch + pid_h * stride_dt_head).to(tl.float32)
    dt += tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    if DT_SOFTPLUS:
        dt = softplus(dt)
    dA = tl.exp(tl.load(A_ptr + pid_h).to(tl.float32) * dt)
    group = pid_h // HEADS_PER_GROUP
    B = tl.load(B_ptr + pid_b * stride_B_batch + group * stride_B_group + offs_n).to(tl.float32)
    C = tl.load(C_ptr + pid_b * stride_C_batch + group * stride_C_group + offs_n).to(tl.float32)
    D = tl.load(D_ptr + pid_h).to(tl.float32)

    state = state * dA + (B * dt)[None, :] * x[:, None]
    out = tl.sum(state * C[None, :], axis=1) + x * D
    tl.store(
        out_ptr + pid_b * stride_out_batch + pid_h * stride_out_head + offs_m,
        out,
        mask=offs_m < DIM,
    )

    if is_fp32 != 0:
        tl.store(state32_ptrs, state, mask=mask)
    else:
        # Round to nearest: stochastic rounding is refused with this layout.
        tl.store(state16_ptrs, state.to(tl.float16), mask=mask)


def _launch_config(dim: int, dstate: int) -> tuple[int, int]:
    """(BLOCK_SIZE_M, num_warps) for the decode kernel."""
    block_m = 16 if dstate <= 128 else 8
    return min(block_m, triton.next_power_of_2(dim)), 4


class Mamba2Fp32HeadsState:
    """Where one Mamba2 layer's heads live in its float16 pool slots.

    ``fp32_heads`` are local head indices (after TP sharding); ``rows`` is the
    per-head row count of the pool, ``Mamba2Fp32HeadsGeometry.shape[0]``.
    """

    def __init__(
        self, fp32_heads: Sequence[int], nheads: int, head_dim: int, dstate: int, rows: int
    ):
        fp32 = sorted({int(h) for h in fp32_heads})
        if fp32 and (fp32[0] < 0 or fp32[-1] >= nheads):
            raise ValueError(f"float32 heads {fp32} are outside the layer's {nheads} heads")
        fp32_set = set(fp32)
        fp16 = [h for h in range(nheads) if h not in fp32_set]
        if dstate % 2 or (head_dim * dstate) % 16:
            raise ValueError(f"head_dim * dstate = {head_dim} * {dstate} must be a multiple of 16")

        self.nheads = nheads
        self.head_dim = head_dim
        self.dstate = dstate
        self.rows = rows
        self.fp32_heads = tuple(fp32)
        self.fp16_heads = tuple(fp16)
        self.head_elems = head_dim * dstate
        self.slot_elems = nheads * rows * dstate
        # Float16 elements before the first float16 head.
        self.fp16_base = 2 * len(fp32) * self.head_elems
        if self.fp16_base + len(fp16) * self.head_elems > self.slot_elems:
            raise ValueError(
                f"{len(fp32)} float32 heads do not fit in a slot of {nheads} heads x {rows} rows"
            )

        offsets = [0] * nheads
        for k, h in enumerate(fp32):
            offsets[h] = k * self.head_elems
        for k, h in enumerate(fp16):
            offsets[h] = self.fp16_base + k * self.head_elems
        self._head_offsets = offsets
        self.head_offset: Optional[torch.Tensor] = None
        self.head_is_fp32: Optional[torch.Tensor] = None
        self.fp32_index: Optional[torch.Tensor] = None
        self.fp16_index: Optional[torch.Tensor] = None

    def to(self, device: torch.device) -> "Mamba2Fp32HeadsState":
        """Create the device-side head maps (once, so CUDA graphs keep them)."""
        if self.head_offset is None:
            fp32_set = set(self.fp32_heads)
            self.head_offset = torch.tensor(self._head_offsets, dtype=torch.int32, device=device)
            self.head_is_fp32 = torch.tensor(
                [int(h in fp32_set) for h in range(self.nheads)], dtype=torch.int32, device=device
            )
            self.fp32_index = torch.tensor(self.fp32_heads, dtype=torch.long, device=device)
            self.fp16_index = torch.tensor(self.fp16_heads, dtype=torch.long, device=device)
        return self

    def _check_pool(self, pool: torch.Tensor) -> None:
        shape = (self.nheads, self.rows, self.dstate)
        if (
            pool.dtype != torch.float16
            or pool.dim() != 4
            or tuple(pool.shape[1:]) != shape
            or tuple(pool.stride()[1:]) != (self.rows * self.dstate, self.dstate, 1)
            or pool.stride(0) % 16
            or pool.storage_offset() % 2
        ):
            raise ValueError(
                "mamba_ssm_fp32_heads needs a float16 SSM pool with dense "
                f"slots of shape {shape}; got {pool.dtype} "
                f"{tuple(pool.shape)} with strides {pool.stride()}. Only the "
                "V2 KV cache manager allocates the declared state geometry."
            )

    def _flat_views(self, pool: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[slots, slot_elems] float16 and [slots, slot_elems / 2] float32."""
        self._check_pool(pool)
        flat16 = pool.as_strided((pool.shape[0], self.slot_elems), (pool.stride(0), 1))
        return flat16, flat16.view(torch.float32)

    def load(self, pool: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """States of ``slots`` as float32 [len(slots), nheads, head_dim, dstate]."""
        flat16, flat32 = self._flat_views(pool)
        n = slots.shape[0]
        states = torch.empty(
            (n, self.nheads, self.head_dim, self.dstate), dtype=torch.float32, device=pool.device
        )
        n32, n16 = len(self.fp32_heads), len(self.fp16_heads)
        if n32:
            states[:, self.fp32_index] = flat32[slots, : n32 * self.head_elems].view(
                n, n32, self.head_dim, self.dstate
            )
        if n16:
            states[:, self.fp16_index] = (
                flat16[slots, self.fp16_base : self.fp16_base + n16 * self.head_elems]
                .view(n, n16, self.head_dim, self.dstate)
                .float()
            )
        return states

    def store(self, pool: torch.Tensor, slots: torch.Tensor, states: torch.Tensor) -> None:
        """Write [len(slots), nheads, head_dim, dstate] states into ``slots``."""
        flat16, flat32 = self._flat_views(pool)
        n = states.shape[0]
        n32, n16 = len(self.fp32_heads), len(self.fp16_heads)
        if n32:
            flat32[slots, : n32 * self.head_elems] = (
                states[:, self.fp32_index].reshape(n, -1).to(torch.float32)
            )
        if n16:
            flat16[slots, self.fp16_base : self.fp16_base + n16 * self.head_elems] = (
                states[:, self.fp16_index].reshape(n, -1).to(torch.float16)
            )

    def update(
        self,
        pool: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        state_batch_indices: torch.Tensor,
        out: torch.Tensor,
        dt_softplus: bool = True,
        pad_slot_id: int = PAD_SLOT_ID,
        block_size_m: Optional[int] = None,
        num_warps: Optional[int] = None,
    ) -> None:
        """One single-token decode step, in place on ``pool``; writes ``out``.

        x, out: [batch, nheads, head_dim]; dt: [batch, nheads]; B, C:
        [batch, ngroups, dstate]; A, D, dt_bias: [nheads] float32.
        """
        self._check_pool(pool)
        batch, nheads, dim = x.shape
        ngroups, dstate = B.shape[1], B.shape[2]
        assert (nheads, dim, dstate) == (self.nheads, self.head_dim, self.dstate)
        assert dt.shape == (batch, nheads) and out.shape == x.shape
        assert C.shape == B.shape and nheads % ngroups == 0
        assert dstate & (dstate - 1) == 0, "dstate must be a power of two"
        assert x.stride(-1) == 1 and out.stride(-1) == 1
        assert B.stride(-1) == 1 and C.stride(-1) == 1
        for t in (A, D, dt_bias):
            assert t.shape == (nheads,) and t.is_contiguous()
        assert state_batch_indices.shape == (batch,)
        if batch == 0:
            return
        default_m, default_warps = _launch_config(dim, dstate)
        block_m = block_size_m or default_m
        pool32 = pool.view(torch.float32)
        grid = (triton.cdiv(dim, block_m), batch, nheads)
        with torch.cuda.device(x.device.index):
            _fp32_heads_state_update_kernel[grid](
                pool,
                pool32,
                x,
                dt,
                dt_bias,
                A,
                D,
                B,
                C,
                out,
                self.head_offset,
                self.head_is_fp32,
                state_batch_indices,
                pool.stride(0),
                pool32.stride(0),
                x.stride(0),
                x.stride(1),
                dt.stride(0),
                dt.stride(1),
                B.stride(0),
                B.stride(1),
                C.stride(0),
                C.stride(1),
                out.stride(0),
                out.stride(1),
                pad_slot_id,
                DIM=dim,
                DSTATE=dstate,
                HEADS_PER_GROUP=nheads // ngroups,
                DT_SOFTPLUS=dt_softplus,
                BLOCK_SIZE_M=block_m,
                num_warps=num_warps or default_warps,
            )
