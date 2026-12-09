# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Host dispatch of the SM120 chunked gated delta rule over packed fp32 states: the
V-split x2 kernel or FlashInfer's fully fused one, whichever a fitted cost model says
finishes the step's grid first.

This began as the SM120 branch of FlashInfer's ``flashinfer.chunk_gated_delta_rule``
(``gdn_prefill``, flashinfer-ai/flashinfer commit 69ff11fc4954396d98326656dc85debd2223f637,
Apache-2.0) for ``use_cp="auto"``. It no longer takes that branch's context-parallel (CP)
route. At this target's 48 heads on an RTX PRO 6000 (188 SMs), V-split x2 beat CP on
every single sequence measured (kernel time, cold L2):

* 4096 tokens: 0.267 vs 0.362 ms.
* 8192 tokens: 0.518 vs 0.655 ms.
* 16384 tokens: 1.020 vs 1.159 ms.

The best CP segment lengths found (0.576 ms at 8192, 1.053 ms at 16384) do not catch
up either. FlashInfer's heuristic picks CP only for a single sequence on a GDDR card
(``N * heads * 3 < SMs``).
"""

from __future__ import annotations

import functools
import heapq

import torch
from flashinfer.utils import get_device_sm_count

from ._fi_delta_rule_sm120 import run as _run_delta_rule

#: Fitted CTA durations on RTX PRO 6000 in microseconds: (per CTA, per 64-token chunk of
#: its sequence). Setup: 48 v heads with 128 x 128 fp32 states, cold L2. A fully fused
#: CTA owns one (sequence, head) and all 128 value rows of its state; a V-split x2 CTA
#: owns 64 of them, so it loads and stores half the state (about half the fixed cost).
#: The fit covers 36 batches of 1-21 sequences, 1-8192 tokens each and at most 8192 in
#: all. Relative RMS error on the kernel time: 4.8 % (fused) and 7.6 % (V-split); 3.3 %
#: and 2.5 % over the 31 batches of 2048 tokens or more. It picks the faster kernel in
#: all 36 batches, and in 35 of 36 when each is left out of the fit. The miss is 8
#: one-token contexts: 65 vs 53 us.
FUSED_CTA_US = (19.3, 5.61)
VSPLIT_CTA_US = (8.8, 4.19)


def makespan_us(
    seqlens: tuple[int, ...], ctas_per_seq: int, cta_us: tuple[float, float], num_sms: int
) -> float:
    """When the last CTA of a sequence-major grid finishes: one CTA per SM, each started
    on the first SM to free up, in launch order (list scheduling, as the block
    scheduler hands out a grid)."""
    per_cta, per_chunk = cta_us
    free = [(0.0, num_sms)]  # (when a group of SMs frees up, how many)
    end = 0.0
    for n in seqlens:
        duration = per_cta + per_chunk * -(-n // 64)
        need = ctas_per_seq
        while need:
            t, sms = heapq.heappop(free)
            take = min(sms, need)
            if sms > take:
                heapq.heappush(free, (t, sms - take))
            heapq.heappush(free, (t + duration, take))
            end = max(end, t + duration)
            need -= take
    return end


@functools.lru_cache(maxsize=4096)
def plan(seqlens: tuple[int, ...], num_sab_heads: int, num_sms: int) -> str:
    """Which kernel a call runs: ``"vsplit"`` or ``"fused"``. Pure host logic, cached per
    step shape (every GDN layer of a step asks with the same arguments).

    V-split x2 needs one sequence's doubled grid to fit in a wave (``2 * heads <= SMs``).
    When it does, the kernel with the shorter modeled makespan runs. Measured kernel
    times (ms):

    * One long sequence leaves most SMs idle under the fully fused kernel's ``heads``
      CTAs, so V-split wins: 8192 tokens, 0.518 vs 0.707.
    * V-split also wins while the doubled grid still fits a wave or one sequence
      dominates: [6144, 2048], 0.410 vs 0.547; [8128, 2], 0.520 vs 0.712.
    * When several sequences are of similar length, the doubled grid spills into a
      second wave and the fully fused kernel wins: [4096, 4096], 0.378 vs 0.549;
      [2048] x 4, 0.408 vs 0.438.
    """
    if 2 * num_sab_heads > num_sms:
        return "fused"
    vsplit = makespan_us(seqlens, 2 * num_sab_heads, VSPLIT_CTA_US, num_sms)
    fused = makespan_us(seqlens, num_sab_heads, FUSED_CTA_US, num_sms)
    return "vsplit" if vsplit < fused else "fused"


def chunk_gated_delta_rule_sm120(
    o: torch.Tensor,
    final_state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    seqlens: tuple[int, ...],
) -> None:
    """Writes ``o`` ``[T, HV, V]`` and ``final_state`` ``[N, HV, V, K]`` fp32. Inputs:

    * packed contiguous q/k/v ``[T, H, D]``;
    * linear-space ``alpha`` and ``beta`` ``[T, HV]`` fp32;
    * ``initial_state`` ``[N, HV, V, K]`` fp32;
    * int64 ``cu_seqlens`` ``[N + 1]``;
    * ``seqlens``, the N lengths on the host (``cu_seqlens``' differences), which
      choose the kernel.
    """
    route = plan(tuple(seqlens), max(q.shape[1], v.shape[1]), get_device_sm_count(q.device))
    _run_delta_rule(
        o,
        final_state,
        q,
        k,
        v,
        initial_state,
        alpha,
        beta,
        cu_seqlens.to(torch.int64),
        scale,
        vsplit=route == "vsplit",
    )
