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
"""Host dispatch of the SM120 chunked gated delta rule over packed fp32 states. Three
kernels: the target's fused GDN prefill core, FlashInfer's V-split x2 kernel and its
fully fused one. A fitted cost model of each says which finishes the step first.

The FlashInfer side began as the SM120 branch of FlashInfer's
``flashinfer.chunk_gated_delta_rule`` (``gdn_prefill``, flashinfer-ai/flashinfer commit
69ff11fc4954396d98326656dc85debd2223f637, Apache-2.0) for ``use_cp="auto"``. It no
longer takes that branch's context-parallel (CP) route. At this target's 48 heads on an
RTX PRO 6000 (188 SMs), V-split x2 beat CP on every single sequence measured (kernel
time, cold L2):

* 4096 tokens: 0.267 vs 0.362 ms.
* 8192 tokens: 0.518 vs 0.655 ms.
* 16384 tokens: 1.020 vs 1.159 ms.

The best CP segment lengths found (0.576 ms at 8192, 1.053 ms at 16384) do not catch
up either. FlashInfer's heuristic picks CP only for a single sequence on a GDDR card
(``N * heads * 3 < SMs``).

The core (``native_ops.gdn_prefill_core``, ``csrc/gdnPrefillCoreSm120.cu``) is one
persistent kernel with one CTA per SM, built for this checkpoint's 16 key and 48 value
heads of 128:

* 96 state CTAs (value head x half of the value rows) keep their states in registers
  and step through the chunks of all sequences in order.
* The other SMs' aux CTAs compute each chunk's state-independent operands ahead of them
  and hand them over through an operand ring in L2.

A step's chunks are serial on the state CTAs, so the core takes one long context, or
one that dominates the step, much faster than FlashInfer (8192 tokens: 0.400 vs 0.520
ms, cold L2). Contexts of similar length run in parallel under FlashInfer, which then
wins.
"""

from __future__ import annotations

import functools
import heapq

import torch
from flashinfer.utils import get_device_sm_count

from ... import native_ops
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

#: The core's kernel time on RTX PRO 6000 in microseconds, cold L2: (per call, per 64-token
#: chunk of the step, per sequence after the first). Least squares over 38 batches of 1-64
#: sequences and 1-32768 tokens: relative RMS error 2.1 % over the 28 batches of 32 chunks
#: or more (max 5.0 %); shorter batches it overestimates, by up to 65 % on one token, where
#: V-split is faster anyway. With FlashInfer's two models above, the plan picks the fastest
#: of the three kernels in 37 of the 38 batches, also when each is left out of the fit. The
#: miss is V-split's for [256] x 4 (95 vs 88 us fully fused). A ``C * ceil(log2 N)`` term for
#: the core's binary search over the sequences per chunk adds nothing to that.
CORE_US = (39.9, 2.88, 2.36)
#: The core's shapes: key heads, value heads, head dim (keys and values).
CORE_HEADS = (16, 48, 128)
#: Sequences per core call (its chunk table is in shared memory).
CORE_MAX_SEQS = 512
#: SMs the core needs: its 96 state CTAs and enough aux CTAs to keep them fed. On 188 SMs
#: with fewer aux CTAs launched, 8192 tokens took 398 us with 92, 80 or 74 of them, then
#: 421 us with 64, 473 with 56 and 543 with 48.
CORE_MIN_SMS = 96 + 74
#: Chunk slots of the core's operand ring (about 1.9 MiB each, in L2).
CORE_RING = 8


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


def core_us(seqlens: tuple[int, ...]) -> float:
    """The core's modeled kernel time: a fixed cost, then every chunk of the step in turn on
    the state CTAs, and a cost per change of sequence (the states' loads and stores)."""
    per_call, per_chunk, per_sequence = CORE_US
    chunks = sum(-(-n // 64) for n in seqlens)
    return per_call + per_chunk * chunks + per_sequence * (len(seqlens) - 1)


@functools.lru_cache(maxsize=4096)
def plan(seqlens: tuple[int, ...], num_sab_heads: int, num_sms: int, core: bool = False) -> str:
    """Which kernel a call runs: ``"core"``, ``"vsplit"`` or ``"fused"``. Pure host logic,
    cached per step shape (every GDN layer of a step asks with the same arguments).

    ``core`` says the call has the core's shapes (``CORE_HEADS``). The core is a candidate
    when it also has at least ``CORE_MIN_SMS`` SMs and 1 to ``CORE_MAX_SEQS`` sequences, not
    all empty. V-split x2 is a candidate when one sequence's doubled grid fits in a wave
    (``2 * heads <= SMs``). The candidate with the shortest modeled kernel time runs. Measured
    kernel times, cold L2 (ms; core / V-split / fully fused):

    * One long sequence leaves most SMs idle under the fully fused kernel's ``heads``
      CTAs. V-split halves that, and the core runs on all SMs: 8192 tokens, 0.400 / 0.520
      / 0.692. Short ones are V-split's: 1024 tokens, 0.089 / 0.083 / 0.109.
    * The core also wins while one sequence dominates the step: [8000, 127, 64, 1], 0.429
      / 0.522 / 0.685.
    * FlashInfer runs sequences in parallel, the core in series. So for several sequences
      of similar length V-split or the fully fused kernel wins: [4000, 2000, 1000, 1000],
      0.407 / 0.355 / 0.374; [4096, 4096], 0.417 / 0.549 / 0.365.
    """
    times = {"fused": makespan_us(seqlens, num_sab_heads, FUSED_CTA_US, num_sms)}
    if 2 * num_sab_heads <= num_sms:
        times["vsplit"] = makespan_us(seqlens, 2 * num_sab_heads, VSPLIT_CTA_US, num_sms)
    if core and num_sms >= CORE_MIN_SMS and 1 <= len(seqlens) <= CORE_MAX_SEQS and any(seqlens):
        times["core"] = core_us(seqlens)
    return min(times, key=times.get)


@functools.lru_cache(maxsize=None)
def _core_workspace(device: torch.device) -> torch.Tensor:
    """The core's operand ring on ``device`` (``CORE_RING`` slots, about 15 MiB), allocated
    by the first call that takes the core and kept for the process. Any contents: the core
    resets the ring's flags itself. Calls share it, so they must run one at a time."""
    return torch.empty(
        native_ops.gdn_prefill_core_workspace_bytes(CORE_RING), dtype=torch.uint8, device=device
    )


def chunk_gated_delta_rule_sm120(
    o: torch.Tensor,
    final_state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    seqlens: tuple[int, ...],
) -> None:
    """Writes ``o`` ``[T, HV, V]`` and ``final_state`` ``[N, HV, V, K]`` fp32. Inputs:

    * packed contiguous q/k/v ``[T, H, D]``;
    * contiguous log-space ``g`` and ``beta`` ``[T, HV]`` fp32 (FlashInfer's kernels take
      ``exp(g)``, computed here; the core takes ``g``);
    * ``initial_state`` ``[N, HV, V, K]`` fp32;
    * int64 ``cu_seqlens`` ``[N + 1]``;
    * ``seqlens``, the N lengths on the host (``cu_seqlens``' differences), which
      choose the kernel.

    All 16-byte aligned (the core checks; FlashInfer's TMA needs it).
    """
    core = (q.shape[1], v.shape[1], q.shape[2]) == CORE_HEADS and v.shape[2] == CORE_HEADS[2]
    route = plan(tuple(seqlens), max(q.shape[1], v.shape[1]), get_device_sm_count(q.device), core)
    cu_seqlens = cu_seqlens.to(torch.int64)
    if route == "core":
        native_ops.gdn_prefill_core(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            final_state,
            cu_seqlens,
            o,
            _core_workspace(q.device),
            CORE_RING,
            scale,
        )
        return
    _run_delta_rule(
        o,
        final_state,
        q,
        k,
        v,
        initial_state,
        torch.exp(g),
        beta,
        cu_seqlens,
        scale,
        vsplit=route == "vsplit",
    )
