# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention of the 16 attention layers on the target's own kernels
(``native_ops.attention_sm120``, built from ``csrc/attentionSm120Op.cpp``).

It takes the fused ``[Q | K | V]`` rows ``qkv_gemma_rmsnorm_rope_gate`` wrote (RoPE and the
q/k norms applied) and, for one engine step:

* context rows: K/V appended to the fp8 paged cache and Q quantized to fp8 (TensorRT-LLM's
  exported ``invokeQKVPreprocessing``), then the target's SM120 e4m3 head-256 causal
  paged-KV flash kernel (``csrc/fmha``: base-2 softmax, last q-tile split along KV for 1-3
  contexts, and on request the leading q-tiles left unwritten);
* generation rows: the new token's K/V appended, then the target's XQA decode kernel
  (``csrc/xqa``, compiled ahead of time) with the multi-block count capped at one CTA wave
  and the shared-prefix pass from ``shared_prefix_min_batch`` requests.

``attention_sm120_verify`` is the MTP verify step's: each request's ``p`` draft-chain rows
appended as single-token sequences, then one XQA launch built with SPEC_DEC
(``csrc/xqaSpecDecSm120.cu``) that attends a request's ``p`` rows together, so its KV is read
once per request instead of once per row. Its KV split count follows the (padded) batch: one
CTA wave while that splits each request at least 8 ways (a batch of up to 5), else 4 waves, so
one long context does not bound the call (``TRTLLM_Q27_VERIFY_SPLIT`` overrides it: ``wave``,
``w<k>``, ``min<k>`` or ``<k>``). ``verify_rows_x`` derives its per-row arguments from
the per-request ones. A mixed step (contexts beside verify chains) makes two calls over the
same step: ``attention_sm120`` over the context rows and the contexts' slices of the step's
arrays, then ``attention_sm120_verify`` over the chains and the generation requests' slices
(views: the op reads each array from its first element).

``AttentionSm120Buffers`` owns the op's workspace and its semaphores (zeroed once, kept for
the life of the KV cache binding: the decode kernel leaves them at zero).
"""

from __future__ import annotations

import torch

from ... import native_ops


class AttentionSm120Buffers:
    """The op's workspace for up to ``max_tokens`` context tokens and ``max_seqs`` sequences
    per step, and its semaphores; with ``spec_width`` > 1 also the verify step's causal masks."""

    def __init__(
        self, max_tokens: int, max_seqs: int, device: torch.device, spec_width: int = 1
    ) -> None:
        self.max_tokens = max_tokens
        self.max_seqs = max_seqs
        self.workspace = torch.empty(
            native_ops.attention_sm120_workspace_bytes(max_tokens, max_seqs),
            dtype=torch.uint8,
            device=device,
        )
        self.semaphores = torch.zeros(
            native_ops.attention_sm120_semaphore_words(max_seqs), dtype=torch.int32, device=device
        )
        # attention_sm120_verify's packed causal bits by chain length p <= spec_width,
        # request-major: row r * p + t attends the chain's tokens 0..t.
        self.spec_masks = {}
        for p in range(2, spec_width + 1):
            t = torch.arange(max_seqs, dtype=torch.int32) % p
            bits = torch.bitwise_left_shift(torch.ones_like(t), t + 1) - 1
            self.spec_masks[p] = bits.to(device=device, dtype=torch.int32)


def attention_sm120(
    qkv: torch.Tensor,
    output: torch.Tensor,
    *,
    num_contexts: int,
    num_ctx_tokens: int,
    sequence_length: torch.Tensor,
    host_past_key_value_lengths: torch.Tensor,
    context_lengths: torch.Tensor,
    host_context_lengths: torch.Tensor,
    kv_cache_block_offsets: torch.Tensor,
    host_kv_cache_pool_pointers: torch.Tensor,
    host_kv_cache_pool_mapping: torch.Tensor,
    layer_idx: int,
    tokens_per_block: int,
    max_seq_len: int,
    kv_scale_orig_quant: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    buffers: AttentionSm120Buffers,
    q_scaling: float,
    skip_leading_q_tiles: bool,
    shared_prefix_min_batch: int,
) -> None:
    """Write the attention of ``qkv`` ([tokens, 8192] bf16) into ``output`` ([tokens, 6144])."""
    native_ops.attention_sm120(
        qkv,
        output,
        num_contexts,
        num_ctx_tokens,
        sequence_length,
        host_past_key_value_lengths,
        context_lengths,
        host_context_lengths,
        kv_cache_block_offsets,
        host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping,
        layer_idx,
        tokens_per_block,
        max_seq_len,
        kv_scale_orig_quant,
        kv_scale_quant_orig,
        buffers.workspace,
        buffers.max_tokens,
        buffers.max_seqs,
        buffers.semaphores,
        q_scaling,
        skip_leading_q_tiles,
        shared_prefix_min_batch,
    )


def attention_sm120_verify(
    qkv: torch.Tensor,
    output: torch.Tensor,
    *,
    q_seq_len: int,
    sequence_length_x: torch.Tensor,
    kv_cache_block_offsets_x: torch.Tensor,
    sequence_length: torch.Tensor,
    host_past_key_value_lengths: torch.Tensor,
    kv_cache_block_offsets: torch.Tensor,
    host_kv_cache_pool_pointers: torch.Tensor,
    host_kv_cache_pool_mapping: torch.Tensor,
    layer_idx: int,
    tokens_per_block: int,
    max_seq_len: int,
    kv_scale_orig_quant: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    buffers: AttentionSm120Buffers,
    q_scaling: float,
) -> None:
    """The verify step's attention: ``qkv`` holds ``n`` chains of ``q_seq_len`` rows,
    request-major. Row ``r * p + t``'s K/V is appended at ``sequence_length_x[r * p + t] - 1``
    through ``kv_cache_block_offsets_x`` (one table row per query row); the attention reads
    request ``r``'s ``sequence_length[r]`` keys through ``kv_cache_block_offsets`` (one table row
    per request; ``host_past_key_value_lengths`` is its host copy)."""
    spec_mask = buffers.spec_masks.get(q_seq_len)
    assert spec_mask is not None, f"the buffers hold no causal mask for {q_seq_len}-token chains"
    native_ops.attention_sm120_verify(
        qkv,
        output,
        q_seq_len,
        sequence_length_x,
        kv_cache_block_offsets_x,
        sequence_length,
        host_past_key_value_lengths,
        kv_cache_block_offsets,
        host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping,
        layer_idx,
        tokens_per_block,
        max_seq_len,
        kv_scale_orig_quant,
        kv_scale_quant_orig,
        buffers.workspace,
        buffers.max_tokens,
        buffers.max_seqs,
        buffers.semaphores,
        spec_mask,
        q_scaling,
    )


def verify_rows_x(
    sequence_length: torch.Tensor, kv_cache_block_offsets: torch.Tensor, q_seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``attention_sm120_verify``'s per-row arguments for ``n`` chains of ``q_seq_len`` rows:
    ``sequence_length_x`` (row ``r * p + t`` is a single-token sequence of
    ``sequence_length[r] - (p - 1 - t)`` tokens) and ``kv_cache_block_offsets_x`` (request
    ``r``'s page table once per row), from the requests' ``sequence_length`` ``[n]`` (int32) and
    ``kv_cache_block_offsets`` ``[pools, n, 2, max_blocks]``, either of them a view."""
    p = q_seq_len
    back = torch.arange(p - 1, -1, -1, dtype=torch.int32, device=sequence_length.device)
    seq_x = (sequence_length[:, None] - back).reshape(-1)
    return seq_x, kv_cache_block_offsets.repeat_interleave(p, dim=1)
