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
"""FP8 paged context attention on SM120 with FlashInfer's CuTe DSL TMA prefill kernel.

On SM120 the native op runs FP8-KV context attention on fmha_v2's E4M3 kernels, whose only
head-dim-128 tile is 64 x 32. FlashInfer's ``sm120_fmha_fp8_paged_prefill`` runs 128 x 128 Q / KV
tiles fed by a TMA K / V pipeline: four requests of 2k queries over a 34k-token KV with 32 Q and
2 KV heads (Nemotron-3.5 Lightning prefill) take 5.9 ms instead of 10.3 ms on an RTX PRO 6000.

The library serves only the context phase; FmhaManager pairs it with the library that serves the
generation rows of a mixed batch. QKV preprocessing (RoPE, FP8 KV-cache append, FP8 Q quantized
with the shared KV scale) and postprocessing are the native op's, as for PrimsTSFmha.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from importlib.metadata import version
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._utils import get_sm_version, torch_dtype_to_binding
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
from .utils import get_bmm1_scale, get_kv_page_offset, get_multi_processor_count_for_device

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )

# The fastest Q / KV tiles at the 32k-prefix prefill shape above.
_Q_TILE = 128
_KV_TILE = 128
_MIN_CUTLASS_DSL_VERSION = (4, 7, 0)


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for part in text.split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


@functools.cache
def _load_prefill_kernel() -> Optional[Callable[..., None]]:
    """FlashInfer's SM120 FP8 paged prefill entry point, or None where it cannot run."""
    try:
        if _version_tuple(version("nvidia-cutlass-dsl")) < _MIN_CUTLASS_DSL_VERSION:
            raise RuntimeError("nvidia-cutlass-dsl>=4.7.0 is required")
        from flashinfer.attention.cute_dsl.sm120_fmha import sm120_fmha_fp8_paged_prefill
    except Exception as error:  # noqa: BLE001 - availability probes must fail closed
        logger.debug(f"Sm120Fp8PrefillFmha is unavailable: {error}")
        return None
    return sm120_fmha_fp8_paged_prefill


@functools.cache
def _can_implement(
    out_dtype: torch.dtype, num_heads: int, num_kv_heads: int, head_dim: int, page_size: int
) -> bool:
    """Whether the kernel's paged path supports the layer's heads, head size and page size."""
    try:
        import cutlass
        from flashinfer.cute_dsl.attention.fmha.sm120 import (
            SM120FusedMultiHeadAttentionFP8ForwardTMA,
        )

        out_ct = {torch.float16: cutlass.Float16, torch.bfloat16: cutlass.BFloat16}[out_dtype]
        return bool(
            SM120FusedMultiHeadAttentionFP8ForwardTMA.can_implement_paged(
                cutlass.Float8E4M3FN,
                out_ct,
                q_shape=(1, 1, num_heads, head_dim),
                k_shape=(1, 1, num_kv_heads, head_dim),
                num_tokens_per_page=page_size,
                kv_tile=_KV_TILE,
                q_tile=_Q_TILE,
            )
        )
    except Exception as error:  # noqa: BLE001 - availability probes must fail closed
        logger.debug(f"Sm120Fp8PrefillFmha cannot check its kernel configuration: {error}")
        return False


@triton.jit
def _zero_page_tails_kernel(
    k_ptr,
    v_ptr,
    page_stride,
    block_tables_ptr,
    block_table_stride,
    kv_lens_ptr,
    PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    kv_len = tl.load(kv_lens_ptr + seq)
    used = kv_len % PAGE
    if used != 0:
        page = tl.load(block_tables_ptr + seq.to(tl.int64) * block_table_stride + kv_len // PAGE)
        rows = tl.arange(0, PAGE)[:, None]
        cols = tl.arange(0, HEAD_DIM)[None, :]
        offsets = page.to(tl.int64) * page_stride + (head * PAGE + rows) * HEAD_DIM + cols
        mask = (rows >= used) & (cols < HEAD_DIM)
        zeros = tl.zeros((PAGE, HEAD_DIM), dtype=tl.uint8)
        tl.store(k_ptr + offsets, zeros, mask=mask)
        tl.store(v_ptr + offsets, zeros, mask=mask)


def zero_page_tails(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
) -> None:
    """Zero the slots past each sequence's last token in its last K and V page.

    The kernel reads whole pages and gives the slots past a sequence's end zero probability, but
    P @ V multiplies their V by that zero, which is zero only for finite V: a reused page keeps the
    finite K / V of its last owner, while a never-written one may hold any byte, NaN included.
    The last page of a context sequence is its own (this step appends its last token there), and
    the sequence overwrites these slots with its next tokens.
    """
    _, num_kv_heads, page_size, head_dim = k_cache.shape
    if v_cache.shape != k_cache.shape or v_cache.stride() != k_cache.stride():
        raise ValueError("K and V page views must have the same shape and strides.")
    _zero_page_tails_kernel[(kv_lens.shape[0], num_kv_heads)](
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        k_cache.stride(0),
        block_tables,
        block_tables.stride(0),
        kv_lens,
        PAGE=page_size,
        HEAD_DIM=head_dim,
        num_warps=4,
    )


def sm120_fp8_paged_prefill(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    output: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    max_q_len: int,
    sm_scale: float,
    v_scale: float,
) -> None:
    """Causal FP8 paged attention of each sequence's last queries over its KV.

    Args:
        query: [num_tokens, num_heads, head_dim] FP8 E4M3, the sequences' queries packed.
        k_cache, v_cache: [num_pages, num_kv_heads, page_size, head_dim] FP8 E4M3 page views.
        output: [num_tokens, num_heads, head_dim] FP16 / BF16, written.
        block_tables: [batch, >= max pages] int32 with contiguous rows; page ``i`` of sequence
            ``b`` is ``k_cache[block_tables[b, i]]`` and ``v_cache[block_tables[b, i]]``.
        kv_lens: [batch] int32 KV lengths, cached plus new tokens; a sequence's queries are its
            last tokens (bottom-right aligned causal mask).
        cu_q_lens: [batch + 1] int32 query offsets.
        max_q_len: Host bound of the query lengths (sizes the launch grid).
        sm_scale: Softmax scale including the Q and K dequantization scales.
        v_scale: V dequantization (and output) scale.
    """
    kernel = _load_prefill_kernel()
    if kernel is None:
        raise RuntimeError("FlashInfer's SM120 FP8 paged prefill kernel is unavailable.")
    zero_page_tails(k_cache, v_cache, block_tables, kv_lens)
    kernel(
        query,
        k_cache,
        v_cache,
        output,
        block_tables,
        kv_lens,
        cu_q_lens,
        is_causal=True,
        sm_scale=sm_scale,
        max_seqlen_q=max_q_len,
        kv_tile=_KV_TILE,
        q_tile=_Q_TILE,
        v_scale=v_scale,
    )


def _page_table_rows(block_tables: torch.Tensor, batch_size: int) -> torch.Tensor:
    """The K-page rows of the preprocessing's [batch, 2, max_blocks] table, with contiguous rows.

    A row of the contiguous [batch, 2 * max_blocks] view starts with the sequence's K pages, all
    the kernel reads, so no copy is needed.
    """
    rows = block_tables[:batch_size]
    if rows.is_contiguous():
        return rows.view(batch_size, -1)
    return rows[:, 0, :].contiguous()


@fmha_lib("sm120_fp8_prefill")
class Sm120Fp8PrefillFmha(PhasedFmha):
    """FP8 KV-cache context attention on SM120 through FlashInfer's TMA prefill kernel."""

    SUPPORTED_DTYPES = frozenset({torch.float16, torch.bfloat16})

    def __init__(self, attn: "TrtllmAttention") -> None:
        super().__init__(attn)
        self._kv_page_offset_cache: dict[tuple[int, int], int] = {}
        self._multi_processor_count: Optional[int] = None
        # Host (sm_scale, v_scale) of the layer's static KV scales, read once in eager warmup.
        self._host_scales: Optional[tuple[float, float]] = None
        self._host_scales_key: Optional[tuple[int, ...]] = None

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if get_sm_version() != 120:
            return False
        if attn.is_mla_enable:
            return False
        if not QuantMode(attn.quant_mode).has_fp8_kv_cache():
            return False
        if attn.num_heads <= 0 or attn.num_kv_heads <= 0 or attn.num_heads % attn.num_kv_heads:
            return False
        missing_ops = PrimsTSFmha._missing_fused_nanobind_ops()
        if missing_ops:
            logger.debug(f"Sm120Fp8PrefillFmha is unavailable: missing nanobind ops {missing_ops}.")
            return False
        return _load_prefill_kernel() is not None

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
        if phase == FmhaPhase.GENERATION:
            return False
        input_type = forward_args.attention_input_type
        has_context = metadata.num_contexts > 0 and input_type != AttentionInputType.generation_only
        has_generation = (
            metadata.num_generations > 0 and input_type != AttentionInputType.context_only
        )
        # Generation rows go to another library, which only a phased selection pairs it with.
        if not has_context or (phase is None and has_generation):
            return False
        reason = self._unsupported_reason(q, k, v, metadata, forward_args)
        if reason is not None:
            logger.debug(f"Sm120Fp8PrefillFmha does not support the request: {reason}")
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
        # Only context rows reach this library (see _is_supported), so linear speculative decoding
        # (MTP, Eagle) leaves its work unchanged.
        policy_reason = get_paged_kv_policy_unsupported_reason(
            attn, meta, allow_fp8_kv_cache=True, allow_spec_decoding=True
        )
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
        if (attn.attention_chunk_size or 0) != 0:
            return "chunked attention is not supported."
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
        if (
            metadata.num_contexts <= 0
            or forward_args.attention_input_type == AttentionInputType.generation_only
        ):
            return
        layout = thop.get_trtllm_gen_context_workspace_layout(
            q.dtype,
            int(metadata.num_contexts),
            int(metadata.num_ctx_tokens),
            self.attn.num_heads,
            self.attn.head_dim,
            self.attn.rope_dim,
            True,
            True,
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
        self,
        fwd: AttentionForwardArgs,
        bmm1_scale: torch.Tensor,
        bmm2_scale: torch.Tensor,
    ) -> tuple[float, float]:
        """The kernel's host (sm_scale, v_scale): the preprocessing's device BMM1 / BMM2 scales.

        They depend only on the layer's static KV scales, so they are read (one synchronization)
        on the first call, in eager warmup, and again only if the scale tensor is replaced.
        """
        source = fwd.kv_scale_quant_orig
        key = (source.data_ptr(), source._version)
        if self._host_scales is None or key != self._host_scales_key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "SM120 FP8 prefill scales must be read before CUDA graph capture."
                )
            scales = torch.stack((bmm1_scale.reshape(-1)[0], bmm2_scale.reshape(-1)[0])).tolist()
            self._host_scales = (float(scales[0]), float(scales[1]))
            self._host_scales_key = key
        return self._host_scales

    @torch.compiler.disable
    def run_context(self, params: FmhaParams) -> None:
        if params.qkv_input is None or params.output is None:
            raise RuntimeError("Sm120Fp8PrefillFmha requires QKV input and an output buffer.")
        if params.sequence_lengths is None or params.context_lengths is None:
            raise RuntimeError("Sm120Fp8PrefillFmha requires sequence and context lengths.")
        if self._multi_processor_count is None:
            raise RuntimeError("Sm120Fp8PrefillFmha workspace was not prepared.")
        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        rope_params = attn.rope_params
        attention_chunk_size = attn.attention_chunk_size or 0
        (
            q_processed,
            kv_pool,
            block_tables,
            _kv_scale_pool,
            bmm1_scale,
            bmm2_scale,
            fmha_workspace,
            cu_q_seqlens,
            _cu_kv_seqlens,
            _max_q_len,
            _max_kv_len,
            _window_left,
        ) = thop.trtllm_gen_context_preprocess(
            params.qkv_input,
            params.workspace,
            params.sequence_lengths,
            params.context_lengths,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            fwd.out_scale,
            attn.rotary_inv_freq,
            attn.rotary_cos_sin,
            fwd.mrope_rotary_cos_sin,
            attn.local_layer_idx,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            params.tokens_per_block,
            fwd.mask_type,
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
            attention_chunk_size,
            True,
            True,
            False,
            self._multi_processor_count,
            params.total_num_blocks,
            params.kv_factor,
            True,
            fwd.cross_kv,
            False,
            skip_fmha_workspace=True,
        )
        if fmha_workspace.numel() != 0:
            raise RuntimeError("Context preprocessing returned an FMHA workspace.")
        if kv_pool is None or block_tables is None:
            raise RuntimeError("Context preprocessing did not return the KV pool and page table.")
        kv_page_offset = get_kv_page_offset(
            attn, meta, params.seq_offset, cache=self._kv_page_offset_cache
        )
        if kv_page_offset is None:
            raise RuntimeError(
                "Sm120Fp8PrefillFmha could not resolve the K-to-V page displacement."
            )
        k_cache, v_cache = PrimsTSFmha._standard_kv_views(kv_pool, kv_page_offset)
        if k_cache.dtype != torch.float8_e4m3fn:
            k_cache = k_cache.view(torch.float8_e4m3fn)
            v_cache = v_cache.view(torch.float8_e4m3fn)
        batch_size = params.batch_size
        num_tokens = params.num_tokens
        num_q_elements = num_tokens * attn.num_heads * attn.head_dim
        # The preprocessing packs the FP8 queries at the front of a model-dtype buffer.
        query = (
            q_processed.view(torch.uint8)
            .reshape(-1)[:num_q_elements]
            .view(torch.float8_e4m3fn)
            .view(num_tokens, attn.num_heads, attn.head_dim)
        )
        sm_scale, v_scale = self._get_host_scales(fwd, bmm1_scale, bmm2_scale)
        # This step's query lengths, host side: the launch grid's bound.
        q_lens = meta.seq_lens
        max_q_len = (
            int(q_lens[:batch_size].max())
            if q_lens is not None and q_lens.device.type == "cpu"
            else int(params.input_seq_length)
        )
        sm120_fp8_paged_prefill(
            query,
            k_cache,
            v_cache,
            params.output.view(num_tokens, attn.num_heads, attn.head_dim),
            _page_table_rows(block_tables, batch_size),
            params.sequence_lengths[:batch_size],
            cu_q_seqlens[: batch_size + 1],
            max_q_len,
            sm_scale,
            v_scale,
        )
        thop.trtllm_gen_context_postprocess(
            params.qkv_input,
            params.workspace,
            params.sequence_lengths,
            params.context_lengths,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            fwd.out_scale,
            attn.rotary_cos_sin,
            fwd.mrope_rotary_cos_sin,
            attn.local_layer_idx,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            params.tokens_per_block,
            fwd.mask_type,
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
            True,
            True,
            False,
            attention_chunk_size,
            self._multi_processor_count,
            skip_fmha_workspace=True,
        )


__all__ = ["Sm120Fp8PrefillFmha", "sm120_fp8_paged_prefill", "zero_page_tails"]
