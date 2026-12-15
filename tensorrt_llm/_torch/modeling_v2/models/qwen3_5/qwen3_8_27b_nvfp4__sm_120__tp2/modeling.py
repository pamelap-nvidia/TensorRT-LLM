# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: Qwen3.8-27B-NVFP4 / sm_120 / tp2 — self-contained modeling code.

A dense Qwen3.5 Gated-DeltaNet hybrid: 64 decoder layers, every fourth a gated
full-attention layer (24 q / 4 kv heads of 256, a sigmoid output gate interleaved with q
per head, interleaved mRoPE over a quarter of each head), the rest Gated-DeltaNet layers
(16 key / 48 value heads of 128, a width-4 causal conv), each followed by a dense SwiGLU
MLP of 17408. The core holds the weights `weights.py` declares and the copies it derives;
`PrefillTarget` (any batch with context rows, run eagerly or as a breakable prefill CUDA
graph) and `DecodeTarget` (generation-only, captured in the engine's decode CUDA graphs) run
a step over it, passing every argument to every op at the call site.

**Tensor parallelism over two GPUs.** This target is the tp1 target's code with each of the
two ranks holding half of every layer: 12 q / 2 kv attention heads, 8 key / 24 value
Gated-DeltaNet heads and 8704 of the MLP's 17408 intermediate columns (`weights.py` slices
the checkpoint per rank). A layer's attention or Gated-DeltaNet output projection and its MLP
down projection each leave a partial sum, which one NCCL all-reduce sums over the two ranks
before the residual add and norm (on PCIe every TensorRT-LLM all-reduce strategy is NCCL).
The embedding, the norms, the lm_head and the drafter's lm_head are replicated: every rank
computes the full logits, on kernels chosen by the row count alone (never by a rank's own
tuning), so both ranks select the same tokens.

**Every projection is routed by the step's row count** (the CUDA-graph-padded batch at
decode, all tokens of a prefill or mixed step). The FP8 checkpoint projections run on
load-time NVFP4 copies (`weights.derive`): a CUDA-core W4A16 GEMV at the fewest rows, a
W4A16 Marlin GEMM (BF16 split-K reduce up to 16 rows, FP32 above) up to their cap, and a
W4A4 GEMM above it, whose activation the producer quantizes in its own epilogue where it
can (the GDN gated norm, the attention output gate, the post-attention norm). The NVFP4
MLP runs a SwiGLU-epilogue gate_up GEMM from 41 rows. The thresholds are the
`_ROWS` constants below; each one is a measured crossover on this GPU (188 SMs), not a
capacity.

**Engine settings the target serves** (`routing.py` declines others): an fp8-e4m3 paged
KV cache (`kv_cache_config.dtype='fp8'`) and the quantized recurrent-state pool
(`kv_cache_config.mamba_ssm_cache_dtype='int8'`: per slot `[48, 260, 128]` int8 bytes, 128
rows of int16 codes (two byte rows each) plus four rows of fp32 row scales), on the V2 hybrid
cache manager; MTP-Eagle one-model speculation (the engine's MTP worker around this target,
verify steps of 1 + draft_len rows per request; the drafter's lm_head over a token subset, its
MLP on NVFP4 copies and, in its first draft pass, on one row per request); prefill steps run
eagerly or, under `prefill_cuda_graph_backend: breakable`, as breakable CUDA graphs
(`piecewise` would torch.compile the model, which the target does not implement).

**Breakable prefill CUDA graph.** The engine captures the core's `forward` (the body, not the
shell) once per `prefill_capture_num_tokens` bucket, pads a step with context rows up to the
nearest bucket and replays the graph without calling the body. Whatever a step reads from the
host is therefore read in `begin_step`, which the shell calls before every forward:
`PrefillTarget.prepare` keeps it in one `_PrefillStep`. The prefill body is row-wise over the
`T` rows it is handed and routes every projection by `T`; the two parts that read the step's
batch are breaks (`catalog/graph/eager_on_graph`) that run eagerly between the captured
segments: each attention layer's KV-cache append and attention (`_attention_core`) and each
Gated-DeltaNet layer's conv and recurrence (`_gdn_core`), each writing rows `[:n]` of a fixed
output and zeroing rows `[n:]`. A padded step routes as its bucket, so its projections can
take the path of a larger row count than the eager step would.

**Attention** runs on the target's own op (`ops/attention/attention_sm120`, `csrc/`): the
engine's KV-cache append, then the target's context FMHA (base-2 softmax, last q-tile KV
split, and on the final layer of a prefill step the leading q-tiles skipped when only each
context's last row is read) and its XQA decode kernel (multi-block count capped at one CTA
wave, shared-prefix (cascade) pass from batch 8 with FP8 prefix math). A decode-graph verify
step runs the XQA kernel built with SPEC_DEC: one CTA holds a request's 1 + draft_len rows of
one KV head, so its KV is read once per step. Once one CTA wave would split a request's KV
fewer than 8 ways (a batch above 5), the launch splits it over 4 waves instead, so that one long
context does not bound the call. A mixed step under speculation runs the same SPEC_DEC launch
over its generation requests' verify rows, after the context FMHA over the context rows alone.
The drafter's attention in its first draft pass runs on the same op as a target layer's (its K/V
to its own pages): the context FMHA on a step with context rows, in about half the time of the
engine's fmha_v2, and the verify step's SPEC_DEC launch on a decode step, where the engine's XQA
tiles the 4 x 6 rows of a KV head in two 16-row blocks.

**The final layer of a long prefill step** (eager, at least 2048 rows, some context rows)
runs its output gate, o_proj, post-attention norm, MLP and final norm only on the rows the
logits processor reads; every op on those rows routes and tunes as the full step. The rows
are bitwise those of an unsliced step except where a W4A4 GEMM's tuned tactic is cuBLASLt,
whose algorithm choice depends on the row count (see `ops/gemm/nvfp4_gemm_sm120`).

Numerics relative to the built-in model: the FP8 projections run NVFP4 copies of their
weights; attention reads an fp8 KV cache; the recurrent state is int16 rows; the context
softmax is base-2 `ex2.approx`; the cascade prefix pass runs FP8 Q/P. The accuracy gate in
`tests/integration/defs/accuracy/modeling_v2/qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/test_accuracy.py`
certifies the whole.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata, RopeParams
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp2.ops.activation.fused_sigmoid_mul_inplace import (  # noqa: E501
    fused_sigmoid_mul_inplace,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp2.ops.norm.flashinfer_gemma_rmsnorm import (  # noqa: E501
    flashinfer_gemma_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp2.ops.norm.rms_norm_gated_token_major import (  # noqa: E501
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp2.ops.ssm.reset_recurrent_state_rows import (  # noqa: E501
    reset_recurrent_state_rows,
)
from tensorrt_llm._torch.models.modeling_speculative import (
    MTPForCausalLM,
    SpecDecOneEngineForCausalLM,
    _slice_spec_position_ids,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.config_utils import SSMStatePoolGeometry
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import _stack_state_views
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative import get_spec_worker, should_use_separate_draft_kv_cache
from tensorrt_llm._torch.speculative.kept_rows import DraftKeptRows
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

from . import draft_vocab as _draft_vocab
from . import weights as _weights
from .cache_manager import Qwen3827BSm120Tp2CacheManager
from .ops.activation.sigmoid_mul_nvfp4 import sigmoid_mul_nvfp4
from .ops.activation.silu_mul_nvfp4_permuted import silu_mul_nvfp4_permuted
from .ops.attention.attention_sm120 import (
    AttentionSm120Buffers,
    attention_sm120,
    attention_sm120_verify,
    verify_rows_x,
)
from .ops.attention.qkv_gemma_rmsnorm_rope_gate import qkv_gemma_rmsnorm_rope_gate
from .ops.embedding.masked_embedding_gather import masked_embedding_gather
from .ops.gemm.fp8_per_tensor_mm import fp8_per_tensor_mm
from .ops.gemm.marlin_nvfp4_w4a16 import marlin_nvfp4_w4a16
from .ops.gemm.nvfp4_gate_up_swiglu_nvfp4 import nvfp4_gate_up_swiglu_nvfp4
from .ops.gemm.nvfp4_gemm_sm120 import nvfp4_gemm_sm120
from .ops.gemm.nvfp4_w4a16_gemv import nvfp4_w4a16_gemv
from .ops.gemm.nvfp4_w4a16_gemv_conv import nvfp4_w4a16_gemv_conv
from .ops.gemm.small_n_bf16_gemv import small_n_bf16_gemv
from .ops.norm.flashinfer_gemma_fused_add_rmsnorm import flashinfer_gemma_fused_add_rmsnorm
from .ops.norm.gemma_add_rmsnorm_1row import gemma_add_rmsnorm_1row
from .ops.norm.gemma_add_rmsnorm_early_trigger import gemma_add_rmsnorm_early_trigger
from .ops.norm.gemma_add_rmsnorm_nvfp4 import gemma_add_rmsnorm_nvfp4
from .ops.norm.rms_norm_gated_nvfp4 import rms_norm_gated_nvfp4
from .ops.quantization import _nvfp4_recipes as _recipes
from .ops.ssm._gdn_replay import gdn_replay, gdn_replay_layers, gdn_verify_save, replay_buffers
from .ops.ssm._gdn_verify import conv_snapshots, conv_verify, gdn_verify
from .ops.ssm.causal_conv1d_update import causal_conv1d_update
from .ops.ssm.flashinfer_chunk_gated_delta_rule_q8 import flashinfer_chunk_gated_delta_rule_q8
from .ops.ssm.gdn_decode_t1 import gdn_decode_t1
from .ops.ssm.gdn_decode_t1_gated_norm import gdn_decode_t1_gated_norm
from .ops.ssm.gdn_prefill_onepass import gdn_prefill_onepass
from .state_pool import state_pool_geometry

_SM = (12, 0)
#: The tensor-parallel size this target is built for.
_TP = 2

# ----------------------------------------------------------------- routing ---
# Each `*_ROWS` constant is a dispatch threshold over the step's row count, measured on
# this GPU; none is a buffer size.


class _ProjectionRows(NamedTuple):
    """Up to `gemv` rows: the CUDA-core W4A16 GEMV; up to `marlin` rows: W4A16 Marlin;
    above: the W4A4 copy."""

    gemv: int
    marlin: int


_PROJECTION_ROWS = {
    "qkvz": _ProjectionRows(gemv=3, marlin=32),
    "out": _ProjectionRows(gemv=3, marlin=32),
    "qkv": _ProjectionRows(gemv=2, marlin=64),
    "o": _ProjectionRows(gemv=3, marlin=32),
}
#: Marlin reduces its split-K partials in FP32 (each output rounded once) from here.
_MARLIN_FP32_REDUCE_MIN_ROWS = 17
#: The target Marlin GEMM's launch tables for this checkpoint's projection shapes.
_MARLIN_LAUNCH_HINT = 1
#: A pure-decode in_proj_qkvz GEMV also runs the conv step in its epilogue up to here.
_GDN_CONV_FUSED_MAX_ROWS = 3
#: The decode recurrence with the gated RMS norm folded in, rows [min, max].
_T1_NORM_MIN_ROWS, _T1_NORM_MAX_ROWS = 5, 32
#: in_proj_ba (N = 96) on the small-N GEMV up to here, cuBLAS above.
_BA_GEMV_MAX_ROWS = 16
#: Eager steps of at least this many rows run in_proj_ba on the aux stream beside qkvz.
_BA_FORK_MIN_ROWS = 2048
#: gate_up as the SwiGLU-epilogue GEMM from here; its tile by rows below.
_SWIGLU_EPILOGUE_MIN_ROWS = 41
#: The post-attention norm emits gate_up's NVFP4 input at these rows.
_POST_NORM_NVFP4_ROWS = ((33, 112), (129, None))
#: The one-row-per-CTA gemma add+RMSNorm at these rows.
_ONE_ROW_NORM_ROWS = (16, 128)
#: The next layer's input norm triggers its dependents early up to here.
_EARLY_TRIGGER_MAX_ROWS = 32
#: lm_head on its checkpoint W4A4 (FP32 logits) from here, Marlin W4A16 below.
_LM_HEAD_W4A4_MIN_ROWS = 56
#: tp2: the replicated lm_head stays on Marlin's stock dispatcher at every row count. Its W4A4
#: GEMM takes the tactic each rank's AutoTuner picks, and two tactics may round the logits
#: differently, so the ranks could select different tokens.
_LM_HEAD_W4A4_ON_TP = False
#: The final layer runs everything after attention on the read rows only from here.
_ROW_SLICE_MIN_ROWS = 2048
#: The context FMHA's q-tile height (the skipped-leading-tiles predicate counts them).
_FMHA_Q_TILE = 64
#: The shared-prefix (cascade) XQA decode from this batch size.
_XQA_SHARED_PREFIX_MIN_BATCH = 8
#: The verify step's attention (DecodeTarget._attention): "specdec", one XQA SPEC_DEC launch
#: attending each request's p rows together (its KV read once); "copies", the decode kernel over
#: n * p single-token sequences (its KV read by p CTAs).
_VERIFY_ATTN = os.environ.get("TRTLLM_Q27_VERIFY_ATTN", "specdec")
assert _VERIFY_ATTN in ("specdec", "copies"), f"TRTLLM_Q27_VERIFY_ATTN={_VERIFY_ATTN!r}"
#: ... and the "copies" path's shared-prefix pass (0: never; see DecodeTarget._attention).
_VERIFY_SHARED_PREFIX_MIN_BATCH = int(os.environ.get("TRTLLM_Q27_VERIFY_CASCADE_MIN_BATCH", "0"))
#: The verify step's GDN conv (`_verify_gdn`): "fused", one launch per layer for the window
#: snapshots, the p conv steps and the window advance (`conv_verify`); "split", the snapshot
#: kernel then p single-token `causal_conv1d_update` launches. Bitwise equal.
_VERIFY_CONV = os.environ.get("TRTLLM_Q27_VERIFY_CONV", "fused")
assert _VERIFY_CONV in ("fused", "split"), f"TRTLLM_Q27_VERIFY_CONV={_VERIFY_CONV!r}"
#: A mixed step's verify rows (PrefillTarget._attention_core): "specdec", the verify step's
#: SPEC_DEC launch after the context FMHA over the context rows alone; "fmha", the context FMHA
#: over them as p-row chunked contexts beside the real ones, where each chain streams its
#: request's whole KV through a q-tile of a few rows and keeps the batch off the TMA kernel.
_MIXED_VERIFY_ATTN = os.environ.get("TRTLLM_Q27_MIXED_VERIFY_ATTN", "specdec")
assert _MIXED_VERIFY_ATTN in ("specdec", "fmha"), (
    f"TRTLLM_Q27_MIXED_VERIFY_ATTN={_MIXED_VERIFY_ATTN!r}"
)

#: Recurrent-state pool slot id the kernels skip.
_PAD_SLOT_ID = -1
#: NVFP4 elements per scale factor.
_SF_VEC = 16

#: q_scaling of the attention call (the softmax scale is 1 / (sqrt(head_size) * q_scaling)).
_Q_SCALING = 1.0


_MAMBA_FIELDS = (
    "state_indices",
    "has_initial_states",
    "has_initial_states_cpu",
    "query_start_loc",
    "query_start_loc_long",
)


def _in_rows(rows: int, ranges) -> bool:
    return any(rows >= lo and (hi is None or rows <= hi) for lo, hi in ranges)


def _swiglu_tile(rows: int) -> int:
    """The SwiGLU-epilogue GEMM's tile: 128x128x256 over the lower half of M up to 64
    rows (2), 128x128x256 up to 447 (1), 256x128x128 from 448 (0)."""
    if rows <= 64:
        return 2
    return 1 if rows < 448 else 0


def _step_args(md: TrtllmAttentionMetadata, num_contexts: int, num_ctx_tokens: int) -> dict:
    """The attention op's batch state: engine-owned persistent buffers refreshed in place,
    and the step's host ints."""
    return dict(
        num_contexts=num_contexts,
        num_ctx_tokens=num_ctx_tokens,
        sequence_length=md.kv_lens_cuda_runtime,
        host_past_key_value_lengths=md.kv_lens_runtime,
        context_lengths=md.prompt_lens_cuda_runtime,
        host_context_lengths=md.prompt_lens_cpu_runtime,
        kv_cache_block_offsets=md.kv_cache_block_offsets,
        host_kv_cache_pool_pointers=md.host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping=md.host_kv_cache_pool_mapping,
        tokens_per_block=md.tokens_per_block,
        # No sliding window: the full admitted length on every attention layer.
        max_seq_len=md.max_seq_len,
    )


def _on_manager(args: dict, md, seqs: slice | None = None) -> dict:
    """The attention op's arguments `args` on `md`'s current KV cache manager: its page table
    (rows `seqs` of it), pool pointers and mapping, and page size; the lengths are kept. The draft
    loop swaps a separate draft KV cache's into the metadata (`draft_kv_cache_context`)."""
    offsets = md.kv_cache_block_offsets
    return dict(
        args,
        kv_cache_block_offsets=offsets if seqs is None else offsets[:, seqs],
        host_kv_cache_pool_pointers=md.host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping=md.host_kv_cache_pool_mapping,
        tokens_per_block=md.tokens_per_block,
    )


def _draft_pool_offset(cm, target_cm, layer: int | None, max_seq_len: int) -> int | None:
    """The drafter attention layer's pool offset in a separate draft KV cache `cm`, when the
    target's op reads its pages as it reads the target's (`target_cm`): the same KV dtype, no
    sliding window, no high-precision page table; else None."""
    offsets = getattr(cm, "layer_offsets", None)
    if layer is None or not offsets or layer not in offsets:
        return None
    idx = offsets[layer]
    if (
        getattr(cm, "dtype", None) != getattr(target_cm, "dtype", None)
        or getattr(cm, "mixed_precision_high_layers", None)
        or cm.max_attention_window_vec[idx] not in (None, max_seq_len)
    ):
        return None
    logger.info_once(
        f"qwen3_5 target: drafter attention layer {layer} at pool offset {idx} of the draft KV cache",
        key="q27_draft_attn_pool_separate",
    )
    return idx


class _Bound(NamedTuple):
    """One KV cache manager's views: attention pool offsets by layer and the GDN pools."""

    cm: object
    pool_idx: dict
    conv: dict
    ssm: dict
    attn_buffers: AttentionSm120Buffers
    # Speculation only: the manager's per-step recurrent snapshots by GDN layer, `[batch, steps,
    # ...]`; the verify step writes the state after each of its tokens there and the manager's
    # `update_mamba_states` promotes the accepted one.
    int_ssm: dict | None = None
    int_conv: dict | None = None
    # ... or, when the manager replays (`GDNConvSnapshotState`), the verify tokens' saved raw
    # inputs by GDN layer (`replay_buffers`) that `_replay_gdn` folds into the pool at acceptance.
    saved: dict | None = None


class _Layer(NamedTuple):
    """One decoder layer's weight views and scalars (`w` is `core.w`, `c` `core.copies`)."""

    i: int
    is_attn: bool
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    next_norm: torch.Tensor  # the next layer's input norm, or the final norm
    is_last: bool


# --------------------------------------------------------------- the core ---


class Qwen3827BTp2ModelingV2(DecoderModel):
    def __init__(self, model_config: ModelConfig, composite_config: PretrainedConfig):
        """`composite_config` is the checkpoint's composite config; the text tower adopted
        as `model_config.pretrained_config` carries no vision half."""
        super().__init__(model_config)
        cfg = model_config.pretrained_config

        # This target IS this geometry — assert, never adapt.
        assert torch.cuda.get_device_capability() == _SM, (
            f"target certified on sm_{_SM[0]}{_SM[1]}, running on "
            f"sm_{''.join(map(str, torch.cuda.get_device_capability()))}"
        )
        mapping = model_config.mapping
        assert mapping.tp_size == _TP and mapping.pp_size == 1, "tp2 target"
        assert not mapping.enable_attention_dp, "tp2 target"
        self.tp_size = mapping.tp_size
        self.tp_rank = mapping.tp_rank
        # Sums each layer's two partial outputs over the TP group. Not a submodule (no state);
        # NCCL returns the same sum on both ranks.
        self._all_reduce = (
            AllReduce(mapping=mapping, strategy=AllReduceStrategy.NCCL, dtype=torch.bfloat16),
        )
        assert model_config.torch_dtype == torch.bfloat16, model_config.torch_dtype
        self.spec_config = getattr(model_config, "spec_config", None)
        # Verify width of a generation request: its last accepted token plus the drafts.
        self.spec_width = 1 + self.spec_config.max_draft_len if self.spec_config is not None else 1
        self._p = 1  # this step's verify width (`begin_step`)
        # The built-in drafter's view of the target: the embedding and the aux streams.
        self.embed_tokens = _EmbedTokens(self)
        self.aux_stream_dict = {
            AuxStreamType.Attention: torch.cuda.Stream(),
            AuxStreamType.MoeShared: torch.cuda.Stream(),
            AuxStreamType.MoeSharedGate: torch.cuda.Stream(),
        }
        assert not cfg.tie_word_embeddings, "untied lm_head"
        assert not cfg.attention_bias, "no q/k/v/o bias"
        assert cfg.hidden_act == "silu", "SwiGLU over a silu gate"
        assert getattr(cfg, "attn_output_gate", True), "the gated-attention assembly"

        self.num_layers = cfg.num_hidden_layers
        self.hidden = cfg.hidden_size
        self.vocab = cfg.vocab_size
        self.eps = cfg.rms_norm_eps

        layer_types = list(cfg.layer_types)
        assert len(layer_types) == self.num_layers
        assert set(layer_types) <= {"full_attention", "linear_attention"}, set(layer_types)
        self.is_attn = [t == "full_attention" for t in layer_types]
        interval = cfg.full_attention_interval
        assert self.is_attn == [i % interval == interval - 1 for i in range(self.num_layers)], (
            "layer_types disagrees with full_attention_interval"
        )
        assert self.is_attn[-1], "the final layer is a full-attention layer"
        self.attn_layers = [i for i, a in enumerate(self.is_attn) if a]
        self.gdn_layers = [i for i, a in enumerate(self.is_attn) if not a]

        # ---- gated attention --------------------------------------------
        # This rank's half of the heads.
        assert cfg.num_attention_heads % _TP == 0 and cfg.num_key_value_heads % _TP == 0
        self.heads_q = cfg.num_attention_heads // _TP
        self.heads_kv = cfg.num_key_value_heads // _TP
        self.head_dim = cfg.head_dim
        self.q_width = self.heads_q * self.head_dim
        self.kv_width = self.heads_kv * self.head_dim
        # q_proj interleaves q and the output gate per head.
        self.qkv_rows = 2 * self.q_width + 2 * self.kv_width

        # ---- RoPE: interleaved mRoPE over a quarter of each head ---------
        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None)
        assert isinstance(rope, dict), rope
        self.mrope_section = tuple(rope["mrope_section"])
        assert rope.get("mrope_interleaved", False), "interleaved mRoPE"
        partial = float(rope.get("partial_rotary_factor", cfg.partial_rotary_factor))
        self.rotary_dim = int(self.head_dim * partial)
        assert sum(self.mrope_section) * 2 == self.rotary_dim, (self.mrope_section, self.rotary_dim)
        self._rope_params = _rope_params(cfg)

        # ---- Gated-DeltaNet ---------------------------------------------
        # This rank's half of the heads; value head i reads key head i // (num_v / num_k), so
        # each rank's contiguous halves pair up.
        assert cfg.linear_num_key_heads % _TP == 0 and cfg.linear_num_value_heads % _TP == 0
        self.num_k_heads = cfg.linear_num_key_heads // _TP
        self.num_v_heads = cfg.linear_num_value_heads // _TP
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        assert self.head_k_dim == self.head_v_dim == 128, "the T1 kernels' head width"
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel = cfg.linear_conv_kernel_dim
        assert self.conv_kernel == 4, "the fused conv steps' width"

        assert cfg.intermediate_size % _TP == 0
        self.inter = cfg.intermediate_size // _TP

        self.w = _weights.MODEL_WEIGHTS.declare(_weights.MODEL_WEIGHTS.dims(self))
        self.copies: dict | None = None
        self.vision_config = getattr(composite_config, "vision_config", None)

        # in_proj_ba runs beside in_proj_qkvz on its own stream.
        self.aux_stream = torch.cuda.Stream()
        self.events = (torch.cuda.Event(), torch.cuda.Event())

        self._bound: _Bound | None = None
        # The drafter's attention layer (`_build_drafter`): its first draft pass runs on this
        # target's op (`draft_attention`).
        self.draft_attn_layer: int | None = None
        self._binds = 0
        self._replay_all = None  # (A_log, dt_bias, pools, saved) stacked by GDN layer
        self._prefill: PrefillTarget | None = None
        self._decode: DecodeTarget | None = None
        self._step_begun = False
        self._cos_sin: torch.Tensor | None = None
        self.kv_scale_orig_quant: torch.Tensor | None = None
        self.kv_scale_quant_orig: torch.Tensor | None = None
        self._derived = False

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """Sum a layer's partial output `[rows, hidden]` over the TP group."""
        return self._all_reduce[0](x)

    def post_load_weights(self) -> None:
        """Derive what the targets read, then build them, now that the weights are real.

        Runs once: the loader calls every module's hook and the shell calls this one too,
        and `derive` frees the FP8 bytes it reads."""
        if self._derived:
            return
        self._derived = True
        _weights.MODEL_WEIGHTS.derive(self)
        device = self.w["embed"].device
        self._cos_sin = (
            self._rope_params.create_rope_const_params(interleave=False)[1]
            .reshape(self._rope_params.max_positions, 2, -1)
            .to(device)
        )
        self.kv_scale_quant_orig = torch.ones(1, dtype=torch.float32, device=device)
        self.kv_scale_orig_quant = 1.0 / self.kv_scale_quant_orig
        layers = []
        for i in range(self.num_layers):
            last = i == self.num_layers - 1
            layers.append(
                _Layer(
                    i=i,
                    is_attn=self.is_attn[i],
                    in_norm=self.w[f"l{i}_in_norm"],
                    post_norm=self.w[f"l{i}_post_norm"],
                    next_norm=self.w["norm"] if last else self.w[f"l{i + 1}_in_norm"],
                    is_last=last,
                )
            )
        self.layers_view = layers
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    # ------------------------------------------------------------ binding ---

    def _bind_cache_manager(self, md) -> None:
        """Bind to one KV cache manager: check the contract, take every pool view.

        Called once per manager: capacity estimation builds a throwaway manager and then
        the real one on the same module, and a view held across the swap dangles."""
        cm = md.kv_cache_manager
        assert cm is not None, "a paged KV cache is required"
        assert not (self._binds and torch.cuda.is_current_stream_capturing()), (
            "the KV cache manager changed during CUDA graph capture"
        )
        self._binds += 1
        pool_idx = {i: cm.layer_offsets[i] for i in self.attn_layers}
        draft = self.draft_attn_layer
        if draft is not None and draft in cm.layer_offsets:
            # The drafter's pages, when they are in this manager (no separate draft cache).
            pool_idx[draft] = cm.layer_offsets[draft]
            logger.info_once(
                f"qwen3_5 target: drafter attention layer {draft} at pool offset {pool_idx[draft]}",
                key="q27_draft_attn_pool",
            )
        windows = cm.max_attention_window_vec
        assert {windows[off] for off in pool_idx.values()} <= {None, md.max_seq_len}, (
            "a sliding window is not implemented here"
        )
        mm = md.mamba_metadata
        assert mm is not None and mm is not False, (
            "attn_metadata.mamba_metadata is absent: no recurrent-state pool was allocated"
        )
        missing = [name for name in _MAMBA_FIELDS if not hasattr(mm, name)]
        assert not missing, f"mamba metadata fields missing: {missing}"
        for name in ("get_conv_states", "get_ssm_states", "layer_offsets"):
            assert hasattr(cm, name), f"{type(cm).__name__} has no {name}"
        # The prefill writes only each chunk's final state: an in-forward snapshot would
        # commit staging rows nothing wrote (see cache_manager.py).
        assert getattr(cm, "inforward_snapshot_rows", 0) == 0, (
            f"{type(cm).__name__} plans in-forward recurrent-state snapshots, which this "
            "target does not implement"
        )
        conv = {i: cm.get_conv_states(i) for i in self.gdn_layers}
        ssm = {i: cm.get_ssm_states(i) for i in self.gdn_layers}
        ssm0 = ssm[self.gdn_layers[0]]
        expected_geometry = state_pool_geometry(self.head_v_dim, self.head_k_dim)
        assert getattr(cm, "ssm_state_pool_geometry", None) == expected_geometry, (
            "the cache manager's recurrent-state encoding differs from the target declaration"
        )
        assert ssm0.dtype == expected_geometry.dtype and tuple(ssm0.shape[1:]) == (
            self.num_v_heads,
            *expected_geometry.shape,
        ), (
            f"the recurrent pool is {ssm0.dtype} {tuple(ssm0.shape)}; this target reads the "
            "int16-row layout in an int8-typed pool (mamba_ssm_cache_dtype='int8')"
        )
        conv0 = conv[self.gdn_layers[0]]
        assert conv0.dtype == torch.bfloat16 and tuple(conv0.shape[1:]) == (
            self.conv_dim,
            self.conv_kernel - 1,
        ), (conv0.dtype, tuple(conv0.shape))
        assert md.effective_beam_width == 1 and md.cache_indirection is None, (
            "beam search is not implemented"
        )
        assert not md.is_cross, "cross attention is not implemented"
        attn_buffers = AttentionSm120Buffers(
            max_tokens=md.max_num_tokens,
            # the verify step's attention runs one sequence per (request, draft position)
            max_seqs=(md.max_num_sequences or md.max_num_requests) * self.spec_width,
            device=self.w["embed"].device,
            spec_width=self.spec_width,
        )
        int_ssm = int_conv = saved = None
        if self.spec_config is not None:
            for name in ("is_speculative", "mamba_layer_cache"):
                assert hasattr(cm, name), f"{type(cm).__name__} has no {name}"
            assert cm.is_speculative(), (
                f"{type(cm).__name__} allocated no per-step recurrent buffers for speculation"
            )
            caches = {i: cm.mamba_layer_cache(i) for i in self.gdn_layers}
            int_conv = {i: c.intermediate_conv_window for i, c in caches.items()}
            g0 = self.gdn_layers[0]
            assert int_conv[g0] is not None, (
                "the cache manager runs the cached-replay verify path; this target writes per-step "
                "snapshots: start the server with TRTLLM_USE_GDN_REPLAY=0"
            )
            assert (
                int_conv[g0].dtype == conv0.dtype
                and tuple(int_conv[g0].shape[2:]) == tuple(conv0.shape[1:])
                and int_conv[g0].shape[1] >= self.spec_width
            ), (int_conv[g0].dtype, tuple(int_conv[g0].shape), tuple(conv0.shape))
            if getattr(cm, "replays_recurrent_state", False):
                # The verify saves each token's raw inputs; acceptance replays the accepted ones,
                # every layer in one launch where the manager's pools sit at a constant stride.
                stacked = replay_buffers(
                    int_conv[g0].shape[0],
                    self.spec_width,
                    self.num_k_heads,
                    self.num_v_heads,
                    self.head_k_dim,
                    self.head_v_dim,
                    ssm0.device,
                    layers=len(self.gdn_layers),
                )
                saved = {i: tuple(t[j] for t in stacked) for j, i in enumerate(self.gdn_layers)}
                pools = _stack_state_views([ssm[i] for i in self.gdn_layers])
                self._replay_all = None
                if pools is not None:
                    with torch.no_grad():
                        self._replay_all = (
                            torch.stack(
                                [self.w[f"l{i}_A_log"] for i in self.gdn_layers]
                            ).contiguous(),
                            torch.stack(
                                [self.w[f"l{i}_dt_bias"] for i in self.gdn_layers]
                            ).contiguous(),
                            pools,
                            stacked,
                        )
                logger.info(
                    f"qwen3_5 target: GDN replay over {len(self.gdn_layers)} layers "
                    f"{'in one launch' if pools is not None else 'one launch per layer'}"
                )
                cm.register_recurrent_replay(self._replay_gdn)
            else:
                int_ssm = {i: c.intermediate_ssm for i, c in caches.items()}
                assert int_ssm[g0] is not None, (
                    f"{type(cm).__name__} keeps neither per-step recurrent snapshots nor a replay"
                )
                assert (
                    int_ssm[g0].dtype == ssm0.dtype
                    and tuple(int_ssm[g0].shape[2:]) == tuple(ssm0.shape[1:])
                    and int_ssm[g0].shape[1] >= self.spec_width
                ), (int_ssm[g0].dtype, tuple(int_ssm[g0].shape), tuple(ssm0.shape))
        self._bound = _Bound(cm, pool_idx, conv, ssm, attn_buffers, int_ssm, int_conv, saved)

    def _replay_gdn(self, batch) -> None:
        """The recurrent half of `update_mamba_states` (`GDNConvSnapshotState.update`): fold
        each generation request's first `batch.num_accepted_tokens` verify tokens, saved by
        this step's `_verify_gdn`, into its pool slot. Bitwise the snapshot the stock state
        would promote."""
        n = batch.num_generations
        if n == 0:
            return
        if self._replay_all is not None:
            A_log, dt_bias, pools, stacked = self._replay_all
            gdn_replay_layers(
                A_log,
                dt_bias,
                pools,
                batch.destination_state_indices,
                batch.num_accepted_tokens,
                stacked,
                n,
                self._p,
                self.num_k_heads,
                self.head_k_dim,
            )
            return
        bound = self._bound
        for i in self.gdn_layers:
            gdn_replay(
                self.w[f"l{i}_A_log"],
                self.w[f"l{i}_dt_bias"],
                bound.ssm[i],
                batch.destination_state_indices,
                batch.num_accepted_tokens,
                bound.saved[i],
                n,
                self._p,
                self.num_k_heads,
                self.head_k_dim,
            )

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def draft_attention(self, qkv: torch.Tensor, attn_metadata) -> torch.Tensor | None:
        """The drafter's attention in draft step 0 on this target's op, by the step's target:
        `PrefillTarget.draft_attention` with context rows, `DecodeTarget.draft_attention` on a
        decode step. None before the weights are loaded, or where the target declines."""
        if self._prefill is None or self._decode is None:
            return None
        return self._select_target(attn_metadata).draft_attention(qkv, attn_metadata)

    def begin_step(
        self,
        attn_metadata,
        input_ids,
        position_ids,
        inputs_embeds,
        lora_params,
        return_context_logits,
        spec_metadata=None,
    ) -> None:
        """Check what holds for every step, bind the cache manager, choose the target and
        let it prepare the step's host-side state.

        The shell calls it before `forward`, on every step: a breakable prefill CUDA graph
        captures `forward` and replays it without calling it, so whatever a step reads from
        the host is read here."""
        assert self._prefill is not None and self._decode is not None, (
            "load_weights must run before forward"
        )
        assert isinstance(attn_metadata, TrtllmAttentionMetadata)
        assert lora_params is None, "LoRA is not implemented by this target"
        assert position_ids is not None and position_ids.dim() == 3, (
            "the mRoPE position layout [3, 1, T] is required"
        )
        assert (input_ids is None) != (inputs_embeds is None), (
            "exactly one of input_ids and inputs_embeds"
        )
        if self._bound is None or attn_metadata.kv_cache_manager is not self._bound.cm:
            self._bind_cache_manager(attn_metadata)
        assert (spec_metadata is not None) == (self.spec_config is not None), (
            "spec_metadata must arrive exactly when a speculative_config is set"
        )
        # Every generation request carries its last accepted token and the drafts of the step.
        self._p = 1 if spec_metadata is None else 1 + int(spec_metadata.runtime_draft_len)
        assert self._p <= self.spec_width, (self._p, self.spec_width)
        target = self._select_target(attn_metadata)
        if target is self._prefill:
            # The activation rows: the batch's, or the prefill CUDA graph bucket they were
            # padded to.
            rows = (input_ids if input_ids is not None else inputs_embeds).shape[0]
            target.prepare(attn_metadata, return_context_logits, self._p, physical_tokens=rows)
        else:
            target.prepare(attn_metadata, return_context_logits, self._p)
        self._step_begun = True

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        **kwargs,
    ):
        assert self._step_begun, "the shell calls begin_step before every forward"
        self._step_begun = False
        return self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )


def _rope_params(cfg) -> RopeParams:
    """The rope constants the built-in Qwen3.5 attention builds: `RopeParams.from_config`
    on the text config with its scaling marked mRoPE (as the composite model does)."""
    import copy

    text = copy.deepcopy(cfg)
    scaling = dict(getattr(text, "rope_scaling", None) or getattr(text, "rope_parameters", {}))
    scaling["type"] = "mrope"
    text.rope_scaling = scaling
    return RopeParams.from_config(text)


# --------------------------------------------------- shared block pieces ---


def _project(core, tag: str, i: int, x: torch.Tensor, rows: int) -> torch.Tensor:
    """One FP8-checkpoint projection over bf16 `x`, routed by the step's `rows`."""
    route = _PROJECTION_ROWS[tag]
    copies = core.copies
    g = copies.get(f"l{i}_{tag}_gv")  # absent under speculation (`weights.derive`)
    if rows <= route.gemv and g is not None:
        return nvfp4_w4a16_gemv(x, g.weight, g.weight_sf, g.global_scale)
    if rows <= route.marlin:
        return _marlin(copies[f"l{i}_{tag}_mw"], x, rows)
    a4 = copies[f"l{i}_{tag}_a4"]
    xq, xsf = fp4_quantize(x, a4.act_global, _SF_VEC, False)
    return _w4a4(a4, xq, xsf, rows, torch.bfloat16)


def _marlin(m, x: torch.Tensor, rows: int, launch_hint: int = _MARLIN_LAUNCH_HINT) -> torch.Tensor:
    mode = 2 if rows >= _MARLIN_FP32_REDUCE_MIN_ROWS else 0
    return marlin_nvfp4_w4a16(
        x, m.weight, m.weight_scale, m.weight_global_scale, m.size_n, m.size_k, mode, launch_hint
    )


def _w4a4(a4, xq: torch.Tensor, xsf: torch.Tensor, rows: int, out_dtype) -> torch.Tensor:
    return nvfp4_gemm_sm120(xq, a4.weight, xsf, a4.weight_sf, a4.alpha, out_dtype, rows)


def _qkv(core, i: int, x: torch.Tensor, rows: int) -> torch.Tensor:
    """The attention input projection. Above Marlin's cap it is the W4A4 copy over every
    row of the weight, with the K/V columns (the KV-cache inputs) recomputed in FP8 from
    the checkpoint's own K/V rows."""
    if rows <= _PROJECTION_ROWS["qkv"].marlin:
        return _project(core, "qkv", i, x, rows)
    w = core.w
    out = _project(core, "qkv", i, x, rows)
    kv = fp8_per_tensor_mm(x, w[f"l{i}_qkv_w"], w[f"l{i}_qkv_is"], w[f"l{i}_qkv_ws"])
    out[:, 2 * core.q_width :].copy_(kv)
    return out


def _post_attention_norm(core, L: _Layer, x, residual, rows: int):
    """The post-attention gemma add+RMSNorm: `(h, residual)` where `h` is gate_up's input,
    NVFP4 `(fp4, sf)` where the norm's epilogue quantizes it, else bf16."""
    if _in_rows(rows, _POST_NORM_NVFP4_ROWS):
        fp4, sf, residual = gemma_add_rmsnorm_nvfp4(
            x, residual, L.post_norm, core.eps, core.w[f"l{L.i}_gate_up_is"]
        )
        return (fp4, sf), residual
    if _in_rows(rows, (_ONE_ROW_NORM_ROWS,)):
        return gemma_add_rmsnorm_1row(x, residual, L.post_norm, core.eps)
    return flashinfer_gemma_fused_add_rmsnorm(x, residual, L.post_norm, core.eps)


def _next_norm(core, L: _Layer, x, residual, rows: int):
    """The next layer's input norm (or the final norm after the last layer). The final norm
    routes by the rows it actually normalizes: on a row-sliced final layer, the read rows."""
    if L.is_last:
        rows = x.shape[0]
    elif rows <= _EARLY_TRIGGER_MAX_ROWS:
        return gemma_add_rmsnorm_early_trigger(x, residual, L.next_norm, core.eps)
    lo = _ONE_ROW_NORM_ROWS[0] if L.is_last else _EARLY_TRIGGER_MAX_ROWS + 1
    if lo <= rows <= _ONE_ROW_NORM_ROWS[1]:
        return gemma_add_rmsnorm_1row(x, residual, L.next_norm, core.eps)
    return flashinfer_gemma_fused_add_rmsnorm(x, residual, L.next_norm, core.eps)


def _mlp(core, i: int, h, rows: int) -> torch.Tensor:
    """The dense SwiGLU MLP. `h` is bf16 or NVFP4 `(fp4, sf)` from the norm's epilogue.
    gate_up rows are permuted at load for the SwiGLU-epilogue GEMM, which writes down's
    NVFP4 input; below its threshold (and while the AutoTuner tunes, so gate_up's buckets
    get tuned) gate_up runs alone and the permuted SwiGLU kernel quantizes."""
    w = core.w
    if isinstance(h, tuple):
        xq, xsf = h
    else:
        xq, xsf = fp4_quantize(h, w[f"l{i}_gate_up_is"], _SF_VEC, False)
    if rows >= _SWIGLU_EPILOGUE_MIN_ROWS and not AutoTuner.get().is_tuning_mode:
        dq, dsf = nvfp4_gate_up_swiglu_nvfp4(
            xq,
            w[f"l{i}_gate_up_w"],
            xsf,
            w[f"l{i}_gate_up_sf"],
            w[f"l{i}_gate_up_alpha"],
            w[f"l{i}_down_is"],
            _swiglu_tile(rows),
        )
    else:
        gate_up = nvfp4_gemm_sm120(
            xq,
            w[f"l{i}_gate_up_w"],
            xsf,
            w[f"l{i}_gate_up_sf"],
            w[f"l{i}_gate_up_alpha"],
            torch.bfloat16,
            rows,
        )
        dq, dsf = silu_mul_nvfp4_permuted(gate_up, w[f"l{i}_down_is"])
    return nvfp4_gemm_sm120(
        dq, w[f"l{i}_down_w"], dsf, w[f"l{i}_down_sf"], w[f"l{i}_down_alpha"], torch.bfloat16, rows
    )


def _attention_out(core, L: _Layer, attn_out, gate, rows: int) -> torch.Tensor:
    """The sigmoid output gate and o_proj. Where o_proj takes its W4A4 copy, the gate
    kernel quantizes for it."""
    i = L.i
    if rows > _PROJECTION_ROWS["o"].marlin:
        a4 = core.copies[f"l{i}_o_a4"]
        fp4, sf = sigmoid_mul_nvfp4(attn_out, gate, a4.act_global)
        return _w4a4(a4, fp4, sf, rows, torch.bfloat16)
    fused_sigmoid_mul_inplace(attn_out, gate)
    return _project(core, "o", i, attn_out, rows)


def _gdn_out(core, i: int, o, z, rows: int) -> torch.Tensor:
    """The gated RMS norm (norm before a SiLU gate) and out_proj. Where out_proj takes its
    W4A4 copy, the norm quantizes for it."""
    w = core.w
    o = o.reshape(-1, core.head_v_dim)
    if rows > _PROJECTION_ROWS["out"].marlin:
        a4 = core.copies[f"l{i}_out_a4"]
        fp4, sf = rms_norm_gated_nvfp4(
            o, z, w[f"l{i}_gnorm"], core.eps, a4.act_global, get_env_enable_pdl()
        )
        return _w4a4(a4, fp4, sf, rows, torch.bfloat16)
    y = rms_norm_gated_token_major(o, z, w[f"l{i}_gnorm"], core.eps)
    return _project(core, "out", i, y.view(-1, core.value_dim), rows)


def _ba(core, i: int, x: torch.Tensor, rows: int) -> torch.Tensor:
    """in_proj_ba (`[b ; a]`, N = 96) over bf16 `x`."""
    w = core.w[f"l{i}_ba_w"]
    if rows <= _BA_GEMV_MAX_ROWS:
        return small_n_bf16_gemv(x, w)
    return cublas_mm(x, w.t())


def _split_gdn(core, proj: torch.Tensor, ba: torch.Tensor):
    """q|k|v, z, a and b as column views: `in_proj_qkvz` is `[q | k | v | z]` and
    `in_proj_ba` `[b | a]`."""
    num_tokens = proj.shape[0]
    mixed_qkv = proj[:, : core.conv_dim]
    z = proj[:, core.conv_dim :].view(num_tokens, core.num_v_heads, core.head_v_dim)
    b = ba[:, : core.num_v_heads]
    a = ba[:, core.num_v_heads :]
    return mixed_qkv, z, a, b


def _qkv_views(core, mixed_qkv: torch.Tensor):
    """q, k `[1, T, H, K]` and v `[1, T, HV, V]`: views of the conv output's columns, heads
    packed, the projection's row stride kept."""
    t = mixed_qkv.shape[0]
    q, k, v = torch.split(mixed_qkv, [core.key_dim, core.key_dim, core.value_dim], 1)
    return (
        q.view(1, t, core.num_k_heads, core.head_k_dim),
        k.view(1, t, core.num_k_heads, core.head_k_dim),
        v.view(1, t, core.num_v_heads, core.head_v_dim),
    )


# ---------------------------------------------------------------- prefill ---


def _load_mtp_weights(layer: nn.Module, weights: dict) -> None:
    """Fill the built-in MTP layer (bf16, the modules' own `load_weights` for the fused
    projections) from the checkpoint's `mtp.*` tensors."""

    def g(key: str) -> torch.Tensor:
        assert f"mtp.{key}" in weights, f"checkpoint key missing: mtp.{key}"
        return _weights._materialize(weights[f"mtp.{key}"])

    def one(module, key: str) -> None:
        module.load_weights(weights=[{"weight": g(key)}])

    def fused(module, *keys: str) -> None:
        module.load_weights(weights=[{"weight": g(k)} for k in keys])

    def norm(module, key: str) -> None:
        src = g(key)
        module.weight.data.copy_(src.to(module.weight.device, module.weight.dtype))

    a = "layers.0.self_attn"
    fused(
        layer.self_attn.qkv_proj, f"{a}.q_proj.weight", f"{a}.k_proj.weight", f"{a}.v_proj.weight"
    )
    one(layer.self_attn.o_proj, f"{a}.o_proj.weight")
    norm(layer.self_attn.q_norm, f"{a}.q_norm.weight")
    norm(layer.self_attn.k_norm, f"{a}.k_norm.weight")
    m = "layers.0.mlp"
    fused(layer.mlp.mlp.gate_up_proj, f"{m}.gate_proj.weight", f"{m}.up_proj.weight")
    one(layer.mlp.mlp.down_proj, f"{m}.down_proj.weight")
    norm(layer.input_layernorm, "layers.0.input_layernorm.weight")
    norm(layer.post_attention_layernorm, "layers.0.post_attention_layernorm.weight")
    one(layer.fc, "fc.weight")
    norm(layer.pre_fc_norm_embedding, "pre_fc_norm_embedding.weight")
    norm(layer.pre_fc_norm_hidden, "pre_fc_norm_hidden.weight")
    norm(layer.shared_head.norm, "norm.weight")


class _EmbedTokens(nn.Module):
    """The target's embedding as the built-in drafter's `embed_tokens` (not a submodule)."""

    def __init__(self, core) -> None:
        super().__init__()
        self._core = (core,)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return masked_embedding_gather(input_ids, self._core[0].w["embed"])


def _verify_gdn(core, i: int, mixed_qkv, a, b, slots, n: int, p: int) -> torch.Tensor:
    """One GDN layer over `n` generation requests of `p` rows each (request-major). The conv
    advances through the `p` tokens in one launch that also takes each token's window snapshot
    (`conv_verify`; `TRTLLM_Q27_VERIFY_CONV=split`: the snapshot kernel and `p` single-token
    launches, bitwise equal), in place on the rows as a decode step would;
    the recurrence is one launch that carries each request's state through all `p` tokens and
    either saves every token's raw inputs (a replaying manager: `_replay_gdn` re-applies the
    accepted ones at acceptance) or stores the state after every token to the manager's
    per-step buffers (the conv's snapshots are taken first, from the window before the step),
    so `update_mamba_states` can commit the state after any accepted token. The state pool
    itself is not written. Returns the recurrence output `[n * p, HV, V]`."""
    w = core.w
    bound = core._bound
    conv, ssm = bound.conv[i], bound.ssm[i]
    int_conv = bound.int_conv[i]
    int_ssm = bound.int_ssm[i] if bound.int_ssm is not None else None
    o = torch.empty(
        [n * p, core.num_v_heads, core.head_v_dim], dtype=mixed_qkv.dtype, device=mixed_qkv.device
    )
    if _VERIFY_CONV == "fused":
        conv_verify(mixed_qkv, conv, w[f"l{i}_conv_w"], slots, int_conv, n, p)
    else:
        conv_snapshots(mixed_qkv, conv, slots, int_conv, n, p)
        rows = mixed_qkv.view(n, p, mixed_qkv.shape[1])
        for t in range(p):
            causal_conv1d_update(
                rows[:, t], conv, w[f"l{i}_conv_w"], None, True, None, slots, _PAD_SLOT_ID
            )
    q, k, v = _qkv_views(core, mixed_qkv)
    if bound.saved is not None:
        gdn_verify_save(
            q, k, v, a, b, w[f"l{i}_A_log"], w[f"l{i}_dt_bias"], ssm, slots, bound.saved[i], o, n, p
        )
    else:
        gdn_verify(
            q, k, v, a, b, w[f"l{i}_A_log"], w[f"l{i}_dt_bias"], ssm, slots, int_ssm, o, n, p
        )
    return o


class _PrefillStep(NamedTuple):
    """One step's host-side state, built by `PrefillTarget.prepare` and read by the forward
    and its breaks. `num_tokens` is the batch's row count `n` and `physical_tokens` the `T`
    rows the forward runs over: `n`, or the breakable prefill CUDA graph bucket the step was
    padded to. A new one replaces it every step, so no break reads a previous step's.
    `attn` is the context FMHA's arguments; on a mixed step under speculation `verify` is the
    verify rows' SPEC_DEC arguments (the first attention layer adds their per-row tensors).
    `ctx_lens` is the contexts' row counts on the host (they choose the GDN prefill kernel)."""

    num_tokens: int
    physical_tokens: int
    num_prefill_tokens: int
    num_prefills: int
    num_decodes: int
    ctx_lens: tuple[int, ...]
    attn: dict
    verify: dict | None
    si_p: torch.Tensor
    si_d: torch.Tensor
    hi_p: torch.Tensor
    all_initial_states: bool
    qsl_long_p: torch.Tensor
    skip_leading_q_tiles: bool
    row_slice: torch.Tensor | None


class PrefillTarget:
    """Any batch with context rows, possibly with generation rows beside them: run eagerly,
    or under `prefill_cuda_graph_backend: breakable` as a breakable CUDA graph of the step
    padded to its bucket (the module docstring)."""

    def __init__(self, core: Qwen3827BTp2ModelingV2) -> None:
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._step: _PrefillStep | None = None

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        return _step_args(md, md.num_contexts, md.num_ctx_tokens)

    def prepare(
        self, md, return_context_logits: bool, p: int = 1, physical_tokens: int | None = None
    ) -> None:
        """Everything this step reads from the host, kept for the forward and its breaks as
        one `_PrefillStep`. Called by the core's `begin_step` on every step with context rows,
        before the forward: on a step a breakable prefill graph replays, this and the breaks
        are all of this target that runs. `physical_tokens` is the `T` activation rows the
        engine hands the forward (`n` when omitted)."""
        if self._contract_pending:
            try:
                self.step_args(md)
            except AttributeError as exc:
                raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
            self._contract_pending = False
        self._p = p
        spec = self.core.spec_config is not None
        mm = md.mamba_metadata
        num_tokens = md.num_tokens
        physical = num_tokens if physical_tokens is None else physical_tokens
        assert physical in (num_tokens, md.padded_num_tokens), (
            f"the engine handed {physical} activation rows for a batch its metadata describes "
            f"as {num_tokens} tokens (padded_num_tokens={md.padded_num_tokens})"
        )
        batch = md.num_seqs
        num_prefills = md.num_contexts
        num_decodes = batch - num_prefills
        num_prefill_tokens = md.num_ctx_tokens
        assert num_tokens - num_prefill_tokens == num_decodes * p, (
            "every generation sequence carries the step's verify width"
        )
        si_all = mm.state_indices[:batch]
        si_p, si_d = torch.split(si_all, [num_prefills, num_decodes], 0)
        hi_p = mm.has_initial_states[:num_prefills]
        # Every context carrying state (a prefix-cache hit, a later chunk) makes the reset
        # a masked no-op; the host copy says so without a sync.
        all_initial = bool(mm.has_initial_states_cpu[:num_prefills].all())

        ctx_lens = tuple(md.seq_lens[:num_prefills].tolist())
        num_q_tiles = (max(ctx_lens) + _FMHA_Q_TILE - 1) // _FMHA_Q_TILE
        # Without context logits only each context's last row of the final layer is read;
        # when every context ends in the same last q-tile, the leading q-tiles of the final
        # layer's context attention are never read.
        # Speculation: the drafter reads the final hidden state of every row, so none is skipped.
        skip = (
            not spec
            and not return_context_logits
            and num_q_tiles >= 2
            and min(ctx_lens) > _FMHA_Q_TILE * (num_q_tiles - 1)
        )
        row_slice = None
        if (
            not spec
            and not return_context_logits
            and num_tokens >= _ROW_SLICE_MIN_ROWS
            and batch < num_tokens
            and not AutoTuner.get().is_tuning_mode
            # A breakable prefill graph (its warmup, capture and every replay) runs the final
            # layer on all `T` rows: the read rows are per step, the graph's rows are not.
            and not is_in_breakable_cuda_graph()
        ):
            # The rows the logits processor reads, in its order.
            row_slice = torch.cumsum(md.seq_lens_cuda[:batch], dim=0, dtype=torch.long) - 1
        attn = self.step_args(md)
        verify = None
        if p > 1 and num_decodes > 0 and _MIXED_VERIFY_ATTN == "specdec":
            # The context FMHA over the contexts alone (its batch is the contexts' slice of
            # every per-sequence array), then the verify step's SPEC_DEC launch over the
            # generation requests' slices: each request's KV read once, and a context batch
            # without p-row chains keeps the TMA kernel.
            ctx, gen = slice(0, num_prefills), slice(num_prefills, batch)
            full = attn
            attn = dict(
                full,
                sequence_length=full["sequence_length"][ctx],
                host_past_key_value_lengths=full["host_past_key_value_lengths"][ctx],
                context_lengths=full["context_lengths"][ctx],
                host_context_lengths=full["host_context_lengths"][ctx],
                kv_cache_block_offsets=full["kv_cache_block_offsets"][:, ctx],
            )
            verify = dict(
                sequence_length=full["sequence_length"][gen],
                host_past_key_value_lengths=full["host_past_key_value_lengths"][gen],
                kv_cache_block_offsets=full["kv_cache_block_offsets"][:, gen],
                host_kv_cache_pool_pointers=full["host_kv_cache_pool_pointers"],
                host_kv_cache_pool_mapping=full["host_kv_cache_pool_mapping"],
                tokens_per_block=full["tokens_per_block"],
                max_seq_len=full["max_seq_len"],
            )
        elif p > 1 and num_decodes > 0:
            # The verify rows run through the context FMHA as chunked-context requests of `p`
            # rows each, beside the real contexts: one pass, causal over the cached prefix.
            q_dev = md.prompt_lens_cuda_runtime
            q_cpu = md.prompt_lens_cpu_runtime
            host_kv = md.kv_lens_runtime.clone()
            host_kv[num_prefills:batch] += p - 1
            attn.update(
                num_contexts=batch,
                num_ctx_tokens=num_tokens,
                context_lengths=torch.cat(
                    [
                        q_dev[:num_prefills],
                        torch.full((num_decodes,), p, dtype=q_dev.dtype, device=q_dev.device),
                    ]
                ),
                host_context_lengths=torch.cat(
                    [
                        q_cpu[:num_prefills],
                        torch.full((num_decodes,), p, dtype=q_cpu.dtype, device=q_cpu.device),
                    ]
                ),
                host_past_key_value_lengths=host_kv,
            )
        self._step = _PrefillStep(
            num_tokens=num_tokens,
            physical_tokens=physical,
            num_prefill_tokens=num_prefill_tokens,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
            ctx_lens=ctx_lens,
            attn=attn,
            verify=verify,
            si_p=si_p,
            si_d=si_d,
            hi_p=hi_p,
            all_initial_states=all_initial,
            qsl_long_p=mm.query_start_loc_long[: num_prefills + 1],
            skip_leading_q_tiles=skip,
            row_slice=row_slice,
        )

    @property
    def rows_selected(self) -> bool:
        return self._step is not None and self._step.row_slice is not None

    def _attention(self, L: _Layer, x, residual, positions, attn_out):
        """One gated full-attention layer over the `T` rows. The input projection, the q/k
        norm with mRoPE and the output gate with o_proj are row-wise and run here; the
        KV-cache append and the attention read the step's batch and run in the
        `_attention_core` break, which leaves the attention output in `attn_out`
        `[T, q_width]`."""
        core = self.core
        step = self._step
        rows = step.physical_tokens
        i = L.i
        w = core.w
        qkv = _qkv(core, i, x, rows)
        qkv, gate = qkv_gemma_rmsnorm_rope_gate(
            qkv,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            core._cos_sin,
            positions,
            core.eps,
            core.heads_q,
            core.heads_kv,
            core.head_dim,
            core.rotary_dim,
            core.mrope_section,
        )
        eager_on_graph(qkv, attn_out, i, inner=self._attention_core)
        if L.is_last and step.row_slice is not None:
            # Eager steps only: a breakable graph never slices (`prepare`).
            idx = step.row_slice
            return _attention_out(core, L, attn_out[idx], gate[idx], rows), residual[idx]
        return _attention_out(core, L, attn_out, gate, rows), residual

    def _attention_core(self, qkv, attn_out, i: int) -> None:
        """Break: the KV-cache append and the attention of the step's `n` rows. Writes rows
        `[:n]` of `attn_out` `[T, q_width]` in place and zeroes rows `[n:]`. Every per-step
        value comes from the step `prepare` built, none through an argument. On a mixed step
        under speculation the context FMHA takes the first `num_prefill_tokens` rows and the
        verify step's SPEC_DEC launch the generation requests' chains after them."""
        core = self.core
        step = self._step
        n = step.num_tokens
        v = step.verify
        c = n if v is None else step.num_prefill_tokens
        attention_sm120(
            qkv[:c],
            attn_out[:c],
            layer_idx=core._bound.pool_idx[i],
            kv_scale_orig_quant=core.kv_scale_orig_quant,
            kv_scale_quant_orig=core.kv_scale_quant_orig,
            buffers=core._bound.attn_buffers,
            q_scaling=_Q_SCALING,
            skip_leading_q_tiles=core.layers_view[i].is_last and step.skip_leading_q_tiles,
            shared_prefix_min_batch=_XQA_SHARED_PREFIX_MIN_BATCH,
            **step.attn,
        )
        if v is not None:
            self._verify_attention(qkv[c:n], attn_out[c:n], core._bound.pool_idx[i])
        attn_out[n:].zero_()

    def _verify_attention(self, qkv, out, layer_idx: int, v: dict | None = None) -> None:
        """The verify step's SPEC_DEC launch over a mixed step's chains (`v`, by default
        `step.verify`) into `out`, for the attention layer at pool offset `layer_idx`."""
        core = self.core
        v = self._step.verify if v is None else v
        p = self._p
        if "sequence_length_x" not in v:
            # Once per step, on the device lengths the forward sees.
            v["sequence_length_x"], v["kv_cache_block_offsets_x"] = verify_rows_x(
                v["sequence_length"], v["kv_cache_block_offsets"], p
            )
        attention_sm120_verify(
            qkv,
            out,
            q_seq_len=p,
            layer_idx=layer_idx,
            kv_scale_orig_quant=core.kv_scale_orig_quant,
            kv_scale_quant_orig=core.kv_scale_quant_orig,
            buffers=core._bound.attn_buffers,
            q_scaling=_Q_SCALING,
            **v,
        )

    def draft_attention(self, qkv: torch.Tensor, md) -> torch.Tensor | None:
        """The drafter's attention in the first draft pass of this step, on this target's op:
        `[n, q_width]` from the fused `[Q | K | V]` rows `qkv` `[n, q_width + 2 * kv_width]` its
        prologue wrote (gemma q/k norms and MRoPE applied, as `qkv_gemma_rmsnorm_rope_gate`
        does). Every row's K/V goes to the drafter's pages; the context FMHA runs only each
        context's last q-tile (the pass reads a context's last row; the other context rows are
        zero); a mixed step's chains take the verify step's SPEC_DEC launch. Draft step 0 sees
        the target's batch unchanged, so the step `prepare` built applies: on the target's KV
        cache, or on a separate draft KV cache, whose page table, pools and page size the draft
        loop swaps into `md` (`draft_kv_cache_context`). None where it does not: not this step's
        prefill (a decode step), drafter pages this op does not read, other rows, or under a
        breakable CUDA graph."""
        core = self.core
        step = self._step
        bound = core._bound
        if (
            step is None
            or bound is None
            or md.num_contexts == 0
            or md.num_contexts != step.num_prefills
            or tuple(qkv.shape) != (step.num_tokens, core.q_width + 2 * core.kv_width)
            or not qkv.is_contiguous()
            or is_in_breakable_cuda_graph()
        ):
            return None
        layer = core.draft_attn_layer
        cm = md.kv_cache_manager
        separate = cm is not bound.cm
        if separate:
            idx = _draft_pool_offset(cm, bound.cm, layer, md.max_seq_len)
        else:
            idx = bound.pool_idx.get(layer)
        if idx is None:
            return None
        attn, v = step.attn, step.verify
        if separate:
            c = step.num_prefills
            attn = _on_manager(attn, md, None if v is None else slice(0, c))
            if v is not None:
                # Not the target's per-row page table: `_verify_attention` builds the drafter's.
                v = {k: t for k, t in v.items() if not k.endswith("_x")}
                v = _on_manager(v, md, slice(c, c + step.num_decodes))
        n = step.num_tokens
        c = n if v is None else step.num_prefill_tokens
        # Zeroed: the rows before each context's last q-tile stay unwritten (below) and still pass
        # through the gate, o_proj and the norm before the pick drops them.
        out = torch.zeros((n, core.q_width), dtype=qkv.dtype, device=qkv.device)
        attention_sm120(
            qkv[:c],
            out[:c],
            layer_idx=idx,
            kv_scale_orig_quant=core.kv_scale_orig_quant,
            kv_scale_quant_orig=core.kv_scale_quant_orig,
            buffers=bound.attn_buffers,
            q_scaling=_Q_SCALING,
            # This pass reads one row per request (a context's last): every context's K/V is
            # appended, and the TMA kernel runs each context's last q-tile alone, split along KV
            # over one wave, instead of every q-tile.
            skip_leading_q_tiles=True,
            shared_prefix_min_batch=_XQA_SHARED_PREFIX_MIN_BATCH,
            **attn,
        )
        if v is not None:
            self._verify_attention(qkv[c:n], out[c:n], idx, v)
        return out

    def _gdn(self, L: _Layer, x, out):
        """One Gated-DeltaNet layer over the `T` rows. The input projections and the
        gated-norm epilogue with out_proj are row-wise and run here; the conv and the
        recurrence read the step's batch and run in the `_gdn_core` break, which leaves the
        recurrence output in `out` `[1, T, num_v_heads, head_v_dim]`."""
        core = self.core
        rows = self._step.physical_tokens
        i = L.i
        if rows >= _BA_FORK_MIN_ROWS and not torch.cuda.is_current_stream_capturing():
            # in_proj_ba on the aux stream beside the W4A4 in_proj_qkvz, in
            # maybe_execute_in_parallel's order.
            main_event, ba_event = core.events
            main_event.record()
            proj = _project(core, "qkvz", i, x, rows)
            with torch.cuda.stream(core.aux_stream):
                main_event.wait()
                ba = _ba(core, i, x, rows)
                ba_event.record()
            ba_event.wait()
        else:
            proj, ba = maybe_execute_in_parallel(
                lambda: _project(core, "qkvz", i, x, rows),
                lambda: _ba(core, i, x, rows),
                core.events[0],
                core.events[1],
                core.aux_stream,
                disable_on_compile=True,
            )
        eager_on_graph(proj, ba, out, i, inner=self._gdn_core)
        z = proj[:, core.conv_dim :].view(rows, core.num_v_heads, core.head_v_dim)
        return _gdn_out(core, i, out, z, rows)

    def _gdn_core(self, proj, ba, out, i: int) -> None:
        """Break: the conv and the recurrence over the step's `n` rows. Writes rows `[:n]` of
        `out` in place and zeroes rows `[n:]`. Every branch is on a host value of the step.

        The context rows (the first `P`) take the fused conv + post-conv pass and the chunked
        recurrence; a mixed step's generation rows take the verify chain under speculation
        (`_verify_gdn`), else the decode step's conv and single-token recurrence."""
        core = self.core
        step = self._step
        n = step.num_tokens
        w = core.w
        bound = core._bound
        conv, ssm = bound.conv[i], bound.ssm[i]
        mixed_qkv, _, a, b = _split_gdn(core, proj[:n], ba[:n])
        P = step.num_prefill_tokens
        if not step.all_initial_states:
            # A context carrying nothing starts from a zeroed slot.
            reset_recurrent_state_rows(ssm, step.si_p, step.hi_p, conv)
        if step.num_decodes > 0 and self._p > 1:
            out[0, P:n] = _verify_gdn(
                core,
                i,
                mixed_qkv[P:n],
                a[P:n],
                b[P:n],
                step.si_d,
                step.num_decodes,
                self._p,
            )
        elif step.num_decodes > 0:
            # The generation riders: the conv step, then the single-token recurrence.
            mq_d = mixed_qkv[P:n]
            causal_conv1d_update(
                mq_d, conv, w[f"l{i}_conv_w"], None, True, None, step.si_d, _PAD_SLOT_ID
            )
            q, k, v = _qkv_views(core, mq_d)
            gdn_decode_t1(
                q,
                k,
                v,
                a[P:n],
                b[P:n],
                w[f"l{i}_A_log"],
                w[f"l{i}_dt_bias"],
                ssm,
                step.si_d,
                out[0, P:n],
            )
        q, k, v, g, beta = gdn_prefill_onepass(
            mixed_qkv[:P],
            a[:P],
            b[:P],
            w[f"l{i}_conv_w"],
            conv,
            step.si_p,
            step.hi_p,
            step.qsl_long_p,
            w[f"l{i}_A_log"],
            w[f"l{i}_dt_bias"],
        )
        flashinfer_chunk_gated_delta_rule_q8(
            q, k, v, g, beta, ssm, step.si_p, step.qsl_long_p, step.ctx_lens, out[:, :P]
        )
        out[:, n:].zero_()

    def forward(self, attn_metadata, input_ids=None, position_ids=None, inputs_embeds=None):
        """The step `prepare` built, over the `T` activation rows the engine handed in: the
        batch's `n` rows, or the breakable prefill CUDA graph bucket they were padded to.

        **This is the body a breakable prefill CUDA graph captures**, once per bucket, and
        replays without running this Python for every step padded to that bucket. So nothing
        here reads the step's batch: every op is row-wise and routed by `T` alone, and what
        depends on the batch runs in the two breaks (`_attention_core`, `_gdn_core`), each
        writing rows `[:n]` of a fixed output allocated here and zeroing rows `[n:]`."""
        core = self.core
        step = self._step
        rows = step.physical_tokens
        assert (input_ids if input_ids is not None else inputs_embeds).shape[0] == rows, (
            "the forward got other activation rows than prepare saw"
        )
        positions = position_ids.reshape(3, -1)
        h = (
            inputs_embeds
            if inputs_embeds is not None
            else masked_embedding_gather(input_ids, core.w["embed"])
        )
        # Scratch every layer of its kind shares; each break rewrites its whole output.
        attn_out = torch.empty([rows, core.q_width], dtype=h.dtype, device=h.device)
        gdn_out = torch.empty(
            [1, rows, core.num_v_heads, core.head_v_dim], dtype=h.dtype, device=h.device
        )
        residual = h
        x = flashinfer_gemma_rmsnorm(h, core.layers_view[0].in_norm, core.eps)
        for L in core.layers_view:
            if L.is_attn:
                x, residual = self._attention(L, x, residual, positions, attn_out)
            else:
                x = self._gdn(L, x, gdn_out)
            x = core.all_reduce(x)
            h, residual = _post_attention_norm(core, L, x, residual, rows)
            x = core.all_reduce(_mlp(core, L.i, h, rows))
            x, residual = _next_norm(core, L, x, residual, rows)
        return x


# ----------------------------------------------------------------- decode ---


class DecodeTarget:
    """Generation-only batches: one query row per sequence, captured in the engine's
    decode CUDA graphs (every branch is on the padded row count, a per-capture constant)."""

    def __init__(self, core: Qwen3827BTp2ModelingV2) -> None:
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._attn: dict | None = None
        # The verify rows' per-row arguments and the step's activation rows (`forward`), which
        # draft step 0 reuses (`draft_attention`).
        self._attn_x: dict | None = None
        self._rows: int | None = None
        self._p = 1
        self._draft_on_target = os.environ.get(_DRAFT_ATTN_ENV, "target") == "target"

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """Context counts are stated, not read: routing guarantees them, and a decode CUDA
        graph would freeze whatever it read."""
        return _step_args(md, num_contexts=0, num_ctx_tokens=0)

    def prepare(self, md, return_context_logits: bool, p: int = 1) -> None:
        if self._contract_pending:
            try:
                self.step_args(md)
            except AttributeError as exc:
                raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
            self._contract_pending = False
        self._attn = self.step_args(md)
        self._p = p
        # The verify rows' attention: `p` single-token steps, the t-th one as if only the first
        # t + 1 of the request's tokens existed (host lengths here, device lengths per forward).
        self._host_kv = [self._attn["host_past_key_value_lengths"] - (p - 1 - t) for t in range(p)]
        if p > 1:
            # One attention launch over `n * p` single-token sequences (request-major): sequence
            # (r, t) is request r's t-th verify token with the lengths above, all `p` copies of
            # a request reading the same KV blocks.
            self._host_kv_x = torch.stack(self._host_kv, 1).reshape(-1)
            hcl = self._attn["host_context_lengths"]
            self._host_cl_x = hcl.repeat_interleave(p)

    rows_selected = False

    def _attention(self, L: _Layer, x, positions, rows: int):
        core = self.core
        i = L.i
        w = core.w
        qkv = _qkv(core, i, x, rows)
        qkv, gate = qkv_gemma_rmsnorm_rope_gate(
            qkv,
            w[f"l{i}_q_norm"],
            w[f"l{i}_k_norm"],
            core._cos_sin,
            positions,
            core.eps,
            core.heads_q,
            core.heads_kv,
            core.head_dim,
            core.rotary_dim,
            core.mrope_section,
        )
        attn_out = torch.empty([rows, core.q_width], dtype=x.dtype, device=x.device)
        p = self._p
        if p == 1:
            attention_sm120(
                qkv,
                attn_out,
                layer_idx=core._bound.pool_idx[i],
                kv_scale_orig_quant=core.kv_scale_orig_quant,
                kv_scale_quant_orig=core.kv_scale_quant_orig,
                buffers=core._bound.attn_buffers,
                q_scaling=_Q_SCALING,
                skip_leading_q_tiles=False,
                shared_prefix_min_batch=_XQA_SHARED_PREFIX_MIN_BATCH,
                **self._attn,
            )
        elif _VERIFY_ATTN == "specdec":
            # Verify: the rows' K/V appended as the n * p single-token sequences of `_attn_x`,
            # then each request's p rows attended together over its own KV and table.
            ax = self._attn_x
            attention_sm120_verify(
                qkv,
                attn_out,
                q_seq_len=p,
                sequence_length_x=ax["sequence_length"],
                kv_cache_block_offsets_x=ax["kv_cache_block_offsets"],
                sequence_length=self._attn["sequence_length"],
                host_past_key_value_lengths=self._attn["host_past_key_value_lengths"],
                kv_cache_block_offsets=self._attn["kv_cache_block_offsets"],
                host_kv_cache_pool_pointers=self._attn["host_kv_cache_pool_pointers"],
                host_kv_cache_pool_mapping=self._attn["host_kv_cache_pool_mapping"],
                layer_idx=core._bound.pool_idx[i],
                tokens_per_block=self._attn["tokens_per_block"],
                max_seq_len=self._attn["max_seq_len"],
                kv_scale_orig_quant=core.kv_scale_orig_quant,
                kv_scale_quant_orig=core.kv_scale_quant_orig,
                buffers=core._bound.attn_buffers,
                q_scaling=_Q_SCALING,
            )
        else:
            # Verify: the p copies of a request share its whole KV, but the cascade pass only
            # factors the prefix common to every sequence of the batch, i.e. across requests,
            # which agentic traffic does not have: it would only add a launch. Off for verify.
            attention_sm120(
                qkv,
                attn_out,
                layer_idx=core._bound.pool_idx[i],
                kv_scale_orig_quant=core.kv_scale_orig_quant,
                kv_scale_quant_orig=core.kv_scale_quant_orig,
                buffers=core._bound.attn_buffers,
                q_scaling=_Q_SCALING,
                skip_leading_q_tiles=False,
                shared_prefix_min_batch=_VERIFY_SHARED_PREFIX_MIN_BATCH,
                **self._attn_x,
            )
        return _attention_out(core, L, attn_out, gate, rows)

    def draft_attention(self, qkv: torch.Tensor, md) -> torch.Tensor | None:
        """The drafter's attention in draft step 0 of a decode step, on the verify step's
        SPEC_DEC launch: `[rows, q_width]` from the fused `[Q | K | V]` rows `qkv`
        `[rows, q_width + 2 * kv_width]` its prologue wrote (the verify step's `p` rows per
        request, gemma q/k norms and MRoPE applied). Step 0 sees the verify step's batch, so
        this step's lengths and per-row lengths apply (`forward` built them), with the drafter's
        page table, pools and page size: a separate draft KV cache's, which the draft loop swaps
        into `md` (`draft_kv_cache_context`), the per-row table rebuilt from it. The engine's
        SPEC_DEC XQA tiles these 4 x 6 rows of a KV head in two 16-row blocks. Captured in the
        decode CUDA graphs with the target's layers. None where it does not apply: no verify
        rows (`p` = 1), the "copies" verify path, other rows, drafter pages this op does not
        read, or `TRTLLM_Q27_DRAFT_ATTN` other than "target"."""
        core = self.core
        bound = core._bound
        p = self._p
        if (
            not self._draft_on_target
            or bound is None
            or self._attn is None
            or self._attn_x is None
            or p == 1
            or _VERIFY_ATTN != "specdec"
            or md.num_contexts != 0
            or tuple(qkv.shape) != (self._rows, core.q_width + 2 * core.kv_width)
            or not qkv.is_contiguous()
        ):
            return None
        layer = core.draft_attn_layer
        cm = md.kv_cache_manager
        separate = cm is not bound.cm
        if separate:
            idx = _draft_pool_offset(cm, bound.cm, layer, md.max_seq_len)
        else:
            idx = bound.pool_idx.get(layer)
        if idx is None:
            return None
        a, ax = self._attn, self._attn_x
        if separate:
            a = _on_manager(a, md)
            n = self._rows // p
            offsets_x = a["kv_cache_block_offsets"][:, :n].repeat_interleave(p, dim=1)
        else:
            offsets_x = ax["kv_cache_block_offsets"]
        out = torch.empty((self._rows, core.q_width), dtype=qkv.dtype, device=qkv.device)
        attention_sm120_verify(
            qkv,
            out,
            q_seq_len=p,
            sequence_length_x=ax["sequence_length"],
            kv_cache_block_offsets_x=offsets_x,
            sequence_length=a["sequence_length"],
            host_past_key_value_lengths=a["host_past_key_value_lengths"],
            kv_cache_block_offsets=a["kv_cache_block_offsets"],
            host_kv_cache_pool_pointers=a["host_kv_cache_pool_pointers"],
            host_kv_cache_pool_mapping=a["host_kv_cache_pool_mapping"],
            layer_idx=idx,
            tokens_per_block=a["tokens_per_block"],
            max_seq_len=a["max_seq_len"],
            kv_scale_orig_quant=core.kv_scale_orig_quant,
            kv_scale_quant_orig=core.kv_scale_quant_orig,
            buffers=bound.attn_buffers,
            q_scaling=_Q_SCALING,
        )
        return out

    def _gdn(self, L: _Layer, x, slots, rows: int):
        core = self.core
        i = L.i
        w = core.w
        bound = core._bound
        conv, ssm = bound.conv[i], bound.ssm[i]
        p = self._p
        # The fused conv step is single-token: a verify step runs the conv per token.
        conv_fused = p == 1 and rows <= _GDN_CONV_FUSED_MAX_ROWS and f"l{i}_qkvz_gv" in core.copies
        if conv_fused:
            g = core.copies[f"l{i}_qkvz_gv"]

            def qkvz():
                return nvfp4_w4a16_gemv_conv(
                    x,
                    g.weight,
                    g.weight_sf,
                    g.global_scale,
                    conv,
                    w[f"l{i}_conv_w"],
                    slots,
                    core.conv_dim,
                    _PAD_SLOT_ID,
                )
        else:

            def qkvz():
                return _project(core, "qkvz", i, x, rows)

        proj, ba = maybe_execute_in_parallel(
            qkvz,
            lambda: _ba(core, i, x, rows),
            core.events[0],
            core.events[1],
            core.aux_stream,
            disable_on_compile=True,
        )
        mixed_qkv, z, a, b = _split_gdn(core, proj, ba)
        if p > 1:
            o = _verify_gdn(core, i, mixed_qkv, a, b, slots, rows // p, p)
            return _gdn_out(core, i, o, z, rows)
        if not conv_fused:
            causal_conv1d_update(
                mixed_qkv, conv, w[f"l{i}_conv_w"], None, True, None, slots, _PAD_SLOT_ID
            )
        q, k, v = _qkv_views(core, mixed_qkv)
        if _T1_NORM_MIN_ROWS <= rows <= _T1_NORM_MAX_ROWS:
            # The recurrence with the gated norm folded in; its bf16 rows feed out_proj's
            # Marlin copy.
            y = gdn_decode_t1_gated_norm(
                q,
                k,
                v,
                a,
                b,
                w[f"l{i}_A_log"],
                w[f"l{i}_dt_bias"],
                ssm,
                slots,
                z,
                w[f"l{i}_gnorm"],
                core.eps,
            )
            return _project(core, "out", i, y.view(rows, core.value_dim), rows)
        o = gdn_decode_t1(q, k, v, a, b, w[f"l{i}_A_log"], w[f"l{i}_dt_bias"], ssm, slots, None)
        return _gdn_out(core, i, o, z, rows)

    def forward(self, attn_metadata, input_ids=None, position_ids=None, inputs_embeds=None):
        core = self.core
        rows = (input_ids if input_ids is not None else inputs_embeds).shape[0]
        positions = position_ids.reshape(3, -1)
        p = self._p
        assert rows % p == 0, (rows, p)
        self._rows = rows
        slots = attn_metadata.mamba_metadata.state_indices[: rows // p]
        if p > 1:
            seq = self._attn["sequence_length"]
            self._seq_t = [seq - (p - 1 - t) for t in range(p)]
            n = rows // p
            ax = dict(self._attn)
            ax["sequence_length"] = torch.stack(self._seq_t, 1)[:n].reshape(-1)
            ax["host_past_key_value_lengths"] = self._host_kv_x
            ax["context_lengths"] = self._attn["context_lengths"][:n].repeat_interleave(p)
            ax["host_context_lengths"] = self._host_cl_x
            ax["kv_cache_block_offsets"] = self._attn["kv_cache_block_offsets"][
                :, :n
            ].repeat_interleave(p, dim=1)
            self._attn_x = ax
        h = (
            inputs_embeds
            if inputs_embeds is not None
            else masked_embedding_gather(input_ids, core.w["embed"])
        )
        residual = h
        x = flashinfer_gemma_rmsnorm(h, core.layers_view[0].in_norm, core.eps)
        for L in core.layers_view:
            if L.is_attn:
                x = self._attention(L, x, positions, rows)
            else:
                x = self._gdn(L, x, slots, rows)
            x = core.all_reduce(x)
            h, residual = _post_attention_norm(core, L, x, residual, rows)
            x = core.all_reduce(_mlp(core, L.i, h, rows))
            x, residual = _next_norm(core, L, x, residual, rows)
        return x


# ------------------------------------------------------------------ shell ---


# ---------------------------------------------------------------- drafter ---
# The MTP draft chain (three draft steps per verify step) reads the bf16 MTP layer and the full
# NVFP4 lm_head once per draft step, ~1.6 GB per step: about 3.3 ms of an 18 ms verify step at
# batch 1. Two reductions (draft quality only: verification reads the full target head,
# so the output is unchanged; a worse draft only lowers acceptance):
#: The drafter's lm_head vocabulary: unset, the bundled frequency subset (`draft_vocab.py`, ~1/5 of
#: the head); "full", the full head; else the path of a JSON ``{"ids": [...]}`` subset. The drafter
#: projects onto the subset only and the spec worker maps subset indices to target ids (its d2t).
_DRAFT_VOCAB_ENV = "TRTLLM_Q27_DRAFT_VOCAB"
#: The MTP layer's bf16 linears that run on load-time NVFP4 copies on the target's decode GEMMs:
#: unset, the MLP's ("mlp": gate_up and down, ~63% of the layer's bytes); "0", none; "1", all;
#: else comma-separated substrings of their module names. AgentX on RTX PRO 6000: the MLP alone
#: shortens a 1-request verify step ~4% for ~2% less acceptance (+4.5% p90 interactivity at 1 and
#: 4 lanes); every linear loses 5-7% acceptance at long context.
_DRAFT_NVFP4_ENV = "TRTLLM_Q27_DRAFT_NVFP4"
_DRAFT_NVFP4_DEFAULT = "mlp"
#: The drafter's attention in its first draft pass: unset or "target", the target's op on every
#: step (`PrefillTarget.draft_attention` with context rows, `DecodeTarget.draft_attention` on
#: decode steps); "prefill", the target's op on steps with context rows only; "engine", the
#: engine's backend.
_DRAFT_ATTN_ENV = "TRTLLM_Q27_DRAFT_ATTN"
_DRAFT_ATTN_MODES = ("target", "prefill", "engine")
#: The CUDA-core NVFP4 GEMV's rows and K values (`nvfp4W4a16Gemv.cu`); Marlin W4A16 otherwise.
_GEMV_MAX_ROWS = 4
_GEMV_K = (5120, 6144)


def _bf16_to_nvfp4_values(w: torch.Tensor) -> "_recipes.Nvfp4Values":
    """NVFP4 decode values of a bf16 weight ``[N, K]``: power-of-two global scale
    ``g = 2^ceil(log2(amax / 2688))`` (largest block scale fits E4M3, Marlin carries ``g`` exactly)
    and ``fp4_quantize(w, 1 / g)``; ``W ~= e2m1 * sf * g``."""
    n, k = w.shape
    amax = w.float().abs().amax().clamp(min=torch.finfo(torch.float32).tiny)
    g = torch.exp2(torch.ceil(torch.log2(amax / (448.0 * 6.0))))
    packed, sf_swizzled = torch.ops.trtllm.fp4_quantize(
        w.to(torch.bfloat16).contiguous(), (1.0 / g).reshape(1).float(), _SF_VEC, False, True
    )
    sf = torch.ops.trtllm.block_scale_interleave_reverse(
        sf_swizzled.view((n + 127) // 128 * 128, -1)
    )
    sf = sf[:n, : k // _SF_VEC].contiguous().view(torch.uint8)
    return _recipes.Nvfp4Values(packed.view(torch.uint8), sf, g.reshape(()).float())


class _Nvfp4Proj:
    """``x @ W.T`` over NVFP4 decode copies of ``W`` ``[N, K]`` (bf16 out): the CUDA-core GEMV up to
    four rows where it has the K, W4A16 Marlin otherwise. ``N`` must be a multiple of 128.

    In place of a row-parallel ``Linear`` (``mod``), it keeps that module's all-reduce: the
    partial product is summed over the TP group unless the caller's ``all_reduce_params``
    disables it (the layer then reduces it itself, fused with its residual norm)."""

    def __init__(self, values: "_recipes.Nvfp4Values", mod: Linear | None = None) -> None:
        self.n, self.k = values.packed.shape[0], values.packed.shape[1] * 2
        assert self.n % 128 == 0, ("Marlin pads N to 128; pad the weight", self.n)
        self.gv = _recipes.gemv_layout(values) if self.k in _GEMV_K else None
        self.mw = _recipes.marlin_pack(values)
        self.all_reduce = None
        if (
            mod is not None
            and getattr(mod, "tp_mode", None) == TensorParallelMode.ROW
            and getattr(mod, "reduce_output", False)
            and getattr(mod, "tp_size", 1) > 1
        ):
            self.all_reduce = mod.all_reduce
            assert self.all_reduce is not None, "a row-parallel Linear without its all-reduce"

    def __call__(self, x: torch.Tensor, *args, all_reduce_params=None, **kwargs) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, self.k)
        rows = x.shape[0]
        if self.gv is not None and rows <= _GEMV_MAX_ROWS:
            y = nvfp4_w4a16_gemv(x, self.gv.weight, self.gv.weight_sf, self.gv.global_scale)
        else:
            y = _marlin(self.mw, x, rows, launch_hint=0)
        y = y.reshape(*shape[:-1], self.n)
        if self.all_reduce is not None and (
            all_reduce_params is None or all_reduce_params.enable_allreduce
        ):
            y = self.all_reduce(y, all_reduce_params=all_reduce_params)
        return y


class _PickRowsMTPLayer:
    """Mixin for the built-in MTP layer: the draft loop's step-0 row pick
    (`speculative/interface.py` `draft_layer_picks_rows`). Given ``pick_rows`` (one row per
    request: a context's last prompt row, a generation request's last accepted row), the
    attention still runs on every row (the draft K/V of each) and the MLP and final norm on the
    picked rows only, returned compact in request order: the layer's own ``kept_rows``, gathered
    after its post-attention norm. A prompt chunk's draft pass then runs its MLP on one row
    instead of the chunk's (an 8K chunk: ~12 ms of W4A16 Marlin on RTX PRO 6000).
    ``TLLM_SPEC_DISABLE_DRAFT_ROW_PICK=1`` runs every row again. With ``_q27_step0_attention``
    set (`_DRAFT_ATTN_ENV`), the picked pass hands it to the attention (`_TargetAttentionDraft`)."""

    supports_pick_rows = True
    _suffix = "PickRows"
    #: The target core's `draft_attention`, or None (the engine's attention backend).
    _q27_step0_attention = None

    def forward(self, *args, pick_rows: torch.Tensor | None = None, **kwargs):
        if pick_rows is None:
            return super().forward(*args, **kwargs)
        assert kwargs.get("kept_rows") is None, "the draft loop passes pick_rows or kept_rows"
        kwargs["kept_rows"] = DraftKeptRows(pick_rows, None, compact=True)
        attn = self.self_attn
        attn._q27_attention = self._q27_step0_attention
        try:
            return super().forward(*args, **kwargs)
        finally:
            attn._q27_attention = None


class _TargetAttentionDraft:
    """Mixin for the drafter's attention module: while its layer's picked pass sets
    ``_q27_attention`` (`_PickRowsMTPLayer`), the backend call on the fused ``[Q | K | V]``
    rows goes to it (the target's `draft_attention`: on a step with context rows the target's TMA
    prompt kernel over each context's last q-tile, where on RTX PRO 6000 the engine's fmha_v2 over
    an 8K chunk took 2.4 ms at prefix 0 and 15.6 ms at 24K, about twice a target layer; on a
    decode step the verify step's SPEC_DEC launch). Where it returns None, and on every other
    pass, the engine's backend runs; the output gate and o_proj stay the module's."""

    _suffix = "OnTarget"
    _q27_attention = None

    def forward_impl(self, q, k, v, attn_metadata, *args, output_gate=None, **kwargs):
        run = self._q27_attention
        out = run(q, attn_metadata) if run is not None and k is None and v is None else None
        if out is None:
            return super().forward_impl(
                q, k, v, attn_metadata, *args, output_gate=output_gate, **kwargs
            )
        return out if output_gate is None else self.apply_output_gate(out, output_gate)


_MIXED_CLASSES: dict[tuple[type, type], type] = {}


def _with_mixin(mixin: type, cls: type) -> type:
    """``cls`` with ``mixin`` in front (one class per pair), to re-class an engine module."""
    sub = _MIXED_CLASSES.get((mixin, cls))
    if sub is None:
        sub = type(
            cls.__name__ + mixin._suffix,
            (mixin, cls),
            {"__module__": __name__, "__doc__": mixin.__doc__},
        )
        _MIXED_CLASSES[(mixin, cls)] = sub
    return sub


class _DraftLMHead(nn.Module):
    """The drafter's lm_head over a fixed vocabulary subset ``ids`` (sorted, a multiple of 128):
    logits ``[rows, len(ids)]`` from the checkpoint's own NVFP4 lm_head rows; the spec worker maps
    index ``i`` to target id ``ids[i]`` (its ``d2t``). Draft-only: not a submodule of the target."""

    def __init__(self, core, ids: torch.Tensor) -> None:
        super().__init__()
        w = core.w
        packed = w["lm_w"].data.view(torch.uint8)
        sf = w["lm_sf"].data.view(torch.uint8).reshape(packed.shape[0], -1)
        values = _recipes.Nvfp4Values(
            packed[ids].contiguous(), sf[ids].contiguous(), w["lm_ws2"].data.float().reshape(())
        )
        self._proj = _Nvfp4Proj(values)
        self.num_embeddings = self.vocab_size_padded = int(ids.numel())
        self.gather_output = True

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self._proj(hidden_states)


def _draft_vocab_ids(spec: str | None, vocab: int, device) -> torch.Tensor | None:
    """The drafter's subset (`_DRAFT_VOCAB_ENV`, `draft_vocab.subset_ids`) as an int64 device tensor,
    or None for the full head."""
    ids = _draft_vocab.subset_ids(spec, vocab)
    return None if ids is None else torch.tensor(ids, dtype=torch.int64, device=device)


class _LMHead(nn.Module):
    """The checkpoint's NVFP4 lm_head: W4A16 Marlin (bf16 logits) below
    `_LM_HEAD_W4A4_MIN_ROWS` read rows, the checkpoint's own W4A4 (FP32 logits) from it."""

    def __init__(self, core: Qwen3827BTp2ModelingV2) -> None:
        super().__init__()
        self._core = (core,)  # not a submodule: the core is the shell's `model`
        self.vocab_size_padded = core.vocab
        self.num_embeddings = core.vocab

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # The built-in drafter calls with `mapping_lm_head_tp=` and `is_spec_decoding_head=`:
        # the head is replicated, nothing to map.
        core = self._core[0]
        rows = hidden_states.shape[0]
        if AutoTuner.get().is_tuning_mode:
            # Tune the W4A4 head's buckets up to 256 rows once, whatever this call reads.
            a4 = core.copies["lm_a4"]
            probe = torch.randn(
                256, core.hidden, dtype=hidden_states.dtype, device=hidden_states.device
            )
            pq, psf = fp4_quantize(probe, a4.act_global, _SF_VEC, False)
            _w4a4(a4, pq, psf, 256, torch.float32)
        if rows >= _LM_HEAD_W4A4_MIN_ROWS and (core.tp_size == 1 or _LM_HEAD_W4A4_ON_TP):
            a4 = core.copies["lm_a4"]
            xq, xsf = fp4_quantize(hidden_states, a4.act_global, _SF_VEC, False)
            return _w4a4(a4, xq, xsf, rows, torch.float32)
        # lm_head's shape has no launch-table entry: the stock dispatcher.
        return _marlin(core.copies["lm_mw"], hidden_states, rows, launch_hint=0)


_TEXT_ONLY = (
    "the qwen3_5 modeling_v2 target serves text only; image and video requests need "
    "modeling_v2='off'"
)


def _carries_media(data) -> bool:
    """A request's multimodal data holds pixels or encoder embeddings, not only the mRoPE
    bookkeeping a text request of a vision-language checkpoint can carry."""
    data = data or {}
    return (
        data.get("image", {}).get("pixel_values") is not None
        or data.get("video", {}).get("pixel_values_videos") is not None
        or data.get("multimodal_embedding") is not None
    )


_RUNTIME_HOOKS = RuntimeHooks(kv_cache_manager_cls=Qwen3827BSm120Tp2CacheManager)


class ModelingV2Qwen3827BNvfp4Sm120Tp2(
    SpecDecOneEngineForCausalLM[Qwen3827BTp2ModelingV2, PretrainedConfig]
):
    @classmethod
    def get_ssm_state_pool_geometry(
        cls, pretrained_config: PretrainedConfig, dtype: torch.dtype
    ) -> SSMStatePoolGeometry | None:
        """Declare the physical recurrent-state encoding supported by this target."""
        if dtype != torch.int8:
            return None
        cfg = getattr(pretrained_config, "text_config", None) or pretrained_config
        return state_pool_geometry(cfg.linear_value_head_dim, cfg.linear_key_head_dim)

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None) -> str:
        """The quantized recurrent-state pool exists only on the V2 hybrid manager."""
        return "V2"

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """The target's KV cache manager, which declares no in-forward snapshots."""
        return _RUNTIME_HOOKS

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        text = getattr(cfg, "text_config", None)
        assert text is not None, (
            "this target is the text tower of the composite Qwen3.5 checkpoint; "
            "pretrained_config carries no text_config"
        )
        composite = cfg
        spec_config = getattr(model_config, "spec_config", None)
        if spec_config is not None:
            # Per-step recurrent snapshots (promoted by `update_mamba_states`), not the cached
            # replay, whose history is laid out for another state encoding.
            os.environ["TRTLLM_USE_GDN_REPLAY"] = "0"
        # Everything that sizes the pools reads `model_config.pretrained_config`; the engine
        # keeps its own reference to this ModelConfig, so the swap is in place.
        model_config.pretrained_config = text
        # Not `SpecDecOneEngineForCausalLM.__init__`: it would build the drafter from this
        # config's mixed-precision quantization; the dense bf16 drafter is built below.
        DecoderModelForCausalLM.__init__(
            self,
            Qwen3827BTp2ModelingV2(model_config, composite),
            config=model_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        # The checkpoint's NVFP4 head, owned by the target; the base class's head is
        # replaced before materialization so it never takes storage.
        self.lm_head = _LMHead(self.model)
        self.logits_processor = LogitsProcessor()
        self.draft_model = None
        self.draft_config = None
        self.spec_worker = None
        self.use_separate_draft_kv_cache = False
        self.spec_config = spec_config
        self.spec_decode_fast_paths = False
        if spec_config is not None:
            self._build_drafter(model_config, text, spec_config)
        self.layer_idx = -1

    def _build_drafter(self, model_config: ModelConfig, text, spec_config) -> None:
        """The engine's one-model MTP drafter around the checkpoint's single MTP layer: the
        built-in Qwen3.5 MTP layer (bf16: the checkpoint excludes `mtp*` from quantization),
        sharing this target's embedding and `lm_head`, and the engine's MTP worker."""
        if getattr(text, "num_nextn_predict_layers", None) is None:
            text.num_nextn_predict_layers = int(getattr(text, "mtp_num_hidden_layers", 1))
        quant = QuantConfig(kv_cache_quant_algo=model_config.quant_config.kv_cache_quant_algo)
        mtp_config = model_config.copy_with(quant_config=quant, quant_config_dict=None)
        self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(spec_config)
        self.draft_model = MTPForCausalLM(
            mtp_config, text.num_hidden_layers, self.lm_head, self.model
        )
        mode = os.environ.get(_DRAFT_ATTN_ENV, "target")
        assert mode in _DRAFT_ATTN_MODES, f"{_DRAFT_ATTN_ENV}={mode!r}"
        on_target = mode != "engine"
        for layer in self.draft_model.mtp_layers:
            # Before the worker resolves its row pick (on the first draft pass).
            layer.__class__ = _with_mixin(_PickRowsMTPLayer, type(layer))
            if on_target:
                attn = layer.self_attn
                attn.__class__ = _with_mixin(_TargetAttentionDraft, type(attn))
                self.model.draft_attn_layer = attn.layer_idx
                layer._q27_step0_attention = self.model.draft_attention
        self.epilogue.append(self.draft_model)
        self.spec_worker = get_spec_worker(
            spec_config,
            model_config,
            model_config.mapping.mapping_for_full_rows(),
            use_separate_draft_kv_cache=self.use_separate_draft_kv_cache,
            key_exchange=None,
            spec_decode_fast_paths=False,
        )
        assert self.spec_worker is not None, (
            f"the engine resolved no spec worker for {spec_config.spec_dec_mode!r}"
        )
        # The drafter's lm_head is replicated on both ranks (the vocabulary subset of
        # `_DraftLMHead`, or the full `_LMHead`): its logits are never a vocab shard, though the
        # subset is narrower than the vocabulary the worker compares their width with.
        self.spec_worker._draft_logits_are_sharded = lambda logits, spec_metadata: False
        self.spec_worker.set_draft_model(self.draft_model)
        self.spec_worker.set_target_model(self)
        self.epilogue.append(self.spec_worker)

    def validate_request(self, request) -> None:
        """Admission check, run by the executor on every new request: an image or video
        request fails here as its own error; a text request returns at once."""
        if _carries_media(getattr(request, "py_multimodal_data", None)):
            raise ValueError(_TEXT_ONLY)

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        lora_params: dict | None = None,
        **kwargs,
    ):
        assert (spec_metadata is not None) == (self.spec_worker is not None), (
            "spec_metadata must arrive exactly when a speculative_config is set"
        )
        # Backstop only: `validate_request` refuses media at admission, where the error
        # fails that one request instead of the whole step.
        if any(
            _carries_media(getattr(p, "multimodal_data", None))
            for p in kwargs.get("multimodal_params") or ()
        ):
            raise ValueError(_TEXT_ONLY)
        self.model.begin_step(
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds,
            lora_params,
            return_context_logits,
            spec_metadata,
        )
        target = self.model._select_target(attn_metadata)
        hidden = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        if self.spec_worker is None:
            # A row-sliced final layer already returned exactly the rows the processor reads.
            return self.logits_processor.forward(
                hidden, self.lm_head, attn_metadata, return_context_logits or target.rows_selected
            )
        # Speculation: every row's final hidden state goes to the worker, which verifies the
        # drafts, accepts, and drafts again.
        if attn_metadata.padded_num_tokens is not None:
            hidden = hidden[: attn_metadata.num_tokens]
        logits, vocab_sharded = self._verify_logits(hidden, attn_metadata, spec_metadata)
        spec_position_ids = position_ids
        if attn_metadata.padded_num_tokens is not None:
            input_ids = input_ids[: attn_metadata.num_tokens]
            spec_position_ids = _slice_spec_position_ids(position_ids, attn_metadata.num_tokens)
        return self.spec_worker(
            input_ids=input_ids,
            position_ids=spec_position_ids,
            hidden_states=hidden,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=kwargs.get("resource_manager"),
            **({"vocab_sharded_logits": True} if vocab_sharded else {}),
        )

    def load_weights(self, weights, *args, **kwargs):
        mtp = (
            {k: weights[k] for k in list(weights.keys()) if k.startswith("mtp.")}
            if self.draft_model is not None
            else None
        )
        _weights.MODEL_WEIGHTS.load(self, weights)
        if mtp is not None:
            _load_mtp_weights(self.draft_model.mtp_layers[0], mtp)

    def cache_derived_state(self) -> None:
        # Not the speculative base's: it builds fused draft heads from a bf16 `lm_head` weight.
        DecoderModelForCausalLM.cache_derived_state(self)

    def post_load_weights(self):
        # Not the speculative base's: it prepares vocabulary-sharded sampling of a bf16 head.
        DecoderModelForCausalLM.post_load_weights(self)
        self.model.post_load_weights()
        if self.draft_model is not None and not getattr(self, "_drafter_tuned", False):
            self._drafter_tuned = True
            self._tune_drafter()

    def _tune_drafter(self) -> None:
        """The draft-chain reductions (`_DRAFT_VOCAB_ENV` and `_DRAFT_NVFP4_ENV`, both on by default),
        built after the core's weight copies and before warmup captures the decode graphs."""
        core = self.model
        device = core.w["embed"].device
        spec = os.environ.get(_DRAFT_VOCAB_ENV)
        ids = _draft_vocab_ids(spec, core.vocab, device)
        if ids is not None:
            self.draft_model.lm_head = _DraftLMHead(core, ids)
            self.spec_worker._d2t = ids - torch.arange(ids.numel(), dtype=ids.dtype, device=device)
            logger.info(
                f"qwen3_5 target: draft lm_head over {ids.numel()} of {core.vocab} tokens "
                f"({spec or 'bundled draft_vocab.py'})"
            )
        nvfp4 = os.environ.get(_DRAFT_NVFP4_ENV, _DRAFT_NVFP4_DEFAULT)
        if nvfp4 != "0":
            keys = None if nvfp4 == "1" else [k for k in nvfp4.split(",") if k]
            names = []
            for layer in self.draft_model.mtp_layers:
                for name, mod in layer.named_modules():
                    if (
                        isinstance(mod, Linear)
                        and (keys is None or any(k in name for k in keys))
                        and getattr(mod, "weight", None) is not None
                        and mod.weight.dtype == torch.bfloat16
                        and mod.weight.dim() == 2
                        and getattr(mod, "bias", None) is None
                    ):
                        mod.forward = _Nvfp4Proj(_bf16_to_nvfp4_values(mod.weight.data), mod)
                        names.append(name)
            logger.info(f"qwen3_5 target: MTP-layer linears on NVFP4 decode copies: {names}")
