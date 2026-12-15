# `qwen3_8_27b_nvfp4__sm_120__tp2`

Qwen3.8-27B (family `qwen3_5`, architecture `Qwen3_5ForConditionalGeneration`), the dense
Qwen3.5 Gated-DeltaNet hybrid split over two RTX PRO 6000 Blackwell GPUs by tensor parallelism
(`tensor_parallel_size: 2`; no pipeline, context or attention-data parallelism), for the
high-interactivity end of long shared-prefix serving. Each rank holds half of every layer: 12 q /
2 kv attention heads, 8 key / 24 value Gated-DeltaNet heads and 8704 of the MLP's 17408
intermediate columns (`weights.py` slices the checkpoint per rank). A layer's attention or
Gated-DeltaNet output projection and its MLP down projection each leave a partial sum that one
NCCL all-reduce sums over the two ranks (on PCIe every TensorRT-LLM all-reduce strategy is NCCL);
the embedding, the norms and both lm_heads are replicated, on kernels chosen by the row count
alone, so both ranks pick the same tokens. Apart from that split it is the
`qwen3_8_27b_nvfp4__sm_120__tp1` target's code, and the rest of this page describes both. It
claims the ModelOpt MIXED_PRECISION checkpoint (FP8
attention and Gated-DeltaNet projections, NVFP4 MLP and lm_head) with an fp8 KV cache
(`kv_cache_config.dtype='fp8'`) and the quantized recurrent-state pool (int16 row codes with
fp32 row scales in an int8-typed pool, `kv_cache_config.mamba_ssm_cache_dtype='int8'`, which only a target that claims the model may
ask for), with or without MTP-Eagle one-model speculative decoding, and with prefill steps run eagerly or, under
`prefill_cuda_graph_backend: breakable`, as breakable CUDA graphs: the row-wise work replays
from the graph and each layer's attention core and Gated-DeltaNet recurrence run eagerly
between its segments (`piecewise` is declined: it would torch.compile the model). The vision half of the
composite checkpoint is not part of it: it serves text, and a request carrying images or video
fails with an error that names `modeling_v2='off'`.

Every projection is routed by the step's row count: the FP8 projections run load-time NVFP4
copies of their weights (a CUDA-core W4A16 GEMV at the fewest rows, W4A16 Marlin up to 32 or 64
rows, W4A4 above), and the producers before a W4A4 GEMM quantize in their own epilogue. Its own
CUDA kernels live in `csrc/` and build into `libth_modeling_v2_qwen3_5.so`: the W4A16 GEMV
(plain and with the fused conv1d update), a cuda-core W4A4 GEMM for decode rows, the Marlin
W4A16 GEMM with launch tables for the tp1 target's shapes (`marlin/`; this target's halved
projections take its generic launch), the gate_up GEMM with
the SwiGLU + NVFP4 epilogue, and the attention op: the engine's KV-cache append, then the
SM120 e4m3 head-256 prompt attention (`fmha/`) and the XQA decode kernel compiled ahead of time
(`xqa/`, with the one-wave multi-block cap and the shared-prefix (cascade) pass). The prompt
attention runs a TMA kernel (`fmha/contextFmhaSm120Tma.cu`: 128-row q-tiles, one CTA per SM, a
TMA loader warpgroup, the last partial wave of one long-prefix sequence split along KV; where the
caller reads only each sequence's last row, as the MTP drafter's first pass and the final layer
without MTP do, each sequence's last q-tile alone, split along KV over one wave); the
fmha_v2-derived kernel (`fmha/contextFmhaSm120.cu`, with its own last-q-tile split) keeps
batches that hold a chunk under 64 rows next to other sequences, and
`TRTLLM_Q27_CTX_FMHA=v2`. Under MTP the verify rows of every step, decode or mixed, run the XQA
kernel built with SPEC_DEC (`xqaSpecDecSm120.cu`), which reads a request's KV once for its
1 + draft_len rows; a mixed step's prompt attention then sees the contexts alone
(`TRTLLM_Q27_MIXED_VERIFY_ATTN=fmha` runs the chains through it as short contexts instead).
The MTP drafter's first draft pass of a step keeps one row per request (a context's last, a
generation request's last accepted): its MLP and final norm run on those rows only (the draft
loop's row pick; `TLLM_SPEC_DISABLE_DRAFT_ROW_PICK=1` runs every row), and its attention runs on
this op as a target layer's does, on the drafter's own KV cache when it has one: the context FMHA
over each context's last q-tile in a step with context rows (the engine's fmha_v2 runs every
row, in about twice a target layer's time), the verify step's
SPEC_DEC launch in a decode step (the engine's XQA tiles the 4 x 6 rows of a KV head in two
16-row blocks). `TRTLLM_Q27_DRAFT_ATTN=prefill` keeps the engine's attention on decode steps,
`TRTLLM_Q27_DRAFT_ATTN=engine` on every step.

Where it differs from the built-in `Qwen3_5VLModel` at the same settings:

| | built-in | this target |
|---|---|---|
| FP8 projections | FP8 x FP8 (static input scales) | NVFP4 copies: W4A16 at decode rows, W4A4 above |
| lm_head | NVFP4 entry dequantized to a bf16 weight | the checkpoint's NVFP4, replicated on both ranks: W4A16 Marlin at every row count (two ranks' W4A4 autotuner tactics could round the logits differently) |
| recurrent state | bf16 | int16 rows with fp32 row scales |
| context softmax | `expf` | base-2 `ex2.approx` |
| shared-prefix decode | each request's KV walked alone | one prefix pass over all requests (FP8 Q/P), each suffix alone |
| final layer of a long prefill step | every row | gate, o_proj, MLP and final norm on the read rows only |
| MTP drafter's first pass with context rows | every row | attention (each context's last q-tile), MLP and final norm on one row per request |

The FP8 to NVFP4 requantization is lossy and is on whenever the target claims the deployment;
on the tp1 target SciCode scores 45.04 against 46.15 for the built-in path (bf16 recurrent state,
otherwise the same settings). On nvidia/Qwen3.8-27B-NVFP4 this target scores 96.89% on GSM8K
against the tp1 target's 96.97%, and picks the tp1 target's next token at 97.9% of positions (the
tp1 target agrees with itself under other batching at 97.4%). `modeling_v2='off'`
together with `kv_cache_config.mamba_ssm_cache_dtype='auto'` keeps the built-in numerics (the
int8 state pool exists only under this target). The Qwen3.8 deployment guide
(`docs/source/deployment-guide/deployment-guide-for-qwen3.8-qwen3.5-on-trtllm.md`) lists the
settings that select the target and its measured accuracy.

The target and the entries it owns are certified on sm_120.
