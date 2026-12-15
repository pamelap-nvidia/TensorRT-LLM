/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The attention op of the target's 16 attention layers. It takes the fused [Q | K | V] rows the target's
// qkv_gemma_rmsnorm_rope_gate wrote (RoPE and the q/k norms already applied) and, per step:
//  - context rows [0, numCtxTokens) of sequences [0, numContexts): sequence offsets and FMHA scales
//    (invokeBuildDecoderInfo), K/V appended to the FP8 paged cache and Q quantized to FP8 (invokeQKVPreprocessing),
//    then the target's SM120 context FMHA (csrc/fmha) over the cached prefix and the chunk;
//  - generation rows [numCtxTokens, tokens) of the remaining sequences: K/V of the new token appended and Q copied
//    (invokeQKVPreprocessing), then the target's XQA decode kernel (csrc/xqa) with the shared-prefix pass.
// It reproduces what TensorRT-LLM's attention op runs for this configuration (head size 256, 12 query / 2 KV heads per
// rank at TP2, BF16, FP8 KV cache, paged context FMHA, beam width 1, no speculative decoding), with this target's
// kernels.

#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/csrc/contextFmhaSm120Run.h"
#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/csrc/xqaDecodeSm120.h"
#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/csrc/xqaSpecDecSm120.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/gptKernels.h"
#include "tensorrt_llm/kernels/kvCacheUtils.h"
#include "tensorrt_llm/kernels/unfusedAttentionKernels.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"
#include "tensorrt_llm/thop/thUtils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

using torch::Tensor;
namespace tk = tensorrt_llm::kernels;

TRTLLM_MV2_NAMESPACE_BEGIN

namespace
{

// TP2: this rank's half of the checkpoint's 24 query / 4 KV heads.
constexpr int kQHeads = 12;
constexpr int kKvHeads = 2;
constexpr int kHeadSize = 256;
constexpr int kQWidth = kQHeads * kHeadSize;                    // 3072
constexpr int kQkvWidth = (kQHeads + 2 * kKvHeads) * kHeadSize; // 4096
constexpr size_t kAlign = 256;

size_t alignUp(size_t a)
{
    return (a + kAlign - 1) / kAlign * kAlign;
}

// The op's workspace, carved in this order (each slice 256-byte aligned). Context and generation slices do not
// overlap, so a mixed step's generation part never waits on the context part's buffers.
struct WorkspaceLayout
{
    size_t cuQ, cuKv, tokensInfo, qFp8, bmm1, bmm2, tileCounter, split, genQ, xqaScratch, total;

    WorkspaceLayout(int64_t maxTokens, int64_t maxSeqs)
    {
        size_t o = 0;
        auto take = [&o](size_t bytes)
        {
            size_t const at = o;
            o += alignUp(bytes);
            return at;
        };
        cuQ = take(sizeof(int32_t) * (maxSeqs + 1));
        cuKv = take(sizeof(int32_t) * (maxSeqs + 1));
        tokensInfo = take(sizeof(int2) * maxTokens);
        qFp8 = take(size_t{kQWidth} * maxTokens);
        bmm1 = take(sizeof(float) * 2);
        bmm2 = take(sizeof(float));
        tileCounter = take(sizeof(uint32_t));
        split = take(kernels::contextFmhaSm120SplitWorkspaceBytes());
        genQ = take(sizeof(__nv_bfloat16) * kQWidth * maxSeqs);
        xqaScratch = take(kernels::xqaSm120ScratchBytes());
        total = o;
    }
};

int multiProcessorCount(int device)
{
    static int cached[64] = {};
    TORCH_CHECK(device >= 0 && device < 64, "device index out of range");
    if (cached[device] == 0)
    {
        TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&cached[device], cudaDevAttrMultiProcessorCount, device));
    }
    return cached[device];
}

int hostMax(Tensor const& t, int64_t lo, int64_t hi)
{
    auto const* p = t.data_ptr<int32_t>();
    return *std::max_element(p + lo, p + hi);
}

// TRTLLM_Q27_VERIFY_SPLIT when it is unset or empty.
constexpr char const* kDefaultVerifySplit = "auto";
// "auto": one CTA wave while that splits each request's KV at least kAutoMinSplits ways (batch <= 5 on 188 SMs), else
// kAutoWaves waves. With AgentX's uneven contexts a one-wave split leaves each call bound by the longest request (1 or
// 2 splits from a batch of 16); 4 waves cut one layer's verify attention on AgentX-like lengths to 0.53-0.88x at graph
// batches 8-32 and cost uniform lengths 0.5-7%, while more splits than one wave slow batches of 1-2 (P13, 2026-12-07).
constexpr int kAutoMinSplits = 8;
constexpr int kAutoWaves = 4;

// TRTLLM_Q27_VERIFY_SPLIT (read once): "auto" (the default, above); "wave", one CTA wave (SMs / (batch x KV heads)
// splits); "w<k>", k waves; "min<k>", one wave but at least k splits; "<k>", k splits. Returns (kind, k) with kind
// 'a' (auto), 'w' (waves), 'm' (at least) or 'n' (fixed).
std::pair<char, int> const& verifySplitSetting()
{
    static std::pair<char, int> const setting = []
    {
        char const* e = std::getenv("TRTLLM_Q27_VERIFY_SPLIT");
        std::string const v = e != nullptr && *e != '\0' ? e : kDefaultVerifySplit;
        if (v == "auto")
        {
            return std::make_pair('a', 0);
        }
        if (v == "wave")
        {
            return std::make_pair('w', 1);
        }
        char kind = 'n';
        std::string digits = v;
        if (v.rfind("min", 0) == 0)
        {
            kind = 'm';
            digits = v.substr(3);
        }
        else if (v[0] == 'w')
        {
            kind = 'w';
            digits = v.substr(1);
        }
        bool const ok = !digits.empty() && digits.size() <= 4
            && std::all_of(digits.begin(), digits.end(), [](unsigned char c) { return std::isdigit(c) != 0; })
            && std::stoi(digits) >= 1;
        TORCH_CHECK(
            ok, "TRTLLM_Q27_VERIFY_SPLIT=", v, ": expected auto, wave, w<k>, min<k> or <k> with 1 <= k <= 9999");
        return std::make_pair(kind, std::stoi(digits));
    }();
    return setting;
}

// The verify launch's KV split count per (request, KV head). A decode CUDA graph freezes the launch, so the count
// follows the (padded) batch alone; splits past a short KV find no tile and merge as empty. The last CTA of a
// (request, KV head) to finish does the merge, so the CTAs need not be co-resident and more than one wave is fine.
// Capped by the sub-sequences the multi-block scratch holds.
int verifyMultiBlock(int n, int sms)
{
    auto const [kind, k] = verifySplitSetting();
    int const seqs = n * static_cast<int>(kernels::kXqaSm120KvHeads);
    int const oneWave = std::max(1, sms / seqs);
    int mb = k;
    if (kind == 'a')
    {
        mb = oneWave >= kAutoMinSplits ? oneWave : kAutoWaves * sms / seqs;
    }
    else if (kind == 'w')
    {
        mb = k * sms / seqs;
    }
    else if (kind == 'm')
    {
        mb = std::max(oneWave, k);
    }
    int const cap = static_cast<int>(kernels::xqaSm120SpecDecMaxSubSeqs()) / seqs;
    return std::clamp(mb, 1, std::max(1, cap));
}

// The layer's KV cache view for sequences [seqOffset, seqOffset + batch) (as the stock op builds it).
tk::KVBlockArray kvCacheView(Tensor const& blockOffsets, Tensor const& hostPoolPointers, Tensor const& hostPoolMapping,
    int64_t layerIdx, int64_t seqOffset, int batch, int tokensPerBlock, int maxSeqLen)
{
    auto const* mapping = hostPoolMapping.data_ptr<int32_t>();
    int32_t const poolIdx = mapping[layerIdx * hostPoolMapping.size(1) + 0];
    int32_t const layerInPool = mapping[layerIdx * hostPoolMapping.size(1) + 1];
    int64_t const pointerStride = hostPoolPointers.numel() / hostPoolPointers.size(0);
    auto const* pointers = hostPoolPointers.data_ptr<int64_t>();
    int32_t const bytesPerToken = kKvHeads * kHeadSize; // FP8
    int64_t const bytesPerBlock = int64_t{tokensPerBlock} * bytesPerToken;
    int64_t const layerOffset = int64_t{layerInPool} * 2 * bytesPerBlock;
    auto* primary = reinterpret_cast<char*>(pointers[poolIdx * pointerStride + 0]) + layerOffset;
    void* secondary = nullptr;
    if (pointerStride > 1 && pointers[poolIdx * pointerStride + 1] != 0)
    {
        secondary = reinterpret_cast<char*>(pointers[poolIdx * pointerStride + 1]) + layerOffset;
    }
    int32_t const maxBlocksPerSeq = static_cast<int32_t>(blockOffsets.size(-1));
    auto* offsets = reinterpret_cast<tk::KVBlockArray::DataType*>(blockOffsets.index({poolIdx, seqOffset}).data_ptr());
    return tk::KVBlockArray(batch, maxBlocksPerSeq, tokensPerBlock, bytesPerToken, maxSeqLen, maxSeqLen,
        /*sinkTokenLen=*/0, /*canUseOneMoreBlock=*/false, primary, secondary, offsets);
}

template <typename P>
void setNoRope(P& p)
{
    // The target applies RoPE itself (qkv_gemma_rmsnorm_rope_gate); the op sees learned-absolute positions.
    p.rotary_embedding_dim = 0;
    p.rotary_embedding_base = 10000.f;
    p.rotary_scale_type = tk::RotaryScalingType::kNONE;
    p.rotary_embedding_scale = 1.f;
    p.rotary_embedding_max_positions = 1024;
    p.position_embedding_type = tk::PositionEmbeddingType::kLEARNED_ABSOLUTE;
    p.rotary_vision_start = -1;
    p.rotary_vision_length = -1;
}

// Generation rows, one token per sequence: each token's K/V appended to the FP8 cache at its sequence's last position
// (cacheSeqLens[i] - 1) and its Q copied to genQ ([batch][12][256] BF16) -- TensorRT-LLM's exported generation-phase
// QKV preprocessing.
void appendGenerationKv(__nv_bfloat16* qkvGen, __nv_bfloat16* genQ, tk::KVBlockArray const& kv, int const* cacheSeqLens,
    int batch, int maxKv, float const* kvScaleOrigQuant, int window, int sms, int2* tokensInfo, cudaStream_t stream)
{
    tk::QKVPreprocessingParams<__nv_bfloat16, tk::KVBlockArray> pre;
    pre.qkv_input = qkvGen;
    pre.quantized_qkv_output = nullptr;
    pre.q_output = genQ;
    pre.kv_cache_buffer = kv;
    pre.tokens_info = tokensInfo; // unused in the generation kernel
    pre.seq_lens = nullptr;
    pre.cache_seq_lens = cacheSeqLens;
    pre.cu_seq_lens = nullptr;
    pre.qkv_scale_orig_quant = kvScaleOrigQuant;
    pre.batch_size = batch;
    pre.max_input_seq_len = 1;
    pre.max_kv_seq_len = maxKv;
    pre.cyclic_kv_cache_len = window;
    pre.token_num = batch;
    pre.remove_padding = true;
    pre.head_num = kQHeads;
    pre.kv_head_num = kKvHeads;
    pre.qheads_per_kv_head = kQHeads / kKvHeads;
    pre.size_per_head = kHeadSize;
    pre.cache_type = tk::KvCacheDataType::FP8;
    pre.separate_q_kv_output = true;
    pre.quantized_fp8_output = false;
    pre.generation_phase = true;
    pre.multi_processor_count = sms;
    setNoRope(pre);
    tk::invokeQKVPreprocessing(pre, stream);
}

} // namespace

int64_t attention_sm120_workspace_bytes(int64_t max_tokens, int64_t max_seqs)
{
    return static_cast<int64_t>(WorkspaceLayout(max_tokens, max_seqs).total);
}

int64_t attention_sm120_semaphore_words(int64_t max_seqs)
{
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    return static_cast<int64_t>(
        kernels::xqaSm120SemaphoreWords(static_cast<uint32_t>(max_seqs), multiProcessorCount(device)));
}

// qkv:                        [tokens, 8192] BF16, Q | K | V, RoPE applied. Not modified.
// output:                     [tokens, 6144] BF16
// sequence_length:            [seqs] int32 device: KV length including this step's tokens
// host_past_key_value_lengths [seqs] int32 host:   the same, on the host
// context_lengths:            [seqs] int32 device: tokens of this step's chunk (contexts)
// host_context_lengths:       [seqs] int32 host
// kv_cache_block_offsets:     [pools, max sequences, 2, max blocks per sequence] int32
// host_kv_cache_pool_pointers [pools, 2] (or [pools, 2, ...]) int64 host
// host_kv_cache_pool_mapping: [layers, 2] int32 host; layer_idx is the row of this layer
// kv_scale_orig_quant / kv_scale_quant_orig: [1] FP32 device
// workspace:                  attention_sm120_workspace_bytes(workspace_max_tokens, workspace_max_seqs) bytes
// semaphores:                 attention_sm120_semaphore_words(workspace_max_seqs) int32 words, zeroed once
// skip_leading_q_tiles:       the caller reads only each context's last row of output: context rows before that
//                             context's last q-tile may be left unwritten (contextFmhaSm120Run.h)
void attention_sm120(Tensor const& qkv, Tensor& output, int64_t num_contexts, int64_t num_ctx_tokens,
    Tensor const& sequence_length, Tensor const& host_past_key_value_lengths, Tensor const& context_lengths,
    Tensor const& host_context_lengths, Tensor const& kv_cache_block_offsets, Tensor const& host_kv_cache_pool_pointers,
    Tensor const& host_kv_cache_pool_mapping, int64_t layer_idx, int64_t tokens_per_block, int64_t max_seq_len,
    Tensor const& kv_scale_orig_quant, Tensor const& kv_scale_quant_orig, Tensor& workspace,
    int64_t workspace_max_tokens, int64_t workspace_max_seqs, Tensor& semaphores, double q_scaling,
    bool skip_leading_q_tiles, int64_t shared_prefix_min_batch)
{
    CHECK_TH_CUDA(qkv);
    CHECK_TH_CUDA(output);
    TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == kQkvWidth && qkv.scalar_type() == at::ScalarType::BFloat16
            && qkv.is_contiguous(),
        "qkv must be a contiguous [tokens, 8192] BF16 tensor");
    TORCH_CHECK(output.dim() == 2 && output.size(0) == qkv.size(0) && output.size(1) == kQWidth
            && output.scalar_type() == at::ScalarType::BFloat16 && output.is_contiguous(),
        "output must be a contiguous [tokens, 6144] BF16 tensor");
    TORCH_CHECK(tokens_per_block == kernels::kXqaSm120TokensPerPage, "the target's XQA kernel is built for ",
        kernels::kXqaSm120TokensPerPage, " tokens per KV page, got ", tokens_per_block);
    TORCH_CHECK(host_past_key_value_lengths.device().is_cpu() && host_context_lengths.device().is_cpu()
            && host_kv_cache_pool_pointers.device().is_cpu() && host_kv_cache_pool_mapping.device().is_cpu(),
        "host_* tensors must be on the host");
    int64_t const numTokens = qkv.size(0);
    int64_t const numSeqs = host_context_lengths.size(0);
    int64_t const numGenerations = numSeqs - num_contexts;
    int64_t const numGenTokens = numTokens - num_ctx_tokens;
    TORCH_CHECK(num_contexts >= 0 && numGenerations >= 0 && num_ctx_tokens >= 0 && numGenTokens == numGenerations,
        "attention_sm120: one token per generation request (tokens ", numTokens, ", context tokens ", num_ctx_tokens,
        ", sequences ", numSeqs, ", contexts ", num_contexts, ")");
    TORCH_CHECK(num_ctx_tokens <= workspace_max_tokens && numSeqs <= workspace_max_seqs,
        "attention_sm120: the step exceeds the workspace's sizing");
    WorkspaceLayout const ws(workspace_max_tokens, workspace_max_seqs);
    TORCH_CHECK(workspace.is_cuda() && static_cast<size_t>(workspace.numel() * workspace.element_size()) >= ws.total,
        "attention_sm120: workspace is smaller than attention_sm120_workspace_bytes");
    TORCH_CHECK(semaphores.is_cuda() && semaphores.scalar_type() == at::ScalarType::Int
            && semaphores.numel() >= attention_sm120_semaphore_words(workspace_max_seqs),
        "attention_sm120: semaphores is smaller than attention_sm120_semaphore_words");

    at::cuda::OptionalCUDAGuard const deviceGuard(device_of(qkv));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(qkv.get_device());
    int const sms = multiProcessorCount(qkv.get_device());
    auto* const base = static_cast<char*>(workspace.data_ptr());
    auto* const qkvPtr = static_cast<__nv_bfloat16*>(const_cast<void*>(qkv.data_ptr()));
    auto* const outPtr = static_cast<__nv_bfloat16*>(output.data_ptr());
    auto const* seqLens = sequence_length.data_ptr<int32_t>();
    auto const* ctxLens = context_lengths.data_ptr<int32_t>();
    auto const* kvScaleOrigQuant = kv_scale_orig_quant.data_ptr<float>();
    auto const* kvScaleQuantOrig = kv_scale_quant_orig.data_ptr<float>();
    float const hostBmm1Scale = 1.f / (std::sqrt(static_cast<float>(kHeadSize)) * static_cast<float>(q_scaling));
    int const tpb = static_cast<int>(tokens_per_block);
    int const window = static_cast<int>(max_seq_len);

    if (num_contexts > 0)
    {
        int const batch = static_cast<int>(num_contexts);
        int const tokens = static_cast<int>(num_ctx_tokens);
        int const maxQ = hostMax(host_context_lengths, 0, num_contexts);
        int const maxKv = hostMax(host_past_key_value_lengths, 0, num_contexts);
        auto* const cuQ = reinterpret_cast<int*>(base + ws.cuQ);
        auto* const cuKv = reinterpret_cast<int*>(base + ws.cuKv);
        auto* const tokensInfo = reinterpret_cast<int2*>(base + ws.tokensInfo);
        auto* const bmm1 = reinterpret_cast<float*>(base + ws.bmm1);
        auto* const bmm2 = reinterpret_cast<float*>(base + ws.bmm2);
        auto* const tileCounter = reinterpret_cast<uint32_t*>(base + ws.tileCounter);
        tk::KVBlockArray const kv = kvCacheView(kv_cache_block_offsets, host_kv_cache_pool_pointers,
            host_kv_cache_pool_mapping, layer_idx, 0, batch, tpb, window);

        tk::BuildDecoderInfoParams<__nv_bfloat16> info{};
        info.seqQOffsets = cuQ;
        info.seqKVOffsets = cuKv;
        info.precomputedSeqQOffsets = nullptr;
        info.precomputedSeqKVOffsets = nullptr;
        info.seqCpPartialOffsets = nullptr;
        info.cpSize = 1;
        info.packedMaskRowOffsets = nullptr;
        info.paddingOffsets = nullptr;
        info.tokensInfo = tokensInfo;
        info.encoderPaddingOffsets = nullptr;
        info.attentionMask = nullptr;
        info.seqQLengths = ctxLens;
        info.seqKVLengths = seqLens;
        info.batchSize = batch;
        info.maxQSeqLength = maxQ;
        info.maxEncoderQSeqLength = 0;
        info.attentionWindowSize = window;
        info.numTokens = tokens;
        info.removePadding = true;
        info.attentionMaskType = tk::AttentionMaskType::CAUSAL;
        info.fmhaTileCounter = tileCounter;
        info.quantScaleO = nullptr;
        info.dequantScaleQkv = kvScaleQuantOrig;
        info.separateQkvScales = false;
        info.fmhaHostBmm1Scale = hostBmm1Scale;
        info.fmhaBmm1Scale = bmm1;
        info.fmhaBmm2Scale = bmm2;
        info.rotaryEmbeddingScale = 1.f;
        info.rotaryEmbeddingBase = 10000.f;
        info.rotaryEmbeddingDim = 0;
        info.rotaryScalingType = tk::RotaryScalingType::kNONE;
        info.rotaryEmbeddingInvFreq = nullptr;
        info.rotaryEmbeddingInvFreqCache = nullptr;
        info.rotaryEmbeddingCoeffCache = nullptr;
        info.rotaryEmbeddingMaxPositions = 1024;
        tk::invokeBuildDecoderInfo(info, stream);

        tk::QKVPreprocessingParams<__nv_bfloat16, tk::KVBlockArray> pre;
        pre.qkv_input = qkvPtr;
        pre.quantized_qkv_output = nullptr;
        // The kernel writes FP8 Q here when quantized_fp8_output is set; the pointer type is the input type.
        pre.q_output = reinterpret_cast<__nv_bfloat16*>(base + ws.qFp8);
        pre.kv_cache_buffer = kv;
        pre.tokens_info = tokensInfo;
        pre.seq_lens = ctxLens;
        pre.cache_seq_lens = seqLens;
        pre.cu_seq_lens = cuQ;
        pre.cu_kv_seq_lens = cuKv;
        pre.rotary_embedding_inv_freq = nullptr;
        pre.qkv_scale_orig_quant = kvScaleOrigQuant;
        pre.batch_size = batch;
        pre.max_input_seq_len = maxQ;
        pre.max_kv_seq_len = maxKv;
        pre.cyclic_kv_cache_len = window;
        pre.token_num = tokens;
        pre.remove_padding = true;
        pre.head_num = kQHeads;
        pre.kv_head_num = kKvHeads;
        pre.qheads_per_kv_head = kQHeads / kKvHeads;
        pre.size_per_head = kHeadSize;
        pre.cache_type = tk::KvCacheDataType::FP8;
        pre.separate_q_kv_output = true;
        pre.quantized_fp8_output = true;
        pre.generation_phase = false;
        pre.multi_processor_count = sms;
        pre.is_last_chunk = true;
        setNoRope(pre);
        tk::invokeQKVPreprocessing(pre, stream);

        kernels::ContextFmhaSm120Args fmha{};
        fmha.qFp8 = base + ws.qFp8;
        fmha.output = outPtr;
        fmha.cuQSeqlens = cuQ;
        fmha.cuKvSeqlens = cuKv;
        fmha.kvCache = kv;
        fmha.batch = batch;
        fmha.maxQSeqLen = maxQ;
        fmha.slidingWindowSize = window;
        fmha.hostBmm1Scale = hostBmm1Scale;
        fmha.bmm1ScaleDevice = bmm1;
        fmha.bmm2ScaleDevice = bmm2;
        fmha.tileCounter = tileCounter;
        fmha.splitWorkspace = base + ws.split;
        fmha.skipLeadingQTiles = skip_leading_q_tiles;
        fmha.multiProcessorCount = sms;
        fmha.qTokens = tokens;
        fmha.hostKvLen = batch == 1 ? host_past_key_value_lengths.data_ptr<int32_t>()[0] : -1;
        // The TMA kernel runs 128-row q-tiles and splits along KV only for a single sequence: a batch holding a chunk
        // of under 64 rows next to others stays on the fmha_v2 kernel (64-row q-tiles, last q-tile split for 1 to 3
        // sequences), where that chunk's q-tiles would otherwise each stream the whole cached prefix for a few rows.
        int minQ = maxQ;
        for (int i = 0; i < batch; ++i)
        {
            minQ = std::min(minQ, static_cast<int>(host_context_lengths.data_ptr<int32_t>()[i]));
        }
        fmha.allowTma = batch == 1 || minQ >= 64;
        fmha.minQSeqLen = minQ;
        kernels::runContextFmhaSm120(fmha, stream);
    }

    if (numGenerations > 0)
    {
        int const batch = static_cast<int>(numGenerations);
        int const maxKv = hostMax(host_past_key_value_lengths, num_contexts, numSeqs);
        tk::KVBlockArray const kv = kvCacheView(kv_cache_block_offsets, host_kv_cache_pool_pointers,
            host_kv_cache_pool_mapping, layer_idx, num_contexts, batch, tpb, window);
        auto* const genQ = reinterpret_cast<__nv_bfloat16*>(base + ws.genQ);
        int const* genSeqLens = seqLens + num_contexts;

        appendGenerationKv(qkvPtr + num_ctx_tokens * kQkvWidth, genQ, kv, genSeqLens, batch, maxKv, kvScaleOrigQuant,
            window, sms, reinterpret_cast<int2*>(base + ws.tokensInfo), stream);

        kernels::XqaSm120DecodeArgs x{};
        x.output = outPtr + num_ctx_tokens * kQWidth;
        x.q = genQ;
        x.kvPool = kv.mPrimaryPoolPtr;
        x.kvPageList = reinterpret_cast<int32_t const*>(kv.data);
        x.seqLens = reinterpret_cast<uint32_t const*>(genSeqLens);
        x.maxNbPagesPerSeq = static_cast<uint32_t>(kv.mMaxBlocksPerSeq);
        x.batch = static_cast<uint32_t>(batch);
        x.slidingWindowSize = static_cast<uint32_t>(window);
        x.qScale = static_cast<float>(q_scaling);
        x.kvCacheScale = kvScaleQuantOrig;
        x.semaphores = reinterpret_cast<uint32_t*>(semaphores.data_ptr<int32_t>());
        x.scratch = base + ws.xqaScratch;
        x.multiBlock
            = kernels::xqaSm120MultiBlockCount(static_cast<uint32_t>(batch), static_cast<uint32_t>(maxKv), sms);
        x.sharedPrefixMinBatch = static_cast<uint32_t>(shared_prefix_min_batch);
        x.multiProcessorCount = sms;
        x.enablePdl = tensorrt_llm::common::getEnvEnablePDL();
        kernels::xqaSm120Decode(x, stream);
    }
}

// The MTP verify step: `q_seq_len` query rows per request (request-major), the request's draft chain. Their K/V are
// appended as `tokens` single-token sequences (row r * p + t with KV length sequence_length_x[r * p + t], tables
// kv_cache_block_offsets_x); then one spec-dec XQA launch attends each request's p rows together over its whole KV
// (length sequence_length[r], table kv_cache_block_offsets), the causal pattern among the new tokens from spec_mask
// ([tokens] packed bits, row r * p + t = (1 << (t + 1)) - 1). Each KV page is read once per request, not once per row.
void attention_sm120_verify(Tensor const& qkv, Tensor& output, int64_t q_seq_len, Tensor const& sequence_length_x,
    Tensor const& kv_cache_block_offsets_x, Tensor const& sequence_length, Tensor const& host_past_key_value_lengths,
    Tensor const& kv_cache_block_offsets, Tensor const& host_kv_cache_pool_pointers,
    Tensor const& host_kv_cache_pool_mapping, int64_t layer_idx, int64_t tokens_per_block, int64_t max_seq_len,
    Tensor const& kv_scale_orig_quant, Tensor const& kv_scale_quant_orig, Tensor& workspace,
    int64_t workspace_max_tokens, int64_t workspace_max_seqs, Tensor& semaphores, Tensor const& spec_mask,
    double q_scaling)
{
    CHECK_TH_CUDA(qkv);
    CHECK_TH_CUDA(output);
    TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == kQkvWidth && qkv.scalar_type() == at::ScalarType::BFloat16
            && qkv.is_contiguous(),
        "qkv must be a contiguous [tokens, 8192] BF16 tensor");
    TORCH_CHECK(output.dim() == 2 && output.size(0) == qkv.size(0) && output.size(1) == kQWidth
            && output.scalar_type() == at::ScalarType::BFloat16 && output.is_contiguous(),
        "output must be a contiguous [tokens, 6144] BF16 tensor");
    TORCH_CHECK(tokens_per_block == kernels::kXqaSm120TokensPerPage, "the target's XQA kernel is built for ",
        kernels::kXqaSm120TokensPerPage, " tokens per KV page, got ", tokens_per_block);
    TORCH_CHECK(host_past_key_value_lengths.device().is_cpu() && host_kv_cache_pool_pointers.device().is_cpu()
            && host_kv_cache_pool_mapping.device().is_cpu(),
        "host_* tensors must be on the host");
    int64_t const tokens = qkv.size(0);
    TORCH_CHECK(q_seq_len >= 1 && q_seq_len <= kernels::kXqaSm120SpecDecMaxQSeqLen && tokens % q_seq_len == 0,
        "attention_sm120_verify: ", tokens, " rows are not whole chains of q_seq_len ", q_seq_len, " (at most ",
        kernels::kXqaSm120SpecDecMaxQSeqLen, ")");
    int64_t const n = tokens / q_seq_len;
    TORCH_CHECK(sequence_length_x.is_cuda() && sequence_length_x.scalar_type() == at::ScalarType::Int
            && sequence_length_x.numel() >= tokens && sequence_length.is_cuda()
            && sequence_length.scalar_type() == at::ScalarType::Int && sequence_length.numel() >= n
            && host_past_key_value_lengths.numel() >= n,
        "attention_sm120_verify: KV lengths must cover every row and request (int32)");
    TORCH_CHECK(spec_mask.is_cuda() && spec_mask.scalar_type() == at::ScalarType::Int && spec_mask.numel() >= tokens,
        "attention_sm120_verify: spec_mask must hold one int32 word per row");
    TORCH_CHECK(tokens <= workspace_max_seqs, "attention_sm120_verify: the step exceeds the workspace's sizing");
    WorkspaceLayout const ws(workspace_max_tokens, workspace_max_seqs);
    TORCH_CHECK(workspace.is_cuda() && static_cast<size_t>(workspace.numel() * workspace.element_size()) >= ws.total,
        "attention_sm120_verify: workspace is smaller than attention_sm120_workspace_bytes");
    TORCH_CHECK(semaphores.is_cuda() && semaphores.scalar_type() == at::ScalarType::Int
            && semaphores.numel() >= attention_sm120_semaphore_words(workspace_max_seqs),
        "attention_sm120_verify: semaphores is smaller than attention_sm120_semaphore_words");

    at::cuda::OptionalCUDAGuard const deviceGuard(device_of(qkv));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(qkv.get_device());
    int const sms = multiProcessorCount(qkv.get_device());
    auto* const base = static_cast<char*>(workspace.data_ptr());
    auto* const genQ = reinterpret_cast<__nv_bfloat16*>(base + ws.genQ);
    int const tpb = static_cast<int>(tokens_per_block);
    int const window = static_cast<int>(max_seq_len);
    int const maxKv = hostMax(host_past_key_value_lengths, 0, n);

    tk::KVBlockArray const kvx = kvCacheView(kv_cache_block_offsets_x, host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping, layer_idx, 0, static_cast<int>(tokens), tpb, window);
    appendGenerationKv(static_cast<__nv_bfloat16*>(const_cast<void*>(qkv.data_ptr())), genQ, kvx,
        sequence_length_x.data_ptr<int32_t>(), static_cast<int>(tokens), maxKv, kv_scale_orig_quant.data_ptr<float>(),
        window, sms, reinterpret_cast<int2*>(base + ws.tokensInfo), stream);

    tk::KVBlockArray const kv = kvCacheView(kv_cache_block_offsets, host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping, layer_idx, 0, static_cast<int>(n), tpb, window);
    kernels::XqaSm120SpecDecArgs x{};
    x.output = output.data_ptr();
    x.q = genQ;
    x.kvPool = kv.mPrimaryPoolPtr;
    x.kvPageList = reinterpret_cast<int32_t const*>(kv.data);
    x.seqLens = reinterpret_cast<uint32_t const*>(sequence_length.data_ptr<int32_t>());
    x.mask = reinterpret_cast<uint32_t const*>(spec_mask.data_ptr<int32_t>());
    x.maxNbPagesPerSeq = static_cast<uint32_t>(kv.mMaxBlocksPerSeq);
    x.batch = static_cast<uint32_t>(n);
    x.qSeqLen = static_cast<uint32_t>(q_seq_len);
    x.slidingWindowSize = static_cast<uint32_t>(window);
    x.qScale = static_cast<float>(q_scaling);
    x.kvCacheScale = kv_scale_quant_orig.data_ptr<float>();
    x.semaphores = reinterpret_cast<uint32_t*>(semaphores.data_ptr<int32_t>());
    x.scratch = base + ws.xqaScratch;
    x.multiBlock = static_cast<uint32_t>(verifyMultiBlock(static_cast<int>(n), sms));
    x.enablePdl = tensorrt_llm::common::getEnvEnablePDL();
    kernels::xqaSm120SpecDec(x, stream);
}

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("attention_sm120_workspace_bytes(int max_tokens, int max_seqs) -> int");
    m.def("attention_sm120_semaphore_words(int max_seqs) -> int");
    m.def(
        "attention_sm120(Tensor qkv, Tensor(a!) output, int num_contexts, int num_ctx_tokens, Tensor sequence_length,"
        " Tensor host_past_key_value_lengths, Tensor context_lengths, Tensor host_context_lengths,"
        " Tensor kv_cache_block_offsets, Tensor host_kv_cache_pool_pointers, Tensor host_kv_cache_pool_mapping,"
        " int layer_idx, int tokens_per_block, int max_seq_len, Tensor kv_scale_orig_quant,"
        " Tensor kv_scale_quant_orig, Tensor(b!) workspace, int workspace_max_tokens, int workspace_max_seqs,"
        " Tensor(c!) semaphores, float q_scaling, bool skip_leading_q_tiles, int shared_prefix_min_batch) -> ()");
    m.def(
        "attention_sm120_verify(Tensor qkv, Tensor(a!) output, int q_seq_len, Tensor sequence_length_x,"
        " Tensor kv_cache_block_offsets_x, Tensor sequence_length, Tensor host_past_key_value_lengths,"
        " Tensor kv_cache_block_offsets, Tensor host_kv_cache_pool_pointers, Tensor host_kv_cache_pool_mapping,"
        " int layer_idx, int tokens_per_block, int max_seq_len, Tensor kv_scale_orig_quant,"
        " Tensor kv_scale_quant_orig, Tensor(b!) workspace, int workspace_max_tokens, int workspace_max_seqs,"
        " Tensor(c!) semaphores, Tensor spec_mask, float q_scaling) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("attention_sm120_workspace_bytes", &TRTLLM_MV2_NS::attention_sm120_workspace_bytes);
    m.impl("attention_sm120_semaphore_words", &TRTLLM_MV2_NS::attention_sm120_semaphore_words);
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("attention_sm120", &TRTLLM_MV2_NS::attention_sm120);
    m.impl("attention_sm120_verify", &TRTLLM_MV2_NS::attention_sm120_verify);
}
