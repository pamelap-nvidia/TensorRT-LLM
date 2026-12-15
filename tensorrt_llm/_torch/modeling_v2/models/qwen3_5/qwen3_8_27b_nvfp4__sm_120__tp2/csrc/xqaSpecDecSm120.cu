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

// The XQA kernel of xqaDecodeSm120.cu compiled a second time, for the MTP verify step: SPEC_DEC with a chain of draft
// tokens (IS_SPEC_DEC_TREE = 0, the causal pattern among the new tokens comes from a packed mask) and 32 query rows per
// CTA (M_TILESIZE, as TensorRT-LLM's XQA JIT picks for qSeqLen * headGrpSize > 16). The other macros are the decode
// unit's. GENERATE_CUBIN stays undefined, so the kernel and its shared-memory size are local to this translation unit;
// mha.cu's two host functions with external linkage are renamed so that they do not collide with the decode unit's.

#ifndef NDEBUG
#define NDEBUG 1
#endif
#define HEAD_ELEMS 256
#define BEAM_WIDTH 1
#define CACHE_ELEM_ENUM 2
#define TOKENS_PER_PAGE 32
#define HEAD_GRP_SIZE 6
#define M_TILESIZE 32
#define SPEC_DEC 1
#define IS_SPEC_DEC_TREE 0
#define USE_CUSTOM_BARRIER 1
#define SLIDING_WINDOW 1
#define LOW_PREC_OUTPUT 0
#define USE_INPUT_KV 0
#define ROPE_STYLE 0
#define ROPE_ELEMS 256
#define SKIP_SOFTMAX_ATTN 0
#define INPUT_FP16 0
#define DTYPE __nv_bfloat16

#define computeNbSubSeqPerSeqMHA computeNbSubSeqPerSeqMHASpecDecSm120Tp2
#define launchMHA launchMHASpecDecSm120Tp2
#include "xqa/mha.cu"
#undef computeNbSubSeqPerSeqMHA
#undef launchMHA

#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/csrc/xqaDecodeSm120.h"
#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/csrc/xqaSpecDecSm120.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <mutex>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace
{

static_assert(TOKENS_PER_PAGE == kXqaSm120TokensPerPage, "");
static_assert(kXqaSm120SpecDecMaxQSeqLen * HEAD_GRP_SIZE <= M_TILESIZE, "one token block per KV head");

uint32_t specDecSmem()
{
    static uint32_t smem = 0;
    static std::once_flag once;
    std::call_once(once,
        []()
        {
            TLLM_CUDA_CHECK(cudaMemcpyFromSymbol(&smem, smemSize, sizeof(smemSize)));
            TLLM_CUDA_CHECK(cudaFuncSetAttribute(kernel_mha, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        });
    return smem;
}

} // namespace

uint32_t xqaSm120SpecDecMaxSubSeqs()
{
    // kernel_mha's multi-block layout (mha.cu): the row maxes, the row sums, then the partial output tiles of all
    // sub-sequences, each segment aligned to its element size. n fits if roundUp(2 n rowBytes, tileBytes) + n tileBytes
    // <= the scratch, which (scratch - tileBytes) / (2 rowBytes + tileBytes) guarantees.
    constexpr size_t rowBytes = sizeof(SMemWarpRowMax);
    constexpr size_t tileBytes
        = sizeof(Vec<Array2D<LdGrain, nbValidRows, SharedMem::XSmemBuffer::cols>, gemm1WarpsPerGrp>);
    return static_cast<uint32_t>((xqaSm120ScratchBytes() - tileBytes) / (2 * rowBytes + tileBytes));
}

void xqaSm120SpecDec(XqaSm120SpecDecArgs const& a, cudaStream_t stream)
{
    TLLM_CHECK(a.batch >= 1 && a.multiBlock >= 1);
    TLLM_CHECK_WITH_INFO(a.qSeqLen >= 1 && a.qSeqLen <= kXqaSm120SpecDecMaxQSeqLen,
        "XQA spec-dec: %u query tokens per request, at most %u fit one CTA", a.qSeqLen, kXqaSm120SpecDecMaxQSeqLen);
    uint32_t const smem = specDecSmem();
    KVCacheList<true> const cacheList{static_cast<GMemKVCacheHead*>(a.kvPool),
        reinterpret_cast<KVCachePageIndex const*>(a.kvPageList), a.seqLens, a.maxNbPagesPerSeq};
    auto const* q = static_cast<IOHead const*>(a.q);
    auto* const output = static_cast<OutputHead*>(a.output);
    uint32_t const nbKHeads = kXqaSm120KvHeads;
    uint32_t const nbTokenBlocksPerGrp = divUp(a.qSeqLen * HEAD_GRP_SIZE, uint32_t{rowsPerBlock});
    size_t const nbSubSeq = size_t{a.multiBlock} * nbKHeads * nbTokenBlocksPerGrp * a.batch;
    TLLM_CHECK_WITH_INFO(a.multiBlock == 1 || nbSubSeq <= xqaSm120SpecDecMaxSubSeqs(),
        "XQA spec-dec: %u splits x %u KV heads x batch %u = %zu sub-sequences, more than the %u the multi-block "
        "scratch holds",
        a.multiBlock, nbKHeads, a.batch, nbSubSeq, xqaSm120SpecDecMaxSubSeqs());

    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute attr[1];
    cfg.gridDim = dim3(a.multiBlock, nbKHeads * nbTokenBlocksPerGrp, a.batch);
    cfg.blockDim = dim3(warp_size * ctaShapeInWarps.x, ctaShapeInWarps.y, ctaShapeInWarps.z);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = a.enablePdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel_mha, a.qSeqLen, nbKHeads, uint32_t{HEAD_GRP_SIZE},
        static_cast<SeqLenDataType const*>(nullptr), a.slidingWindowSize, a.qScale, output, q,
        reinterpret_cast<MaskType const*>(a.mask), static_cast<float const*>(nullptr), cacheList, a.batch,
        a.kvCacheScale, a.semaphores, a.scratch, static_cast<uint32_t const*>(nullptr), 0U));
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
