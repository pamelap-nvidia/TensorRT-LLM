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

#pragma once

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

// The MTP verify step's attention: the same XQA HMMA kernel as xqaDecodeSm120 (head size 256, 12 query / 2 KV heads,
// this rank's half, BF16 Q and output, FP8 paged KV with kXqaSm120TokensPerPage tokens per page), compiled with
// SPEC_DEC for a chain of qSeqLen query tokens per request (IS_SPEC_DEC_TREE = 0). One CTA holds a request's qSeqLen *
// 6 query rows of one KV head (up to 32 rows), so each KV tile is read once per request instead of once per draft
// position.
constexpr uint32_t kXqaSm120SpecDecMaxQSeqLen = 5; // 5 * 6 query heads <= 32 rows per CTA

struct XqaSm120SpecDecArgs
{
    void* output;              // [batch * qSeqLen][12][256] BF16, request-major
    void const* q;             // [batch * qSeqLen][12][256] BF16, RoPE applied, request-major
    void* kvPool;              // the layer's primary KV pool (as XqaSm120DecodeArgs::kvPool)
    int32_t const* kvPageList; // [batch][2][maxNbPagesPerSeq] page indices (KVBlockArray layout)
    uint32_t const* seqLens;   // [batch] KV length including all qSeqLen new tokens
    uint32_t const* mask;      // [batch * qSeqLen] packed causal bits: token t attends new tokens 0..t
    uint32_t maxNbPagesPerSeq;
    uint32_t batch;
    uint32_t qSeqLen;
    uint32_t slidingWindowSize; // the KV capacity (max_seq_len): no window
    float qScale;               // q_scaling
    float const* kvCacheScale;  // device [1]: dequantization scale of K and V
    uint32_t* semaphores;       // xqaSm120SemaphoreWords words for >= batch * 4 sequences, zeroed once
    void* scratch;              // xqaSm120ScratchBytes bytes
    uint32_t multiBlock;        // KV splits: one CTA per (split, KV head, request); multiBlock x 4 x batch must not
                                // exceed xqaSm120SpecDecMaxSubSeqs() unless it is 1
    bool enablePdl;
};

// The (split, KV head, request) partial results the multi-block mode can keep in the xqaSm120ScratchBytes scratch: a
// row max and a row sum (128 bytes each) and a 32-row partial output tile (16 KiB) each, so 4,524.
uint32_t xqaSm120SpecDecMaxSubSeqs();

// Launches kernel_mha (SPEC_DEC). The KV of all qSeqLen tokens must already be in the cache.
void xqaSm120SpecDec(XqaSm120SpecDecArgs const& args, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
