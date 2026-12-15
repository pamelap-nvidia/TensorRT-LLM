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

#include "tensorrt_llm/kernels/kvCacheUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

// The target's TMA prompt attention (contextFmhaSm120Tma.cu): the same inputs and output as the fmha_v2 kernel of
// contextFmhaSm120.cu (FP8 Q [tokens][24][256], the paged FP8 KV cache of KVBlockArray, primary pool only, causal over
// the cached prefix, BF16 output), 128-row q-tiles on one CTA per SM (8 compute warps + a TMA loader warpgroup).
struct ContextFmhaSm120TmaArgs
{
    void const* qFp8;           // [qTokens][24][256] e4m3
    void* output;               // [qTokens][24][256] BF16
    int32_t const* cuQSeqlens;  // [batch + 1]
    int32_t const* cuKvSeqlens; // [batch + 1]: full KV lengths (cached + this chunk)
    tensorrt_llm::kernels::KVBlockArray kvCache;
    int batch;
    int maxQSeqLen;               // longest chunk of the batch
    int64_t qTokens;              // rows of qFp8
    int hostKvLen;                // batch == 1: the sequence's full KV length (allows the tail split); else -1
    float const* bmm1ScaleDevice; // [2]: qk scale, qk scale * log2(e)
    float const* bmm2ScaleDevice; // [1]
    void* splitWorkspace;         // partials of the tail split, or nullptr (no split)
    size_t splitWorkspaceBytes;
    int multiProcessorCount;
    // Only each sequence's last q-tile (the caller reads only each sequence's last row): one work item per (sequence,
    // head), split along KV over one wave when the items fill less than one; rows before each sequence's last q-tile
    // are left unwritten.
    bool lastQTileOnly;
};

// Bytes of the split workspace per KV piece (the split uses at most one wave of pieces).
size_t contextFmhaSm120TmaSplitBytesPerPiece();

void runContextFmhaSm120Tma(ContextFmhaSm120TmaArgs const& args, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
