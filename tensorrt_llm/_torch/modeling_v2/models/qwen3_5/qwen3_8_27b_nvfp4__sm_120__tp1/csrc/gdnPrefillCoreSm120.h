/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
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

//! Shapes of the fused GDN prefill core: 16 key heads, 48 value heads (3 per key head), head dims 128.
constexpr int kGdnPrefillCoreKHeads = 16;
constexpr int kGdnPrefillCoreVHeads = 48;
constexpr int kGdnPrefillCoreHeadDim = 128;
//! State CTAs, one per (value head, half of the value rows); the other SMs run aux CTAs.
constexpr int kGdnPrefillCoreStateCtas = 96;
//! Sequences per call (the chunk table lives in shared memory).
constexpr int kGdnPrefillCoreMaxSeqs = 512;
//! Workspace bytes per ring slot: the W', U and P images (bf16) and the gates (fp32) of the 48 value heads for one
//! 64-token chunk, and 2 x 16 int32 flags.
constexpr size_t kGdnPrefillCoreSlotBytes = 48 * (8192 * 2 + 8192 * 2 + 4096 * 2 + 192 * 4) + 2 * 16 * 4;

//! Workspace bytes for a ring of `ring` chunk slots (ring >= 2).
constexpr size_t gdnPrefillCoreWorkspaceBytes(int ring)
{
    return kGdnPrefillCoreSlotBytes * static_cast<size_t>(ring);
}

//! The chunked gated delta rule over N packed sequences (one prefill step's contexts), from fp32 initial states to
//! fp32 final states. Per token t of sequence n and value head i (key head i / 3), h the [V, K] state of (n, i):
//!
//!     h *= exp(g[t]);  u = (v[t] - h k[t]) * beta[t];  h += u k[t]^T;  o[t] = h (scale q[t])
//!
//! computed 64 tokens at a time in the WY form with bf16 MMA operands and fp32 accumulation. One cooperative
//! persistent kernel, one CTA per SM: 96 state CTAs (value head x value half, the state in registers) step the chunks
//! of all sequences in order, while the other SMs' aux CTAs compute every chunk's state-independent operands
//! (W' = T diag(beta gamma) K, U = T diag(beta) V, P = scale (gamma_t / gamma_s) Q K^T, the gates; T = (I + A)^-1)
//! and hand them over through an L2 ring of `ring` chunk slots in `workspace`, with acquire/release flags.
struct GdnPrefillCoreParams
{
    void const* q;            //!< [T, 16, 128] bf16, contiguous
    void const* k;            //!< [T, 16, 128] bf16, contiguous
    void const* v;            //!< [T, 48, 128] bf16, contiguous
    float const* g;           //!< [T, 48] log decay, contiguous
    float const* beta;        //!< [T, 48], contiguous
    float const* h0;          //!< [N, 48, 128 (V), 128 (K)] initial states, contiguous
    float* h1;                //!< [N, 48, 128, 128] final states (an empty sequence gets its initial state)
    int64_t const* cuSeqlens; //!< [N + 1] token offsets of the sequences, nondecreasing, cuSeqlens[0] = 0
    void* o;                  //!< [T, 48, 128] bf16, contiguous
    void* workspace;          //!< gdnPrefillCoreWorkspaceBytes(ring) bytes, 16-byte aligned
    int numSeqs;              //!< N, 1 .. kGdnPrefillCoreMaxSeqs
    int ring;                 //!< chunk slots in the workspace, >= 2
    float scale;              //!< query scale, K^-0.5
};

//! Launches the core on `stream` (zeroes the workspace's flags first). Needs SM90+ and more than
//! kGdnPrefillCoreStateCtas SMs; the device's SMs all take part.
void invokeGdnPrefillCore(GdnPrefillCoreParams const& params, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
