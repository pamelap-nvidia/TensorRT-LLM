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

#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp1/csrc/gdnPrefillCoreSm120.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <initializer_list>
#include <torch/extension.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace
{

void checkContiguous(at::Tensor const& t, at::ScalarType dtype, char const* name, at::IntArrayRef sizes)
{
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == dtype && t.is_contiguous(), name, " must be a contiguous CUDA ",
        c10::toString(dtype), " tensor");
    TORCH_CHECK(t.sizes() == sizes, name, " must have shape ", sizes, ", got ", t.sizes());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
}

} // namespace

//! The fused GDN prefill core (see gdnPrefillCoreSm120.h): the chunked gated delta rule over the N sequences of
//! cu_seqlens, from the fp32 states h0 to h1, writing o. workspace holds the operand ring of `ring` chunk slots
//! (gdn_prefill_core_workspace_bytes(ring) bytes, any contents); one call at a time per workspace.
void gdn_prefill_core(at::Tensor const& q, at::Tensor const& k, at::Tensor const& v, at::Tensor const& g,
    at::Tensor const& beta, at::Tensor const& h0, at::Tensor& h1, at::Tensor const& cuSeqlens, at::Tensor& o,
    at::Tensor& workspace, int64_t ring, double scale)
{
    constexpr int64_t kD = kernels::kGdnPrefillCoreHeadDim;
    constexpr int64_t kHK = kernels::kGdnPrefillCoreKHeads;
    constexpr int64_t kHV = kernels::kGdnPrefillCoreVHeads;
    TORCH_CHECK(tensorrt_llm::common::getSMVersion() >= 90, "gdn_prefill_core needs SM90+");
    TORCH_CHECK(tensorrt_llm::common::getMultiProcessorCount() > kernels::kGdnPrefillCoreStateCtas,
        "gdn_prefill_core needs more than ", kernels::kGdnPrefillCoreStateCtas, " SMs");
    TORCH_CHECK(q.dim() == 3, "q must be [T, 16, 128]");
    int64_t const numTokens = q.size(0);
    checkContiguous(q, at::kBFloat16, "q", {numTokens, kHK, kD});
    checkContiguous(k, at::kBFloat16, "k", {numTokens, kHK, kD});
    checkContiguous(v, at::kBFloat16, "v", {numTokens, kHV, kD});
    checkContiguous(g, at::kFloat, "g", {numTokens, kHV});
    checkContiguous(beta, at::kFloat, "beta", {numTokens, kHV});
    checkContiguous(o, at::kBFloat16, "o", {numTokens, kHV, kD});
    TORCH_CHECK(cuSeqlens.is_cuda() && cuSeqlens.scalar_type() == at::kLong && cuSeqlens.dim() == 1
            && cuSeqlens.is_contiguous(),
        "cu_seqlens must be a contiguous CUDA int64 [N + 1] tensor");
    int64_t const numSeqs = cuSeqlens.size(0) - 1;
    TORCH_CHECK(numSeqs >= 1 && numSeqs <= kernels::kGdnPrefillCoreMaxSeqs, "gdn_prefill_core takes 1 to ",
        kernels::kGdnPrefillCoreMaxSeqs, " sequences, got ", numSeqs);
    checkContiguous(h0, at::kFloat, "h0", {numSeqs, kHV, kD, kD});
    checkContiguous(h1, at::kFloat, "h1", {numSeqs, kHV, kD, kD});
    TORCH_CHECK(ring >= 2, "the ring needs at least 2 chunk slots");
    TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous()
            && static_cast<size_t>(workspace.nbytes()) >= kernels::gdnPrefillCoreWorkspaceBytes(static_cast<int>(ring))
            && reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0,
        "workspace must be a contiguous, 16-byte aligned CUDA tensor of at least ",
        kernels::gdnPrefillCoreWorkspaceBytes(static_cast<int>(ring)), " bytes");
    for (at::Tensor const* t :
        std::initializer_list<at::Tensor const*>{&k, &v, &g, &beta, &h0, &h1, &cuSeqlens, &o, &workspace})
    {
        TORCH_CHECK(t->get_device() == q.get_device(), "all tensors must be on q's device");
    }

    kernels::GdnPrefillCoreParams p{};
    p.q = q.data_ptr();
    p.k = k.data_ptr();
    p.v = v.data_ptr();
    p.g = g.data_ptr<float>();
    p.beta = beta.data_ptr<float>();
    p.h0 = h0.data_ptr<float>();
    p.h1 = h1.data_ptr<float>();
    p.cuSeqlens = cuSeqlens.data_ptr<int64_t>();
    p.o = o.data_ptr();
    p.workspace = workspace.data_ptr();
    p.numSeqs = static_cast<int>(numSeqs);
    p.ring = static_cast<int>(ring);
    p.scale = static_cast<float>(scale);
    kernels::invokeGdnPrefillCore(p, at::cuda::getCurrentCUDAStream(q.get_device()));
}

int64_t gdn_prefill_core_workspace_bytes(int64_t ring)
{
    TORCH_CHECK(ring >= 2, "the ring needs at least 2 chunk slots");
    return static_cast<int64_t>(kernels::gdnPrefillCoreWorkspaceBytes(static_cast<int>(ring)));
}

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("gdn_prefill_core_workspace_bytes(int ring) -> int");
    m.def(
        "gdn_prefill_core(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor h0, Tensor(a!) h1, "
        "Tensor cu_seqlens, Tensor(b!) o, Tensor(c!) workspace, int ring, float scale) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("gdn_prefill_core_workspace_bytes", &TRTLLM_MV2_NS::gdn_prefill_core_workspace_bytes);
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("gdn_prefill_core", &TRTLLM_MV2_NS::gdn_prefill_core);
}
