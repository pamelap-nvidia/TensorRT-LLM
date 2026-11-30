# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the qwen3_5 target's drafter reductions (modeling.py):

* `_DraftLMHead` over a vocabulary subset equals the full NVFP4 head (Marlin W4A16) at the subset's ids
  within the two kernels' bf16 rounding, with the same argmax, at the drafter's row counts (GEMV <= 4 rows,
  Marlin above);
* `_Nvfp4Proj(_bf16_to_nvfp4_values(W))` matches ``x @ W.T`` within NVFP4's error band at the MTP layer's
  projection shapes (GEMV-capable K and Marlin-only K).
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1 import (
    modeling as M,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the Qwen3.8-27B sm_120 tp1 entries are certified on sm_120"
)

DEV = "cuda"
VOCAB, HIDDEN = 248320, 5120


class _W:
    def __init__(self, t):
        self.data = t


def _head(seed: int):
    """Random checkpoint-like NVFP4 lm_head: E2M1 codes, normal E4M3 block scales, fp32 global."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randint(0, 256, (VOCAB, HIDDEN // 2), generator=g, device=DEV, dtype=torch.int32).to(
        torch.uint8
    )
    sf = torch.randint(
        0x30, 0x40, (VOCAB, HIDDEN // 16), generator=g, device=DEV, dtype=torch.int32
    )
    return w, sf.to(torch.uint8).view(torch.float8_e4m3fn), torch.tensor(1.0 / 64, device=DEV)


@pytest.mark.parametrize("rows", [1, 3, 4, 8, 32])
def test_draft_head_matches_full_head(rows):
    w, sf, ws2 = _head(rows)

    class Core:
        pass

    core = Core()
    core.w = {"lm_w": _W(w), "lm_sf": _W(sf), "lm_ws2": _W(ws2)}
    ids = M._draft_vocab_ids(None, VOCAB, DEV)
    head = M._DraftLMHead(core, ids)
    full = M._recipes.lm_head_marlin(w, sf, ws2)
    h = torch.randn(rows, HIDDEN, device=DEV, dtype=torch.bfloat16)
    ref = M._marlin(full, h, rows, launch_hint=0).float()[:, ids]
    out = head(h).float()
    assert out.shape == (rows, ids.numel())
    tol = 1e-2 * ref.abs().max().item()
    assert (out - ref).abs().max().item() <= tol
    assert torch.equal(out.argmax(-1), ref.argmax(-1))


@pytest.mark.parametrize("n,k", [(5120, 6144), (34816, 5120), (5120, 10240), (5120, 17408)])
@pytest.mark.parametrize("rows", [1, 4, 5, 32])
def test_nvfp4_proj_matches_bf16(n, k, rows):
    g = torch.Generator(device=DEV).manual_seed(n + k + rows)
    W = (torch.randn(n, k, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
    x = torch.randn(rows, k, generator=g, device=DEV).to(torch.bfloat16)
    proj = M._Nvfp4Proj(M._bf16_to_nvfp4_values(W))
    ref = x.float() @ W.float().t()
    out = proj(x).float()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.12, rel  # NVFP4 (E2M1, 16-element E4M3 block scales) on Gaussian weights: ~0.09
