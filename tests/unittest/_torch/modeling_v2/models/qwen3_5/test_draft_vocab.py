# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU test of the qwen3_5 target's drafter vocabulary subset (`draft_vocab.subset_ids`)."""

import json

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1 import (
    draft_vocab,
)


def test_bundled_subset():
    ids = draft_vocab.subset_ids()
    assert ids == sorted(set(ids)), "sorted and unique"
    assert len(ids) % 128 == 0 and draft_vocab.COUNT <= len(ids) < draft_vocab.COUNT + 128
    assert ids[-1] < draft_vocab.VOCAB
    assert set(range(256)) <= set(ids), "every single-byte token is in the subset"


def test_full_and_file(tmp_path):
    assert draft_vocab.subset_ids("full") is None
    p = tmp_path / "ids.json"
    p.write_text(json.dumps({"ids": [5, 3, 3, 200000]}))
    ids = draft_vocab.subset_ids(str(p), vocab=draft_vocab.VOCAB)
    assert len(ids) == 128 and {3, 5, 200000} <= set(ids) and ids == sorted(set(ids))
