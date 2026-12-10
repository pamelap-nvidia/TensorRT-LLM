# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 text encoder: hidden layer, right padding to 32, trimming, caching and weight names."""

import json
from pathlib import Path

import pytest
import torch
import transformers

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.text_encoder import (
    HIDDEN_LAYER,
    PAD_TO_MULTIPLE_OF,
    PraxisTextEncoder,
    language_weights,
)

pytestmark = pytest.mark.cpu_only

PAD_ID = 0
# With CUDA present, transformers runs Qwen3.5's linear attention through the fla Triton kernels,
# which take CUDA tensors only; the pipeline runs the encoder on the GPU, so the tiny model does too.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _FakeTokenizer:
    """Word-level ids; pads on the right to the requested multiple, like the Qwen tokenizer call."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, *, text, pad_to_multiple_of, padding_side, **kwargs):
        assert padding_side == "right"
        self.calls.append(text[0])
        ids = [1 + (sum(map(ord, word)) % 100) for word in text[0].split(" ")]
        length = -(-len(ids) // pad_to_multiple_of) * pad_to_multiple_of
        mask = [1] * len(ids) + [0] * (length - len(ids))
        ids = ids + [PAD_ID] * (length - len(ids))
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    config = transformers.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        # Qwen3.5 mixes gated-delta linear attention with full attention.
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
    )
    return transformers.Qwen3_5TextModel(config).float().to(DEVICE)


def test_encode_takes_layer_minus_three_and_trims_padding():
    model, tokenizer = _tiny_model(), _FakeTokenizer()
    encoder = PraxisTextEncoder(model, tokenizer)
    prompt = "pick up the red cube"
    states = encoder.encode(prompt)
    assert states.shape == (1, 5, 64)

    ids = tokenizer(text=[prompt], pad_to_multiple_of=PAD_TO_MULTIPLE_OF, padding_side="right")
    ids = {name: value.to(DEVICE) for name, value in ids.items()}
    out = model(
        ids["input_ids"],
        attention_mask=ids["attention_mask"],
        output_hidden_states=True,
        use_cache=False,
    )
    # hidden_states is [embeddings, layer 0, ..., layer N-2, norm(layer N-1)]: -3 is pre-norm.
    assert len(out.hidden_states) == model.config.num_hidden_layers + 1
    assert torch.equal(states, out.hidden_states[HIDDEN_LAYER][:, :5])

    # Right padding leaves the kept tokens as they are without padding (the model is causal).
    unpadded = model(
        ids["input_ids"][:, :5], output_hidden_states=True, use_cache=False
    ).hidden_states[HIDDEN_LAYER]
    torch.testing.assert_close(states, unpadded, rtol=1e-5, atol=1e-5)


def test_encode_caches_and_maps_blank_prompts_to_a_space():
    tokenizer = _FakeTokenizer()
    encoder = PraxisTextEncoder(_tiny_model(), tokenizer)
    first = encoder.encode("open the drawer")
    assert encoder.encode("open the drawer") is first
    encoder.encode("")
    encoder.encode("   ")
    assert tokenizer.calls == ["open the drawer", " "]


def test_real_qwen_text_tower_keys_match_the_model():
    """The text tower of the staged Qwen3.5-2B checkpoint loads into Qwen3_5TextModel by name."""
    from utils.llm_data import get_checkpoint

    path = Path(get_checkpoint("praxis-1/Qwen3.5-2B"))
    config = transformers.AutoConfig.from_pretrained(str(path), local_files_only=True)
    with torch.device("meta"):
        model = transformers.Qwen3_5TextModel(config.text_config)
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model."
    checkpoint = {key[len(prefix) :] for key in weight_map if key.startswith(prefix)}
    assert set(model.state_dict()) == checkpoint
    assert config.text_config.hidden_size == 2048


def test_language_weights_strip_the_text_tower_prefix(tmp_path):
    from safetensors.torch import save_file

    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.zeros(2, 2),
            "model.language_model.layers.0.mlp.up_proj.weight": torch.ones(2, 2),
            "model.visual.blocks.0.attn.qkv.weight": torch.ones(2, 2),
            "mtp.layers.0.weight": torch.ones(2),
        },
        str(tmp_path / "model.safetensors"),
    )
    names = sorted(name for name, _ in language_weights(tmp_path))
    assert names == ["embed_tokens.weight", "layers.0.mlp.up_proj.weight"]
