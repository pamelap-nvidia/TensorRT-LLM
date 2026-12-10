# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Qwen3.5-2B as the frozen text encoder of Praxis-1.

The prompt gets no chat template. The tokens are padded on the right to a multiple of 32, the encoder
returns ``hidden_states[-3]`` (the output of decoder layer 21 of 24, before the final norm), and the
padding is trimmed again. A blank prompt is encoded as one space. Results are cached per prompt.
"""

from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor, nn

HIDDEN_LAYER = -3
PAD_TO_MULTIPLE_OF = 32
# The text tower's weights in the multimodal Qwen3.5 checkpoint; vision and MTP weights are skipped.
_LANGUAGE_PREFIX = "model.language_model."


def language_weights(path: Path) -> Iterator[tuple[str, Tensor]]:
    """The text tower of a Qwen3.5 checkpoint under the parameter names of ``Qwen3_5TextModel``."""
    from safetensors import safe_open

    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith(_LANGUAGE_PREFIX):
                    yield key[len(_LANGUAGE_PREFIX) :], handle.get_tensor(key)


class PraxisTextEncoder(nn.Module):
    """Encodes a prompt to ``(1, S, hidden)`` states; the result of each prompt is cached."""

    def __init__(self, model: nn.Module, tokenizer) -> None:
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self._cache: dict[str, Tensor] = {}

    @classmethod
    def from_pretrained(
        cls, path: str | Path, *, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> "PraxisTextEncoder":
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextModel

        path = Path(path)
        config = AutoConfig.from_pretrained(str(path), local_files_only=True)
        text_config = getattr(config, "text_config", config)
        with torch.device(device):
            model = Qwen3_5TextModel(text_config).to(dtype)
        state = dict(language_weights(path))
        missing, unexpected = model.load_state_dict(state, strict=False)
        # Rotary inverse frequencies are buffers the checkpoint does not hold.
        missing = [k for k in missing if not k.endswith("inv_freq")]
        if missing or unexpected:
            raise ValueError(
                f"Qwen3.5 text weights in {path} do not match Qwen3_5TextModel: "
                f"missing {missing[:8]}, unexpected {unexpected[:8]}"
            )
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        return cls(model, tokenizer)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode(self, prompt: str) -> Tensor:
        """States of the prompt tokens ``(1, S, hidden)``; a blank prompt is one space."""
        text = prompt if prompt.strip() else " "
        if text not in self._cache:
            self._cache[text] = self._encode(text)
        return self._cache[text]

    def _encode(self, text: str) -> Tensor:
        batch = self.tokenizer(
            text=[text],
            padding=True,
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=True,
            pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
            padding_side="right",
            return_tensors="pt",
        )
        input_ids = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device)
        out = self.model(input_ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        return out.hidden_states[HIDDEN_LAYER][:, : int(mask.sum())]
