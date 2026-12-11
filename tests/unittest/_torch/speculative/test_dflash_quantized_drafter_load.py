# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantized DFlash-family drafters keep their checkpoint's scales through the load.

``DFlashForCausalLM.load_weights`` (and through it every DSpark, Laguna and
LiLiCorr drafter) loads the backbone with ``allow_partial_loading=True`` so the
shared embedding and output head may be absent. A partial load leaves each
Linear's ``process_weights_after_loading`` to the caller. An NVFP4 drafter
keeps its global scales (and a fused gate_up's block scales) in staging until
then, so without it the MLPs compute with zero scales and output zeros: NVIDIA's
Nemotron-3.5-Lightning DSpark drafter accepted almost nothing. That drafter
also calibrates gate and up separately, which a fused FP8 / NVFP4 gate_up, with
one per-tensor scale, cannot hold: the wrapper splits such MLPs.

These tests check that the wrapper finalizes each backbone Linear exactly once,
after the load and never the output head, and splits exactly the per-tensor
scaled gate_up projections with their parallel layout (CPU), and that a
partially loaded W4A16 NVFP4 MLP then computes what a full load does (CUDA).
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Linear, WeightMode, WeightsLoadingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig


class _FinalizeSpy(Linear):
    """A ``Linear`` that only records its finalize."""

    def __init__(self, name: str, events: list):
        nn.Module.__init__(self)
        self.spy_name, self.events = name, events

    def process_weights_after_loading(self) -> None:
        self.events.append(f"finalize {self.spy_name}")


class _DraftModelFull(nn.Module):
    """Stands in for ``draft_model_full``: a two-layer backbone plus an output head."""

    def __init__(self, events: list):
        super().__init__()
        self.events = events
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for idx, layer in enumerate(self.model.layers):
            layer.norm = nn.LayerNorm(4)
            layer.mlp = nn.Module()
            layer.mlp.gate_up_proj = _FinalizeSpy(f"layers.{idx}.gate_up_proj", events)
            layer.mlp.down_proj = _FinalizeSpy(f"layers.{idx}.down_proj", events)
        self.lm_head = _FinalizeSpy("lm_head", events)

    def load_weights(self, weights, weight_mapper=None, allow_partial_loading=False):
        self.events.append(f"load partial={allow_partial_loading} {sorted(weights)}")


@pytest.mark.cpu_only
def test_load_weights_finalizes_each_backbone_linear_once_after_the_partial_load():
    events = []
    wrapper = DFlashForCausalLM.__new__(DFlashForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper._is_dflash2 = False
    wrapper.config = SimpleNamespace()
    wrapper.model_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    # hidden_norm and fc are built on the GPU: this test covers only the backbone load.
    wrapper.WRAPPER_OWNED_WEIGHTS = ("fc.weight",)
    wrapper._load_target_projection = lambda weights: events.append(
        f"fc {list(weights.pop('fc.weight').shape)}"
    )
    wrapper._assert_backbone_complete = lambda weights, weight_mapper=None: None
    wrapper.draft_model_full = _DraftModelFull(events)

    wrapper.load_weights(
        {"fc.weight": torch.zeros(4, 8), "layers.1.mlp.down_proj.weight": torch.zeros(4, 4)}
    )

    assert events == [
        "fc [4, 8]",
        "load partial=True ['model.layers.1.mlp.down_proj.weight']",
        "finalize layers.0.gate_up_proj",
        "finalize layers.0.down_proj",
        "finalize layers.1.gate_up_proj",
        "finalize layers.1.down_proj",
    ]


@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize(
    "algo",
    [None, QuantAlgo.FP8, QuantAlgo.NVFP4, QuantAlgo.W4A16_NVFP4, QuantAlgo.FP8_BLOCK_SCALES],
)
def test_per_tensor_scaled_gate_up_is_split_with_its_parallel_layout(
    monkeypatch: pytest.MonkeyPatch, attention_dp: bool, algo
):
    config = ModelConfig(
        pretrained_config=SimpleNamespace(
            hidden_size=32, vocab_size=16, torch_dtype=torch.float32, num_hidden_layers=1
        )
    )
    config.mapping = Mapping(world_size=4, rank=3, tp_size=4, enable_attention_dp=attention_dp)
    config.quant_config = QuantConfig(quant_algo=algo)
    monkeypatch.setattr("tensorrt_llm._torch.modules.linear.get_sm_version", lambda: 100)
    monkeypatch.setattr("tensorrt_llm._torch.distributed.AllReduce", lambda **kwargs: nn.Identity())
    allocations = []
    monkeypatch.setattr(
        Linear, "create_weights", lambda module: allocations.append((module, module.quant_config))
    )
    original = GatedMLP(
        hidden_size=32,
        intermediate_size=128,
        bias=False,
        dtype=torch.float32,
        config=config,
        overridden_tp_size=1 if attention_dp else None,
        reduce_output=True,
    )
    allocations.clear()
    wrapper = DFlashForCausalLM.__new__(DFlashForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.model_config, wrapper.config = config, config.pretrained_config
    wrapper.model = nn.Module()
    wrapper.model.layers = nn.ModuleList([nn.Module()])
    wrapper.model.layers[0].mlp = original

    wrapper._split_quantized_gate_up()

    mlp = wrapper.model.layers[0].mlp
    if algo not in (QuantAlgo.FP8, QuantAlgo.NVFP4, QuantAlgo.W4A16_NVFP4):
        assert mlp is original and not mlp.split_gate_up
        assert not allocations
        return
    tp_size = 1 if attention_dp else 4
    assert mlp.split_gate_up and mlp.layer_idx == 0
    assert mlp.gate_proj.tp_size == mlp.up_proj.tp_size == mlp.down_proj.tp_size == tp_size
    assert mlp.gate_proj.out_features == mlp.up_proj.out_features == 128 // tp_size
    assert mlp.down_proj.in_features == 128 // tp_size and mlp.down_proj.reduce_output
    assert mlp.gate_proj.mapping.tp_group == original.gate_up_proj.mapping.tp_group
    assert [module for module, _ in allocations] == [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
    assert all(quant_config == config.quant_config for _, quant_config in allocations)
    assert not config.skip_create_weights_in_init


_HIDDEN, _INTER, _GROUP = 256, 256, 16
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _nvfp4_checkpoint(out_features: int, in_features: int, global_scale: float) -> dict:
    """Random ModelOpt-style NVFP4 ``weight``, ``weight_scale`` and ``weight_scale_2``."""
    return {
        "weight": torch.randint(
            0, 256, (out_features, in_features // 2), dtype=torch.uint8, device="cuda"
        ),
        "weight_scale": torch.empty(out_features, in_features // _GROUP, device="cuda")
        .uniform_(0.25, 2.0)
        .to(torch.float8_e4m3fn),
        "weight_scale_2": torch.tensor(global_scale, dtype=torch.float32, device="cuda"),
    }


def _dequantize(checkpoint: dict) -> torch.Tensor:
    """The checkpoint's weight in fp32, decoded per element (E2M1 nibbles, low nibble first)."""
    packed = checkpoint["weight"]
    lut = torch.tensor(_E2M1 + [-v for v in _E2M1], device=packed.device)
    values = torch.stack((lut[(packed & 0x0F).long()], lut[(packed >> 4).long()]), dim=-1)
    values = values.view(packed.shape[0], -1, _GROUP)
    scale = checkpoint["weight_scale"].float() * checkpoint["weight_scale_2"].float()
    return (values * scale.unsqueeze(-1)).view(packed.shape[0], -1)


def _w4a16_mlp() -> nn.Module:
    quant_config = QuantConfig(quant_algo=QuantAlgo.W4A16_NVFP4, group_size=_GROUP)
    mlp = nn.Module()
    with torch.device("cuda"):
        mlp.gate_up_proj = Linear(
            _HIDDEN,
            2 * _INTER,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=quant_config,
            weights_loading_config=WeightsLoadingConfig(
                weight_mode=WeightMode.FUSED_GATE_UP_LINEAR
            ),
            fused_weight_shard_indices_mapping={"gate": (0, _INTER), "up": (_INTER, _INTER)},
            reduce_output=False,
        )
        mlp.down_proj = Linear(
            _INTER,
            _HIDDEN,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=quant_config,
            reduce_output=False,
        )
    return mlp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVFP4 Linear loading needs a GPU")
def test_partially_loaded_w4a16_nvfp4_mlp_matches_a_full_load_once_finalized():
    """The drafter's shapes in small: a fused gate_up and a plain down_proj, W4A16 NVFP4."""
    torch.manual_seed(0)
    # Fused shards share their global scale; down_proj's differs, so a missed copy shows.
    gate = _nvfp4_checkpoint(_INTER, _HIDDEN, 0.125)
    up = _nvfp4_checkpoint(_INTER, _HIDDEN, 0.125)
    down = _nvfp4_checkpoint(_HIDDEN, _INTER, 0.25)

    full = _w4a16_mlp()
    full.gate_up_proj.load_weights([gate, up])
    full.down_proj.load_weights([down])

    partial = _w4a16_mlp()
    partial.gate_up_proj.load_weights([gate, up], allow_partial_loading=True)
    partial.down_proj.load_weights([down], allow_partial_loading=True)
    DFlashForCausalLM._finalize_backbone_linears(
        SimpleNamespace(draft_model_full=SimpleNamespace(model=partial))
    )

    for mlp in (full, partial):
        mlp.gate_up_proj.post_load_weights()
        mlp.down_proj.post_load_weights()

    x = torch.randn(4, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    h = torch.randn(4, _INTER, dtype=torch.bfloat16, device="cuda")
    gate_up = partial.gate_up_proj(x)
    out = partial.down_proj(h)
    torch.testing.assert_close(gate_up, full.gate_up_proj(x))
    torch.testing.assert_close(out, full.down_proj(h))

    # And both compute the checkpoint's own weights, not zeros.
    gate_up_weight = torch.cat((_dequantize(gate), _dequantize(up)))
    expected = x.float() @ gate_up_weight.to(torch.bfloat16).float().T
    torch.testing.assert_close(gate_up.float(), expected, rtol=2e-2, atol=1e-1)
    expected = h.float() @ _dequantize(down).to(torch.bfloat16).float().T
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=1e-1)
