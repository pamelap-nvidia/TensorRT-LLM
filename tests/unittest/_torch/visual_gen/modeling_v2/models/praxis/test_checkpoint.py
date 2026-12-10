# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 checkpoint layouts: LeRobot packages, the native layout and the weight files."""

import json

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import (
    LazyWeights,
    praxis_config,
    read_praxis_config,
    weight_files,
)

pytestmark = pytest.mark.cpu_only

MODEL_CONFIG = {
    "model_type": "praxis",
    "embodiment": "single_arm",
    "chunking": {"action_chunk": 24},
}


def _write(path, config):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    return path


def test_lerobot_package_config_is_returned_as_is(tmp_path):
    config = {"type": "praxis", "model_config": MODEL_CONFIG, "n_obs_steps": 1}
    root = _write(tmp_path / "lerobot", config)
    assert read_praxis_config(root) == config


def test_native_config_is_wrapped_as_model_config(tmp_path):
    root = _write(tmp_path / "native", MODEL_CONFIG)
    assert read_praxis_config(root) == {"type": "praxis", "model_config": MODEL_CONFIG}


@pytest.mark.parametrize(
    "config",
    [
        {"_class_name": "WanPipeline"},
        {"type": "praxis"},  # a LeRobot package must carry its model_config
        {"type": "pi0", "model_config": {}},
        [1, 2],
    ],
)
def test_other_configs_are_rejected(tmp_path, config):
    root = _write(tmp_path / "other", config)
    with pytest.raises(ValueError):
        read_praxis_config(root)


def test_sharded_weights_follow_the_index(tmp_path):
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"b": torch.ones(3)}, str(tmp_path / "model-00002-of-00002.safetensors"))
    save_file({"stray": torch.ones(1)}, str(tmp_path / "unrelated.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    assert [p.name for p in weight_files(tmp_path)] == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    weights = LazyWeights(tmp_path)
    assert sorted(weights) == ["a", "b"]
    assert torch.equal(weights["b"], torch.ones(3))


def test_praxis_config_normalizes_a_loaded_dict():
    assert praxis_config(MODEL_CONFIG) == {"type": "praxis", "model_config": MODEL_CONFIG}
    with pytest.raises(ValueError, match="not a Praxis policy config"):
        praxis_config({"model_type": "wan"})


def test_lazy_weights_load_a_module_one_tensor_at_a_time(tmp_path):
    from safetensors.torch import save_file

    module = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 1, bias=False))
    reference = {k: torch.randn_like(v) for k, v in module.state_dict().items()}
    save_file(
        {"0.weight": reference["0.weight"]}, str(tmp_path / "model-00001-of-00002.safetensors")
    )
    save_file(
        {"0.bias": reference["0.bias"], "1.weight": reference["1.weight"]},
        str(tmp_path / "model-00002-of-00002.safetensors"),
    )
    weights = LazyWeights(tmp_path)
    assert sorted(weights) == ["0.bias", "0.weight", "1.weight"]
    assert len(weights) == 3
    module.load_state_dict(weights, strict=True)
    for key, value in module.state_dict().items():
        assert torch.equal(value, reference[key])


def test_lazy_weights_reject_a_key_in_two_shards(tmp_path):
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(tmp_path / "a.safetensors"))
    save_file({"w": torch.ones(1)}, str(tmp_path / "b.safetensors"))
    with pytest.raises(ValueError, match="more than one shard"):
        LazyWeights(tmp_path)


def test_unsharded_weights_and_missing_shards(tmp_path):
    from safetensors.torch import save_file

    with pytest.raises(FileNotFoundError):
        weight_files(tmp_path)
    save_file({"w": torch.zeros(1)}, str(tmp_path / "model.safetensors"))
    assert [p.name for p in weight_files(tmp_path)] == ["model.safetensors"]
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}})
    )
    with pytest.raises(FileNotFoundError, match="missing"):
        weight_files(tmp_path)
