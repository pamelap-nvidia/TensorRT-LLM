# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis1Pipeline's request contract without weights (CPU).

Covers the action policy spec served on ``/v1/actions/*``, the extra parameters the pipeline declares
and what one call returns. The pipeline gets the published checkpoint's settings and a stub policy, so
only ``config.json`` of each checkpoint under ``LLM_MODELS_ROOT`` is read; a test fails when its
checkpoint is missing.
"""

import contextlib
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.action_policy import ActionPolicySpec
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import read_praxis_config
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid, rig_yam
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.request import (
    commands_to_actions,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.sessions import (
    SessionExistsError,
    SessionTable,
    SessionTableFullError,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import (
    RIGS,
    PolicyLayout,
    praxis_settings,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.praxis1.pipeline import (
    Praxis1Pipeline,
    PraxisRequestError,
)
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = pytest.mark.cpu_only

CHECKPOINTS = {"bimanual": "praxis-1/praxis-1-yam", "single_arm": "praxis-1/praxis-1-droid"}
PRAXIS_PARAMS = {"reset_context", "guidance_scale_action", "descriptor", "robot_state.q"}


class _Policy:
    """Stands in for PraxisPolicy: every episode returns the same commands and records its calls."""

    def __init__(self, commands: list[dict]):
        self.commands = commands
        self.episodes: list[SimpleNamespace] = []

    def episode(self, *, seed: int, max_context_chunks: int, exec_horizon: int):
        calls: list = []
        episode = SimpleNamespace(
            seed=seed,
            exec_horizon=exec_horizon,
            calls=calls,
            step=lambda obs, sampler: (
                calls.append((obs, sampler)) or SimpleNamespace(commands=self.commands)
            ),
        )
        self.episodes.append(episode)
        return episode


def _commands(embodiment: str, rows: int = 3) -> list[dict]:
    """Rig-format commands with distinct values, as the episode returns them."""
    commands = []
    for t in range(rows):
        if embodiment == "bimanual":
            command = {"timestamp": t / 15.0}
            for i, side in enumerate(rig_yam.SIDES):
                pose = np.arange(12, dtype=np.float32) + 100 * t + 50 * i
                command[f"robot_command.{side}"] = {"type": "cartesian_pos", "pose": pose}
                command[f"target_grip.{side}"] = 0.25 * (i + 1)
        else:
            pose = np.arange(12, dtype=np.float32) + 100 * t
            command = {
                "robot_command": {"type": "cartesian_pos", "pose": pose},
                "target_grip": 0.5,
                "timestamp": t / 15.0,
            }
        commands.append(command)
    return commands


def _pipeline(embodiment: str, policy: _Policy | None = None) -> Praxis1Pipeline:
    """A Praxis1Pipeline with the published checkpoint's settings and a stub policy, without weights."""
    from utils.llm_data import get_checkpoint

    pipeline = Praxis1Pipeline.__new__(Praxis1Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.praxis_config = read_praxis_config(get_checkpoint(CHECKPOINTS[embodiment]))
    pipeline.settings = praxis_settings(pipeline.praxis_config)
    pipeline.layout = PolicyLayout.from_config(pipeline.praxis_config)
    pipeline.sessions = SessionTable(max_sessions=4)
    pipeline.policy = policy if policy is not None else _Policy(_commands(embodiment))
    return pipeline


def _request_inputs(embodiment: str, *, step: int, stack: int) -> tuple[dict, np.ndarray]:
    """Request views and state rows from the rig's synthetic warmup observation."""
    rig = rig_yam if embodiment == "bimanual" else rig_droid
    obs = rig.warmup_obs(step=step, stack=stack)
    images = {key[len("image.") :]: value for key, value in obs.items() if key.startswith("image.")}
    if embodiment == "bimanual":
        parts = []
        for side in rig_yam.SIDES:
            parts.append(obs[rig_yam.pose_keys(side=side)[0]])
            parts.append(obs[rig_yam.grip_keys(side=side)[0]][:, None])
        return images, np.concatenate(parts, axis=1).astype(np.float32)
    state = np.concatenate([obs["robot_state.ee_pose"], obs["grip"][:, None]], axis=1)
    return images, state.astype(np.float32)


def _request(prompts: list[str], **extra_params) -> SimpleNamespace:
    return SimpleNamespace(prompt=prompts, params=VisualGenParams(extra_params=extra_params))


@pytest.mark.parametrize("embodiment", ["bimanual", "single_arm"])
def test_action_policy_spec(embodiment):
    pipeline = _pipeline(embodiment)
    spec = pipeline.action_policy_spec
    rig = RIGS[embodiment]
    assert isinstance(spec, ActionPolicySpec)
    assert spec.policy_family == "praxis"
    assert spec.camera_keys == list(rig.image_keys)
    assert spec.state_dim == (16 if embodiment == "bimanual" else 8)
    assert spec.action_dim == (26 if embodiment == "bimanual" else 13)
    assert spec.action_horizon == pipeline.settings.chunk_size == 24
    assert spec.sessions and spec.predicted_video
    assert spec.max_sessions == pipeline.sessions.max_sessions == 4
    # One name per value of a command row (an arm's names once for the bimanual rig).
    names = spec.action_layout.split("|")[0].strip("[] ").removeprefix("L: ").split(", ")
    assert len(names) == 13


@pytest.mark.parametrize("embodiment", ["bimanual", "single_arm"])
def test_extra_param_specs(embodiment):
    pipeline = _pipeline(embodiment)
    specs = pipeline.extra_param_specs
    assert set(specs) == {"images", "state", "session_id", "return_video"} | PRAXIS_PARAMS
    # Specs reach the coordinator pickled in the READY handshake.
    assert set(pickle.loads(pickle.dumps(specs))) == set(specs)

    images, state = _request_inputs(embodiment, step=0, stack=1)
    specs["images"].validator(images)
    specs["state"].validator(state)
    with pytest.raises(ValueError, match="missing"):
        specs["images"].validator({key: images[key] for key in list(images)[1:]})
    with pytest.raises(ValueError, match="state rows"):
        specs["state"].validator(state[:, :-1])


@pytest.mark.parametrize("embodiment", ["bimanual", "single_arm"])
def test_infer_returns_actions_and_commands(embodiment):
    commands = _commands(embodiment)
    pipeline = _pipeline(embodiment, _Policy(commands))
    images, state = _request_inputs(embodiment, step=0, stack=1)

    output = pipeline.infer(_request(["pick up the pen"], images=images, state=state))

    assert output.action.dtype == torch.float32
    assert tuple(output.action.shape) == (1, 3, pipeline.action_policy_spec.action_dim)
    expected = commands_to_actions(commands=commands, embodiment=embodiment)
    np.testing.assert_array_equal(output.action[0].numpy(), expected)
    assert output.extras == {"commands": commands}
    assert output.video is None and output.frame_rate is None


def test_session_continues_one_episode():
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    spec = pipeline.open_action_session("a", VisualGenParams(seed=5))
    assert spec == pipeline.action_policy_spec
    for step, stack in ((0, 1), (1, 25)):
        images, state = _request_inputs("bimanual", step=step, stack=stack)
        pipeline.infer(_request(["pick"], images=images, state=state, session_id="a"))
    images, state = _request_inputs("bimanual", step=0, stack=1)
    pipeline.infer(_request(["pick"], images=images, state=state))

    # Opening "a" made one episode with the session's seed for its two calls; the call without a
    # session made its own.
    assert [len(episode.calls) for episode in policy.episodes] == [2, 1]
    assert policy.episodes[0].seed == 5
    assert policy.episodes[0].exec_horizon == pipeline.settings.chunk_size

    pipeline.close_action_session("a")
    pipeline.close_action_session("a")  # an id that is not open is ignored
    with pytest.raises(PraxisRequestError, match="no open session 'a'") as error:
        pipeline.infer(_request(["pick"], images=images, state=state, session_id="a"))
    assert pipeline.classify_request_failure(error.value) == "client"


def test_session_table_limits_are_classified():
    pipeline = _pipeline("bimanual")
    for name in "abcd":
        pipeline.open_action_session(name, VisualGenParams())
    with pytest.raises(SessionExistsError) as reused:
        pipeline.open_action_session("a", VisualGenParams())
    assert pipeline.classify_request_failure(reused.value) == "client"
    with pytest.raises(SessionTableFullError) as full:
        pipeline.open_action_session("e", VisualGenParams())
    assert pipeline.classify_request_failure(full.value) == "capacity"
    # A session without a seed starts from the checkpoint's.
    assert pipeline.policy.episodes[0].seed == pipeline.settings.seed


def test_infer_rejects_two_prompts():
    pipeline = _pipeline("bimanual")
    images, state = _request_inputs("bimanual", step=0, stack=1)
    with pytest.raises(PraxisRequestError, match="one prompt") as error:
        pipeline.infer(_request(["a", "b"], images=images, state=state))
    assert pipeline.classify_request_failure(error.value) == "client"


def test_infer_names_the_missing_inputs():
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    images, _ = _request_inputs("bimanual", step=0, stack=1)
    request = _request(["pick"], images={"exterior": images["exterior"]})
    with pytest.raises(
        PraxisRequestError, match="wrist_left image, wrist_right image, state"
    ) as error:
        pipeline.infer(request)
    assert pipeline.classify_request_failure(error.value) == "client"
    assert policy.episodes == []


def test_torch_compile_keeps_the_dit_eager():
    pipeline = _pipeline("bimanual")
    pipeline.transformer = torch.nn.Linear(1, 1)
    dit = pipeline.transformer
    pipeline.torch_compile()
    assert pipeline.transformer is dit


@pytest.mark.parametrize("enable_autotune", [True, False])
def test_warmup_runs_both_windows_and_tunes_when_asked(monkeypatch, enable_autotune):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.praxis1 import pipeline as module

    tuned = []

    @contextlib.contextmanager
    def record_autotune(**kwargs):
        tuned.append(kwargs)
        yield

    monkeypatch.setattr(module, "autotune", record_autotune)
    policy = _Policy(_commands("bimanual"))
    pipeline = _pipeline("bimanual", policy)
    pipeline.pipeline_config = SimpleNamespace(
        torch_compile=SimpleNamespace(enable_autotune=enable_autotune)
    )

    pipeline.warmup()

    # One episode: a first call (one frame) and a later call (the executed chunk and now).
    assert len(policy.episodes) == 1
    stacks = [len(obs["image.exterior"]) for obs, _ in policy.episodes[0].calls]
    assert stacks == [1, 25]
    assert [kwargs["skip_dynamic_tuning_buckets"] for kwargs in tuned] == (
        [True] if enable_autotune else []
    )
