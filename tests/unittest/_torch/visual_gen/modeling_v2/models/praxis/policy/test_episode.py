# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 window assembly and policy calls with stand-in models (CPU, no weights)."""

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import (
    episode,
    rig_droid,
    rig_yam,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.geometry import NormStats
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.sampler import (
    SamplerSettings,
    sample_window_joint,
    seeded_normal,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import PolicyLayout

pytestmark = pytest.mark.cpu_only

_CHANNELS = 4


def _layout(embodiment: str) -> PolicyLayout:
    dim = rig_yam.ACTION_DIM if embodiment == "bimanual" else rig_droid.ACTION_DIM
    rng = np.random.default_rng(0)
    return PolicyLayout(
        embodiment=embodiment,
        stats=NormStats(
            action_q01=(rng.normal(size=dim) - 1).astype(np.float32),
            action_q99=(rng.normal(size=dim) + 1).astype(np.float32),
            proprio_mean=rng.normal(size=dim).astype(np.float32),
            proprio_std=np.abs(rng.normal(size=dim)).astype(np.float32),
        ),
        dims=rig_yam.Q99_DIMS if embodiment == "bimanual" else rig_droid.Q99_DIMS,
        fps=15.0,
        num_chunks=4,
        chunk_latents=6,
        action_dim=4 * dim,
        tile_size=(32, 64),
        aspect_tol=0.03,
        antialias=True,
        blank_caption=" ",
    )


def _encode(clip: torch.Tensor) -> torch.Tensor:
    """A causal stand-in for the video encoder: per-frame features, then a running mean over time."""
    x = clip[0, :, :, ::16, ::16] / 255.0
    feat = torch.cumsum(torch.cat([x, x[:1] - x[2:]]), dim=1)
    ends = [4 * k for k in range((x.shape[1] - 1) // 4 + 1)]
    return feat[:, ends].unsqueeze(0).to(torch.bfloat16)


def _forward(
    hidden_states,
    encoder_hidden_states,
    timestep,
    *,
    anchor,
    clean,
    noised_actions,
    action_timestep,
    proprio,
    decode,
    act,
):
    """A stand-in DiT forward that reads every input."""
    cond = encoder_hidden_states.float().mean() + anchor.float().mean() + proprio.mean()
    if clean is not None:
        cond = cond + 0.5 * clean.float().mean()
    video = hidden_states.float() * 0.9 - 0.1 * timestep.float().mean() + cond
    action = noised_actions * 0.8 + action_timestep.mean() + 0.5 * cond
    return (video.to(torch.bfloat16) if decode else None, action if act else None)


class _Texts:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> torch.Tensor:
        self.prompts.append(prompt)
        g = torch.Generator().manual_seed(len(prompt))
        return torch.randn(1, 3 + len(prompt) % 4, 16, generator=g)


class _Velocities:
    """A velocity factory over :func:`episode.dit_velocity` that records windows and first states."""

    def __init__(self) -> None:
        self.windows: list[episode.Window] = []
        self.noise: list[tuple[torch.Tensor, torch.Tensor]] = []

    def __call__(self, window: episode.Window):
        self.windows.append(window)
        inner = episode.dit_velocity(_forward, window)
        first = True

        def velocity(text, x_video, x_action, t_cur, decode, act=True):
            nonlocal first
            if first:
                self.noise.append((x_video.clone(), x_action.clone()))
                first = False
            return inner(text, x_video, x_action, t_cur, decode, act)

        return velocity


def _policy(embodiment: str, velocities=None, texts=None, decode_video=None):
    return episode.PraxisPolicy(
        layout=_layout(embodiment),
        encode_video=_encode,
        encode_text=texts or _Texts(),
        velocity=velocities or _Velocities(),
        device="cpu",
        decode_video=decode_video,
    )


def _inputs(depth: int, chunk_index: int = 3) -> episode.ChunkInputs:
    g = torch.Generator().manual_seed(depth)
    return episode.ChunkInputs(
        anchor=torch.randn(1, _CHANNELS, 1, 2, 4, generator=g).to(torch.bfloat16),
        clean=None
        if depth == 0
        else torch.randn(1, _CHANNELS, 6 * depth, 2, 4, generator=g).to(torch.bfloat16),
        boundary_poses=np.zeros((depth + 1, 8), np.float32),
        proprio=torch.zeros(1, 1, 10),
        proprio_all=torch.randn(1, depth + 1, 10, generator=g),
        depth=depth,
        pose_now=np.zeros(8, np.float32),
        chunk_index=chunk_index,
        prompt="p",
        frame=None,
    )


@pytest.mark.parametrize("depth", [0, 1, 3])
def test_sample_chunk_builds_the_window_and_seeds_the_noise(depth: int) -> None:
    velocities = _Velocities()
    policy = _policy("single_arm", velocities=velocities)
    inputs = _inputs(depth)
    text, blank = torch.randn(1, 5, 16), torch.randn(1, 2, 16)
    settings = SamplerSettings()
    video, actions = policy.sample_chunk(
        text=text, text_uncond=blank, inputs=inputs, seed=11, settings=settings
    )
    (window,) = velocities.windows
    assert window.num_chunks == depth + 1
    assert window.anchor.dtype == torch.bfloat16 and torch.equal(window.anchor, inputs.anchor)
    assert (window.clean is None) == (depth == 0)
    assert window.proprio.dtype == torch.float32 and torch.equal(window.proprio, inputs.proprio_all)
    frames = 6 * (depth + 1)
    noise_video = seeded_normal(shape=(1, _CHANNELS, frames, 2, 4), seed=11, salt=0)
    noise_action = seeded_normal(shape=(frames, 40), seed=11, salt=1)
    assert torch.equal(velocities.noise[0][0], noise_video)
    assert torch.equal(velocities.noise[0][1], noise_action)
    want_video, want_actions = sample_window_joint(
        velocity=episode.dit_velocity(_forward, window),
        noise_video=noise_video,
        noise_action=noise_action,
        settings=settings,
        text=text.to(torch.bfloat16),
        text_uncond=blank.to(torch.bfloat16),
    )
    assert torch.equal(video, want_video[:, :, 6 * depth :])
    assert torch.equal(actions, want_actions[6 * depth :][None])
    assert video.dtype == actions.dtype == torch.float32


def test_sample_chunk_checks_the_window() -> None:
    policy = _policy("single_arm")
    kwargs = dict(text=torch.randn(1, 5, 16), text_uncond=None, seed=0, settings=SamplerSettings())
    with pytest.raises(ValueError, match="out of range"):
        policy.sample_chunk(inputs=_inputs(4), **kwargs)
    with pytest.raises(ValueError, match="proprio_all"):
        policy.sample_chunk(inputs=_inputs(1)._replace(proprio_all=torch.zeros(1, 3, 10)), **kwargs)


def test_dit_velocity_uses_the_reference_dtypes() -> None:
    seen = {}

    def forward(hidden_states, encoder_hidden_states, timestep, **kwargs):
        seen.update(hidden_states=hidden_states, timestep=timestep, **kwargs)
        return _forward(hidden_states, encoder_hidden_states, timestep, **kwargs)

    window = episode.Window(
        anchor=torch.zeros(1, 4, 1, 2, 2, dtype=torch.bfloat16),
        clean=None,
        proprio=torch.zeros(1, 2, 10),
        num_chunks=2,
    )
    x_video, x_action = torch.randn(1, 4, 12, 2, 2), torch.randn(12, 40)
    video, action = episode.dit_velocity(forward, window)(
        torch.randn(1, 3, 16), x_video, x_action, 0.75, True
    )
    assert seen["hidden_states"].dtype == torch.bfloat16
    assert seen["timestep"].dtype == torch.bfloat16 and seen["timestep"].shape == (1, 2)
    assert seen["action_timestep"].dtype == torch.float32
    assert torch.equal(seen["action_timestep"], torch.full((1, 2), 0.75))
    assert torch.equal(seen["noised_actions"], x_action[None]) and seen["act"]
    assert video.dtype == torch.float32 and video.shape == x_video.shape
    assert action.dtype == torch.float32 and action.shape == x_action.shape
    skipped = episode.dit_velocity(forward, window)(
        torch.randn(1, 3, 16), x_video, x_action, 0.75, False, act=False
    )
    assert skipped == (None, None)


def _droid_obs(rng: np.random.Generator, frames: int) -> dict:
    return {
        "image.exterior": rng.integers(0, 256, (frames, 72, 128, 3), dtype=np.uint8),
        "image.wrist": rng.integers(0, 256, (frames, 72, 128, 3), dtype=np.uint8),
        "robot_state.ee_pose": np.tile([0.4, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0], (frames, 1)),
        "grip": np.zeros(frames, np.float32),
        "task": "Put the red block in the bowl.",
    }


def _yam_obs(rng: np.random.Generator, frames: int) -> dict:
    obs = {
        rig_yam.VIEW_KEY_CANDIDATES[v][0]: rng.integers(0, 256, (frames, 40, 64, 3), dtype=np.uint8)
        for v in rig_yam.VIEWS
    }
    for side in rig_yam.SIDES:
        obs[f"robot_state.{side}.ee_pose"] = np.tile([0.4, 0.2, 0.35, 1.0, 0, 0, 0], (frames, 1))
        obs[f"grip.{side}"] = np.zeros(frames, np.float32)
    obs["task"] = "Pick up the pen"
    return obs


@pytest.mark.parametrize("embodiment", ["single_arm", "bimanual"])
def test_episode_calls(embodiment: str) -> None:
    """A first call returns 21 commands, later calls 24; call k draws its noise with seed + k."""
    velocities, texts = _Velocities(), _Texts()
    policy = _policy(embodiment, velocities=velocities, texts=texts)
    run = policy.episode(seed=11, max_context_chunks=1, exec_horizon=24)
    rng = np.random.default_rng(0)
    make_obs = _yam_obs if embodiment == "bimanual" else _droid_obs
    guided, plain = SamplerSettings(cfg_video_scale=4.0), SamplerSettings(cfg_video_scale=1.0)
    results = [
        run.step(make_obs(rng, frames), settings)
        for frames, settings in ((1, guided), (25, plain), (25, guided))
    ]
    action_dim = policy.layout.action_dim // 4
    assert [len(r.commands) for r in results] == [21, 24, 24]
    assert [r.rows.shape for r in results] == [(21, action_dim), (24, action_dim), (24, action_dim)]
    assert [r.inputs.depth for r in results] == [0, 1, 1]
    # Latent grid of the stand-in encoder: the canvas subsampled by 16 (2 or 3 tiles of 32x64).
    width = 8 if embodiment == "single_arm" else 12
    for k, (result, window) in enumerate(zip(results, velocities.windows, strict=True)):
        assert result.video.shape == (1, _CHANNELS, 6, 2, width)
        want = seeded_normal(shape=velocities.noise[k][0].shape, seed=11 + k, salt=0)
        assert torch.equal(velocities.noise[k][0], want)
        assert window.num_chunks == result.inputs.depth + 1
    prompt = "Put the red block in the bowl." if embodiment == "single_arm" else "Pick up the pen"
    assert texts.prompts == [prompt, " ", prompt, prompt, " "]
    if embodiment == "single_arm":
        mode = results[0].commands[0]["robot_command"]["mode"]
        assert mode == rig_droid.DROID_IMPEDANCE
    else:
        assert set(results[0].commands[0]) >= {"robot_command.left", "robot_command.right"}


@pytest.mark.parametrize("frames, depth", [(1, 0), (25, 1)])
def test_decode_video_puts_the_context_first(frames: int, depth: int) -> None:
    latents = []

    def decode(latent: torch.Tensor) -> torch.Tensor:
        latents.append(latent)
        t = 1 + 4 * (latent.shape[2] - 1)
        return torch.arange(t, dtype=torch.uint8).view(t, 1, 1, 1).expand(t, 3, 2, 2)

    policy = _policy("single_arm", decode_video=decode)
    run = policy.episode(seed=0, max_context_chunks=1, exec_horizon=24)
    rng = np.random.default_rng(1)
    if depth:
        run.step(_droid_obs(rng, 1), SamplerSettings())
    result = run.step(_droid_obs(rng, frames), SamplerSettings())
    frames_out = run.decode_video(result)
    assert frames_out.shape[0] == len(result.commands) == len(result.rows)
    (latent,) = latents
    if depth:
        assert torch.equal(latent[:, :, :6], result.inputs.clean)
        assert latent.dtype == result.inputs.clean.dtype and latent.shape[2] == 12
    else:
        assert torch.equal(latent, result.video)
    # The decoded frames are the last ones: one per command row.
    t = 1 + 4 * (latent.shape[2] - 1)
    assert int(frames_out[0, 0, 0, 0]) == t - len(result.rows)


def test_make_rig_follows_the_embodiment() -> None:
    assert isinstance(episode.make_rig(_layout("bimanual")), rig_yam.YamRig)
    droid = episode.make_rig(_layout("single_arm"))
    assert isinstance(droid, rig_droid.DroidRig)
    assert droid.mode == rig_droid.DROID_IMPEDANCE and droid.antialias
    with pytest.raises(ValueError, match="no video decoder"):
        run = _policy("single_arm").episode(seed=0, max_context_chunks=1, exec_horizon=24)
        run.decode_video(run.step(_droid_obs(np.random.default_rng(2), 1), SamplerSettings()))
