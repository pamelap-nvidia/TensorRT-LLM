# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Praxis-1 window-joint sampler: float64 time grid, seeded CPU noise, text guidance and the Euler loop.

Noising is ``x_t = (1 - t) * x0 + t * eps`` and the models predict the velocity ``v = eps - x0``. One Euler
step is ``x + dt * v`` with a negative Python-float ``dt``. The window holds the context chunks and the
chunk being served, all denoised together, video and actions.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

# The video noise and the action noise use separate generators.
VIDEO_SALT = 0
ACTION_SALT = 1
_SEED_MASK = 0x7FFFFFFFFFFFFFFF


class Velocity(Protocol):
    """Velocities of the window state at time ``t_cur`` under the text condition ``text``.

    ``x_video`` is the ``[1, C, frames, h, w]`` float32 video state and ``x_action`` the ``[frames, A]`` float32
    action state. Returns the float32 video and action velocities in those shapes; ``decode=False`` skips the
    video (None) and ``act=False`` skips the actions (None).
    """

    def __call__(
        self,
        text: torch.Tensor,
        x_video: torch.Tensor,
        x_action: torch.Tensor,
        t_cur: float,
        decode: bool,
        act: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]: ...


TraceFn = Callable[[str, torch.Tensor], None]


@dataclass(frozen=True)
class SamplerSettings:
    """Sampler recipe of one call; ``cfg_scale`` guides the actions and ``cfg_video_scale`` the video.

    A guidance scale of 1.0 turns that guidance off; with both at 1.0 a step makes one pass.
    """

    num_steps: int = 2
    t_shift: float = 12.5
    cfg_scale: float = 1.0
    cfg_video_scale: float = 4.0

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
        for name, value in (
            ("cfg_scale", self.cfg_scale),
            ("cfg_video_scale", self.cfg_video_scale),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite float >= 0, got {value!r}")

    @property
    def guided(self) -> bool:
        """Whether a step makes the second, unguided pass."""
        return not (self.cfg_scale == 1.0 and self.cfg_video_scale == 1.0)


def window_time_grid(*, num_steps: int, shift: float = 1.0) -> list[float]:
    """Descending float64 grid from 1 to 0: ``u = linspace(1, 0)`` warped by ``s * u / (1 + (s - 1) * u)``."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    ts = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    if shift != 1.0:
        ts = shift * ts / (1.0 + (shift - 1.0) * ts)
    return [float(t) for t in ts]


def noise_seed(seed: int, salt: int) -> int:
    """Generator seed of a noise stream: ``(seed * 1000003 + salt) & (2**63 - 1)``."""
    return (int(seed) * 1000003 + int(salt)) & _SEED_MASK


def seeded_normal(*, shape: Sequence[int], seed: int, salt: int) -> torch.Tensor:
    """Float32 standard normal CPU noise drawn from the generator seeded :func:`noise_seed`."""
    generator = torch.Generator().manual_seed(noise_seed(seed, salt))
    return torch.randn(tuple(shape), generator=generator)


def guidance_combine(*, cond: torch.Tensor, uncond: torch.Tensor, scale: float) -> torch.Tensor:
    """``v_u + scale * (v_c - v_u)`` in float32; scale 1.0 returns ``cond`` untouched to keep its bits."""
    if float(scale) == 1.0:
        return cond
    return uncond.float() + float(scale) * (cond.float() - uncond.float())


Passes = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
_State = tuple[torch.Tensor, torch.Tensor, float]


def _both(
    parts: tuple[torch.Tensor | None, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor]:
    video, action = parts
    if video is None or action is None:
        raise ValueError("the guided pass must return the video and the action velocity")
    return video, action


def _passes_in_sequence(
    *,
    velocity: Velocity,
    probe: TraceFn,
    step: int,
    state: _State,
    text: torch.Tensor,
    text_uncond: torch.Tensor | None,
    uncond_parts: tuple[bool, bool],
) -> Passes:
    """The guided pass, then the unguided one when the step is guided."""
    xv, xa, t_cur = state
    probe("pass.marker", torch.tensor([step, 0]))
    v, a = _both(velocity(text, xv, xa, t_cur, True))
    if text_uncond is None:
        return v, a, None, None
    probe("pass.marker", torch.tensor([step, 1]))
    decode_uncond, act_uncond = uncond_parts
    v_u, a_u = velocity(text_uncond, xv, xa, t_cur, decode_uncond, act=act_uncond)
    return v, a, v_u, a_u


def sample_window_joint(
    *,
    velocity: Velocity,
    noise_video: torch.Tensor,
    noise_action: torch.Tensor,
    settings: SamplerSettings,
    text: torch.Tensor,
    text_uncond: torch.Tensor | None,
    trace: TraceFn | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate the video and the action noise of the whole window from t = 1 to t = 0.

    A guided step makes a second, unguided pass with ``text_uncond`` that computes only what a guidance scale
    reads: its video with ``cfg_video_scale`` not 1, its actions with ``cfg_scale`` not 1. A trace keeps both
    parts.

    Args:
        velocity: The model velocity of the window (see :class:`Velocity`).
        noise_video: ``[1, C, frames, h, w]`` float32 video noise at t = 1.
        noise_action: ``[frames, A]`` float32 action noise at t = 1.
        settings: Steps, time shift and guidance scales.
        text: ``[1, S, D]`` states of the prompt.
        text_uncond: ``[1, S', D]`` states of the blank caption; required when ``settings.guided``.
        trace: Called with named intermediate tensors (time grid, guidance inputs and outputs).

    Returns:
        The video and the action state at t = 0, in the shapes and dtypes of the noise.
    """
    guided = settings.guided
    if guided and text_uncond is None:
        raise ValueError("text guidance needs the encoded blank caption")

    def probe(name: str, tensor: torch.Tensor) -> None:
        if trace is not None:
            trace(name, tensor)

    grid = window_time_grid(num_steps=settings.num_steps, shift=settings.t_shift)
    probe("sampler.time_grid", torch.tensor(grid, dtype=torch.float64))
    uncond_parts = (
        trace is not None or float(settings.cfg_video_scale) != 1.0,
        trace is not None or float(settings.cfg_scale) != 1.0,
    )
    uncond_text = text_uncond if guided else None
    xv, xa = noise_video, noise_action
    for step in range(settings.num_steps):
        t_cur, t_next = grid[step], grid[step + 1]
        v, a, v_u, a_u = _passes_in_sequence(
            velocity=velocity,
            probe=probe,
            step=step,
            state=(xv, xa, t_cur),
            text=text,
            text_uncond=uncond_text,
            uncond_parts=uncond_parts,
        )
        for kind, cond, uncond, scale in (
            ("video", v, v_u, settings.cfg_video_scale),
            ("action", a, a_u, settings.cfg_scale),
        ):
            if uncond is None:
                continue
            out = guidance_combine(cond=cond, uncond=uncond, scale=scale)
            probe(f"cfg_combine.{kind}.cond", cond)
            probe(f"cfg_combine.{kind}.uncond", uncond)
            probe(f"cfg_combine.{kind}.out", out)
            if kind == "video":
                v = out
            else:
                a = out
        dt = t_next - t_cur
        xv = xv + dt * v
        xa = xa + dt * a
    return xv, xa


__all__ = [
    "ACTION_SALT",
    "VIDEO_SALT",
    "SamplerSettings",
    "TraceFn",
    "Velocity",
    "guidance_combine",
    "noise_seed",
    "sample_window_joint",
    "seeded_normal",
    "window_time_grid",
]
