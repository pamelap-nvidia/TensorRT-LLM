# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 policy sessions through the public VisualGen API on the released checkpoints."""

import time

import numpy as np
import pytest
import torch

from defs.visual_gen.modeling_v2.praxis.praxis1.praxis1_cases import (
    FIRST_CALL_ROWS,
    LATER_CALL_ROWS,
    MIN_DEVICE_MEMORY_MIB,
    PROMPT,
    RIGS,
    Rig,
    check_chunk,
    check_video,
    observation,
    requires_praxis_gpu,
    visual_gen_args,
)
from tensorrt_llm import VisualGen, VisualGenOutput, VisualGenParams


def _call(
    visual_gen: VisualGen,
    rig: Rig,
    *,
    session_id: str,
    count: int,
    start: int,
    return_video: bool = False,
) -> tuple[VisualGenOutput, np.ndarray]:
    """One call of an open session on ``count`` synthetic frames from frame ``start``, timed."""
    obs = observation(rig, count=count, start=start)
    params = VisualGenParams(
        extra_params={**obs, "session_id": session_id, "return_video": return_video},
    )
    begin = time.perf_counter()
    output = visual_gen.generate(inputs=PROMPT, params=params)
    print(
        f"{session_id} call with {count} frame(s): action {list(output.action.shape)} in "
        f"{1e3 * (time.perf_counter() - begin):.0f} ms"
    )
    return output, obs["state"]


@requires_praxis_gpu
@pytest.mark.skip_less_device_memory(MIN_DEVICE_MEMORY_MIB)
@pytest.mark.parametrize("embodiment", ["yam", "droid"])
def test_policy_session(llm_root: str, embodiment: str) -> None:
    """One session with the predicted video, a same-seed replay, another seed and the closes."""
    rig = RIGS[embodiment]
    begin = time.perf_counter()
    with VisualGen(model=rig.path, args=visual_gen_args(llm_root)) as visual_gen:
        print(f"{embodiment}: loaded and warmed up in {time.perf_counter() - begin:.0f} s")
        spec = visual_gen.action_policy_spec
        assert spec is not None
        assert spec.policy_family == "praxis"
        assert tuple(spec.camera_keys) == rig.camera_keys
        assert spec.state_dim == rig.state_dim
        assert (spec.action_horizon, spec.action_dim) == (LATER_CALL_ROWS, rig.action_dim)
        assert spec.sessions and spec.predicted_video and spec.max_sessions == 32
        assert {"images", "state", "session_id", "return_video"} <= set(
            visual_gen.extra_param_specs
        )
        # A session's seed is its episode's; every session gets the checkpoint's rig.
        for session_id, seed in (("a", 0), ("b", 0), ("c", 1)):
            opened = visual_gen.open_action_session(session_id, VisualGenParams(seed=seed))
            assert opened == spec

        # The first call carries one frame per camera; each later call the frames of the rows
        # executed since the previous call plus the current frame. The last call asks for the
        # predicted video, one frame per row.
        outputs = []
        current = executed = 0
        for call in range(3):
            output, state = _call(
                visual_gen,
                rig,
                session_id="a",
                count=executed + 1,
                start=current - executed,
                return_video=call == 2,
            )
            rows = FIRST_CALL_ROWS if call == 0 else LATER_CALL_ROWS
            check_chunk(
                output.action, rig=rig, rows=rows, commands=output.extras["commands"], state=state
            )
            if call < 2:
                assert output.video is None
            else:
                check_video(output.video, output.frame_rate, rig=rig, rows=rows)
            outputs.append(output)
            executed = output.action.shape[1]
            current += executed

        # A session with the same seed and observations replays the same actions.
        current = executed = 0
        for call in range(2):
            replay, _ = _call(
                visual_gen,
                rig,
                session_id="b",
                count=executed + 1,
                start=current - executed,
            )
            torch.testing.assert_close(replay.action, outputs[call].action, rtol=0, atol=0)
            executed = replay.action.shape[1]
            current += executed

        # Another seed draws other noise.
        other, _ = _call(visual_gen, rig, session_id="c", count=1, start=0)
        change = (other.action - outputs[0].action).abs().max().item()
        print(f"{embodiment}: seed 1 moves the first chunk by up to {change:.4f}")
        assert change > 0

        # A closed session is gone: its next call is the client's error.
        for session_id in "abc":
            visual_gen.close_action_session(session_id)
        with pytest.raises(ValueError, match="no open session 'a'"):
            _call(visual_gen, rig, session_id="a", count=1, start=0)
