# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 on trtllm-serve's action routes: metadata, sessions, msgpack and JSON steps, errors."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import requests
import torch

from defs.common import get_free_port_in_ci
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
    write_serve_config,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.checkpoint import read_praxis_config
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import (
    RIGS as PRAXIS_RIGS,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import praxis_settings
from tensorrt_llm.serve.visual_gen_action_utils import pack_msgpack, unpack_msgpack

METADATA = "/v1/actions/metadata"
SESSIONS = "/v1/actions/sessions"
MSGPACK_HEADERS = {"Content-Type": "application/msgpack", "Accept": "application/msgpack"}
SERVER_START_TIMEOUT_S = 900
REQUEST_TIMEOUT_S = 300


@contextmanager
def _action_server(llm_root: str, rig: Rig, tmp_path: Path) -> Iterator[str]:
    """Serve ``rig``'s checkpoint with the example config; yields the server URL."""
    config = write_serve_config(llm_root, tmp_path / "praxis.yml")
    port = get_free_port_in_ci()
    url = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "server.log"
    env = dict(
        os.environ,
        TLLM_LOG_LEVEL="INFO",
        PYTHONUNBUFFERED="1",
        TRTLLM_MEDIA_STORAGE_PATH=str(tmp_path / "media"),
    )
    with log_path.open("w") as log:
        process = subprocess.Popen(
            ["trtllm-serve", rig.path, "--host", "127.0.0.1", "--port", str(port)]
            + ["--visual_gen_args", str(config)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            begin = time.monotonic()
            while time.monotonic() - begin < SERVER_START_TIMEOUT_S:
                assert process.poll() is None, log_path.read_text()[-20000:]
                try:
                    if requests.get(f"{url}/health", timeout=5).status_code == 200:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(1)
            else:
                pytest.fail(f"trtllm-serve did not become ready:\n{log_path.read_text()[-20000:]}")
            print(f"trtllm-serve ready in {time.monotonic() - begin:.0f} s")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=60)


def _expected_metadata(rig: Rig) -> dict:
    """The metadata the routes answer from the checkpoint's policy declaration."""
    settings = praxis_settings(read_praxis_config(rig.path))
    layouts = PRAXIS_RIGS[settings.embodiment]
    return {
        "object": "action.metadata",
        "meta": {
            "policy_family": "praxis",
            "cameras": list(rig.camera_keys),
            "state_dim": rig.state_dim,
            "state_layout": layouts.state_layout,
            "action_horizon": LATER_CALL_ROWS,
            "action_dim": rig.action_dim,
            "action_layout": layouts.command_layout,
            "predicted_video": True,
        },
        "defaults": {
            "num_inference_steps": settings.num_steps,
            "guidance_scale": settings.cfg_video_scale,
            "return_video": False,
            "guidance_scale_action": settings.cfg_scale,
        },
        "sessions": {"max_sessions": 32, "idle_timeout_s": 600.0, "open_sessions": 0},
    }


def _step_body(obs: dict, **parameters) -> dict:
    return {"task": PROMPT, "observation": obs, "parameters": parameters}


def _to_lists(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _to_lists(item) for key, item in value.items()}
    return value


def _open(url: str, seed: int) -> dict:
    response = requests.post(url + SESSIONS, json={"settings": {"seed": seed}}, timeout=60)
    assert response.status_code == 201, response.text
    return response.json()


def _step_msgpack(url: str, session_id: str, body: dict) -> requests.Response:
    return requests.post(
        f"{url}{SESSIONS}/{session_id}/steps",
        data=pack_msgpack(body),
        headers=MSGPACK_HEADERS,
        timeout=REQUEST_TIMEOUT_S,
    )


def _check_step(result: dict, *, rig: Rig, index: int, rows: int, state: np.ndarray) -> np.ndarray:
    """Check a step response and return its action rows ``[rows, action_dim]``."""
    assert result["object"] == "action.step"
    assert result["index"] == index
    assert result["timings"]["policy_ms"] > 0
    values = np.array(result["action"], dtype=np.float32)
    assert values.shape == (rows, rig.action_dim)
    check_chunk(
        torch.from_numpy(values)[None],
        rig=rig,
        rows=rows,
        commands=result["extras"]["commands"],
        state=state,
    )
    return values


@requires_praxis_gpu
@pytest.mark.skip_less_device_memory(MIN_DEVICE_MEMORY_MIB)
def test_action_route(llm_root: str, tmp_path: Path) -> None:
    """DROID on trtllm-serve: the metadata, msgpack and JSON sessions, 4xx errors and the client."""
    rig = RIGS["droid"]
    first = observation(rig, count=1, start=0)
    with _action_server(llm_root, rig, tmp_path) as url:
        response = requests.get(url + METADATA, timeout=30)
        assert response.status_code == 200, response.text
        metadata = response.json()
        assert metadata.pop("model")
        assert set(metadata.pop("parameters")) == {
            "return_video",
            "reset_context",
            "guidance_scale_action",
            "descriptor",
            "robot_state.q",
        }
        assert metadata == _expected_metadata(rig)

        # A msgpack session: one frame per camera first.
        session = _open(url, seed=0)
        assert session["meta"] == metadata["meta"] and session["settings"] == {"seed": 0}
        response = _step_msgpack(url, session["id"], _step_body(first))
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("application/msgpack")
        msgpack_actions = _check_step(
            unpack_msgpack(response.content),
            rig=rig,
            index=0,
            rows=FIRST_CALL_ROWS,
            state=first["state"],
        )

        # The same step as JSON in another session with the same seed gives the same actions.
        json_session = _open(url, seed=0)
        response = requests.post(
            f"{url}{SESSIONS}/{json_session['id']}/steps",
            json=_to_lists(_step_body(first)),
            timeout=REQUEST_TIMEOUT_S,
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("application/json")
        json_actions = _check_step(
            response.json(), rig=rig, index=0, rows=FIRST_CALL_ROWS, state=first["state"]
        )
        np.testing.assert_array_equal(json_actions, msgpack_actions)
        assert (
            requests.delete(f"{url}{SESSIONS}/{json_session['id']}", timeout=60).status_code == 204
        )

        # Observations the policy cannot read are the client's errors; the server keeps serving.
        errors = _open(url, seed=0)
        missing_camera = {**first, "images": {"exterior": first["images"]["exterior"]}}
        zero_quaternion = {**first, "state": np.zeros_like(first["state"])}
        narrow_state = {**first, "state": first["state"][:, :-1]}
        for bad, message in (
            (missing_camera, "wrist"),
            (narrow_state, "state rows"),
            (zero_quaternion, "quaternion"),
        ):
            response = _step_msgpack(url, errors["id"], _step_body(bad))
            assert 400 <= response.status_code < 500, (response.status_code, response.text)
            assert message in response.json()["message"], response.text
        assert requests.delete(f"{url}{SESSIONS}/{errors['id']}", timeout=60).status_code == 204

        # The executed rows and the current frame, with the predicted video.
        later = observation(rig, count=FIRST_CALL_ROWS + 1, start=0)
        response = _step_msgpack(url, session["id"], _step_body(later, return_video=True))
        assert response.status_code == 200, response.text
        result = unpack_msgpack(response.content)
        _check_step(result, rig=rig, index=1, rows=LATER_CALL_ROWS, state=later["state"])
        video = torch.from_numpy(np.array(result["video"]))[None]
        check_video(video, 15.0, rig=rig, rows=LATER_CALL_ROWS)

        status = requests.get(f"{url}{SESSIONS}/{session['id']}", timeout=30).json()
        assert (status["status"], status["steps"]) == ("idle", 2)
        assert requests.delete(f"{url}{SESSIONS}/{session['id']}", timeout=60).status_code == 204
        response = _step_msgpack(url, session["id"], _step_body(first))
        assert response.status_code == 404, response.text

        # The model-agnostic client example runs a session against the same server.
        client = Path(llm_root) / "examples/visual_gen/serve/action_policy_client.py"
        video_shape = list(video.shape[1:])
        for options, expected in (
            (
                ["--steps", "2", "--return-video"],
                [f"action [{LATER_CALL_ROWS}, {rig.action_dim}]", f"predicted video {video_shape}"],
            ),
            (["--json", "--steps", "1"], [f"action [{FIRST_CALL_ROWS}, {rig.action_dim}]"]),
        ):
            run = subprocess.run(
                [sys.executable, str(client), "--base-url", f"{url}/v1", *options],
                capture_output=True,
                text=True,
                timeout=2 * REQUEST_TIMEOUT_S,
            )
            print(run.stdout)
            assert run.returncode == 0, run.stdout + run.stderr
            for line in expected:
                assert line in run.stdout, run.stdout

        # Every session above was deleted, the client's included.
        metadata = requests.get(url + METADATA, timeout=30).json()
        assert metadata["sessions"]["open_sessions"] == 0
