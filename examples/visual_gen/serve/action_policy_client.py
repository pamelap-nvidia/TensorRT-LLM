#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""Client of the action policy routes of trtllm-serve.

Works with any VisualGen model that trtllm-serve serves as an action policy. The client reads
GET /v1/actions/metadata for the camera views, the width of a state row and the action layout,
opens a session with POST /v1/actions/sessions, and runs a few steps on
POST /v1/actions/sessions/{id}/steps with a synthetic observation that matches the session's meta.
It prints the shape of each action chunk and the robot commands the policy returns, and deletes the
session at the end.

Bodies are msgpack by default, with numpy arrays as msgpack-numpy maps (the format of
openpi-client); --json sends and receives nested lists instead.

Serve an action policy first, for example Runway Praxis-1 on one GPU:

    trtllm-serve runwayml/praxis-1-droid \
        --visual_gen_args examples/visual_gen/configs/praxis-1-bf16-1gpu.yaml

Then:

    python action_policy_client.py --task "Put the red block in the bowl"
    python action_policy_client.py --json --steps 2
    python action_policy_client.py --return-video

Requires requests, msgpack and numpy.
"""

import argparse
from typing import Any

import msgpack
import numpy as np
import requests

MSGPACK = "application/msgpack"


def _encode_numpy(obj: Any) -> dict[bytes, Any]:
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": list(obj.shape),
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    raise TypeError(f"cannot encode {type(obj).__name__} in msgpack")


def _decode_numpy(obj: dict) -> Any:
    def field(name: str) -> Any:
        # msgpack-numpy writes its keys as bytes.
        return obj.get(name.encode(), obj.get(name))

    if field("__ndarray__"):
        dtype = np.dtype(field("dtype"))
        return np.frombuffer(field("data"), dtype=dtype).reshape(field("shape"))
    if field("__npgeneric__"):
        return np.dtype(field("dtype")).type(field("data"))
    return obj


def pack_msgpack(payload: Any) -> bytes:
    """Encode a request body as msgpack, numpy arrays as msgpack-numpy maps."""
    return msgpack.packb(payload, default=_encode_numpy, use_bin_type=True)


def unpack_msgpack(body: bytes) -> Any:
    """Decode a msgpack response body; msgpack-numpy maps become numpy arrays."""
    return msgpack.unpackb(body, object_hook=_decode_numpy, raw=False)


def to_lists(value: Any) -> Any:
    """A body with its numpy arrays as nested lists, for JSON."""
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, dict):
        return {key: to_lists(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_lists(item) for item in value]
    return value


def camera_frames(
    camera_keys: list[str], count: int, start: int, height: int, width: int
) -> dict[str, np.ndarray]:
    """Synthetic uint8 frames ``[count, height, width, 3]`` of each camera, oldest first."""
    frame_index = start + np.arange(count)
    frames = np.empty((count, height, width, 3), np.uint8)
    frames[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)
    frames[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    frames[..., 2] = (37 * frame_index % 256)[:, None, None]
    return {key: np.roll(frames, 64 * i, axis=2) for i, key in enumerate(camera_keys)}


def state_row(values: list[float], state_dim: int) -> np.ndarray:
    """One float32 state row of ``state_dim`` values: ``values`` repeated, once per arm."""
    if state_dim % len(values):
        raise SystemExit(
            f"The policy reads state rows of {state_dim} values; pass --state with "
            f"{state_dim} values (or a divisor of it, repeated)."
        )
    return np.tile(np.asarray(values, np.float32), state_dim // len(values))


def check(response: requests.Response, expected: int = 200) -> requests.Response:
    """The response, or exit with the error envelope the server answered."""
    if response.status_code != expected:
        # Errors come back as a JSON error envelope, whatever the request format.
        raise SystemExit(
            f"{response.request.method} {response.url} answered {response.status_code}: "
            f"{response.text}"
        )
    return response


def post_step(http: requests.Session, url: str, body: dict, use_json: bool, timeout: float) -> dict:
    """POST one step; the response as a dict with numpy arrays (msgpack) or lists (JSON)."""
    if use_json:
        response = check(http.post(url, json=to_lists(body), timeout=timeout))
        return response.json()
    response = check(
        http.post(
            url,
            data=pack_msgpack(body),
            headers={"Content-Type": MSGPACK, "Accept": MSGPACK},
            timeout=timeout,
        )
    )
    return unpack_msgpack(response.content)


def run_steps(http: requests.Session, steps_url: str, meta: dict, args: argparse.Namespace) -> None:
    """Run ``args.steps`` steps of one session, the robot executing each whole chunk in between."""
    height, width = (int(size) for size in args.frame_size.lower().split("x"))
    state_dim = meta["state_dim"]
    row = (
        None
        if state_dim is None
        else state_row([float(v) for v in args.state.split(",")], state_dim)
    )
    current = 0  # index of the current frame in the episode
    executed = 0  # action rows the robot executed since the previous step
    for step in range(args.steps):
        # A step carries the frames since the previous step: one per executed action row, then
        # the current frame.
        count = executed + 1
        start = current - count + 1
        observation = {"images": camera_frames(meta["cameras"], count, start, height, width)}
        if row is not None:
            observation["state"] = np.tile(row, (count, 1))
        parameters = {}
        if args.return_video and step == args.steps - 1 and meta["predicted_video"]:
            parameters["return_video"] = True
        body = {"task": args.task, "observation": observation, "parameters": parameters}
        if not args.json:
            body["output_format"] = "numpy"
        result = post_step(http, steps_url, body, args.json, args.timeout)

        policy_ms = (result.get("timings") or {}).get("policy_ms", float("nan"))
        actions = result.get("action")
        if actions is None:
            print(f"Step {result['index']}: {count} frame(s) per camera -> no action")
        else:
            actions = np.asarray(actions, dtype=np.float32)
            print(
                f"Step {result['index']}: {count} frame(s) per camera -> action "
                f"{list(actions.shape)} in {policy_ms:.0f} ms"
            )
        commands = (result.get("extras") or {}).get("commands")
        if commands is not None:
            print(f"  {len(commands)} commands; the first: {to_lists(commands[0])}")
        if result.get("video") is not None:
            print(f"  predicted video {list(np.shape(result['video']))}")
        # The robot executes the whole chunk before the next step.
        executed = 0 if actions is None else actions.shape[0]
        current += executed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-url", default="http://localhost:8000/v1", help="Base URL of the API server."
    )
    parser.add_argument(
        "--task",
        default="Pick up the pen from the center of the table, then place the pen in the bag",
        help="Language instruction of the episode.",
    )
    parser.add_argument("--steps", type=int, default=3, help="Steps of the session.")
    parser.add_argument("--seed", type=int, default=0, help="Noise seed of the session.")
    parser.add_argument(
        "--frame-size",
        default="260x416",
        help="HxW of the synthetic camera frames. The default 16:10 size suits Runway Praxis-1.",
    )
    parser.add_argument(
        "--state",
        default="0.4,0.0,0.4,1.0,0.0,0.0,0.0,0.0",
        help="Comma-separated values of a state row, repeated to the width the policy reads. "
        "The default is an end-effector pose [x, y, z, qw, qx, qy, qz, grip] per arm; the "
        "session's meta.state_layout names the layout of the served policy.",
    )
    parser.add_argument(
        "--return-video",
        action="store_true",
        help="Ask the last step for the predicted video, when the policy predicts one.",
    )
    parser.add_argument("--json", action="store_true", help="Send and receive JSON steps.")
    parser.add_argument("--timeout", type=float, default=600.0, help="Seconds per request.")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    http = requests.Session()
    metadata = check(http.get(f"{base_url}/actions/metadata", timeout=args.timeout)).json()
    limits = metadata["sessions"]
    print(
        f"Model {metadata['model']} ({metadata['meta']['policy_family']} policy): "
        f"{limits['open_sessions']} of {limits['max_sessions']} sessions open"
    )
    print(f"  defaults: {metadata['defaults']}")

    session = check(
        http.post(
            f"{base_url}/actions/sessions",
            json={"settings": {"seed": args.seed}},
            timeout=args.timeout,
        ),
        expected=201,
    ).json()
    meta = session["meta"]
    print(f"Session {session['id']}, idle timeout {session['idle_timeout_s']:g} s")
    print(f"  cameras: {meta['cameras']}")
    print(f"  state rows of {meta['state_dim']}: {meta['state_layout']}")
    if meta["action_dim"] is not None:
        print(
            f"  chunks of up to {meta['action_horizon']} rows of {meta['action_dim']}: "
            f"{meta['action_layout']}"
        )
    session_url = f"{base_url}/actions/sessions/{session['id']}"
    try:
        run_steps(http, f"{session_url}/steps", meta, args)
    finally:
        # Ends the episode and frees its state on the server; the idle timeout is the backstop.
        check(http.delete(session_url, timeout=args.timeout), expected=204)
        print(f"Deleted session {session['id']}")


if __name__ == "__main__":
    main()
