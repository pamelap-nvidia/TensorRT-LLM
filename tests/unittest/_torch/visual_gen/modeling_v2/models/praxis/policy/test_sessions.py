# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The Praxis-1 session table: explicit open and close, a hard limit and concurrent access (CPU)."""

import threading

import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.sessions import (
    MAX_SESSIONS,
    SessionExistsError,
    SessionTable,
    SessionTableFullError,
)

pytestmark = pytest.mark.cpu_only


def test_sessions_open_and_close_explicitly() -> None:
    assert MAX_SESSIONS == 32
    table: SessionTable[str] = SessionTable(max_sessions=2)
    assert table.max_sessions == 2
    table.open(session_id="a", episode="A")
    table.open(session_id="b", episode="B")
    assert table.get(session_id="a") == "A" and "b" in table and len(table) == 2
    assert table.get(session_id="c") is None

    # A full table refuses rather than dropping a session, and an open id is not reused.
    with pytest.raises(SessionTableFullError, match="at most 2 open sessions"):
        table.open(session_id="c", episode="C")
    assert table.close(session_id="a") == "A"
    with pytest.raises(SessionExistsError, match="'b' is already open"):
        table.open(session_id="b", episode="B2")
    table.open(session_id="c", episode="C")
    assert table.get(session_id="b") == "B" and table.get(session_id="c") == "C"

    assert table.close(session_id="a") is None
    assert "a" not in table and len(table) == 2
    with pytest.raises(ValueError, match="max_sessions"):
        SessionTable(max_sessions=0)


def test_concurrent_opens_fill_the_table_exactly() -> None:
    table: SessionTable[object] = SessionTable(max_sessions=8)
    workers = 8
    start = threading.Barrier(workers, timeout=60)
    opened: list[list[str]] = [[] for _ in range(workers)]
    errors: list[BaseException] = []

    def work(index: int) -> None:
        try:
            start.wait()
            for round_ in range(50):
                session_id = f"session-{index}-{round_}"
                try:
                    table.open(session_id=session_id, episode=object())
                except SessionTableFullError:
                    continue
                opened[index].append(session_id)
                assert table.get(session_id=session_id) is not None
                if round_ % 2:
                    assert table.close(session_id=session_id) is not None
                    opened[index].pop()
        except BaseException as error:  # noqa: BLE001 - reported by the main thread
            errors.append(error)
            start.abort()

    threads = [threading.Thread(target=work, args=(k,)) for k in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads)
    assert not errors, errors
    # The limit held, and every session a worker kept is in the table.
    kept = [session_id for ids in opened for session_id in ids]
    assert len(table) == len(kept) == 8
    assert all(session_id in table for session_id in kept)
