# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The table of open Praxis-1 sessions: one episode per session id, opened and closed explicitly."""

import threading
from typing import Generic, TypeVar

# Sessions the pipeline keeps open at once; trtllm-serve opens no more than this.
MAX_SESSIONS = 32

T = TypeVar("T")


class SessionExistsError(ValueError):
    """A session with this id is already open (a client error)."""


class SessionTableFullError(RuntimeError):
    """Every place in the table holds an open session (a capacity error)."""


class SessionTable(Generic[T]):
    """Episodes of the open sessions by session id, at most ``max_sessions`` of them.

    Nothing is dropped to make room: :meth:`open` refuses while the table is full, and a session
    leaves only through :meth:`close`. Thread-safe: every method holds the table's lock, which does
    not cover the episodes themselves.
    """

    def __init__(self, *, max_sessions: int = MAX_SESSIONS) -> None:
        if max_sessions < 1:
            raise ValueError(f"max_sessions must be >= 1, got {max_sessions}")
        self._max_sessions = int(max_sessions)
        self._sessions: dict[str, T] = {}
        self._lock = threading.Lock()

    @property
    def max_sessions(self) -> int:
        return self._max_sessions

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def __contains__(self, session_id: object) -> bool:
        with self._lock:
            return session_id in self._sessions

    def open(self, *, session_id: str, episode: T) -> None:
        """Store the episode of a new session.

        Raises:
            SessionExistsError: ``session_id`` is already open.
            SessionTableFullError: ``max_sessions`` sessions are open.
        """
        with self._lock:
            if session_id in self._sessions:
                raise SessionExistsError(f"Praxis-1 session {session_id!r} is already open")
            if len(self._sessions) >= self._max_sessions:
                raise SessionTableFullError(
                    f"Praxis-1 keeps at most {self._max_sessions} open sessions; close one first"
                )
            self._sessions[session_id] = episode

    def get(self, *, session_id: str) -> T | None:
        """The episode of an open session, or None."""
        with self._lock:
            return self._sessions.get(session_id)

    def close(self, *, session_id: str) -> T | None:
        """Remove a session and return its episode, or None when it is not open."""
        with self._lock:
            return self._sessions.pop(session_id, None)


__all__ = ["MAX_SESSIONS", "SessionExistsError", "SessionTable", "SessionTableFullError"]
