"""Shared pytest fixtures.

The test suite never spins up the FastAPI server or makes HTTP calls
unless a test explicitly opts in via the ``http_client`` fixture.
Pure-logic tests run against the in-process state and verifiers — fast
and reliable.
"""

from __future__ import annotations

import copy

import pytest

from server.state import GymState
from server.tasks import TASKS, make_task


@pytest.fixture
def task_id_list() -> list[str]:
    return list(TASKS.keys())


@pytest.fixture
def fresh_state():
    """Factory: ``state = fresh_state(task_id, seed)``."""
    def _make(task_id: str, seed: int = 0) -> GymState:
        return make_task(task_id, seed)
    return _make


@pytest.fixture
def initial_and_state(fresh_state):
    """Factory returning (initial_snapshot, mutable_state)."""
    def _make(task_id: str, seed: int = 0):
        s = fresh_state(task_id, seed)
        initial = copy.deepcopy(s)
        return initial, s
    return _make
