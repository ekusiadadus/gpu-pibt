"""Incremental, replayable planning state for one PIBT solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _TIMEOUT, Cell, CudaPIBT, _encode_rng, _remaining, _restore_rng


@dataclass(frozen=True)
class PlanningSnapshot:
    """An immutable state value accepted only by its originating session."""

    _owner: object
    positions: tuple[Cell, ...]
    priorities: tuple[float, ...]
    tick: int
    rng: tuple[int, ...]
    exclusive_rejections: int


class PlanningSession:
    """Advance one live configuration while retaining priorities and RNG state."""

    def __init__(
        self,
        grid: np.ndarray,
        starts: list[Cell],
        goals: list[Cell],
        seed: int = 0,
        **solver_options: Any,
    ) -> None:
        self.solver = CudaPIBT(grid, starts, goals, seed, **solver_options)
        self._owner = object()
        self.positions = tuple(starts)
        self.priorities = tuple(
            table.get(start) / grid.size
            for table, start in zip(self.solver.dist_tables, starts, strict=True)
        )
        self.tick = 0

    def _snapshot_unlocked(self) -> PlanningSnapshot:
        return PlanningSnapshot(
            self._owner,
            self.positions,
            self.priorities,
            self.tick,
            tuple(map(int, _encode_rng(self.solver.rng))),
            self.solver.exclusive_rejections,
        )

    def snapshot(self) -> PlanningSnapshot:
        """Capture an in-process value that can be restored for exact replay."""
        with self.solver._state_lock:
            return self._snapshot_unlocked()

    def restore(self, snapshot: PlanningSnapshot) -> None:
        """Restore a snapshot from this session, including RNG and counters."""
        if (
            not isinstance(snapshot, PlanningSnapshot)
            or snapshot._owner is not self._owner
        ):
            raise ValueError("snapshot belongs to another planning session")
        with self.solver._state_lock:
            self.positions = snapshot.positions
            self.priorities = snapshot.priorities
            self.tick = snapshot.tick
            _restore_rng(self.solver.rng, np.array(snapshot.rng, dtype=np.uint64))
            self.solver.exclusive_rejections = snapshot.exclusive_rejections

    def advance(self) -> list[Cell]:
        """Plan and commit one tick, or leave all session state unchanged."""
        lock = self.solver._state_lock
        if not lock.acquire(timeout=_remaining(self.solver._deadline)):
            raise TimeoutError(_TIMEOUT)
        try:
            before = self._snapshot_unlocked()
            try:
                current = self.solver.step(list(self.positions), list(self.priorities))
                priorities = tuple(
                    priority - math.floor(priority) if cell == goal else priority + 1
                    for priority, cell, goal in zip(
                        self.priorities, current, self.solver.goals, strict=True
                    )
                )
                self.positions = tuple(current)
                self.priorities = priorities
                self.tick += 1
                return list(self.positions)
            except BaseException:
                self.positions = before.positions
                self.priorities = before.priorities
                self.tick = before.tick
                _restore_rng(self.solver.rng, np.array(before.rng, dtype=np.uint64))
                self.solver.exclusive_rejections = before.exclusive_rejections
                raise
        finally:
            lock.release()
