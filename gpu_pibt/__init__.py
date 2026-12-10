"""CUDA implementation of Priority Inheritance with Backtracking."""

from __future__ import annotations

import ctypes
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

Cell = tuple[int, int]
Score = Callable[[int, Cell], float]
_STEPS = ((0, -1), (0, 1), (-1, 0), (1, 0))
_CANDIDATE = np.dtype(
    [("cell", "i4"), ("nonpreferred", "i4"), ("cost", "f8")], align=True
)
_MASK64 = (1 << 64) - 1
_TIMEOUT = "pibt_cooperative_deadline_exceeded"
_WARMUP_LOCK = threading.Lock()
_warmed_up = False


class Guidance(Protocol):
    weights: Mapping[tuple[Cell, Cell], float]
    scale: float

    def step_extra(self, src: Cell, dst: Cell) -> float: ...


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    path = Path(__file__).with_name("libgpu_pibt.so")
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(
            f"cannot load CUDA PIBT library {path}; run make in gpu-pibt"
        ) from exc

    integer, pointer = ctypes.c_int, ctypes.c_void_p
    lib.pibt_distances.argtypes = [integer] * 3 + [pointer] * 5 + [ctypes.c_size_t]
    lib.pibt_distances.restype = integer
    lib.pibt_step.argtypes = (
        [integer] * 3 + [pointer] * 7 + [ctypes.c_double, pointer, ctypes.c_size_t]
    )
    lib.pibt_step.restype = integer
    return lib


def _call(name: str, *args: object) -> None:
    error = ctypes.create_string_buffer(512)
    status = getattr(_library(), name)(*args, error, len(error))
    if status == 1:
        raise TimeoutError(_TIMEOUT)
    if status:
        raise RuntimeError(f"CUDA PIBT {name}: {error.value.decode(errors='replace')}")


def _remaining(deadline: float | None) -> float:
    if deadline is None:
        return -1.0
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(_TIMEOUT)
    return remaining


def _inside(cell: Cell, shape: tuple[int, int]) -> bool:
    return 0 <= cell[0] < shape[0] and 0 <= cell[1] < shape[1]


def _candidate_cells(grid: np.ndarray, origin: Cell) -> Iterator[Cell]:
    yield origin
    if grid[origin]:
        for dy, dx in _STEPS:
            cell = (origin[0] + dy, origin[1] + dx)
            if _inside(cell, grid.shape) and grid[cell]:
                yield cell


class CudaDistance:
    """Cached, dense distance table with DistTable.get semantics."""

    def __init__(self, grid: np.ndarray, goal: Cell, guidance: Guidance | None = None):
        if not _inside(goal, grid.shape):
            raise IndexError(f"PIBT goal {goal} is outside grid {grid.shape}")
        self.grid = grid
        self.goal = goal
        self.guidance = guidance
        self._values: np.ndarray | None = None

    def get(self, cell: Cell) -> float:
        if not _inside(cell, self.grid.shape) or not self.grid[cell]:
            return float(self.grid.size)
        if self._values is None:
            _build_distances([self], None)
        assert self._values is not None
        return float(self._values[cell])


def _build_distances(tables: Sequence[CudaDistance], deadline: float | None) -> None:
    pending = list(dict.fromkeys(table for table in tables if table._values is None))
    if not pending:
        return
    started = time.perf_counter()
    height, width = pending[0].grid.shape
    guidance = pending[0].guidance
    weights = None
    if guidance is not None:
        weights = np.ones((height, width, 4), dtype=np.float64)
        for (src, dst), weight in guidance.weights.items():
            delta = (dst[0] - src[0], dst[1] - src[1])
            if _inside(src, (height, width)) and delta in _STEPS:
                weights[*src, _STEPS.index(delta)] = weight

    for offset in range(0, len(pending), 32):
        _remaining(deadline)
        batch = pending[offset : offset + 32]
        grids = np.asarray([table.grid for table in batch], dtype=np.uint8, order="C")
        goals = np.array(
            [table.goal[0] * width + table.goal[1] for table in batch], dtype=np.int32
        )
        output = np.empty(grids.shape, dtype=np.float64)
        _call(
            "pibt_distances",
            height,
            width,
            len(batch),
            grids.ctypes.data,
            goals.ctypes.data,
            None if weights is None else weights.ctypes.data,
            output.ctypes.data,
        )
        _remaining(deadline)
        unreachable = ~np.isfinite(output)
        if guidance is not None:
            output /= guidance.scale
        output[unreachable] = height * width
        for table, row in zip(batch, output, strict=True):
            table._values = row
    logger.debug(
        "pibt_cuda_distances tables=%d grid=%dx%d weighted=%s elapsed_ms=%.3f",
        len(pending),
        height,
        width,
        guidance is not None,
        (time.perf_counter() - started) * 1000,
    )


def _encode_rng(rng: np.random.Generator) -> np.ndarray:
    state = rng.bit_generator.state
    number = state["state"]["state"]
    increment = state["state"]["inc"]
    return np.array(
        [
            number & _MASK64,
            number >> 64,
            increment & _MASK64,
            increment >> 64,
            state["has_uint32"],
            state["uinteger"],
        ],
        dtype=np.uint64,
    )


def _restore_rng(rng: np.random.Generator, encoded: np.ndarray) -> None:
    lo, hi, inc_lo, inc_hi, buffered, upper = map(int, encoded)
    rng.bit_generator.state = {
        "bit_generator": "PCG64",
        "state": {"state": (hi << 64) | lo, "inc": (inc_hi << 64) | inc_lo},
        "has_uint32": buffered,
        "uinteger": upper,
    }


class CudaPIBT:
    """Stateful PIBT planner for a four-connected passability grid."""

    def __init__(
        self,
        grid: np.ndarray,
        starts: list[Cell],
        goals: list[Cell],
        seed: int = 0,
        *,
        physical: bool = False,
        preferred: Sequence[Cell | None] | None = None,
        dist_tables: list[CudaDistance] | None = None,
        distance_cache_hits: int = 0,
        deadline: float | None = None,
        score: Score | None = None,
        exclusive: Mapping[Cell, int] | None = None,
        guidance: Guidance | None = None,
    ) -> None:
        if grid.ndim != 2 or not 0 < grid.size < np.iinfo(np.int32).max:
            raise ValueError(
                "CUDA PIBT requires a nonempty 2D grid with int32 cell indices"
            )
        if len(starts) != len(goals):
            raise ValueError("PIBT requires a goal for every agent")
        self.grid = grid
        self.starts = starts
        self.goals = goals
        self.N = len(starts)
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.distance_cache_hits = distance_cache_hits
        self.distance_cache_misses = self.N - distance_cache_hits
        self.exclusive_rejections = 0
        self._physical = physical
        self._deadline = deadline
        self._score = score
        self._preferred = preferred
        self._guidance = guidance
        self._owners = np.full(grid.shape, self.N, dtype=np.int32)
        owners = exclusive or {}
        for cell, owner in owners.items():
            if _inside(cell, grid.shape):
                self._owners[cell] = owner if 0 <= owner < self.N else -1
        if dist_tables is None:
            self._tables = []
            for agent, goal in enumerate(goals):
                denied = (
                    cell
                    for cell, owner in owners.items()
                    if owner != agent and cell != goal and _inside(cell, grid.shape)
                )
                restricted = grid.copy() if physical and owners else grid
                if physical:
                    for cell in denied:
                        restricted[cell] = False
                self._tables.append(CudaDistance(restricted, goal, guidance))
        else:
            if len(dist_tables) != self.N:
                raise ValueError("PIBT requires a distance table for every agent")
            for table, goal in zip(dist_tables, goals, strict=True):
                if table.grid.shape != grid.shape or table.goal != goal:
                    raise ValueError(
                        "Distance table must match the grid shape and goal"
                    )
                if table.guidance is not guidance and table.guidance != guidance:
                    raise ValueError("Distance table must match the solver guidance")
            self._tables = dist_tables
        self._distances_ready = False

    @property
    def dist_tables(self) -> list[CudaDistance]:
        if not self._distances_ready:
            _build_distances(self._tables, self._deadline)
            self._distances_ready = True
        return self._tables

    def step(self, positions: list[Cell], priorities: list[float]) -> list[Cell]:
        _remaining(self._deadline)
        if len(positions) != self.N or len(priorities) != self.N:
            raise ValueError("PIBT requires a position and priority for every agent")
        if not self.N:
            return []
        started = time.perf_counter()
        width = self.grid.shape[1]
        origins = np.empty(self.N, dtype=np.int32)
        choices = np.zeros((self.N, 5), dtype=_CANDIDATE)
        choices["cell"].fill(-1)
        tables = self.dist_tables if self._score is None else self._tables
        for agent, origin in enumerate(positions):
            if not _inside(origin, self.grid.shape):
                raise IndexError(
                    f"PIBT start {origin} is outside grid {self.grid.shape}"
                )
            origins[agent] = origin[0] * width + origin[1]
            keep = None if self._preferred is None else self._preferred[agent]
            for index, cell in enumerate(_candidate_cells(self.grid, origin)):
                if self._score is not None:
                    cost = self._score(agent, cell)
                else:
                    cost = tables[agent].get(cell)
                    if self._guidance is not None:
                        cost += self._guidance.step_extra(origin, cell)
                if math.isnan(cost):
                    raise ValueError(
                        "PIBT candidate scores must be ordered real values"
                    )
                choices[agent, index] = (cell[0] * width + cell[1], cell != keep, cost)
        order = np.array(
            sorted(range(self.N), key=priorities.__getitem__, reverse=True),
            dtype=np.int32,
        )
        random = _encode_rng(self.rng)
        output = np.empty(self.N, dtype=np.int32)
        rejected = ctypes.c_int()
        prepared = time.perf_counter()
        _call(
            "pibt_step",
            self.grid.size,
            self.N,
            int(self._physical),
            origins.ctypes.data,
            order.ctypes.data,
            self._owners.ctypes.data,
            choices.ctypes.data,
            random.ctypes.data,
            output.ctypes.data,
            ctypes.byref(rejected),
            _remaining(self._deadline),
        )
        _remaining(self._deadline)
        _restore_rng(self.rng, random)
        self.exclusive_rejections += rejected.value
        logger.debug(
            "pibt_cuda_step agents=%d physical=%s rejected=%d prepare_ms=%.3f cuda_ms=%.3f",
            self.N,
            self._physical,
            rejected.value,
            (prepared - started) * 1000,
            (time.perf_counter() - prepared) * 1000,
        )
        return [divmod(int(cell), width) for cell in output]

    def run(self, max_timestep: int = 1000) -> list[list[Cell]]:
        """Return configurations through goal arrival or the step limit."""
        priorities = [
            table.get(start) / self.grid.size
            for table, start in zip(self.dist_tables, self.starts, strict=True)
        ]
        trace = [self.starts]
        for _ in range(max_timestep):
            current = self.step(trace[-1], priorities)
            trace.append(current)
            if current == self.goals:
                break
            for agent, cell in enumerate(current):
                priority = priorities[agent]
                priorities[agent] = (
                    priority - math.floor(priority)
                    if cell == self.goals[agent]
                    else priority + 1
                )
        return trace


def warm_up() -> None:
    """Initialize the CUDA context and launch each kernel before planning."""
    global _warmed_up
    with _WARMUP_LOCK:
        if _warmed_up:
            return
        started = time.perf_counter()
        cell = [(0, 0)]
        solver = CudaPIBT(np.ones((1, 1), dtype=bool), cell, cell)
        solver.step(cell, [0.0])
        _warmed_up = True
        logger.debug(
            "pibt_cuda_warmup elapsed_ms=%.3f", (time.perf_counter() - started) * 1000
        )
