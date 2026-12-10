"""CUDA implementation of Priority Inheritance with Backtracking."""

from __future__ import annotations

import ctypes
import logging
import math
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, Protocol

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
    lib.pibt_create.argtypes = [integer] * 4 + [pointer] * 5 + [ctypes.c_size_t]
    lib.pibt_create.restype = integer
    lib.pibt_destroy.argtypes = [pointer]
    lib.pibt_destroy.restype = None
    lib.pibt_fast_step.argtypes = [pointer] * 7 + [
        ctypes.c_double,
        pointer,
        ctypes.c_size_t,
    ]
    lib.pibt_fast_step.restype = integer
    return lib


def _call(name: str, *args: object) -> None:
    error = ctypes.create_string_buffer(512)
    status = getattr(_library(), name)(*args, error, len(error))
    if status == 1:
        raise TimeoutError(_TIMEOUT)
    if status:
        raise RuntimeError(f"CUDA PIBT {name}: {error.value.decode(errors='replace')}")


def _binary64_priority(value: float) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, np.floating):
        return value.dtype.itemsize <= 8 and math.isfinite(value)
    return isinstance(value, (int, np.integer)) and abs(int(value)) <= 2**53


def _remaining(deadline: float | None) -> float:
    if deadline is None:
        return -1.0
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(_TIMEOUT)
    return remaining


def _serialized(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def call(self: CudaPIBT, *args: Any, **kwargs: Any) -> Any:
        if not self._state_lock.acquire(timeout=_remaining(self._deadline)):
            raise TimeoutError(_TIMEOUT)
        try:
            return method(self, *args, **kwargs)
        finally:
            self._state_lock.release()

    return call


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

    # Bound the transient working set, and check timed solves between batches.
    batch_size = (
        32
        if deadline is not None
        else max(1, min(256, (16 << 20) // (17 * height * width)))
    )
    for offset in range(0, len(pending), batch_size):
        _remaining(deadline)
        batch = pending[offset : offset + batch_size]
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
        self._exclusive = owners = exclusive or {}
        self._owns_tables = dist_tables is None
        self._owners = np.full(grid.shape, self.N, dtype=np.int32)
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
        self._state_lock = threading.RLock()
        self._fast_handle = ctypes.c_void_p()
        self._fast_finalizer: weakref.finalize | None = None
        self._grid_snapshot = np.ascontiguousarray(grid, dtype=np.uint8).copy()
        self._fast_values: tuple[np.ndarray, ...] = ()
        self._fast_origins = np.empty(self.N, dtype=np.int32)
        self._fast_priorities = np.empty(self.N, dtype=np.float64)
        self._fast_preferred = np.empty(self.N, dtype=np.int32)
        self._fast_random = np.empty(6, dtype=np.uint64)
        self._fast_output = np.empty(self.N, dtype=np.int32)

    def _close_fast_handle(self) -> None:
        if self._fast_finalizer is not None:
            self._fast_finalizer()
            self._fast_finalizer = None
        self._fast_handle = ctypes.c_void_p()

    def _step_fast(self, positions: list[Cell], priorities: list[float]) -> list[Cell]:
        started = time.perf_counter()
        height, width = self.grid.shape
        tables = self.dist_tables
        grid = self._grid_snapshot
        values = tuple(table._values for table in tables)
        assert all(value is not None for value in values)
        if self._fast_finalizer is not None and any(
            old is not new for old, new in zip(self._fast_values, values, strict=True)
        ):
            self._close_fast_handle()
        if self._fast_finalizer is None:
            distances = np.ascontiguousarray(np.stack(values), dtype=np.float64)
            handle = ctypes.c_void_p()
            _call(
                "pibt_create",
                height,
                width,
                self.N,
                int(self._physical),
                grid.ctypes.data,
                self._owners.ctypes.data,
                distances.ctypes.data,
                ctypes.byref(handle),
            )
            self._fast_handle = handle
            self._fast_finalizer = weakref.finalize(
                self, _library().pibt_destroy, handle
            )
            self._fast_values = values
        for agent, origin in enumerate(positions):
            if not _inside(origin, self.grid.shape):
                raise IndexError(
                    f"PIBT start {origin} is outside grid {self.grid.shape}"
                )
            self._fast_origins[agent] = origin[0] * width + origin[1]
            keep = None if self._preferred is None else self._preferred[agent]
            self._fast_preferred[agent] = (
                keep[0] * width + keep[1]
                if keep is not None and _inside(keep, self.grid.shape)
                else -1
            )
            self._fast_priorities[agent] = priorities[agent]
        self._fast_random[:] = _encode_rng(self.rng)
        rejected = ctypes.c_int()
        prepared = time.perf_counter()
        _call(
            "pibt_fast_step",
            self._fast_handle,
            self._fast_origins.ctypes.data,
            self._fast_priorities.ctypes.data,
            self._fast_preferred.ctypes.data,
            self._fast_random.ctypes.data,
            self._fast_output.ctypes.data,
            ctypes.byref(rejected),
            _remaining(self._deadline),
        )
        _remaining(self._deadline)
        _restore_rng(self.rng, self._fast_random)
        self.exclusive_rejections += rejected.value
        logger.debug(
            "pibt_cuda_fast_step agents=%d physical=%s rejected=%d "
            "prepare_ms=%.3f cuda_ms=%.3f",
            self.N,
            self._physical,
            rejected.value,
            (prepared - started) * 1000,
            (time.perf_counter() - prepared) * 1000,
        )
        return [divmod(int(cell), width) for cell in self._fast_output]

    def _refresh_grid(self) -> None:
        grid = np.ascontiguousarray(self.grid, dtype=np.uint8)
        if np.array_equal(grid, self._grid_snapshot):
            return
        self._close_fast_handle()
        self._grid_snapshot = grid.copy()
        for agent, table in enumerate(self._tables):
            if table.grid is self.grid:
                table._values = None
            elif self._owns_tables:
                table.grid[...] = self.grid
                for cell, owner in self._exclusive.items():
                    if (
                        owner != agent
                        and cell != table.goal
                        and _inside(cell, self.grid.shape)
                    ):
                        table.grid[cell] = False
                table._values = None
        self._distances_ready = False

    @property
    @_serialized
    def dist_tables(self) -> list[CudaDistance]:
        self._refresh_grid()
        if not self._distances_ready:
            _build_distances(self._tables, self._deadline)
            self._distances_ready = True
        return self._tables

    @_serialized
    def step(self, positions: list[Cell], priorities: list[float]) -> list[Cell]:
        _remaining(self._deadline)
        if len(positions) != self.N or len(priorities) != self.N:
            raise ValueError("PIBT requires a position and priority for every agent")
        if not self.N:
            return []
        if (
            self._score is None
            and self._guidance is None
            and all(_binary64_priority(priority) for priority in priorities)
        ):
            return self._step_fast(positions, priorities)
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

    @_serialized
    def run(self, max_timestep: int = 1000) -> list[list[Cell]]:
        """Return configurations through goal arrival or the step limit."""
        if (
            0 < max_timestep <= 2**31 - 1
            and self.N
            and self._score is None
            and self._guidance is None
            and self._deadline is None
        ):
            from .portfolio import solve_portfolio

            return solve_portfolio(self, max_timestep, seeds=())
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

    @_serialized
    def run_best(
        self,
        max_timestep: int = 1000,
        *,
        seeds: Sequence[int],
        objective: str = "sum_of_costs",
    ) -> list[list[Cell]]:
        """Select the best valid trace from the baseline and requested seeds."""
        if (
            self._score is not None
            or self._guidance is not None
            or self._deadline is not None
        ):
            raise ValueError(
                "run_best requires distance scores without guidance or deadline"
            )
        from .portfolio import solve_portfolio

        return solve_portfolio(self, max_timestep, seeds=seeds, objective=objective)


def warm_up() -> None:
    """Initialize the CUDA context and exercise the standard planning paths."""
    global _warmed_up
    with _WARMUP_LOCK:
        if _warmed_up:
            return
        started = time.perf_counter()
        cell = [(0, 0)]
        solver = CudaPIBT(np.ones((1, 1), dtype=bool), cell, cell)
        solver.step(cell, [0.0])
        solver.run(1)
        _warmed_up = True
        logger.debug(
            "pibt_cuda_warmup elapsed_ms=%.3f", (time.perf_counter() - started) * 1000
        )
