"""Advance independent seeded trajectories on the device and select a joint path."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from operator import index

import numpy as np

from . import CudaPIBT, _encode_rng, _inside, _library, _restore_rng


_TRACE_BUDGET = 16 << 20


@lru_cache(maxsize=1)
def _rollout():
    function = _library().pibt_rollout
    function.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 10 + [ctypes.c_size_t]
    function.restype = ctypes.c_int
    return function


def solve_portfolio(
    solver: CudaPIBT, max_timestep: int, seeds, objective: str = "sum_of_costs"
) -> list:
    """The caller owns the solver lock until the winning state is committed."""
    if objective not in ("sum_of_costs", "makespan"):
        raise ValueError("objective must be sum_of_costs or makespan")
    horizon = index(max_timestep)
    if horizon <= 0:
        return [solver.starts]
    if not solver.N:
        return [solver.starts, []]
    if horizon > np.iinfo(np.int32).max:
        raise ValueError("CUDA rollout horizon exceeds int32")

    height, width = solver.grid.shape
    grid = np.ascontiguousarray(solver.grid, dtype=np.uint8)
    tables = solver.dist_tables
    distances = np.stack([table._values for table in tables])
    starts = np.empty(solver.N, dtype=np.int32)
    goals = np.empty_like(starts)
    preferred = np.full(solver.N, -1, dtype=np.int32)
    for i, (start, goal) in enumerate(zip(solver.starts, solver.goals, strict=True)):
        if not _inside(start, grid.shape) or not _inside(goal, grid.shape):
            raise IndexError("PIBT start or goal is outside the grid")
        starts[i] = start[0] * width + start[1]
        goals[i] = goal[0] * width + goal[1]
        keep = None if solver._preferred is None else solver._preferred[i]
        if keep is not None and _inside(keep, grid.shape):
            preferred[i] = keep[0] * width + keep[1]
    initial = [_encode_rng(solver.rng)]
    for seed in seeds:
        initial.append(_encode_rng(np.random.Generator(np.random.PCG64(seed))))
    initial = np.stack(initial)

    def execute(states, limit, trace=None):
        metrics = np.empty((len(states), 5), dtype=np.int64)
        error = ctypes.create_string_buffer(512)
        status = _rollout()(
            height,
            width,
            solver.N,
            int(solver._physical),
            len(states),
            limit,
            grid.ctypes.data,
            solver._owners.ctypes.data,
            distances.ctypes.data,
            starts.ctypes.data,
            goals.ctypes.data,
            preferred.ctypes.data,
            states.ctypes.data,
            None if trace is None else trace.ctypes.data,
            metrics.ctypes.data,
            error,
            len(error),
        )
        if status:
            raise RuntimeError(
                f"CUDA PIBT rollout: {error.value.decode(errors='replace')}"
            )
        return metrics

    def rank(metrics, i):
        ticks, _, pending, remaining, arrival_sum = metrics[i]
        quality = (
            (arrival_sum, ticks)
            if objective == "sum_of_costs"
            else (ticks, arrival_sum)
        )
        return (pending, remaining, *quality, i)

    count = len(initial)
    workspace_bytes = 8 * grid.size + 160 * solver.N
    if count * horizon * solver.N * 4 <= _TRACE_BUDGET and (
        count == 1 or count * workspace_bytes <= 32 << 20
    ):
        traces = np.empty((count, horizon, solver.N), dtype=np.int32)
        states = initial
        metrics = execute(states, horizon, traces)
        winner = min(range(count), key=lambda i: rank(metrics, i))
        flat_trace = traces[winner]
        ticks, rejected = metrics[winner, :2]
        final_state = states[winner]
    else:
        # Bound per-seed search workspace on large portfolios. Within an
        # exact tie the first seed (including the current state) always wins.
        batch_size = max(1, min(256, (32 << 20) // workspace_bytes))
        batches = [
            execute(initial[i : i + batch_size].copy(), horizon)
            for i in range(0, count, batch_size)
        ]
        metrics = np.concatenate(batches)
        winner = min(range(count), key=lambda i: rank(metrics, i))
        horizon = int(metrics[winner, 0])
        states = initial[winner : winner + 1].copy()
        flat_trace = np.empty((horizon, solver.N), dtype=np.int32)
        ticks, rejected = execute(states, horizon, flat_trace)[0, :2]
        final_state = states[0]
    result = [solver.starts]
    for row in flat_trace[:ticks].tolist():
        result.append([divmod(cell, width) for cell in row])
    _restore_rng(solver.rng, final_state)
    solver.exclusive_rejections += int(rejected)
    return result
