"""Real CUDA portfolio parity against independent CPU PIBT trajectories."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pytest
from pypibt import PIBT, get_grid, get_scenario
from test_physical_parity import PhysicalReference
from test_public_parity import ASSETS, next_priorities, validate_transition

from gpu_pibt import CudaPIBT
from gpu_pibt.session import PlanningSession


def _case(partial):
    grid = np.ones((6, 8), dtype=bool)
    grid[1:5, 3] = False
    if partial:
        grid[:, 3] = False
    else:
        grid[3, 3] = True
    grid[2, 5] = False
    starts = [(0, 0), (0, 7), (5, 0), (5, 7), (2, 1), (3, 6)]
    goals = [(5, 7), (5, 0), (0, 7), (0, 0), (3, 6), (2, 1)]
    return grid, starts, goals


def _reference(grid, starts, goals, seed, physical, exclusive, preferred):
    if physical:
        return PhysicalReference(
            grid,
            goals,
            seed,
            exclusive=exclusive,
            preferred=preferred,
            guidance=None,
            score=None,
        )
    return PIBT(grid, starts, goals, seed=seed)


def _tables(reference, physical):
    return reference.distances if physical else reference.dist_tables


def _trace(reference, grid, starts, goals, horizon, physical):
    tables = _tables(reference, physical)
    priorities = [
        table.get(start) / grid.size
        for table, start in zip(tables, starts, strict=True)
    ]
    trace = [starts]
    last_off = [
        -1 if start == goal else 0 for start, goal in zip(starts, goals, strict=True)
    ]
    for tick in range(1, horizon + 1):
        current = reference.step(trace[-1], priorities)
        validate_transition(grid, trace[-1], current)
        trace.append(current)
        for agent, (cell, goal) in enumerate(zip(current, goals, strict=True)):
            if cell != goal:
                last_off[agent] = tick
        if current == goals:
            break
        priorities = next_priorities(priorities, current, goals)
    final = trace[-1]
    rank = (
        sum(cell != goal for cell, goal in zip(final, goals, strict=True)),
        sum(int(table.get(cell)) for table, cell in zip(tables, final, strict=True)),
        sum(0 if last < 0 else min(last + 1, horizon) for last in last_off),
        len(trace) - 1,
    )
    return trace, rank


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("partial", [False, True], ids=["reachable", "partial"])
def test_real_cuda_portfolio_matches_ranked_cpu_trajectories(physical, partial):
    grid, starts, goals = _case(partial)
    exclusive = {(3, 3): -1, (2, 4): 0, (3, 4): 1} if physical else {}
    preferred = [goal if agent % 2 else None for agent, goal in enumerate(goals)]
    cpu = _reference(grid, starts, goals, 37, physical, exclusive, preferred)
    gpu = CudaPIBT(
        grid,
        starts,
        goals,
        37,
        physical=physical,
        exclusive=exclusive,
        preferred=preferred if physical else None,
    )
    priorities = [
        table.get(start) / grid.size
        for table, start in zip(_tables(cpu, physical), starts, strict=True)
    ]
    if partial:
        prior_trace, _ = _trace(cpu, grid, starts, goals, 2, physical)
        assert gpu.run(2) == prior_trace
    else:
        expected = cpu.step(starts, priorities)
        assert gpu.step(starts, priorities) == expected
    assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state
    prior_rejections = gpu.exclusive_rejections
    cpu_prior_rejections = cpu.rejected if physical else 0
    assert prior_rejections == cpu_prior_rejections

    candidates = []
    for index, seed in enumerate((None, *range(1, 8))):
        reference = (
            cpu
            if seed is None
            else _reference(grid, starts, goals, seed, physical, exclusive, preferred)
        )
        before = reference.rejected if physical else 0
        trace, rank = _trace(reference, grid, starts, goals, 12, physical)
        rejected = (reference.rejected - before) if physical else 0
        candidates.append(
            (
                rank + (index,),
                trace,
                deepcopy(reference.rng.bit_generator.state),
                rejected,
            )
        )
    winner = min(candidates, key=lambda candidate: candidate[0])
    actual = gpu.run_best(12, seeds=range(1, 8))
    assert actual == winner[1]
    assert gpu.rng.bit_generator.state == winner[2]
    assert gpu.exclusive_rejections == prior_rejections + winner[3]
    if partial:
        assert len(actual) == 13


@pytest.mark.parametrize("physical", [False, True])
def test_real_cuda_exact_tie_keeps_current_baseline_rng(physical):
    grid = np.ones((2, 2), dtype=bool)
    starts = goals = [(0, 0), (1, 1)]
    baseline = CudaPIBT(grid, starts, goals, 19, physical=physical)
    portfolio = CudaPIBT(grid, starts, goals, 19, physical=physical)
    assert portfolio.run_best(4, seeds=range(1, 8)) == baseline.run(4)
    assert portfolio.rng.bit_generator.state == baseline.rng.bit_generator.state
    assert portfolio.exclusive_rejections == baseline.exclusive_rejections


def test_real_cuda_makespan_selects_different_ranked_trace():
    grid = get_grid(str(ASSETS / "random-32-32-10.map"))
    starts, goals = get_scenario(str(ASSETS / "random-32-32-10-random-1.scen"), 200)
    candidates = []
    for index, seed in enumerate(range(8)):
        reference = PIBT(grid, starts, goals, seed=seed)
        trace, (pending, remaining, arrival_sum, ticks) = _trace(
            reference, grid, starts, goals, 100, False
        )
        candidates.append(
            (
                (pending, remaining, arrival_sum, ticks, index),
                (pending, remaining, ticks, arrival_sum, index),
                trace,
                deepcopy(reference.rng.bit_generator.state),
            )
        )
    sum_winner = min(candidates, key=lambda candidate: candidate[0])
    makespan_winner = min(candidates, key=lambda candidate: candidate[1])
    assert sum_winner is not makespan_winner

    sum_solver = CudaPIBT(grid, starts, goals, seed=0)
    makespan_solver = CudaPIBT(grid, starts, goals, seed=0)
    assert (
        sum_solver.run_best(100, seeds=range(1, 8), objective="sum_of_costs")
        == sum_winner[2]
    )
    assert (
        makespan_solver.run_best(100, seeds=range(1, 8), objective="makespan")
        == makespan_winner[2]
    )
    assert sum_solver.rng.bit_generator.state == sum_winner[3]
    assert makespan_solver.rng.bit_generator.state == makespan_winner[3]


def test_real_cuda_shared_session_concurrent_replay():
    grid = np.ones((3, 4), dtype=bool)
    starts = [(0, 0), (2, 3), (0, 3)]
    goals = [(2, 3), (0, 0), (2, 0)]
    session = PlanningSession(grid, starts, goals, 23)
    before = session.snapshot()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(session.advance)
        second = pool.submit(session.advance)
        first.result()
        second.result()
    concurrent = session.snapshot()
    assert concurrent.tick == before.tick + 2
    session.restore(before)
    session.advance()
    session.advance()
    assert session.snapshot() == concurrent


def test_large_portfolio_score_only_replay_matches_direct_cuda_trace(monkeypatch):
    from gpu_pibt import portfolio

    grid, starts, goals = _case(False)
    direct = CudaPIBT(grid, starts, goals, seed=37, physical=True)
    replay = CudaPIBT(grid, starts, goals, seed=37, physical=True)
    seeds = range(1, 9)
    expected = direct.run_best(15, seeds=seeds)
    monkeypatch.setattr(portfolio, "_TRACE_BUDGET", 0)
    assert replay.run_best(15, seeds=seeds) == expected
    assert replay.rng.bit_generator.state == direct.rng.bit_generator.state
    assert replay.exclusive_rejections == direct.exclusive_rejections
