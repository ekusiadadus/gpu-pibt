"""Differential tests using the pinned upstream solver as the CPU oracle."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from pypibt import PIBT, get_grid, get_scenario
from pypibt.dist_table import DistTable

from gpu_pibt import CudaDistance, CudaPIBT

ASSETS = Path(__file__).resolve().parents[1] / ".reference/pypibt/assets"


def validate_transition(grid, previous, current):
    assert len(current) == len(previous)
    assert len(set(current)) == len(current)
    edges = set(zip(previous, current, strict=True))
    for source, target in edges:
        assert grid[target]
        assert sum(abs(a - b) for a, b in zip(source, target, strict=True)) <= 1
        assert source == target or (target, source) not in edges


@pytest.mark.parametrize("shape", [(1, 1), (1, 33), (33, 1), (7, 11), (12, 13)])
@pytest.mark.parametrize("density", [0.0, 0.25, 0.55])
def test_distance_fields(shape, density):
    rng = np.random.default_rng(187)
    grid = rng.random(shape) >= density
    goals = [(0, 0), (shape[0] - 1, shape[1] - 1), (shape[0] // 2, shape[1] // 2)]
    # Include explicitly blocked and unreachable targets, and strided inputs.
    grid[0, 0] = False
    for goal in goals:
        cpu = DistTable(grid.T, goal[::-1])
        gpu = CudaDistance(grid.T, goal[::-1])
        for cell in [*np.ndindex(grid.T.shape), (-1, 0), grid.T.shape]:
            assert gpu.get(cell) == cpu.get(cell), (goal, cell)


@pytest.mark.parametrize("seed", [0, 1, 3, 17, 101, 97 + 2**105])
@pytest.mark.parametrize(
    ("shape", "agents", "blocked", "duplicate_goals"),
    [
        ((1, 9), 6, 0.0, True),
        ((9, 1), 5, 0.0, False),
        ((3, 3), 9, 0.0, False),
        ((7, 11), 16, 0.28, False),
        ((12, 13), 100, 0.15, True),
    ],
)
def test_seeded_steps(shape, agents, blocked, duplicate_goals, seed):
    rng = np.random.default_rng(seed)
    grid = rng.random(shape) >= blocked
    cells = [tuple(map(int, cell)) for cell in np.argwhere(grid)]
    starts = [cells[i] for i in rng.choice(len(cells), agents, replace=False)]
    goals = [cells[i] for i in rng.choice(len(cells), agents, replace=duplicate_goals)]
    cpu = PIBT(grid, starts, goals, seed=seed)
    gpu = CudaPIBT(grid, starts, goals, seed=seed)
    position = starts
    cpu_priorities = [
        table.get(start) / grid.size
        for table, start in zip(cpu.dist_tables, starts, strict=True)
    ]
    gpu_priorities = [
        table.get(start) / grid.size
        for table, start in zip(gpu.dist_tables, starts, strict=True)
    ]
    for tick in range(30):
        if tick % 5 == 0:
            # Exercise exact ties, negative priorities, and stable agent order.
            cpu_priorities = gpu_priorities = [float(i % 3 - 1) for i in range(agents)]
        assert cpu_priorities == gpu_priorities
        expected = cpu.step(position, cpu_priorities)
        actual = gpu.step(position, gpu_priorities)
        assert actual == expected, (seed, tick, position)
        validate_transition(grid, position, actual)
        assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state
        cpu_priorities = next_priorities(cpu_priorities, expected, goals)
        gpu_priorities = next_priorities(gpu_priorities, actual, goals)
        position = expected


def next_priorities(priorities, current, goals):
    return [
        priority - np.floor(priority) if cell == goal else priority + 1
        for priority, cell, goal in zip(priorities, current, goals, strict=True)
    ]


@pytest.mark.parametrize(("agents", "seed"), [(8, 1), (32, 0), (100, 11), (200, 0)])
def test_published_benchmark_trajectories(agents, seed):
    grid = get_grid(str(ASSETS / "random-32-32-10.map"))
    starts, goals = get_scenario(str(ASSETS / "random-32-32-10-random-1.scen"), agents)
    assert len(set(starts)) == len(set(goals)) == agents
    cpu = PIBT(grid, starts, goals, seed=seed)
    gpu = CudaPIBT(grid, starts, goals, seed=seed)
    expected = cpu.run(max_timestep=500)
    actual = gpu.run(max_timestep=500)
    assert actual == expected
    assert actual[-1] == goals
    assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state
    for previous, current in zip(actual, actual[1:], strict=False):
        validate_transition(grid, previous, current)


@pytest.mark.parametrize("max_timestep", [0, 1, 20])
@pytest.mark.parametrize(
    ("grid", "starts", "goals"),
    [
        ([[1]], [], []),
        ([[1]], [(0, 0)], [(0, 0)]),
        ([[1, 0, 1]], [(0, 0)], [(0, 2)]),
        ([[1, 1, 1]], [(0, 0), (0, 2)], [(0, 1), (0, 1)]),
    ],
    ids=["empty-fleet", "arrived", "disconnected", "duplicate-goal"],
)
def test_run_termination_contract(grid, starts, goals, max_timestep):
    grid = np.array(grid, dtype=bool)
    cpu = PIBT(grid, starts, goals)
    gpu = CudaPIBT(grid, starts, goals)
    expected = cpu.run(max_timestep)
    assert gpu.run(max_timestep) == expected
    assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state
    if starts and goals != starts:
        assert len(expected) == max_timestep + 1


def test_independent_solvers_on_multiple_threads():
    grid = np.ones((5, 5), dtype=bool)
    starts = [(0, 0), (4, 4), (0, 4), (4, 0)]
    goals = starts[::-1]
    seeds = list(range(8))

    def run(solver, seed):
        instance = solver(grid, starts, goals, seed)
        result = instance.run(20)
        return result, instance.rng.bit_generator.state

    expected = [run(PIBT, seed) for seed in seeds]
    with ThreadPoolExecutor(max_workers=4) as executor:
        actual = list(executor.map(lambda seed: run(CudaPIBT, seed), seeds))
    assert actual == expected


def test_exact_ordering_for_large_integer_priorities():
    grid = np.ones((1, 3), dtype=bool)
    starts = [(0, 0), (0, 2)]
    goals = [(0, 1), (0, 1)]
    priorities = [2**53, 2**53 + 1]
    gpu = CudaPIBT(grid, starts, goals)
    cpu = PIBT(grid, starts, goals)
    assert gpu.step(starts, priorities) == cpu.step(starts, priorities)
    assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state


def test_run_large_budget_stops_on_arrival():
    grid = np.ones((1, 3), dtype=bool)
    starts, goals = [(0, 0)], [(0, 2)]
    assert CudaPIBT(grid, starts, goals).run(1 << 40) == PIBT(grid, starts, goals).run(
        1 << 40
    )
