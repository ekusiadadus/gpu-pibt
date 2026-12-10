"""Bounded trajectory parity checks against the pinned public PIBT package."""

from itertools import permutations

import numpy as np
import pytest
from pypibt import PIBT

from gpu_pibt import CudaPIBT


def _assert_same_step(
    grid: np.ndarray,
    starts: list[tuple[int, int]],
    goals: list[tuple[int, int]],
    priorities: list[float],
    seed: int,
) -> None:
    cpu = PIBT(grid, starts, goals, seed=seed)
    gpu = CudaPIBT(grid, starts, goals, seed=seed)
    expected = cpu.step(starts, priorities)
    actual = gpu.step(starts, priorities)
    assert actual == expected, (grid.shape, starts, goals, priorities, seed)
    assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state, (
        grid.shape,
        starts,
        goals,
        priorities,
        seed,
    )


@pytest.mark.parametrize("shape", [(2, 2), (1, 3)])
def test_every_two_agent_assignment_on_small_grids(shape: tuple[int, int]) -> None:
    """Cover all distinct joint starts and goals: 144 + 36 GPU steps."""
    grid = np.ones(shape, dtype=bool)
    cells = list(np.ndindex(shape))
    assignments = list(permutations(cells, 2))
    for start_pair in assignments:
        for goal_pair in assignments:
            starts = list(start_pair)
            goals = list(goal_pair)
            # Alternate priority order across the exhaustive joint assignments.
            priorities = [float(starts[0] > goals[0]), float(starts[1] > goals[1])]
            _assert_same_step(grid, starts, goals, priorities, seed=17)


@pytest.mark.parametrize(
    ("rows", "starts", "goals", "seed"),
    [
        (
            ("..", ".."),
            [(0, 0), (0, 1), (1, 1), (1, 0)],
            [(0, 1), (1, 1), (1, 0), (0, 0)],
            42,
        ),
        (
            ("...", "...", "..."),
            [(0, 0), (0, 2), (2, 1)],
            [(2, 2), (2, 0), (0, 1)],
            7,
        ),
        (
            ("...", ".#.", "..."),
            [(0, 0), (2, 2)],
            [(2, 2), (0, 0)],
            19,
        ),
        (
            ("..", "..", ".."),
            [(0, 0), (1, 0), (2, 0)],
            [(0, 1), (1, 1), (2, 1)],
            3,
        ),
    ],
    ids=["full-square-rotation", "open-crossing", "obstacle-detour", "dense-shift"],
)
def test_reachable_whole_trajectories(
    rows: tuple[str, ...],
    starts: list[tuple[int, int]],
    goals: list[tuple[int, int]],
    seed: int,
) -> None:
    """Compare every configuration, termination, and final PCG64 state."""
    grid = np.array([[cell == "." for cell in row] for row in rows], dtype=bool)
    cpu = PIBT(grid, starts, goals, seed=seed)
    gpu = CudaPIBT(grid, starts, goals, seed=seed)
    expected = cpu.run(max_timestep=40)
    actual = gpu.run(max_timestep=40)
    assert expected[-1] == goals, (rows, starts, goals, expected)
    assert actual == expected
    assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state
