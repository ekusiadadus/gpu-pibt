"""Differential check against an external CPU planner factory.

Usage::

    python benchmarks/compare_reference.py reference_module:create_solver

The factory must accept ``grid, starts, goals, seed=, preferred=, score=,
exclusive=`` and return a planner with ``step(positions, priorities)``, a NumPy
``rng`` generator, and ``exclusive_rejections``. Set PYTHONPATH so the module is
importable.
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_pibt import CudaPIBT

Cell = tuple[int, int]


def _load_factory(spec: str) -> Callable[..., Any]:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("factory must be MODULE:FACTORY")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"{spec} is not callable")
    return factory


def _rejections(planner: Any) -> int:
    if not hasattr(planner, "exclusive_rejections"):
        raise TypeError("CPU planner must expose exclusive_rejections")
    return int(planner.exclusive_rejections)


def _scenario(
    seed: int, phase: str
) -> tuple[
    np.ndarray,
    list[Cell],
    list[Cell],
    list[Cell | None] | None,
    dict[Cell, int],
    Callable[[int, Cell], float] | None,
]:
    rng = np.random.default_rng(seed)
    height, width = 5 + seed % 4, 6 + seed % 5
    density = (0.0, 0.15, 0.35)[(seed // 3) % 3]
    grid = rng.random((height, width)) >= density
    cells = [tuple(map(int, cell)) for cell in np.argwhere(grid)]
    agents = min(len(cells), 2 + seed % 8)
    if agents < 2:
        grid[0, :2] = True
        cells = [tuple(map(int, cell)) for cell in np.argwhere(grid)]
        agents = 2
    starts = [cells[int(i)] for i in rng.choice(len(cells), agents, replace=False)]
    goals = [cells[int(i)] for i in rng.choice(len(cells), agents, replace=True)]
    preferred = None
    exclusive: dict[Cell, int] = {}
    score = None
    if phase != "standard":
        preferred = [goal if agent % 2 else None for agent, goal in enumerate(goals)]
        for index, cell in enumerate(cells[::5]):
            exclusive[cell] = index % (agents + 1) - 1
    if phase == "score":
        # Integer ties exercise shuffled stable ordering without float noise.
        def score(agent, cell):
            return float((agent + cell[0] + 2 * cell[1]) % 4)

    return grid, starts, goals, preferred, exclusive, score


def compare(
    factory: Callable[..., Any], *, scenarios: int, steps: int, seed: int
) -> None:
    phases = ("standard", "ownership", "score")
    for case in range(scenarios):
        scenario_seed = seed + case
        phase = phases[case % len(phases)]
        grid, starts, goals, preferred, exclusive, score = _scenario(
            scenario_seed, phase
        )
        options = {"preferred": preferred, "score": score, "exclusive": exclusive}
        try:
            cpu = factory(grid, starts, goals, seed=scenario_seed, **options)
            if isinstance(cpu, CudaPIBT):
                raise TypeError("CPU factory returned CudaPIBT; select its CPU backend")
            gpu = CudaPIBT(
                grid, starts, goals, seed=scenario_seed, physical=True, **options
            )
        except Exception as exc:
            raise RuntimeError(
                f"seed={scenario_seed} phase={phase} construction: {exc}"
            ) from exc
        positions = starts
        priorities = [float(agent % 3 - 1) for agent in range(len(starts))]
        for tick in range(steps):
            if tick % 5 == 0:
                priorities = [
                    float((agent + tick // 5) % 3 - 1) for agent in range(len(starts))
                ]
            context = f"seed={scenario_seed} phase={phase} tick={tick}"
            try:
                expected = cpu.step(positions, priorities)
                actual = gpu.step(positions, priorities)
                if actual != expected:
                    raise AssertionError(
                        f"joint move differs: cpu={expected!r} gpu={actual!r} "
                        f"positions={positions!r} priorities={priorities!r}"
                    )
                if gpu.rng.bit_generator.state != cpu.rng.bit_generator.state:
                    raise AssertionError("full PCG64 state differs")
                if gpu.exclusive_rejections != _rejections(cpu):
                    raise AssertionError(
                        "cumulative exclusive rejections differ: "
                        f"cpu={_rejections(cpu)} gpu={gpu.exclusive_rejections}"
                    )
            except Exception as exc:
                raise AssertionError(f"{context}: {exc}") from exc
            positions = expected
            priorities = [
                priority - math.floor(priority) if cell == goal else priority + 1
                for priority, cell, goal in zip(
                    priorities, expected, goals, strict=True
                )
            ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", help="importable MODULE:FACTORY for the CPU planner")
    parser.add_argument("--scenarios", type=int, default=100)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1907)
    args = parser.parse_args()
    if args.scenarios < 1 or args.steps < 1:
        parser.error("--scenarios and --steps must be positive")
    compare(
        _load_factory(args.factory),
        scenarios=args.scenarios,
        steps=args.steps,
        seed=args.seed,
    )
    print(f"PASS scenarios={args.scenarios} steps={args.steps} seed={args.seed}")


if __name__ == "__main__":
    main()
