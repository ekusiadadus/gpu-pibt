"""Independent CPU reference for acyclic inheritance and directed costs."""

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np
import pytest
from pypibt import PIBT
from pypibt.dist_table import DistTable
from pypibt.pibt import get_neighbors

from gpu_pibt import CudaDistance, CudaPIBT
from test_public_parity import next_priorities, validate_transition


@dataclass
class Guide:
    weights: dict
    scale: float

    def step_extra(self, source, target):
        return (self.weights.get((source, target), 1.0) - 1.0) / self.scale


class WeightedReference:
    def __init__(self, grid, goal, guide):
        self.grid = grid
        self.guide = guide
        self.distance = {}
        queue = [(0.0, goal)] if grid[goal] else []
        while queue:
            cost, target = heapq.heappop(queue)
            if target in self.distance:
                continue
            self.distance[target] = cost / guide.scale
            for source in get_neighbors(grid, target):
                weight = guide.weights.get((source, target), 1.0)
                if source not in self.distance and math.isfinite(weight):
                    heapq.heappush(queue, (cost + weight, source))

    def get(self, target):
        return self.distance.get(target, float(self.grid.size))


class PhysicalReference:
    def __init__(self, grid, goals, seed, *, exclusive, preferred, guidance, score):
        self.grid = grid
        self.owners = exclusive
        self.preferred = preferred
        self.guide = guidance
        self.score = score
        self.rng = np.random.default_rng(seed)
        self.rejected = 0
        self.distances = []
        for agent, goal in enumerate(goals):
            restricted = grid.copy()
            for cell, owner in exclusive.items():
                if cell != goal and owner != agent:
                    restricted[cell] = False
            self.distances.append(
                DistTable(restricted, goal)
                if guidance is None
                else WeightedReference(restricted, goal, guidance)
            )

    def step(self, current, priorities):
        occupants = dict(zip(current, range(len(current)), strict=True))
        assigned = {}
        reserved = set()

        def reserve(agent, ancestors):
            origin = current[agent]
            candidates = [origin, *get_neighbors(self.grid, origin)]
            self.rng.shuffle(candidates)

            def rank(target):
                if self.score:
                    value = self.score(agent, target)
                else:
                    value = self.distances[agent].get(target)
                    if self.guide and origin != target:
                        value += self.guide.step_extra(origin, target)
                return value, target != self.preferred[agent]

            for target in sorted(candidates, key=rank):
                if target != origin and self.owners.get(target, agent) != agent:
                    self.rejected += 1
                    continue
                blocker = occupants.get(target)
                if (
                    target in reserved
                    or assigned.get(blocker) == origin
                    or blocker in ancestors
                ):
                    continue
                assigned[agent] = target
                reserved.add(target)
                if (
                    blocker is None
                    or blocker in assigned
                    or reserve(blocker, ancestors | {agent})
                ):
                    return True
                del assigned[agent]
                reserved.remove(target)
            if not ancestors:
                assigned[agent] = origin
                reserved.add(origin)
            return False

        for agent in sorted(
            range(len(current)), key=priorities.__getitem__, reverse=True
        ):
            if agent not in assigned:
                reserve(agent, set())
        return [assigned[agent] for agent in range(len(current))]


def random_guide(grid, seed):
    rng = np.random.default_rng(seed)
    weights = {
        (source, target): float(rng.choice([0.25, 0.9, 1.0, 1.1, 2.75, np.inf]))
        for source in np.ndindex(grid.shape)
        for target in get_neighbors(grid, source)
    }
    return Guide(weights, 2.75)


@pytest.mark.parametrize("seed", [1, 13, 42, 547])
def test_weighted_distance_fields(seed):
    grid = np.random.default_rng(seed).random((8, 13)) > 0.25
    guidance = random_guide(grid, seed)
    for goal in [(0, 0), (3, 7), (7, 12)]:
        cpu = WeightedReference(grid, goal, guidance)
        gpu = CudaDistance(grid, goal, guidance)
        for cell in np.ndindex(grid.shape):
            assert gpu.get(cell) == pytest.approx(cpu.get(cell), rel=1e-14)


def validate_acyclic(previous, current):
    occupant = {cell: i for i, cell in enumerate(previous)}
    for agent, (origin, target) in enumerate(zip(previous, current, strict=True)):
        if origin == target:
            continue
        visited = {agent}
        while target in occupant:
            blocker = occupant[target]
            assert blocker not in visited
            visited.add(blocker)
            target = current[blocker]


@pytest.mark.parametrize("mode", ["distance", "weighted", "score"])
@pytest.mark.parametrize("seed", range(12))
def test_physical_randomized_parity(mode, seed):
    rng = np.random.default_rng(seed)
    grid = rng.random((6, 10) if seed % 2 else (12, 13)) > 0.18
    cells = list(zip(*np.nonzero(grid), strict=True))
    agents = min(100, len(cells) // 2 if seed % 2 else len(cells) - 2)
    starts = [cells[i] for i in rng.choice(len(cells), agents, replace=False)]
    goals = [cells[i] for i in rng.choice(len(cells), agents, replace=seed % 2 == 0)]

    def scorer(agent, cell):
        return float((cell[0] + 2 * cell[1] + agent) % 4)

    options = dict(
        exclusive={cell: idx % agents - 1 for idx, cell in enumerate(cells[::7])},
        preferred=[goal if i % 2 else None for i, goal in enumerate(goals)],
        guidance=None if mode == "distance" else random_guide(grid, seed),
        score=scorer if mode == "score" else None,
    )
    cpu = PhysicalReference(grid, goals, seed, **options)
    gpu = CudaPIBT(grid, starts, goals, seed, physical=True, **options)
    position = starts
    priorities = [
        table.get(start) / grid.size
        for table, start in zip(cpu.distances, starts, strict=True)
    ]
    assert priorities == [
        table.get(start) / grid.size
        for table, start in zip(gpu.dist_tables, starts, strict=True)
    ]
    for tick in range(25):
        expected = cpu.step(position, priorities)
        actual = gpu.step(position, priorities)
        assert actual == expected, (mode, seed, tick, position, priorities)
        assert gpu.exclusive_rejections == cpu.rejected
        assert gpu.rng.bit_generator.state == cpu.rng.bit_generator.state
        validate_transition(grid, position, actual)
        validate_acyclic(position, actual)
        for i, target in enumerate(actual):
            assert target == position[i] or options["exclusive"].get(target, i) == i
        priorities = next_priorities(priorities, actual, goals)
        position = actual


def test_full_ring_waits_in_physical_mode():
    grid = np.ones((2, 2), dtype=bool)
    starts = [(0, 0), (0, 1), (1, 1), (1, 0)]
    goals = starts[1:] + starts[:1]
    assert CudaPIBT(grid, starts, goals, 42).run(1) == PIBT(
        grid, starts, goals, 42
    ).run(1)
    assert CudaPIBT(grid, starts, goals, 42, physical=True).run(3) == [starts] * 4


def test_shared_table_and_expired_request():
    grid = np.ones((3, 4), dtype=bool)
    starts, goal = [(0, 0), (1, 0)], (2, 3)
    table = CudaDistance(grid, goal)
    options = dict(physical=True, dist_tables=[table, table], distance_cache_hits=1)
    expired = CudaPIBT(
        grid, starts, [goal, goal], deadline=time.monotonic() - 1, **options
    )
    initial_rng = expired.rng.bit_generator.state
    with pytest.raises(TimeoutError, match="pibt_cooperative_deadline_exceeded"):
        expired.step(starts, [1.0, 1.0])
    assert expired.rng.bit_generator.state == initial_rng
    assert table._values is None

    cached = CudaPIBT(grid, starts, [goal, goal], **options)
    fresh = CudaPIBT(grid, starts, [goal, goal], physical=True)
    assert cached.distance_cache_hits == cached.distance_cache_misses == 1
    assert cached.run(10) == fresh.run(10)
    assert cached.dist_tables[0] is cached.dist_tables[1]


def test_incompatible_cached_tables_are_rejected():
    grid = np.ones((3, 4), dtype=bool)
    goal = (2, 3)
    for tables in (
        [],
        [CudaDistance(np.ones((4, 4), dtype=bool), goal)],
        [CudaDistance(grid, (0, 0))],
        [CudaDistance(grid, goal, Guide({}, 2.0))],
    ):
        with pytest.raises(ValueError, match=r"[Dd]istance table"):
            CudaPIBT(grid, [(0, 0)], [goal], dist_tables=tables)


def test_inheritance_chain_survives_multiple_kernel_launches():
    # A single push must reach the empty cell at the far end of the corridor.
    # The assignment search yields to the host after 8,192 operations.
    count = 9_000
    grid = np.ones((1, count + 1), dtype=bool)
    starts = [(0, x) for x in range(count)]
    goals = [(0, x + 1) for x in range(count)]
    seed = 877

    def prefer_right(_agent, cell):
        return -float(cell[1])

    gpu = CudaPIBT(grid, starts, goals, seed, physical=True, score=prefer_right)
    assert gpu.step(starts, [0.0] * count) == goals
    expected_rng = np.random.default_rng(seed)
    for origin in starts:
        candidates = [origin, *get_neighbors(grid, origin)]
        expected_rng.shuffle(candidates)
    assert gpu.rng.bit_generator.state == expected_rng.bit_generator.state
