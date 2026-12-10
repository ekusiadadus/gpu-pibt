"""Benchmark fresh planning calls on the pinned Moving AI scenario."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
from pypibt import PIBT, get_grid, get_scenario

from gpu_pibt import CudaPIBT, warm_up


def measure(factory, grid, starts, goals, seeds, horizon, objective):
    start = perf_counter()
    planner = factory(grid, starts, goals, seed=0)
    if seeds == 1:
        trace = planner.run(horizon)
    else:
        trace = planner.run_best(horizon, seeds=range(1, seeds), objective=objective)
    elapsed = (perf_counter() - start) * 1000
    positions = np.asarray(trace, dtype="<i4")
    distance_from_goal = (positions != np.asarray(goals)).any(axis=2)
    arrival = np.where(distance_from_goal, np.arange(1, len(trace) + 1)[:, None], 0)
    fingerprint = hashlib.sha256(positions.tobytes())
    fingerprint.update(
        json.dumps(planner.rng.bit_generator.state, sort_keys=True).encode()
    )
    return elapsed, {
        "pending": int(distance_from_goal[-1].sum()),
        "ticks": len(trace) - 1,
        "sum_of_costs": int(np.minimum(arrival.max(axis=0), horizon).sum()),
        "trace_and_rng_sha256": fingerprint.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, nargs="+", default=[8, 32, 100, 200])
    parser.add_argument(
        "--seeds", type=int, default=8, help="portfolio size including seed 0"
    )
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--objective", choices=("sum_of_costs", "makespan"), default="sum_of_costs"
    )
    args = parser.parse_args()
    if min(args.repeat, args.seeds, args.horizon, *args.agents) < 1:
        parser.error("all counts must be positive")
    assets = Path(__file__).resolve().parents[1] / ".reference" / "pypibt" / "assets"
    grid = get_grid(str(assets / "random-32-32-10.map"))
    warm_up()
    for agents in args.agents:
        starts, goals = get_scenario(
            str(assets / "random-32-32-10-random-1.scen"), agents
        )
        if len(starts) != agents:
            parser.error(f"scenario has only {len(starts)} starts")
        methods = [("cpu", PIBT, 1), ("cuda", CudaPIBT, 1)]
        if args.seeds > 1:
            methods.append(("portfolio", CudaPIBT, args.seeds))
        samples = {name: [] for name, _, _ in methods}
        outcomes = {}
        for trial in range(args.repeat + 1):
            for name, factory, seeds in methods if trial % 2 else reversed(methods):
                elapsed, outcome = measure(
                    factory, grid, starts, goals, seeds, args.horizon, args.objective
                )
                if trial:
                    assert outcomes[name] == outcome
                    samples[name].append(elapsed)
                outcomes[name] = outcome
        assert outcomes["cuda"] == outcomes["cpu"]
        for name, _, seeds in methods:
            print(
                json.dumps(
                    dict(
                        method=name,
                        agents=agents,
                        seeds=seeds,
                        **outcomes[name],
                        median_ms=statistics.median(samples[name]),
                        samples_ms=samples[name],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
