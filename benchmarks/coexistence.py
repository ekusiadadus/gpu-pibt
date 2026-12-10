"""Measure inference latency while a second thread repeatedly plans on the same GPU."""

import argparse
import importlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pypibt import get_grid, get_scenario

from gpu_pibt import CudaPIBT, warm_up


def measure(inference_factory, plan, duration, hz):
    stop = threading.Event()
    ready = threading.Event()

    def infer():
        samples = []
        try:
            forward = inference_factory()
            for _ in range(20):
                forward()
            ready.set()
            while not stop.is_set():
                start = time.perf_counter()
                forward()
                samples.append(1000 * (time.perf_counter() - start))
        finally:
            ready.set()
        return samples

    plans = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(infer)
        try:
            ready.wait()
            start = time.perf_counter()
            while time.perf_counter() - start < duration:
                if worker.done():
                    worker.result()
                    break
                if plan is None:
                    time.sleep(0.01)
                    continue
                began = time.perf_counter()
                plan()
                plans.append(1000 * (time.perf_counter() - began))
                if hz:
                    time.sleep(
                        max(
                            0,
                            min(duration, len(plans) / hz)
                            + start
                            - time.perf_counter(),
                        )
                    )
        finally:
            stop.set()
        samples = worker.result()
    return {
        "inferences": len(samples),
        "inference_p50_ms": float(np.percentile(samples, 50)),
        "inference_p95_ms": float(np.percentile(samples, 95)),
        "plans": len(plans),
        "planning_p50_ms": float(np.median(plans)) if plans else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "factory",
        help="module:function returning a synchronized inference callable on the planner's GPU",
    )
    parser.add_argument("--agents", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument(
        "--hz",
        type=float,
        default=3.0,
        help="planning requests per second, or 0 for continuous planning",
    )
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if min(args.agents, args.seeds, args.seconds, args.repeat) <= 0 or args.hz < 0:
        parser.error("counts and duration must be positive, and frequency nonnegative")
    mod, sep, fn = args.factory.partition(":")
    if not sep:
        parser.error("expected module:function")
    factory = getattr(importlib.import_module(mod), fn)
    assets = Path(__file__).resolve().parents[1] / ".reference" / "pypibt" / "assets"
    grid = get_grid(str(assets / "random-32-32-10.map"))
    starts, goals = get_scenario(
        str(assets / "random-32-32-10-random-1.scen"), args.agents
    )
    if len(starts) != args.agents:
        parser.error("agent count exceeds the available scenario")

    def plan():
        solver = CudaPIBT(grid, starts, goals, seed=0)
        trace = (
            solver.run(500)
            if args.seeds == 1
            else solver.run_best(500, seeds=range(1, args.seeds))
        )
        if trace[-1] != goals:
            raise RuntimeError("planning benchmark exceeded its horizon")

    warm_up()
    plan()
    for trial in range(args.repeat):
        for job in (None, plan) if trial % 2 == 0 else (plan, None):
            result = measure(factory, job, args.seconds, args.hz)
            print(
                json.dumps(dict(trial=trial, concurrent=job is not None, **result)),
                flush=True,
            )


if __name__ == "__main__":
    main()
