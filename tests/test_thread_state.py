"""Python state ownership checks without a CUDA device."""

import ctypes
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import gpu_pibt
import gpu_pibt.portfolio
from gpu_pibt.session import PlanningSession


class _Library:
    def pibt_destroy(self, handle):
        pass


def _solver():
    grid = np.ones((1, 2), dtype=bool)
    solver = gpu_pibt.CudaPIBT(grid, [(0, 0)], [(0, 1)])
    solver._tables[0]._values = np.array([[1.0, 0.0]])
    return solver


def _native(monkeypatch, on_step):
    next_handle = iter(range(1, 100))

    def call(name, *args):
        if name == "pibt_create":
            ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_void_p))[0] = next(
                next_handle
            )
        elif name == "pibt_fast_step":
            on_step()
            origin = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_int))[0]
            ctypes.cast(args[5], ctypes.POINTER(ctypes.c_int))[0] = origin
            ctypes.cast(args[6], ctypes.POINTER(ctypes.c_int))[0] = 0
        elif name == "pibt_distances":
            values = ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_double))
            for cell in range(args[0] * args[1] * args[2]):
                values[cell] = 1.0
        else:
            raise AssertionError(name)

    monkeypatch.setattr(gpu_pibt, "_call", call)
    monkeypatch.setattr(gpu_pibt, "_library", lambda: _Library())


def test_same_instance_serializes_steps_and_returns_independent_results(monkeypatch):
    active = 0
    largest = 0
    guard = threading.Lock()

    def on_step():
        nonlocal active, largest
        with guard:
            active += 1
            largest = max(largest, active)
        time.sleep(0.03)
        with guard:
            active -= 1

    _native(monkeypatch, on_step)
    solver = _solver()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(solver.step, [(0, 0)], [1.0])
        second = pool.submit(solver.step, [(0, 1)], [1.0])
        first_result, second_result = first.result(), second.result()
    assert first_result == [(0, 0)]
    assert second_result == [(0, 1)]
    assert first_result is not second_result
    assert largest == 1


def test_lock_deadline_does_not_advance_rng_or_rejections(monkeypatch):
    _native(monkeypatch, lambda: None)
    solver = _solver()
    before = solver.rng.bit_generator.state
    solver._deadline = time.monotonic() + 0.02
    with solver._state_lock, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(solver.step, [(0, 0)], [1.0])
        with pytest.raises(TimeoutError, match="pibt_cooperative_deadline_exceeded"):
            future.result()
    assert solver.rng.bit_generator.state == before
    assert solver.exclusive_rejections == 0


def test_independent_instances_can_enter_native_step_together(monkeypatch):
    both = threading.Barrier(2, timeout=1)
    _native(monkeypatch, both.wait)
    left, right = _solver(), _solver()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(left.step, [(0, 0)], [1.0])
        second = pool.submit(right.step, [(0, 1)], [2.0])
        assert first.result() == [(0, 0)]
        assert second.result() == [(0, 1)]
    assert left.rng is not right.rng


def test_session_snapshot_replay_and_foreign_snapshot_rejection(monkeypatch):
    _native(monkeypatch, lambda: None)
    grid = np.ones((1, 2), dtype=bool)
    session = PlanningSession(grid, [(0, 0)], [(0, 1)])
    other = PlanningSession(grid, [(0, 0)], [(0, 1)])
    before = session.snapshot()
    first = session.advance()
    after = session.snapshot()
    assert first == [(0, 0)]
    assert after.tick == 1
    assert after.priorities == (before.priorities[0] + 1,)
    session.restore(before)
    assert session.advance() == first
    assert session.snapshot() == after
    with pytest.raises(ValueError, match="another planning session"):
        other.restore(before)


def test_session_failed_step_rolls_back_all_state(monkeypatch):
    _native(monkeypatch, lambda: None)
    session = PlanningSession(np.ones((1, 2), dtype=bool), [(0, 0)], [(0, 1)])
    before = session.snapshot()

    def broken_step(positions, priorities):
        session.solver.rng.random()
        session.solver.exclusive_rejections += 3
        raise TimeoutError("synthetic native timeout")

    monkeypatch.setattr(session.solver, "step", broken_step)
    with pytest.raises(TimeoutError, match="synthetic native timeout"):
        session.advance()
    assert session.snapshot() == before


def test_independent_sessions_advance_concurrently(monkeypatch):
    both = threading.Barrier(2, timeout=1)
    _native(monkeypatch, both.wait)
    grid = np.ones((1, 2), dtype=bool)
    left = PlanningSession(grid, [(0, 0)], [(0, 1)])
    right = PlanningSession(grid, [(0, 1)], [(0, 0)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(left.advance)
        second = pool.submit(right.advance)
        assert first.result() == [(0, 0)]
        assert second.result() == [(0, 1)]
    assert left.tick == right.tick == 1


def test_independent_runs_keep_separate_state(monkeypatch):
    both = threading.Barrier(2, timeout=1)

    def rollout(solver, max_timestep, seeds):
        assert max_timestep == 2 and seeds == ()
        both.wait()
        solver.exclusive_rejections += 1
        return [solver.starts, solver.goals]

    monkeypatch.setattr(gpu_pibt.portfolio, "solve_portfolio", rollout)
    left, right = _solver(), _solver()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(left.run, 2)
        second = pool.submit(right.run, 2)
        assert first.result() == [[(0, 0)], [(0, 1)]]
        assert second.result() == [[(0, 0)], [(0, 1)]]
    assert left.exclusive_rejections == right.exclusive_rejections == 1
