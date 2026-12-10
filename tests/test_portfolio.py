"""Host portfolio fallback and state commit checks without CUDA."""

import ctypes

import numpy as np
import pytest

import gpu_pibt
from gpu_pibt import portfolio


def _view(pointer, ctype, length):
    return np.ctypeslib.as_array((ctype * length).from_address(pointer))


def _solver():
    solver = gpu_pibt.CudaPIBT(np.ones((1, 3), dtype=bool), [(0, 0)], [(0, 2)], 17)
    solver._tables[0]._values = np.array([[2.0, 1.0, 0.0]])
    return solver


@pytest.mark.parametrize(
    ("scores", "winner"),
    [
        ([(5, 0, 1, 1, 1), (5, 0, 0, 10, 10), (5, 0, 0, 0, 99)], 2),
        ([(5, 0, 1, 3, 5), (4, 0, 1, 2, 4), (3, 0, 1, 2, 3)], 2),
        ([(5, 0, 1, 3, 5)] * 3, 0),
    ],
    ids=["pending-then-distance", "partial-arrival-rank", "tie-baseline"],
)
def test_fallback_scores_then_replays_only_winner(monkeypatch, scores, winner):
    monkeypatch.setattr(portfolio, "_TRACE_BUDGET", 0, raising=False)
    solver = _solver()
    initial = [gpu_pibt._encode_rng(solver.rng)]
    initial.extend(
        gpu_pibt._encode_rng(np.random.Generator(np.random.PCG64(seed)))
        for seed in (21, 41)
    )
    final_rng = gpu_pibt._encode_rng(np.random.Generator(np.random.PCG64(99)))
    calls = 0

    def rollout(*args):
        nonlocal calls
        calls += 1
        count, horizon = args[4:6]
        states = _view(args[12], ctypes.c_uint64, count * 6).reshape(count, 6)
        metrics = _view(args[14], ctypes.c_int64, count * 5).reshape(count, 5)
        if calls == 1:
            assert count == 3 and horizon == 5 and args[13] is None
            np.testing.assert_array_equal(states, np.stack(initial))
            metrics[:] = scores
        else:
            assert calls == 2 and count == 1 and horizon == scores[winner][0]
            np.testing.assert_array_equal(states[0], initial[winner])
            _view(args[13], ctypes.c_int32, horizon)[:2] = (1, 2)
            metrics[0] = (2, 7, 0, 0, 2)
            states[0] = final_rng
        return 0

    monkeypatch.setattr(portfolio, "_rollout", lambda: rollout)
    assert solver.run_best(5, seeds=[21, 41]) == [solver.starts, [(0, 1)], [(0, 2)]]
    assert calls == 2
    expected = np.random.Generator(np.random.PCG64())
    gpu_pibt._restore_rng(expected, final_rng)
    assert solver.rng.bit_generator.state == expected.bit_generator.state
    assert solver.exclusive_rejections == 7


def test_failed_replay_leaves_rng_and_rejections_unchanged(monkeypatch):
    monkeypatch.setattr(portfolio, "_TRACE_BUDGET", 0, raising=False)
    solver = _solver()
    before = solver.rng.bit_generator.state
    calls = 0

    def rollout(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            _view(args[14], ctypes.c_int64, 10).reshape(2, 5)[:] = (
                (5, 3, 1, 2, 4),
                (4, 2, 0, 0, 3),
            )
            return 0
        raise RuntimeError("synthetic replay failure")

    monkeypatch.setattr(portfolio, "_rollout", lambda: rollout)
    with pytest.raises(RuntimeError, match="synthetic replay failure"):
        solver.run_best(5, seeds=[21])
    assert calls == 2
    assert solver.rng.bit_generator.state == before
    assert solver.exclusive_rejections == 0


@pytest.mark.parametrize("horizon", [0, -1])
def test_empty_or_nonpositive_horizon_keeps_state(monkeypatch, horizon):
    monkeypatch.setattr(
        portfolio, "_rollout", lambda: pytest.fail("unexpected rollout")
    )
    solver = _solver()
    before = solver.rng.bit_generator.state
    assert solver.run_best(horizon, seeds=[1]) == [solver.starts]
    assert solver.rng.bit_generator.state == before


def test_empty_fleet_keeps_run_contract(monkeypatch):
    monkeypatch.setattr(
        portfolio, "_rollout", lambda: pytest.fail("unexpected rollout")
    )
    solver = gpu_pibt.CudaPIBT(np.ones((1, 1), dtype=bool), [], [])
    assert solver.run(3) == [[], []]
    assert solver.run_best(3, seeds=[1]) == [[], []]
