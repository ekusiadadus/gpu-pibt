"""Call the public C ABI directly and compare its host buffers to pypibt."""

import ctypes

import numpy as np
import pytest
from pypibt import PIBT

from gpu_pibt import _encode_rng, _library


def native_solve(grid, starts, goals, limit, state, trace, capacity):
    function = _library().gpu_pibt_solve_unweighted
    function.argtypes = (
        [ctypes.c_int] * 4
        + [ctypes.c_void_p] * 5
        + [
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
    )
    function.restype = ctypes.c_int
    length = ctypes.c_size_t(99)
    error = ctypes.create_string_buffer(512)
    status = function(
        *grid.shape,
        len(starts),
        limit,
        grid.ctypes.data,
        starts.ctypes.data,
        goals.ctypes.data,
        state.ctypes.data,
        trace.ctypes.data,
        capacity,
        ctypes.byref(length),
        error,
        len(error),
    )
    return status, length.value, error.value


@pytest.mark.parametrize("limit", [0, 2, 100])
def test_c_abi_matches_seeded_reference(limit):
    grid = np.ones((3, 5), dtype=np.uint8)
    grid[1, 2] = 0
    starts = np.array([0, 4, 10, 14], dtype=np.int32)
    goals = starts[::-1].copy()
    reference = PIBT(
        grid.astype(bool),
        [divmod(int(x), 5) for x in starts],
        [divmod(int(x), 5) for x in goals],
        seed=42,
    )
    state = _encode_rng(reference.rng)
    expected = reference.run(limit)
    trace = np.full((limit + 1, len(starts)), -1, dtype=np.int32)
    status, length, error = native_solve(
        grid, starts, goals, limit, state, trace, trace.size
    )
    assert status == 0, error
    assert length == len(expected)
    np.testing.assert_array_equal(
        trace[:length], [[r * 5 + c for r, c in frame] for frame in expected]
    )
    np.testing.assert_array_equal(state, _encode_rng(reference.rng))


def test_c_abi_rejects_small_output_buffer_without_writing():
    grid = np.ones((1, 2), dtype=np.uint8)
    starts, goals = (np.array([i], dtype=np.int32) for i in (0, 1))
    state = _encode_rng(np.random.default_rng(1))
    before = state.copy()
    trace = np.full(1, -99, dtype=np.int32)
    status, length, error = native_solve(
        grid, starts, goals, 2, state, trace, trace.size
    )
    assert status != 0 and error and length == 0
    np.testing.assert_array_equal(trace, [-99])
    np.testing.assert_array_equal(state, before)
