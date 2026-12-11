#ifndef GPU_PIBT_GPU_PIBT_H
#define GPU_PIBT_GPU_PIBT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* NumPy PCG64(0)'s initial state, for callers without a Python runtime. */
#define GPU_PIBT_PCG64_SEED_0 { \
    UINT64_C(673392287158723043), UINT64_C(1919014152682489133), \
    UINT64_C(6377435431028945833), UINT64_C(4723672219303484034), \
    UINT64_C(0), UINT64_C(0) \
}

/*
 * Solve on a row-major four-connected unit-cost grid. Cell indices are
 * row * width + column. grid has height * width bytes (each 0 or 1), and
 * starts and goals each have agents entries. Starts must be distinct and
 * passable; goals must be passable. The path can end before reaching every
 * goal when max_steps is exhausted. Unreachable cells are given distance
 * height * width, as in the Python solver.
 *
 * rng is an IN/OUT NumPy PCG64 state encoded as six uint64_t words:
 * [state_low, state_high, increment_low, increment_high,
 *  has_uint32, uinteger]. Supply the state from PCG64(seed) for seeded
 * parity. The increment must be odd and has_uint32 must be 0 or 1.
 *
 * trace has room for at least (max_steps + 1) * agents int32_t elements;
 * trace_capacity is that room in elements. On success, trace_length is the
 * number of complete frames, including the initial positions at frame 0.
 * Frames are consecutive, each containing agents flat cell indices.
 * rng and trace are committed only on success. No state is kept between
 * calls. A successful call may return before max_steps when all goals are
 * reached. All pointers refer to host memory, including calls from nvcc
 * translation units. This function is not reentrant on the same output
 * buffers.
 *
 * Returns 0 on success, -1 on invalid input or a CUDA error. On error,
 * trace_length is 0 and error receives a NUL-terminated description when
 * error_capacity is positive. All other outputs stay unchanged.
 */
int gpu_pibt_solve_unweighted(
    int height, int width, int agents, int max_steps,
    const uint8_t *grid, const int32_t *starts, const int32_t *goals,
    uint64_t rng[6], int32_t *trace, size_t trace_capacity,
    size_t *trace_length, char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif

#endif
