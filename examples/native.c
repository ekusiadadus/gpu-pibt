/* Build after make: cc -std=c11 -Iinclude examples/native.c -Lgpu_pibt
 * -Wl,-rpath,'$ORIGIN/../gpu_pibt' -lgpu_pibt -o examples/native
 * Run: ./examples/native
 */
#include "gpu_pibt/gpu_pibt.h"

#include <stdio.h>

int main(void) {
    const uint8_t grid[] = {1, 1, 1};
    const int32_t starts[] = {0}, goals[] = {2};
    /* Same initial state as NumPy's PCG64(0). */
    uint64_t rng[6] = GPU_PIBT_PCG64_SEED_0;
    int32_t trace[5] = {0};
    size_t length = 0;
    char error[512];
    if (gpu_pibt_solve_unweighted(1, 3, 1, 4, grid, starts, goals,
                                  rng, trace, 5, &length, error, sizeof(error))) {
        fprintf(stderr, "GPU PIBT: %s\n", error);
        return 1;
    }
    /* Expected flat-cell path: 0 -> 1 -> 2. */
    if (length != 3 || trace[0] != 0 || trace[1] != 1 || trace[2] != 2) {
        fprintf(stderr, "unexpected path (length %zu)\n", length);
        return 1;
    }
    for (size_t frame = 0; frame < length; ++frame)
        printf("%d%s", trace[frame], frame + 1 == length ? "\n" : " -> ");
    return 0;
}
