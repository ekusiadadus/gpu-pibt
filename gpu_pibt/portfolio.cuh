// Included after the native PIBT definitions in kernels.cu.
namespace {

struct RolloutState {
    Step step;
    int tick;
    int phase;  // 0: prepare, 1: continue bounded search
    int done;
    int emitted;
    long long rejected;
};

__device__ bool rollout_before(int a, int b, const double *priority) {
    if (a < 0) return false;
    if (b < 0) return true;
    return priority[a] > priority[b] ||
           (priority[a] == priority[b] && a < b);
}

size_t rollout_checked_product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::overflow_error("PIBT rollout allocation size overflow");
    return a * b;
}

__global__ void rollout_initialize(
    int cells, int agents, const int *starts, const int *goals,
    const double *distance, const Random *rngs, int *position,
    double *priority, int *last_off, RolloutState *states
) {
    int seed = blockIdx.x;
    size_t offset = static_cast<size_t>(seed) * agents;
    for (int agent = threadIdx.x; agent < agents; agent += blockDim.x) {
        int origin = starts[agent];
        position[offset + agent] = origin;
        priority[offset + agent] =
            distance[static_cast<size_t>(agent) * cells + origin] / cells;
        last_off[offset + agent] = origin == goals[agent] ? -1 : 0;
    }
    if (threadIdx.x == 0)
        states[seed] = RolloutState{Step{rngs[seed], 0, 0, 0, 0}, 0, 0, 0, 0, 0};
}

__global__ void rollout_chunk(
    int height, int width, int agents, int padded, int horizon, bool physical,
    bool full_trace,
    const uint8_t *grid, const int *owners, const double *distance,
    const int *goals, const int *preferred, int *positions, double *priorities,
    int *occupied, int *reserved, int *assigned, int *active,
    Candidate *candidates, unsigned *rank_packs, Frame *stack,
    int *order, int *last_off,
    RolloutState *states, int *trace_chunk
) {
    int seed = blockIdx.x, lane = threadIdx.x;
    int cells = height * width;
    size_t agent_offset = static_cast<size_t>(seed) * agents;
    size_t cell_offset = static_cast<size_t>(seed) * cells;
    int *position = positions + agent_offset;
    double *priority = priorities + agent_offset;
    int *occ = occupied + cell_offset;
    int *reserve = reserved + cell_offset;
    int *assignment = assigned + agent_offset;
    int *activation = active + agent_offset;
    Candidate *candidate = candidates + agent_offset * 5;
    unsigned *rank_pack = rank_packs + agent_offset;
    Frame *frames = stack + agent_offset;
    int *ranked = order + static_cast<size_t>(seed) * padded;
    RolloutState &state = states[seed];
    if (lane == 0) state.emitted = 0;
    __syncthreads();
    // Eight search slices per launch bound execution for inference co-tenancy.
    for (int slice = 0; slice < 8; ++slice) {
        if (state.done) return;
        if (state.phase == 0) {
            for (int cell = lane; cell < cells; cell += blockDim.x) {
                occ[cell] = -1;
                reserve[cell] = -1;
            }
            for (int agent = lane; agent < agents; agent += blockDim.x) {
                assignment[agent] = -1;
                activation[agent] = 0;
            }
            __syncthreads();
            for (int agent = lane; agent < agents; agent += blockDim.x) {
                int origin = position[agent];
                atomicMax(occ + origin, agent);
                Candidate *row = candidate + static_cast<size_t>(agent) * 5;
                row[0] = {origin, origin != preferred[agent],
                          distance[static_cast<size_t>(agent) * cells + origin]};
                int used = 1;
                if (grid[origin]) {
                    for (int dir = 0; dir < 4; ++dir) {
                        int cell = neighbor(origin, dir, height, width);
                        if (cell >= 0 && grid[cell])
                            row[used++] = {cell, cell != preferred[agent],
                                distance[static_cast<size_t>(agent) * cells + cell]};
                    }
                }
                rank_pack[agent] = candidate_rank_pack(row, used);
                for (; used < 5; ++used) row[used].cell = -1;
            }
            if (agents <= 128) {
                for (int agent = lane; agent < agents; agent += blockDim.x) {
                    int rank = 0;
                    for (int other = 0; other < agents; ++other)
                        rank += rollout_before(other, agent, priority);
                    ranked[rank] = agent;
                }
            } else {
                for (int index = lane; index < padded; index += blockDim.x)
                    ranked[index] = index < agents ? index : -1;
                __syncthreads();
                for (int size = 2; size <= padded;) {
                    for (int stride = size >> 1; stride; stride >>= 1) {
                        for (int index = lane; index < padded; index += blockDim.x) {
                            int peer = index ^ stride;
                            if (peer > index) {
                                int a = ranked[index], b = ranked[peer];
                                bool ascending = (index & size) == 0;
                                if (ascending ? rollout_before(b, a, priority)
                                              : rollout_before(a, b, priority)) {
                                    ranked[index] = b;
                                    ranked[peer] = a;
                                }
                            }
                        }
                        __syncthreads();
                    }
                    if (size == padded) break;
                    size <<= 1;
                }
            }
            __syncthreads();
            if (lane == 0) {
                Random rng = state.step.rng;
                state.step = Step{rng, 0, 0, 0, 0};
                state.phase = 1;
            }
            __syncthreads();
        }
        if (lane == 0)
            advance_search(agents, physical, position, ranked, owners, candidate,
                           rank_pack,
                           occ, reserve, assignment, activation, frames, state.step);
        __syncthreads();
        if (!state.step.finished) continue;
        int next_tick = state.tick + 1;
        bool at_goal = true;
        for (int agent = lane; agent < agents; agent += blockDim.x) {
            int cell = assignment[agent];
            position[agent] = cell;
            bool reached = cell == goals[agent];
            if (!reached) last_off[agent_offset + agent] = next_tick;
            at_goal &= reached;
            double value = priority[agent];
            priority[agent] = reached ? value - floor(value) : value + 1.0;
            if (trace_chunk) {
                size_t row = full_trace
                    ? static_cast<size_t>(seed) * horizon + state.tick
                    : state.emitted;
                trace_chunk[row * agents + agent] = cell;
            }
        }
        bool all_at_goal = __syncthreads_and(at_goal);
        if (lane == 0) {
            state.rejected += state.step.rejected;
            state.tick = next_tick;
            ++state.emitted;
            state.done = all_at_goal || next_tick == horizon;
            state.phase = 0;
        }
        __syncthreads();
    }
}

__global__ void rollout_finalize(
    int cells, int agents, int horizon, const int *goals,
    const double *distance, const int *positions, const int *last_off,
    const RolloutState *states, long long *metrics, Random *rngs
) {
    int seed = blockIdx.x;
    size_t offset = static_cast<size_t>(seed) * agents;
    long long pending = 0, remaining = 0, arrivals = 0;
    for (int agent = 0; agent < agents; ++agent) {
        int cell = positions[offset + agent];
        pending += cell != goals[agent];
        remaining += static_cast<long long>(
            distance[static_cast<size_t>(agent) * cells + cell]);
        int last = last_off[offset + agent];
        long long arrival = static_cast<long long>(last) + 1;
        arrivals += last < 0 ? 0 : (arrival < horizon ? arrival : horizon);
    }
    const RolloutState state = states[seed];
    long long *row = metrics + static_cast<size_t>(seed) * 5;
    row[0] = state.tick;
    row[1] = state.rejected;
    row[2] = pending;
    row[3] = remaining;
    row[4] = arrivals;
    rngs[seed] = state.step.rng;
}

}  // namespace

extern "C" int pibt_rollout(
    int height, int width, int agents, int physical, int count, int horizon,
    const uint8_t *grid, const int *owners, const double *distances,
    const int *starts, const int *goals, const int *preferred, Random *rngs,
    int *trace, int64_t *metrics, char *error, size_t error_capacity
) {
    try {
        if (height <= 0 || width <= 0 || agents <= 0 || count <= 0 ||
            horizon <= 0 || static_cast<size_t>(height) * width >=
                static_cast<size_t>(std::numeric_limits<int>::max()) ||
            !grid || !owners || !distances || !starts || !goals || !preferred ||
            !rngs || !metrics)
            throw std::invalid_argument("invalid PIBT rollout input");
        int cells = height * width, padded = 1;
        while (padded < agents) {
            if (padded > (1 << 29))
                throw std::invalid_argument("too many PIBT rollout agents");
            padded <<= 1;
        }
        const bool full_trace = trace && count > 1;
        const size_t seed_agents = rollout_checked_product(count, agents);
        const size_t seed_cells = rollout_checked_product(count, cells);
        const size_t table_elements = rollout_checked_product(agents, cells);
        const size_t order_elements = rollout_checked_product(count, padded);
        const size_t candidate_elements = rollout_checked_product(seed_agents, 5);
        const size_t trace_elements = full_trace
            ? rollout_checked_product(rollout_checked_product(count, horizon), agents)
            : trace ? rollout_checked_product(8, agents) : 1;
        const size_t trace_bytes = rollout_checked_product(trace_elements, sizeof(int));
        if (full_trace && trace_bytes > 16 * 1024 * 1024)
            throw std::invalid_argument("PIBT portfolio trace exceeds 16 MiB");
        rollout_checked_product(seed_agents, sizeof(double));
        rollout_checked_product(seed_cells, sizeof(int));
        rollout_checked_product(table_elements, sizeof(double));
        rollout_checked_product(order_elements, sizeof(int));
        rollout_checked_product(candidate_elements, sizeof(Candidate));
        rollout_checked_product(seed_agents, sizeof(Frame));
        Stream stream;
        Device<uint8_t> d_grid(cells);
        Device<int> d_owners(cells), d_starts(agents), d_goals(agents),
                    d_preferred(agents), d_positions(seed_agents),
                    d_occupied(seed_cells), d_reserved(seed_cells),
                    d_assigned(seed_agents), d_active(seed_agents),
                    d_order(order_elements), d_last_off(seed_agents),
                    d_trace(trace_elements);
        Device<double> d_distances(table_elements), d_priorities(seed_agents);
        Device<Candidate> d_candidates(candidate_elements);
        Device<unsigned> d_rank_packs(seed_agents);
        Device<Frame> d_frames(seed_agents);
        Device<Random> d_rngs(count);
        Device<RolloutState> d_states(count);
        Device<long long> d_metrics(static_cast<size_t>(count) * 5);
        Pinned<RolloutState> h_states(count);
        Pinned<Random> h_rngs(count);
        Pinned<long long> h_metrics(static_cast<size_t>(count) * 5);
        std::unique_ptr<Pinned<int>> h_trace;
        if (trace && !full_trace)
            h_trace = std::make_unique<Pinned<int>>(trace_elements);
        d_grid.upload(grid, stream);
        d_owners.upload(owners, stream);
        d_starts.upload(starts, stream);
        d_goals.upload(goals, stream);
        d_preferred.upload(preferred, stream);
        d_distances.upload(distances, stream);
        d_rngs.upload(rngs, stream);
        rollout_initialize<<<count, 256, 0, stream.value>>>(
            cells, agents, d_starts.data, d_goals.data, d_distances.data,
            d_rngs.data, d_positions.data, d_priorities.data, d_last_off.data,
            d_states.data);
        check(cudaGetLastError());
        int copied_ticks = 0;
        for (;;) {
            rollout_chunk<<<count, 256, 0, stream.value>>>(
                height, width, agents, padded, horizon, physical != 0,
                full_trace,
                d_grid.data, d_owners.data, d_distances.data, d_goals.data,
                d_preferred.data, d_positions.data, d_priorities.data,
                d_occupied.data, d_reserved.data, d_assigned.data, d_active.data,
                d_candidates.data, d_rank_packs.data, d_frames.data,
                d_order.data, d_last_off.data,
                d_states.data, trace ? d_trace.data : nullptr);
            check(cudaGetLastError());
            d_states.download(h_states.data, stream);
            if (trace && !full_trace) d_trace.download(h_trace->data, stream);
            stream.synchronize();
            if (trace && !full_trace) {
                int emitted = h_states.data[0].emitted;
                std::memcpy(trace + static_cast<size_t>(copied_ticks) * agents,
                            h_trace->data, static_cast<size_t>(emitted) * agents * sizeof(int));
                copied_ticks += emitted;
            }
            bool done = true;
            for (int seed = 0; seed < count; ++seed) done &= h_states.data[seed].done != 0;
            if (done) break;
        }
        if (full_trace) {
            for (int seed = 0; seed < count; ++seed) {
                const size_t first = static_cast<size_t>(seed) * horizon * agents;
                const size_t bytes = static_cast<size_t>(h_states.data[seed].tick) *
                                     agents * sizeof(int);
                check(cudaMemcpyAsync(trace + first, d_trace.data + first, bytes,
                                      cudaMemcpyDeviceToHost, stream.value));
            }
            stream.synchronize();
        }
        rollout_finalize<<<count, 1, 0, stream.value>>>(
            cells, agents, horizon, d_goals.data, d_distances.data,
            d_positions.data, d_last_off.data, d_states.data, d_metrics.data,
            d_rngs.data);
        check(cudaGetLastError());
        d_metrics.download(h_metrics.data, stream);
        d_rngs.download(h_rngs.data, stream);
        stream.synchronize();
        std::memcpy(metrics, h_metrics.data, d_metrics.bytes);
        std::memcpy(rngs, h_rngs.data, d_rngs.bytes);
        return 0;
    } catch (const std::exception &exception) {
        if (error && error_capacity)
            std::snprintf(error, error_capacity, "%s", exception.what());
        return -1;
    }
}
