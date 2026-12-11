#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    void synchronize() const { check(cudaStreamSynchronize(value)); }
};

template <class T>
struct Device {
    T *data{};
    size_t bytes;

    explicit Device(size_t count) : bytes(count * sizeof(T)) {
        check(cudaMalloc(&data, bytes));
    }
    ~Device() { cudaFree(data); }
    void upload(const T *source, const Stream &stream) const {
        check(cudaMemcpyAsync(data, source, bytes, cudaMemcpyHostToDevice, stream.value));
    }
    void download(T *target, const Stream &stream) const {
        check(cudaMemcpyAsync(target, data, bytes, cudaMemcpyDeviceToHost, stream.value));
    }
};

template <class T>
struct Pinned {
    T *data{};
    explicit Pinned(size_t count) {
        check(cudaHostAlloc(reinterpret_cast<void **>(&data),
                            count * sizeof(T), cudaHostAllocDefault));
    }
    ~Pinned() { if (data) cudaFreeHost(data); }
};

struct Candidate {
    int cell;
    int nonpreferred;
    double cost;
};
static_assert(sizeof(Candidate) == 16);

struct Frame {
    int agent;
    int count;
    int next;
    int choices[5];
};

struct Random {
    unsigned long long low, high, inc_low, inc_high, buffered, upper;

    __device__ unsigned int next32() {
        if (buffered) {
            buffered = 0;
            return static_cast<unsigned int>(upper);
        }
        // NumPy PCG64 uses XSL-RR over a 128-bit LCG, then serves low/high words.
        constexpr unsigned long long mul_low = 4865540595714422341ULL;
        constexpr unsigned long long mul_high = 2549297995355413924ULL;
        const auto product = low * mul_low;
        high = high * mul_low + low * mul_high + __umul64hi(low, mul_low) + inc_high;
        low = product + inc_low;
        high += low < product;
        const auto bits = high ^ low;
        const auto rotation = high >> 58;
        const auto word = (bits >> rotation) | (bits << ((64 - rotation) & 63));
        upper = word >> 32;
        buffered = 1;
        return static_cast<unsigned int>(word);
    }

    __device__ int interval(int max) {
        const unsigned mask = max == 4 ? 7 : max >= 2 ? 3 : 1;
        unsigned result;
        do {
            result = next32() & mask;
        } while (result > static_cast<unsigned>(max));
        return static_cast<int>(result);
    }
};
static_assert(sizeof(Random) == 48);

struct Step {
    Random rng;
    int depth;
    int root;
    int rejected;
    int finished;
};

__device__ __forceinline__ int packed_choice(unsigned choices, int index) {
    return (choices >> (index * 4)) & 15;
}

__device__ __forceinline__ unsigned set_packed_choice(
    unsigned choices, int index, int value
) {
    const unsigned shift = index * 4;
    return (choices & ~(15u << shift)) | (static_cast<unsigned>(value) << shift);
}

__device__ unsigned candidate_rank_pack(const Candidate *row, int count) {
    unsigned packed = static_cast<unsigned>(count) << 15;
    for (int i = 0; i < count; ++i) {
        int rank = 0;
        for (int j = 0; j < count; ++j) {
            rank += row[j].cost < row[i].cost ||
                    (row[j].cost == row[i].cost &&
                     row[j].nonpreferred < row[i].nonpreferred);
        }
        packed |= static_cast<unsigned>(rank) << (3 * i);
    }
    return packed;
}

__device__ void push(
    int agent, Step &step, Frame *stack, int *active,
    const Candidate *candidates, const unsigned *rank_packs
) {
    Frame frame{};
    const int frame_index = step.depth++;
    frame.agent = agent;
    frame.next = 0;
    frame.count = 0;
    active[agent] = 1;
    const Candidate *row = candidates + static_cast<size_t>(agent) * 5;
    const unsigned ranks = rank_packs ? rank_packs[agent] : 0;
    unsigned choices = 0;
    const int count = rank_packs ? static_cast<int>((ranks >> 15) & 7) : 5;
    while (frame.count < count && (rank_packs || row[frame.count].cell >= 0)) {
        choices = set_packed_choice(choices, frame.count, frame.count);
        ++frame.count;
    }
    for (int i = frame.count - 1; i > 0; --i) {
        int j = step.rng.interval(i);
        int choice = packed_choice(choices, i);
        choices = set_packed_choice(choices, i, packed_choice(choices, j));
        choices = set_packed_choice(choices, j, choice);
    }
    // Insertion sort is stable, so exact ties retain the shuffled order.
    for (int i = 1; i < frame.count; ++i) {
        int choice = packed_choice(choices, i);
        int j = i;
        while (j > 0) {
            int previous_choice = packed_choice(choices, j - 1);
            bool before;
            if (rank_packs) {
                before = ((ranks >> (3 * choice)) & 7) <
                         ((ranks >> (3 * previous_choice)) & 7);
            } else {
                const Candidate &candidate = row[choice];
                const Candidate &previous = row[previous_choice];
                before = candidate.cost < previous.cost ||
                         (candidate.cost == previous.cost &&
                          candidate.nonpreferred < previous.nonpreferred);
            }
            if (!before) {
                break;
            }
            choices = set_packed_choice(choices, j, previous_choice);
            --j;
        }
        choices = set_packed_choice(choices, j, choice);
    }
    for (int i = 0; i < frame.count; ++i)
        frame.choices[i] = packed_choice(choices, i);
    stack[frame_index] = frame;
}

__device__ void advance_search(
    int agents, bool acyclic, const int *starts, const int *order,
    const int *owners, const Candidate *candidates, const unsigned *rank_packs,
    int *occupied,
    int *reserved, int *assigned, int *active, Frame *stack, Step &device_step
) {
    Step step = device_step;
    // One ordered inheritance chain. Reordering these writes changes seeded PIBT.
    // Bound each launch, so the caller can check a cooperative deadline.
    for (int operation = 0; operation < 8192; ++operation) {
        if (step.depth == 0) {
            if (step.root == agents) {
                step.finished = 1;
                device_step = step;
                return;
            }
            int agent = order[step.root++];
            if (assigned[agent] == -1) {
                push(agent, step, stack, active, candidates, rank_packs);
            }
            continue;
        }
        Frame &frame = stack[step.depth - 1];
        int agent = frame.agent;
        int origin = starts[agent];
        if (frame.next == frame.count) {
            --step.depth;
            active[agent] = 0;
            if (!acyclic || step.depth == 0) {
                assigned[agent] = origin;
                reserved[origin] = agent;
            } else {
                // A failed child never takes the cell tentatively held by its parent.
                int parent = stack[step.depth - 1].agent;
                reserved[assigned[parent]] = -1;
                assigned[parent] = -1;
            }
            continue;
        }

        int target = candidates[static_cast<size_t>(agent) * 5 + frame.choices[frame.next++]].cell;
        int occupant = occupied[target];
        if (acyclic && target != origin && owners[target] != agents && owners[target] != agent) {
            ++step.rejected;
            continue;
        }
        if (reserved[target] != -1 ||
            (occupant != -1 && assigned[occupant] == origin) ||
            (acyclic && occupant != -1 && occupant != agent && active[occupant])) {
            continue;
        }
        assigned[agent] = target;
        reserved[target] = agent;
        if (occupant != -1 && assigned[occupant] == -1) {
            push(occupant, step, stack, active, candidates, rank_packs);
        } else {
            while (step.depth > 0) {
                active[stack[--step.depth].agent] = 0;
            }
        }
    }
    device_step = step;
}

__global__ void plan_step(
    int cells, int agents, bool acyclic, bool initialize, const int *starts,
    const int *order, const int *owners, const Candidate *candidates,
    const unsigned *rank_packs,
    int *occupied, int *reserved, int *assigned, int *active, Frame *stack, Step *state
) {
    if (initialize) {
        for (int cell = 0; cell < cells; ++cell) {
            occupied[cell] = -1;
            reserved[cell] = -1;
        }
        for (int agent = 0; agent < agents; ++agent) {
            occupied[starts[agent]] = agent;
            assigned[agent] = -1;
            active[agent] = 0;
        }
    }
    advance_search(agents, acyclic, starts, order, owners, candidates, rank_packs,
                   occupied, reserved, assigned, active, stack, *state);
}

__device__ int neighbor(int cell, int dir, int height, int width) {
    int x = cell % width;
    switch (dir) {
        case 0: return x > 0 ? cell - 1 : -1;
        case 1: return x + 1 < width ? cell + 1 : -1;
        case 2: return cell >= width ? cell - width : -1;
        default: return cell < (height - 1) * width ? cell + width : -1;
    }
}

__global__ void clear_fast(int cells, int agents, int *occupied, int *reserved,
                           int *assigned, int *active) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < cells) {
        occupied[index] = -1;
        reserved[index] = -1;
    }
    if (index < agents) {
        assigned[index] = -1;
        active[index] = 0;
    }
}

__global__ void prepare_fast(int height, int width, int agents, const uint8_t *grid,
                             const double *distances, const int *starts,
                             const double *priorities, const int *preferred,
                             int *occupied, Candidate *candidates,
                             unsigned *rank_packs, double *sort_keys,
                             int *sort_values) {
    int agent = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent >= agents) return;
    const int cells = height * width;
    const int origin = starts[agent];
    // Match the sequential initializer if callers supply duplicate origins.
    atomicMax(occupied + origin, agent);
    const double priority = priorities[agent];
    sort_keys[agent] = priority == 0.0 ? 0.0 : -priority;
    sort_values[agent] = agent;
    Candidate *row = candidates + static_cast<size_t>(agent) * 5;
    row[0] = {origin, origin != preferred[agent],
              distances ? distances[static_cast<size_t>(agent) * cells + origin] : 0.0};
    int count = 1;
    if (grid[origin]) {
        for (int direction = 0; direction < 4; ++direction) {
            int cell = neighbor(origin, direction, height, width);
            if (cell >= 0 && grid[cell]) {
                row[count++] = {cell, cell != preferred[agent],
                    distances ? distances[static_cast<size_t>(agent) * cells + cell] : 0.0};
            }
        }
    }
    rank_packs[agent] = candidate_rank_pack(row, count);
    for (; count < 5; ++count) row[count].cell = -1;
}

struct FastHandle {
    int height, width, cells, agents;
    bool acyclic;
    Stream stream;
    Device<uint8_t> grid;
    Device<int> owner, origin, preferred, occupied, reserved, assigned, active;
    Device<double> distance, priority, keys_in, keys_out;
    Device<int> order_in, order_out;
    Device<unsigned> rank_packs;
    Device<Candidate> candidate;
    Device<Frame> stack;
    Device<Step> device_state;
    Pinned<int> host_origin, host_preferred, host_output;
    Pinned<double> host_priority;
    Pinned<Step> host_state;
    std::unique_ptr<Device<uint8_t>> sort_temp;
    size_t sort_bytes{};
    bool has_distances;

    FastHandle(int h, int w, int n, bool is_acyclic, const uint8_t *passable,
               const int *owners, const double *distances)
        : height(h), width(w), cells(h * w), agents(n), acyclic(is_acyclic),
          grid(cells), owner(cells), origin(n), preferred(n), occupied(cells),
          reserved(cells), assigned(n), active(n),
          distance(distances ? static_cast<size_t>(n) * cells : 1), priority(n),
          keys_in(n), keys_out(n), order_in(n), order_out(n), rank_packs(n),
          candidate(static_cast<size_t>(n) * 5), stack(n), device_state(1),
          host_origin(n), host_preferred(n), host_output(n), host_priority(n),
          host_state(1), has_distances(distances != nullptr) {
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, keys_in.data,
              keys_out.data, order_in.data, order_out.data, agents, 0, 64,
              stream.value));
        sort_temp = std::make_unique<Device<uint8_t>>(sort_bytes ? sort_bytes : 1);
        grid.upload(passable, stream);
        owner.upload(owners, stream);
        if (distances) distance.upload(distances, stream);
        stream.synchronize();
    }
};

// Unit-cost maps need only visit each reachable cell once. One block owns
// a goal and expands one BFS level at a time in shared memory.
__global__ void unit_distances(
    int height, int width, const uint8_t *passable, const int *goals, double *distances
) {
    extern __shared__ int storage[];
    __shared__ int tail;
    const int cells = height * width;
    const size_t offset = static_cast<size_t>(blockIdx.x) * cells;
    const uint8_t *grid = passable + offset;
    int *distance = storage, *queue = storage + cells;
    const int goal = goals[blockIdx.x];
    for (int cell = threadIdx.x; cell < cells; cell += blockDim.x)
        distance[cell] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        tail = grid[goal] ? 1 : 0;
        if (tail) {
            distance[goal] = 0;
            queue[0] = goal;
        }
    }
    __syncthreads();
    for (int begin = 0, end = tail, depth = 1; begin < end; ++depth) {
        // All lanes capture the same bounds before any lane appends entries.
        __syncthreads();
        for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
            int cell = queue[i];
            for (int direction = 0; direction < 4; ++direction) {
                int dst = neighbor(cell, direction, height, width);
                if (dst >= 0 && grid[dst] && atomicCAS(distance + dst, -1, depth) == -1)
                    queue[atomicAdd(&tail, 1)] = dst;
            }
        }
        __syncthreads();
        begin = end;
        end = tail;
    }
    for (int cell = threadIdx.x; cell < cells; cell += blockDim.x)
        distances[offset + cell] = distance[cell] >= 0 ? distance[cell] : cells;
}

__global__ void distance_tables(
    int height, int width, const uint8_t *passable, const int *goals,
    const double *weights, double *distances, double *scratch
) {
    const int cells = height * width;
    const size_t offset = static_cast<size_t>(blockIdx.x) * cells;
    double *result = distances + offset;
    double *previous = result;
    double *next = scratch + offset;
    const uint8_t *grid = passable + offset;
    const int goal = goals[blockIdx.x];
    for (int cell = threadIdx.x; cell < cells; cell += blockDim.x) {
        previous[cell] = cell == goal && grid[cell] ? 0.0 : CUDART_INF;
    }
    __syncthreads();

    // Reversed shortest paths with directed edge costs. A block owns one
    // table; each iteration extends paths by one edge and terminates at a fixed point.
    for (int iteration = 1; iteration < cells; ++iteration) {
        bool changed = false;
        for (int cell = threadIdx.x; cell < cells; cell += blockDim.x) {
            double best = previous[cell];
            if (grid[cell]) {
                for (int dir = 0; dir < 4; ++dir) {
                    const int dst = neighbor(cell, dir, height, width);
                    if (dst >= 0) {
                        const double weight = weights ? weights[static_cast<size_t>(cell) * 4 + dir] : 1.0;
                        const double value = previous[dst] + weight;
                        if (value < best) {
                            best = value;
                        }
                    }
                }
            }
            next[cell] = best;
            changed |= best < previous[cell];
        }
        if (!__syncthreads_or(changed)) {
            break;
        }
        double *swap = previous;
        previous = next;
        next = swap;
    }
    if (previous != result) {
        for (int cell = threadIdx.x; cell < cells; cell += blockDim.x) {
            result[cell] = previous[cell];
        }
    }
}
}  // namespace

extern "C" int pibt_distances(
    int height, int width, int count, const uint8_t *grids, const int *goals,
    const double *weights, double *output, char *error, size_t error_capacity
) {
    try {
        Stream stream;
        const size_t cells = static_cast<size_t>(height) * width;
        Device<uint8_t> grid(cells * count);
        Device<int> goal(count);
        Device<double> weight(weights ? cells * 4 : 1);
        const bool shared_bfs = !weights && cells <= 4096;
        Device<double> distances(cells * count), scratch(shared_bfs ? 1 : cells * count);
        grid.upload(grids, stream);
        goal.upload(goals, stream);
        if (weights) {
            weight.upload(weights, stream);
        }
        if (shared_bfs) {
            unit_distances<<<count, 128, cells * 2 * sizeof(int), stream.value>>>(
                height, width, grid.data, goal.data, distances.data);
        } else {
            distance_tables<<<count, 128, 0, stream.value>>>(
                height, width, grid.data, goal.data, weights ? weight.data : nullptr,
                distances.data, scratch.data);
        }
        check(cudaGetLastError());
        distances.download(output, stream);
        stream.synchronize();
        return 0;
    } catch (const std::exception &exception) {
        std::snprintf(error, error_capacity, "%s", exception.what());
        return -1;
    }
}

extern "C" int pibt_step(
    int cells, int agents, int acyclic, const int *starts, const int *order,
    const int *owners, const Candidate *candidates, Random *random, int *output,
    int *rejected, double timeout_seconds, char *error, size_t error_capacity
) {
    try {
        const auto start = Clock::now();
        Stream stream;
        Device<int> origin(agents), priority_order(agents), owner(cells);
        Device<int> occupied(cells), reserved(cells), assigned(agents), active(agents);
        Device<Candidate> candidate(static_cast<size_t>(agents) * 5);
        Device<Frame> stack(agents);
        Device<Step> device_state(1);
        Step state{*random, 0, 0, 0, 0};
        origin.upload(starts, stream);
        priority_order.upload(order, stream);
        owner.upload(owners, stream);
        candidate.upload(candidates, stream);
        device_state.upload(&state, stream);

        bool initialize = true;
        do {
            plan_step<<<1, 1, 0, stream.value>>>(
                cells, agents, acyclic, initialize, origin.data, priority_order.data,
                owner.data, candidate.data, nullptr, occupied.data, reserved.data,
                assigned.data,
                active.data, stack.data, device_state.data
            );
            check(cudaGetLastError());
            device_state.download(&state, stream);
            stream.synchronize();
            if (timeout_seconds >= 0 &&
                std::chrono::duration<double>(Clock::now() - start).count() >= timeout_seconds) {
                return 1;
            }
            initialize = false;
        } while (!state.finished);
        assigned.download(output, stream);
        stream.synchronize();
        *random = state.rng;
        *rejected = state.rejected;
        return 0;
    } catch (const std::exception &exception) {
        std::snprintf(error, error_capacity, "%s", exception.what());
        return -1;
    }
}

extern "C" int pibt_create(
    int height, int width, int agents, int acyclic, const uint8_t *grid,
    const int *owners, const double *distances, void **handle,
    char *error, size_t error_capacity
) {
    if (handle) *handle = nullptr;
    try {
        if (!handle || !grid || !owners || height <= 0 || width <= 0 ||
            agents <= 0 || static_cast<size_t>(height) * width >=
                static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("invalid fast PIBT dimensions or input");
        }
        *handle = new FastHandle(height, width, agents, acyclic != 0,
                                 grid, owners, distances);
        return 0;
    } catch (const std::exception &exception) {
        if (error && error_capacity)
            std::snprintf(error, error_capacity, "%s", exception.what());
        return -1;
    }
}

extern "C" void pibt_destroy(void *handle) {
    delete static_cast<FastHandle *>(handle);
}

extern "C" int pibt_fast_step(
    void *handle, const int *origins, const double *priorities,
    const int *preferred, Random *random, int *output, int *rejected,
    double timeout_seconds, char *error, size_t error_capacity
) {
    try {
        if (!handle || !origins || !priorities || !preferred || !random ||
            !output || !rejected)
            throw std::invalid_argument("null fast PIBT step input");
        auto &fast = *static_cast<FastHandle *>(handle);
        const auto start = Clock::now();
        for (int agent = 0; agent < fast.agents; ++agent) {
            if (origins[agent] < 0 || origins[agent] >= fast.cells ||
                !std::isfinite(priorities[agent]))
                throw std::invalid_argument("invalid origin or nonfinite priority");
        }
        std::memcpy(fast.host_origin.data, origins, fast.origin.bytes);
        std::memcpy(fast.host_priority.data, priorities, fast.priority.bytes);
        std::memcpy(fast.host_preferred.data, preferred, fast.preferred.bytes);
        *fast.host_state.data = Step{*random, 0, 0, 0, 0};
        fast.origin.upload(fast.host_origin.data, fast.stream);
        fast.priority.upload(fast.host_priority.data, fast.stream);
        fast.preferred.upload(fast.host_preferred.data, fast.stream);
        fast.device_state.upload(fast.host_state.data, fast.stream);
        const int block = 256;
        const int extent = fast.cells > fast.agents ? fast.cells : fast.agents;
        clear_fast<<<(extent + block - 1) / block, block, 0, fast.stream.value>>>(
            fast.cells, fast.agents, fast.occupied.data, fast.reserved.data,
            fast.assigned.data, fast.active.data);
        check(cudaGetLastError());
        prepare_fast<<<(fast.agents + block - 1) / block, block, 0, fast.stream.value>>>(
            fast.height, fast.width, fast.agents, fast.grid.data,
            fast.has_distances ? fast.distance.data : nullptr,
            fast.origin.data, fast.priority.data, fast.preferred.data,
            fast.occupied.data, fast.candidate.data, fast.rank_packs.data,
            fast.keys_in.data,
            fast.order_in.data);
        check(cudaGetLastError());
        check(cub::DeviceRadixSort::SortPairs(
            fast.sort_temp->data, fast.sort_bytes, fast.keys_in.data,
            fast.keys_out.data, fast.order_in.data, fast.order_out.data,
            fast.agents, 0, 64, fast.stream.value));
        do {
            plan_step<<<1, 1, 0, fast.stream.value>>>(
                fast.cells, fast.agents, fast.acyclic, false, fast.origin.data,
                fast.order_out.data, fast.owner.data, fast.candidate.data,
                fast.rank_packs.data,
                fast.occupied.data, fast.reserved.data, fast.assigned.data,
                fast.active.data, fast.stack.data, fast.device_state.data);
            check(cudaGetLastError());
            fast.device_state.download(fast.host_state.data, fast.stream);
            fast.assigned.download(fast.host_output.data, fast.stream);
            fast.stream.synchronize();
            if (timeout_seconds >= 0 &&
                std::chrono::duration<double>(Clock::now() - start).count() >= timeout_seconds)
                return 1;
        } while (!fast.host_state.data->finished);
        std::memcpy(output, fast.host_output.data, fast.assigned.bytes);
        *random = fast.host_state.data->rng;
        *rejected = fast.host_state.data->rejected;
        return 0;
    } catch (const std::exception &exception) {
        if (error && error_capacity)
            std::snprintf(error, error_capacity, "%s", exception.what());
        return -1;
    }
}

#include "portfolio.cuh"

#include "../include/gpu_pibt/gpu_pibt.h"

extern "C" int gpu_pibt_solve_unweighted(
    int height, int width, int agents, int max_steps,
    const uint8_t *grid, const int32_t *starts, const int32_t *goals,
    uint64_t rng[6], int32_t *trace, size_t trace_capacity,
    size_t *trace_length, char *error, size_t error_capacity
) {
    if (trace_length) *trace_length = 0;
    if (error && error_capacity) error[0] = '\0';
    try {
        static_assert(std::is_same<int, int32_t>::value, "PIBT requires int32_t to be int");
        static_assert(sizeof(Random) == 6 * sizeof(uint64_t), "PCG64 ABI changed");
        if (!grid || !starts || !goals || !rng || !trace || !trace_length ||
            height <= 0 || width <= 0 || agents <= 0 || max_steps < 0 ||
            static_cast<size_t>(height) * width >=
                static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid dimensions or null PIBT input");
        const size_t cells = static_cast<size_t>(height) * width;
        const size_t count = static_cast<size_t>(agents);
        const size_t frames = static_cast<size_t>(max_steps) + 1;
        if (count > cells || frames > std::numeric_limits<size_t>::max() / count ||
            frames * count > std::numeric_limits<size_t>::max() / sizeof(int32_t) ||
            trace_capacity < frames * count ||
            cells > std::numeric_limits<size_t>::max() / count ||
            cells * count > std::numeric_limits<size_t>::max() / sizeof(double))
            throw std::invalid_argument("PIBT input or trace capacity exceeds bounds");
        if ((rng[2] & 1u) == 0 || rng[4] > 1 || rng[5] > UINT32_MAX)
            throw std::invalid_argument("invalid PCG64 state");
        for (size_t cell = 0; cell < cells; ++cell)
            if (grid[cell] > 1)
                throw std::invalid_argument("grid values must be 0 or 1");
        std::vector<uint8_t> occupied(cells, 0);
        for (int agent = 0; agent < agents; ++agent) {
            const int start = starts[agent], goal = goals[agent];
            if (start < 0 || goal < 0 || static_cast<size_t>(start) >= cells ||
                static_cast<size_t>(goal) >= cells || !grid[start] || !grid[goal])
                throw std::invalid_argument("start or goal is outside passable grid");
            if (occupied[start]++)
                throw std::invalid_argument("starts must be distinct");
        }
        if (max_steps == 0) {
            std::memcpy(trace, starts, count * sizeof(int32_t));
            *trace_length = 1;
            return 0;
        }
        std::vector<uint8_t> grids(cells * count);
        for (size_t agent = 0; agent < count; ++agent)
            std::memcpy(grids.data() + agent * cells, grid, cells);
        std::vector<double> distances(cells * count);
        char detail[512]{};
        if (pibt_distances(height, width, agents, grids.data(),
                           reinterpret_cast<const int *>(goals), nullptr,
                           distances.data(), detail, sizeof(detail)))
            throw std::runtime_error(detail);
        for (double &distance : distances) {
            if (!std::isfinite(distance)) distance = static_cast<double>(cells);
        }
        std::vector<int> owners(cells, agents), preferred(count, -1);
        std::vector<int> steps(static_cast<size_t>(max_steps) * count);
        Random state;
        std::memcpy(&state, rng, sizeof(state));
        int64_t metrics[5]{};
        if (pibt_rollout(height, width, agents, 0, 1, max_steps,
                         grid, owners.data(), distances.data(),
                         reinterpret_cast<const int *>(starts),
                         reinterpret_cast<const int *>(goals), preferred.data(),
                         &state, steps.data(), metrics, detail, sizeof(detail)))
            throw std::runtime_error(detail);
        if (metrics[0] < 0 || metrics[0] > max_steps)
            throw std::runtime_error("invalid PIBT rollout length");
        const size_t ticks = static_cast<size_t>(metrics[0]);
        std::memcpy(trace, starts, count * sizeof(int32_t));
        std::memcpy(trace + count, steps.data(), ticks * count * sizeof(int32_t));
        std::memcpy(rng, &state, sizeof(state));
        *trace_length = ticks + 1;
        return 0;
    } catch (const std::exception &exception) {
        if (error && error_capacity)
            std::snprintf(error, error_capacity, "%s", exception.what());
        return -1;
    }
}
