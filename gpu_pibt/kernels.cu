#include <cuda_runtime.h>
#include <math_constants.h>

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <stdexcept>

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

__device__ void push(
    int agent, Step &step, Frame *stack, int *active, const Candidate *candidates
) {
    Frame &frame = stack[step.depth++];
    frame.agent = agent;
    frame.next = 0;
    frame.count = 0;
    active[agent] = 1;
    const Candidate *row = candidates + static_cast<size_t>(agent) * 5;
    while (frame.count < 5 && row[frame.count].cell >= 0) {
        frame.choices[frame.count] = frame.count;
        ++frame.count;
    }
    for (int i = frame.count - 1; i > 0; --i) {
        int j = step.rng.interval(i);
        int choice = frame.choices[i];
        frame.choices[i] = frame.choices[j];
        frame.choices[j] = choice;
    }
    // Insertion sort is stable, so exact ties retain the shuffled order.
    for (int i = 1; i < frame.count; ++i) {
        int choice = frame.choices[i];
        const Candidate &candidate = row[choice];
        int j = i;
        while (j > 0) {
            const Candidate &previous = row[frame.choices[j - 1]];
            if (!(candidate.cost < previous.cost ||
                  (candidate.cost == previous.cost &&
                   candidate.nonpreferred < previous.nonpreferred))) {
                break;
            }
            frame.choices[j] = frame.choices[j - 1];
            --j;
        }
        frame.choices[j] = choice;
    }
}

__global__ void plan_step(
    int cells, int agents, bool acyclic, bool initialize, const int *starts,
    const int *order, const int *owners, const Candidate *candidates,
    int *occupied, int *reserved, int *assigned, int *active, Frame *stack, Step *state
) {
    // One ordered inheritance chain. Reordering these writes changes seeded PIBT.
    Step &step = *state;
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
    // Bound each launch, so the caller can check a cooperative deadline.
    for (int operation = 0; operation < 8192; ++operation) {
        if (step.depth == 0) {
            if (step.root == agents) {
                step.finished = 1;
                return;
            }
            int agent = order[step.root++];
            if (assigned[agent] == -1) {
                push(agent, step, stack, active, candidates);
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
            push(occupant, step, stack, active, candidates);
        } else {
            while (step.depth > 0) {
                active[stack[--step.depth].agent] = 0;
            }
        }
    }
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
        Device<double> distances(cells * count), scratch(cells * count);
        grid.upload(grids, stream);
        goal.upload(goals, stream);
        if (weights) {
            weight.upload(weights, stream);
        }
        distance_tables<<<count, 128, 0, stream.value>>>(
            height, width, grid.data, goal.data, weights ? weight.data : nullptr,
            distances.data, scratch.data
        );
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
                owner.data, candidate.data, occupied.data, reserved.data, assigned.data,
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
