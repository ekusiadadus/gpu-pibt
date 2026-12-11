# GPU PIBT

A CUDA implementation of Priority Inheritance with Backtracking (PIBT) for
multi-agent path finding on four-connected grids. CUDA computes distance
fields and executes candidate ranking, priority inheritance, and backtracking.
For an unweighted solve, CUDA advances the entire trajectory, including
priority updates and stopping at the goal. Python returns the joint path.
Custom Python scoring, directed guidance and cooperative deadlines use
step-by-step execution.

The standard mode targets step-for-step compatibility with the authors'
[public pypibt implementation](https://github.com/Kei18/pypibt).
Distance jobs run in parallel. Each round applies reservations in priority
order on the device to preserve seeded tie-breaking and backtracking.
The CUDA random generator preserves NumPy PCG64's state across rounds.

## Install

### Python

On Linux x86-64 (including WSL2), install the prebuilt wheel into a Python
3.11+ environment with access to an NVIDIA GPU and a CUDA 12.4-compatible driver.

```sh
python -m pip install --only-binary=gpu-pibt gpu-pibt==0.1.0
```

The distribution name is `gpu-pibt` and the import name is `gpu_pibt`.
The wheel includes the native planner. Source builds require CMake 3.24+,
a C++17 compiler and the CUDA Toolkit with `nvcc` on PATH.

### C, C++ and CUDA

Download `gpu-pibt-0.1.0-linux-x86_64-cuda12.tar.gz` from the
[release assets](https://github.com/ekusiadadus/gpu-pibt/releases/tag/v0.1.0).
Extract the SDK and pass its directory to CMake as a package prefix.

```sh
tar -xzf gpu-pibt-0.1.0-linux-x86_64-cuda12.tar.gz
cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/gpu-pibt-0.1.0-linux-x86_64-cuda12"
cmake --build build
```

In the consuming project's `CMakeLists.txt`, link the exported target:

```cmake
find_package(gpu_pibt 0.1 CONFIG REQUIRED)
target_link_libraries(my_planner PRIVATE gpu_pibt::gpu_pibt)
```

Include `<gpu_pibt/gpu_pibt.h>` from host C, C++ or a CUDA translation unit.
The public C function `gpu_pibt_solve_unweighted` computes distance fields
and returns a joint path in caller-owned host buffers. The
[native example](https://github.com/ekusiadadus/gpu-pibt/blob/v0.1.0/examples/native.c)
shows the grid layout, RNG initialization and output sizing. Python also
exposes incremental planning, scoring callbacks and multi-seed search.

## Build from a checkout

Use Linux with an NVIDIA GPU, a CUDA Toolkit with `nvcc`, a C++17 host
compiler, and Python 3.12. The commands below run from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make
```

The default build targets the visible GPU. For an RTX 2060 with the toolkit
installed outside PATH, use
`make NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_75`.
Use `make clean` before rebuilding for another architecture.

## Use

A grid is a NumPy Boolean array where `True` means passable. Positions are
`(row, column)` tuples. Supply one goal per agent and distinct start cells.

```python
import numpy as np

from gpu_pibt import CudaPIBT, warm_up

warm_up()
grid = np.ones((5, 7), dtype=bool)
starts = [(0, 0), (4, 6)]
goals = [(4, 6), (0, 0)]
solver = CudaPIBT(grid, starts, goals, seed=42)
trace = solver.run(max_timestep=100)
reached = trace[-1] == goals
```

`step(positions, priorities)` returns one joint move. Keep the same solver
across calls to retain its random state. `run` initializes priorities
from distances, updates them after every move, and returns the initial
configuration followed by the computed steps. Check the final configuration
to detect a solve that reached its step limit.

Use `physical=True` to reject cycles in the occupancy dependencies. That mode
also supports exclusive cells, whose owners can enter while other agents
may wait on them or leave. Optional directed guidance changes the
distance and candidate costs. `preferred` breaks equal-cost ties, and an
optional `score(agent, cell)` supplies ordered costs for candidates.
For timed callers, `deadline` is an absolute `time.monotonic()` value.
Call `warm_up()` before the first timed solve. The `gpu_pibt` logger emits
debug timing for warmup, distance construction, and joint steps.

## Route quality

`run` follows one seeded trajectory. `run_best` evaluates the current RNG
state and additional seeds in parallel on the GPU. For short portfolios it
returns the winning trace in one pass. Large requests score bounded batches
and replay the winner. Only the winner advances the solver's RNG and
rejection counter.

```python
solver = CudaPIBT(grid, starts, goals, seed=0)
trace = solver.run_best(100, seeds=range(1, 8), objective="sum_of_costs")
```

For completed routes, `sum_of_costs` minimizes the sum of the agents'
final arrival times and breaks ties by makespan. An agent that leaves its
goal and later returns has its arrival counted at the final return.
`objective="makespan"` prioritizes the time when all agents reach their goals.
For partial paths, both modes first minimize the number of unfinished agents,
then the sum of their remaining grid distances. Exact ties retain the earliest
candidate. These objectives select the best of the supplied candidates.
Portfolio search supports unweighted standard and physical planning.

## Concurrent and incremental planning

Use one session per independent planning problem. Its snapshot contains the
tick, positions, priorities, PCG64 state and exclusive-cell rejection count.

```python
from gpu_pibt.session import PlanningSession

session = PlanningSession(grid, starts, goals, seed=42, physical=True)
saved = session.snapshot()
first = session.advance()
session.restore(saved)
assert session.advance() == first
```

Calls on one solver serialize access to its state. Concurrent advances on one
session commit one tick each. A failed advance rolls back the session.
Snapshots support replay on the originating session with the same grid,
goals and scoring configuration. Independent instances use separate CUDA
streams and can run on separate Python threads beside model inference on the
same GPU. Use `snapshot()` for a consistent read across fields. Each host
call waits for its planning result. The planner uses ordinary CUDA launches.

## Compare with the public implementation

```sh
.venv/bin/python -m pip install -r requirements-test.txt
make reference
make test PYTHON=.venv/bin/python
```

`make reference` fetches a pinned checkout of public pypibt at
`a3c97f60413c6619a29a5022969896bc54877edc`. It provides both the CPU oracle
and the upstream Moving AI map and scenario. The test run thereafter works
offline and requires a real CUDA device. The library itself needs NumPy
and the native CUDA build.

The differential suite covers the following cases.

- Every two-agent start/goal assignment on small corridor and square grids.
- Complete trajectories on the public benchmark for up to 200 agents.
- Exact seeded moves, priorities, and PCG64 state over 900 randomized
  standard steps, plus non-square grids, duplicate goals and disconnected goals.
- Every queried distance on rectangular, strided, blocked and single-cell
  grids, with a separate Dijkstra oracle for weighted fields.
- Another 900 randomized steps against an independent CPU oracle for
  acyclic moves, directional guidance, exclusive cells, scoring and ties.
- A 9,000-agent inheritance chain spanning multiple kernel launches.
- Deadline behavior, distance-cache reuse, and independent solver instances on
  multiple threads.
- Portfolio winners under both objectives, complete and partial paths, exact
  ties, and continuation from an existing RNG state.
- Same-session concurrent ticks, deterministic snapshot replay and rollback
  after a failed advance.

Standard-mode assertions compare positions and PCG64 state exactly. To run
the timing and quality benchmark or compare against an additional CPU
implementation with the same physical-planner contract, use:

```sh
PYTHONPATH=.:.reference/pypibt/src .venv/bin/python -m benchmarks.planning
PYTHONPATH=.:.reference/pypibt/src:/path/to/reference .venv/bin/python \
    -m benchmarks.compare_reference reference_module:create_solver
```

The timing benchmark reports fresh solve times including distance construction
and returning all positions to Python. It excludes one warmup per configuration
and verifies the entire seeded path and final PCG64 state against the CPU
implementation. The external comparison checks every joint move, RNG state
and cumulative rejection count.

To measure model inference alongside planning, pass a factory that loads your
model on the planner's GPU and returns a zero-argument inference function.
The function should synchronize its own CUDA stream before returning. The
benchmark alternates inference alone and inference under the requested
planning rate, and reports forward-pass p50/p95 and solve latency.

```sh
PYTHONPATH=.:.reference/pypibt/src:/path/to/model .venv/bin/python \
    -m benchmarks.coexistence model_module:create_inference --agents 200 --hz 3
```

## Measured performance

### CPU and CUDA planning

For 200 agents, CUDA generated the complete 53-step path **7.31× faster**
than the pinned Python `pypibt` reference on WSL2 and **15.22× faster** on
the L4 host. Both planners produced identical paths and final PCG64 states
at every fleet size tested.

The table shows median milliseconds per fresh solve over five trials after
warmup. Each trial used seed 0, the first N agents from
`random-32-32-10-random-1.scen`, a limit of 500 steps and no inference
workload. Timings include building distance tables and returning the complete
path to Python. Each speedup uses the CPU on the same host.

| Agents | Ryzen 9 3900X (ms) | RTX 2060 SUPER (ms) | WSL2 speedup | Xeon (ms) | L4 (ms) | Linux speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 10.048 | 6.651 | 1.51× | 15.819 | 3.678 | 4.30× |
| 32 | 36.135 | 9.897 | 3.65× | 58.455 | 5.952 | 9.82× |
| 100 | 115.794 | 19.613 | 5.90× | 183.228 | 14.395 | 12.73× |
| 200 | 210.764 | 28.846 | 7.31× | 342.811 | 22.523 | 15.22× |

For callers that reuse distance tables and request one joint move at a time,
warm `step()` latency has a different crossover. On WSL2, CPU and CUDA took
0.041 and 0.320 ms at 8 agents, 0.536 and 0.574 ms at 100 agents, and
1.111 and 0.880 ms at 200 agents. On the L4 host, a warm 200-agent step
took 1.789 ms on CPU and 0.673 ms on GPU.

### Route quality

On the 100-agent problem, exploring seeds 0 through 7 reduced the sum of
final arrival times from 3,220 to 3,176 and the makespan from 62 to 54.
On the 200-agent problem, minimizing the sum reduced it from 6,916 to
6,913 while increasing makespan from 53 to 55. Choose the objective that
matches how the routes will be used.

### Planning alongside model inference

A trained 199k-parameter PyTorch CNN/graph policy ran continuously on the
RTX 2060 SUPER with fixed synthetic inputs. A separate Python thread timed
each forward pass through CUDA stream synchronization. Planning requested
one fresh 200-agent path three times per second. Each condition ran for
three four-second trials. Latency columns give the median of the three
per-trial percentiles. The last column shows the observed completion counts
against a target of 12 per trial.

| Comparison | Planner | Solve p50 (ms) | Inference p95 (ms) | Plans per trial |
| --- | --- | ---: | ---: | ---: |
| A | Inference alone | — | 7.14 | 0 |
| A | CPU, same process | 322.8 | 338.49 | 12 |
| A | CUDA, same process | 38.0 | 8.15 | 12 |
| B | CPU, separate process | 368.1 | 5.75 | 5–9 |
| B | CUDA, same process | 39.7 | 7.31 | 12 |

Comparison A ran planning and inference on different threads in one Python
process. Comparison B gave CPU planning a persistent worker process and
returned the whole path and RNG state to the parent. This brought inference
p95 down to 5.8 ms, but the CPU worker completed only 5–9 of the requested
12 plans. CUDA completed all 12 in every trial of both comparisons.

With continuous CUDA planning, inference p95 was 12.99 ms in a separate
three-second-per-trial saturation test.

The 137-test suite passed on both GPUs with CUDA Toolkit 12.4 builds. Actual
throughput and latency depend on the map, number of agents, host, model and
request rate.

## License

GPU PIBT is available under the [MIT License](LICENSE). See [third-party
attribution](NOTICE.md) for the CPU reference, random generator and test data.
