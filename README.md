# GPU PIBT

A CUDA implementation of Priority Inheritance with Backtracking (PIBT) for
multi-agent path finding on four-connected grids. CUDA computes distance
fields and executes candidate ranking, priority inheritance, and backtracking.
Python manages the solve loop, priorities, and optional scoring callbacks.

The standard mode targets step-for-step compatibility with the authors'
[public pypibt implementation](https://github.com/Kei18/pypibt).
Distance jobs run in parallel. Each round applies reservations in priority
order on the device to preserve seeded tie-breaking and backtracking.
The CUDA random generator preserves NumPy PCG64's state across rounds.

## Build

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

All 112 tests passed on a GeForce RTX 2060 with CUDA Toolkit 12.4 and NumPy
2.4.2. Standard-mode assertions compare positions and PCG64 state exactly.

## License

GPU PIBT is available under the [MIT License](LICENSE). See [third-party
attribution](NOTICE.md) for the CPU reference, random generator and test data.
