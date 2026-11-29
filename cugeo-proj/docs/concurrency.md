<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Concurrency ownership

## Host PROJ execution

Each `Plan` owns its PROJ executors and protects them with a mutex. A shared
`Plan` is safe for concurrent host calls. Those calls serialize at the plan's
executor boundary.

A large host transform on a projection plan splits its rows across threads.
The calling thread transforms one contiguous part. Helper threads transform
the other parts. Each thread uses its own PROJ executor, cloned from the plan's
executor with `proj_clone`. Each thread also uses its own PROJ context, cloned
from the plan's context with `proj_context_clone`. The clone keeps the search
paths, database, and network settings. Row results do not depend on the thread
count.

A host transform of a three-dimensional pair follows the same rules. It clones
its PROJ operation and context for each thread in the same way.

- `CUGEO_PROJ_HOST_THREADS` sets the maximum number of threads for one host
  transform, including the calling thread. The default is 4. Set it to 1 to use
  only the calling thread.
- The limit never exceeds the number of cores available to the process.
- A transform uses one thread for each 16,384 rows, up to the limit. A
  transform of fewer than 32,768 rows uses only the calling thread.
- Helper threads come from one process-wide budget of the limit minus one. A
  transform that finds the budget in use runs with fewer helpers. Callers that
  already transform on many threads therefore do not multiply the thread count.
- Helper threads exist only during a transform. The cloned PROJ executors stay
  with the plan for later transforms, so a plan holds at most the limit of
  executors.
- The value is read once per process. A value that is not a positive integer
  makes plan creation fail with an invalid-argument error.
- `explain()` reports the limit as `host_thread_limit`.

A consumer that needs parallel host throughput across independent calls can
create one public `Transformer` per worker. Each transformer then owns an
independent plan and PROJ executors.

There is no caller-owned host execution-context API; the per-worker
transformer pattern is the ownership choice.

Typed geocentric host execution uses a separate ownership rule. Each host
thread retains one PROJ executor set for each registered geocentric profile and
direction that it uses. Calls on different threads do not share or lock those
executors. Thread teardown releases the retained state. This preserves the C
application binary interface while avoiding repeated PROJ planning for small
batches and avoiding a process-wide serialization point.

Measure shared and per-worker throughput with:

```bash
CUGEO_PROJ_LIBRARY=/path/to/libcugeo_proj.so PYTHONPATH=. \
  .venv/bin/python tools/benchmark_host_concurrency.py
```

## OpenUSD authoring

OpenUSD authoring uses one process-wide authoring mutex. Device setup,
projection, representation packing, device-to-host staging, authoring queue
wait, authoring, file save, publication, durability, and total time have
separate timing fields in `PointTileResult`.

The lock serializes authoring across the process because OpenUSD authoring is
not shown to be safe to run concurrently here. Narrowing it needs a
demonstration of OpenUSD thread safety and a measured contention reduction
using those timing fields.
