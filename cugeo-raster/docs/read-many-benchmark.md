<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Same-dataset `read_many` benchmark

`benchmarks/benchmark_read_many.py` measures one native 64-window
same-dataset `read_many_into` submission on the host batch reader. The default
workload is 64 distinct deterministic windows, seed 20260913, 512-square.
`--window-size` changes the square size. `--duplicate-windows` selects a
separate source-sharing lane with 32 distinct windows submitted twice under
different IDs.

```console
cargo build --release --locked
taskset -c 0-15 env PYTHONPATH=. CUGEO_RASTER_LIBRARY=target/release/libcugeo_raster.so \
  python3 benchmarks/benchmark_read_many.py \
  benchmarks/data/generated/sentinel2_bgr_u16_10980x10980_tiled_uncompressed.tif \
  --window-size 128 --iterations 31 --warmup 5 --max-workers 8 \
  --cargo-profile release --cargo-features default \
  --output /tmp/read-many-128.json
```

Without `--output` the JSON report goes to stdout. The benchmark runs on any
tree; it records the revision, dirty state, and a source-state hash rather than
refusing to run.

## What is timed

The script allocates all 64 destination arrays before planning, constructs one
immutable plan outside the execution timing, and reuses both for every run.
An instrumentation shim asserts that each `read_many_into` invocation crosses
the batch C ABI exactly once. It neither creates a Python thread pool nor times
destination allocation, plan construction, the correctness oracle, capacity
checks, or output hashing.

`--max-workers` selects the native plan's bounded worker ceiling; zero requests
the native default. The plan and every execution receipt report the resolved
and actual native worker counts. Keep the selected count fixed when comparing
runs.

The first measurement is the first batch execution for that source and plan in
the process. It is not a storage-cold claim: the prior oracle may warm OS pages.
Steady state means the same source, plan, and destination objects after that
execution and the requested untimed warmups. Native receipts expose byte,
syscall, cache, subbatch, and planned memory counters plus storage-read,
decode/endian/predictor, and scatter/conversion clocks. The harness requires
those clocks to be nonnegative and their sum to fit within caller-visible
execution time, with a 100-microsecond cross-runtime clock allowance.

The scalar comparator (`--no-scalar-comparator` disables it) runs a 64-call
`read_into` loop on the same source and process after the batch lane. It uses
separate caller outputs with the same physical packing as the batch outputs.
Its median over the batch median is reported as
`comparator.median_scalar_over_batch_ratio`. Execution order and page-cache
state make it a descriptive comparison, not a speedup claim.

## Correctness and memory

GDAL's GTiff driver reads the same native-band windows as an external
benchmark-only oracle, and every output must match it exactly before
steady-state timings are collected. GDAL is not a cugeo-raster runtime backend,
dependency, or fallback; a missing GDAL Python binding stops the benchmark. A
plan at the reported `minimum_required_bytes` must execute and match the
oracle, and planning one byte below must reject without changing any
sentinel-filled destination.

The parent also launches one fresh execution-only child with the same library,
fixture, requests, destinations, plan policy, and worker ceiling. The child
does not import GDAL or run the oracle, comparator, or fingerprinting. It
records current RSS and `ru_maxrss` at import, source-open, output-allocation,
plan, and post-execution boundaries. Requested-capacity categories separately
record caller outputs, payload arena, schedule/workspace/I/O scratch, worker
stacks, queues, cache state, and C-call marshalling allocations.

The report also records CPU affinity and cpufreq/turbo configuration before
and after timing, with `control_status` stating whether they were known and
stable. Compare runs only when those match.

## Recorded results

A controlled release build at revision
`96842c99dff0389d86690df7cbdca5306cd09654` measured the distinct 64-window
lanes on the 10980-square fixture against the earlier fastest scalar cugeo-raster
rates:

| 64-window lane | Multiple over the earlier scalar rate |
| --- | ---: |
| 128-square | 4.654x |
| 512-square | 4.273x |

These are dated observations; rerun the benchmark for current numbers.
