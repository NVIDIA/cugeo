<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Candidate cost rows

`rows.parquet` holds the measured rows of the region-pair candidate
strategies: one row per timed cursor of `cugeo_geometry_cuda_candidate_cost_rows`
(`../candidate_cost_rows.cpp`), with its run's driver attributes, measured
device-to-device copy bandwidth (null in rows of runs that did not record
it), build identity, allocator configuration, commit and isolation. A shape
name ending in `/d<K>` names a reseeded corpus of the same grid.

`allocators` is the configuration the run's context was created under
(`--allocators`): `none`, no allocator, or `pooled-device`, a device
allocator on a private pool per context, with no pinned allocator. The
pool has the properties cugeo-geometry-cudf gives its per-device pool; its reserve
is trimmed to its live allocations before each cold row, untimed, and the
pool is trimmed to zero and destroyed when the context is released.
`contracts/candidate-index-selection.md` states why the rule is graded on
it. Rows recorded before runs
named their configuration were timed with no allocator and carry `none`.
`free_bytes` is the driver's free device memory before the cursor; under
`pooled-device` it leaves out the pool's unlent reserve, which the provider
counts as free.

`tools/candidate_cost_rows.py` is its only writer: `ingest` appends the rows
of recorded logs. `check` scores the ST_DWithin build rule of
`src/index/selection.h`, `q * alpha >= n`, against the rows' BVH and packed
STR times. It reports, for each allocator configuration, device, operation
and regime, the summed time under the rule over the faster strategy's and
the worst cell's ratio with its shape. It grades only `pooled-device` rows,
because the rule is graded on what the default production host pays, and fails when
a device's cold ST_DWithin or warm summed ratio there exceeds its bound, or
when the rows hold no `pooled-device` cell it gates. To check a change that
may move the crossing, run `index_candidate_cost_rows_crossing`, which runs
under `pooled-device`, on the devices it may move, ingest its JUnit report,
and run `check`. `packed_str_build_alpha` was fitted on the
`pooled-device` rows of the RTX 6000 Ada and the GB10, so `check` passing
on those rows is in-sample. The `pooled-device` crossing rows of the GB300
MIG 1g.31gb, the L40, the A30, the A16 and Thor are out of sample.
`contracts/candidate-index-selection.md` states the fit. The tool's
docstring states the cells, the bounds and the refusals;
`contracts/candidate-index-selection.md` states the rule.
