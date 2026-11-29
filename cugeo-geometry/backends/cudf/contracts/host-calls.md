<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Host calls of a warm query

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Host-call budget of a warm resident step (every implementation)

A small query's wall time is host calls to the CUDA driver, not kernels, so
the calls a query issues on the host are bounded. A *warm resident step* is a
SQL query over tables already resident on the device, the count of its rows
and the registration of its result as a table, after earlier identical steps
have run. Counted at the driver:

- A **wait** is a `cuStreamSynchronize`, `cuEventSynchronize` or
  `cuCtxSynchronize`.
- A **memset** is a `cuMemset*` that writes at least one byte. A zero-byte
  memset does no device work and is not counted.
- A **reading** is a `cuMemGetInfo`. One sizes each query and each
  registration (`cugeo_geometry_cuda_device_free_memory_get`); a WKB decode samples its
  baseline and peak; a registered scan sizes its room. Reporting a
  context's memory (`cugeo_geometry_cuda_context_get_memory_info`) reads none.

| Count | Budget per step | Measured |
| --- | --- | --- |
| waits | 50 | 45 |
| memsets | 12 | 10 |
| readings | 6 | 5 |

The budget is a regression bound, not an exact count: it sits above the
measured value so that one needed call does not break an unrelated change,
and below the count of a step that waits, clears or reads per row, per page
or per operator. A count that grows with the rows or pages of a step is a
defect whatever the budget. A change that needs more than the budget argues
the calls and raises the figure here, with the new measurement, in the same
change; a change that lowers a count lowers the measured value and leaves the
budget. The measured values are one semi-join step over the device-export
fixtures, GB300, libcudf 26.10.02.

Enforced by `QueryCudaCalls` (`tests/test_cugeo.py`), which counts through
the preloaded `tests/support/cuda_call_counts.cpp` in a child process.
