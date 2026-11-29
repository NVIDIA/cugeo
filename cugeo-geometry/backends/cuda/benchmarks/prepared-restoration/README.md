<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

Prepared-index restoration experiment
=====================================

This directory holds an A/B experiment: does restoring a prepared region
session from files beat reading, decoding and preparing its source again? It
adds no public interface, export, persisted format or production path. The
probe is a proof client (`cugeo_geometry_cuda_preparation_query_target`): it links the SDK's
compilation of `src/runtime/query.cu`, reaches its private session through
`src/runtime/query_internal.h`, restores into that session, and answers
queries with the production kernels.

Three paths open the same immutable source and publish a session that
`cugeo_geometry_cuda_rt_execute_counts_stream` queries:

- `rebuild`: read the source WKB table, upload it, decode it with the
  production decoder (`src/io/wkb_decode.h`), and prepare it with
  `cugeo_geometry_cuda::preparation::prepare_device`, sampling keys the way the provider does.
- `index`: read and decode the source as `rebuild` does, then read the index
  sections (bounds, tree, order, groups, codes, edges, part bounds, coverage),
  fill the session from them and from the decoded geometry, and bind the two.
- `image`: read every section, geometry included, and fill the session from
  them alone; the source is not read.

Every section is an Arrow IPC file of one column (`arrow_ipc.hpp`), next to a
`binding.arrow` that records the following:

- the preparation layout: a SHA-256 of the session and preparation sources,
  taken at configure time
- the source identity: the owner's source digest mixed with the row domain
- the shape
- a digest of each section
- `binding`: a digest of every other value, with its name

A restore rejects an artifact before it publishes a session when any of these
holds:

| Rejected artifact | Status |
| --- | --- |
| Its `binding` digest differs from its values | 1 |
| Its layout or identity differs from the expected ones | 6 |
| In `index`, the decoded geometry, keys or row order differ from those the index was built over | 6 |
| Its shape overflows, or differs from a persisted section's type or length; checked before device memory is reserved | 1 |
| A section is malformed or corrupt | 1 |

Export refuses, with status 5, a session that holds a part Y directory or
selected-row lineage. The digests check integrity; they are not a defense
against a deliberate forgery.

## Commands

The probe is `cugeo_geometry_cuda_preparation_restoration` in the build directory.

| Command | Does |
| --- | --- |
| `fixture DIR REGIONS POINTS` | Writes `source/` (regions, points, owner record) and `artifacts/<domain>/{index,image}` for the domains `full`, `reordered` (rows reversed) and `selected` (rows whose number modulo 3 is not 1, shuffled). |
| `check DIR` | Requires identical grouped-count rows from every path and domain and writes them to `rows/`. Then requires each tampered, mismatched or oversized artifact in its list to be rejected with its status, export of a session with a part Y directory to be refused, and the Arrow reader to refuse a big-endian file, a misaligned buffer and an element count whose byte size overflows. |
| `sample DIR PATH CACHE N` | One process: sets each file it reads to `cold` (dropped from the page cache) or `warm` (resident), verifies that state with `mincore`, then opens the `full` domain N times. The first open carries the process's CUDA setup and pinned staging allocation. |
| `bench DIR ROUNDS N CACHES` | Runs fresh `sample` processes for each cache state, rotating the path order every round, and prints `SUMMARY` lines: median, minimum, maximum and count per path, cache, first or later open, and field. It fails unless every sample returns the same rows. |
| `smoke DIR` | `fixture DIR 400 3000`, then `check DIR`. |
| `benchmark DIR REGIONS POINTS ROUNDS N CACHES` | `fixture`, then `bench`, after printing `CTEST_FULL_OUTPUT` so that ctest keeps the whole output of a passing run. |

The ctests are:

- `preparation_restoration_smoke`, and its `_memcheck`, `_initcheck` and
  `_synccheck` variants (`tier:nightly`)
- `preparation_restoration_benchmark` (`tier:on-demand`): `benchmark` with
  `CUGEO_GEOMETRY_CUDA_RESTORATION_BENCH_REGIONS` regions and 200,000 points, over 5
  rounds of 4 opens, cold and warm

## Fields

Times are host wall milliseconds. Each phase ends with a stream
synchronization.

| Field | Path | Measures |
| --- | --- | --- |
| `read` | all | POSIX reads of every file into pinned staging |
| `stage` | all | growth of that staging, part of `read` |
| `parse` | all | Arrow parsing and gathering of the domain's rows |
| `upload` | `rebuild`, `index` | H2D of the source |
| `decode` | `rebuild`, `index` | WKB decoding |
| `build` | `rebuild` | preparation |
| `fill` | `index`, `image` | H2D of the persisted sections; for `index`, also projecting and copying the decoded geometry |
| `bind` | `index`, `image` | digests of the geometry sections |
| `verify` | `index`, `image` | digests of the index sections |
| `total` | all | from the first read to the published session |
| `query` | all | timed apart from `total` |

`fill` includes the reservation of the session arena, and `upload` and
`decode` include those of the decode arenas. Only `total` times the binding and
shape checks, the setup of the digest scratch, and the release of the decode
arenas.

The size fields are in bytes:

- `bytes_read`: the bytes read from files
- `retained`: the session's arenas
- `owned_peak`: the device bytes the open owns at its peak: the decode arenas
  plus the session and digest scratch, or plus the preparation's planned peak
- `device_used`: the device's used memory after the open
- `maxrss_kb`: the process's peak resident memory

Reads are sequential POSIX reads that do not overlap H2D. GPUDirect Storage is
not used.
