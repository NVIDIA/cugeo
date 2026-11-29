<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Velox/cuDF capability checkpoint — 2026-10-05

The V0–V5 usable-composition milestone of the Velox integration was measured in a development checkout. The results record that checkpoint. This is a development checkpoint; qualification and production approval remain open.

The [sealed receipt](../../build/velox-cudf-capability/attempt-1/receipt.md) retains exact commands, source/dependency identities, tested binaries, logs, failures, profiles and independent reviews. The separate documentation commit references this implementation; historical receipts retain their original source identities.

## What works

| Plan gate | Implemented and tested behavior |
| --- | --- |
| V0 | Isolated Velox/cuDF closure; ordinary GPU Values/filter/group/sort; custom GPU delivery, explicit host boundaries and fallback checks |
| V1 | Inner Point/Polygon Within, generalized typed carried columns and wide IDs, one resident SDK index, bounded leased pair pages and device gathers |
| V2 | Area, Centroid, Distance, XMin, NPoints and scalar-radius DWithin; demanded-row guards, NULL/empty/error behavior; centroid WKB consumed by another spatial call; shared SQL/native selection parity |
| V3 | Projected connector Parquet with shared GeoParquet metadata; explicit/inserted plan parity; file Within aggregation, distance/TopK and geometry composition; inner hash residuals and ordinary left-join scalar placements |
| V4 | Bounded probe/result state, controlled build/query limits, charged resources and ownership gauges, dense fanout, million-row fixtures, concurrent tasks/four scalar drivers, cancellation/refusal/immediate retry |
| V5 | Clean committed source and exact dependency/archive review; required component matrix with failures disclosed; correctness before timing; raw first/seven-subsequent samples and separate profiles; retained 18-test binary replay |

Rust owns canonical meaning and selection, libcudf owns table operations, and the standalone CUDA SDK owns geometry and indexes. The adapter has **3,354 handwritten production lines**. Operation-driver totals are 328 join, 129 function and 53 pass-through lines. Layer direction, ownership and size rules are enforced by the manifest/checker and CI. Shared metadata is a separate 462-line production component.

The current contract is planar XY with declared Point/Polygon WKB and admitted primitive carried columns. Spatial joins use one driver and one resident build; scalar pipelines support four drivers. Geometry/pair payloads stay on device between spatial and ordinary GPU operators. Unsupported meaning, missing capability and resource refusals remain explicit.

## Validation

| Check | Result | Limit |
| --- | --- | --- |
| Adapter component matrix | 18/18 passed | Saved binaries also pass all 18 after runtime retention |
| Added small pair controls | 8/8 passed | Exact occurrence bags at ≤64 rows; larger performance fixtures validate exact counts |
| Current focused sanitizers | 15/15 passed | 12 checks on unchanged executables plus 3 on rebuilt benchmark; zero reported errors/leaks in this selected zero-reserve scope |
| Selected PostGIS profile | Independent exact-input reference passed | PostgreSQL 17.5/PostGIS 3.5.2; explicit native-leaf demand masks; transitive through compiled GPU assertions |
| Standalone SDK | 252/252 passed, including 63 sanitizer checks | Original aggregate receipt's two bookkeeping exceptions and missing historical sanitizer-engine inventory are preserved |
| Wider native component | 310/311 passed | Real direct-I/O spill wrong-byte failure remains failed; this resident Velox path does not use that store |
| CPU | 1,052 Rust, 915 Python and 41 descriptor tests passed | 154 Rust live tests ignored; one Python skip; original preflight/documentation bookkeeping disclosed |

The direct [PostGIS reference receipt](../../build/velox-cudf-capability/attempt-1/evidence/postgis-profile-oracle-1/receipt.json) retains SQL, typed expected/observed values, demanded errors and input identities. It confirms the exact vectors asserted by the saved GPU tests; it does not claim a newly emitted GPU result dataset or arbitrary eager nested WKB SQL semantics. The isolated ARM64 reference uses GEOS 3.14.1 and PROJ 9.8.1, with exact runtime identities retained.

The checkpoint contains the complete committed source archive, actual isolated dependency source snapshots, public installed header snapshot, exact runtime payloads and raw evidence. Object trees, Cargo targets and dependency build caches are excluded. The [replay recipe](../../build/velox-cudf-capability/attempt-1/replay/README.md) records ARM64/SM103, driver, host ABI and Python/tool prerequisites. Adapter and native cuDF images remain separate processes.

## Performance observations

Correctness passed before timing. Each series contains one first query and seven subsequent queries; every query prepares a fresh index. Process startup is excluded. Profiled runs are separate from latency samples.

| One-million-row Velox query configuration | Subsequent median | Charged device peak |
| --- | ---: | ---: |
| 4,096-row batch/page, zero pinned reserve | 673.021 ms | 755,968 bytes |
| 4,096-row batch/page, 1 MiB pinned reserve | 250.712 ms | 755,968 bytes |
| 65,536-row batch/page, 1 MiB pinned reserve | 31.720 ms | 11,942,656 bytes |

The combined configuration ratio is **21.22× for the same query**, with a larger bounded device working set. Defaults were retained. The pinned reserve is process global, outside the query device charge, and its maximum allows fallback allocations. Earlier pooled memcheck retained 1,048,840 bytes, so these timings do not establish leak-free pooled teardown.

The three lanes have different timers. Velox starts with packed host Values and excludes packing/registration; GPU Velox also excludes QueryCtx/budget binding and pinned-pool startup. Host Velox includes QueryCtx creation. Existing cuGeo includes SQL compilation and Parquet acquisition. No cross-lane acceleration ratio is claimed. The [full performance report](../../build/velox-cudf-capability/attempt-1/evidence/benchmark/final-performance-report-1.md) retains all samples and per-query CPU/GPU phase attribution for the Velox GPU lanes. Native profiles provide CPU-stage attribution and context-memory observations; they lack a per-query GPU envelope. Profiles point to allocation and host coordination as the dominant overhead in the measured 65,537-row Velox GPU configuration; they do not isolate the contribution of each cause.
