<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-cudf stage contracts

These contracts specify what a planner may emit, what cugeo-geometry-cudf computes
and what it refuses. Each topic names the enforcing implementation. Code
paths are relative to `cugeo-geometry/`, except unprefixed `src/` and `tests/`
paths, which are relative to `backends/cudf/`.

The [public C header](../include/cugeo/geometry/cudf/api.h)
specifies the program records. [Statuses and refusals](statuses.md) apply
across stages; [status-classes.toml](status-classes.toml) owns their classification.

## Stage semantics

| Stage | Contract |
| --- | --- |
| UNIT (`CUGEO_GEOMETRY_CUDF_IMPL_UNIT`) | [unit](unit.md) |
| EQUI_JOIN (`CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN`) | [equi-join](equi-join.md) |
| SEMI and ANTI joins (EQUI_JOIN and SPATIAL_JOIN) | [semi-anti-joins](semi-anti-joins.md) |
| SPATIAL_JOIN region reduction (a REDUCE strategy) | [region-reduction](region-reduction.md) |
| FILTER region point count (a REDUCE strategy) | [region-point-count](region-point-count.md) |
| KNN_JOIN (`CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN`) | [knn-join](knn-join.md) |
| Ordered Float8 AVERAGE (`CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8`) | [ordered-average](ordered-average.md) |
| Generic AGGREGATE state memory | [aggregate-state](aggregate-state.md) |
| ST_Union(geometry) aggregate (generic AGGREGATE) | [aggregate-state](aggregate-state.md#st_uniongeometry-aggregate-generic-aggregate) |
| ST_Envelope(ST_Collect(geometry)) (generic AGGREGATE) | [aggregate-state](aggregate-state.md#st_envelopest_collectgeometry-generic-aggregate) |
| ST_Collect(geometry) and its hull-members strategy (generic AGGREGATE) | [aggregate-state](aggregate-state.md#st_collectgeometry) |
| WINDOW (`CUGEO_GEOMETRY_CUDF_IMPL_WINDOW`) | [window](window.md) |
| LIMIT (`CUGEO_GEOMETRY_CUDF_IMPL_LIMIT`) | [limit](limit.md) |

## Shared contracts

| Topic | Contract |
| --- | --- |
| Expression evaluation: arithmetic, comparisons, geometry calls, NULL, CASE and temporal values | [expressions](expressions.md) |
| Geometry result encodings and ordinate preservation | [geometry-results](geometry-results.md) |
| Geometry across breakers, topology joins and distance evaluation | [carried-geometry](carried-geometry.md) |
| Ordinary FileGDB vector sources and independent corpus | [filegdb](filegdb.md) |
| Per-column decode families, streaming and partitioning | [geometry-inputs](geometry-inputs.md) |
| Clean local GeoPackage feature layers, CRS and source ownership | [geopackage](geopackage.md) |
| Local KML layers, fields, geometry and source ownership | [kml](kml.md) |
| Materialized stages and their consumers | [materialization](materialization.md) |
| Device memory limits, accounting, allocators and host staging | [device-memory](device-memory.md) |
| Driver waits, memsets and memory readings of a warm small query | [host-calls](host-calls.md) |
| Result-stream admission, batches, failures and delivery | [result-streams](result-streams.md) |

## Expression topics

- [Generic Float64 arithmetic (every implementation's expression evaluator)](expressions.md#generic-float64-arithmetic-every-implementations-expression-evaluator).
- [Per-row geometry functions (every implementation's expression evaluator)](expressions.md#per-row-geometry-functions-every-implementations-expression-evaluator).
- [Per-row overlays (every implementation's expression evaluator)](expressions.md#per-row-overlays-every-implementations-expression-evaluator).
- [EXTRACT and date_part (every implementation's expression evaluator)](expressions.md#extract-and-date_part-every-implementations-expression-evaluator).
- [Null-safe equality and typed NULL literals (every implementation's expression evaluator)](expressions.md#null-safe-equality-and-typed-null-literals-every-implementations-expression-evaluator).
- [Exact numeric comparisons (every implementation's expression evaluator)](expressions.md#exact-numeric-comparisons-every-implementations-expression-evaluator).
- [Exact integer and numeric arithmetic (every implementation's expression evaluator)](expressions.md#exact-integer-and-numeric-arithmetic-every-implementations-expression-evaluator).
- [Exact numeric aggregates and grouping (generic AGGREGATE)](expressions.md#exact-numeric-aggregates-and-grouping-generic-aggregate).
- [Boolean vocabulary, typed CASE and COALESCE (every implementation's expression evaluator)](expressions.md#boolean-vocabulary-typed-case-and-coalesce-every-implementations-expression-evaluator).
- [GREATEST and LEAST (every implementation's expression evaluator)](expressions.md#greatest-and-least-every-implementations-expression-evaluator).
- [Integer to text (every implementation's expression evaluator)](expressions.md#integer-to-text-every-implementations-expression-evaluator).
- [Text concatenation and replace (every implementation's expression evaluator)](expressions.md#text-concatenation-and-replace-every-implementations-expression-evaluator).
- [ST_Length(ST_MakeLine) and ST_Distance (every implementation's expression evaluator)](point-pair-metric.md#st_lengthst_makeline-and-st_distance-every-implementations-expression-evaluator).
- [ST_DistanceSphere (every implementation's expression evaluator)](point-pair-metric.md#st_distancesphere-every-implementations-expression-evaluator).
- [Dates, timestamps and intervals (every implementation's expression evaluator)](expressions.md#dates-timestamps-and-intervals-every-implementations-expression-evaluator).
