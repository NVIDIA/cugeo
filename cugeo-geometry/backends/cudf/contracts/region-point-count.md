<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FILTER region point count

[Stage contract index](README.md). A strategy of the generic FILTER under
consumer demand
([design record](../../../docs/implementation/consumer-demand-adr.md),
"Strategies"). Enforced by `src/stage_plan/stage_region_point_count_rule.cpp`
(admission) and `src/stage_plan/stage_region_point_count.cpp` (runtime).

## What it returns

The one group the keyless AGGREGATE would return through DEFAULT: each
`COUNT(*)` and `COUNT(x)` is the number of rows the FILTER keeps, and row
errors are DEFAULT's. The FILTER writes no row for a frame the strategy
counts; its AGGREGATE adds the frame's count to one host total, which enters
the state that folds the rows of every frame the strategy declines as one
partial group when the AGGREGATE finishes
([aggregate state](aggregate-state.md)). A total past `int8` raises
"bigint out of range".

## Admission

Native admission's rule table chooses it for a FILTER stage, before any
device work, when every fact holds; otherwise the stage runs DEFAULT and the
strategies profile record names the first fact that failed:

- the condition is one topology predicate (`ST_Intersects`, `ST_Contains`,
  `ST_Within`, `ST_Covers`, `ST_CoveredBy` or `ST_Touches`) between a
  per-row operand and a constant, in either order; a FILTER with another
  conjunct runs DEFAULT;
- the per-row operand is not declared without Points and the constant is
  not declared Point only;
- the stage carries a REDUCE term whose consumer is an AGGREGATE stage's
  first relation, reading the FILTER directly;
- the AGGREGATE has no group key, and each of its aggregates is `COUNT(*)`
  or `COUNT(x)` of a field of the FILTER's input that both the aggregate's
  argument record and the field declare NOT NULL.

## Frames

Each frame of the FILTER's input (a streamed chunk, a join's page, a
partition, or the resident relation) is counted or declined before any
observable effect. A frame is declined, and filtered as DEFAULT, when it
carries deferred row errors; when the per-row operand is not Point geometry
(cugeo-geometry-cuda's Point layout, or WKB it converts to it); or when the
constant is not a region geometry. A frame without rows, or a NULL constant,
counts 0 and submits no device work.

A counted frame: cugeo-geometry-cuda's scalar-region count evaluates the
exact predicate for every Point row against the one region row and reduces
the TRUE results on the device; its count, read on the host, adds to the
AGGREGATE's total with no other device work. A frame whose rows are not the
operand's geometry rows (a filtered, reordered or paged frame) counts its
Points gathered by position.

## Profile

With `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`, each stage running the strategy
writes one `"stage":"region_point_count"` record after its execution: the
FILTER and AGGREGATE stages, the frames, those the strategy counted and those
DEFAULT filtered, the strategy's milliseconds, and the Point rows it counted
and kept.
