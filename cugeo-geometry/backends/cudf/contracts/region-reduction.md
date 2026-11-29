<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SPATIAL_JOIN region reduction

[Stage contract index](README.md). A strategy of the generic SPATIAL_JOIN
under consumer demand
([design record](../../../docs/implementation/consumer-demand-adr.md),
"Strategies"). Enforced by `src/stage_plan/stage_region_reduction_rule.cpp`
(admission) and `src/stage_plan/stage_region_reduction.cpp` (runtime).

## What it returns

The AGGREGATE groups the join would return through DEFAULT: the same groups,
values within the aggregates' contracts, NULL and EMPTY behavior and row
errors. NULL group keys form one group and NULL arguments are skipped, as
the generic AGGREGATE does. The join emits no pair for a run the strategy
reduces; its AGGREGATE merges the run's partial groups into the state that
folds the pairs of every run the strategy declines
([aggregate state](aggregate-state.md)).

## Admission

Native admission's rule table chooses it for a SPATIAL_JOIN stage, before any
device work, when every fact holds; otherwise the stage runs DEFAULT and the
strategies profile record names the first fact that failed:

- the stage carries a REDUCE term whose consumer is an AGGREGATE stage's
  first relation, reading the join relation directly;
- the join is INNER, or LEFT preserving the region input, with no residual
  conjunct;
- the region input is the one the group keys read, else the other side of
  the one the aggregate arguments read, else a LEFT join's preserved input,
  else the input whose operand is declared region-family while the other is
  declared Point-only; the keys read no Point-input field and the arguments
  no region-input field;
- the predicate has a Point-first form the reduction evaluates:
  `ST_Intersects`, `ST_Touches` and `ST_DWithin` in either operand order,
  `ST_Within` and `ST_CoveredBy` with the Point first, `ST_Contains` and
  `ST_Covers` with the region first;
- the Point operand is not declared without Points and the region operand
  not declared Point only;
- the Point input does not read another pair join's PAIRS (a SEMI or ANTI
  join's rows are its left input's);
- every aggregate is `COUNT(*)`, `COUNT(x)`, or `SUM` or `AVG` of `int4`,
  `int8`, a `numeric(p, s)` with p at most 18, or an interval (`AVG` of a
  microsecond interval only), within the reduction's eight accumulators (one
  per aggregate, two for an interval AVG, and one marking matched regions
  unless a `COUNT(*)` does).

## Runs

Each run of the join (a streamed chunk, the resident Point frame, or one
partition of a partitioned region input) is reduced or declined before any
observable effect. A run is declined, and paired as DEFAULT, when an input
frame carries deferred row errors; when the Point operand holds another
family, is a constant, carried geometry or over another frame's lineage;
when the region operand is no region geometry of its frame's own distinct
rows; when an argument is no value column; when a DWithin radius is NULL,
negative or not finite; or when cugeo-geometry-cuda declines the region index
(every later run over that region frame then declines) or the run's
reduction (its signed-overflow admission, capacity).

A reduced run, in one pass of steps: the SDK's point-region reduction writes
one partial state per region row a TRUE pair reached; the region rows map to
the region frame's rows, whose SQL keys are evaluated over those rows only,
with a NULL Point side, so a key raises an error only on a row a pair
reached; the partial groups merge into the AGGREGATE's state by SQL key.
The region index is prepared once per region frame. Over a frame dense over
a prepared geometry object's geometry it is the object's retained index,
leased, or prepared and retained, as the generic SPATIAL_JOIN's. A LEFT join's reduced runs mark the matched
region rows, and the join emits each region row no run matched once,
null-extended, which the AGGREGATE folds as a row.

A partitioned region input is read as the generic SPATIAL_JOIN reads it: each
run scans every partition, and the strategy reduces against each partition's
region frame. An INNER join's region side, or a LEFT join's preserved
region side, may be partitioned ([geometry inputs](geometry-inputs.md)).

## Profile

With `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`, each stage running the strategy writes one
`"stage":"region_reduction"` record after its execution: the join and
AGGREGATE stages, the runs, those the strategy reduced and those DEFAULT
paired, and the reduction's index, reduction and Point-ordering telemetry.
