<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Statuses and refusals

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

Status codes: `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` (25) means the stage plan refuses the
region, and a planner may route it elsewhere. `CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH` (19)
is an operation this image does not execute: another backend's program, an
SDK implementation the build lacks, or an SDK evaluation (measure, derive,
overlay, region-pair areas, predicate, join) on inputs it does not execute
(the SDK's `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, the `spatial` context of
[status-classes.toml](status-classes.toml)).
Both are missing capabilities (SQLSTATE 0A000). Rust Select refuses some
unexecuted inputs at planning: an overlay, spatial-join or region self-join
operand declared, or bound by Parquet statistics, to hold no family it
executes, when the plan provably evaluates the operand on every row of that
column's Read. The proof (`demands_every_read_row`,
`crates/execution/src/planning/physical/select/demand.rs`) is
positive and fails closed: it holds only for these shapes, and any other
plans, with the rows it evaluates deciding at run time.
- Between the Read and the relation the use evaluates over lie only
  Projects, Sorts and Windows.
- A call reaches its root only through strict operations (overlays,
  measures, `ST_IsEmpty`, NOT, IS NULL, comparisons, arithmetic, casts),
  and the root is a Project item, a Filter's whole condition, a Sort key, a
  Window partition or order key, or a key or argument of an Aggregate
  without FILTER. A join is INNER or LEFT.
- Above that relation, one chain of Sorts, Windows, Projects and
  FILTER-free Aggregates reaches the plan's root. A computed value (a
  Project item, an Aggregate key or value) passes each Project above as a
  plain field item and each Aggregate above as a plain field argument.

Not proven, so planned: LIMIT or OFFSET anywhere above, Filters and Joins
above, semi- and anti-joins (EXISTS), window function arguments (a LAG
default), CASE, COALESCE, AND, OR and IN, scalar subqueries, and a relation
with more than one consumer. Other inputs reach the SDK and report 19 at
run time:
- rows of the data (an invalid polygon, a row no snap-rounding grid holds,
  Z or M rows);
- a column declared with Z or M (Select reads no declared axes);
- an operand in a shape the proof does not recognize;
- any program submitted to cugeo-geometry-cudf without Rust planning.

`CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED` (4) is a
resource or extent refusal (device memory, bytes, rows, capacity) that a
smaller unit of work may fit, so the Rust runtime retries it, like
`CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` (17), with the input in smaller partitions.
The status distinguishes an error PostgreSQL raises for the same query and
data from a bound of cuGeo's implementation.
Each value error PostgreSQL raises has the status of its condition, with
PostgreSQL's message and exact SQLSTATE: `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE`
(27, 22003) a numeric result outside its type's range,
`CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO` (42, 22012) a division or modulo by zero, and
`CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE` (43, 22008) a date, timestamp or
interval outside its range. PostGIS's XX000 value errors have
statuses of their own, each with PostGIS's message (the `spatial` context of
[status-classes.toml](status-classes.toml),
`map_spatial_status`): `CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS` (33), a negative
`ST_DWithin` radius on an evaluated row, EMPTY operands included, and
`CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE` (34), a NaN or infinite `ST_Buffer` distance on
an evaluated row that is neither NULL nor EMPTY.
`CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE` (37) reports an invalid Buffer style on a
demanded non-NULL, nonempty row with a non-NULL distance (SQLSTATE XX000).
It precedes status 34 on the same row and is neither a refusal nor a resource
error.
`CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS` (41) reports an `ST_MakeValid`
parameter string PostGIS rejects, on an evaluated row that is not NULL,
EMPTY included (SQLSTATE XX000; the message names the class, not PostGIS's
wording). It is neither a refusal nor a resource error.
`CUGEO_GEOMETRY_CUDF_INVALID_WKB` (39) reports a WKB record PostGIS's parser rejects
too, on a row `geom_from_wkb` or `ST_IsEmpty` is evaluated on (SQLSTATE
XX000, as PostGIS raises; the message names the record's fault, not
PostGIS's wording). It is a row error (`contracts/limit.md`), neither a
refusal nor a resource error.
`CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID` (44) reports a failed ST_Transform SRID guard (a zero
target, a zero source, an SRID the catalog or PostGIS's reserved ranges do not
resolve) on a demanded non-NULL row, EMPTY included; `CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE`
(45) reports a demanded vertex whose failed check shows that PROJ rejects it
too (cugeo-proj's failure cause). Both are SQLSTATE XX000,
with PostGIS's message ([expressions.md](expressions.md#coordinate-transformation-st_transform)).
Both are row errors (`contracts/limit.md`), neither refusals nor resource
errors.

`CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED`
(38) reports a reached distance ring-membership check with unequal IEEE XY
endpoints, including NaN, as XX000. A NULL operand suppresses the check.
`CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED` (40) reports a geometry operation whose
engine fails to evaluate a demanded row where PostGIS raises XX000 too; the
diagnostic names the row, and a row the query does not evaluate raises
nothing. It is a row error (`contracts/limit.md`), neither a refusal nor a
resource error.
`CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT` (35, SQLSTATE 22014) reports an evaluated
nonpositive NTILE bucket; `CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE` (36,
SQLSTATE 22013) reports an invalid evaluated RANGE size. Both are data errors,
with no refusal, retry or host/device exhaustion. `CUGEO_GEOMETRY_CUDF_MIXED_SRID` (31) is
an operation on spatial operands of different SRIDs, PostGIS's XX000 with its
message; `CUGEO_GEOMETRY_CUDF_SRID_MISMATCH` (30) is a decoded input whose own SRID
contradicts a nonzero declared SRID, PostGIS's 22023. A final WKB or WKT
row report identifying an encoded SRID that an undeclared uniform SRID-0
decode cannot retain selects `encoded_srid_decode`: `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`,
a missing capability with SQLSTATE 0A000. An explicit label override does not
select this context. A contradictory normalized import under SRID 0 remains
`CUGEO_GEOMETRY_CUDF_DATA_CONTRACT` (`undeclared_decode`), with no PostgreSQL SQLSTATE. `CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED` (29) means PostgreSQL
answers but the data passes a bound of cuGeo's implementation, a missing
capability rather than a SQL error: a numeric value past 154 digits
(`src/stage_plan/stage_exact_columns.cuh`), a NUMERIC MIN/MAX argument past
38 digits (`src/stage_plan/stage_exact_sums.cu`), a Decimal comparison
operand past 38 digits at the common scale
(`src/stage_plan/stage_values_scalar.cpp`), a timestamp inside PostgreSQL's
range but past signed 64-bit Unix microseconds (294247-01-10
04:00:54.775807 to before 294277-01-01; `src/stage_plan/stage_calendar.cu`,
`src/stage_plan/stage_extract.cu`, `src/date_trunc.cu`), more than 2^42
non-NULL values in one exact Float64 SUM or AVG group
(`src/stage_plan/stage_exact_float8.cu`), or more than 2^31 - 1 rows in one
stage output relation (`src/stage_plan/stage_frame_ops.cpp`,
`src/stage_plan/stage_aggregate.cpp`). The plan catalog states none of these
bounds: they are this backend's capability, not operation meaning. A numeric or temporal call whose
evaluated batch holds rows of both classes reports 27. Execution stops at the
first failing batch, so 29 may stand where a later batch holds a row
PostgreSQL rejects; whether the query fails depends on no memory, spill,
partitioning or retry, so neither status is spilled for or retried.
`CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE` (18) means a native invariant broke; it is never an
expected outcome.

A diagnostic's reason (`cugeo_geometry_cudf_diagnostic_reason`, `include/cugeo/geometry/cudf/api.h`)
qualifies its status for a caller that acts on it; the message never does.
`CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL` with 25 permits replanning a join
from the families the data shows ([carried-geometry.md](carried-geometry.md)).
`CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED`, with the status of the rejection a geometry
column of an input table carries, marks an execution that raises that
rejection ([limit.md](limit.md)): the failure is the input's decode, so the
Rust runtime reports it at stage `InputLoad`. It permits no recovery.
