<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Point-pair metrics

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## ST_Length(ST_MakeLine) and ST_Distance (every implementation's expression evaluator)

`spatial:length(spatial:make_line(a, b))` and a per-row
`spatial:distance(a, b)` of two Points run in the generic evaluator over any
frame: a resident relation, a streamed chunk, a join's PAIRS page, a Filter
condition or an aggregate argument. Code:
`src/stage_plan/stage_plan_pairs.cpp` (`share_point_pair_metrics`),
`src/stage_plan/stage_plan_expressions.cpp` (call types), `src/stage_plan/stage_values.cpp` (sharing),
`src/stage_plan/stage_point_pair_metric.{hpp,cpp}` (`point_pair_length`,
`point_pair_distance`), `src/point_pair_metric.{hpp,cpp}` (the SDK driver).

### Admission

- `spatial:make_line` (detail `point_point`) constructs an ordinary XY
  Point/Point LineString value (`expressions.md`). When its immediate consumer
  is `spatial:length` (detail `geometry`), `Length(MakeLine(a, b))` measures
  the point pair without materializing the line (`point_pair_length`).
  Length of any other geometry uses the per-row geometry measure.
- A per-row `spatial:distance` outside a KNN_JOIN's distance binding runs
  the SDK point-pair metric for two Point operands
  (`point_pair_distance`, live_stage_pair_distance_test) and the any-family
  distance evaluator for every other family.
- A MakeLine operand may be per-row or constant (a literal, a scalar
  subquery's value, a CONSTANT_JOIN's broadcast value). A field of a
  zero-or-one relation (`LIMIT 1`, `LIMIT 0`) is a per-row operand of at
  most one row.
- The MakeLine operands must observe Point-family rows. This is decided at
  run time over the rows the call evaluates; a region-layout operand of
  Point rows is read in the Point layout ("Point consumers over region-layout
  rows" in contracts/carried-geometry.md). Otherwise the result is 25 "the
  metric operands must be Point-family".

### Semantics

Operands are taken in SQL order; Z and M are ignored.

- `Length(MakeLine(a, b))` is NULL if either operand is NULL, and +0 if either
  is EMPTY. Otherwise it is the SDK's binary64 `sqrt(dx*dx + dy*dy)`, with
  +Inf kept when the separately rounded sum of squares overflows. Finite
  metric values follow the SDK's [point-pair tolerance](../../cuda/contracts/point-pair-metric.md):
  `abs(v - R) <= 1e-14 max(1, abs(R))` input coordinate units, with `R` the
  independent reference value. This is at most
  `3e-14 max(1, S)` units for coordinate magnitude `S` (about
  0.3 micrometres at `S = 1e7` metres). NULL, EMPTY, exact +0, nonfinite
  classifications, types, copied values, SRIDs and source-row identity/order stay exact.
  A Point whose X or Y is NaN or infinite is measured too: its
  Length is NaN or +Inf, as PostGIS answers (`pp_trip_nonfinite`).
- `Distance(a, b)` is NULL if either operand is NULL or EMPTY. It is also NULL
  if the SDK value is NaN or not below `FLT_MAX`, as PostGIS's point distance
  returns NULL there. Otherwise it is the SDK value, compared with the same
  finite-metric tolerance as Length. The `FLT_MAX` boundary stays exact.
- Operands of two SRIDs raise `CUGEO_GEOMETRY_CUDF_MIXED_SRID` when a row holds two
  non-NULL operands (EMPTY included), with PostGIS's message:
  `LWGEOM_makeline: Operation on mixed SRID geometries (Point, L) != (Point,
  R)` for a Length and `ST_Distance: …` for a Distance, L and R the SQL
  operands' SRIDs. Under a LIMIT that decides its row errors, those rows are
  marked instead, and under ORDER BY … LIMIT a call no sort key reads marks
  them for the rows kept to decide ([LIMIT](limit.md)).
- Equal calls in one PROJECT's items are measured once per input frame: two
  Length calls over the same two operands in the same order, or two such
  Distance calls (`share_point_pair_metrics`). `Length(MakeLine(b, a))` is a
  different call. A call under a CASE or COALESCE arm or a guarded Boolean
  operand evaluates over the rows that reach it and is measured there. A
  measurement taken while row errors are being marked is not shared, so each
  call marks its own rows.
- Arithmetic over a metric follows the generic Float64 contract. For example,
  `Length(..) / 1e-160` over a huge Length raises 22003.

Finite derived columns use propagated absolute uncertainty from the independent
raw reference and exact scalar operands. If `T = 1e-14 max(1, abs(R))`, division
by a fixed nonzero `d` starts with `T / abs(d)`, plus outward binary64 rounding
of that division. For `N / L` with exact `N`, line uncertainty `B < abs(L)`
contributes `abs(N / L) B / (abs(L) - B)`, plus division rounding. If the
allowed nonzero denominator approaches zero while retaining its sign, there is
no finite upper magnitude bound. Its maximum magnitude is
`U = round_up(abs(L) + B)`, so the quotient retains its sign and satisfies
`abs(quotient) >= round_down(abs(N) / U)`. Rounding is outward in binary64.
This one-sided bound constrains both returned values and omitted-row LIMIT
proofs; a positive quotient cannot approach zero merely because its upper
bound is unbounded. NULL, zero, nonfinite and error classifications still
apply. Addition and subtraction
carry the input uncertainty plus each operation's rounding, including through
cancellation. No new one-unit floor is added to a derived column. Exact raw
zero and EMPTY remain exact through fixed scalar arithmetic; a cancellation
of an uncertain nonzero metric may vary within its propagated absolute bound.

`ORDER BY` compares actual computed SQL values lexicographically, with the
query's directions, NULL placement and exact secondary keys. The oracle
matches complete rows by identity and multiplicity against its independent
uncapped population, checks each value's own bound, then checks actual-key
order. A changed primary key may change the reference order only within its
propagated uncertainty. Under `LIMIT`, row count stays exact and every omitted
population row must be able to follow the returned last row within its own
key uncertainty and exact secondary keys. An omitted row that must precede
that boundary fails. An unavailable complete population cannot prove an
alternative boundary selection. These are oracle comparison rules; query
sorting uses ordinary SQL comparisons.

### Execution and resources

- **Operands.** When the frame is a dense range of one Point geometry that
  both operands share, the operands are read in place (`direct_measurements`).
  Otherwise both operands' Points are gathered in frame order into fresh
  geometries (`cugeo_geometry_cuda_geometry_gather_device`, `compacted_measurements`). The gather
  copies each row exactly (state, dimensions and coordinates), so a compacted
  operand measures as the in-place one does. A non-NULL constant operand is
  first gathered into one copy per frame row
  (`positional_constant_geometry`); a NULL one makes every row NULL without
  an SDK call.
- **Paging.** The page is `point_pair_metric_page_capacity` if set; otherwise
  it is a quarter of the relational budget divided by 32 bytes, clamped to
  [1, 2^31 - 1].
- **Capacity.** A cursor capacity failure halves the page. A failure at a page
  of one is 4.
- **Fault injection.** Every provider call counts as a spatial call and can be
  failed by the execution's fault hooks.

### Nonclaims

- There is no fused TopK. A TOP_K after the stage is the generic one.
- The stage reads Point-layout operands only: a column mixing Points with
  LineString, Polygon or MultiPolygon rows decodes as region rows, which it
  does not read. There are no line or region lengths.

## ST_DistanceSphere (every implementation's expression evaluator)

`spatial:distance_sphere(a, b)` (detail `geometry_geometry`) and
`spatial:distance_sphere(a, b, r)` (detail `geometry_geometry_radius`, `r`
Float64) run in the generic evaluator over any frame, a join's PAIRS
included. Code:
`src/stage_plan/stage_point_pair_metric.cpp` (`point_pair_sphere_distance`),
`src/stage_plan/stage_plan_expressions.cpp` (call types),
`src/program_validation_functions.cpp` (records).

### Admission

- Each geometry operand is per-row or constant; the radius is any Float64
  expression, per-row or constant.
- The operands must observe Point-family rows, decided at run time as for a
  point-pair metric; otherwise the call is 25 "spatial:distance_sphere: the metric
  operands must be Point-family". Select refuses a statically non-Point
  operand before execution.
- The two-operand form needs SRID 4326 or 0 on each operand, in any
  combination and per row for per-value labels (the geography cast labels
  SRID 0 as 4326). A row of the frame with two non-NULL operands (EMPTY
  included) and another SRID is 25, decided in the SDK's row preflight
  (PostGIS reads such an SRID through its spheroid catalog or raises for a
  projected one).
- Both refusals count only the rows the call is evaluated on: the rows a
  CASE arm selects, and the rows an AND or OR operand leaves undecided
  ([expressions](expressions.md)).

### Semantics

Operands are taken in SQL order; Z and M are ignored. `angle` is the SDK's
`CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE` value: the central angle in radians of the
Points read as longitude/latitude degrees on the unit sphere, the value of
`ST_DistanceSphere(a, b, 1.0)` (`backends/cuda/contracts/point-pair-metric.md`).

- Three operands (PostGIS's `ST_DistanceSphere(geometry, geometry, float8)`):
  NULL if an operand or the radius is NULL; `-1` if an operand is EMPTY,
  whatever the radius; else `r * angle` in binary64, so a negative radius
  gives a negative value and a NaN or infinite radius follows IEEE
  multiplication.
- Two operands (PostGIS's SQL function over `geography`, on the sphere of the
  SRID 4326 spheroid): NULL if an operand is NULL or EMPTY; else
  `R * angle` of the Points cast to geography (the SDK's
  `CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY`, which reduces out-of-range ordinates in
  degrees first), `R = (2 * 6378137 + 6356752.314245179498) / 3` metres,
  the mean radius PostGIS derives from the WGS 84 spheroid's semi-axes.
- Operands of two SRIDs raise `CUGEO_GEOMETRY_CUDF_MIXED_SRID` with PostGIS's message
  `geometry_distance_spheroid: Operation on mixed SRID geometries (Point, L)
  != (Point, R)` on a row with two non-NULL operands (EMPTY included) and a
  non-NULL radius; under a LIMIT that decides its row errors those rows are
  marked instead ([LIMIT](limit.md)).

### Deliberate differences from PostGIS

- PostGIS rounds the two-operand result to `1e-8` metres
  (`round(d * 1e8) / 1e8`); this result is not rounded.
- A NaN ordinate gives NaN; PostGIS's two-operand form returns 0 there.
- PostGIS's three-operand form uses `(2r + r) / 3` as its radius, which can
  differ from `r` in the last bit; this result multiplies by `r`.
- The SDK's `sin`, `cos` and `atan2` round differently from the C library's:
  the angle is within `2^-50` radians of PostGIS's.
