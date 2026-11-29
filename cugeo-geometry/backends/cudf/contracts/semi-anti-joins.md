<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Semi and anti joins

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## SEMI and ANTI joins (EQUI_JOIN and SPATIAL_JOIN)

A `RelationalJoin` record tagged `CUGEO_GEOMETRY_CUDF_JOIN_SEMI` or `CUGEO_GEOMETRY_CUDF_JOIN_ANTI` is the
decorrelated form of `EXISTS` / `NOT EXISTS` / `IN` / `NOT IN` / `op ANY` /
`op ALL` (the SQL frontend's `relations/sublinks.rs`). Code:
`src/stage_plan/stage_plan_relations.cpp` (admission and field layout),
`src/stage_plan/stage_join.{hpp,cpp}` (`emit_left_rows`, SPATIAL_JOIN),
`src/stage_plan/stage_equi_join.cpp`, `src/stage_plan/stage_match_state.{hpp,cu}`.

### Admission

- Only an `CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN` or `CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN` stage runs one;
  under any other implementation the result is 25 ("<implementation>: SEMI
  and ANTI joins run only as EQUI_JOIN or SPATIAL_JOIN stages"). Every other
  admission rule (key pairs, the spatial predicate and its sides,
  residuals, the stream contract) is that stage's, as for INNER and LEFT.
- Field layout: the join's output is the left input's fields only (its
  value-output records list them); the condition's scope is left ++ right,
  so the ON condition and its residuals read both sides
  (`StagePlan::scope_fields_of`). Null extension is `NONE`.
- The preserved side is the left input. A partitioned input is never the
  preserved side (`RegionShape::preserves_left`, as for LEFT).

### Semantics

- SEMI: each left row for which some right row makes every key pair equal
  and every residual TRUE is emitted once. ANTI: each left row for which no
  right row does is emitted once. FALSE and NULL residuals do not match.
  Neither emits pairs or right fields, and neither repeats a left row, so
  the left multiplicity and row identity are preserved. A NULL `=` key or a
  NULL / EMPTY spatial operand matches nothing (kept by ANTI); a null-safe
  key matches NULL to NULL.
- PostgreSQL's three-valued `NOT IN` / `ALL` is the frontend's: it adds
  ANTI joins on `x IS NULL` and on the subquery value being NULL, so the
  stage itself only ever implements two-valued match / no match.
- Emitted rows keep left order within one run; across runs the order is
  unspecified (graded as bags).

### Execution and resources

- **Where rows are emitted.** At the points a LEFT join emits its unmatched
  rows: when the left input moves (a streamed chunk or an upstream page),
  each run marks a run-local match state and emits that run's kept rows at
  its end; when the left input is resident, every run marks one state
  across the stream and the kept rows are emitted once, at `finish()`. A
  resident left run emits one empty page so consumers see the schema.
  Output rows are gathered from the left frame (`emit_left_rows`,
  `gather_relation`) in pages of at most the page capacity.
- **Match state.** `MatchState` is one device byte per left row;
  `rows_where(matched)` compacts the positions of the rows marked (SEMI) or
  not (ANTI) with CUB `DeviceSelect::If` over a counting iterator (one
  `DeviceReduce::Sum` sizes the output first).
- **EQUI_JOIN without residuals** matches keys only, without pairs: when the
  right input builds, a `cudf::filtered_join` over the right keys is probed
  by the left keys (`semi_join`); when the left input builds, a
  `cudf::mark_join` over the left keys is probed by each run's right input
  and its `semi_join` rows mark the state. The NULL rules are the pair
  path's (`probe_selection`). The build side is the one
  [EQUI_JOIN](equi-join.md#execution-and-resources) chooses, hashed once per
  execution.
- **EQUI_JOIN with neither a key pair nor a residual** (`ON TRUE`) builds
  no pair: a run in which both inputs have rows marks every left row
  (`MatchState::mark_all`).
- **Residual-free SPATIAL_JOIN SEMI and ANTI** over direct geometry fields or their
  WKB decodes uses the SDK's prepared `EXISTS` selection for Point/Region
  topology predicates in either operand order. Both operands must have XY
  axes and equal SRIDs, and the region side must hold only Point, Polygon
  or MultiPolygon rows. A LIMIT row-error scope or an operand expression
  keeps the pair route. SDK capability and temporary-capacity refusals also
  fall back to pairs. SDK eager validation is unchanged.
  Point selections map to preserved frame positions; region selections
  mark every preserved frame row reading a selected geometry row. Repeated
  and reordered rows retain their payloads and lineage. Selection storage
  grows with the input rows, independently of match multiplicity. Every
  opposite-side chunk adds positive existence marks to the preserved state;
  ANTI complements that state once, after all required chunks are complete.
- **Residual-free region x region SEMI and ANTI over `ST_Intersects`**
  under the same conditions (direct operands, no LIMIT row-error scope, no
  deferred input errors) opens the SDK region-pair cursor with
  `CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH` over the preserved side's rows: the probe
  index when the left input moves or nothing moves, the resident index when
  the right input moves and the run's right chunk holds at least as many
  geometry rows. A smaller chunk probes the resident left index as pairs, so
  no run walks more rows than its chunk does, until a pair leaves the exact
  numeric envelope: that chunk then runs again over the resident index as a
  first match. Each preserved geometry row stops its traversal
  and refinement at its first exact match and yields one pair, which marks
  every preserved frame row reading that geometry row. Refinement work is
  bounded by the preserved rows' candidates up to their first match rather
  than by every intersecting pair. A preserved row a run refuses (no match
  there, a candidate outside the numeric envelope) keeps that refusal as its
  error witness in the match state: a match in any run absorbs it, and a
  row unmatched once every run is complete raises it where its membership
  is demanded. One advance's refused pairs, two 8-byte source rows each,
  are held beside its page: as many as the page holds pairs, which the
  page budget (`Env::page_bytes`, read when the run opens) then bounds at
  the page's bytes per pair plus 16, and at most a quarter of the device
  memory available when the run opens; arrays or a cursor that do not fit halve the arrays, down to one
  entry. ANTI keeps the preserved rows no run marked. A chunk run again
  after its pair run declined may mark again a row that pair run marked; a
  mark is a set bit, so each preserved row is kept at most once. Other
  predicates keep the pair route.
- **Other spatial joins and joins with residuals** run the INNER pair
  machinery (index, hash table or, without a key pair, every pair; pages;
  residuals) and mark each surviving pair's left row instead of emitting
  the pair; memory is that path's.
- **Nonclaims.** Pair execution evaluates every candidate pair. A SEMI join
  over a unique right key is not rewritten into an INNER join.
