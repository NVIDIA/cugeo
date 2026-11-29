<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Equality joins

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## EQUI_JOIN (`CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN`)

Region: exactly one `RelationalJoin` relation. Output kind: `PAIRS`. Code:
`src/stage_plan/stage_region_shape.cpp` (`equi_join_shape`),
`src/stage_plan/stage_equi_join.{hpp,cpp}`.

### Admission

- Join type: `CUGEO_GEOMETRY_CUDF_JOIN_INNER`, `CUGEO_GEOMETRY_CUDF_JOIN_LEFT` (null extension of the
  right input), `CUGEO_GEOMETRY_CUDF_JOIN_SEMI` or `CUGEO_GEOMETRY_CUDF_JOIN_ANTI` (see
  [SEMI and ANTI joins](semi-anti-joins.md#semi-and-anti-joins-equi_join-and-spatial_join)).
  Any other join type is 25 ("EQUI_JOIN: only INNER, LEFT, SEMI and ANTI
  equi-joins are executable").
- The condition is flattened into its `AND` conjuncts. A conjunct is a **key
  pair** only when all of the following hold:
  - it is `a = b` (`core:equal`) or `a IS NOT DISTINCT FROM b`
    (`core:not_distinct`, a **null-safe** key);
  - each operand reads fields of exactly one join input, and the two operands
    read different inputs. An operand may be any per-row expression (`a.x + 1`,
    `COALESCE(a.t, 'none')`, a `CASE`); it is evaluated into a key column for
    every row of its input before the join, as PostgreSQL's hash join
    evaluates its hash keys, so an operand error raised by a row that would
    have no partner is still raised;
  - `equality_key` (`stage_region_shape.cpp`) relates the two operand types:
    the same logical type among Boolean, Int32, Int64, Date and Text (Text
    with the same comparison contract); Float64; Timestamp or Duration of
    any units; or two exact numerics (Decimal of any precision and scale,
    Numeric).

  Every other conjunct but the literal TRUE is a **residual**: `<>`, an
  `OR`, an operand that reads both inputs. TRUE, the identity of AND, is
  dropped: a CROSS JOIN's whole condition, `ON TRUE`, or a written TRUE
  conjunct (the Rust selection's `equi_status` drops the same ones). Mixed Int32 = Int64, integer = Numeric and
  anything = Float64 never reach this stage: the frontend casts both
  operands to the common type first, as PostgreSQL's implicit casts do.
- A condition with no key pair is admitted: CROSS JOIN, a comma join, and
  any condition whose conjuncts are all residuals or TRUE. The Rust
  planner selects EQUI_JOIN for every INNER, LEFT, SEMI or ANTI join of two
  per-row inputs whose condition has no spatial predicate between them.
  A join with a spatial predicate takes SPATIAL_JOIN, with one exception:
  an `ST_DWithin` beside an equality key, whose sides are not a decided
  point×region pair, runs here as a residual (Semantics). A keyless
  `ST_DWithin` join and a decided point×region one take SPATIAL_JOIN. A
  join with a side the planner proves has at most one row takes
  CONSTANT_JOIN.

### Key columns

Each key pair is hashed in one representation chosen statically from the two
declared types (`EqualityKey`, `equality_key_columns` in
`stage_values_scalar.cpp`), so equal values hash equal exactly when
PostgreSQL's `=` holds:

| Operands | Form | Key column(s) |
| --- | --- | --- |
| same type and layout | direct | the value column |
| Float64 | float | INT64 total-order key: every NaN is one key, -0 and +0 are one key (`float64_order_key`) |
| Decimals of different scale or storage tier, both fitting 38 digits at the common scale S | decimal | DECIMAL128 rescaled to S, so 1.5 and 1.50 are one key |
| any Numeric, or a Decimal needing more than 38 digits at S | exact numeric | three columns (`numeric_equality_keys`, `stage_numeric_keys.cu`): INT32 sign and exponent, DECIMAL128 of the leading 38 significant digits, STRING of the remaining digits, trailing zeros stripped |
| Timestamp or Duration of different units | millisecond split | two INT64 columns (`comparison_operand`): the value's milliseconds rounded down, and its sub-millisecond remainder (0 for a millisecond operand), so no value is widened and no key raises |

The exact-numeric form is canonical across tiers: a value held as DECIMAL128
and the same value held as 154-digit Numeric text produce identical key
columns, so a key crossing the 38/154-digit boundary matches. The key
normalization is the one `core:equal` uses (`comparison_operand`), so a key
pair and the same `=` as a residual agree.

### Semantics

- The result is SQL inner-join semantics: every (left, right) row pair whose
  key pairs are all equal and whose residuals all evaluate to TRUE. With no
  key pair every (left, right) pair is a candidate, so duplicate rows on
  either side give every combination and a zero-row input gives no pair.
- A NULL `=` key on either side never matches (`cudf::null_equality::UNEQUAL`).
  So a pair with a NULL key is absent, exactly as SQL `=` yields NULL.
- A null-safe key matches NULL to NULL. libcudf's hash join takes one
  `null_equality` for every key column, so when any key is null-safe the
  table is built with `EQUAL` and the probe rows with a NULL in any `=` key
  are dropped before probing (they could only match through `EQUAL`); a
  NULL `=` key on the build side then never meets a NULL probe key.
- LEFT: every left row whose key pairs and residuals produce no TRUE pair
  appears once, with every right field NULL. A left row is matched only by
  a pair that survives every residual. When the left input is the streamed
  probe, unmatched rows of each run are emitted at the end of that run; when
  the left input is the resident build side, matches accumulate across the
  stream and the unmatched build rows are emitted once, after the last
  chunk (`unmatched_pending` / `finish`).
- Text keys compare byte-wise, which is PostgreSQL's `C` collation equality.
  Float64 keys follow PostgreSQL float8 equality: NaN = NaN, -0 = +0.
- Duplicate keys produce every combination.
- Residuals are evaluated per page over the pair frame. A pair survives only
  where every residual is TRUE; FALSE and NULL both drop it. A spatial
  residual between two per-row operands is evaluated pair by pair over
  device row maps: the topology predicates over one Point and one Point or
  Polygon/MultiPolygon operand (`cugeo_geometry_cuda_evaluate_pairing_device`; the region
  operand may mix Point rows with them; a Point row matches by coordinate
  equality and never touches) and over any other two operands of Point,
  LineString, Polygon and MultiPolygon rows (the
  [region-pair evaluators](carried-geometry.md)), `ST_DWithin` over every family pair (the
  [any-family distance evaluator](carried-geometry.md)), `ST_Distance` over
  two Points (the point-pair metric) and over every other family pair. The
  planner places an `ST_DWithin` join conjunct here, beside the equality key,
  whenever its sides are not a decided point×region pair; its undecided
  operand columns decode as `any`.
- **Pair order is unspecified.** It is libcudf hash-join order, and it may
  change with page capacity, chunking, or the libcudf version. Consumers and
  tests must treat the output as a bag. An order-sensitive consumer over
  EQUI_JOIN pages, such as an ORDERED Float8 AVERAGE, would not be
  deterministic against PostgreSQL, so the stage plan refuses one; see [Ordered Float8 AVERAGE](ordered-average.md).

### Positional rank join (`POSITIONAL_RANK_JOIN`)

Native admission's rule table (`src/stage_plan/stage_strategy.cpp`) runs an
INNER EQUI_JOIN whose condition is one key pair and no residual, each key an
ordinal rank of a WINDOW that runs
[ordinal ranks](window.md#ordinal-ranks-ordinal_ranks), reached through
forwarding PROJECT items with one consumer each and not materialized, as a
positional rank join. Rank r is the row at position r - 1 of each input, so
the equal-rank pairs are position i of the left input with position i of the
right, for i below min(left rows, right rows). It evaluates no key, builds
no hash table and gathers nothing: each page holds both inputs' rows
[begin, end) in place (`positional_pair_frame`, `src/stage_plan/stage_join.cpp`),
pages of at most the page capacity below, in rank order, and one empty page
when either input has no row. Both inputs are whole WINDOW outputs and so
resident; a streamed input is 18.

### Execution and resources

- **Build side.** The build side is the resident input. When both inputs are
  resident, the one with fewer rows at execution builds (the right one on a
  tie), so the hash table is sized to the smaller input; every join type
  returns the same rows either way. The runtime's stream contract refuses, with
  25, a region in which both inputs move (streamed or pages of an upstream
  join). A resident side depending on the stream needs a later pass and
  therefore a rewindable input. These are the same rules as SPATIAL_JOIN;
  the messages say "build side". An input is
  an upstream join's pages also through FILTER, PROJECT and a CONSTANT_JOIN
  whose row side they are; Select reads the same lineage, takes such an input
  of a chained SPATIAL_JOIN as its Point side, and marks such a SPATIAL_JOIN
  region side, KNN_JOIN target side, CONSTANT_JOIN constant side or the right
  one of two such EQUI_JOIN inputs `CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED`, so it is
  collected and then resident (see
  [Materialized stages](materialization.md#materialized-stages-every-implementation)).
- **Resident side over the root's own pairs.** A chained join's resident side
  may read a breaker over pairs of the join whose pages its other input reads
  (e.g. a pairs CTE joined to its own GROUP BY), as may a CONSTANT_JOIN's
  constant side. The root's page loop then runs once more per such dependency:
  each pass folds the breakers that the next pass's resident sides read, and
  the chained join runs only in the pass where its resident side is final.
  Indexes and hash tables are built once and probed in every pass. Every pass
  emits the same pairs, so the breakers one pass folds agree with the pages
  the next pass joins to them: each join is deterministic over the same
  resident inputs, including KNN_JOIN's equidistant k-th place, which the SDK
  breaks by target row identity whatever the page capacity. When the
  root is stream-driven, `stage_runtime.cpp` completes its active consumers
  and requests another pass over a rewindable input. The same page loops run
  only unfinished consumers; `stage_runtime_joins.cpp` completes unmatched
  rows before advancing. A forward-only cyclic input is refused with25 before
  device work. Independent Reads of one forward-only stream may retain the
  row side for a constant attachment (see [Materialized stages](materialization.md)).
  Select never streams a
  Read whose stream meets, at a join, an input that reads the same Read, so it
  never asks for that refusal.
- **Hash table.** The build side's keys are hashed once per execution. Each run
  probes it: a streamed chunk, an upstream page, or the resident frame. If the
  build frame changes between runs, the result is 18. With no key pair
  nothing is hashed; each run pairs every probe row with every build row.
- **Paging.** Pairs are emitted in pages of at most the page capacity. The
  capacity is `Env::spatial_join_page_capacity` if it is set. Otherwise it is
  `Env::page_bytes` divided by the per-pair bytes, clamped to [1, 2^31 - 1]:
  a quarter of the relational budget or of the device memory the execution
  may still allocate when the run opens, whichever is smaller, so a join
  driven by an upstream join's page sizes its pages from what that page and
  the state beside it leave. The probe rows are split recursively, counting each range's
  matches through `cudf_compat::inner_join_count`
  (`backends/cudf/src/cudf_compat.hpp`), until each range's matches
  fit one page. A single probe row with more matches than a page holds is
  emitted as consecutive pages. With no key pair a run's |probe| × |build|
  pairs are generated a page at a time in probe-major order (position k
  pairs probe row k / |build| with build row k mod |build|), so only one
  page's row maps are live and the product is never held whole. Paging
  never refuses a join.
- A run with no pairs emits one empty page, so downstream consumers still see
  the page's schema.
- **Memory.** The build side's key columns and the hash table stay device
  resident for the whole execution; they do not spill. A page of a join with
  no key pair that runs out of device memory fails the run with
  `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`; it is not split further. A probe range of
  several rows whose count or retrieval runs out of device memory runs again
  as two halves before any of its pairs is emitted; a single row's failure
  propagates as running out of device memory
  (`backends/cudf/src/stage_plan/stage_equi_join.cpp`; the
  `pool_exhaustion` section of
  `backends/cudf/tests/live_stage_equi_join_test.cpp`).
