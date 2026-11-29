<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ordered Float8 averages

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Ordered Float8 AVERAGE (`CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8`)

An `AVERAGE` record whose rounding contract (`arguments[3]`) is
`CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8`, the PostgreSQL-bitwise mode.
`CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8` does not follow PostgreSQL's summation order,
and its result is compared within a tolerance. In the generic `AGGREGATE` it (and
SUM over Float64) is the group's exact sum rounded once to nearest-even, so it
depends only on the group's multiset of values, not on row order, chunking or
merges (`src/stage_plan/stage_exact_float8.{hpp,cuh,cu}`). The KNN average of
KNN_JOIN's group bound (the point-region KNN average kernel) rounds it the same
way (`src/point_region_knn_exact_average.{hpp,cu}`), so every path
gives the same bits.

Under TOLERANCE, finite overflow is raised only when the exact total rounds past
`DBL_MAX`. This is a deliberate cuGeo difference from PostgreSQL. PostgreSQL's
running-sum and Sxx (sum of squares) overflow checks depend on the scan order,
which SQL leaves unspecified, so no order-independent rule can match them, and
TOLERANCE does not model them. For example, `avg` of (1e200, -1e200) is 0 and
`sum` of (DBL_MAX, DBL_MAX, -DBL_MAX) is DBL_MAX here, where PostgreSQL raises
"value out of range: overflow" (for the `sum`, in the orders whose running sum
overflows). The oracle tests (`tests/live_stage_exact_float8_test.cpp`,
`tests/exact_float8_fuzz.py`) assert this behaviour. Use ORDERED for PostgreSQL's
errors and bits.
Code:
`src/postgres_float8_accum.cuh`, `src/stage_plan/stage_ordered_float8.{hpp,cu}`,
`src/stage_plan/stage_ordered_groups.{hpp,cpp}` (the carried state) and
`AggregateState::fold_ordered` in `src/stage_plan/stage_aggregate.cpp`.

### Admission

- The argument must be Float64, and the result is nullable Float64. Any other
  argument type is refused.
- Where it runs:
  - It is admitted in the generic `AGGREGATE`, and in any stage that uses the
    generic aggregate state, **only when its input order is defined**
    (`defined_input_order` in `src/stage_plan/stage_plan_builder.hpp`). An
    order is defined when it is fixed by the plan and the data alone, never
    by scheduling, chunking or paging. The Aggregate's input, within the
    stage or across stages, must be one of:
    - a Read's rows: source order (resident row order, or streamed chunks in
      stream order);
    - a FILTER's or PROJECT's rows, when its input has a defined order (they
      keep it);
    - a generic `SORT`'s or `TOP_K`'s rows, when its input has a defined
      order: they are sorted by their keys, with ties broken by input row
      identity (row id, then pair lineage), so a defined input yields one
      sequence;
    - a generic `LIMIT`'s rows, when its input has a defined order (a prefix
      of it);
    - a `CONSTANT_JOIN`'s rows, when its row side has a defined order (the
      constant side has at most one row);
    - a fixed-k `KNN_JOIN`'s pairs (see [KNN_JOIN pair order](knn-join.md#semantics)),
      when both inputs have a defined order by this same rule. The query
      side fixes the pair order. Distance ties break by target geometry row,
      then by target frame row; the frame row matters only for a target
      frame that repeats a geometry row (a breaker over pairs).
  - Every other input is refused with 25 at stage-plan build ("ordered Float8
    AVG needs a defined input order"). That covers `EQUI_JOIN` and
    `SPATIAL_JOIN` pairs, all-minimum `KNN_JOIN` partner bags, and anything
    derived from them (including a `SORT` over them, whose pair order is not
    defined by this rule), a fixed-k `KNN_JOIN` with such an input on either
    side, an Aggregate's output, fused regions, and the output of any other
    relational op.
  - The rule is conservative: a SORT over pairs of a SPATIAL_JOIN is refused
    although its ties break by row identity, and a fixed-k KNN target that
    repeats no geometry row is refused unless it has a defined order, although
    its ties break by geometry row alone. Both are refused because nothing tests them.
  - Tests: `tests/stage_program_builder_join_test.cpp` (`ordered_average_input_order`,
    `ordered_average_over_knn`), the live ordered cases in
    `tests/live_stage_equi_join_test.cpp` (f8 through SORT, TOP_K, LIMIT and
    CONSTANT_JOIN) and `tests/live_stage_knn_join_test.cpp` (query- and
    target-keyed, tied targets with distinct weights over a Read, sorted and
    top-k target, and chained KNN), all against PostgreSQL's
    `avg(... ORDER BY ...)`.
  - Which SQL a planner maps to ORDERED is narrower than this rule: Select
    marks ORDERED only where the delivered order is also the order in which
    PostgreSQL folds the group (the
    [cugeo_geometry_cudf_average_rounding](../include/cugeo/geometry/cudf/api.h) contract in the
    public C header). All-minimum averages retain TOLERANCE even for a
    declared unique query key: query-major emission does not define partner
    order.
  - The fused KNN average implements the same contract with the same device
    transition.

### Semantics

- The result is exactly PostgreSQL's `avg(float8)`. The state is
  `float8_accum`'s `{N, Sx, Sxx}` (Youngs-Cramer), starting at `{0, 0, 0}`.
  The transition is applied **one value at a time, in the stage's input
  order**.
- The final value is `Sx / N`. It is NULL when `N = 0`, which covers an empty
  group and a group whose values are all NULL.
- Every floating-point operation is an explicit round-to-nearest intrinsic
  (`__dadd_rn`, `__dmul_rn`, and so on), so no fused multiply-add can change the
  bits. The same input order gives the same bits as PostgreSQL.
- NULL inputs are skipped, as PostgreSQL's strict transition skips them.
- NaN and ±Inf inputs follow `float8_accum`. They propagate through `Sx`, and
  `Sxx` becomes NaN, so the average is NaN or ±Inf exactly where PostgreSQL's is.
- **Overflow.** Suppose finite inputs make `Sx` or `Sxx` infinite, that is,
  the running sum and the new value were both finite before the step. The
  stage then fails with `CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE` "value out of range: overflow",
  which is PostgreSQL's SQLSTATE 22003. The stage never returns a partial
  result.

### What "input order" means

- Within one frame, the order is row order. A CUB stable radix sort by group
  label keeps each group's rows in frame order, and then one sequential
  transition per group continues from that group's carried state.
- Across frames, the order is the order in which the stage runtime delivers
  them: streamed chunks in stream order, and join pages in page order.
- The running per-group state is **carried**: it is folded, never combined. A
  chunk's new groups start at `{0, 0, 0}`, and partial ORDERED states are never
  merged. `AggregateState::partial_layout` rejects them as an internal
  invariant. Each group keeps one id from its first frame to the finish, so
  the fold does not depend on how the input is cut into frames.
- The result therefore equals PostgreSQL's `avg(x ORDER BY ...)` over the
  producer's order, and a plain PostgreSQL `avg(x)` only where PostgreSQL
  folds the group in that same order: for example, one query row's fixed-k
  KNN pairs (the order in which PostgreSQL's LATERAL k-nearest subquery yields
  them, equal distances aside). A group spanning several query rows is folded by
  PostgreSQL after a Sort on the group key, in no fixed order, so planners
  emit TOLERANCE there. EQUI_JOIN and SPATIAL_JOIN pages have no defined
  pair order, and the stage plan refuses ORDERED over them (see Admission).
