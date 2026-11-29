---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spatial SQL and query-shape support

The generated matrix below is the admission index for the SQL frontend. Look up the statement, relation, scope, expression or group-key entry that matches your query, then check its exclusions and diagnostics. An admitted form has passed frontend checks. Admission alone does not establish that a GPU execution route exists for your operation and input declarations.

The matrix is emitted by {repo}`support_matrix() <crates/sql/src/support.rs>` and checked against the {repo}`published fixture <crates/sql/tests/fixtures/spatial-sql-support.json>`. It records matrix version 13, the PostgreSQL 17 parser (`pg_query` 6.1.1), the `postgis:3.6.4:geometry:xy` reference profile and the canonical catalog digest. It contains one statement, 22 relations, nine scopes, 67 expressions, eight group-key types, 21 exclusions and 17 acceptance groups. The digest is supplied by the emitter’s catalog. Use the generated matrix for its value.

## Frontend admission

The frontend admits exactly one bounded `SELECT`. Overload resolution uses the pinned reference catalog and its effective namespace before canonical admission. Declarations, including type and profile information, therefore matter independently of the SQL spelling. For the layer and geometry declarations needed by a file, see [File formats, layers and coordinate metadata](file-formats-layers-and-coordinate-metadata.html).

## Find a query shape

| Lookup | Admission and interpretation |
| --- | --- |
| Relations and scopes | Look here for declared and derived sources, bounded nonrecursive CTEs and scoped reads. A CTE is lowered as a shared derived relation. Later references get fresh output fields. |
| Predicate subqueries | Top-level `WHERE` conjuncts admit `EXISTS`, `IN`, `ANY` and `ALL` under the matrix’s correlation and null rules. Other placements and correlation shapes have separate exclusions. |
| Joins | Inner, cross, comma and left joins are admitted. A right join is rewritten as a left join with swapped inputs while preserving the written output order. Full, natural and `USING` joins are excluded. |
| Nearest-neighbor LATERAL | The admitted form orders ascending by distance with `NULLS LAST` and uses a fixed positive literal limit. The distance key must pair an enclosing geometry with a lateral-source geometry. Correlation is restricted to that key. An inner-join `ON` predicate reads only that join’s inputs. Consult the relation entry for the remaining placement restrictions. |
| Grouping and aggregates | Check group-key types and aggregate entries separately. The matrix describes null handling, result types, aggregate `FILTER`, and the restricted form of `DISTINCT` aggregates. Aggregate `ORDER BY` is excluded. |
| Windows | `ROWS` and `GROUPS` offsets use constant bigint values. For `RANGE`, offset admission depends on the single ordering key: the matrix specifies integer, constrained numeric, float8, date, timestamp and interval cases. Consult the exclusions for unsupported offsets and window placements. |
| Constants and casts | Look up typed parameters and nulls, literal forms, permitted casts and type modifiers. Admission of a cast does not mean that rounding, truncation or arbitrary modifier checks are supported. |
| Timestamps and decimals | Look up timestamp, date and interval literal and arithmetic entries, and the decimal constant, conversion and aggregate entries. Time-zoned timestamps and calendar-month interval values outside the stated window-frame use are excluded. |
| Scalar overloads | Match argument types and optional arguments to the exact expression entry. For example, `ST_Transform(Geometry, int4 literal or NULL)` is admitted, while text projection overloads are excluded. `ST_MakeValid` styles, including linework, and `ST_CollectionExtract` selectors, including `3`, have specific rules in the matrix. |

## Geometry and geography execution

| Operation and input | Verified execution or limit |
| --- | --- |
| `ST_Distance` on geometry | Planar geometry distance is distinct from geography distance. The `<->` geometry operator binds to the same distance procedure. Check the expression entry and the input declarations for the applicable route. |
| `ST_DistanceSphere` on geometry | The documented point overload measures lon/lat points on a sphere. The optional radius selects the sphere. Without it, the WGS 84 mean sphere returns metres. The entry specifies SRID and empty-input behavior. |
| Geometry cast to geography, and `ST_Distance` and `ST_DWithin` on geography | Live tests cover WGS 84 Point, LineString, Polygon, their multi families and nested GeometryCollection. Distance and radius use metres. The optional strict `use_spheroid` argument defaults to `true`. `false` selects a sphere and `NULL` is honored. These tests do not establish non-WGS 84 measurement support. |
| `ST_MakeLine` on two XY Points | The frontend admits the Geometry/Geometry signature. GPU execution constructs a LineString from XY Point operands, each a row value or a constant; present non-Point or non-XY operands are refused. The line can be returned or passed to consumers such as `ST_NPoints`, `ST_Intersects` and `ST_Distance`, subject to their input limits. `ST_Length(ST_MakeLine(a, b))` measures the pair directly. See [Spatial functions and geometry semantics](spatial-functions-and-geometry-semantics.html#constructors-and-encoding) for NULL, EMPTY and SRID behavior. |
| `ST_Transform` | Literal target SRID admission is not itself evidence of a runtime transformation route. |
| Other admitted forms | Runtime coverage is unverified where an operation and its input declarations lack route evidence. Consult the matrix’s operation-specific limits and the execution tests before relying on a route. |

The geography coverage is checked in the live tests for {repo}`distance <crates/execution/tests/live/geography_distance_live.rs>`, {repo}`distance within a radius <crates/execution/tests/live/geography_dwithin_live.rs>` and {repo}`geometry families <crates/execution/tests/live/geography_family_live.rs>`.

## Diagnostics

The frontend reports `Compiled`, `NeedsBindings` or `Invalid`, with stable codes and byte offsets when the raw parser exposes them. The generated diagnostic and exclusion entries describe frontend outcomes. Execution can still refuse an admitted form when the required backend capability or input route is unavailable.

```{include} _generated/sql-admission.md
```
