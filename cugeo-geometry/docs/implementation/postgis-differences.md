<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Differences from PostGIS

When comparing cuGeo with PostGIS, use the rule for the operation and route
being compared. The reference profile is PostgreSQL 18.6, PostGIS 3.6.4 and
GEOS 3.14.1. There is no single tolerance for every numeric result.

## Numeric comparisons

Box extrema order `-0` below `+0`, making their zero signs independent of
vertex order. PostGIS keeps the later of equal ordinates, so bitwise comparisons
can differ: `ST_XMin('POLYGON((0 1,-0 0,1 0,0 1))')` gives `-0` in cuGeo and
`+0` in PostGIS. Use this signed-zero rule when comparing box ordinates;
the [Box contract](../../backends/cuda/contracts/geometry-functions.md)
specifies it. An axis that holds a NaN ordinate gives NaN for both its
extrema in cuGeo. PostGIS's box keeps a NaN only when it is the last
ordinate read, so `ST_XMax(ST_MakeEnvelope(1, 2, 'NaN', 4))` is `1` there
and NaN in cuGeo.

`ST_Area` of a polygon, of an overlay result and of a grouped Point hull is
within a stated tolerance `B` of the exact area, as PostGIS's is, so the
two differ by at most `2B`; `B` grows with each ring's point count, extent
and perimeter. Rings of small integer coordinates (up to `2²⁰`, at most 512 points)
have their exact area in both. Compare areas within `2B`, and expect a
filter or `ORDER BY` on an area to resolve either way where it lies within
`B` of the threshold or of a tied area. Where ordinate differences overflow
double precision, PostGIS can return infinity for a finite area or NaN for
one beyond the double range; cuGeo returns the finite area and infinity.
The [area contract](../../backends/cuda/contracts/geometry-functions.md)
states `B` and these cases.

Polygon overlays preserve operand vertices exactly. Computed crossings are
within `4 ε S` of GEOS's double-double crossings, where `ε = 2⁻⁵²` and `S`
is the largest operand coordinate magnitude. Areas are within `2B` where
rings match, otherwise within `8 ε S²`. Near-degenerate and nested overlays can
differ in part or vertex count; snap-rounded retries agree up to the coarser
grid, rather than ring for ring. These bounds and exceptions belong to the
[overlay numerics contract](../../backends/cuda/contracts/geometry-overlay.md).

Pair distances (`ST_Distance`, `ST_DWithin` and the nearest searches) are
within `2⁻⁴⁵ S + 2⁻⁵¹⁰` of PostGIS's, where `S` is the largest finite
coordinate magnitude of the pair, so compare them within that band. Zero,
`ST_DWithin(..., 0)` and whether a point lies inside a ring are decided
exactly, and that is where the two engines can disagree outright:

- PostGIS can report a distance of zero, and `ST_DWithin(..., 0)` true, for
  disjoint inputs. This happens for a point within rounding of a long
  edge's line, for nearly collinear segments, and for gaps whose squares
  underflow, below about `1.5e-162`. cuGeo reports a positive distance and
  false; between two Points that distance is the gap itself. With
  coordinates beyond about `1e52` the band itself exceeds the
  single-precision maximum, and there cuGeo's distance for a point within
  rounding of a long edge's line can reach it and be NULL.
- PostGIS can report a small positive distance, or the wrong side of a ring,
  for a point on an edge. cuGeo reports zero and the exact side.
- A line and a polygon whose first vertex lies in the shell: PostGIS measures
  to the nearest hole, cuGeo to the first hole holding that vertex. They
  differ only for overlapping holes or holes outside the shell.
- A line or ring with one vertex is that point in cuGeo; PostGIS ignores it.
- cuGeo compares the boxes of a line or polygon and a polygon exactly; PostGIS
  compares rounded single-precision boxes, which can touch where the exact
  ones do not. There PostGIS reads the polygon's rings, and can fail on a ring
  that is not closed, where cuGeo reads none.
- A Point with an infinite coordinate lies inside no ring, and its distance
  is NULL unless it equals an endpoint of a segment: there the distance is
  zero and the Point lies on every ring through that vertex. PostGIS can
  count ring crossings with such a Point and report another distance.

In `ST_DWithin` and the nearest searches, a pair whose PostGIS distance lies
within the band of the radius, or of the `k`-th distance, can fall on either
side. The
[pair-distance contract](../../backends/cuda/contracts/distance-pairs.md)
states the value, the bound and these differences.

`ST_DistanceSphere` is within `2⁻⁵⁰` radians times the radius of PostGIS's,
plus `1e-8` metres for the two-argument form, which PostGIS rounds to
`1e-8` metres and cuGeo does not. With a NaN coordinate the two-argument form
returns NaN, where PostGIS returns 0. The
[ST_DistanceSphere contract](../../backends/cudf/contracts/point-pair-metric.md)
states the value and these differences.

Buffers can differ at rounded crossings, arc vertices, ring starts and part
order. Their floating and snap-rounded paths have different comparison rules
from overlays; see [buffer derivation](../../backends/cuda/contracts/geometry-functions.md).
Grouped Point hulls use exact hull membership, which can differ from GEOS on
nearly collinear or extreme-scale inputs; see
[grouped hull numerics](../../backends/cuda/contracts/grouped-point-hull-area.md).

`ST_ConvexHull` returns the convex hull of its input on every row; GEOS
3.14.1's hull is not always convex or covering, and cuGeo does not copy
those answers. Wherever PostGIS returns the convex hull, cuGeo returns the
same geometry bit for bit. These inputs differ:

- Coordinates whose orientation differences or products overflow or
  underflow binary64, roughly beyond `1e154` or below `1e-154`. GEOS can
  collapse a triangle to a LineString: for
  `MULTIPOINT((0 0),(2e-323 0),(0 2e-323))` PostGIS returns
  `LINESTRING(0 0,0 2e-323)` and cuGeo the triangle. GEOS can also misorder
  its radial sort and return a ring that is not convex, or that crosses
  itself.
- More than 50 points with repeats in a thin band falling more steeply than
  45 degrees. GEOS keeps every point when its octolateral reduction
  collapses, and its scan then keeps reflex vertices: on a 77-point band
  PostGIS returns a 38-vertex ring that is not convex, where the hull has
  13 vertices.
- Some rows mixing extreme magnitudes make GEOS read past the end of its
  point array, and the PostgreSQL backend can crash. cuGeo returns the hull.

The [convex hull contract](../../backends/cuda/contracts/geometry-functions.md)
specifies the hull, and its oracle records PostGIS's answer beside the exact
hull for each of these cases.

Float64 aggregation has a separate rounding contract. The tolerance mode's
generic SUM/AVG and fused KNN average round the exact total once to
nearest-even; PostgreSQL's running transitions can round or overflow in a
different order. The ordered AVG mode preserves PostgreSQL's transitions and
errors. The [Float64 aggregate contract](../../backends/cudf/contracts/ordered-average.md)
defines which mode a stage requests; do not apply overlay tolerances to these
aggregates.

## Predicates on transformed geometry

`ST_Transform` moves vertices, and its coordinates agree with PostGIS's
within 1 micrometre when both select the same operation. See the
[coordinate transformation contract](../../backends/cudf/contracts/expressions.md#coordinate-transformation-st_transform)
for the route and its numerical tolerance. A predicate over transformed
geometry is exact for the coordinates cuGeo's transform produced. Where a pair
is closer to a boundary than that tolerance, such as `ST_DWithin` at a radius
within one double of the distance, cuGeo and PostGIS can both be right for
their own coordinates and still disagree.

PostGIS can also disagree with the exact answer at its own coordinates. In
SRID 4326 the Point `POINT(3.25 35.125)` lies on the east edge of the square
with corners `(3 35)` and `(3.25 35.25)`. Transformed to SRID 32631, the edge
is a straight segment about 5.4 cm from the Point. PostGIS's `ST_Distance` is
`0.05396504513536181` m, and the exact distance between PostGIS's own
transformed coordinates is about `4.7e-16` m longer. PostGIS's
`ST_DWithin` at that radius is true; the exact answer is false. At a positive
radius this close to the distance, the
{repo}`pair-distance contract <backends/cuda/contracts/distance-pairs.md>`
accepts either answer; at radius 0 and in `ST_Intersects`, cuGeo's answer is
exact.

## Results without ORDER BY

An unordered query promises the multiset of rows, including duplicates, not
PostgreSQL's physical row order. Compare bags unless the query orders its
result. A window's `ORDER BY` defines its window computation, not final output
order, and rows tied on all ordering keys have no additional stable order.
The [result ordering](../../backends/cudf/contracts/result-streams.md#batches) and
[window contracts](../../backends/cudf/contracts/window.md)
specify these rules. Use enough final `ORDER BY` keys to distinguish rows when
their presentation order matters.

## Errors and diagnostic text

Use diagnostic codes, statuses and refusal classes to classify failures.
The [SQL interface](../../crates/sql/src/lib.rs) exposes codes and
optional byte offsets; it does not promise PostgreSQL parser message text.
Native value-domain errors explicitly promise PostgreSQL/PostGIS text where
the [stage status contract](../../backends/cudf/contracts/statuses.md)
states it, including negative radii and mixed SRIDs. There is no general
GEOS exception-text guarantee: invalid polygon topology can be a capability
refusal rather than PostGIS's XX000, as
[Invalid polygons](../site/guide/explanation/why-a-geometry-can-have-bounds-and-still-fail-a-predicate.md) explains.
If several rows raise, batching can change which message appears first;
the [Float64 arithmetic contract](../../backends/cudf/contracts/expressions.md#generic-float64-arithmetic-every-implementations-expression-evaluator)
bounds that behavior.

cuGeo raises a row error only when the result needs the erroring value.
For example, both `b <> 0 AND a / b > 1` and
`a / b > 1 AND b <> 0` reject a zero divisor without error. FALSE absorbs an
AND operand's error; TRUE absorbs an OR operand's error. A filtering NULL
also rejects an AND condition. In a Boolean output, NULL alone does not
determine `NULL AND error` or `NULL OR error`.

CASE reads only the selected arm. A filter can exclude an erroring output
value, and LIMIT can discard such a value without raising. LIMIT still
requires the ordering keys, predicates and aggregate inputs that select its
rows; an error cannot be used to choose different successful rows. The
[expression contract](../../backends/cudf/contracts/expressions.md)
and [LIMIT contract](../../backends/cudf/contracts/limit.md) describe
that demand. PostgreSQL can raise on an unused value because of its own
planning or evaluation order. Fixtures retain such errors explicitly beside
expected full results from an independent input-based model. Selection
among multiple demanded errors is unspecified.

## SRIDs and geography

Literal SQL constructors admit SRID zero; this restriction does not exclude
nonzero SRIDs on source data. Without an explicit label override, an
undeclared uniform SRID-0 decode refuses a nonzero embedded SRID, even if
every row carries the same SRID. PostgreSQL accepts those rows in an
unconstrained geometry column. Declare
the column's actual CRS through its GeoParquet/GeoArrow metadata or the
embedding adapter's SQL catalog, as [CRS and units](../site/guide/explanation/how-coordinates-determine-distance-and-area.md)
explains. The [decode status contract](../../backends/cudf/contracts/statuses.md)
reports this as `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` (0A000), selected from final typed
encoded-SRID row evidence. Contradictions in normalized imports under SRID 0
remain `CUGEO_GEOMETRY_CUDF_DATA_CONTRACT`, with no PostgreSQL SQLSTATE.
Spatial operations perform their own mixed-SRID checks without
transforming coordinates. `ST_Covers` handles EMPTY before its CRS check;
`ST_Distance` checks CRS before returning NULL for EMPTY. See the
[SQL CRS contract](../../crates/sql/README.md),
[SDK profile](../../backends/cuda/contracts/profile.json) and
[CRS and units](../site/guide/explanation/how-coordinates-determine-distance-and-area.md).

The [SQL support matrix](../../crates/sql/tests/fixtures/spatial-sql-support.json)
admits Geometry-to-Geography casts and Geography `ST_Distance` and `ST_DWithin`.
WGS84 geography `ST_Distance` measures the minimum over the represented
shapes. In spheroid mode, PostGIS can measure between locations selected by
spherical distance, which can give a different minimum. Geography `ST_DWithin`
uses the inclusive mathematical radius in meters. Near a rounding boundary,
PostGIS can return a different Boolean value. PostGIS can return 0 for
disjoint arcs a few millimeters or less apart, near the equator or on two
nearby meridians. In the
[stored PostGIS rows](../../backends/cuda/tests/geometry/fixtures/spheroid-arcs/native.jsonl)
(`positive-gap-*`), `LINESTRING(-20 0,20 0)` and
`LINESTRING(-10 1e-8,10 1e-8)`, about 1.1 mm apart, measure 0 in both
modes, as do 15 of the 17
[meridian rows](../../backends/cuda/tests/geometry/fixtures/spheroid-arcs/meridian-native.jsonl).
cuGeo returns the positive gap, and `ST_DWithin` at radius 0 returns
false. A result cuGeo cannot certify numerically raises
`CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED` (SQLSTATE `XX000`, no refusal class). A
segment with antipodal endpoints has no unique minor arc and is refused as
`missing_capability` (`CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`, SQLSTATE `0A000`).
[SDK geography distance contract](../../backends/cuda/contracts/distance-pairs.md#wgs84-geography).
SRID 4326 on Geometry does not select Geography: Geometry distances and
`ST_DWithin` radii remain in coordinate units. `ST_DistanceSphere` reads Points
as longitude and latitude in degrees and returns the radius's units, metres
without a radius. Its two-argument form is PostGIS's geography distance:
cuGeo runs it for operands of SRID 4326 or 0, in any combination, and refuses
other SRIDs as a missing capability, where PostGIS uses another geographic
SRID's spheroid or raises for a projected one. Non-Point operands are refused
as a missing capability.
