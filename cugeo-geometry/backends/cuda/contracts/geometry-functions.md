<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Per-row geometry measures and derivations

Owns: the contract of `cugeo_geometry_cuda_geometry_measure_device` and
`cugeo_geometry_cuda_geometry_derive_device` (declared in `include/cugeo/geometry/cuda/cuda_interop.h`).
Does not own: pair areas (`region-pair-area.md`) or how a backend aligns the
per-row results with its relations.

Both calls read one decoded geometry of either layout (Point, or region rows
of any family: LineString, Polygon, MultiPoint, MultiLineString,
MultiPolygon, and the Point rows of a mixed column) row by row, and are
blocking: they wait for `producer_stream`, run on the context stream and
return after the device work completed. Neither reads Z or M ordinates. An
EMPTY member of a Multi row (a ringless part, `cugeo_geometry_cuda_geometry_desc`) adds
nothing to a measure, a centroid or a buffer, as in PostGIS.

## Measures

One value and one validity byte per row (`values`/`valid`, `rows` entries):

| measure | value | NULL row | EMPTY row |
|---|---|---|---|
| AREA | binary64 planar XY area ("Area", below): per part its shell's area minus each hole's, parts added; 0 for points and lines | invalid | 0 |
| LENGTH | binary64 planar length of a LineString or MultiLineString row: the sum of its segment lengths ("Length and perimeter", below); 0 for every other family | invalid | 0 |
| PERIMETER | binary64 planar perimeter of a Polygon or MultiPolygon row: the sum of the segment lengths of every ring, shells and holes, of every part ("Length and perimeter"); 0 for every other family | invalid | 0 |
| NPOINTS | int32 stored vertex count (an EMPTY member counts zero); with `CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES`, each ring of a Polygon or MultiPolygon row counts its vertices less its closing one, as Presto's `ST_NumPoints` (Velox `StNumPointsFunction`), and every other family every vertex | invalid | 0 |
| XMIN, YMIN, XMAX, YMAX | binary64 exact box ordinate (signed zeros: "Box", below) | invalid | invalid |
| BOX | XMIN, YMIN, XMAX and YMAX from one pass over the row, in four planes of `rows` values (plane k at element k × `rows`; `values` holds 4 × `rows` binary64, 8-byte aligned) | invalid | invalid |
| TYPE | uint8 `family | dimension << 3` (CUGEO_GEOMETRY_CUDA family 1..7, CUGEO_GEOMETRY_CUDA_XY..XYZM) | invalid, 0 | the row's family and dimension |

`flags` is 0, or `CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES` with NPOINTS;
any other value is `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`.

`selected` (optional) is one device byte per row: a zero byte gives an
invalid value without reading the row. A GeometryCollection row (WKB
storage, from a `CUGEO_GEOMETRY_CUDA_ANY` decode) has a TYPE; every other measure refuses
it with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` when it is selected. A backend passes the rows
its relation reads.

A geometry decoded with `CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY` reports CUGEO_GEOMETRY_CUDA_XY for
every row: its TYPE code no longer tells an XYM record apart.

Box: the minimum and maximum of the ordinates, with -0 ordered below +0, so
the box does not depend on vertex order. An axis holding a NaN ordinate has
NaN for both its minimum and maximum (IEEE 754-2019 `minimum`/`maximum`).
PostGIS's running box keeps a NaN only where it is the last ordinate it
reads: `ST_XMax(ST_MakeEnvelope('NaN', 2, 3, 4))` is NaN in both, but
`ST_XMax(ST_MakeEnvelope(1, 2, 'NaN', 4))` is 1 there, a reference defect,
and NaN here. PostGIS's box keeps the later of two
equal ordinates, so the sign of a zero box ordinate can differ from the
reference's: `ST_XMin('POLYGON((0 1,-0 0,1 0,0 1))')` is +0 there and -0
here.

A Point with NaN or infinite X or Y (Point intake admits one) measures as
PostGIS 3.6.4 measures it: its box ordinates are its own X and Y, NPOINTS is
1, and AREA and LENGTH are 0. Its CENTROID is the Point itself
(`tests/sdk/nonfinite_points.cpp` grades both against the reference).

### Area

A ring's area is half the absolute value of its shoelace sum over its
stored points, closure included; fewer than 3 points give +0. A row's area
is, per part, its first ring's area (the shell, whatever its orientation)
minus each other ring's, the parts added; a part whose holes exceed its
shell, as in invalid input, can make it negative, as the reference's is. For
finite ordinates the result lies within

B = sum over rings r of [gamma(n_r + 4) W_r L_r + n_r eta]
    + (R + 1) u sum over rings r of |A*_r| + eta

of the exact area A* of the same definition, where n_r is ring r's point
count (closure included), W_r its box's larger side, L_r the sum over its
edges of |dx| + |dy|, A*_r its exact area, R the row's ring count,
u = 2^-53, eta = 2^-1074 and gamma(m) = m u / (1 - m u). The reference's
`ST_Area` lies within B of A* too, so the two differ by at most 2B;
`tests/geometry/exact_area.hpp` states the exact model and B for the
tests, which compare against the model within B and against the reference
within 2B. No summation order is promised. Further:

- A ring whose ordinates are integers of magnitude at most 2^20, with at
  most 2^9 points, or such a ring scaled by a power of two within the
  normal range, has its exact area, and so does a row of at most 2^9 such
  rings of one scale.
- An exact zero is +0, never -0, and a ring whose x ordinates or whose y
  ordinates are all equal has area +0.
- Finite ordinates never give NaN: the area is +inf (-inf for holes
  beyond their shells) only when A* is proven to round beyond the largest
  finite binary64, and +0 or a subnormal within B when it falls below the
  subnormal range. A row with an ordinate of magnitude 2^400 or more is
  measured in double-double arithmetic, far within B of A*; when its area
  rounds beyond binary64 without that proof, it is the largest finite
  binary64, within B of A*. A NaN ordinate
  in a ring of 3 or more points gives NaN; an infinite one gives NaN or
  +inf.
- The same row gives the same bits wherever it is measured: this measure,
  the region-pair areas (`region-pair-area.md`) and the region union's area
  output (`region-union.md`, "Area output"), whatever the row's position,
  selection or launch.
- A predicate or ORDER BY on a computed area can resolve either way for a
  row whose area lies within B of the threshold or of the area it ties
  with. A fixture that asserts on such a tie keeps its areas exact under
  the integer rule above.

Reference defect: where ordinate differences overflow binary64 (ordinates
about 1e308 apart), the reference's sum overflows even where the area is
finite: PostGIS 3.6.4 gives
+inf for `ST_Area('POLYGON((-1.7976931348623157e308 0,
1.7976931348623157e308 0, 0 1e-300, -1.7976931348623157e308 0))')`, whose
area is about 1.8e8, and NaN for `POLYGON((-1.7976931348623157e308 0,
1.7976931348623157e308 0, 1.7976931348623157e308 1.7976931348623157e308,
-1.7976931348623157e308 0))`, whose area exceeds binary64. The engine
answers about 1.8e8 and +inf. PostGIS 3.6.4 also gives NaN for the flat
ring `POLYGON((0 0,s s,7s 7s,0.2s 0.2s,0 0))`, s = 2^950, whose area is
0 (the engine: within B of 0), and for a square
of side 2e300 with a hole of side 1e300, whose area 3e600 exceeds
binary64 (the engine: +inf).

### Length and perimeter

The length of the segment between consecutive stored vertices (x0, y0) and
(x1, y1) is sqrt((x1 - x0)^2 + (y1 - y0)^2) in exact real arithmetic on the
stored binary64 XY; a row's exact length L is the sum of the lengths of its
measured segments (LENGTH: every member line; PERIMETER: every ring of every
part). An EMPTY member adds nothing; coincident members each count. Units and
CRS are the input's: planar, no unit conversion and no geodesic meaning.

Exact results: a NULL or unselected row is invalid with value 0; an EMPTY
row, and every row of a family the measure does not sum, is +0; a row whose
exact length is zero (every segment between equal vertices) is +0, and a
zero-length segment adds exactly nothing. Where every segment length and
every partial sum of them is a binary64 value (small-integer or few-bit
dyadic coordinates with axis-parallel or Pythagorean segments), the result
is L. No result is negative, -0 or NaN.

Accuracy: every other result lies within 1e-13 max(1, L) of L. The scale is
the result, not the coordinate magnitude: a far offset costs no accuracy,
and a row longer than its extent (a zigzag) is graded at its own length. The
floor of 1e-13 input units covers results below 1 unit; segments with
subnormal or underflowing squared differences may measure 0 within it.
Derived values, such as a length divided by 1000, are graded by the same
rule on the derived value. With u = 2^-53 and n the row's segment count, each
segment length rounds within a few u of its own length. A row of more than
32 vertices is summed in 32 lanes, each keeping the rounding error of every
addition in a second term, and the lane sums join in at most 12 roundings,
so the sum lies within 13 u L + O((n u)^2) L of the sum of the segment
lengths: the bound holds for rows of fewer than 2^31 segments.

Agreement with PostGIS: the result lies within
1e-13 max(1, R) + (n - 1) u R of R, PostGIS 3.6.4's binary64 `ST_Length` or
`ST_Perimeter` of the row. The second term bounds the rounding of the
reference's sequential sum of the n segment lengths; this engine sums in an
order fixed by the row's vertex count, so the bits can differ. Where
(n - 1) u exceeds 5e-11 (more than about 450,000 segments) the row is
graded against L only (reference rounding divergence, below).

For one build and device architecture, a row's result depends only on its
stored XY, never on its position in the batch or on the other rows or their
selection, so two evaluations of `ST_Length(g)` in one query agree; results
can differ across architectures within the accuracy bound.

Exceptional results: a finite segment whose squared length overflows binary64
gets its finite length. The result is +Inf only when L exceeds `DBL_MAX` or
rounds to +Inf, as for `MULTILINESTRING((0 0,1e308 0),(0 0,1e308 0))`.

Reference divergences, where the oracles grade against L instead of R:

- Reference defect: PostGIS 3.6.4 returns +Infinity for a segment longer
  than about 1.34e154, though its length is finite
  (`LINESTRING(0 0,1e200 0)` is 1e200 here). The oracles record those rows
  as reference defects.
- Reference rounding divergence: a row whose (n - 1) u exceeds 5e-11, where
  the reference's sequential sum may lie farther than the agreement band
  allows from L. The result meets the accuracy bound.

`ST_Length(ST_MakeLine(a, b))` runs the point-pair metric
(`backends/cudf/contracts/point-pair-metric.md`), not this measure.
It can differ from `ST_Length` of the same two-point LineString within
1e-13 max(1, L), except for a segment whose squared length overflows: the
point-pair metric returns +Inf there, as PostGIS does, and this measure the
finite length.

## Derivations

Row i of the output derives from row i of the input; a NULL row stays NULL.
`flags` is 0, `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL` with CENTROID, or
`CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS` with INTERSECTS_OPERAND
(`intersects-operand.md`); any other value is `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`.

- CENTROID (Point output, XY, Z and M slots 0): an EMPTY row gives POINT
  EMPTY; with `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL` it gives NULL, as
  Presto's `ST_Centroid` (Velox `StCentroidFunction`) does. The output's
  family and axes are Point and XY either way. A NONEMPTY Point-layout row
  gives its own X and Y bits, NaN, infinities and -0 included. A NONEMPTY
  region row gives the centroid its dimension defines, over the stored
  binary64 XY in exact arithmetic, within the tolerance below:
  - Polygon, MultiPolygon: area-weighted when the row's area A is nonzero.
    Every ring contributes its absolute area and the matching first
    moments, a shell added and a hole subtracted whatever its stored
    orientation. A ring that is not simple counts its net signed area,
    lobes of opposite orientation cancelling. No validity check: holes
    outside shells and overlapping parts give the definition's value,
    which may lie outside the row. When A is 0, length-weighted over every
    segment of every ring, shells and holes; when every ring has zero
    length, the mean of each ring's first vertex.
  - LineString, MultiLineString: length-weighted (weight the segment
    length, position its midpoint); a zero-length segment or line weighs 0.
    When every line has zero length, the mean of each line's first vertex.
  - Point, MultiPoint: the mean of every member, duplicates counted.
  - An EMPTY member adds nothing.

  Dimension choice: the row is area-weighted exactly when its computed area
  is nonzero. That is exact in two classes: a row falls back when each of
  its rings is exactly collinear and every vertex difference within each
  ring is exact in binary64 (axis-parallel rings, repeated vertices,
  `POLYGON((1e6 5e6,1000002 5e6,1000002 5e6,1e6 5e6))`), and a row is
  area-weighted when |A| > 3 gamma(N + 9) W: N the row's vertex count,
  gamma(m) = m 2^-53 / (1 - m 2^-53), W half the sum over every segment k
  of every ring of |x[k] - x[0]| |y[k+1] - y[k]| + |y[k] - y[0]| |x[k+1] -
  x[k]|, (x[0], y[0]) the ring's first vertex, with no product subnormal.
  Between them (an area that cancels to 0 or lies within that bound) either
  choice is the contract's.

  Tolerance: each ordinate lies within tau = 1e-13 K max(1, M) of the exact
  centroid's. M is the row's largest |x| or |y| over every vertex, in the
  input's units; K is 1, or for an area-weighted row the sum of its rings'
  absolute areas over |A| (1 for one simple shell). A row with K above 1e3
  is ill-conditioned: only its state and dimension are graded. A row with a
  ring of nonzero area that is not simple (two of its edges share a point
  other than consecutive edges' common vertex) is computed by the same
  definition but not held to the tolerance, a stated divergence: its lobes'
  areas may cancel, and the centroid may lie far beyond M, where no arithmetic
  of fixed precision attains a tolerance in units of M; its state,
  dimension and finiteness are graded. Exact: NULL
  and EMPTY, the output type, dimension and SRID, the dimension choice
  outside the band above, and a result that is one stored vertex (a Point
  row, a MultiPoint with one NONEMPTY member, a row that falls back to one
  first vertex), whose bits are that vertex's but for the sign of a zero.

  Every finite row has a finite centroid: a row whose sums overflow
  binary64, or whose weight is below 2^-900, is computed again with every
  vertex difference, cross product, weight and moment term carried as a
  double-double and its own exponent, so no fan quantity overflows or
  underflows whatever the magnitudes one ring mixes. Each ordinate of such
  a row is clamped to the binary64 range.
  An area-weighted centroid beyond that range (possible only where a hole
  lies outside its shell or a ring is not simple) gives the largest finite
  value of its sign; the exact model rounds it the same way.
  The result is a function of the row's stored coordinates and structure
  alone: the same bits at any row position, in any batch, under any
  `selected` and launch configuration, on one build and device
  architecture.

  Agreement with PostGIS 3.6.4: each ordinate lies within
  (1e-13 + (n - 1) u) K max(1, M) of R, the reference's `ST_Centroid`, for a
  row of n vertices and u = 2^-53; the second term bounds the rounding of
  the reference's sequential sums. A row in the band above may take the
  other dimension. The oracles (`tests/sdk/centroid_tolerance.hpp`,
  `tests/geometry/fixtures/centroid-oracle.tsv`) grade against the exact
  centroid only, and record a reference divergence, where:

  - Reference defect: finite input overflows the reference's sums, and it
    returns a NaN or infinite ordinate where cuGeo returns the finite
    centroid (`MULTIPOINT((1e308 0),(1e308 1))`: PostGIS
    `POINT(Infinity 0.5)`, cuGeo `POINT(1e308 0.5)`;
    `POLYGON((-1e300 0,1e300 0,1e300 1,-1e300 1,-1e300 0))`: PostGIS
    `POINT(NaN 0.5)`, cuGeo `POINT(0 0.5)`).
  - Reference rounding divergence: (n - 1) u exceeds 5e-11 (more than about
    450,000 vertices), or R lies farther than (n - 1) u K max(1, M) from the
    exact centroid. PostGIS's cross products of a thin ring cancel
    (`POLYGON((0 0,1.1 1.3,2.2 2.60000001,0.77 0.9100000100000001,0 0))`:
    Y 1.2265217437525526, exact 1.226521743544207), and its squared lengths
    underflow to a point mean
    (`MULTILINESTRING((0 0,0 1e-200),(10 0,10 3e-200))`: PostGIS
    `POINT(5 0)`, exact `POINT(7.5 1.25e-200)`).
- ENVELOPE (region output): the exact XY box ("Box", above) as a Point
  (zero width and height), a two-vertex LineString (zero width or height) or
  the closed Polygon ring `(xmin ymin, xmin ymax, xmax ymax, xmax ymin, xmin ymin)`;
  an EMPTY row is returned as stored, with its family, dimension and EMPTY
  members, as PostGIS returns it (`MULTIPOINT(EMPTY,EMPTY)` gives
  `MULTIPOINT(EMPTY,EMPTY)`). A NONEMPTY row's EMPTY members do not widen
  its box. A selected Point with NaN or infinite X or Y has no region row
  (region XY is finite): the call returns `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` naming the
  lowest such row, where PostGIS 3.6.4 returns a Point, LineString or
  Polygon of those ordinates.
- BUFFER (region output): PostGIS `ST_Buffer(g, d)` with
  `quadrant_segments` (1 to 65536) per quarter circle, for every family.
  The one style is the default one: round caps and round joins on both
  sides of a line. The curve passes (`device/geometry_buffer.h`, parallel
  within a row: `region-union.md`, "Buffer curves") build each part's raw
  offset curves: a point's circle (`4 * quadrant_segments + 1` vertices from
  `(x + d, y)` clockwise), a line's two-sided curve with round caps, a
  closed line's two ring sides (the inner side only when the distance does
  not erode the ring: its box, or for a triangle its incircle), each polygon
  ring offset to its outer side or eroded by `d < 0` (shells and holes
  eroded completely skipped), rings oriented by their signed area, and a
  ring curve of a ring of at most 8 points dropped when every vertex and
  segment midpoint lies within `0.99 |d|` of the ring (inverted). Every
  input is first cleared of repeated points and simplified within
  `|d| / 100`; a join whose two offset ends lie within `|d| / 1000` of each
  other is one vertex, and a curve drops a vertex within `|d| * 1e-4` of the
  last one it kept.
  Against the reference PostGIS 3.6.4 / GEOS 3.14.1
  (`tests/geometry/fixtures/buffer-oracle.tsv`, and
  `buffer-max-quad-oracle.tsv` for 65536 quadrant segments), row states, families,
  polygon and hole counts, ring vertex counts and directions (clockwise
  shells, counterclockwise holes), which curves exist, and refusals with
  their class and row are exact. Coordinates match within the BUFFER
  tolerance tau = 2^-46 max(S, |d|) (64 eps max(S, |d|)), S the largest
  finite ordinate magnitude of the input row: each result ring pairs with a
  reference ring of the same vertex count and direction such that the
  vertices of either, in ring order from any start vertex, lie within tau of
  the other's boundary at positions that go once around it, none more than
  2 tau behind the one before. Result rings are simple and no two cross,
  decided exactly: each ring has at least three distinct vertices, no edge
  turns back along the one before it, and no two edges of one ring that are
  not consecutive share a point; two rings share no segment, and wherever
  they meet, inside an edge or at a vertex, the edges of one there lie on
  one side of the other's. Within a polygon, also decided exactly, the
  touch points join the rings without a cycle (no two rings touch twice and
  no chain of touches returns to its first ring), so the interior is
  connected, and each hole lies inside its shell and outside the polygon's
  other holes. Other touches at points pass. Whether a polygon lies inside
  another is decided only within tau, through the pairing. Polygons and
  holes pair in any order, and the areas differ by at most about tau times
  the perimeter.
  The reference rounds offset-corner crossings from extended precision and
  arc vertices from correctly rounded host trigonometry; the engine
  evaluates both in binary64 with device math (an arc vertex is the center
  plus `|d|` times a rotation by an exact multiple of pi through
  `sincospi`). Two classes may differ in vertex
  counts and are compared by boundaries within tau and by area: a row whose
  vertex filter distance is below the coordinate resolution
  (`|d| * 1e-4 < 2^-40 S`, where the reference can keep a recomputed copy of
  an arc start), and a near tie, where a quantity that decides a count (arc
  steps at a half integer, a filter distance against `|d| * 1e-4`, a join's
  ends against `|d| / 1000`, a simplification distance against `|d| / 100`,
  an erosion or inversion comparison, a ring area's sign at rounding level)
  lies within 2^-40 relative of its threshold, and either side is accepted.
  The engine differs from the reference on purpose:
  - Right-side reversals: where a ring or line turns back on itself (a
    spike or a crack), the reference's arc around the tip of a right-side
    offset passes behind the vertex, so its buffer of a counterclockwise
    shell at `d > 0`, a clockwise shell at `d < 0`, a clockwise hole at
    `d > 0` or a counterclockwise hole at `d < 0` misses the region within
    `|d|` of the tip (PostGIS 3.6.4: `POLYGON((0 0,10 0,10 10,0 10,0 5,-5
    5,0 5,0 0))` at `d = 1` has area 149.56072257612897 and leaves
    `POINT(-5.5 5)` out; the same ring reversed has area
    152.68216772838707). The engine's arc passes around the tip on either
    side, so its answer does not depend on ring direction; the oracle rows
    of this kind (`REFERENCE_DEFECTS` in `tools/geometry_buffer_oracle.py`)
    expect the reference's buffer of the reversed ring.
  - A ring whose box's width times height overflows binary64 (ordinates
    beyond about 1e154) is oriented exactly (`planar::counterclockwise`:
    the sign of its area when simple), where the reference reads it as
    clockwise and can answer a wrong POLYGON EMPTY.
  - A ring curve whose inversion test meets a NaN distance is kept; the
    reference drops it.
  - Rows of extreme magnitude: the engine gives the correct buffer while
    its curves and their noding stay within binary64 (a quadrilateral of
    size 1e300 at distance 1e150 gives the quadrilateral on the
    snap-rounding grid), and makes the call `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` naming the
    lowest row whose curves leave it (a quadrilateral from -1e308 to 1e308,
    whose edge vectors overflow, at distance 1e150; below), never POLYGON
    EMPTY. PostGIS 3.6.4 answers POLYGON EMPTY to both, or fails internally
    (`tests/sdk/buffer_chunks.cpp`).
  - Rows with a NaN or infinite ordinate: the reference refuses every one;
    the engine refuses Points only (below), and its curve passes and union
    finish on the other rows
    (`tests/geometry/fixtures/buffer-nonfinite-oracle.tsv`).
  The region union engine (`region-union.md`) then nodes and unions each
  row's curves into Polygon or MultiPolygon rows (clockwise shells,
  counterclockwise holes). `d <= 0` for points and lines, an eroded-away polygon, and EMPTY
  give POLYGON EMPTY. A non-finite `d` (NaN or either infinity) fails the
  call with `CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE` and PostGIS's message ("GEOSBuffer:
  IllegalArgumentException: BufferOp::getResultGeometry distance must be a
  finite value", SQLSTATE XX000) when a selected row is neither NULL nor
  EMPTY; otherwise EMPTY rows give POLYGON EMPTY and NULL rows NULL, as
  PostGIS 3.6.4 answers an EMPTY row before GEOS reads the distance. An
  unselected row reads as NULL, so the call raises only for the rows its
  caller selects: the caller selects the rows its query evaluates. One
  reduction over the row states (`first_nonempty_row`,
  `device/buffer_rows.cu`) decides it before any curve is built. Before
  it, a second reduction refuses a selected Point with NaN or infinite X
  or Y with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` naming the lowest such row; PostGIS fails
  that buffer with "Geometry contains invalid coordinates". A row whose
  noded curves the engine finds inconsistent is run again, alone, by the
  engine's snap-rounding noder (`region-union.md`), as GEOS hands
  such a row to its fixed-precision retry (12 decimal digits, then fewer):
  the answer is valid, on a binary grid of about 46 bits of the row's
  largest ordinate, and agrees with GEOS's up to the coarser grid, not ring
  for ring; every other row keeps its bits. A row is `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`
  only when even its snap-rounded curves fail (offset curves whose
  construction left binary64, as from -1e308 to 1e308 at a distance of
  1e150), naming
  the lowest such row; an unselected row derives NULL. No other row fails
  once snap-rounded (`region-union.md`, "Rows it still fails"), so BUFFER
  raises no evaluation error from its engine. A column whose buffer exceeds the context's device budget is
  buffered again a range of rows at a time (half the rows, halved again
  while a range exceeds the budget; a single row that does not fit is
  `CUGEO_GEOMETRY_CUDA_CAPACITY`) and the ranges' outputs are appended: every row depends
  on itself alone, so the output bits and any refusal are the whole
  column's (`tests/sdk/buffer_chunks.cpp`,
  `tests/geometry/buffer_row_ranges.cu`). GEOS 3.9's floating path also throws on some rows the
  engine nodes planar (self-overlapping lines 1e6 from the origin): those
  rows are buffered in floating point, within 1e-4 of the area of the
  buffer of the input moved to the origin by an independent model
  (`tools/buffer_area_model.py`). At a 1e9 offset the floating noding of
  such lines leaves noded edges that cross, and the engine snap-rounds them
  as GEOS does: within 2.8e-3, 1.3e-7 and 2.6e-7 of the model's area where
  PostGIS's answer is EMPTY or 3.3e-4 and 1.2e-3 off, reference divergences
  (`tests/geometry/fixtures/buffer-snap-oracle.tsv`).
- UNARY_UNION (region output): PostGIS `ST_UnaryUnion(g)` of each XY
  Polygon or MultiPolygon row on its own, as
  [areal-unary-union.md](areal-unary-union.md) states it: an EMPTY row as
  stored, a row with one polygon whose shell has a vertex as that Polygon
  with the input's bits, and any other row as the union of its polygons by
  the region union engine. A selected row of another family or with Z or M
  axes is `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`; a row whose union fails to evaluate is
  `CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED`, naming the row.
- CONVEX_HULL (region output): the convex hull of the row's vertices in
  PostGIS `ST_ConvexHull`'s form: every vertex of a Point, LineString,
  MultiPoint, MultiLineString or MultiPolygon row (a MultiPolygon's holes
  included), and only the shell of a Polygon row (GEOS's
  `Surface::convexHull` is its exterior ring's hull). Each distinct XY
  point is taken as its first occurrence in vertex order (`-0` and `+0` are
  equal). One distinct point gives that Point; two give the LineString of
  them in vertex order; three or more collinear give the LineString from
  the lowest point (least Y, then least X) to the other end; any other row
  gives a Polygon, the closed ring of its strict extreme points clockwise
  from the lowest. Every orientation is exact for all finite coordinates
  (`region_region::orient_finite`), so the hull is exact at any magnitude
  and every nonempty row is answered. The device passes
  (`src/device/geometry_hull.cu`) count each row's candidates, order them
  by X, then Y, then vertex index with two stable segmented sorts, and
  build every row's hull with the segmented pass the grouped Point hull
  shares (`src/device/segments/convex_hulls.cu`, over
  `src/geometry/monotone_hull.cuh`): one thread builds the lower and upper
  monotone chains of each chunk of a warp's size of a row's ordered
  candidates, and consecutive chunks' chains merge pairwise, level by level,
  at the exact tangents of the two chains, until one pair of chains spans
  the row. Each chain is a unique function of the row's points, so the hull
  equals Andrew's monotone chain over the whole row; a row of many vertices
  is built by many threads. When no row has more candidates than a chunk,
  or when that strategy's larger workspace is refused for capacity, one
  thread per row builds the same chains; a capacity failure of the smaller
  workspace returns `CUGEO_GEOMETRY_CUDA_CAPACITY`. Every output row is XY: an M
  ordinate is dropped, as PostGIS drops it, and a nonempty row with a Z
  ordinate, which PostGIS keeps, is `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` naming the lowest
  such row. A selected Point with NaN or infinite X or Y has no region row
  (region XY is finite): the call returns `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` naming the
  lowest such row, where PostGIS 3.6.4 returns that Point. An EMPTY row is
  returned as stored, with its family, dimension and EMPTY members, as
  PostGIS returns it. Where PostGIS's hull is the
  convex hull, the result is PostGIS's bit for bit. GEOS 3.14.1's is not
  always: an orientation whose difference or product overflows or
  underflows binary64 can collapse a triangle to a LineString or misorder
  the radial sort, leaving a ring that is not convex, and more than 50
  points in a band falling more steeply than 45 degrees, with repeats,
  keep reflex vertices; on some extreme rows GEOS reads past the end of
  its points and the reference's backend crashes. Those rows return the
  convex hull. The expected rows, PostGIS's or for those cases the exact
  rational model's beside PostGIS's answer, are
  `tests/geometry/fixtures/convex-hull-oracle.tsv`
  (`tools/geometry_hull_oracle.py`).

- BOUNDARY (Point or WKB output): planar XY Point, Polygon, MultiPolygon,
  empty and singleton LineString rows. Empty and singleton LineStrings give
  MULTIPOINT EMPTY. Point and Point EMPTY give POINT EMPTY. Polygon with no rings
  gives MULTILINESTRING EMPTY. MultiPolygon with no surviving rings gives
  GEOMETRYCOLLECTION EMPTY. One surviving ring gives LineString; two or more
  give MultiLineString. EMPTY polygon members contribute no ring. Ring order
  is source part order, then shell and holes; every copied binary64 XY,
  closure and repeated vertex is exact. There is no dissolve or reorientation.
  Point-layout input produces normalized Point storage; region-layout input
  produces WKB storage, including mixed Point/linear/EMPTY collection results.
  Selected present rows of other families or with Z/M are CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
  unselected and NULL rows become NULL without reading their geometry.
  Output storage owns all copied bytes and outlives the input. The independent
  stored PostGIS answers define typed EMPTY and single/multi distinctions;
  GeoPandas' GeometryCollection EMPTY for Points, MultiLineString EMPTY for
  empty MultiPolygons and one-member MultiLineString wrappers differ.

`selected` (optional) is one device byte per input row: a zero byte derives a
NULL row without reading the input row, so it is never refused. A backend
passes the rows its relation reads.

Outputs take the caller's identity (any assurance tag, `validity.md`, except
that a UNARY_UNION output, which copies single polygons, declares VALID only
over a VALID input; the input's SRID), and their family and axes masks are the union over the output
rows.
