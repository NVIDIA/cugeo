<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Pair distances of any geometry family

The pair interface measures planar Geometry or explicitly declared WGS84
Geography. The geography measurement rules are given below. Subsequent
sections describe planar Geometry.

Owns: the contract of `cugeo_geometry_cuda_measure_distance_pairs_device` (declared in
`include/cugeo/geometry/cuda/cuda_interop.h`) and of the warp-cooperative metric in
`src/geometry/distance.cuh` that the call and the region-capable cursors
share.
Does not own: Point/Region DWithin pairs with host results
(`proximity-semantics.md`), the Point/Region nearest cursor
(`point-region-nearest.md`), or how a backend forms the pairs.

## WGS84 Geography

The sphere and spheroid modes admit Point, LineString, Polygon, MultiPoint,
MultiLineString, MultiPolygon and nested GeometryCollection. Coordinates are
finite normalized longitude and latitude in degrees with SRID 4326. Z and M
remain stored and do not participate. Point, packed Region and validated WKB
resources use the same measurement semantics.

Line segments and ring boundaries follow the closed minor great-circle arc.
A Polygon includes the smaller spherical shell and its boundaries, excluding
hole interiors. A ring spanning two equal hemispheres has no smaller side.
Unresolved containment preserves zero as a possible minimum. Multi-geometries
and collections represent the union of their
nonempty members. Antipodal endpoints with no unique minor arc return
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED`.

Distance returns the least spherical or WGS84 ellipsoidal geodesic distance
over the represented sets, in meters. An intersection or containment yields
positive zero. Frozen Point and spherical numeric distances use 1 micrometer
absolute acceptance. The continuous ellipsoidal shape solver returns the
midpoint of an enclosing interval no wider than 32 micrometers. Its samples
and global bounds are described in [spheroid-arcs.md](spheroid-arcs.md).

An attained equator-to-arc meridian minimum uses the shared exact axis
witness in both modes. Its meter interval is computed from scaled degree
input, preserving positive subnormal distances even when radians underflow.
For example, `LINESTRING(-20 0,20 0)` and
`LINESTRING(-10 5e-324,10 5e-324)` have positive Distance and false DWithin
at zero. The frozen PostGIS observations report zero and true for these
disjoint arcs; independent rational meridian bounds grade this divergence.

Arcs on two meridians at most `2^-26` degrees apart, away from the poles,
with one latitude interval inside the other, use the shared nested-meridian
certificate in both modes, also from scaled degree input. For example,
`LINESTRING(0 -20,0 20)` and `LINESTRING(5e-324 -10,5e-324 10)` have
positive Distance and false DWithin at zero; the frozen PostGIS
observations report zero distance for these disjoint arcs. Independent
rational parallel-length bounds grade this divergence; the
[spheroid arc contract](spheroid-arcs.md#exact-axis-reductions) gives the
proof.

DWithin compares the mathematical minimum with the binary64 radius,
inclusively. A positive result has a feasible witness within the radius.
A negative result requires a strict greater-than proof over the represented
sets. Unresolved numerical evaluation returns
`CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED`. The operation uses no radius epsilon.

`CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR` takes each pair's mode from the `modes`
span (`count` bytes): 1 measures the pair on the sphere, 2 on the spheroid,
and 0 makes the pair NULL without evaluating it, as a NULL operand does, so a
caller folds a NULL SQL mode or a NULL radius into it; `radii_valid` is then
absent. Each pair runs only its own mode's evaluation, and the call is one
submission and one control read whatever the mix.

A NULL operand, radius or SQL mode produces NULL. Present operands with
different stored SRIDs return `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`; equal non-WGS84
SRIDs return `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`. An EMPTY operand yields NULL for Distance
and false for DWithin. A negative or NaN geography radius yields false.
Positive infinity covers every present nonempty admitted shape. Mixed SRIDs
precede EMPTY and radius handling.

The frozen native observations retain rounding and nearest-location
divergences. Independent mathematical models grade the exact radius
comparisons and the actual WGS84 shape minimum. [Point geography](point-geography.md)
describes adjacent radii and [spherical arcs](spherical-arcs.md) describes
the shared topology.

## Operands and pairs

`left` and `right` are decoded geometries of either layout: a Point column,
or region rows of any family (Point, LineString, Polygon, MultiPoint,
MultiLineString, MultiPolygon, mixed). Pair `i` reads `left_rows[i]` (or
`left_row` for every pair when the map is absent) and the right row likewise.
A map entry of `UINT64_MAX` is a missing operand (SQL NULL); any other entry at
or beyond its geometry's rows fails the call with `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`
naming the earliest such pair and side. The call is blocking: it waits for
`producer_stream`, runs one kernel on the context stream, reads the maps and
radius spans in place, copies nothing from the host and reads back one control
record. Z and M ordinates are not read.

## The value

Coordinates are binary64 values taken as exact reals.

Point sets:
- A Point part (a Point, a MultiPoint member, a Point-layout row or a Point
  row of a mixed column) is its point. A LineString part is the union of the
  closed segments between consecutive vertices; one vertex is that point.
- A ring is closed when its first and last vertices compare equal. Its curve
  is its vertex sequence. Its region is the points of nonzero winding number;
  a ring with no edge of nonzero length has an empty region.
- A Polygon part with shell `K` and holes `H1..Hm` is the closed region of
  `K` less the open regions of the holes, so hole curves belong to it. For an
  OGC-valid polygon this is its closed point set.
- An EMPTY part (no sequence, or a first sequence with no vertex) is skipped.

Part pairs:
- Point, line and point/line pairs measure the distance between their point
  sets: 0 exactly when they intersect.
- A polygon pair measures to a separating ring. Each test below is exact,
  "holds" means lies in the closed region, and "first" is first in stored
  order:
  - point/polygon: the shell when it does not hold the point; else the first
    hole that holds it; else 0.
  - line/polygon: the same rule applied to the line's first vertex, measuring
    the line to the ring chosen.
  - polygon/polygon, `X1` and `X2` the first shell vertices of the left and
    right polygon: the two shells when neither shell holds the other's first
    vertex; else the first left hole holding `X2` against the right shell;
    else the first right hole holding `X1` against the left shell; else 0.
- For OGC-valid polygons each rule is 0 exactly when the parts intersect and
  otherwise equals the distance between the closed point sets. For invalid
  polygons the rules are the value; they are deterministic.

A row pair's value is the least part-pair value over the left row's parts and
the right row's parts; a pair with no nonempty part pair leaves the
accumulator at its start. The Point/Region traversal of `proximity-semantics.md`
applies the point/polygon rule, so the two paths publish the same value.

Decisions are exact for every finite input, products and differences that
underflow or exceed `DBL_MAX` included: point equality, a point on a closed
segment, two closed segments meeting, ring location by nonzero winding, two
parts meeting and the separating ring. The value is `+0` exactly when the true
value is 0.

Each candidate is a point/point, point/segment or segment/segment distance.
With `E` the largest distance between an endpoint of one candidate operand and
one of the other, a positive candidate lies within `2^-48 E + 2^-511` of the
true distance. When every coordinate is an integer multiple of `2^-5` of
magnitude at most `2^19`, a candidate is also at least `(1 - 3 * 2^-53)` times
the true distance. Every candidate of finite coordinates has a value: where a
coordinate difference of a point/segment or segment/segment candidate reaches
`2^510`, it is measured on the coordinates scaled by `2^-600` and scaled back.
A point/point candidate is `sqrt(dx*dx + dy*dy)`, each operation rounded to
nearest; a sum below `DBL_MIN` is taken again on the differences scaled by
`2^600`, and its root scaled back.
A candidate above `DBL_MAX` leaves the accumulator unchanged. The bound
exceeds `FLT_MAX` once `E` exceeds about `2^176`: there a candidate whose
true distance is below `FLT_MAX` can reach it, for a point within rounding of
a long edge's line, and leave the accumulator at its start.

The accumulator starts at `FLT_MAX` (`0x1.fffffep+127`) for both operations
and takes a candidate strictly below it, so it is never NaN or `-0`. Every
path that measures a pair (this call, the region-pair cursor's DWithin,
nearest search) publishes the same binary64 value, whatever the lane split,
order or resumption.

Non-finite coordinates:
- A NaN coordinate puts its point on no segment and in no region; every
  candidate reading it leaves the accumulator unchanged.
- An infinite coordinate: a point IEEE-equal to an endpoint of a segment
  measures `+0` and lies on every ring through that vertex. Every other
  candidate reading it leaves the accumulator unchanged, point/point
  included: two Points with an infinite coordinate, equal or not, measure
  NULL, and DWithin below `FLT_MAX` is FALSE for them.

Against PostGIS 3.6.4, values agree within `2^-45 S + 2^-510`, `S` the pair's
largest finite coordinate magnitude. Where PostGIS differs:
- It can publish 0, and DWithin TRUE at radius 0, for disjoint input: a point
  within rounding of a long edge's line, nearly collinear disjoint segments,
  gaps whose squares underflow (below about `1.5e-162`, for example
  `LINESTRING(0 0,1 0)` and `LINESTRING(-1e-170 0,-1e-170 1)`, or two
  distinct Points that close), and edges of subnormal length or with
  saturated orientation terms. This call publishes a positive value and
  FALSE, or NULL where the candidate bound exceeds `FLT_MAX` and the value
  reaches it; between two distinct Points the value is the gap itself.
- It can publish a small positive value, or place a point on the wrong side of
  a ring, for a point on an edge whose rounded orientation is nonzero. This
  call publishes `+0` and follows the exact membership.
- Line/polygon with the line's first vertex in the shell: PostGIS measures the
  nearest of all holes, this call the first hole holding the vertex. They
  differ only for overlapping holes or holes outside the shell.
- A line or ring of one vertex is that point here; PostGIS ignores it against
  a line or ring.
- Line/polygon and polygon/polygon part boxes are compared exactly. PostGIS
  compares binary32 boxes rounded outward, which can meet where the exact
  boxes do not; it then consults the polygon's rings, and fails on a ring
  without closure, where this call consults none.
- Non-finite input can differ, for example crossings counted with an
  infinite operand.

## Outputs

Consulting a ring's region requires its first and last XY ordinates to
compare equal. A structurally closed WKB ring containing NaN at its closure
can fail this numerical test. The call reports
`CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED` (SQLSTATE `XX000`) with
`ptarray_contains_point called on unclosed ring` when a pair consults such a
ring and part pairs that consult none do not decide its result (a `+0` part
pair, or for DWithin a value at or below the radius). Consulted:
- point/polygon: the shell, and the holes in order until one holds the point
  when the shell does.
- line/polygon and polygon/polygon whose part boxes (the first sequence's
  coordinate ranges, compared exactly; a NaN makes them meet) are disjoint:
  none.
- line/polygon otherwise: the shell with the line's first vertex, and the
  holes in order until one holds it when the shell does and the line lies
  farther than the DWithin radius (0 for a distance) from every hole curve;
  inside the DWithin band of that radius either outcome is accepted.
- polygon/polygon otherwise: the right shell with `X1`; the left shell with
  `X2` when the right shell does not hold `X1`; the left holes with `X2` in
  order until one holds it, unless the polygons are mutually exterior; the
  right holes with `X1` in order until one holds it, unless the right polygon
  lies in a left hole.

PostGIS raises the failure when the unclosed ring's part comes first; this
call absorbs it whenever another part pair decides the row, whatever the part
order. NULL, EMPTY and missing operands, and an empty pair domain, consult
nothing. Constructor transport preserves these values; it does not preempt
the consumer's error. With the optional `raised` span (`count` bytes), each
pair that would fail so is marked there (1, the pair NULL) instead of failing
the call, so a caller decides which of those pairs raise; every other pair is
marked 0.

`CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE`: `count` binary64 values; `valid` is 0 (value
0) when an operand is NULL or EMPTY or the accumulator stays at the sentinel
or above (`ST_Distance` returns NULL there), else 1.

`CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN`: `count` bytes, `radius >= accumulator`
(`ST_DWithin`'s comparison: NaN is FALSE, +infinity TRUE for nonempty
operands, -0 is a valid zero radius). The radius is `radius`, or `radii[i]`
when the per-pair span is set; `radii_valid[i] == 0` makes it NULL. `valid` is
0 when an operand or the radius is NULL; an EMPTY operand gives FALSE.
Evaluation may stop once the accumulator reaches the radius: the answer is the
same. Radius 0 (or -0) is exactly the closed-set intersection test. With a
finite radius `r >= 0`, the answer is the true `d <= r` wherever `|d - r|`
exceeds the largest candidate bound of the pair; against PostGIS it agrees
wherever `|dref - r|` exceeds `2^-45 S + 2^-510`, either answer is accepted
inside that band, and radius 0 follows the exact decision.

## Errors

Guards follow `ST_DWithin` / `ST_Distance` per pair: a pair with a NULL
operand or radius is never an error (`present` pairs are the others). A
present pair fails with `CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS` ("Tolerance cannot be less
than zero\n") when its radius is negative, else with `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH` when
the operand SRIDs differ. The earliest failing pair decides the call's error,
as in `cugeo_geometry_cuda_evaluate_dwithin_pairs`, for both operations and every family:
with differing SRIDs every present pair fails, so the first present pair
decides, and with equal SRIDs any negative radius fails the call. A map entry
out of range (above) fails before either. The SRID error carries PostGIS's
text for the first present pair, e.g.
"LWGEOM_dwithin: Operation on mixed SRID geometries (MultiLineString, 4326) !=
(Point, 3857)" or "ST_Distance: Operation on mixed SRID geometries (Point,
4326) != (Polygon, 3857)". An EMPTY operand is present: PostGIS raises both
errors before its EMPTY test. On failure the output spans are unspecified.

Descriptor errors: unknown operation or flags, nonzero reserved fields, a
radius or radii span on `DISTANCE`, a scalar radius beside a radii span, span
sizes other than `count` entries, misaligned spans, spans outside the context's
device, a context/device mismatch, a constant row outside its geometry while
`count > 0`, a `modes` span without `CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR` or
missing with it, `radii_valid` beside `modes`, or a mode byte other than
0, 1 or 2 (after a map entry out of range, before the pair errors; the
message names the earliest such pair).

On success `stats->matched_pairs` is the number of pairs written valid (1),
counted by the pass and read back with its control block, so a caller sizes
the result's validity without another read.

## Schedule and pruning

When both operands are Point columns, one thread measures one pair: its
accumulator is one point-to-point metric. Otherwise one warp measures one
pair; lanes stride over segments and reduce with a minimum, which is
independent of order. Segment pairs are tiled 32 x 32 (lanes over the longer
ring, the other ring broadcast by shuffles). A tile, or one lane's segment
against a tile, is skipped when the binary64 gap of their boxes, rounded down,
less `64 * DBL_EPSILON * magnitude` (the finite-bounds policy of
`proximity-index-proof.md` applied to two boxes), exceeds both the running
accumulator and the goal's pruning limit (the DWithin radius; none for a
distance). That guard, `128 * 2^-53` times the magnitude, covers the candidate
bound. Non-finite coordinates and magnitudes above `FLT_MAX` prove nothing. A
pruned candidate provably exceeds the minimum, so pruning never changes a
value at or below the limit, nor an answer, with no exception.

## Tests

`tests/sdk/distance_pairs.cpp` replays the frozen corpus (curated degenerate
pairs over every family, 240 seeded random pairs, and MultiPoint and
MultiLineString operands with an EMPTY member first, in the middle, last and
as every member, filled from PostGIS's member lists, and line and polygon
pairs past the binary32 range, given and with x and y swapped, whose boxes are
disjoint, disjoint only before binary32 rounding, or touching, with Multi
members and two-, three- and 33-vertex LineStrings, and a line pair whose
closest segments are collinear and disjoint) in both argument orders:
`ST_Distance` within the reference band, `ST_DWithin` at the frozen radii
outside the band, at radius 0 against the exact intersection decision of the
rational oracle (`tests/geometry/exact_distance_reference.hpp`) and at radii
two bands either side of each distance, with the counts reported; constant
sides, the Point layout, NULL and EMPTY guards, NaN / infinite / -0 radii, the
errors with their texts (on all-EMPTY operands too, against PostGIS's recorded
outcomes), descriptor refusals and a multi-block launch.
`tests/sdk/distance_pairs_corpus.cpp` replays the Point/Region proximity
corpora (`tests/proximity/postgis-*.bin`) with per-pair radii under the same
band rule (`tests/proximity/postgis_fixture.hpp`), and checks that every
answer equals `radius >= ` the `ST_Distance` accumulator.
`tests/sdk/region_pair_cursor_dwithin.cpp` replays the corpus pairs of
indexable families through the region-pair cursor's ST_DWithin
(`query-fragments.md`) under the band rule, checks its pruned bags against
this call's unpruned accumulators exactly, and checks the polygon pair past
`FLT_MAX` above and its transpose: positive, at most 2 plus the short edges'
candidate bound, in both argument orders and with either polygon's index on
the left. For the corpus's long edges beside short gaps and multi-part rows
with such a part, it checks this call's distances within the band, zero
exactly when the rows meet, and the cursor's answers outside the band.
`tests/sdk/nearest_search.cpp` ranks targets with such edges behind a nearer
one.
`tests/sdk/dwithin_pairs_device.cpp` holds
`ST_DWithin` over Point/Point and both Point/region orders to
`cugeo_geometry_cuda_evaluate_dwithin_pairs` `CUGEO_GEOMETRY_CUDA_PAIR_INDEXED` over the same maps,
including the error precedence, and checks that no bytes are copied to the
device. The frozen corpus, the member lists, the guard outcomes and the `<->`
rankings `tests/sdk/nearest_search.cpp` replays are the pinned PostGIS
reference's stored answers, sealed by their manifest.
