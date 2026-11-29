<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Geometry overlay

Owns: the contract of `cugeo_geometry_cuda_geometry_overlay_device`
(`include/cugeo/geometry/cuda/cuda_interop.h`): per-row ST_Intersection,
ST_Difference, ST_Union(a, b) and ST_SymDifference of the rows of two
geometries of any layout (region, Point or WKB storage)
as the reference, PostGIS 3.6.4 with GEOS 3.14.1, computes them:
rings in GEOS's order, crossing vertices within a stated tolerance.
Does not own: the region union engine (`region-union.md`), per-row measures
of the result (`geometry-functions.md`), or how a frontend binds the calls.

## Semantics

Output row `i` overlays row `left_rows[i]` of the left geometry with row
`right_rows[i]` of the right one (row `i` of each when a span is absent).
`CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW` or a NULL operand row gives NULL (the functions are
strict). A GeometryCollection operand, `GEOMETRYCOLLECTION EMPTY` included,
is refused `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` (a missing capability) when its row is
converted, so no row of the table below applies to it. PostGIS's answers
come first, in its order:

| operation | b EMPTY | a EMPTY | boxes disjoint |
|---|---|---|---|
| INTERSECTION | b | a | POLYGON EMPTY |
| DIFFERENCE | a | a | overlay (a, re-oriented) |
| UNION | a | b | a's parts then b's, MultiPolygon |
| SYM_DIFFERENCE | a | b | a's parts then b's, MultiPolygon |

(the first matching column wins; "boxes" are closed XY envelopes). Those
rows are verbatim copies of operand rows: vertices, ring starts,
orientation, family (a MultiPolygon EMPTY stays one) and Z/M are kept. An
EMPTY operand's copy keeps its EMPTY members (ringless parts), as
`MULTIPOLYGON(EMPTY,EMPTY)` does; a disjoint-box union or symmetric
difference drops both operands' EMPTY members, which PostGIS leaves out
when it hands the operands to GEOS, and so does every overlay row.
Every other row needs both operands to be XY Polygons or MultiPolygons and
is GEOS's result in floating precision: the regularized region,
GEOS's parts, rings and vertex counts, operand vertices bit for bit and
crossing vertices within the tolerance below, shells clockwise and holes
counterclockwise, a Polygon for one part, a MultiPolygon for several,
POLYGON EMPTY for none, with GEOS's lines and points beside them (below).

### Numerics

The engine computes a crossing vertex in double-double arithmetic from
the exact differences of the two segments' endpoints, rounds it once and
clamps it into both segments' boxes (`planar::Crossing::kDoubleDouble`):
it lies within an ulp plus 2^-98 S / sin(angle) of the exact crossing
(eps = 2^-52, S the largest coordinate magnitude of the four endpoints).
Where that term could exceed 4 eps x S (sines below about 2^-48), an
endpoint difference overflows, or one segment is so much shorter than the
other that its products underflow, the vertex is instead the exact
crossing rounded faithfully (`kExtended`). So every crossing vertex lies
in both segments' boxes, within an ulp plus 4 eps x S of the exact
crossing (`tests/geometry/planar_numerics.cu`). The reference, GEOS
3.14.1, rounds crossings from double-double arithmetic too, not always to
the same bits; the oracle tests accept a crossing vertex within
4 eps x S of GEOS's, and every other vertex is GEOS's bit for bit. An
ordinate whose exact value is 0, or much smaller than S, can be a tiny
nonzero value (2^-108 at S = 2) where GEOS's is exact. Measured over the
oracle fixtures (`tests/sdk/geometry_overlay.cpp`,
`tests/sdk/geometry_overlay_order.cpp`; 592 cases under all four
operations, the SpatialBench Q9 SF1 building pairs among them): every
crossing vertex has GEOS's value, and the only bits that differ are a
zero's sign (the engine's -0 where GEOS has +0, case `negative-zero`).
Over random crossings at angles whose sine is at least 1/4
(`tests/geometry/planar_numerics.cu`): at most 0.47 eps x S from the exact
crossing. Against GEOS 3.13.1 on the SpatialBench Q9 SF10 and SF100
building pairs and the 2,000 heaviest SF1 zone pairs (4,545 pairs under
all four operations), every row's rings are GEOS's bit for bit, except
the difference, union and symmetric difference of three heavy zone pairs:
the same parts, at most 5 vertices more or fewer out of 36,000 to 54,000,
and areas within 0.7 eps x S^2. The row's area is the area formula over
the engine's rings (`geometry-functions.md`, Area): within 2B of
PostGIS's where the rings are GEOS's, else within 8 eps x S^2 of it. On
near-degenerate operands parts, rings, vertex counts and order can differ
(below). Tests state it once per
language: `tests/geometry/overlay_tolerance.hpp` and
`crates/execution/tests/support/overlay_tolerance.rs`.

Near-degenerate operands: where an operand vertex lies within a few ulps
of the other operand's edge, whether the exact answer has a sliver part
(area of order eps x S^2) or a few more or fewer vertices there depends on
that vertex's last bits. An overlay of an overlay's output is the usual
case, since every computed crossing lies within rounding of both operands'
edges: the inner overlay's crossings are within the tolerance of GEOS's,
not its bits, so the outer overlay's parts and vertex counts can differ
from GEOS's. On the region-overlay file fixture's nested overlays (22
rows) they do not: every area and ST_NPoints is PostGIS's.

### Order

The rings are GEOS's ring for ring (GEOS 3.9.1 and later, the
reference 3.14.1 included; the engine's `OrderingPolicy::kReferenceOrder`,
`region-union.md`): each ring starts
at the vertex GEOS starts it at, polygons come in GEOS's order and each
polygon's holes in GEOS's order: the operands' edges are noded in curve
order (a, then b; per polygon its shell, then its holes; a clipped ring
starting where its clip starts it, section "Clip box"), coincident edges merge into the
first one (insertion order from 3.9.1), maximal rings start at their first
result edge in that order, minimal rings where the maximal ring's walk
first reaches them, each at its start edge's second point; shells come in
maximal ring order, and a shell's holes are those of its own maximal ring
in walk order, then the free holes placed in it in their order. So a
consumer that reads vertices by position (`ST_PointN`, `ST_GeometryN`, WKB
or WKT text) sees GEOS's answer,
and the area of a row (`geometry-functions.md`) is the area formula over
those rings (bit for bit PostGIS's where the vertices are; see Numerics).

### Lower-dimension parts

GEOS's non-strict overlay returns lines and points beside (or instead of)
the polygons. A merged noded edge is labelled per operand as GEOS labels
it: not part of the operand, its boundary, or a collapse (its copies of the
operand cancel, as a zero-width spike's two sides do), located by the
operand's winding depth either side. It is a line when it is not a
result-area edge, not one operand's boundary alone, not an operand's
collapse inside it; under intersection an
edge both operands bound with their interiors on opposite sides (the
polygons touch along it); otherwise an edge whose effective locations (a
boundary or a collapse counts as interior) are in the operation's result,
except, under the other operations, a collapse inside the other operand
and, in a row with polygons, an edge in the left operand's area. One
LineString per merged edge, its points in the edge's first copy's
direction, in GEOS's edge order. A point (intersection only) is a node both
operands' boundaries reach where no result-area or result line edge ends.
A row is then built from its polygons, then lines, then points: the one
part, a MultiLineString or MultiPoint of parts of one type, else a flat
GeometryCollection.

The output is region storage (`CUGEO_GEOMETRY_CUDA_REGION`) when no row has lines or
points, so polygonal results keep the region layout. Otherwise every row is
in WKB storage (`CUGEO_GEOMETRY_CUDA_WKB`, `makevalid.md`): a row without lines or points
is its region row's ISO WKB (EMPTY members kept; a Point, root or member,
of NaN X and Y that holds its vertex is claimed in `nan_points`, so it
stays NONEMPTY), a row with them the geometry above. With the optional `contacts` span (count bytes) the output
is the polygonal parts in region storage, and `contacts[i]` is 1 where the
row's result also has lines or points, else 0; the lines and points are
then only marked on their rows, never built. The area of the polygonal
part is the area of the result.

## Differences from PostGIS

- Crossing vertices: within 4 eps x S of the reference's, not its bits
  (Numerics). Other GEOS versions: 3.9.0 merges coincident edges in the
  order of their sorted coordinates, not in insertion order, so its rings
  can start at other vertices and its parts and holes come in another
  order. Verbatim copies are exact under every version.
- Reference defect: with ordinates near 1e150 (oracle case `huge-1e150`, a
  square of side 3e150 and a triangle with corners near (1e150, 1e150),
  (5e150, 2e150) and (2e150, 5e150)) the reference's overlay overflows
  binary64 and puts both crossings on corners of the square: its
  intersection holds the corners (3e150, 0) and (0, 3e150), outside the
  triangle, its difference and union drop the crossings, and its symmetric
  difference has 11 points. The engine computes the crossings near
  (3e150, 1.5e150) and (1.5e150, 3e150) and returns the exact overlay's
  parts (5, 7, 8 and 13 points). The overlay oracle holds an exact rational
  model's answer for the case (`tools/geometry_overlay_oracle.py`,
  `REFERENCE_DEFECTS`), compared with ring starts and part order free; the
  ring-order tests (`tests/sdk/geometry_overlay_order.cpp`,
  `tests/geometry/region_union_ordering.cu`) run the case without comparing
  its rings with the reference's.
- From GEOS 3.11 a floating-precision result whose area is inconsistent
  with the operands' is retried
  with snapping; the engine has no such check and returns the floating
  result.
- The clip box is not GEOS's clipping envelope: GEOS grows the result
  envelope by a fraction of its size (nothing for a point envelope, less
  than an ulp for a tiny one far from the origin); the engine grows it by
  margins of its own (section "Clip box"). A row the floating noder answers
  has the answer it would have unclipped. A row run again snap-rounded
  takes its grid from its clipped curves, so a different clip box can move
  the grid to another binade and change the row's bits within the
  snap-rounding contract.
- Non-finite ordinates (only a WKB column carries them). The engine
  answers a row whose clip box drops every ring with one as it answers the
  operands without those rings, and refuses a row that keeps one ("even
  snap-rounded"). PostGIS was recorded on one family of operands only
  (`geometry-overlay-nonfinite-oracle.tsv`: a unit square against a square
  across its corner with a ring holding an infinite or NaN ordinate far
  from or near it, and the pair without that ring). On those, it answers
  the far infinite cases the engine answers as the pair without the ring,
  raises XX000 where a NaN ordinate is far or near, and returns EMPTY
  where an infinite ordinate is kept. Other operands take other paths:
  PostGIS answers the unit square against the far NaN ring alone under
  union and symmetric difference without XX000. Every such operand is
  invalid (`ST_IsValidDetail`: Invalid Coordinate), and no exact model
  defines its overlay, so these are recorded differences, not reference
  defects.
- GEOS retries a row it cannot node in floating point with snapping noders
  (a snapping noder at a tolerance near 1e-12 of the
  largest ordinate, then snap rounding at 14 decimal digits). The engine
  runs such a row again, alone, with its snap-rounding noder (a binary grid
  of about 46 bits of the row's largest ordinate, `region-union.md`): the
  row is answered, valid, on that grid, and agrees with GEOS's answer up to
  the snapping precision, not ring for ring; slivers thinner than a pixel
  vanish (GEOS may keep them, or return them as lines). Every other row keeps its floating-point bits. GEOS's floating
  attempt also validates noding; the engine's own exact
  checks decide which rows run again. A row is still refused when even its
  snap-rounded curves fail (an operand ordinate that is not finite or is
  at least 2^1023), naming the row (its position in the call) and adding
  "even snap-rounded"; a row the caller does not demand
  (`CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW`) is NULL and never refused. That refusal and
  the invalid-operand refusal below, both `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, are the only
  engine failures left once snap-rounded (`region-union.md`, "Rows it
  still fails"); the overlay raises no evaluation error from its engine.
- GEOS raises on some invalid operands (a TopologyException, which PostGIS
  reports as SQLSTATE XX000) and answers others (duplicated parts, a ring
  touching itself, a hole outside its shell outside an intersection). The
  engine refuses a row whose operand rings overlap each other
  (`kInvalidOperand`, from depths valid operands never produce) as a
  capability gap, `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` naming the row, whether GEOS answers
  it or not, unless the overlap is thinner than the row's snap-rounding
  pixel: the row is then run again snap-rounded, the overlap collapses and
  the row is answered, as GEOS's snapping retry answers it. Of the oracle's
  invalid cases, PostGIS raises XX000 on overlapping parts and bow ties
  under every operation and on a hole outside its shell under intersection,
  and answers the other 11 (case, operation) pairs. Self-intersecting rings
  are refused the same way (a bow tie's two lobes overlap), or overlaid
  when the engine's predicates find a consistent arrangement. A ring that
  collapses on itself (a zero-width spike) is overlaid: its polygonal part
  and its collapsed edges as lines, as GEOS returns them.
- The points of a row come in (x, y) order; GEOS emits them in the order of
  its node hash table, which depends on its hash and its insertion history.
  The set of points is the same.
- A collapsed edge is located by the operand's winding depth. GEOS locates
  one that no boundary edge of its operand reaches by whether it came from
  a shell (exterior) or a hole (interior); the two differ only where a
  collapsed ring lies against the nesting, which a valid operand never
  has.
- In a WKB storage output, a row that is an EMPTY MultiPolygon with EMPTY
  members (an operand returned verbatim) keeps those members in ISO WKB
  publication, which `makevalid.md` defines for WKB storage; PostGIS's
  `ST_AsBinary` writes it with no member. Its EWKB matches PostGIS's
  `ST_AsEWKB`.
- Nonempty operands of other families (Point, LineString, MultiPoint,
  MultiLineString) and Z or M operands of an overlaid row are refused,
  naming the row and the operand's family or its Z or M (GEOS overlays
  them, interpolating Z).

## Execution

Blocking, on the context stream: ring facts of the referenced operand
rows, per-row boxes from them, row plans, the overlay rows' rings as
engine curves, one engine run over every row, then the output assembled
from the engine's rows and the verbatim rows (count, CUB scan, fill; a
warp per row copies coordinates). The ring facts (each ring's box, counterclockwise
flag and repeated-point-free count, and boxes of its 32-point chunks and of
groups of 32 chunks) are computed once per operand column, for the rings
of rows the output references, by warp reductions. The curves are the
operands' rings: for an intersection or a difference the row's clip box
(below) drops the rings disjoint from it and clips the rings it does not
cover (`src/device/segments/ring_clip.cuh`), so a
small operand overlaid with a large
one nodes only the large one's nearby edges. A row's curves are only the
rings it keeps (a warp selects each chunk of a row's rings, a ring a
lane; chunks hold the larger of 32 and the call's rings over the warps
the device holds at once), so the scratch of rows that all select one
large operand row grows with each row's nearby rings, not with the
operand; repeated points are removed;
each ring is weighted ±1 (a) or ±4 (b), positive for a clockwise shell or
a counterclockwise hole of the unclipped ring (interior on the right).
Unions and symmetric differences are not clipped.

A clipped ring (section "Clip box", "Clip") is computed in one pass over
its stored segments, the same bits on every path: a ring of at most 64
stored points a thread each (`clip_ring`), the longer ones of a call in
one batch (`clip_count`, `clip_write`). The batch's segments, ring after
ring, are cut into pieces of equal length, a warp each: at least 256
segments, and at most 16 pieces per resident warp (SM count times maximum
threads per SM, over 32), so the scratch is one record per piece. A warp
walks its part of each ring by the ring facts' chunk groups, then chunks,
a lane each: a group or chunk whose box lies strictly beyond one side of
C, with no NaN, and whose next point does too, stays in the three regions
beyond that side, so it adds no point and only turns the ring around C by
its end points' regions; the segments of the others are cut a lane each
and their effects combined by a warp scan in segment order. The count pass
writes each ring's point count (a ring within one piece directly; a thread
per longer ring runs its pieces' effects in order), the curve offsets are
scanned, and the write pass writes each point at its curve's place. Host
reads: the batch's segment count, with the curves' point total after it.

### Clip box

An intersection or a difference row with rings has a clip box C
(`overlay::clip_boxes`, `src/device/region_overlay_rows.cu`; box
arithmetic in `src/device/region_overlay_clip.cuh`), built so that
clipping changes no answer the floating noder gives. Boxes are closed and
compared exactly in binary64 (-0 == +0); a box ignores NaN ordinates.

- R, the result bound: env(a) intersected with env(b) (intersection) or
  env(a) (difference), env being a row's box of its stored points. The
  result's vertices lie in R.
- T = R grown by m(R); W = T and the box of every operand segment that
  meets T (a segment's box is its endpoints', NaN ordinates ignored per
  axis; both ordinates NaN on an axis meets nothing), over both operands
  for an intersection and b's for a difference (a lies in R); C = W grown
  by m(W). A grow rounds outward: a finite side moves strictly, an
  infinite side stays, and a side may overflow to the outward infinity.
  C is empty when R is (a difference whose a is all NaN: every ring is
  dropped and the row is EMPTY).
- m(X) = 2^(e-44) with 2^(e-1) <= L < 2^e, L the largest finite |side| of
  X, and at least 2^-1065: four pixels of the snap-rounding grid of L's
  binade (`region-union.md`, "Snap-rounding noder"), two of the next
  binade's, and 2^9 ulps of L. So m / L is in (2^-44, 2^-43] for
  L >= 2^-1022; the margin is positive for a point or segment R, zero and
  subnormal ordinates included. Its scale is the local box's, not the
  row's largest ordinate: a far ring with a huge or infinite ordinate does
  not grow the margin near R.
- Clip. A ring P (n stored points; segment i from point i to point i + 1,
  point n - 1 read as point 0) clipped to C is one closed ring Q or none.
  C is closed: a point lies in C when min <= x <= max and min <= y <= max
  (a NaN ordinate does not). The plane outside C is eight regions around
  it (below, below right, right, ..., below left). A segment's walk
  through the regions is decided exactly: ordinate comparisons and, where
  it would cross an x and a y side line at once, the exact orientation of
  their corner. It enters and leaves C at most once each: through a corner
  of C exactly when it passes through it, else on one side line, the other
  ordinate interpolated from the endpoint nearer that line (one division
  and one fused multiply-add; the endpoint's own ordinate at it) and
  clamped to the side. A computed or clamped ordinate equal to a side has
  the side's bits, and an entry equal to the segment's end is that stored
  point bit for bit. Q starts at the image of point 0 (point 0 when it
  lies in C, else the point of C nearest it in its region: each ordinate
  clamped to C's sides) and takes, segment by segment, its entry, its
  exit and its end point when that lies in C; before an entry, and before
  closing at the start when point 0 lies outside C, the corners of C that
  the regions passed since the last exit turn around net, in order;
  consecutive equal points once, the first, but an entry in place of a
  corner equal to it, and the last point with the start's bits; fewer
  than three points give none, as a box without interior does. So Q
  keeps every stored point in C with its bits and every stored segment in
  C as an edge, read from the start in stored order, except that a stored
  point equal to the start and closing Q, or reached from outside C at
  the point where the ring last left C or at the start, takes that
  point's bits (they differ at most in the sign of a zero); its other
  points lie on C's sides; each other edge is a piece of one stored
  segment, in its direction, or runs along one side of C; and Q winds
  about each point of C's interior away from P as P does.
  A corner of C on Q is C's sides exactly, however far its neighbors (the
  edges along C's sides compute nothing).
- Certificate. A crossing's error grows with its distance from the
  endpoint it is interpolated from: under 16 eps x (|v| + |v - r|) +
  2^-1073, v its ordinate and r that endpoint's, when the interpolation
  parameter is normal, so a segment between two far vertices
  can pass C with a crossing far off its line in R's units. So once C is
  known, every segment of a ring C clips whose walk evaluates a crossing
  or an orientation is replayed with the clip's own walk
  (`segments::clip::cut`), and each crossing x is certified: the exact
  crossing of the segment's line with x's side line lies within β of x
  along that side (by that bound, rounded up, when the parameter is
  normal and the bound is at most β; else by two exact orientations at
  x ± β, rounded toward x),
  β = m(R) / 8 (a segment with a crossing meets C). A replayed segment with
  a NaN endpoint fails (a NaN point's region says nothing of where the
  ring runs), as does one whose walk evaluates with an infinite endpoint,
  or a crossing that is not finite. A row with a segment that fails gets
  C = the whole plane: every ring with a nonempty box is kept whole, as
  unclipped. Corners of C need no certificate.
- Guarantees. (P1) Every segment meeting T has both endpoints strictly
  inside C, so no segment near R is cut: it reaches the engine with its
  stored bits. (P2) Clipping changes a ring only away from the other
  operand's box. A segment the clip cuts misses T (P1), so its box lies
  beyond R, and beyond the other operand's box (the box that sets R's side
  there), on some axis by more than m(R). The certified piece of a cut
  segment lies within β = m(R) / 8 of it, so it stays beyond the other
  operand's box and reaches no side of C its operand does not cross, and
  each side Q runs along lies beyond the other operand's box by
  m(R) + m(W). Moving each crossing from
  its exact place to the computed one sweeps only points that close to
  the cut piece (reasoned), so the clipped ring bounds the same region as
  the stored one on the other operand's box, with the same edges there.
  (P3) Each vertex the clip adds lies on a side of C that its operand
  passes, beyond the other operand's box on that axis by m(R) + m(W):
  more than half a pixel plus half a unit of the snap-rounding grid of the
  row's clipped curves, whose largest ordinate exceeds C's by less than
  m(R) / 2, so no hot pixel of an added vertex reaches the other operand's
  box. (P5) C's bits depend on the row's data alone, not on the launch
  shape or the order warps combine.
- Disposition, from a ring's box in the ring facts: a ring whose box does
  not meet C, or is empty (every point NaN), is dropped; one whose box lies
  in C is kept whole; any other is clipped.
- Non-finite ordinates. An infinite side of R or W stays infinite in C; C
  has no NaN side. A ring with a non-finite ordinate that C drops leaves
  the row answered. A ring C clips with a NaN ordinate, or with an
  infinite one at a segment whose walk evaluates, fails the certificate,
  and the row keeps every ring whole. A ring kept with an
  infinite ordinate reaches the engine, which refuses the row
  (`kNumericRange`, "even snap-rounded"); a ring kept with a NaN ordinate
  reaches the engine as it would unclipped.
- Work: a memset of `clips` and three kernel launches, no host read and no
  other device memory. A warp folds W's sides over a slice of a row's
  chunk groups: it skips a group or chunk whose box misses T or lies in T
  (its segments add nothing beyond T), and tests the segments of the other
  chunks a lane each. Warps sharing a row combine with atomicMin over an
  order-preserving integer image of the sides, the same in any order.
  Rows take several slices only when they are few: the device's resident
  warps (SM count times maximum threads per SM, over 32) over the rows, at
  most the operand columns' chunk groups. A thread per row then grows W
  into C. A third pass over the same slices certifies the crossings: it
  skips a group or chunk whose box holds no segment whose walk evaluates
  (no NaN, and its box misses C or lies in it) or whose ring C drops or
  keeps whole, and replays the other segments a lane each; a warp
  with a failed crossing writes the whole plane as the row's clip box,
  with device-scope atomic stores that the row's other warps read with
  atomic loads.
- Measured (`tests/geometry/overlay_curves_differential.cu`): every row
  of closed rings of at least four finite points that the floating noder
  answers both clipped and unclipped has the same output rows, vertex
  bits, statuses and area bits either way.

## Tests

`tests/sdk/geometry_overlay.cpp` (ctest `sdk_geometry_overlay`) against
`tests/geometry/fixtures/geometry-overlay-oracle.tsv`
(`tools/geometry_overlay_oracle.py`): 150 cases (clipped operands, long
edges from a vertex at 1e20, rings
collapsed to a horizontal or vertical segment and MultiPolygons with EMPTY
members included) × 4 operations through a
reversed row selection with a duplicate and a NULL row, the cases with EMPTY
members in columns of their own; polygonal results
ring for ring, verbatim copies exactly, areas, ST_NPoints, emptiness,
families and contacts with a contact span; without it, each row's whole
result (its EWKB export: type, members in order, points as a set) in WKB
storage exactly when a row has lines or points (touching edges, corners,
an edge across a ring's start, two corners, a line and a point, and spikes
inside, across and outside the other operand under every operation), and
rows without them in region storage with the same bytes; Points of NaN X
and Y that hold their vertex (alone and as MultiPoint members) copied
beside a row with a line, claimed in the WKB storage's `nan_points` under
every operation that copies them; refusals of every
invalid and non-polygonal case, the invalid ones whether PostGIS
raises (the oracle's SQLSTATE, XX000) or answers, and every case PostGIS
raises on among them; an out-of-range row refused at its position in a
call, and NULL with that row not demanded; descriptor failures. Against
`tests/geometry/fixtures/geometry-overlay-nonfinite-oracle.tsv`, from the
same tool: operands with an infinite or NaN ordinate in a ring far from or
near the other operand, in WKB columns, each answered or refused as
section "Clip box" states, and the reference's recorded answer for each.
`tests/sdk/geometry_overlay_constant.cpp` (ctest
`sdk_geometry_overlay_constant`) against
`tests/geometry/fixtures/geometry-overlay-constant-oracle.tsv`
selects one operand row of 230 x 230 unit squares for every row of left operands near and far from
them (EMPTY and NULL included), under intersection and difference at two
row counts: the results as above, and scratch whose growth with the added
rows exceeds its growth against that operand's first 60 x 60 squares by at
most the operand's coordinate bytes once.
`tests/geometry/overlay_lower.cu` (ctest `overlay_lower`, also under
memcheck and initcheck) checks the line and point labels on hand-labelled
edges: each operation's lines, points, the left operand's area rule, rows
observed again and snap-rounding grid units. Results compare
in GEOS's order, operand vertices exactly and crossings within the
tolerance; areas exactly where the rings are, else within 8 eps x S^2.

`tests/sdk/geometry_overlay_order.cpp` (ctest `sdk_geometry_overlay_order`)
checks the order against
`tests/geometry/fixtures/geometry-overlay-order.tsv`, written by
`tools/geometry_overlay_order_oracle.py` from GEOS 3.13.1 (shapely 2.1.2,
whose answers equal the reference 3.14.1's on every case): 226 cases (the
overlay oracle's valid polygonal cases, the SpatialBench Q9 SF1 building
pairs, multipart results, holes, nested islands, rings touching at
vertices, rotated and collinear ring starts, starts on shared edges,
clipped rings, random stars) × 4 operations, rows forward and reversed:
every ring in order, operand vertices bit for bit, crossings within the
tolerance, and the area within 8 eps x S^2 plus the measured rings'
binary64 sum bound of the exact area of GEOS's rings
(`tests/geometry/exact_area.hpp`). `tests/geometry/region_union_ordering.cu`
(ctest `region_union_ordering`) checks the engine alone on the same cases.
The oracle tool also compares a dump of any pair corpus with the running
GEOS (`compare`), by mismatch class, by area in units of 8 eps x S^2, and
by area bit equality.

The ring clip: `tests/geometry/ring_clip_differential.cu` (ctest
`ring_clip_differential`) clips generated corpora (stars, walks, zigzags,
integer-grid rings, repeated points, NaN, infinite and signed-zero
coordinates, unclosed stored rings, rings starting with a run beyond one
side of a box, runs and
special points at chunk and group ends, 200k-point rings against
thousands of small boxes, 200k small rings, a batch of more than 2^25
segments; degenerate, inverted, NaN and unbounded boxes) one ring a
thread and in batches at several piece sizes, skipping and not, for the
same bits; checks every clipped ring against a host model of the clip
(`tests/geometry/ring_clip_model.hpp`, exact orientations: the stored
points in C in order with their bits, every other point on a side of C,
each edge along a side or a piece of a stored segment in its direction
with crossings within 16 eps x (|v| + |v - r|) of the exact ones, the
pieces' segments increasing, a piece for every segment that meets C, the
winding about sample points of C's interior, none for a box without
interior), which rejects rings with the start rotated past a piece,
reversed, a point off C's sides, a crossing moved along its side or a
corner dropped; and checks the ring facts against per-ring folds.
`tests/geometry/overlay_curves_differential.cu` (ctest
`overlay_curves_differential`) checks each clip box against a host model
of P1 and P3, a nonempty box exactly when R is, and C's bits (W grown by
m(W), outward rounding from a TwoSum error, or the whole plane), rejecting
boxes with no margin, an inward margin or no widening; P2 on every clipped
row of closed finite rings, apart from the clip: the directed edges in
which a ring's curve and the stored ring differ miss the other operand's
box and wind about it alike (exact orientations), which a clipped curve
with a point moved into the other operand's box fails; a row whose
crossing no binary64 point certifies (an edge across C's side near 1e20)
and a row with a clipped ring holding a NaN vertex beyond one side each
get the whole plane; the same clip box bits under 1, 3 and 64 warps a
row; the same curves with every ring clipped a thread each or in the
batch; and the clip invariance above. It compares row boxes, plans, each
row's curves, the whole ones' point bits and every curve's weight under
all four operations with a one-thread model of the curve passes but the
clip (`tests/geometry/overlay_curves_reference.cuh`), and each clipped
curve with the clip model (a ring of more than 5000 points on a case's
first 200 such rows), on the fixture's operands, degenerate and extreme
clip boxes, generated columns (holes, multipolygons, EMPTY, NULL and line
rows, NULL gather rows), a column overlaid with itself and huge rows
against many small ones. Both take `small` for compute-sanitizer runs.
