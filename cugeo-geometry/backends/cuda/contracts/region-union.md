<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Region union engine

Owns: the contract of `cugeo_geometry_cuda::region_union::run` (`src/device/region_union.h`),
the SDK-internal engine that turns closed directed curves into polygons, row
by row, the way GEOS 3.9 builds a buffer from its offset curves.
Does not own: making the curves (`src/device/geometry_buffer.h`, the buffer
curve passes), allocation policy (the caller's `Workspace`), publishing the
output column, or any C ABI. A public derivation that uses the engine states
its own contract (`geometry-functions.md`).

## Semantics

Input: `rows` rows, each a set of curves (`row_curves` offsets into
`curve_points` offsets into `xy`, two binary64 per point). Each curve is a
closed or open polyline with an integer weight (`weights`, +1 when null).
A curve's interior is on its right: a downward crossing of a ray adds the
weight to the winding depth of the points right of the crossing.

Output, per row: the polygons bounding the regularized set of points whose
weighted winding depth lies in the rule's interval `[low, high]` (`Rule`).
Weight +1 and depths `>= 1` give the union of the curves' interiors (a
buffer, or a polygon union). Two operands weighted 1 and 4 (each ring's
weight signed by its orientation) give depth `1·in(a) + 4·in(b)`: depth 5 is
their intersection, 1 the difference `a − b`, `[1, 5]` the union and `[1, 4]`
the symmetric difference (`src/device/region_overlay.h`). The result is
areal: lower-dimension parts of an overlay (a shared edge, a touching point)
are not represented; an `EdgeObserver` sees every noded edge with its left
and right depths, its lowest coincident copy and its curve (so its
operand) before rings are linked, which is how the overlay finds them
(`region_overlay_lower.cu`). A nonzero `Rule.valid_depths` lists the
depths valid operands produce; an edge with another depth on either side
fails its row with `kInvalidOperand` (the operand's own rings overlap).

A NULL row (`states[row] == 0`) stays NULL and contributes nothing. A row
without curves, or whose region is empty, is EMPTY (`states 1`). A row is a
Polygon (`family 3`) when it has at most one part and a MultiPolygon
(`family 6`) otherwise, except that an operand-side union also counts its
collapse lines ([Operand-side union](#operand-side-union)); every output row
is XY.

Rings are closed (first point repeated). Shells are clockwise and holes
counterclockwise (GEOS's buffer and overlay orientation). Each polygon's
shell comes first, then its holes. Where rings start and how polygons and
holes are ordered is `Options::ordering` (`OrderingPolicy`), applied only
when rings are assembled; the regions, vertices and directions are the same
under every policy:

- `kEdgeOrder` (the default; buffer and the unions): polygons are ordered
  by their shell's lowest edge in the row's noded edge order (curve order,
  then position along the curve), each ring starts at its lowest edge, and
  a shell's holes come in the same order.
- `kReferenceOrder` (the overlay): the order of the reference's overlay
  output, GEOS 3.9.1 and later (the reference 3.14.1 included). With the
  curves in the reference's edge insertion order (operand a, then b; per
  polygon its shell, then its holes), which the noded edges keep (a merged
  coincident edge is reported by its first copy): each maximal ring starts
  at its lowest edge, each minimal ring at its first edge along its maximal
  ring's walk from there, and its points start at that edge's second point;
  shells come in maximal ring order, and a shell's holes are those of its
  own maximal ring in walk order, then the free holes placed in it, in
  free-hole order. Other curve orders give valid output in an order no GEOS
  operation produces.

The reference's buffer order (subgraphs by rightmost coordinate, nodes in
coordinate order, directed edges depth first) is not a policy yet; buffer
output equals the reference's up to ring start and part order.

## Operand-side union

`Selection.composition == kOperandSides` selects the union of two areal
operands per row. `OperandLayout.middle[row]` separates their curve ranges
inside `row_curves`; either range may be empty. `OperandLayout.role` records
each curve's shell or hole membership independently of its orientation.
Every curve is a closed XY ring. The caller retains the device inputs until
the call returns, supplies valid offsets and role arrays, and owns CRS and
SRID passthrough. NULL rows contribute nothing. Both operands participate
even when one is EMPTY or collapses during noding.

Each operand's coincident noded edges merge signed ring deltas before the
sign determines the two side locations. A merged edge is a hole only when
all contributing rings of that operand are holes. A zero delta is a
collapse. Boundary-side conflicts detected during a node walk fail the row.
Floating attempts validate their noding before labelling; non-noded
intersections fail stage 1 with `kNodingMismatch` and enter the driver's retry
schedule. Conflicting endpoint line locations fail the attempt with
`kInvalidOperand`. GEOS overwrites these locations in an order cuGeo does not
reproduce, so cuGeo fails the attempt and follows the retry schedule. Exhausted
rows retain the original attempt's failure.
Degree-one nodes do not propagate locations.
Only known line/collapse edges of an operand seed connected unknown edges;
partner-only edges never seed them. If eligible seeds disagree, the first
input edge supplies the location. Unknown collapses receive their
hole-interior or shell-exterior default, and line locations propagate again.
An edge still disconnected from an operand is
interior only when both noded endpoints are interior or on that operand's
boundary. Location uses even/odd crossing parity across the rings supplied
to the current attempt. An operand with no noded edges locates as exterior.
Result sides are the OR of the operands' side locations. Ring and hole
assembly produces the polygonal output; a free hole without a containing
shell fails the row.

A row's family is that of the reference's unary union restricted to its
polygons. The union holds one line per representative
noded edge that lies on neither operand's boundary (a collapse of one
operand or both) and in neither operand's interior. One part alone is a
Polygon, and one line alone gives Polygon EMPTY; any other mix of more than
one part or line is a MultiPolygon, EMPTY when it has no part.
`Options::strict` (GEOS strict mode, which the strict self-overlay uses)
keeps no lines, so its family follows its parts alone.

The locator and operand-area checks read the operands supplied to an
attempt. Merge keys, queried endpoints and result vertices use that
attempt's noded coordinates. A coordinate frame carries any binary or
decimal units between them. A successful row retains its answering
attempt's coordinates and association through row ranges and retries.

Floating attempts require `areaA <= 1.1 * areaOut`,
`areaB <= 1.1 * areaOut`, and
`areaOut >= 0.9 * (areaA - areaB)`, where `areaOut` is the result's area and
a polygon's area is its shell's absolute signed area minus its holes'
absolute signed areas. Each area lies
within its tolerance B (`geometry-functions.md`, "Area") of the exact one,
so where the exact areas meet an inequality within those tolerances the
check may pass or fail; either outcome, and the answer it leads to, is
valid. A failed check retries like a topology failure. After the original floating attempt, five
tolerance rounds use `maxAbsOrdinate / 1e12 * 10^k`, for `k` in `[0, 5)`.
Each round attempts the original pair, then strictly self-overlays each
operand and attempts the resulting pair. Self-overlay uses the same engine
with an EMPTY partner and no area check, retaining only polygonal output.
`detail::self_overlay_operand` performs one such strict attempt with the
requested noder. Its output remains readable after packed input and scratch
retire. Repacking two strict outputs retains shell/hole roles and permits
either operand to be completely EMPTY.
The final attempt snap-rounds the original operands at their safe decimal
precision without the area check. If every attempt fails, the original
floating failure is reported. CUDA and resource failures abort through
their existing owner rather than changing geometry meaning.

In paired mode, `Options::renode == kSnapRounding` runs the five tolerance
rounds, strict-self recompositions and the final decimal attempt. The driver derives precision from
the original row once, before range slicing, and gathers each world-unit
tolerance with the attempted rows. `Noder::kTolerance` also runs one explicit
attempt with borrowed `Options::tolerance`. Unrecovered rows retain their
original failures and compete in the original `(stage, row, reason)` order.
`Noder::kDecimal` runs one original-world attempt with borrowed per-row
`Options::decimal_scale`. A private attempt may fail with `kNodingMismatch`;
the configured retry driver owns recovery before final publication. Weighted
mode retains its binary snap retry.

Tolerance and decimal numeric preparation ignore NULL stored coordinates and
per-row precision values, including nonfinite values. They remove those points while
retaining row/curve slots and source association. Present nonempty rows still
reject invalid coordinates or precision with `kNumericRange`. EMPTY rows do
not read precision. The internal polyline view borrows row states through its
last queued use, including sliced and gathered attempts.

The result contract follows the pinned scalar union's pair semantics: answer versus
error, family, EMPTY and part/hole counts are exact. Ring starts and part
order are unspecified; computed or snapped coordinates and area use the
existing overlay tolerance. Input vertices retained by the answering
attempt remain exact. The weighted mode's documented retry differences
below do not relax this mode's topology or failure contract. No validity
declaration is required for the operand-side input rings.

## Weighted-mode fidelity

The engine builds the region from the noded offset curves onward
in binary64 with the planar primitives (`src/geometry/planar_numerics.cuh`):
a buffer built from the reference's offset curves keeps every curve vertex
bit for bit, and a vertex where two curves cross lies within an ulp plus
2^-98 S / sin(angle) of the exact crossing (S the largest |ordinate| of
its two segments; faithful unless the angle is small or an ordinate is much
smaller than S; the exact crossing rounded faithfully where that term
could exceed 4 eps S), so within an ulp plus 4 eps S, and it can differ
from the reference's in the last bits (`geometry-overlay.md` "Numerics"):

- noding: every pair of segments of one row whose 32-segment blocks' boxes
  overlap is classified by exact orientations and closed boxes (no common
  point, an endpoint on the other segment, a collinear overlap, or a proper
  crossing, whose point is computed as above, lies in both segments'
  boxes and has the same bits in either order of the pair), and every
  intersection is added to both segments as a node unless it is trivial:
  the single common point of two segments consecutive in one curve's vertex
  order (a closed curve's last and first segments are not consecutive, so
  their shared vertex is a node);
- each curve's nodes are ordered along it by segment index, then by
  exact position along the segment, endpoints added, collapsed vertices
  (a vertex equal to the one two before it, and equal nodes one vertex
  apart) inserted, and edges split without repeated points;
- coincident noded edges merge into one edge whose depth step is the sum of
  their signed weights; an edge whose merged step is 0
  is in no ring;
- depth: each edge's depths are, by definition, those of a +x ray from the
  exact midpoint of its first segment, perturbed to one side, against every
  other edge of the row with exact (Shewchuk expansion) predicates; the
  reference's depth propagation from the rightmost edge gives the same
  depths on correctly noded input, so a non-coincident edge through the midpoint is
  a noding failure rather than a guess. How the engine finds those depths
  is a strategy (below); every strategy gives the same bits, the depths an
  `EdgeObserver` sees and `kInvalidOperand` failures included;
- result edges: a depth inside the rule's interval on one side and outside
  it on the other (the reference's buffer rule with the interval in place
  of depth `>= 1`);
- rings: edge ends sorted counterclockwise from +x around each node, maximal
  rings linking each incoming result edge to the next outgoing one
  counterclockwise at its node, minimal rings linking it to the next
  outgoing one clockwise at its node among those of the same maximal ring,
  orientation by `planar::counterclockwise`
  (exact and a function of the ring's points alone: the sign of the area
  for a simple ring; clockwise for a flat or collinear ring and for a ring
  whose greatest point by y, then x, is the tip of a spike; unspecified
  for any other non-simple ring or one with a non-finite ordinate), and holes
  placed by the rule of the reference (box containment, not equal boxes,
  the first hole point not on the shell inside or on it by the crossing
  number; of such shells the first, replaced by each later one whose box
  lies within the current choice's box).

Documented differences from GEOS:

- Under `kEdgeOrder` a ring may start at a different vertex and polygons
  may come in a different order than GEOS's buffer writes them; ring vertex
  sequences and orientations are equal up to rotation. `kReferenceOrder` is
  the overlay's order exactly (`geometry-overlay.md`).
- GEOS throws a `TopologyException` on a noding failure and retries with
  snapping and snap-rounding noders. The engine never widens a tolerance:
  a row its checks fail records its reason (below); by default the run
  reports the lowest failing row and writes no output, and under
  `Options.renode` the failing rows are run again, alone, by the
  snap-rounding noder (section "Snap-rounding noder"), whose answers
  agree with GEOS's retries up to their snapping precision, not bit for
  bit. Its checks are not GEOS's: GEOS 3.9 also throws on some rows whose
  floating noding is planar, and the engine unions those in floating point
  (closer to the exact result than GEOS's snap-rounded retry;
  `buffer-snap-oracle.tsv`, rows `floating`). A row whose noded edges
  cross fails the floating attempt ("Noder") and is snap-rounded, as GEOS
  retries it.
- STR ties: the scalar cascade and the grouped union put their leaves in
  STR order (`segments/str_order.cuh`, [grouped-region-union.md](grouped-region-union.md)
  "Order"), where equal keys keep their leaf order. A sort of more than 16
  leaves with equal keys may order them otherwise than the reference; the
  merges then run in another order, and the union agrees with the
  reference's within the overlay
  tolerance; part, hole and ring order may differ. On invalid input whose outcome depends on the
  merge order, answer and error can differ. The scalar unary-union records
  where they do (a hole outside its shell) expect cuGeo's outcome from
  `scalar-unary-union-divergences.tsv`, the reference's overlay of each
  merge in cuGeo's order:

  | Record | Reference | cuGeo |
  | --- | --- | --- |
  | `cascade-x-ties-cover` | answer, 33 parts | error `XX000` (`CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED`): the holed polygon first merges with a disjoint square |
  | `cascade-x-ties-disjoint` | error `XX000`, free hole at 0.75 3 | answer, 33 parts: the holed polygon first merges with the square that covers its hole |
  | `cascade-y-ties-disjoint` | error `XX000`, free hole at 4 0 | answer, 33 parts, as above |
- The buffer curve passes use correctly rounded `sin`, `cos` and `atan2`;
  glibc's `atan2` is correctly rounded but its `sin`/`cos` are not for a
  small fraction of arguments, so an arc vertex can differ from the C
  library's in the last bit (none of the oracle buffers does against the
  reference's glibc 2.41).
- An aggregate union equals the reference's as a region, not vertex for
  vertex ("Aggregate union regions").

## Aggregate union regions

The `ST_Union` aggregate (the scalar cascade and the grouped union,
[grouped-region-union.md](grouped-region-union.md)) is a tree of paired
merges. Each merge rounds its crossings within 4 eps x S of the exact ones
(`geometry-overlay.md`, "Numerics"; eps = 2^-52, S the largest |ordinate| of
the answer, the members' since a union keeps their box), so a result d
merges deep lies within 4 d eps x S of the exact union, and so does the
reference's. A column holds fewer than 2^31 rows, so a merge tree is at most
32 levels deep and the two answers' boundaries lie within
h = 256 eps x S of each other. Where one cascade keeps a vertex on a
straight run of the boundary and the other does not, cuGeo's answer adds or
drops vertices collinear with the reference's boundary, each within h of it.

An aggregate union's answer therefore matches the reference's as a region
(a group the grouped union snap-rounds instead agrees within its snapping
precision, as GEOS's retries do: "Snap-rounding noder",
grouped-region-union.md "Passes"):

- the same family, emptiness and part count, its parts paired one to one
  with the reference's, each pair with the same hole count and bounding
  boxes within h;
- every point of each answer's boundary, on its segments as well as at its
  vertices, within h of the other's boundary: the Hausdorff distance
  between the boundaries is at most h;
- a symmetric difference of area at most 2 h P, P the reference's boundary
  length: the area of a band of half-width h along it. This bound is
  independent of the distance bound: a boundary piece can lie within h of
  another piece of the other answer's boundary (a hole hugging the shell
  against a small hole at its corner) while the regions differ.

Ring starts, part and hole order and vertex counts are free. The pilot
workflows' unions at 10,000 rows (buffer unions of grid lines and per-group
unions of clipped fragments, S about 1,000) measured at most 35 eps x S
and 1.8e-10 of symmetric-difference area. The pairwise `ST_Union(a, b)`
and the other overlays keep the vertex rule (`geometry-overlay.md`). Tests
state h once per language: `UNION_REGION_EPSILONS` in `tests/test_cugeo.py`
(`_pilot_union_equal`) and in
`crates/execution/tests/support/overlay_cells.rs`.

## Area output

A sink whose `OutputSink::row_areas` returns memory gets, in place of the
column, each row's area of the column the engine would write, as
`CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA` defines it (`geometry-functions.md`, "Area";
`geometry/ring_area.cuh`): per part the shell's area minus each hole's,
parts added, -0 written as +0. EMPTY, NULL and failed rows get +0
(`RowStatus` tells them apart). The run then never calls `allocate` and
writes no coordinates; `Result::totals` and `family_mask` still describe the
column. The bits equal `CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA` of that column row by
row, whole or in row ranges, stopping or dropping failing rows, and each
row's area lies within the tolerance B of the exact area of its column row
(`tests/geometry/region_union_areas.cu`; the exact model and B are in
`tests/geometry/exact_area.hpp`).

## Failures

The engine checks for failures after the depths and after each linking,
ring and hole stage that can fail (stages 1 to 6), and paired operand-area
acceptance at stage 7. Every check covers every
row and a row's failures depend on that row alone. Each failing row's
`RowStatus` (`(stage << 8) | reason` of its first failing check, the least
reason there; `kRowOk` otherwise) goes to `OutputSink::row_status` when the
caller provides it. `Result` keeps the lowest failure for callers that
refuse the call (the C ABI): `failed_stage` is the first check any row
fails, `failed_row` the lowest row failing it and `failure` that row's
reason; so a column run a range of rows at a time fails as the whole column
does at the least (stage, row, reason) over its ranges.

`Options.on_failure` chooses what a failing row does to the run: `kStop`
(the default) ends it at the first failing check, without output (rows that
passed the checks made keep `kRowOk`); `kDropRows` drops the failing rows'
edges and goes on, restarting ring assembly when a check after the depths
fails (each restart passes the check that failed, so there are at most
five in weighted mode, six with paired area acceptance), and writes the
failing rows as NULL rows: the other rows are written
as the column without the failing rows writes them. The C ABI uses
`kStop`. `tests/geometry/buffer_row_ranges.cu` (ctest `buffer_row_ranges`)
checks both: ranges against the whole column (including a column whose
later row fails at an earlier check), every row's status against the row
run alone in both modes, and the dropped column's other rows against the
column with its failing rows deselected, bit for bit:

| code | reason |
|---|---|
| `kNodingMismatch` | floating noded edges meet other than at an edge end both share, or an edge passes through another edge's interior (GEOS: a TopologyException) |
| `kUnlinkedNode` | result edges around a node do not alternate in and out |
| `kSeveralShells` | a maximal ring holds more than one shell |
| `kUnassignedHole` | no shell of the row contains a hole |
| `kCollapsedRing` | a ring has fewer than 4 points |
| `kNumericRange` | a coordinate is nonfinite, a supplied tolerance is invalid, or an exact predicate left binary64's range |
| `kInvalidOperand` | an edge's weighted depth is not one of `Rule.valid_depths`, or paired boundary sides or endpoint locations conflict |
| `kAreaMismatch` | paired operand/result areas fail the union area-consistency inequalities at stage 7 |

A nonzero `Result.cuda_status` is a CUDA error; the call stopped there.

## Row ranges

Sizing scans only contributing rows' curve and point spans. The input
coordinates remain borrowed until the chosen whole operation or range uses
them. A range with retained NULL payload packs only that range's contributing
curves and points; matching stored spans use the borrowed coordinates directly.
The range-bounds download includes its packed totals, so NULL payload adds no
separate gather download to a range. Packed coordinates and curve arrays are
bounded by the chosen range; the row-span scan remains column-sized.

A run indexes at most `Options.max_points` curve points, and as many noded
edge points, at once (at most 2^31 - 1, the segment index's 31-bit
positions; and at most 2^32 - 1 rows). The engine runs a column over it a
range of whole rows at a time, in row order (`region_union_ranges.cu`):
each range holds the most rows whose curve points fit, and runs again as
its first half while its noded edge points exceed the cap. Each range's
output is kept until the last range, then appended into the sink's one
column (`append_output`); its row statuses are written in place and its
probed edges observed with `ProbedEdges.first_row` set to the range's
first row. Every row's output and status depend on that row alone, so the
bytes, statuses and lowest failure are the whole column's (under `kStop`,
the statuses of checks after the column's failing one are reset to
`kRowOk`, and a failing column has no output). `Result.ranges` counts the
ranges run. Only a single row over the cap stops the run without output or
failure (`Result.exceeds_points`, a resource limit, not a row failure; the
providers refuse it with `CUGEO_GEOMETRY_CUDA_CAPACITY`). `buffer_row_ranges` lowers the
cap below buffer columns (refusing ones too, stopping and dropping) and
overlay columns (an operand pair per row under each operation's rule,
probed edges observed) and requires the uncapped run's failure, statuses,
observed edges and bytes, and that a row alone over the cap stops.

## Depth strategies

`Options.depth` selects how the ray depths are found; the default is
`kPropagate`. `Options.noding` selects how crossing segments are found
(`kTree`, the default: each segment against the later segments of its row
whose boxes meet its own, through the row's segment tree; `kBlocks`: every
two overlapping 32-segment blocks of a row), `Options.sector_chunk_runs`
bounds how many edge ends the depth stage sorts at once (whole rows at a
time; 0 means one row at a time), and `Options.chunk_pairs` bounds how many
candidate segment pairs of a segment tree, and candidate (hole, shell) pairs
of hole placement, are held at once (whole segments' or holes' pairs at a
time, at least one segment's or hole's). Whatever the depth strategy, a
row of at most `Options.ray_row_points` noded edge points (default 256; 0
for none) casts a ray per edge over its blocks (`kBlockRays`): its rays
visit a few blocks, less work than its share of the sector, segment tree
and certification passes, and a column of only such rows skips those passes
and their host reads. Likewise a run of at most `Options.block_noding_points`
curve points (default 1024; 0 for none) nodes by blocks (`kBlocks`): no row
of it holds more than 32 blocks, and the run builds no segment tree. None of them changes an output
bit: `tests/geometry/region_union_strategies.cu` (ctest
`region_union_strategies`) checks identical output bits, failures included,
under every depth strategy with every row by its strategy, both noding
strategies, edge ends sorted in chunks of 7 runs with candidate pairs in
chunks of 1000, the default options, and a 40-point `ray_row_points` with
tree noding, on every oracle
input, on large generated rows, on rows with NaN and infinite coordinates,
and on the per-row overlay fixture's operand pairs, large operands and
operands whose own rings overlap under the overlay's depth rules, the
direction and depths an `EdgeObserver` sees included.

- `kPropagate`: a row qualifies when every curve of it is closed (depth is
  then a winding number) and every noded point is zero or finite with
  magnitude in [2^-300, 2^300] (no exact predicate of the row can leave
  binary64's range, so a ray's outcome does not depend on the order it meets
  segments in). In a qualifying row, an edge is improper when one of its
  segments touches another segment of the row anywhere but at an edge end
  both share, or is an identical copy of it without both being whole
  one-segment edges (a crossing the floating-point noding left, a vertex on
  another edge's interior, a partial overlap): exact orientation tests over
  the candidate pairs of a per-row segment tree. Around a proper edge the
  noded arrangement is planar, so the depths either side of it are those of
  the faces at its end nodes: the ends of all edges are sorted around their
  nodes in exact angular order, the depth of each sector of a node follows
  from the weights of the ends crossed, and along each curve the depth right
  of an edge is the previous edge's plus the sectors between them at their
  shared node. The first edge of each curve, every improper edge and the
  edge after an improper one cast their ray through the row's segment tree;
  the depths of the others follow by a segmented scan. A row that does not
  qualify casts a ray per edge over its blocks (`kBlockRays`).
- `kTreeRays`: every edge of a qualifying row casts its ray through the
  segment tree.
- `kBlockRays`: every edge casts its ray over its row's 32-segment blocks
  (quadratic in the edges of a row).

`Result.depth` reports the edges whose depths propagated, the rays cast
through segment trees, the improper edges and the rows of block rays.

The segment tree is one bounding volume hierarchy per row (a Karras radix
tree over Morton codes of the segments' box centres, with the row in the
key's high bits, so one radix sort builds every row's tree) with
single-precision boxes relative to the row's origin (its first indexed
vertex, each ordinate 0 where that is not finite) and rounded outward, so
their precision follows the row's extent, not its distance from (0, 0).
A segment box with a NaN bound meets every box on that bound's axis, and
the node boxes above it, whose NaN bound is an infinity, keep it a candidate
wherever its leaf is. It indexes segments by 31-bit positions, which `Options.max_points` keeps
every run within (row ranges, above); no strategy falls back to blocks for
width.

## Noder

Noding is one contract (`src/device/region_union_noder.cuh`): a noder takes
each row's curves to noded edges (each edge's points and source curve, in
curve then node order along the curve) and certifies them: an edge of a row
that may propagate depths is uncertified when it touches another edge of
the row anywhere but at an end both share (the improper edges above). The
default noder is the floating-point noder (`FloatingNoder`, with the
`kTree` and `kBlocks` strategies; `Options.noder = kFloating`): exact
orientations classify each pair and a proper crossing's point is computed
as "Weighted-mode fidelity" states (`planar::intersect`). A floating
attempt of either composition validates its noded edges before depths or
labels (`FloatingNoder::validate`): two edges of a row that meet anywhere
but at an edge end both share (exact orientations) fail the row at stage 1
with `kNodingMismatch`, recorded in its `RowStatus`, and `Options.renode`
runs it again. One depth per edge holds only on a planar arrangement, and a
ray need not meet such a contact. A weighted row run again is the
snap-rounding noder's answer, with that section's bounds ("Snap-rounding
noder", "Answer"): its vertices, input vertices included, are pixel
centres (pixels of 2^-46 to 2^-45 of the row's largest |ordinate|), each
within a pixel of its input curve. Uncertified edges take rays; a ray that
meets another edge's interior exactly fails its row the same way.
Validation and certification never trigger a tolerance. Binary snap rounding
(`Options.noder = kSnapRounding`) and world-unit tolerance noding
(`Options.noder = kTolerance`, "Tolerance noder") and decimal snap rounding
(`Options.noder = kDecimal`) sit behind the same driver interface. Weighted
retries use binary snap rounding; paired retries use the tolerance schedule
above. Explicit tolerance attempts borrow one value per supplied row and
retain source curve IDs and a world coordinate frame, including EMPTY and
collapsed slots. Numeric failures use the attempt's fresh failure storage.

## Tolerance noder

`Options.noder = kTolerance` and the paired tolerance rounds snap each row's
points to representatives within the row's tolerance `t`, then node the
snapped curves (`src/device/region_union_tolerance.cuh`). A snapped point
keeps the bits of an input vertex or of a computed crossing, and moves at
most `t`.

- Within: `p` is within `t` of `q` when `|dx| <= t`, `|dy| <= t` and
  `sx^2 + sy^2 <= (t s)^2` in binary64, where `s = 2^-ilogb(t)` and
  `sx = |dx| s`, `sy = |dy| s`. Neither square overflows, and no pair
  snaps because a square underflows: points about `1e-162` apart at
  `t = 0` stay apart. The decision is exact but for pairs within about one
  ulp of `t`, which may go either way. `t = 0` joins only points equal by
  value (`-0` equals `+0`).
- Order: points are taken by `mix(bits(x) ^ rotl(bits(y), 32))`, then
  `bits(x)`, then `bits(y)`, as unsigned 64-bit integers, where `mix` is
  the splitmix64 finalizer (`z ^= z >> 30; z *= 0xbf58476d1ce4e5b9;
  z ^= z >> 27; z *= 0x94d049bb133111eb; z ^= z >> 31`). The order is a
  function of the coordinates alone, so curve order, operand order, row
  ranges and launch shape do not change which points represent.
- Vertices: the row's vertex representatives are the greedy maximal set of
  its vertices pairwise not within `t`, in that order (a vertex is a
  representative when no earlier representative is within `t`). Every
  vertex maps to its nearest representative; equal distances go to the
  lower x, then the lower y. Bit-equal vertices on any curve of either
  operand map to the same representative, so shared boundaries stay
  coincident. Nearness is not transitive: of three points with `|a - b|`
  and `|b - c|` within `t` and `|a - c|` not, the order decides which
  survive.
- Crossings: a vertex never snaps to a crossing. A crossing with a vertex
  representative within `t` is not a representative; the others form a
  greedy maximal set in the same order. Each crossing maps to its nearest
  vertex or crossing representative, ties as for vertices.
- Rows: a row's representatives depend on that row's points and `t`
  alone. An EMPTY row reads no tolerance.
- Events: the nodes of the vertex-snapped curves form a set, found in no
  particular order and then put in node order along each curve:
  - the common point of every two segments of the row that meet in
    exactly one point, unless they are consecutive in one curve (that
    point is their shared vertex): a proper crossing (interior to both) at
    the representative it maps to, any other point (a vertex) as it is,
    each on both segments. A collinear overlap adds no node of its own;
    at `t > 0` its ends inside the other segment are near vertices;
  - every vertex `v` of a curve with a segment, strictly near a segment of
    the row: on each axis, `v`'s interval grown by `t` meets the segment
    box's and `v` lies in the box's interval grown by `t`, each grown bound
    rounded outward; at distance below `t` from the segment; and at no less
    than `t` from either of its ends (`planar::point_to_segment` and
    `planar::distance` in binary64); `v` is a node on that segment and on
    its own curve. The box test rejects the points the distance places
    near when the segment's squared length overflows or a product
    underflows. A one-point curve's point takes part in the vertex
    representatives but adds no node;
  - every curve's endpoints.
  A proper crossing whose computed point is not finite fails its row with
  `kNumericRange` and adds no node. Every node's point is a representative,
  so equal nodes have the same bits.
  Three of these rules are cuGeo-internal noding rules, not reference
  rules, and no reference-derived expectation backs them: only
  single-point contacts are nodes (a collinear overlap adds none),
  consecutive segments of a curve add no contact, and a one-point curve is
  never a near source.

Differences from the reference, each within `t` per point and within the
overlay tolerance of the region where rings match:

- The reference takes representatives in its own insertion order; cuGeo's
  order is the coordinate order above, so a vertex can snap to a different
  representative and a curve can keep or lose a short segment differently.
  The scalar unary-union records `floating-vertex-chain-2`, `-4` and `-5`
  and `floating-near-parallel-triangles`, `-swapped` and `-axis-exchanged`
  answer by a tolerance round with the reference's rings, each vertex
  another input copy within `1.8e-15` of the reference's (the tests allow
  `S / 1e12`, the first round's tolerance; `unary_union_fixture.hpp`
  `snap_order_divergences`, and through SQL
  `crates/execution/tests/live/region_overlay_live.rs`). No record
  turns from answer to error or back.
- The reference decides nearness on a rounded distance, under which points
  closer than about `1e-162` snap at any tolerance and a tolerance near the
  binary64 limit can miss points whose difference overflows. cuGeo decides
  both as stated above.
- The reference can snap bit-equal points to different representatives;
  cuGeo cannot.

## Snap-rounding noder

`Options.noder = kSnapRounding` snap-rounds each row's curves on a grid of
its own, then nodes the snapped curves with the floating noder; depths and
assembly are unchanged (`src/device/region_union_snap.cu`,
`region_union_pixels.cu`, exact arithmetic in
`src/geometry/grid_predicates.cuh`).

- Grid. A row's grid depends on that row's curves alone (an operation's
  curves: the overlay's clipped operand rings, buffer's offset curves),
  unless `Options::snap_unit` gives its unit, at least the row's own, so
  that rows given one unit round on one grid (the grouped union's,
  grouped-region-union.md "Passes"; the generic `renode` retry uses each
  row's own). With M its largest |ordinate| and 2^(e-1) <= M < 2^e, its
  unit is 2^(e-53) (at least 2^-1074): every ordinate is rounded to a multiple of
  the unit (half to even; an integer below 2^53 in units, so scaling is
  exact). Pixels are 2^7 units, 2^(e-46), between 2^-46 M and 2^-45 M, and
  half-open: [c - 2^6, c + 2^6) units on each axis around centres c on
  multiples of 2^7 units. This is the binary counterpart of the
  reference overlay's robust snap-rounding scale (14 decimal digits of the
  largest magnitude: a grid between 1e-14 M and 1e-13 M), about 46 bits; it is
  finer than GEOS's buffer retry (fixed precision of 12 digits, then
  fewer). Being a power of two, it rounds no ordinate twice and keeps every
  predicate on integers: orientations in 128 bits, crossing pixels from
  192-bit numerators, exact.
- Snapping. Hot pixels are the pixels of every vertex and of every proper
  crossing of two of the row's segments (candidate pairs from the row's
  segment tree over the rounded curves). Each segment is replaced by the
  centres of the hot pixels it passes through (an exact closed-segment
  against half-open-pixel test, candidates from the same tree), in the
  order it meets them; a curve keeps its first vertex's pixel centre, so a
  curve inside one pixel collapses to a point. By the snap-rounding
  theorem the snapped segments meet only at shared vertices or overlap
  exactly, so noding them adds no vertex off the grid. The curves are
  noded, probed and assembled in units; the ring points are multiplied
  back by the unit (exact) before the column or areas are written, so no
  predicate leaves binary64's range however large or small the row.
  `ProbedEdges.xy` of a snap-rounded run is in units.
- Answer. Every output vertex is a pixel centre of the row's grid; no two
  output edges meet other than at shared endpoints; each point of a
  snapped curve is within half a pixel plus half a unit (the first
  rounding to units; 1/256 of a pixel) per axis of its input curve, under
  1.5 such half pixels in all, so the output boundary is within a pixel of
  the exact result's and the area differs from the exact area by less than
  three such half pixels times the boundary's length. Features thinner
  than a pixel collapse (slivers vanish,
  near-coincident boundaries merge). The bits are the same under every
  noding and depth strategy. PostGIS's answer for the same row is GEOS's
  own snapped approximation (overlay: a snapping noder at a tolerance
  near 1e-12 M, then snap rounding at 14 digits; buffer: fixed precision
  of 12 digits): the two agree up to the coarser grid, not ring for ring.
- Measured against the reference PostGIS 3.6.4 / GEOS 3.14.1 on the SF1
  rows the floating noder refuses: the county buffers at 0.01 (2 rows) and
  0.002 (10 rows) have PostGIS's part and ring counts and its point counts
  (but one of 9,036 points on one row and two of 98,601 on another), areas
  within 2.2e-10 relative, symmetric differences within 8.1e-10 of the area
  and Hausdorff distances within 2.8e-8 (ordinates near 100); the 36
  county x microhood intersections have PostGIS's polygonal parts and
  point counts, areas within 7.4e-9 relative and Hausdorff distances to its
  polygonal part within 6.1e-12 (PostGIS also returns the line and point
  parts the region layout omits; on one pair it returns only lines, which
  the engine answers EMPTY with contacts flagged). The heavy SF1 zone pair
  the floating noder refuses (`region-pair-area.md`) is EMPTY with
  contacts flagged, area 0, where GEOS 3.14.1 returns seven sliver
  polygons of total area 3.2e-18 (28 points) with lines and an earlier GEOS release a
  MultiLineString: slivers far thinner than the row's pixel (about
  2^-46 of its largest ordinate), which snap rounding collapses by design.
  Every answer is valid.
- Rows it still fails. A row with a non-finite ordinate, or one of at
  least 2^1023 (no grid holds it), keeps its points and fails as the
  floating noder fails it (`kNumericRange`; for buffer, offset curves
  whose construction overflowed). A row failing `kInvalidOperand` is run
  again too: an operand whose own rings overlap by more than a pixel still
  overlaps once snapped and fails as `kInvalidOperand` (GEOS raises), while
  an overlap thinner than a pixel collapses and the row is answered (as
  GEOS's snapping retry answers it). A row whose snapped curves or noded
  edges exceed `Options.max_points` stops the run (`exceeds_points`, a
  resource limit).

`Options.renode = kSnapRounding` runs the failing rows again
(`src/device/region_union_renode.cu`): the column runs under
`Options.noder` dropping failing rows (`OnFailure::kDropRows`); when no
row fails, that run, writing to the caller's sink, is the whole call, with
the bytes and the work of a run without `renode`. Otherwise its column is
kept in workspace memory, the failing rows are gathered into a column of
their own and run by the snap-rounding noder under the caller's
`on_failure`, and their statuses, areas and output replace the first run's
by row (`region_union_rows.cu`): every other row keeps the first run's
bytes, and each rerun row has the bytes of that row snap-rounded alone.
`Result.renoded` counts the rows run again (summed over row ranges); the
failure, statuses and stop are those of the second run. An observer sees
the rerun rows again with `ProbedEdges.row_ids` (their column rows); a
later observation of a row replaces the earlier one.
`tests/geometry/region_union_snap.cu` checks the grid arithmetic's users
on adversarial rows (near-coincident and nearly parallel edges, slivers,
coordinates from 2^-1020 to 1e150 and offsets to 2^60: validity on the
grid, the area bound, strategy equality) and the rerun column (whole,
dropping rows, in row ranges, as areas, observed);
`tests/geometry/grid_predicates.cu` checks the arithmetic against exact
rational oracles.

## Execution

`run` is blocking: it reads counts back through `Workspace::download` where
a size decides an allocation or a launch, and allocates every intermediate
through the workspace (a stage's scratch is released when the stage ends;
everything is released before `run` returns). Counts, scan totals, failure
words and the family mask go to a block of device words
(`segments::Readback`) that is read in one download when the next size is
needed, so a stage pays one host round trip for several values; an
`EdgeObserver`'s counts are among them, handed back to it while the edges
it observed are still valid (`EdgeObserver::counted`). A failure
check is read with the next size, not on its own: every pass queued between
a check and that read is safe to run on the failed rows (it only reads what
earlier passes wrote and writes scratch sized before it), and the driver
settles the pending checks in order (the first failure, a stop or the
dropped rows) before it uses any size read with them. A stage also queues
the next stage's counts on device-held sizes where they are known (the
noder's split offsets, scanned speculatively in the sorted nodes' memory,
dead once they are unique, and kept when no noded point collapsed; the ray-row blocks before
the tally read; the shell offsets and hole keys on the device shell
count), so their sizes come with an earlier read. The results do not
change: the same passes run on the same inputs, and a stop or a restart
discards the extra work. Noding holds its tree and raw nodes only until the
nodes are sorted and unique, the unique nodes until the edges are split;
the depth stage finds the sectors around nodes before it builds the edges'
segment tree, so the two never hold memory at once. Its device work is on `Workspace::stream`;
`launches` and `primitive_calls` count kernel launches and CUB calls. The
output is allocated once through `OutputSink::allocate` with the final
totals.

Work per row: noding (`NodingStrategy::kTree`) builds the row's segment
tree (one radix sort for every row), counts each segment's later segments
whose boxes meet its own (a tree walk per segment), writes those candidate
pairs in chunks (`Options::chunk_pairs`, 2^24 pairs, 17 bytes each) and
tests every pair on a thread of its own, then writes the intersecting
pairs' nodes ordered by their (lower, upper) segments, as the block pass
does (so the stable node sort keeps the same one of nodes equal but for
the sign of a zero); it is near n log n plus the candidate pairs and no
row's work waits on one thread. The first algorithm, `kBlocks`, pairs a
row's 32-segment blocks whose boxes overlap (a warp per block, quadratic in
a row's overlapping blocks). Segments with disjoint boxes do not
intersect and the nodes are sorted and made unique, so both give the same
nodes. Depth (`kPropagate`) sorts the propagating edges' ends around
their nodes in chunks of whole rows (`Options::sector_chunk_runs`, 2^21
runs: rows share no node): a radix sort by a hash of the node, then each
node of at most 16 ends sorted by one thread and the ends of larger nodes
(or of nodes sharing a hash) by one merge sort; the order of the nodes
themselves is never read. Then a segment tree build, the candidate pairs
(a thread per pair, as in noding), scans, plus a ray per curve and per
improper edge (a warp per ray, or up to eight while the rays times that
stay within 32 warps per SM of the device, their lanes splitting the
row's tree: the parts of a ray add up in any order);
rings and labels (pointer jumping) are data parallel over edges and rings.
A hole whose maximal ring holds a shell takes that shell; a free hole is
placed without visiting every shell of its row: the row's shells go into a
box tree (the segment index over their box diagonals), a hole collects the
shells whose box contains its own (one radix sort puts them in shell
order), a warp per (hole, shell) pair runs the containing-shell
tests over the shell's 32-point chunks whose boxes can matter, and a thread
per hole folds the containing shells as GEOS does. The candidate pairs are
held in chunks of whole holes of at most `Options.chunk_pairs` (a hole with
more is a chunk of its own); every chunk size gives the same bits
(`tests/geometry/hole_placement_oracle.cu`, ctest `hole_placement_oracle`,
against a transcription of the scan over every shell). Sorting and
compaction use CUB (`DeviceMergeSort`, `DeviceRadixSort`, `DeviceSelect`,
`DeviceScan`) through the shared two-phase wrappers of
`src/device/segments/primitives.cuh`, which also holds the offset search
and grid sizing every pass uses. The engine is compiled without FMA contraction; its
arithmetic is binary64 round-to-nearest in GEOS's evaluation order.

## Buffer curves

`src/device/geometry_buffer.h` (`make_curves`) builds the offset curves a
buffer unions (`geometry-functions.md`, BUFFER), every stage parallel within
a row, the curves bit for bit those of the sequential model
`tests/geometry/buffer_curve_model.cuh` (a thread per part composing the
same per-item units of `geometry/buffer_curve.cuh`):

- selection: a column with a row selection that reads at most half its
  vertices is first gathered into a column of the selected rows, so the
  later stages' memory and work follow the rows read;
- repeated points: a thread per stored vertex and a scan;
- ring facts: a fold of each ring's stored vertices (by fixed-width tiles
  for a column of many short rings or of a few long ones; else by a block
  per ring or per fixed-width segment: a column of at least a width of
  stored vertices per SM, or two per ring, cuts every ring longer than the
  width and joins its segments' folds in a pass of their own, and a smaller
  column cuts only a ring longer than two widths and joins its segments'
  folds as its facts are derived) folds its box (the erosion test of a
  ring of 5 or more points), its peak (its greatest point by y, then x;
  removing repeated points keeps the peak's point and its nearest distinct
  neighbours) and, over the deduplicated ring's points (m of them, closure
  included), twice its signed area as the sum of its fan triangles about
  its first point, (x[k] - x[0]) (y[k + 1] - y[k]) - (x[k + 1] - x[k])
  (y[k] - y[0]), k = 1 .. m - 2, summed in any order, with the absolute
  values of their two products summed beside them. A ring whose last point
  is not its first is read as closed from its last point back to its first. A ring of 4 or more deduplicated
  points is oriented by `planar::counterclockwise` when
  an ordinate is not finite or its box's width times height overflows
  binary64; otherwise the fold's sign when the fold's sum lies beyond its
  rounding bound, which proves it the sign of the exact area; otherwise,
  in a pass of a warp per such ring, counterclockwise when a recount of
  the terms over the ring scaled by a power of two, compensated, exceeds
  its own error bound. A ring is so counterclockwise when its exact area
  A* > 2^-40 W L (W its box's larger side, L its edges' summed
  |dx| + |dy|) and clockwise when A* < -2^-40 W L or A* = 0; in between
  either orientation is valid (the BUFFER near tie,
  `geometry-functions.md`). A ring's orientation depends on its points
  alone, so every fold strategy, row range and SM count gives the same
  one; a ring of fewer than 4 deduplicated points is clockwise;
- curve choice: a thread per ring writes the ring's two curve slots from
  its facts and its part's first ring (a closed line's inner side only
  when the distance does not erode it), constant work per ring;
- simplification: round by round, each round a test of every live triple
  at once. A round meets only triples of vertices consecutive at its
  start, and in a run of consecutive deletable triples it deletes the
  middles of the first, third, ... ones; a sequence whose round deleted
  nothing is finished. Rounds run until every sequence is finished (a
  sequence of n vertices needs at most about log2 n rounds for one run of
  shallow concavities);
- candidates: an item is one join at a simplified vertex, a line end with
  its cap, a point's circle or one vertex of a copied ring. A thread per
  item computes its piece (up to four points, an arc's sweep in half turns
  and its step count) and counts its candidates in closed form, a scan
  places the candidates, and a thread per candidate finds its item by a
  search over the scanned counts, computes the item's piece again (a pure
  function of the item, so the same bits) and evaluates its point; an arc
  point is the arc's center plus `|d|` times its unit start direction
  rotated by `sincospi(sweep k / steps)`, so no point depends on another;
- filter: the vertex filter (drop a point closer than `|d| * 1e-4` to the
  last kept one) runs from anchors: a point at least 3 times that
  distance from its predecessor is kept whatever was kept before it, when
  both are finite and the distance is in [2^-400, 2^400], and every curve's
  first point is one. The keep test compares the sum of squares first and
  takes the root only within 2^-40 of the threshold, when the distance is
  in [2^-500, 2^500]. The filter's state before a point is the last kept
  point, so the points split into tiles of W points. A tile more than a
  cutoff of tiles after its run's last tile with an anchor is walked from
  each state it may be entered in, up to W points back, a lane per state.
  A thread per tile with an anchor whose run passes the cutoff follows it,
  walking point by point the tiles within the cutoff and any tile entered
  more than W points back, and reading the other tiles' exits; then a
  thread per anchor and per tile start so resolved filters to the next of
  either. The cutoff and W come from one cost model, in steps of one
  thread's walk of a point: at cutoff R, a run of n tiles after its tile
  with an anchor costs R W (the tiles walked by one thread), W v per wave
  of the entry walks beyond R (their lanes over the device's L resident
  lanes of the entry walks; v = max(1, its single to double precision
  rate ratio / 16, rounded down)) and 26 per tile past R (a hop reading
  its exit, measured on sm_89); at R = n it is the run walked by one
  thread, n W. The cutoff is chosen per call: the R (a power of two below
  the longest run) of least cost, or no walks at all (a thread per anchor,
  as without tiles) when that cost is not below the longest run walked by
  one thread; a call of at most 2 + v tiles, where it cannot be, runs no
  tile passes. W is chosen per device as the width of least cost over long
  runs: over n points the entry walks cost n W v / L and the hops 26 n /
  W, least at W = sqrt(26 L / v), taken to the nearest power of two in
  [32, 32768], with n cancelling; sm_89 with 142 multiprocessors takes
  1024. A tile entered beyond the walked states costs one more tile walk;
- inverted ring curves: a thread per curve counts its kept points and,
  for a ring of fewer than 9 points whose curve has at most 4 points per
  ring point, walks the curve against the deduplicated ring (no vertex or
  segment midpoint farther than 0.99 |d| from the ring); an inverted curve
  is dropped.

The stages hold, at most at once: 16 bytes per stored vertex
(deduplicated) and 32 (simplified sequences), 33 per simplifier element
(a ring's vertex, or a line's twice) during simplification, 8 per item
(its scanned count) and 16 per candidate point while the
candidates are placed and written, and 25 per candidate point (and 24 per
W of them, and 528) while the curves are filtered, the tiles' exits (2
bytes per tile and entry state, so at most 2 per point) inside rank's 8 of
those 25; the ring facts are released when the slots are chosen, the
simplified sequences and the counts when the candidates are written, the
deduplicated ones (the inverted-curve walk reads them) with the candidates
once the curves are written. `tests/geometry/buffer_curves_reference.cu`
(ctest `buffer_curves_reference`) runs the model and requires identical
curves.

## Tests

`tests/geometry/region_union.cu` (ctest `region_union_oracle`) compares
against PostGIS 3.6.4 / GEOS 3.14.1 fixtures generated by
`tools/geometry_buffer_oracle.py`: polygon-set unions against
`ST_UnaryUnion` and `ST_Buffer(g, 0)`, weighted pairs against
`ST_Intersection` and `ST_Difference`, every `ST_Buffer` oracle case through
the curve passes, compared by the BUFFER tolerance (`geometry-functions.md`;
closed lines of both orientations, eroded, self-touching and self-crossing,
right-side reversals and quadrant segments up to 65536 among the cases),
the rows of `buffer-nonfinite-oracle.tsv` (which must finish), and a
many-row column (with a NULL row) against its one-row runs at positive and
negative distances. With `--column <file>` it buffers a buffer-oracle-format
file as one column, compares every row by the BUFFER tolerance, times
repeated runs (`--reps`) and writes a digest of every row's exact output
bits (`--dump`), so a build can be compared bit for bit with an older one
on large rows.
`tests/geometry/region_union_strategies.cu` (ctest `region_union_strategies`)
runs every oracle input and large generated rows under each depth strategy,
with block-pair noding, and with edge ends sorted in chunks of 7 runs, and
requires identical outputs; its tolerance cases compare the tolerance
noder with a host model of "Tolerance noder". `tests/geometry/region_union_snap.cu`
(ctest `region_union_snap`) compares the representatives of rows at zero,
subnormal, boundary, huge and random tolerances, chains and large rows
with an independent host model of the rule, under reversed curves and
other launch shapes. `tests/geometry/buffer_curves.cu` (ctest
`buffer_curves_oracle`) compares the curves with the reference's rings
where they are the raw curves, by the BUFFER tolerance, and
`tests/geometry/buffer_curves_reference.cu` (ctest
`buffer_curves_reference`) with the sequential model bit for bit (oracle
inputs at ten distance and segment settings, large stars, lines, holes, dense
circles that take tens of simplifier passes, lines far denser than the
vertex filter, rings whose curves run without anchors over hundreds of
filter tiles, extreme coordinate scales, multi-part, point and
deselected rows). `tests/geometry/buffer_filter.cu` (ctest
`buffer_filter_oracle`, with memcheck, racecheck and synccheck entries)
compares the vertex filter alone with the model's sequential filter fed
the same generated points by one thread: runs over many tiles from half a point to
3000 points per filter distance (tiles entered beyond the W walked
states among them), tiles entered at chosen depths, random and mixed
spacing, non-finite points at tile boundaries, many curves per call,
distances outside the anchors' range and the band's, points exactly the
filter distance from the last kept one and at the band's edges, and a run
of more tiles than one grid of entry walks covers, each at the device's W
and at forced tiles of 32 points by 32 entry states and 256 by 64 (shown
used by their larger tile records); shapes the exits cannot encode are
refused. `tests/geometry/buffer_row_ranges.cu` (ctest
`buffer_row_ranges`) buffers columns a range of rows at a time
(`geometry_buffer.h` `slice_rows`, `region_union.h` `append_output`) and requires the whole
column's arrays and failure, and `tests/sdk/buffer_chunks.cpp` (ctest
`sdk_buffer_chunks`) runs the SDK's BUFFER under a device budget the whole
column exceeds and requires the roomy context's output and refusal
messages.
`tests/geometry/region_union_ordering.cu` (ctest `region_union_ordering`)
runs overlay curves in the reference's edge insertion order under
`kReferenceOrder` against GEOS's rings in order, crossings within the overlay tolerance
(`geometry-overlay.md`, "Numerics"; `geometry-overlay-order.tsv`, union and
symmetric difference, rows forward, reversed, in row ranges and with an
invalid row dropped), and requires both policies to give the same polygons
on that fixture and the union and overlay oracles. `hole_placement_oracle`
checks the hole keys under both policies.
