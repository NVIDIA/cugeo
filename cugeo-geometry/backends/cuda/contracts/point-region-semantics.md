<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Point/region predicate profile

This is an implemented, unqualified C++ provider contract for the pinned
PostgreSQL 18.6 / PostGIS 3.6.4 `94d984b` geometry XY profile. It is not release
approval. `cugeo_geometry_cuda_evaluate_point_region` accepts immutable Point and
Polygon/MultiPolygon handles, explicit original region targets, and both SQL
operand orientations. The public handles and request contain no C++ or CUDA
implementation state; an independently consumable cuda-oxide provider can
implement the same contract with its own allocator, stream and destruction.

`cugeo_geometry_cuda_evaluate_pairs` and `cugeo_geometry_cuda_evaluate_pairs_submit` admit CRS at the
column level and report a mismatch as `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; the submitted
call reports it through job completion. `cugeo_geometry_cuda_evaluate_point_region` checks
evaluated pairs after strict NULL handling and reports a CRS mismatch as
`CUGEO_GEOMETRY_CUDA_CRS_MISMATCH` (12), mapping to SQLSTATE `XX000`. A short descriptor or
nonzero extension reports `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; a different expected public
contract digest at context creation reports `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` before descriptor
access. Grouped Intersects execution is an internal fast
path of prepared requests, not a separate public entry point.

`cugeo_geometry_cuda_evaluate_point_region` is blocking; its result supports existing host
exports and device consumer leases. Its five-predicate request is not yet an
async job input.

## Operation guards and result domain

Descriptor and ownership checks happen before execution. Targets preserve point
row order and duplicates; `UINT64_MAX` denotes a missing region operand. A missing
target or either SQL NULL produces value zero with validity zero. Every operation
is strict before CRS validation. For non-NULL operands the order is:

| Operation | First guard | Next guard | Coarse admission for a potentially true point/region orientation |
| --- | --- | --- | --- |
| Intersects | Equal CRS, otherwise error | Either typed empty → false | Envelopes overlap |
| Contains | Equal CRS, otherwise error | Either typed empty → false | Region envelope contains point envelope |
| Within | Equal CRS, otherwise error | Either typed empty → false | Region envelope contains point envelope |
| Covers | Either typed empty → false | Equal CRS, otherwise error | Region envelope contains point envelope |
| CoveredBy | Equal CRS, otherwise error | Either typed empty → false | Region envelope contains point envelope |
| Touches | Equal CRS, otherwise error | Either typed empty → false | Envelopes overlap |

CRS errors reject the complete result; no partially completed output handle is
published. The diagnostic identifies the first offending original point row,
the actual Polygon/MultiPolygon family, both SRIDs and SQL operand orientation.
The operation spellings match the reference: `ST_Intersects`, `contains`,
`within`, `covers`, `coveredby`. A dimensionally impossible orientation still
checks CRS. Coordinates retain Z/M slots and dimension tags; only XY is evaluated.

A NONEMPTY Point whose X or Y is NaN or infinite has no envelope, so no
region admits it and every operation is false for it in either orientation.
That is each predicate's definition: a Point at infinity lies outside every
region of finite XY, and a NaN ordinate places a Point nowhere. The pinned
reference answers these Points so. The edge arithmetic below would not: a
Point at negative infinity winds around a region whose orientation products
overflow. Such Points reach every Point-layout entry. Upload, device fill and
the Point layouts of the WKB, FlatGeobuf, Shapefile and GeoArrow decoders
admit any XY, as the reference does, and `cugeo_geometry_cuda_geometry_derive_device`
CENTROID keeps one as its own centroid. CENTROID never derives one from
finite XY: where the reference's `ST_Centroid` sums overflow it returns the
finite centroid (`POINT(0 0.5)` for
`POLYGON((-1e300 0,1e300 0,1e300 1,-1e300 1,-1e300 0))`, where the reference
returns `POINT(NaN 0.5)`; `geometry-functions.md`, CENTROID). Region XY is
finite: region-layout rows, a Point among region rows included, refuse
non-finite XY, and the WKT and GeoJSON readers refuse an ordinate that
rounds to an infinity in any row. An entry that reads a Point column as
region rows has no row for such a Point and returns `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`
naming it: `cugeo_geometry_cuda_index_prepare`, `cugeo_geometry_cuda_index_prepare_selected` (for a
selected row), a Point column as the regions operand of
`cugeo_geometry_cuda_evaluate_point_region` and its pairing forms, a region-layout
`cugeo_geometry_cuda_geometry_gather_device` and the ENVELOPE derivation.

Every finite Point is located exactly, at every finite magnitude: binary64
orientation products that overflow or underflow change no answer (see
[Shared classifier](#shared-classifier-and-numerical-behavior)).

The envelope of any other Point, and of a region, uses binary64 coordinates
clamped to finite float32 extrema, then rounded outward to float32.
Intersects and Touches use overlap; the four directional predicates use
containment in their potentially true orientation. These guards
are observable semantics, not interchangeable optimizations. The independent
mixed-scale reference includes points where Intersects is true while Covers and
CoveredBy are false because an outward-rounded point envelope straddles a region
envelope edge. PostGIS 3.5.2's predicate guards were inspected to explain
that independently measured distinction; no PostGIS implementation source was
incorporated into the native package.

After those guards, a single classifier supplies this truth table:

| Predicate/orientation | Outside | Boundary | Interior |
| --- | --- | --- | --- |
| Intersects, either order | false | true | true |
| Contains(region, point) | false | false | true |
| Contains(point, region) | false | false | false |
| Within(point, region) | false | false | true |
| Within(region, point) | false | false | false |
| Covers(region, point) | false | true | true |
| Covers(point, region) | false | false | false |
| CoveredBy(point, region) | false | true | true |
| CoveredBy(region, point) | false | false | false |
| Touches, either order | false | true | false |

Touches (`CUGEO_GEOMETRY_CUDA_TOUCHES`) is taken by every Point/Region topology entry point
but is not listed among the advertised capability tuples. A Point row of a
mixed region-layout column is never on a boundary, so a Point touches no
Point.

## Shared classifier and numerical behavior

`src/geometry/point_region.cuh` is the one resumable ring/part walker used by new
predicates and existing paired/indexed Intersects. State explicitly records the
original row, part, ring, edge and signed 64-bit winding count. The first ring of
each part is its shell; subsequent rings are holes. A shell Outside skips that
part; a hole Interior excludes that part and continues with later parts. Empty
parts contribute Outside. A ring Boundary terminates as Boundary. A completed
shell Interior with all holes Outside terminates as Interior. Exhaustion is
Outside. The first terminal Boundary or Interior in original part order wins,
matching the reference's interval-tree resolution where parts overlap.

Rings are not reversed, rotated, sorted, normalized or recentered. Repeated
zero-length segments are skipped. Closed-ring encoding supplies consecutive
original directed edges. An edge A -> B whose closed Y range holds the Point P
is decided by the exact sign of (B - A) x (P - A): zero with P inside the
edge's closed X range is Boundary; otherwise half-open Y crossings with that
sign add to the nonzero winding number. An edge wholly east or west of P needs
no sign. The sign is exact for every finite input: a floating filter decides
where its error bound certifies the rounded determinant, and an integer
evaluation of the determinant's six ordinate products decides the rest, with
no range limit. The prepared Point-group walks run only the filter in their
edge loops and evaluate the edges it leaves undecided with the integer
evaluation in a later step; the scalar count records each Point with such an
edge and walks only those Points with the exact sign in a later launch.
Boundary therefore means P lies on a closed ring edge, and a ring's winding is
P's true winding number; overflow, underflow and cancellation in binary64
change no answer.

The reference evaluates the same determinant in rounded binary64. Where the
rounding changes its sign, the reference can report a Point strictly inside
or outside a ring as on its boundary, a Point on an edge as Interior or
Outside, and, against coordinates of magnitude 2^511 or more whose products
overflow, a Point outside a ring as inside it. cuGeo returns the exact answer
in each case; [Reference divergences](#reference-divergences) lists the
stored ones.

One exact orientation authority, `geometry/region_region.cuh`, serves every
point-in-ring evaluator; they differ in fill rule:

| Evaluator | Orientation | Fill rule | Used by |
|---|---|---|---|
| `geometry/point_region.cuh` `edge_step` | `finite_filter`, then `orient_finite_inline`: exact for every finite input | nonzero winding | every Point/Region predicate: paired, scalar, cooperative, prepared and coverage |
| `geometry/region_region.cuh` `classify_ring` | `orient`: exact, refusing as unsupported outside its expansion's exponent window; `orient_finite_inline` for imaged rows | even-odd per ring; holes subtract inside their shell | Region/Region relations |
| `geometry/proximity.cuh` `membership_edge` | `finite_filter`, then `orient_finite_inline` | nonzero winding | DWithin membership and distance |

Where each decides, Boundary is the same set: P on a closed ring edge.
Interior differs only where the fill rules differ, in a ring that overlaps
itself or a part whose rings overlap.

Physical indexes never enter this arithmetic. The prepared BVH, the fixed
32-edge and 1,024-edge Y ranges, and the optional per-part Y directory only
reject edges or regions whose outward-rounded fp32 bounds cannot reach the
point's outward fp32 envelope; every surviving edge reaches `edge_step`
unchanged. Prepared coverage (below) decides a row only where it has proven
the result `edge_step` would produce.

Ring traversal consumes at most the requested per-lane work budget per launch.
Prepared envelopes are exact min/max reductions per part and per row (see
`prepared-tree.md`). Giant rings resume using owned device state;
there is no recursive per-thread geometry stack. Temporary state is bounded by
the point tile, while the retained nullable result is bounded by the output
budget. State, copied targets, controls and outputs are charged at actual rounded
VMM allocation size. No host geometry computation or device-coordinate export is
used during evaluation; host reads contain bounded progress/error scalars only.

## Prepared interior/exterior coverage

`src/preparation/point_region_coverage.cuh` builds, and
`src/fragments/point_region_group.cuh` consults, an optional per-row coverage
grid. It is a physical accelerator: a certified cell only replaces an edge
walk whose result it has proven, and every other Point still reaches
`edge_step` unchanged.

Shape. Each nonempty Polygon/MultiPolygon row gets a `gx x gy` grid over its
outward fp32 envelope with about `cells_per_vertex` (default 4) cells per
vertex, split into square-ish cells; the count is a continuous function of
the row's vertex count, never a size threshold. Admission halves the density
while the prepared owner and build scratch do not fit, down to 1/64, and
otherwise builds none. A row whose grid certifies no cell publishes an empty
grid and is not consulted. Cells hold 2 bits: Outside, Interior, or unknown.

Lookup. A Point maps to `t = (p - envelope.min) * scale` per axis with two
explicitly rounded binary64 operations; only `t` in `[0, g)` is looked up, so
its rounding error is below `2^-35` cells.

Marking. Every edge clears to unknown each cell it passes within
`kCoverageMargin = 1/64` cells of. Endpoints use the lookup's `t`, rounded
once to binary32 (below `2^-8` cells for `t < 2^16`); each grid row's
interval is clipped in binary32 and widened by `2^-6 (1 + |dx/dy|)` plus the
margin and `2^-5` slack. An unmarked cell is therefore at least `1/64` cells
from the true edge for every Point that looks it up.

Why an unmarked cell is exact. The Points that look an unmarked cell up lie
within `2^-35` cells of it, so in a rectangle that no edge of the row reaches.
`edge_step` decides with the exact orientation sign, so for each such Point
no edge is Boundary and every ring's winding is the Point's true winding
number. Winding numbers are constant on a connected set no edge meets, so the
location of every such Point equals that of any other Point of the cell. Rows
with a vertex coordinate of magnitude above `2^100` are ineligible: every
vertex of an eligible row lies inside its finite binary32 envelope, so its
`t` lies in `[0, g]` and the marking bounds above hold.

Classification. In each grid row a maximal run of unmarked cells is one
edge-free connected set, and so is a run together with an unmarked cell
directly below it. A grid of at most 64 rows is one band, a larger one bands
of 16 rows; each band is classified bottom-up: a run with
an already certified cell below takes that location; the others are sampled,
32 at a time, at the center of their first cell (the sample must look that
cell up) by the same part/ring state machine as `step`, with only the no-op
rejections above (parts, part superblocks, edge blocks and superblocks whose
outward box misses every sample's Y band or lies wholly west of every
sample). A Boundary sample certifies nothing.

One certified witness below a run is enough, wherever the run sits over the
row beneath it. Marking tests each edge against the closed cell grown by the
margin, so an edge that crosses the border between two vertically adjacent
cells marks both of them. For an unmarked run cell and the certified cell
directly below it, the two closed cells therefore form one edge-free
rectangle, and the run cell has the witness's location. The run itself is
edge-free across its whole span, so every run cell has that location too.
Other cells below the run may be marked, even by an edge that cuts up
through the middle of the run's footprint. Such an edge stops more than the
margin below the shared border (otherwise it would have marked the run), so
it never separates the run from the witness. Winding numbers are constant
on connected edge-free sets, so the result cannot depend on which witness
is used.

Use. Only the warp-cooperative Point-group traversal (the prepared reducer,
classification and their consumers) consults coverage. At admission each
admitted lane looks its Point up; certified lanes take Interior or Outside
for the whole row and walk no part, and the remaining lanes walk exactly as
before. The masks come from full-warp ballots at a warp-uniform point. Prepared
DWithin also consults coverage, per lane, under its own distance argument
(`contracts/proximity-index-proof.md`, "Coverage certificates"). The other
per-Point cursors, paired kernels and the Y directory do not use coverage.

## Reference divergences

[`divergences.tsv`](../tests/preparation/fixtures/point-region-exact/divergences.tsv)
lists every stored pinned-PostGIS answer of the frozen classification and
row-ID corpora and the [nonfinite Point corpus](../tests/preparation/fixtures/nonfinite-points/nonfinite_points_postgis.tsv)
that differs from the exact answer: the corpus, the case, the answer column
or row-ID pair, the PostGIS answer and the exact answer with the Point's exact
location. The separate [Touches fixture manifest](../tests/preparation/fixtures/point-region-touches/manifest.json)
records each differing predicate answer in both operand orders across its
captured cases, including adjacent Intersects, Contains, Within, Covers
and CoveredBy answers. The stored PostGIS answers stay unchanged. The generator
[`point_region_exact_fixture.py`](../../../tools/point_region_exact_fixture.py)
derives the exact answers from the stored coordinates with an independent
model in exact rational arithmetic: each ring's closed-segment boundary test
and nonzero winding number, the part walk above, the operation guards and the
truth table. The same model with the rounded binary64 determinant reproduces
every stored answer except 68 of the nonfinite corpus's Touches answers for a
finite Point against a ring whose products overflow (regions 1, 4, 5 and 6,
coordinates of magnitude `2^664` or more); 56 of them are listed divergences.
Every other listed divergence comes from the reference's rounded determinant.
The reference decides those Touches answers through GEOS relate, a different
arithmetic from the point-in-ring determinant; that they come from its
overflowed arithmetic is attributed by reasoning, not reproduced.

The divergences are of two kinds:

- A Point strictly inside or outside a ring whose rounded determinant cancels
  or underflows to zero (the adversarial, multipart and row-ID corpora): the
  reference reports the Point on the boundary.
- A finite Point against a ring with a coordinate of magnitude `2^511` or
  more, whose orientation products overflow (the bounds and row-ID corpora,
  and regions 1, 4, 5 and 6 of the nonfinite corpus): the reference answers
  by the overflowed arithmetic, and reports Points on an edge or outside the
  ring as Interior and Points inside or outside it as on the boundary.

[`near-boundary.tsv`](../tests/preparation/fixtures/point-region-exact/near-boundary.tsv)
holds generated pairs at several scales, in small rings and in a 200-edge
ring: Points strictly inside or outside a ring whose rounded determinant is
zero, and Points on an edge whose rounded determinant is not, with every
topology answer of the exact model. `sdk_point_region_exact` runs them
through every Point/Region topology entry.

## Algorithm design

Location is three-way (Interior, Boundary, Outside) and is resolved per shell,
hole and part. Traversal uses uint64 four-slot buffers and explicit resumable
state, and every ring ends in the exact nonzero-winding terminal; no even/odd
rule, int32 offset or tolerance variant takes part.

## Independent execution evidence

The native binary fixtures hold the pinned PostGIS's EWKB and answers, converted
losslessly. Where an answer differs from the exact one, the tests expect the
exact answer of [Reference divergences](#reference-divergences) instead.
Normal package tests require neither Python nor a database. Each fixture's JSON sidecar binds the original full JSON SHA-256,
canonical corpus payload SHA-256, binary fixture SHA-256, version and row counts.
Final evidence additionally binds the test executables, native library
and complete build manifest. Invalid reference exclusions are recorded upstream
and never counted as native accepted-case passes.

The GPU corpus executable checks every accepted pair under all ten operation /
orientation combinations and compares CRS diagnostic text directly with frozen
PostGIS messages. Additional tests check giant rings, skew, bounded resumption,
missing/duplicate targets, device-imported inputs, provider ownership, schema
rejection and cleanup after physical/host/output capacity failures. Sanitizer and
timing evidence is tied to exact artifact hashes, separate from release approval.

## M6 pairing and prepared counts

`cugeo_geometry_cuda_evaluate_pairing` adds equal-length aligned rows, two explicit original-row
index maps and an explicit singleton point or singleton region broadcast. Maps
may repeat either input row and use `UINT64_MAX` for either missing operand.
Inactive maps are rejected, index byte multiplication is checked before access,
and singleton/equal-length shape rules apply even for zero output rows. Aligned
and broadcast modes generate row indices in the kernel and copy no identity maps.

`cugeo_geometry_cuda_evaluate_pairing_device` (`cuda_interop/geometry_operations.h`) is the
indexed mode over device maps, with the same operations, orders, results,
NULL and EMPTY rules and CRS errors. It waits for the caller's producer stream
and reads the maps in place; the host entry stages its maps per tile into
bounded scratch, and both evaluate through one implementation. One device pass
checks every map entry before any pair is evaluated, so an entry outside its
input rows fails with `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR` before a CRS error, as the host
entry's check does; the diagnostic names the earliest such pair, Point entry
first. Neither entry copies a map from device to host.

`cugeo_geometry_cuda_execute_prepared` with `CUGEO_GEOMETRY_CUDA_COUNT_ROWS` reuses the prepared region BVH,
original-row map, dense group codes and nullable keys for each of the five
predicates in both orientations. The request declares a contiguous original
SQL-left row domain. Range and expected prepared region/key versions are checked
before zero-domain shortcuts. CRS preflight scans that complete evaluated pair
domain before any index pruning; strict NULL and operation-specific empty guards
still apply. Counts are fused checked signed Int64 updates, and CUB selects the
nonzero groups without constructing a Cartesian pair array. Group keys always
come from the original region rows, independently of SQL operand orientation.

Prepared counts and existence/nonexistence selections support blocking calls and
cancellable asynchronous jobs. Bounded pair cursors preserve original matching
row occurrences without a full Cartesian pair array. See `query-fragments.md` for
left-domain, immutable batch, retry, completion and row-ID lease contracts.

WKB Point pair cursors read immutable source row states for the complete
creation-time preflight and normalize source windows of at most `point_tile`
rows through the shared operand owner. Persistent lanes retain the current
window across pages until its traversal completes. A page may span windows;
replacing a window retires its work and preserves original Point IDs. Point
grouping uses the same ordering and fallback strategies within each window.
Coordinate normalization and its workspace depend on the window size;
original input storage, prepared indexes and immutable output pages have
separate resource charges.
