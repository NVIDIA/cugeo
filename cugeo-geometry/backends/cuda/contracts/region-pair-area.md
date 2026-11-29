<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Region-pair area measurement

`cugeo_geometry_cuda_measure_region_pair_areas_device` is a blocking, query-independent XY
measurement primitive over decoded LineString/Polygon/MultiPolygon columns and
an explicit device-resident list of candidate row pairs. A successful call publishes one
`CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS` occurrence per submitted pair, preserving both
original uint64 row IDs, input order, and duplicate occurrences. An invalid row
ID rejects the complete call; there is no partial result.

## Area semantics

Each nonempty region area is `CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA`'s
(`geometry-functions.md`, "Area"): only XY slots are read; a polygon's area
is its first ring's area minus each later ring's (the holes), whatever the
rings' orientations; parts are added; a ring of fewer than three points has
area 0; exact zero is published as positive zero. It lies within the
tolerance B stated there of the exact area, and within 2B of PostGIS's
`ST_Area`. The same row gives the same bits as `area1`, as `area2` and as
the measure.

A present LineString has exact source area +0. Its open coordinate sequence is
never interpreted as a closed ring. If either operand is not a Polygon or
MultiPolygon, the two-dimensional measure of the intersection is exact +0 and
no overlay runs for that pair.

`area1` and `area2` are independently strict: a NULL operand has validity zero
and deterministic +0 payload, while a typed empty is valid +0. `overlap` is
valid only when both operands are non-NULL. A selected pair whose present
operands have different SRIDs rejects the complete call; typed empties count as
present for this check.

## Exact overlap area

`overlap` is `ST_Area(ST_Intersection(a, b))`: the area, as above,
of the polygonal intersection GEOS computes, its rings in GEOS's
order (3.9.1 and later, the reference 3.14.1 included) and from GEOS's
start vertices, its crossing vertices computed in double-double
(`planar::Crossing::kDoubleDouble`) and so within 4 eps x S of the
reference GEOS's, the area within 8 eps x S^2 of PostGIS's where they
differ (`contracts/geometry-overlay.md`, "Numerics"). It is the same quantity,
with the same bits, as `CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA` of the row
`cugeo_geometry_cuda_geometry_overlay_device` writes for `CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION`
of the same pair, whichever entry a plan uses.

- Either present operand empty, or not a Polygon or MultiPolygon: valid +0.
- Source envelopes that are separated, or that meet with zero width or
  height: valid +0 without an overlay (the intersection then lies in a set
  of zero area).
- Every other pair runs through the geometry engine
  (`architecture.md`, “Ordering policy”) as the overlay
  operation's `intersection_areas`: the overlay's clip box
  (`geometry-overlay.md`, "Clip box") and its ring clipper, the engine's
  noding and depths under the intersection rule, the overlay's ring order,
  and the engine's area output
  (`OutputSink::row_areas`, `contracts/region-union.md`), which measures each
  output ring from its start vertex without writing the geometry. Lines and
  points of a touching intersection add nothing, so touching-only pairs are
  valid +0. Z and M slots are not read: the area is XY's.

### Numeric contract

- Rings: each segment pair is classified by exact orientations and each
  crossing vertex computed as `geometry-overlay.md` "Numerics" states
  (`planar::intersect`: within an ulp plus 4 eps x S of the exact crossing;
  the oracle tests accept 4 eps x S from the reference 3.14.1's); every
  other vertex is an input vertex. Ring starts
  and order are GEOS's.
- Area: as above, within B of the exact area of the engine's rings;
  exact zero published as +0.
- Measured against PostGIS `ST_Area`: `overlap` lies within 2B of
  PostGIS 3.6.4's on all 37 Q9 SF1 pairs, whose intersection
  rings PostGIS 3.6.4 / GEOS 3.14.1 writes as the engine does
  (`tests/sdk/region_pair_area_overlay.cpp`).
  `tests/sdk/region_pair_area.cpp` checks the three areas of every pair
  within 8 eps x S^2 of the reference's (`geometry-overlay.md`
  "Numerics").
- Rings measured against GEOS: the engine's rings equal GEOS 3.9.1's on
  every pair of the SpatialBench Q9 SF1 pairs (37), SF10 and SF100
  intersecting building pairs (675, 1870), and 1,999 of the 2,000 heaviest
  SF1 zone pairs; GEOS 3.13.1 and the reference 3.14.1 differ on four
  sliver intersections of adjacent zones (areas near 1e-17), where the
  double-double segment intersection moves a crossing vertex within the
  tolerance (`contracts/geometry-overlay.md`). The other heavy pair fails
  the floating noder as an unlinked node, which GEOS resolves by snapping;
  it is answered snap-rounded, area 0: its intersection is slivers thinner
  than the pair's snap-rounding pixel, which collapse by design
  (`region-union.md`, "Snap-rounding noder"). The reference GEOS 3.14.1
  returns seven sliver polygons of total area 3.2e-18 with lines (an
  earlier GEOS release returned a MultiLineString, area 0).
- The per-pair overlay this replaced (retired with migration step G11)
  matched GEOS 3.13.1 on the building pairs and on 98 of the first 100
  heavy zone pairs (up to 6 ulps); it did not finish the 2,000 heaviest
  zone pairs in 900 seconds, which the engine measures in about 0.1 s.

### Failures

A pair the engine cannot answer as GEOS would rejects the complete call and
publishes no output handle; the operation never substitutes envelope area,
convex clipping, or another approximation.

- Overlapping rings of one operand (invalid topology: a depth the operands
  cannot produce, `kInvalidOperand`), overlapping by more than the pair's
  snap-rounding pixel: `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, "received invalid polygon
  topology", a capability gap (GEOS raises a TopologyException on some such
  operands and answers others). A thinner overlap collapses
  when the pair is run again snap-rounded, and the pair is answered (as
  GEOS's snapping retry answers it).
- A pair the floating noder fails (noded edges that cross, unlinked nodes,
  shells or holes GEOS would only reach by snapping, predicates outside
  binary64's range) is run again by the engine's snap-rounding noder
  (`region-union.md`) and answered with the area of that valid,
  snap-rounded intersection, which agrees with GEOS's snapped retry up to
  the snapping precision. Only a pair that fails even snap-rounded is
  refused: an ordinate that is not finite or is at least 2^1023
  (`kNumericRange`), `CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION`, "outside the
  supported numeric domain"; any other failure,
  `CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION`, "requires unsupported topology
  reconstruction".
- One pair whose curves exceed the engine's 2^31-point segment index:
  `CUGEO_GEOMETRY_CUDA_CAPACITY`. A batch over it runs in ranges of whole pairs.
- Device memory beyond the context's budget: `CUGEO_GEOMETRY_CUDA_CAPACITY`.

The engine runs every pair and drops failing ones (`OnFailure::kDropRows`);
the reported failure is the lowest failing pair position over invalid row
ids, SRID mismatches and overlaps alike, the one a serial scan in position
order meets first. A ring that collapses in part (a spike) is answered with
PostGIS's area; a ring that collapses entirely bounds no area.

## Streams, ownership, and bounds

Both row-ID spans must be mapped device allocations on the declared CUDA
context and device, with exact byte extents and an explicit producer stream.
The operation waits for prior producer work and borrows the immutable spans only
until the blocking call returns. Input geometry handles and their external
coordinate storage follow the ordinary geometry lifetime contract.

A scan pass validates every selected row id and SRID, measures each
distinct selected source row once (radix-sorted keys, or a slot per row when
that is smaller) and writes row ids, source areas and validities. The overlap
pass then sizes every stage from exact counts, as the overlay does; its
scratch comes from the context (`ContextWorkspace`) and is charged to its
owned-device budget, with no per-pair slices and no batch maxima, so one
expensive pair no longer sizes the others. A failing pair is attributed by
position as above; no partial ordering of the batch is observable. The
operation never retains a Cartesian or all-pair geometry graph. The result owns bounded parallel arrays for the two row IDs,
three binary64 metrics, and three byte-validity columns. Allocation admission
occurs before publication and is charged to the context's host, owned-device
and output-row limits. Failure releases unpublished storage and
publishes no partial result; a later call may retry immediately. Host export
copies the same ordered arrays. A typed device lease adds ordinary
consumer-stream readiness, retains the immutable result and context, and may
outlive the result handle; blocking lease release retires its submitted stream
use before storage can be reclaimed.
