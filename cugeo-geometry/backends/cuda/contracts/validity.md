<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Validity

A geometry's identity (`cugeo_geometry_cuda_geometry_identity`, and `cugeo_geometry_cuda_rt_identity` in the
query ABI) carries the caller's evidence about OGC validity for its whole
version. Validity is a fact about the input, not a precondition: no operation
requires it, and every operation answers invalid polygons by the rules below.

## Assurance tags

| Tag | Meaning | Who sets it |
|---|---|---|
| `CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING` | No evidence: unchecked data. | Any producer that has not checked the rows. |
| `CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID` | Every row is OGC-valid. | A validity check, or a declaration the caller owns, such as an output that is valid by construction. |
| `CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID` | The caller knows a row is invalid. | A validity check that found one. |

A VALID tag holds for version `(assurance_hi, assurance_lo)`, which must equal
`(hi, lo)`. Decoding, upload, layout checks and family checks never establish
VALID. Every entry point that takes an identity checks it the same way:

- a tag other than the three above is `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`;
- VALID bound to another version is `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`;
- MISSING and INVALID are taken as they are, whatever their assurance fields.

An output takes the identity its call names:

- `cugeo_geometry_cuda_geometry_gather_device` copies rows, so its output may carry VALID only
  when every source carries VALID; otherwise the call returns
  `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR` before any work.
- `cugeo_geometry_cuda_geometry_relabel_device` keeps every row under another SRID, so its
  output may carry VALID only when its input carries VALID, under the same
  rule.
- `cugeo_geometry_cuda_geometry_derive_device` and `cugeo_geometry_cuda_geometry_overlay_device` produce
  rows that are valid by construction; the caller may declare VALID or pass
  any other tag. A UNARY_UNION derivation copies a single polygon as stored,
  so its output may carry VALID only when the input carries VALID; otherwise
  the call returns `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR` before any work.
- `cugeo_geometry_cuda_geometry_union_groups_device` returns a group's lone polygon
  unchanged and unites the rest; its output may carry VALID only when the
  members are valid.

## Per-operation requirement

No operation requires VALID. On valid rows the three tags give the same
answers. On invalid rows MISSING and INVALID give the answers below; a VALID
tag on an invalid row is a false declaration, and containment near its holes
then follows the side of the nearest hole edge (step 6).

| Operation | Answer on an invalid polygon |
|---|---|
| Point/Region predicates: paired, scalar, prepared, classification, reduction; Touches of a Point and a region; the same predicates of a Point row of a mixed region-layout column | The ring rule of `point-region-semantics.md`: nonzero winding per ring, and in each part in ring order: a shell that leaves the Point Outside skips the part, a ring with the Point on an edge gives Boundary, a hole that holds the Point excludes the part, and a shell with no such hole gives Interior; the first Boundary or Interior in part order wins. This is PostGIS's point-in-polygon rule for these predicates. |
| Selected DE-9IM Point/Point and Point/polygonal matrices and matches | Exact even-odd ring location with shell-first hole suppression and first decisive part, plus the pinned reference's nominal areal dimensions ([selected relations](selected-relate.md)); assurance does not gate admission. |
| ST_DWithin, ST_Distance | PostGIS's planar distance (`distance-pairs.md`). |
| ST_Area | PostGIS's planar area: the shell's area minus each hole's (`region-pair-area.md`). |
| ST_Envelope, ST_XMin, ST_YMin, ST_XMax, ST_YMax | The bounds of each part's shell, as PostGIS's bounding box. A hole that leaves its shell widens no bound. |
| Region/Region predicates: Intersects, Contains, Within, Covers, CoveredBy, Touches | The region rule below. |
| Overlay, union and region-pair area | The rule of `geometry-overlay.md`: a row whose operand rings overlap is refused with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, naming the row. |

Points take the region rule instead against the image of an Intersects
operand's row of another family ([intersects-operand.md](intersects-operand.md)).

Prepared indexes, coverage grids and candidate boxes never depend on validity:
their boxes cover every ring, so they stay conservative on any ring set.

## The region rule

PostGIS 3.6.4 decides a polygon/polygon predicate in two steps. It first tests
the outward binary32 boxes of the two geometries, built from the shell of each
polygon part only. Intersects and Touches need the boxes to overlap;
Contains and Covers need the first box to hold the second; Within and
CoveredBy the reverse. Only then does it call GEOS. On an invalid polygon,
GEOS's answer can depend on its prepared-geometry cache: the same pair can
answer differently in one query, depending on which arguments repeat. cuGeo
applies the same box test and then a fixed rule. Within and CoveredBy are
Contains and Covers with the arguments swapped; below, A holds and B is held.

1. **Box test.** Each row's box is the outward binary32 box of the shells of
   its areal parts and of every vertex of any other family. A pair whose
   boxes fail the operation's test is false. On valid rows this test never
   changes an answer.
2. **Point set.** An areal part is the interior of its shell less the
   interiors of its holes, each ring even-odd on its own, so a hole subtracts
   only inside its shell. Every ring's edges are boundary. A row is the union
   of its parts.
3. **Intersects** is true when the two point sets share a point: an edge of
   one meets an edge of the other, or a vertex of one lies in the other's
   point set. This is exact.
4. **A Point row of a mixed column** against an areal row takes the ring rule
   of the Point/Region predicates above, with exact orientation, so its
   answers do not depend on the column's layout. Against the image of an
   Intersects operand's row of another family
   ([intersects-operand.md](intersects-operand.md)) it takes this rule.
5. **Rectangle.** When A is a rectangle (one Polygon ring of five vertices,
   each a corner of A's box, every edge axis-parallel), Covers is true
   exactly when B's bounds (the shells of an areal B) lie in A's box, and
   Contains also needs B not to lie in A's boundary: a Point on it, or a
   LineString each of whose segments lies along a side. This is GEOS's
   rectangle rule, which PostGIS reaches for every rectangle A; on a valid B
   it is the answer of step 6.
6. **Contains and Covers.** B is covered when no piece of it lies outside A:
   - the first vertex of every ring and line of B is in A's point set;
   - B's pieces leaving each contact with A's boundary (a vertex of one on an
     edge of the other) lie on A's interior side of the nearest edge of A
     through the contact. That side is the left of a counterclockwise shell
     and the right of a counterclockwise hole. On a row not declared VALID, a
     piece whose nearest edge is a hole's is located in A's point set
     instead;
   - no edge of B properly crosses an edge of A, unless a vertex of another
     part of A lies at the crossing;
   - for an areal B, no first vertex of a ring of A, and no piece of A's
     boundary leaving a contact, lies in B's interior.

   Contains also needs a point of B's interior in A's interior; for an areal
   B covered by A it equals Covers.
7. **Touches** is true when the rows' boundaries meet and their interiors do
   not, with each piece located as in step 6 but always from the side of the
   nearest edge.

On a valid row each step gives the DE-9IM answer. The point set of step 2 is
not the containment rule: on some pairs of the fixture where PostGIS answers
one way in every call mode, it answers the other way, among them nested and
overlapping shells, a pentagram, a zero-area sliver, a hole equal to its
shell, and Touches along hole edges that lie outside their shell.
`tests/validity/pairs.tsv` marks each such pair: its `source` is `postgis`
and its `point_set` answer differs from `expected`.

## Agreement with PostGIS

`tests/validity/` (captured from the pinned
reference, with `manifest.json` naming the reference and every file's
SHA-256) freezes PostGIS's answers on 18 invalid polygons, 6 valid
controls, an L-shaped shell whose hole lies in the shell's box but outside
the shell, and `MULTIPOLYGON(EMPTY,EMPTY)`, against 13 probe squares, a grid
of 4,225 Points and 14 distance Points, and ST_DWithin of each shape and
probe at four radii. Four of the MultiPolygons hold EMPTY members: first,
two in the middle, last and as every member. Each region
predicate is asked unprepared, after two calls that repeat both arguments,
the shape, and the probe. The expected answer is PostGIS's unprepared one;
where the four answers differ (nested holes, nested shells, an inward spike,
parts that share an edge, an L-shaped shell's hole) the point set of step 2
gives that answer too, and the generator checks it there and on every
Intersects pair. `tests/sdk/validity_fixture.cpp` compares every answer, on
rows declared MISSING and on rows declared INVALID, with the grid's Points
both in Point layout and as the Point rows of a mixed column.
`tests/sdk/region_pair_cursor_dwithin.cpp` compares the ST_DWithin pairs,
`tests/sdk/point_region_nearest_search.cpp` the nearest rows of the
distance Points, `tests/sdk/point_region_knn_bound_oracle.cpp` the KNN bound
certificates against PostGIS's distances, and
`tests/preparation/selected_regions.cu` a selected index's spans and Point
Intersects. `tools/oracle_manifest.py verify` checks the files against the manifest
offline.

cuGeo gives the fixture's answer for every Intersects pair, every
Point/Region predicate, ST_Distance, ST_Area, ST_NPoints, the box ordinates,
ST_Envelope, with its EMPTY members, and Touches. Containment answers
differ on one class of pairs,
listed in `tests/sdk/validity_known_differences.tsv`; it is a defect against
this contract, not a rule:

| Case | PostGIS | cuGeo |
|---|---|---|
| An edge of B properly crosses two coinciding edges of A with opposite interior sides: MultiPolygon parts that share an edge, a spike folded onto itself | Contains and Covers true unprepared, and CoveredBy with the polygon second true in every call mode | false: step 6 takes the crossing as leaving A |
