<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spherical polygon containment

`spherical_ring::locate_polygon` locates a point against a nonempty WGS84
Polygon on the sphere. It reads longitude and latitude in degrees from
the device geometry column's X and Y slots. The caller handles NULL,
EMPTY and CRS checks before passing the ring offsets.

Each simple closed ring encloses the smaller part of the sphere bounded
by its minor great-circle arcs. The exterior ring supplies the shell.
The remaining rings remove hole interiors from the shell. Shell and hole
boundaries belong to the Polygon. Reversing the vertices preserves occupancy.

The CUDA classifier locates the smaller side from the signed exterior
turns and counts the transverse crossings of a ray from the interior of
one edge to the point. When the turn sign is inconclusive and every vertex
lies strictly in one latitude hemisphere, the smaller side lies in that
hemisphere. The classifier traces a ray from the opposite hemisphere,
where the start is outside. If a ray might hit a vertex, the classifier
tries another start. Directed arithmetic bounds determine which signs
and crossings it can prove.
[Gauss–Bonnet](https://ghomi.math.gatech.edu/LectureNotes/LectureNotes16U.pdf)

A ring with fewer than three nondegenerate edges contributes only its
boundary. A collapsed hole excludes no interior. The result identifies
an exact boundary hit, a collapsed shell, an antipodal edge, invalid
input or an unresolved side. Equal hemispheres lack a smaller side.
The result is unresolved when the available sign and crossing bounds
cannot prove membership. A zero-area ring with three or more edges can
leave the orientation unresolved. Exact hits on a ring boundary return
boundary.

The [frozen cases](../tests/geometry/fixtures/geography-rings/manifest.json)
retain native distances and shell areas in both ring orientations.
Some native distances change when a ring is reversed. Some are zero for
points on both sides of a simple ring. The tests use independent separation
and spherical triangle areas for those cases.

The ring classifier reads X and Y through a vertex accessor. Packed
GeometryColumn and WKB vertex spans use the same winding, boundary and
hole rules. The accessor borrows storage through the device call, so
unaligned WKB coordinates can remain in their encoded byte order.
