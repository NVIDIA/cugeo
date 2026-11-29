<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Grouped Point convex-hull area

Relational `ST_Collect` is a general aggregate. These primitives are optional
strategies for Point hull-area demand; they do not restrict which consumers
may read a collected geometry. Observable members use the
[grouped collection](grouped-collect.md) operation, and per-row hull and area
operations remain independently callable.

`cugeo_geometry_cuda_compute_grouped_point_hull_areas_device` is a blocking,
query-independent XY primitive for the fused spatial expression
`ST_Area(ST_ConvexHull(ST_Collect(grouped Points)))`.  Relational grouping,
group keys, input row counts, `HAVING`, sorting, and limiting remain outside
cugeo-geometry-cuda.

The input is one immutable decoded Point carrier plus device-resident original
Point row IDs partitioned by uint64 group offsets.  Member order is arbitrary,
duplicate occurrences are preserved by the carrier and have ordinary convex
hull set semantics.  Output row `i` corresponds to offset interval
`[group_offsets[i], group_offsets[i+1])`.

## SQL and geometry semantics

NULL members are ignored by `ST_Collect`.  An empty interval or a group whose
members are all NULL produces an invalid area with deterministic positive-zero
payload.  Any non-NULL member makes the result valid.  A group containing only
typed EMPTY Points, one distinct nonempty Point, two distinct Points, or only
collinear Points has exact positive-zero area.  Only XY participates; Z and M
slots do not affect the hull or area.

Each group's present members, EMPTY included, must carry one common SRID
label. Per-value inputs check this membership before vertex selection can
discard interior Points. An incompatible group raises `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`
with the collect operation and both labels, in unspecified order. NULL
members contribute no label. Valid groups may have different labels.

Nonempty coordinates are sorted lexicographically by exact binary64 X/Y and a
row-ID tie break.  That order is produced by four stable segmented sorts,
least-significant key first, over the whole submitted membership at once, keyed
on the group offsets: row ID, then Y, then X, then a single bit separating hull
candidates from non-candidate members.  Signed zeros compare equal under the
order, so -0.0 and +0.0 share one sort key.  The order is a deterministic
function of the input alone.  Andrew's monotone chains
(`src/geometry/monotone_hull.cuh`, which also build `ST_ConvexHull`'s
hulls) remove duplicate,
collinear, and interior points with an orientation predicate that is exact for
every finite binary64 input (`region_region::orient_finite`,
`src/geometry/region_region.cuh`): an fma filter decides when its result
and products' exponents certify the sign, and otherwise an integer
evaluation of the determinant's six ordinate products that has no range
limit (`src/geometry/unbounded_orientation.cuh`).  Hull membership is therefore
exact for every group whose members have finite XY.  A NONEMPTY Point may
carry a NaN or infinite X or Y (Point intake admits one, as the reference
does).  PostGIS 3.6.4 fails the query with GEOS's `IllegalArgumentException`
("orientationIndex encountered NaN/Inf numbers") when `ST_ConvexHull` meets
such a member among at least three distinct Points, and answers the hull of
smaller groups.  Both grouped hull calls return `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` when any
member names a NONEMPTY Point with non-finite XY, after the membership
descriptor checks, and the diagnostic names its row and membership
position.
The area is that of the exact hull's ring (`geometry-functions.md`,
"Area"): it lies within gamma(h + 4) W L + h eta + 2u A* + eta of the
exact hull's area A*, h the hull's vertices plus its closing one, W its
box's larger side, L its edges' summed |dx| + |dy|, u = 2^-53,
eta = 2^-1074, gamma(m) = m u / (1 - m u), and PostGIS 3.6.4's
`ST_Area(ST_ConvexHull(ST_Collect(...)))` lies within the same bound where
GEOS's hull is the exact hull, so the two differ by at most twice it. The
bits are a function of the hull's vertex set: the same under any
permutation of the members and whatever the group's size or path. A hull of
integer vertices of magnitude at most 2^20 has its exact area. Exact zero is
+0, an area below the subnormal range +0 or a subnormal within the bound.
When every member has finite XY, every group is answered and the area is
never NaN: it is `+inf` only when A* exceeds the largest finite binary64 (a
valid value, not an error). No finite coordinate can fail another group or
the call. A member with non-finite XY is the one exception: it refuses the
whole call with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` and no group is answered.

When a group has more members than a warp has threads, every group's hull
is built by the segmented pass `ST_ConvexHull` uses
(`src/device/segments/convex_hulls.cu`): one thread chains each warp-sized
chunk of a group's sorted candidates, and consecutive chunks' lower and upper
chains merge pairwise, level by level, at their exact tangents. Each chain is
a unique function of the group's points, so the hull vertices and their
row-ID representatives equal the single chain's. The hull's points are then
laid out counterclockwise from its first vertex in the sort order, and a
warp per group measures that closed ring (`src/geometry/ring_area.cuh`).
Original group presence and the first non-NULL membership position are found
per member in parallel, including for vertex selection of EMPTY-only groups.
Otherwise, or when that pass's workspace is refused for capacity, one thread
per group builds its chains directly and its warp measures each of its
threads' hulls in turn, the same ring in the same order, so the area bits do
not depend on the path.

## Differences from PostGIS

PostGIS computes `ST_ConvexHull` with GEOS, whose hull is not exact for nearly
collinear or extreme-scale inputs; cuGeo returns the area of the exact hull.
Measured against PostGIS 3.6.4 / GEOS 3.14.1:

- Exactly or nearly collinear members.  GEOS may return a non-convex, sometimes
  invalid polygon through points on a hull edge, or a sliver for exactly
  collinear points.  Four exactly collinear points at about 1e-7 give `+0`
  here and 5.0487e-29 in PostGIS (GEOS 3.9.0 gave the same sliver).  On a
  randomized set of 4,000 groups (uniform, lon/lat at 1e-6, integer grids with
  collinear hull-edge points, collinear sets, duplicates, circles; scales 1e-9
  to 1e12) PostGIS 3.6.4 differs on 27 groups where GEOS 3.9.0 differed on 1;
  on all 4,000 cuGeo's hull equals an independent exact model's (rational
  orientation), so its area lies within the bound above of the exact one.
- Coordinates whose differences or products overflow or underflow binary64
  (roughly beyond 1e154 or below 1e-154).  GEOS's orientation loses the sign
  and collapses true triangles to a LineString, area 0; cuGeo returns the
  area of the true hull.  On 6,000 groups at scales 1e-300 to
  1e300, including groups mixing magnitudes, PostGIS differs on 750; all but
  one involve magnitudes outside 1e-100..1e100 (the one is a nearly collinear
  group at 1e9), and cuGeo's hull equals the exact model's on all 6,000.
- One mixed-magnitude group (33 points between 1e-301 and 9e299) crashes the
  PostgreSQL backend inside GEOS 3.14.1's `ST_ConvexHull`; cuGeo answers it.
- A hull whose area exceeds binary64, such as the triangle
  `(-DBL_MAX 0), (DBL_MAX 0), (DBL_MAX DBL_MAX)`: GEOS collapses it to a
  LineString (area 0), and PostGIS's own `ST_Area` of the true hull polygon
  is NaN, a reference defect (`geometry-functions.md`, "Area"); cuGeo
  returns `+inf` (`tests/sdk/grouped_point_hull.cpp`).

## Ownership, validation, and bounds

The request binds to the Point carrier's complete immutable identity.  Its row
and offset spans must be aligned mapped device allocations on the declared CUDA
context and device, with exact byte extents and an explicit producer stream.
The operation waits for prior producer work and borrows the spans only until
the blocking call returns.

A side-effect-free device preflight checks offset endpoints, monotonicity, and
every member row ID before result execution.  Those scans are parallel; the
reported position is the smallest invalid one, and an invalid offset suppresses
the row report exactly as an ordered scan would.  The exact implementation has
no fixed per-group point limit and no approximation path.  It admits an
overflow-checked global workspace of four uint64 entries per submitted member:
a two-array row ping-pong for the segmented sort, plus a
two-member-per-input span that carries the sort key ping-pong and is then
reused as the per-group chains, plus the segmented sort's own scratch.
The parallel path reuses that span for the candidates' X and Y and adds a
ring of one uint64 slot per member and per group and five uint64 per group
(hull counts, candidate end, first present member); its scratch span is the
larger of the sort's and the hull pass's (32 bytes per member, 72 per chunk
and 66 per group, then the hulls' points, 16 bytes per ring slot). All slices are included in
the overflow-checked, context-owned workspace and used on its stream. Group
offsets and per-group facts remain on device; the preflight's one host read
also returns the largest group's size. If the parallel workspace cannot
allocate, the call retries the one-thread-per-group workspace before
reporting a capacity failure.
No count is bounded at `INT32_MAX`.  `cub::DeviceSegmentedSort` takes
`int64_t` item and segment counts and, for the `uint64_t` group offsets, sizes
each segment as an `int64_t` offset difference, so a single group may hold any
number of members.  The member and group counts are bounded only by the signed
range of those parameters and by the workspace byte arithmetic.  A budget or
extent failure returns `CUGEO_GEOMETRY_CUDA_CAPACITY` before a result is published.

Telemetry follows the `cugeo_geometry_cuda_stats` convention.  `kernel_launches` counts the
direct custom launches only. The four segmented sorts and the parallel
path's chunk-offset scan are CUB calls counted in `primitive_calls`, the
scratch span's size in `primitive_scratch_bytes`.  These counters are implementation telemetry, not a
stable contract.

The result owns one binary64 area and one byte validity per group.  Allocation,
kernel, ownership, and descriptor failures release all unpublished
storage, leave the context immediately retryable, and never expose a partial
group prefix.  Host export copies only the logical group count.  A typed device
lease establishes consumer-stream readiness, retains the result and context,
and may outlive the original result, Point, and context handles.
