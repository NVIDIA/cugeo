<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Aligned Point-pair metric cursor

`cugeo_geometry_cuda_point_pair_metric_cursor_create` is a query-independent 2D measurement
primitive over two decoded Point columns with the same complete row count. Its
request selects a checked source window, and successful pages contain exactly
one `CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS` occurrence for each selected source row.
Original uint64 row identity, row order, and duplicate values are preserved.
There is no radius, filter, broadcast, sentinel, or drop path.

## Semantics

The row rules, in guard order, are:

1. NULL on either side produces byte validity zero and deterministic +0 payload.
2. With no NULL, EMPTY on either or both sides produces validity one and +0.
3. Two nonempty Points produce validity one and the request's metric.

The metric is the length of the segment between the two Points,
`sqrt((left.x-right.x)^2 + (left.y-right.y)^2)` in binary64, permitting
fused multiply-add. Squared-length overflow keeps the separately rounded
PostGIS classification and remains a valid infinity; underflow remains the
observable binary64 result.

For a computed finite metric `v` and PostGIS 3.6.4's binary64 value `R`,
comparison requires `abs(v - R) <= 1e-14 max(1, abs(R))`, in input coordinate
units. With `S` the largest absolute XY input coordinate, the bound is at
most `3e-14 max(1, S)` units: at `S = 1e7` metres, about 0.3
micrometres. Angular coordinates stay in their CRS's angular units; a unit
conversion scales the result and bound together. The one-unit floor covers
subnormal squared differences. Exact +0, NULL,
EMPTY, nonfinite classifications, row identity and order remain exact.
Derived arithmetic propagates the metric's error under the Float64 contract;
it does not grant tolerance to copied values or other columns.

With `CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE` in the request's flags the metric is
`ST_Distance`'s Point/Point accumulator (`distance-pairs.md`), the value
`cugeo_geometry_cuda_measure_distance_pairs_device` publishes for the pair. It uses
separately rounded products and sum, taken on the differences scaled by `2^600` and
scaled back where the sum is below `DBL_MIN`, `+0` exactly for IEEE-equal
ones, and the `FLT_MAX` sentinel for a NaN or infinite coordinate or a value
not below it.
A consumer exposes the sentinel as NULL. Z and M slots are never read.
The documented Distance underflow divergence is graded against an independent
model of its scaled norm; a positive distance must remain positive, even when
PostGIS's unscaled squared differences underflow to zero.

With `CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE` the metric is the great-circle central
angle in radians between the two Points read as X longitude and Y latitude in
degrees on the unit sphere, the value PostGIS 3.6.4's
`ST_DistanceSphere(a, b, 1.0)` returns. Each ordinate becomes `pi * d / 180`
radians. Latitude beyond `+-2 pi` is reduced by `remainder(lat, 2 pi)`, then
reflected (`pi - lat`, `-pi - lat`) into `[-pi/2, pi/2]`; longitude beyond
`+-2 pi` is reduced by `remainder(lon, 2 pi)`, then shifted by `2 pi` into
`(-pi, pi]`, `-pi` read as `pi`. Out-of-range ordinates so name the same
Point. The
angle is `+0` when both normalized ordinates differ by at most `1e-12`, else
the `atan2` form of `src/geometry/sphere.cuh`, in `[0, pi]`. A NaN or infinite
ordinate gives NaN. The device's `sin`, `cos` and `atan2` round differently
from the C library's: on the stored PostGIS answers the angle is within
`2^-50` radians of PostGIS's. Requesting both flags is a descriptor error.

`CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY`, valid only beside the SPHERE flag, first
casts each Point to geography as PostgreSQL's `geography(geometry)` cast
stores it: an ordinate at most `1e-10` degrees outside
`[-180, 180] x [-90, 90]` snaps to that boundary, and a Point still outside it
has both ordinates reduced in degrees, each by the exact `remainder(d, 360)`
beyond `+-360`, longitude then shifted by `360` into `[-180, 180]` with `-180`
read as `180`, latitude reflected (`180 - lat`, `-180 - lat`) into
`[-90, 90]`. A huge ordinate therefore names the Point its exact degree
reduction gives, where SPHERE alone reduces its rounded radian value. The
cast labels an SRID 0 geometry 4326, so the SRID check reads 0 as 4326. The
cast reads only SRID 4326: creation fails with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` (missing
capability) when a declared row with two present operands, EMPTY included,
holds another SRID on either side, before any mixed-SRID error. Labels are
read per row, so per-value labels mixing 0 and 4326 are measured.

Finite derived columns use propagated absolute uncertainty from the independent
raw reference and exact scalar operands. If `T = 1e-14 max(1, abs(R))`, division
by a fixed nonzero `d` starts with `T / abs(d)`, plus outward binary64 rounding
of that division. For `N / L` with exact `N`, line uncertainty `B < abs(L)`
contributes `abs(N / L) B / (abs(L) - B)`, plus division rounding. If the
allowed nonzero denominator approaches zero while retaining its sign, there is
no finite upper magnitude bound. Its maximum magnitude is
`U = round_up(abs(L) + B)`, so the quotient retains its sign and satisfies
`abs(quotient) >= round_down(abs(N) / U)`. Rounding is outward in binary64.
This one-sided bound constrains both returned values and omitted-row LIMIT
proofs; a positive quotient cannot approach zero merely because its upper
bound is unbounded. NULL, zero, nonfinite and error classifications still
apply. Addition and subtraction
carry the input uncertainty plus each operation's rounding, including through
cancellation. No new one-unit floor is added to a derived column. Exact raw
zero and EMPTY remain exact through fixed scalar arithmetic; a cancellation
of an uncertain nonzero metric may vary within its propagated absolute bound.

`ORDER BY` compares actual computed SQL values lexicographically, with the
query's directions, NULL placement and exact secondary keys. The oracle
matches complete rows by identity and multiplicity against its independent
uncapped population, checks each value's own bound, then checks actual-key
order. A changed primary key may change the reference order only within its
propagated uncertainty. Under `LIMIT`, row count stays exact and every omitted
population row must be able to follow the returned last row within its own
key uncertainty and exact secondary keys. An omitted row that must precede
that boundary fails. An unavailable complete population cannot prove an
alternative boundary selection. These are oracle comparison rules; query
sorting uses ordinary SQL comparisons.

The complete declared window is preflighted at creation. Different geometry
SRIDs report `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH` when at least one row has two non-NULL
operands; EMPTY counts as present. If every declared row has a NULL operand,
strictness suppresses the body/SRID error and the cursor emits invalid rows.
The zero-row domain likewise succeeds. Geometry kind, equal row-domain, request
shape, context ownership, and range errors are descriptor errors and are not
suppressed by NULL.

## Pagination and telemetry

`next(capacity)` scans at most `capacity` rows and always publishes that many
ordered occurrences until the window is exhausted. DONE is authoritative;
calling next after DONE returns an empty immutable page. Allocation admission
occurs before continuation advance, so a pre-work `CUGEO_GEOMETRY_CUDA_CAPACITY` is retryable
at the same row. Any failure after work starts is terminal FAILED. An accepted
cancellation drains submitted work, publishes no partial page, and becomes
terminal CANCELLED.

Info reports committed batches, scanned/emitted rows, state/status, and atomic
submission checkpoints. Telemetry is cumulative over committed pages only.
Its NULL, EMPTY, and evaluated counts are mutually exclusive; valid equals
EMPTY plus evaluated, invalid equals NULL, and emitted equals scanned. Page
capacity maxima and custom-kernel launches exclude rejected retries.

## Ownership, streams, and resource limits

The cursor retains its context and both input geometries. The provider charges
public and private cursor metadata to the context host budget and its retained
control buffer to owned-device admission. Every page independently
checks output-row, host-export and owned-device limits and free device memory before
scanning. Failed creation or unpublished work releases every reservation and
drains device uses before destroying their storage.

Host export writes parallel source-row, distance, and byte-validity arrays.
`cugeo_geometry_cuda_result_borrow_point_pair_metrics_device` exposes the same arrays only on
an explicit nondefault consumer stream owned by the result's CUDA context. Its
readiness event and blocking, retryable lease release follow the common lease
contract. A page owns its storage and retains the context; a lease retains the
page. Therefore pages may outlive inputs and cursors, and leases may additionally
outlive the page and caller context handle.

For WKB Point inputs, creation reads immutable source row states for the
complete strict-NULL/CRS preflight without normalizing coordinates. `next`
normalizes aligned source windows of at most `point_tile` rows through the
shared operand owner, filling the requested ordered page across windows.
Only the current normalized operands are retained. Their coordinates and
workspace depend on the window size; original input storage and immutable
output pages are charged separately. Source IDs and creation-time errors
retain the semantics above.
Metric totals accumulate on the device across normalization windows. Each
nonempty page reads its metric control packet once, after all its windows;
normalization retains its own evidence reads.
