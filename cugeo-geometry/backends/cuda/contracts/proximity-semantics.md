<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DWithin native contract

The C++ provider implements Point/Point and Point/Polygon/MultiPolygon in both
logical operand orders. These capabilities are implemented but unqualified.
Explicit-pair Boolean requests and the
prepared pair cursor carry the threshold signature; the capability record
identifies operation/families/result and does not encode threshold modes.
The region operand may also hold the Point rows of a mixed region-layout
column (family 1, one single-vertex ring), and a prepared cursor's index
may be a Point column's index, which holds its rows the same way: such a
row has no edge, so its distance is the Point/Point distance to its vertex,
as PostGIS measures two Points.

Paired requests support aligned, indexed, singleton-left and singleton-right
logical domains. Indexed maps may repeat either original row and use UINT64_MAX
for a missing operand. A radius column indexes the original declared occurrence,
including missing and duplicate pairs. Scalar validity and every column validity
byte are explicit. Scalar count is always one, including zero domains. All
inactive fields are zero; per-pair inactive scalar payload is positive-zero bits.
Descriptor shape, extents, map rows and validity bytes are validated before
semantic evaluation. Host radius value payloads are not inspected for admission.
The first semantic error is the earliest declared occurrence, independent of
thread scheduling or tile size. `cugeo_geometry_cuda_measure_distance_pairs_device` reports
the same error for pairs of every family over device maps
(`distance-pairs.md`).

For each evaluated pair, strict NULL across both geometries and radius wins.
A present radius less than zero raises CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS (13), SQLSTATE XX000,
with exact message `Tolerance cannot be less than zero\n` (terminal newline).
Negative infinity and negative subnormal values error; negative zero does not.
Next, mismatched CRS raises CUGEO_GEOMETRY_CUDA_CRS_MISMATCH (12), SQLSTATE XX000, preserving
logical operand family/order with prefix `LWGEOM_dwithin`. Typed empties then
return false. NaN and positive infinity are valid, nonNULL payloads; neither can
suppress a preceding CRS error. Matching-CRS NaN returns false. Scalar NULL and
zero Cartesian domains perform no semantic pair evaluation.

Point/Region values follow `distance-pairs.md` "The value": exact decisions,
the candidate bound and the separating ring. Membership and zero distance are
decided exactly for all finite inputs; values are within the candidate bound;
overflow can leave the sentinel (DWithin TRUE at radius `FLT_MAX` where
ST_Distance is NULL). Explicit-pair evaluation traverses the relevant geometry
without spatial pruning. Prepared cursors use only the conservative policies in
[proximity pruning](proximity-index-proof.md),
[index selection](proximity-index-selection.md) and
[Morton range enumeration](proximity-morton-range.md), with exact unpruned
traversal when a policy is inapplicable.

The prepared pair cursor uses immutable prepared region coordinates, checks
region and key versions, and bounds the declared SQL-left range in either
orientation before zero-domain shortcuts. It supports scalar radii only. Its
guard preflight scans for the first nonNULL operands in the complete declared
domain, including typed empties, before negative-radius/CRS handling.
Per-Point or per-Point-group state resumes prepared proximity-index, region and
edge traversal in bounded work units. A capacity-full hit remains pending and is emitted exactly once in a
later batch. Original logical left/right row IDs are emitted; aggregation stays
outside cugeo-geometry-cuda. Selections and per-pair cursor radii are unsupported.

Explicit-pair blocking and job calls exist. Submission copies both host index maps and all
host radius values/validity under the context host budget before returning; it
retains input handles through completion/drain. Binary64 payload bits are copied
without normalization. Every geometry owns its storage, so retained inputs need
nothing from the caller. Accepted cancellation stops future submissions,
drains work and prevents result publication. Output storage, retained geometry,
prepared storage and all transient scratch are charged by physical allocation.

Radius arrays in this ABI are explicitly HOST memory. Device-resident threshold
columns are unsupported. Provider resources and cancellation are private to
their factory. The cuda-oxide provider is unavailable; requesting it does not
fall back to C++.

The private evaluator publishes candidates within the bound, never NaN or
`-0`. Ring membership is the sum of per-edge contributions, each zero outside
the edge's closed y-range. A polygon measures to its separating ring, the first
containing hole in stored order.

Reference: PostGIS 3.6.4 outputs, compared within
`2^-45 S + 2^-510` (`distance-pairs.md`).

`cmake/ProximityTargets.cmake` registers `proximity_numerical_oracle` against
the moderate, adversarial and sentinel binary fixtures. It supplies each
sidecar's observation count; the test fails on zero or mismatched comparison
counts or an answer code outside -4..1. Python and PostGIS are test-data
infrastructure, not query-time dependencies. The numerical test's own device
arena is capped at 2 GiB.

The frozen answers are compared under the band rule of
`tests/proximity/postgis_fixture.hpp`: per pair and order, a stored answer is
owed where the radius lies more than the reference band outside the stored
TRUE/FALSE bracket, either answer is accepted inside it, radius 0 owes the
exact intersection decision of the rational oracle
(`tests/geometry/exact_distance_reference.hpp`), and radii two bands either
side of the bracket are added. Guard cases, error codes, NULL and EMPTY
operands and non-finite or `FLT_MAX` radii compare exactly. Each replay
reports its compared, either, radius-0, overruled and placed counts and fails
when none were compared or no radius 0 was decided.

`numerical.cu` also covers work-one resumption, long/short rows, empty
components, malformed rings/maps/validity, missing operands, NULL payload
suppression, output-base canaries, zero domains and extent overflow. Invalid
input rejection is separate from numerical comparisons. The traversal-policy
tests check every candidate against the exact rational oracle (zero exactly
for intersecting input, within the candidate bound, the lattice clause) on
generated edge and ring corpora with underflowed, subnormal, saturated and
nonfinite coordinates, and keep the independent dyadic parity oracles of
membership. Numerical tests alone do not qualify SDK lifecycle,
jobs, grouped output or compiler integration.
