<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Coordinate constructors

Owns: `cugeo_geometry_cuda_geometry_construct_device`, Point and Envelope construction from
device binary64 ordinates under `CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS`. The C++ provider
implements the blocking constructor API with owned WKB output. SQL stages
execute Point and Envelope calls over columns and scalar ordinates. SDK
availability alone does not establish SQL execution or qualification.

## Inputs and values

The canonical meanings are `MakePoint(x, y)` and
`MakeEnvelope(x1, y1, x2, y2)` in
[`cugeo-geometry-plan`'s catalog](../../../crates/plan/src/catalog.rs).
The SQL forms are `ST_MakePoint(x, y)`, `ST_Point(x, y [, 0])` and
`ST_MakeEnvelope(x1, y1, x2, y2 [, 0])`. Operands are Float64 after the
frontend's ordinary coercion. An explicit SRID accepts a bare integer zero
or untyped NULL; other SRID forms and Z/M constructors are outside this
bounded SQL contract. These rules do not provide runtime SRID labeling or
coordinate transformation.

Each evaluated occurrence produces one planar XY geometry in its input row
domain, with SRID 0 and absent CRS. Units are the input coordinate units;
no geographic interpretation, projection or unit conversion is inferred.
Scalar operands broadcast over that occurrence's rows. Repeated, reordered
and joined rows keep their own ordinate and payload associations.

Point copies `x` and `y` exactly. Envelope always constructs a Polygon with
one ring of five vertices, in this exact order:

```text
(x1 y1, x1 y2, x2 y2, x2 y1, x1 y1)
```

For example, `MakeEnvelope(3, 2, -1, 4)` has the ring
`(3 2, 3 4, -1 4, -1 2, 3 2)`. Bounds are never sorted. Equal bounds retain
the five-vertex Polygon, even when it has zero width or height. This is
distinct from the geometry-derived Envelope operation, which can produce a
Point or LineString ([geometry-functions.md](geometry-functions.md)).
Construction neither repairs degenerate rings nor declares them OGC-valid.

Coordinate equality is exact binary64 equality of stored bits, including
the sign of zero, subnormals and the largest finite values. Construction
performs no coordinate arithmetic, rounding, snapping, flushing to zero or
clamping. NaN and either infinity are accepted constructor values and are
retained in their ordinate positions. Envelope repeats the first pair's
bits at the closing vertex, including NaN bits. The captured reference's
NaN is a quiet binary64 NaN; that capture supplies no additional promise
about PostgreSQL input conversion of arbitrary signaling NaNs or NaN
payloads. The SDK producer's already supplied binary64 bits are copied.

## NULL and EMPTY

Constructors are STRICT: a NULL ordinate or explicit NULL SRID yields a
typed NULL geometry. A NULL payload is never interpreted as a coordinate.
An undemanded occurrence likewise produces no evaluated geometry value and
does not inspect coordinates or raise an operation-body error.

A Point constructed with two NaN ordinates is logically NONEMPTY, has one
Point and one vertex, and yields NaN from X and Y. A typed POINT EMPTY is
EMPTY, has no vertex, and yields NULL from X and Y. Their XY WKB bytes can
be identical. A parser's all-NaN Point EMPTY convention therefore cannot
recover the constructor's logical state. A non-NULL Envelope retains its
five vertices even with NaN or infinite ordinates; degeneracy does not make
it EMPTY. NULL, EMPTY and NONEMPTY remain separate row states.

The independent captures in
[`tests/fixtures/constructor-reference`](../../../tests/fixtures/constructor-reference)
retain full constructor rows, input bits, ISO WKB, EWKB, counts, types,
SRIDs, consumer observations and SQLSTATEs. The SDK's
[logical WKB captures](../tests/geometry/fixtures/constructor-reference)
also distinguish typed EMPTY and NONEMPTY NaN Points, including nested
members. Those broader transport fixtures do not admit Z/M constructors.
`tools/oracle_manifest.py verify` checks the retained inventory and payload
against their manifests. Reference capture is test infrastructure; PostGIS
never executes a cuGeo query.

## Storage and publication

The selected value owner is SDK-owned device WKB, shared with
[MakeValid's lossless WKB owner](makevalid.md#wkb-storage). A geometry uses
`CUGEO_GEOMETRY_CUDA_WKB` for finite, nonfinite, all-NULL and zero-row constructor columns.
Its immutable device storage holds zero-anchored Int64 offsets, complete
records, root row states, families and dimensions. Each record is 21 bytes
for Point and 93 for Envelope. While the NULL rows' records would take no more
bytes than the offsets column, row i owns the slot at byte record·i and a NULL
row's slot holds zeros; otherwise records are packed in row order and a NULL
row has none. Point-header offsets
identify NONEMPTY NaN-XY Points; the producer supplies these sparse logical
facts even where an encoded Point alone would be read as EMPTY. Point and
Envelope roots have family Point and Polygon respectively and dimension XY;
NULL roots contribute no family. Structural validation does not upgrade
assurance ([validity.md](validity.md)).

A constructor adopts the records it wrote with the inventory it wrote them
with, after one host read of its present-row and claim counts; it runs no
validation walk over its own output. Fill and the other WKB producers
validate. Descriptor rejection leaves storage with its caller. Fill, borrow, same-kind gather and publication use
the shared WKB implementation; a constructor supplies records and logical
facts rather than another lossless geometry owner. Gather preserves order,
duplicate occurrences, identity and companion facts; a missing row is NULL.
A gather with any WKB source and flags zero accepts decoded Point and region
sources beside it and writes all selected rows into the shared WKB owner.
Decoded rows keep their stored dimensions, coordinate bits and EMPTY members;
NULL rows carry no payload.

The normalized upload, fill, GeoArrow import and ordinary WKB decode
interfaces keep their finite-XY validation, with their documented EMPTY
Point convention. Transport acceptance is separate from decoded-geometry
acceptance. Private demand-aware WKB operands do not authorize removing
those public checks or restricting constructor delivery to finite values.

Ordinary device publication uses the existing blocking Arrow geometry
export: nullable binary WKB with Int64 offsets, ready buffers and a null
synchronization event. ISO WKB uses `geoarrow.wkb` metadata; EWKB uses
`large_binary` and its encoding declaration. At SRID 0 there is no EWKB SRID
word; ISO metadata carries no CRS. NULL rows have repeated offsets and no
payload. The shared writer emits little-endian records and preserves
coordinate bits and the written Envelope order. The
[export header](../include/cugeo/geometry/cuda/cuda_interop/geometry_export.h)
owns encoding and Arrow release rules.

Wire publication carries bytes alone. Reimporting the bytes of a NONEMPTY
NaN-XY Point through ordinary WKB decode can yield EMPTY; publication does
not erase the source handle's companion facts or promise lossless logical
reimport. Native GeoArrow export of WKB-kind storage is a missing
capability. An output encoding request must follow the actual carrier's
capabilities; type inference alone does not establish native export.

## Consumers and demand

Construction accepts nonfinite values without imposing a finite-coordinate
precondition from a later consumer. Storage, row-state access, gather and
WKB publication retain their values. X/Y reads a NONEMPTY Point's stored
ordinate, including NaN or infinity; a NULL or typed EMPTY Point gives NULL.
Type and count observations retain family and logical occupancy.

The pinned reference captures separate the following consumer results.
Here `p = MakePoint(x1, y1)` and
`e = MakeEnvelope(x1, y1, x2, y2)`:

| Ordinates `(x1, y1, x2, y2)` | Consumer | Reference result |
| --- | --- | --- |
| `(1, 2, -3, 4)` | `Distance(p, e)`; `Intersects(p, e)` | +0; true |
| `(1, 2, -3, 4)` | `Area(e)`; `Boundary(e)` | 8; the five ring vertices as a LineString, in order |
| `(NaN, 2, 3, 4)` | `Distance(p, e)` | operation-body error, SQLSTATE `XX000` |
| `(NaN, 2, 3, 4)` | `Intersects(p, e)` | false |
| `(+Infinity, 2, 3, 4)` | `Distance(p, e)`; `Intersects(p, e)` | +0; false |
| `(NaN, NaN, 2, 4)` | `X(p)` | NaN, with NONEMPTY logical state |

These are exact observations of those operands, not blanket rules for all
nonfinite distances, topology, areas or boundaries. Each consumer retains
its own numerical evaluator, NULL/EMPTY/CRS precedence and supported domain.
The shared WKB operand owner materializes only demanded rows for that
consumer and retains the logical Point facts. A column of XY Point records
cannot fail to decode: under a demand that covers the column it decodes
every row, as a decoded column is read. Otherwise one count of the demand
mask decides the layout: the demanded rows decode without a structural scan
into a demand-sized output when that output, with its keys and selection
scratch, takes fewer bytes than a whole-column output, and into the
whole-column layout otherwise. A storage capability supplies
no additional spatial algorithm or native encoding capability.

The adapter must preserve evaluation domains before consumer admission or
materialization. A removed filter row, an unselected CASE arm, a skipped
AND/OR operand or an unread target past LIMIT must not raise the NaN
distance error. The corpus retains an unguarded raising control and guarded
CASE, AND, OR, filter and LIMIT outcomes. Whole-column decoding before these
guards cannot establish the required demand behavior. Join pruning and
scalar broadcast also preserve strict NULL and the consumer's demand.

A supported constructor query requires successful GPU construction and
consumer execution for its admitted domain. A missing consumer capability
is reported by selection or native admission as MissingCapability, with the
existing typed status mapping; it is not a malformed constructor value or
a successful query. CPU geometry fallback and a finite-only delivery do not
satisfy this contract.

A region index (`cugeo_geometry_cuda_index_prepare`) over a row with a NaN or infinite X
or Y is such a gap: preparation returns `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` and publishes no
index, so a join or point-region predicate over a nonfinite constructed
Envelope is refused as MissingCapability, although the reference answers it
(the `Intersects(p, e)` rows above). A ring whose first and last vertices
hold the same NaN ordinates is closed; the refusal is for the nonfinite
vertex, not for the ring encoding.

## Allocation, streams and failures

Output, companion facts and scratch use the context allocator and budgets
in [allocation-accounting.md](allocation-accounting.md). Row counts, span
sizes and offsets use checked 64-bit arithmetic. The selected storage is
independent of the inputs after successful construction; releasing scalar
columns cannot invalidate a retained geometry, gathered result or export.

Device reads follow the explicit same-context producer-stream/event rule in
[`cuda_interop/common.h`](../include/cugeo/geometry/cuda/cuda_interop/common.h).
Input buffers stay live and immutable until the blocking call completes.
Consumers borrow on an explicit same-context stream. A storage or row-state
lease retains the geometry and its context past originating-handle release
until successful blocking lease release. A failed release retains that lease
for retry ([leases.h](../include/cugeo/geometry/cuda/cuda_interop/leases.h)).
Arrow schemas and arrays release independently; consumers complete reads
before array release. Final release returns owned storage after queued uses
retire; shared physical pages follow the allocator's existing accounting.

Failures publish no partial geometry or Arrow output. Descriptor and span
defects use `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`, context/device ownership mismatches
`CUGEO_GEOMETRY_CUDA_WRONG_OWNER`, actual device/count exhaustion `CUGEO_GEOMETRY_CUDA_CAPACITY`, and
host exhaustion `CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED`. Missing SDK capability uses
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED` or the existing unavailable-provider status. CUDA faults
retain their device-error class. Consumers report reference semantic errors
through their existing typed SQLSTATE mapping, separately from capability
refusals. No constructor-specific error taxonomy is implied.
Queued uses and unpublished buffers retire under
[resource-retirement.md](resource-retirement.md); success adds no stronger
device-wide synchronization, determinism or isolation guarantee.
