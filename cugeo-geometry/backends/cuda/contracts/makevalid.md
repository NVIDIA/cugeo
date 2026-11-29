<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MakeValid

Owns: the selected default-linework repair semantics and lossless device WKB
publication contract. `cugeo_geometry_cuda_geometry_make_valid_device`
(`cugeo/geometry/cuda/cuda_interop/geometry_operations.h`) implements it for planar
XY Polygon and MultiPolygon rows and returns `CUGEO_GEOMETRY_CUDA_WKB` storage; the
capability is advertised in [capabilities.json](capabilities.json).

## Input and result

The selected form is `ST_MakeValid(geometry)`, the pinned PostGIS default
linework method, on planar XY Polygon and MultiPolygon rows. The profile is
`CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS` in `cugeo/geometry/cuda/api.h`, corresponding to the
planar XY semantic profile in `cugeo-geometry-plan`. Stored XYZ, XYM and XYZM repair
has no interpolation contract and is a missing capability. Lossless WKB
transport retains those axes when supplied by another producer.

Each demanded input occurrence produces one output row in the same row
domain. Reordering, gathering and duplication preserve occurrences. A NULL
input or missing gather row produces NULL; an undemanded row produces NULL
without inspecting its coordinates or raising a row error. Polygon EMPTY
and MultiPolygon EMPTY keep their type. The input SRID, CRS metadata, planar
edge interpretation and coordinate units are preserved, without a transform.
The SDK stores coordinate bits, axes and the caller-bound integer SRID.
As in GeoArrow import, the embedding caller owns the original CRS, edge and
unit declaration and reapplies it through its Arrow schema owner when
publishing the operation result. An integer SRID does not preserve an
arbitrary source declaration. The SDK geometry ABI owns no arbitrary CRS JSON,
and preservation requires no byte-for-byte JSON serialization. The general
host Arrow result exporter regenerates metadata from SRID; it does not retain
arbitrary source declarations and does not establish this operation guarantee.

Linework repair follows pinned PostGIS, including invalid rings, overlapping
parts, holes outside shells and collapses. It retains the complete result:
Polygon, MultiPolygon, LineString, MultiLineString, Point, MultiPoint or
GeometryCollection, including nested collections and empty members. A
collapsed polygon can become a line or point; a repaired polygon with a
spike can be a collection. Neither an areal projection nor a contact flag
represents that result. Valid controls retain the reference's vertices,
repeated vertices, family, dimensions and orientation.

Repair is explicit. It imposes no validity precondition on other operations
and accepts MISSING or INVALID evidence under [validity.md](validity.md).
Decode and family checks do not establish validity. A validity-based bypass
needs an actual check or caller-owned evidence valid for the input version;
the device validity operation is not a prerequisite for repair itself.
Weighted-depth overlay regularization is not default-linework MakeValid.

## Comparison

Topology, component retention, nesting, family, dimensions, SRID, coordinates
and orientation must agree with pinned PostGIS. Coordinate tolerance is zero
for every input vertex. A constructed crossing is computed from exact
integer sums with a faithful division (`planar::Crossing::kExtended`): each of
its ordinates is within 1 ulp of the exact intersection of the two segments, and may differ from the
reference's rounding of it by that ulp. The overlay tolerance and
snapping-grid differences do not apply here. No normalization may remove repeated vertices,
merge components, flatten collections, promote single types to Multi types,
reverse a ring or discard collapsed components.

Ring start vertices and component order may differ, as in buffer's documented
ordering difference ([region-union.md](region-union.md)). Compare closed rings
up to cyclic rotation, preserving direction and vertex multiplicity; compare
components and holes as bags within their own parent. A polygon's shell stays
its shell. LineString coordinates retain their reference direction and order.
Row order stays exact. There is no additional deterministic serialization
guarantee. Byte/order identity is recorded separately from contract equality;
topological equality alone cannot establish this contract.

## Device publication and ownership

Publish the full result through the Arrow C Device interface as a nullable
binary WKB column, with Int64 offsets and device payload/validity buffers.
ISO WKB uses `geoarrow.wkb` and CRS metadata; EWKB carries SRID and Z/M flags
as specified by `cugeo/geometry/cuda/cuda_interop/geometry_export.h`.
Nested WKB records retain their types, axes and coordinates, and their EMPTY
members as WKB-kind publication below states.
The existing native region layout and native mixed-family GeoArrow export
cannot carry this contract; round-tripping through them is not lossless.

The context allocator owns and accounts for output and scratch under
[allocation-accounting.md](allocation-accounting.md). Work waits on the
explicit producer stream/event and uses the context stream. Publication
follows the existing blocking Arrow export completion contract: buffers are
ready on return and the published synchronization event is null. Schema and
array release independently; retained arrays/children keep storage and its
context alive past producer-handle release. Consumers finish their stream's
reads before releasing the array. Failures publish no partial output and
retire queued work under [resource-retirement.md](resource-retirement.md).

## WKB storage

The geometry handle's `CUGEO_GEOMETRY_CUDA_WKB` kind stores an immutable SDK-owned WKB column with
zero-anchored Int64 offsets ending at its exact payload extent. Per-row states,
families and dimensions describe the root. NULL roots have family zero and XY;
their bounded payload spans are opaque and need no initialization. Same-kind
gather omits those spans and supplies no payload for missing rows. Present rows
retain exact bytes, member order, nesting, axes and coordinate bits.
Every embedded member has its parent's dimensions; a mismatch is malformed.

Sorted unique UInt64 payload-relative Point-header offsets identify producer
claims of NONEMPTY Points with both XY ordinates NaN. The structural validator
consumes each claim once at such a header. A missing ambiguous claim cannot be
proved wrong from WKB alone. An explicit root SRID must match column identity;
an absent root SRID inherits it. Nested SRID words are bounded and consumed
without changing column identity or transforming coordinates.

The published summary counts leaf parts, empty leaf parts, Polygon rings and
logical vertices. Collection containers add no leaf part; EMPTY leaves inside
them remain inventory. Encoded EMPTY Point NaNs contribute no vertex, while
listed NONEMPTY NaN Points contribute one. Root-family and axes masks describe
the column; NULL contributes XY and no family. Structural validation preserves
the producer's assurance and establishes no VALID evidence.

Adoption waits for the producer stream and transfers the Buffer only after
successful validation. Descriptor rejection leaves it caller-owned. Gather
preserves requested identity, SRID and assurance without upgrading it, completes
before return and retains no source storage. An empty selection from any
nonzero source count may omit both row and source spans. Geometry retains its
context through its last release; failures retire queued work before unpublished
storage is released. `cugeo_geometry_cuda_geometry_borrow_storage_device` exposes its named
offset/payload/sparse-Point spans and root facts; `cugeo_geometry_cuda_geometry_fill_device`
reproduces them through validation without ordinary decode normalization.
The kind remains WKB for Point-only, EMPTY, all-NULL and zero-row columns.

WKB publication uses the shared structural walk to count and rewrite each
complete record as little-endian ISO WKB or EWKB according to the export flags.
EWKB carries a nonzero effective SRID in the root, from the optional per-row
export label or the geometry identity. ISO publication requires
the caller's CRS schema declaration; the SDK schema metadata is `{}`.
EWKB labels only the root; nested SRID words do not change the effective CRS.
The existing Arrow schema owner supplies `geoarrow.wkb` metadata for ISO and
plain large_binary for EWKB. NULL rows have repeated offsets and no payload.
The shared walk counts and emits relative header/count literals and coordinate
spans. GPU proof certifies both byte partitions, row/item/word prefixes, units,
normalization, bounds and completed checks before one complete evidence read.
The provider then allocates exactly the certified payload and executes only
certified bytes, with checked launch and final retirement. Storage of Point
records alone needs no certificate: the Point row writer sizes the rows in one
read, then rewrites each header and copies the record's coordinate bits.
Coordinate bit patterns, typed EMPTY members, nesting and member order are
preserved.

The summary also derives total/max primitive-field counts K/M. For R export
rows the checked item cap is min(K,R*M). Mandatory temporary storage charges
56*C + 16*(R+1) + fixed evidence/carry records + queried scan workspace before
actual Layout/physical accounting. Exact final payload sizing does not promise
identical admission under every former total memory budget. Only an optional
pre-dispatch CCCL copy-workspace capacity refusal selects the parallel generic
certified executor; mandatory or other failures publish nothing.

WKB-kind EWKB publication preserves every collection member, including members
of an EMPTY parent, with exact nesting, typed EMPTY values and member order.
WKB-kind ISO publication preserves the same, except that it writes a Multi or
GeometryCollection, root or nested, with no nonempty leaf as its header and a
count of 0, as `ST_AsBinary` and the ISO export of normalized storage do
(`cugeo/geometry/cuda/cuda_interop/geometry_export.h`).

Internal adoption and gather retain the sparse logical Point facts. Standard
wire publication carries bytes alone: it cannot recover the NONEMPTY logical
state of a Point with NaN XY on ordinary WKB reimport. Publication does not
change the source's companion facts or establish a stronger reimport contract.

## Refusals and consumers

Only the single-argument default form is selected. Two-argument parameter
forms, including explicit `method=linework`, `method=structure` and
`keepcollapsed`, other input families, non-XY repair and native mixed-family
export are missing capabilities: SDK `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, translated by
selection/native admission to `MissingCapability`. Valid PostGIS inputs are
never reported as malformed geometry merely because they need repair.
Reference-invalid parameter expressions retain their captured SQLSTATE as
semantic errors; they are separate from valid-but-unadmitted forms. Malformed
SDK descriptors use `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; actual device allocation/count
limits use `CUGEO_GEOMETRY_CUDA_CAPACITY`; CUDA failures retain their device-error class.

The SDK admits a call from the input's per-row facts before it reads any
row, whatever the input's layout (region, Point or WKB storage). A row id
outside the input is `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`, whether the row is demanded or
not. A demanded non-NULL row that is not an XY Polygon or MultiPolygon is
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED`. NULL ids, NULL rows and unselected rows are never
refused, so a call whose demanded rows are all NULL succeeds on any input.

The device repair computes GEOS's floating-point noding and never snaps. A
row whose rings GEOS nodes only after that noding fails its validation is a
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED` capability gap. A call whose demanded Polygon and
MultiPolygon rows' rings exceed 2^31 - 1 points, as read or once noded, is
`CUGEO_GEOMETRY_CUDA_CAPACITY`. A refusal names an output row of the call: the lowest one
admission refuses or, past admission, the lowest one the first refusing pass
refuses. Where GEOS throws, which PostGIS returns as NULL, the row is NULL.

The selected consumers are direct WKB/EWKB publication and nested
`ST_Intersects(ST_MakeValid(a), b)`. The nested call reads every result
component, collapsed and nested ones included, through
`CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND`
([intersects-operand.md](intersects-operand.md)), which turns each row into
one region row with PostGIS's ST_Intersects answers. Every other consumer
reads the result as any CUGEO_GEOMETRY_CUDA_WKB operand, under its own row admission:
a row family it does not execute, such as a GeometryCollection, is
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED`. Lower-dimensional overlay output and
native mixed-family encoding have separate contracts and capabilities.
