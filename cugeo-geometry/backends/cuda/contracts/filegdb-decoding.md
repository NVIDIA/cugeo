<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FileGDB geometry decoding

The FileGDB decoder reads Point, MultiPoint, linear polyline and polygon
geometry blobs from version-3 tables on the caller's CUDA stream. The host
supplies bounded geometry spans, field quantization and the declared family.
Catalogs, field location, attributes,
CRS interpretation and allocation belong to their existing owners.

Each row retains its input position. A missing field or a Null shape yields
NULL with XY dimensions and no members. A typed EMPTY retains its family and
axes. A zero-point multipart blob represents a whole EMPTY with zero members.
GDAL can export that whole EMPTY as one empty child wrapper; the provider uses
zero members. Encoded zero-length line members remain ringless parts.
Point, MultiPoint, line and polygon families use the provider's existing private
four-slot binary64 coordinate and 64-bit row/part/ring offset layout. Decoding
makes no geometry-validity assurance and never changes CRS or units.

## Coordinates and framing

Every byte read is bounded by its row span, including the final varint byte.
Unsigned varints have seven payload bits per byte. Signed coordinate deltas
have six payload bits and a sign bit in their first byte, followed by seven-bit
payloads. They are sign-magnitude, not ZigZag. Width checks precede shifts;
nonminimal encodings and values outside their integer width are rejected.
Signed accumulators are checked before each addition.

Point ordinates are unsigned: zero is the missing ordinate sentinel and a
nonzero value decodes as `(value - 1) / scale + origin`. Both missing XY
ordinates give typed EMPTY; only one missing XY ordinate is malformed.
Missing Z or M is NaN. Multipart coordinates accumulate signed deltas
from zero across the entire feature, including part boundaries. XY is interleaved; Z and M are
separate streams. Conversion divides by scale and then adds origin, with separate binary64 rounding and no fused multiply-add.
Scales must be positive finite and origins finite. XY coordinates must be
finite. Unused coordinate slots are zero.

Point counts and part lengths are unsigned 32-bit values. The last part length
is the checked difference between the point count and preceding lengths. A
nonempty line member has at least two vertices. Every ring in a nonempty polygon
blob has at least four stored vertices and equal first/last XY coordinates. No arbitrary
vertex or part limit applies.
For a multipart blob with more than one point, an otherwise exact trailing
`0x42` marks absent M. With one point it supplies that point's signed M delta
of -2, retaining M. Other insufficient M streams are malformed, even where
GDAL's tolerant reader omits the axis; they do not constitute an absence marker.
Empty rows retain the dimensions encoded by their shape type.

## Output and execution

The structural pass validates each row and counts parts, rings and vertices.
A checked CUB exclusive scan supplies disjoint output ranges; its overflow
word must be zero before emission. The write pass replays the bounded delta
chain. The caller keeps inputs immutable and all inputs, outputs and scratch
alive until the supplied stream completes. These private launchers allocate
nothing, synchronize nothing and return CUDA launch errors directly. Polygon
assembly borrows the existing Workspace for scratch and synchronous count reads.

The declared family admits Point (1), LineString (2), Polygon (3), MultiPoint (4),
MultiLineString (5) or MultiPolygon (6). Multiple encoded line parts promote
LineString to MultiLineString; a declared MultiLineString stays multi with one
part. Line vertices and members retain encoded order and multiplicity.

Polygon assembly uses each encoded ring's box diagonal in the existing segment
index. Index-width chunks bound workspace without imposing a row-size limit.
Candidates must contain the ring's box and have at least its GDAL linear area
(the unshifted binary64 sum, used only for candidate ordering). Distinct vertices
are probed in encoded order; if all are boundary, distinct edge midpoints are
probed using separately rounded `(a + b) / 2`. The first nonboundary probe
decides containment. Identical rings remain separate shells. The smallest
containing candidate determines whether a ring is a hole or an island, in
descending area order. Parts retain source shell order, holes retain source
ring order, and each ring retains all coordinates and its direction.
Polygon promotes to MultiPolygon when assembly finds multiple shells.
This process does not reject topologically invalid but structurally readable rings.

Containment refinement follows the Shapefile hole-assignment work bounds,
counted in outer-ring edges: each probe costs the candidate's edge count
and each index box the ring's traversal tests, internal node or leaf, one.
One ring's refinement, summed over every index chunk, may cost at most
`CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT`, and all rings of
one row together at most `CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT`. A row over
either bound fails the call with `CUGEO_GEOMETRY_CUDA_CAPACITY`; the outcome does not
depend on thread scheduling.
For tests only, `CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT=<decimal count>`, read
on each decode, replaces the per-ring bound; any other spelling, or a count
of 2^64 or more, fails the call with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`.

## Row failures

`RowStatus` in `src/io/filegdb_decode.h` separates malformed input from
recognized unsupported meaning. Bounds, truncation, nonminimal varints,
integer overflow, invalid types or axes, cardinality, open polygon rings and
nonfinite XY are malformed. Recognized curved, multipatch and general MultiPoint (53) shapes, and unknown
encoding flags are unsupported. Resource exhaustion belongs to the caller's allocator
and the polygon refinement work bounds;
scan extent overflow returns a CUDA argument error. Failed rows count zero
outputs and are never emitted. A status code, not diagnostic text, determines
the failure class.

The format layout is described by the
[FileGDB specification](https://github.com/rouault/dump_gdbtable/wiki/FGDB-Spec#geometry-field-type--7).
[GDAL's conversion](https://github.com/OSGeo/gdal/blob/v3.12.4/ogr/ogrsf_frmts/openfilegdb/filegdbtable.cpp)
is layout and algorithm evidence; no GDAL code runs in production.

## Ring classification arithmetic

The shared `region_region::classify_ring<Winding, Binary64Probes>` delegates its
opt-in `Binary64Probes=true` strategy to the installed
[`cugeo::geometry::cuda::device::classify_ring_binary64`](ring-classification.md). Rings
have finite XY coordinates; probes may be finite or computed infinities.
Boundary is determined by the binary64 determinant and segment dot products,
then interior by scalar eastward ray crossings. Each subtraction, product,
sum and division rounds separately. Overflow, underflow and NaN comparisons
retain those arithmetic outcomes, including for finite probes. No exact
orientation, epsilon or numeric refusal substitutes another answer.
`Winding` must be false for this parity strategy. The default strategy retains
its adaptive orientation and range-refusal behavior. Neither validates topology.

The probe sequence and area ordering follow
[GDAL polygon organization](https://github.com/OSGeo/gdal/blob/v3.12.4/ogr/ogrgeometryfactory.cpp)
and the binary64 predicates follow
[GDAL LinearRing](https://github.com/OSGeo/gdal/blob/v3.12.4/ogr/ogrlinearring.cpp).

## Public device decode

`cugeo_geometry_cuda_geometry_decode_filegdb_device` consumes device field offsets/lengths
and optional Arrow validity in requested row order. The caller supplies field
quantization and an explicit admitted-axes bound; schema HasM=false alone does
not close the observed row axes. The blocking provider waits for the producer
stream, checks every actual field span, then copies decoded geometry through
the existing geometry fill owner. Inputs remain borrowed until return.
Completed scans publish all requested row codes even when a row fails; no
geometry is published on failure. The public descriptor states exact spans,
row codes, SRID agreement, ownership and lifetime. This does not establish
validity assurance or non-XY query-operation support.

With zero flags, any failed row fails the call with `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`
or `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, according to the lowest failing row's code.
`CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED` admits bounded malformed geometry (row codes
`TRUNCATED` through `CLOSURE`) as NULL placeholders with XY dimensions and
no members. Valid rows, genuine NULL and typed EMPTY retain their positions
and values. The status still records the rejection, so callers must carry it
alongside the geometry to distinguish a malformed row from genuine NULL.
For positive row counts this mode requires a writable, disjoint device
`row_status` span of at least `rows` bytes; only the first `rows` bytes are
written. Missing or undersized output returns `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`.

Bounds failures (`CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_BOUNDS`) remain `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`;
unsupported types and encodings remain `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`. Admission selects
the lowest fatal row, so an earlier recoverable rejection cannot hide a later
unsupported row. Unknown flags, invalid descriptors and invalid quantization
for any allowed axis return `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`; allocation and count
exhaustion remain `CUGEO_GEOMETRY_CUDA_CAPACITY`. Strict mode retains per-row quantization
checks. Both modes publish no geometry handle on failure, retain the completed
scan's final statuses, and use the same blocking stream, fill/import ownership
and retirement rules. No validity assurance is inferred from admission.
