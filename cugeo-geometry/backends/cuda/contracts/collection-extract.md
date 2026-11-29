# CollectionExtract

Owns: the semantics of `ST_CollectionExtract(geometry, family)` and its
device publication. `cugeo_geometry_cuda_geometry_collection_extract_device`
(`cugeo/geometry/cuda/cuda_interop/geometry_operations.h`) implements it for every
geometry layout and returns `CUGEO_GEOMETRY_CUDA_WKB` storage; the capability is advertised
in [capabilities.json](capabilities.json).

## Input and result

The reference is pinned PostGIS 3.6.4 `ST_CollectionExtract(geometry, type)`
with `type` 1 (Point), 2 (LineString) or 3 (Polygon). The one-argument form,
which chooses the highest family present, is not implemented. Input rows may
have any family and any dimensions. A GeometryCollection row reaches the
operation from a WKB decode of a column that holds one (`CUGEO_GEOMETRY_CUDA_ANY`, see
`cugeo/geometry/cuda/cuda_interop/wkb.h`) or from WKB storage another producer
supplied.

Each output row comes from one input row:

- A Point, LineString or Polygon row of the requested family is returned as
  stored, EMPTY included.
- A Point, LineString or Polygon row of another family is the EMPTY row of
  the requested family, with the input's dimensions.
- A MultiPoint, MultiLineString, MultiPolygon or GeometryCollection row is
  the Multi of the requested family. Its members are the row's nonempty
  components of that family, found depth first through nested collections
  and Multis, in record order. When there is none it is the EMPTY Multi.

Extraction is not union. Components are copied: they are never merged,
dissolved, deduplicated or repaired, and overlapping polygons stay
overlapping. Coordinates, ring order, vertex order, repeated vertices and
dimensions are those of the input. The output takes the input's SRID.

Each demanded output row is one input occurrence. Reordering, gathering and
duplication preserve occurrences. A NULL input row, a NULL row id
(`CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW`) or an undemanded row gives NULL; an undemanded row
is not read.

## Comparison

Expected rows come from the pinned reference and are stored in
`tests/geometry/fixtures/collection-extract`, sealed by its manifest. Since every output coordinate
is an input coordinate, the comparison is exact: the EWKB export of each
output row equals the reference's `ST_AsEWKB(ST_CollectionExtract(g, type),
'NDR')` byte for byte, NULL and EMPTY rows included.

## Refusals

- A row id at or beyond the input's rows is `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`, whether
  or not the row is demanded, and the diagnostic names the lowest such output
  row.
- A family outside 1..3, a malformed row or selection span, or a nonzero
  reserved field is `CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`.
- A requested SRID other than the input's is `CUGEO_GEOMETRY_CUDA_CRS_MISMATCH`.
- Device row failures are reported through the stream failure word at the consumer's batch decision, including failures of a pending input.

## Device publication and ownership

The output is `CUGEO_GEOMETRY_CUDA_WKB` storage under
[MakeValid's WKB storage contract](makevalid.md#wkb-storage). A Multi output
row has a little-endian ISO root header, and its members are the input's
member records as stored, in either byte order. An atomic output row is the
input record as stored, or a little-endian ISO EMPTY record. A Point copied
from a NONEMPTY NaN-XY Point keeps that fact in the output's sparse Point
claims. A normalized input is first written as its own ISO WKB image. The output
retains that scratch through its device work. The image claims each NONEMPTY
NaN-XY Point, and writes an EMPTY MultiPoint member as an unclaimed NaN
Point, which extraction drops as EMPTY.

The call is stream ordered. It performs no host readback. The output retains
its device plan, exact totals, failure word and structural validation until
the consumer's batch decision. Storage capacity bounds the payload; the device
offsets delimit its exact extent. A stream-ordered WKB export consumes these
facts without waiting for an unmapped extraction. A mapped extraction from a
completed WKB source bounds export payload by logical row count times the larger
of 37 bytes (an EMPTY XYZM Point) and that source's largest validated record.
The export item program uses that bound, rather than the physical column's
capacity times row count. A completed Point source uses a 37-byte row bound.
A mapped extraction from pending input, or completed normalized Region input
whose host facts have no row-size bound, reads its exact logical payload size
once at export, with one stream wait before allocation.
Blocking inspection resolves the full publication in one packet.
Input buffers and row selections remain borrowed until the producer stream
reaches work enqueued after the call.
Work waits for the producer stream and runs on the context stream. The
context allocator owns and accounts for the output and scratch under
[allocation-accounting.md](allocation-accounting.md). The output retains the input through its device work and may outlive the
input's release. Repeated row ids share extracted records until a consumer
requires contiguous WKB; blocking inspection compacts them from the exact
batch totals. Device failures publish no readable rows and reach the
consumer's batch outcome. Retirement follows
[resource-retirement.md](resource-retirement.md).
