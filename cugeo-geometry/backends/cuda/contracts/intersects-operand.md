# Intersects operand

`derive_intersects_operand` (`src/providers/geometry_intersects_operand.hpp`)
turns each row of a geometry into a region row that `CUGEO_GEOMETRY_CUDA_INTERSECTS`, and
no other operation, reads as the reference reads the input row: PostGIS
3.6.4 `ST_Intersects` with GEOS 3.14.1. `cugeo_geometry_cuda_geometry_derive_device`
reaches it as `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND`
(`cuda_interop/geometry_operations.h`), which owns request validation,
identity and SRID checks and the producer wait. Its consumer is
`ST_Intersects` of an `ST_MakeValid` repair ([makevalid.md](makevalid.md)) or
of any other operand of `CUGEO_GEOMETRY_CUDA_WKB` storage. Under
`CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS` ([Stored rows](#stored-rows)) any
operation reads its output, and its consumers are the other topology
predicates of such an operand.

## Rows

Output row `r` is the operand of input row `r`. The input has any layout;
rows of `CUGEO_GEOMETRY_CUDA_WKB` storage may be GeometryCollections at any nesting depth.
A row whose selected byte is zero is NULL and is not read, so it is never
refused.

| Selected input row | Output row |
| --- | --- |
| NULL | NULL |
| Point, LineString, Polygon or MultiPolygon | the row as stored |
| MultiPoint with one nonempty Point | that Point, in its byte order |
| Any other MultiPoint, MultiLineString or GeometryCollection | the row's image |

A row's image is a little-endian MultiPolygon whose members are, in record
order, each nonempty Polygon component as stored, each nonempty LineString
component v0..vn-1 as the ring v0..vn-1,vn-1..v0, and each nonempty Point
component p as the ring p,p,p,p, each in its component's byte order. These
zero-area rings are boundary and enclose nothing under the region rule
([validity.md](validity.md)), so a row's image intersects exactly what its
point set intersects. An image with no member is MULTIPOLYGON EMPTY.
Dimensions and coordinate bits are kept.

The owned operand retains each selected row's original geometry-family code.
Intersects reads an imaged row by the region rule even against a Point that
was not imaged. A raw Polygon or MultiPolygon retains the Point winding
rule; a collapsed raw Polygon is not a retained Point. Gathered, selected
and prepared views preserve this distinction with their row maps.

## Points

PostGIS locates the Points of a Point or MultiPoint row against a Polygon or
MultiPolygon row by its point-in-polygon test, the ring rule of the
Point/Region predicates ([validity.md](validity.md)). Against a row of any
other family it hands the pair to GEOS, which answers by the region rule, as
it does for every Point inside a MultiLineString or GeometryCollection row.
The output keeps each row's input family where its image changed it, and
`CUGEO_GEOMETRY_CUDA_INTERSECTS` chooses the rule per pair from the two rows' input
families:

| One row | Other row | Rule |
| --- | --- | --- |
| Point or MultiPoint | Polygon or MultiPolygon | ring rule, for each Point of the first row |
| any | any other family | region rule |

A row that is not an Intersects operand has the family it stores. The rule
holds in every location path: the paired, selected, cursor and literal region
pairs, the Point/Region pairing, classification and scalar paths, and
their prepared indexes: a coverage grid certifies no cell of an imaged row,
and an imaged row is located whole, never through an edge directory. The two
rules agree on valid Polygon and MultiPolygon rows. An unselected MultiPoint
row is never refused.

## Stored rows

With `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS` every selected row is a Point,
LineString, Polygon or MultiPolygon, copied as stored, so every operation
reads the output as it reads the input. It is the region-layout operand of a
`CUGEO_GEOMETRY_CUDA_WKB` geometry for a consumer other than `CUGEO_GEOMETRY_CUDA_INTERSECTS`. A
selected row of another family, EMPTY included, fails the call with
`CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, a missing capability, naming the lowest such row.

## Output

The output is an owned region-layout geometry with the caller's identity and
SRID, refusing a `CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID` identity with
`CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR`. Its family and axes masks are the union over its rows;
a NULL row counts as nothing. It refers to no input storage. An operation
other than `CUGEO_GEOMETRY_CUDA_INTERSECTS`, a gather included, reads its rows as stored,
without their input families. `cugeo_geometry_cuda_geometry_relabel_device` copies the
input families with the rows, so a relabeled operand keeps its answers.

## Failures

- A pending input (an uninspected stream-ordered output): `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`.
- Under `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS`, a selected row that is not a
  Point, LineString, Polygon or MultiPolygon: `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, naming the
  lowest such row.
- An image ring of more than UINT32_MAX vertices, or a row of more than
  UINT32_MAX members: `CUGEO_GEOMETRY_CUDA_CAPACITY`, naming the lowest such row.
- Device memory exhaustion: `CUGEO_GEOMETRY_CUDA_CAPACITY`; a CUDA failure:
  `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`.

A failed call publishes nothing.

## Execution

One plan pass sizes each output row and records the lowest selected row of
each refusal and the lowest row it images. One host read returns the scanned
payload size with those rows. A `CUGEO_GEOMETRY_CUDA_WKB` input with no row to image goes
straight to the region-layout normalization, with the selection and every
row kept. Otherwise one write pass copies or images each row into new WKB
storage and writes each row's input family, one byte per row that the output
owns; the storage is validated and normalized to the region layout.
