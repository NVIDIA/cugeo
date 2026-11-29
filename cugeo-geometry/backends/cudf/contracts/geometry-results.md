<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Geometry output

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Geometry results (every stage program's RESULT)

A relation result may hold Geometry columns: a decoded column, a derived
geometry (ST_Centroid, ST_Envelope, ST_Buffer, an overlay) or a geometry
constant. Code: `src/stage_plan/stage_geometry_output.cpp` over cugeo-geometry-cuda's
`cugeo_geometry_cuda_geometry_export_arrow_device` (WKB, optional EWKB flag, or native
GeoArrow of a declared type; Int64 offsets); publication in
`src/native_result_state.cpp`, `src/result_geoarrow.cpp`,
`src/result_export.cpp` and `src/native_arrow_export.cpp`.

- The result field's layout selects the encoding, and Rust selects the
  layout from the plan's facts, never from the rows (`result_geometry_layout`
  in `planning/physical/contract.rs`; the query's `geometry_encoding`
  option, `auto` by default). `GEOMETRY_SIDECAR` is PostGIS EWKB, the bytes
  `geometry_send` gives: little-endian, Z/M by the EWKB flags.
  `GEOMETRY_WKB` is ISO WKB, Z/M by the ISO type codes. `GEOMETRY_GEOARROW`
  is native GeoArrow of the one type the field's `geometry_type` names (an
  ISO WKB type code), or of the type the rows give when it is 0. ISO WKB
  and GeoArrow carry no per-row SRID, so Rust gives them only to a field
  whose CRS is Absent, Uniform without a value or a Uniform PostGIS SRID
  (`result_geometry_srid` in `planning/physical/contract.rs`), and the
  program field carries that SRID (`cugeo_geometry_cudf_program_field.srid`, 0 for
  none), or to a field whose CRS is Unknown (one-argument
  `ST_GeomFromWKB`, whose records decide it): its `srid_source` is
  `CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS` and the result publishes the one SRID its
  non-NULL rows carry, 0 when it has none, whatever the chunking
  (`stage::SridAgreement` in `src/stage_plan/stage_carried_geometry.hpp`).
  Geometry held per value (a typed `Unknown` input with per-value SRID
  storage, or a selection or merge of an `Unknown` input's rows of
  different labels,
  [geometry inputs](geometry-inputs.md#native-typed-geometry-inputs))
  publishes the one SRID its published non-NULL rows carry, read from
  their labels (`stage::geometry_labels`, which join admission shares).
  When those rows carry different labels, ISO WKB and native GeoArrow
  publication is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`: request EWKB to retain each row's
  label.
  A result stream agrees it per published frame before building that
  frame's batches, one proof per frame and field that its batches reuse
  without reading labels again: its schema, and every batch, name the SRID of the first
  frame with a non-NULL row of the field, or 0 when the stream ends without
  one, and a later frame whose non-NULL rows carry another SRID is
  `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. The batches of earlier frames, whose rows of the
  field are all NULL, wait in the stream and are handed over in order once
  the SRID is agreed, labelled with it; they count against the device
  memory the caller's held batches do, and when the next batch no longer
  fits beside them the stream ends with `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`. A close
  releases them.
  `auto` keeps each row's type: it takes GeoArrow when the facts prove one family ({Point}, {LineString},
  {Polygon}, {MultiPoint}, {MultiLineString}, {MultiPolygon}) at one axes
  set, `GEOMETRY_GEOARROW_OR_WKB` of the Multi type when they prove
  {LineString, MultiLineString} or {Polygon, MultiPolygon}, ISO WKB for any
  other such field and EWKB for the rest. A `GEOMETRY_GEOARROW_OR_WKB`
  field publishes GeoArrow of its type only when the family mask CugeoGeometryCuda
  records for the geometry of the published rows (gathered first when the
  frame is filtered or reordered, as either export does) proves no row is
  of the single family, and ISO WKB otherwise. The mask is conservative:
  NULL rows can set the single family (a Multi result with NULL rows, an
  all-NULL result or a LEFT JOIN's null-extended rows publish ISO WKB), and
  a constant is decided on its source geometry's mask. The decision adds no
  device wait. An explicit `geoarrow` refuses closed family sets spanning
  incompatible type groups, a Uniform CRS other than a PostGIS
  SRID (`ResultEncoding`, a missing capability), and a per-value CRS
  (`PerValueCrs`, unsupported meaning) before lowering. Open families or
  ambiguous axes use runtime type observation; incompatible observed rows
  remain a capability refusal. Admission
  refuses both WKB and GeoArrow layouts on any boundary but a RESULT's. In
  every encoding NULL gives NULL and an EMPTY row keeps its family (POINT
  EMPTY with NaN ordinates). WKB columns are stored as Binary is, with Int64
  offsets plus bytes, so they may exceed 2 GiB. The query CLI asks for EWKB
  and writes it as PostgreSQL's geometry text (upper-case hex).
- A GeoArrow column is exported per row through cugeo-geometry-cuda after the row
  mapping: dense rows directly, other rows after a positional gather, a
  constant as its one row exported once and its offsets and ordinates
  repeated per result row. Of a declared type, zero
  rows and a NULL constant are NULL rows the result allocates. Explicit
  GeoArrow promotes a LineString row of a declared MultiLineString and a Polygon row
  of a declared MultiPolygon to one part and refuses a row of any other type (`CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, which
  the stage reports as `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`). A field of type 0 (the facts
  leave the type open) takes the type of its non-NULL rows, so its schema
  can differ between inputs. Rows that are all NULL give Polygon XY. Zero
  rows take the type of the rows the read decoded that are not NULL,
  whichever rows a filter then kept: the CUDA SDK's present-row masks
  (`cugeo_geometry_cuda_geometry_info`), which a gather of no row keeps from its sources,
  so a streamed read unites them across its chunks and agrees with a whole
  read for every chunking. `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` when they mix families or
  dimensions, Polygon XY when there is no such row, whatever layout the
  rows decoded to. A computed column of zero rows, such as `ST_Envelope`
  of none, has no present row and gives Polygon XY. A scan filter pushed
  into the read changes which rows it decodes, and so which rows decide. A
  NULL constant of type 0 has no geometry and is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. libcudf
  holds the column as a childless STRUCT placeholder; the result keeps the GeoArrow buffers.
- The Arrow device export publishes EWKB as `large_binary` with field
  metadata `spatial-cudf.geometry-encoding=ewkb`, ISO WKB as the
  `geoarrow.wkb` extension type over `large_binary`, and GeoArrow as its
  native extension type (`geoarrow.point` through `geoarrow.multipolygon`):
  a struct of non-nullable binary64 x, y[, z][, m] nested in
  non-nullable large lists. The extension metadata of `geoarrow.wkb` and
  the native types is `{"crs":"<srid>","crs_type":"srid"}` for a field with
  an SRID, GeoArrow's opaque identifier into the producer's
  `spatial_ref_sys`, and `{}` otherwise (`src/arrow_schema_metadata.cpp`).
  An EWKB field of unknown CRS publishes, whole and in every stream batch,
  the SRID of a uniformly labelled geometry with a non-NULL row
  (`stage::published_row_srid`, the stream's `SridAgreement`); per-value
  rows keep their own labels and publish SRID 0. With SRID 0 the field also
  carries `geoarrow.wkb` with `{"crs":null}`; with a published SRID it
  carries only the encoding metadata, and each record keeps its SRID.
  `cugeo_geometry_cudf_result_export_arrow_schema` publishes the same formats, nullability and field metadata using host schema storage
  only. Reading the schema creates no device array, device buffers,
  export-memory reservation or stream work (`src/native_arrow_export.cpp`).
  `cugeo_geometry_cudf_result_to_host` packs a GeoArrow column's offsets, outermost level
  first, into `text_offsets` and its ordinate arrays into `values` (api.h).
- Registered planar XY native GeoArrow sources with an unknown CRS or a
  fixed PostGIS SRID are canonical Geometry fields. A direct projection
  retains the source family, axes and CRS through ordinary result facts;
  a fixed SRID reaches GeoArrow extension metadata without a coordinate
  change. An unspecified external CRS remains unspecified in metadata;
  SQL carries the decoder's SRID 0, permitting native publication and reuse.
  One-argument `ST_GeomFromWKB` over Geometry is an identity preserving all
  geometry facts and its row domain. Physical WKB is Binary. Unary decode
  keeps each record's EWKB SRID (`CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID`) regardless of source
  metadata. A literal requested SRID overrides encoded labels, including
  explicit zero, and its normalized CRS reaches result metadata without
  changing coordinates.
- The rows are aligned with the result's rows (a positional gather of the
  geometry rows the frame reads); a constant is written once and repeated.
- Coordinates are the engine's: an overlay's rings may start at another
  vertex and its parts come in another order than GEOS's (see [Per-row
  overlays](expressions.md#per-row-overlays-every-implementations-expression-evaluator)). A scalar result of Geometry type is not executable.
- A geometry read from WKB or EWKB (a binary column, CSV hex text, or
  `geoarrow.wkb`) keeps every EMPTY member of a MultiPoint,
  MultiLineString or MultiPolygon in member order, as PostGIS does, and
  each encoding writes it as PostGIS does: EWKB, like `ST_AsEWKB` and the
  geometry's text output, writes every member; ISO WKB, like
  `ST_AsBinary`, writes every member except those of a Multi or
  GeometryCollection, root or nested, with no nonempty leaf, which it
  writes with a count of 0; native GeoArrow writes an EMPTY MultiPoint
  member as NaN ordinates and any other as an empty list. A query that publishes
  `MULTIPOLYGON(EMPTY, ((0 0, 1 0, 1 1, 0 0)))` read from WKB returns it
  with its EMPTY member. A native GeoArrow column keeps them too: the
  SDK's GeoArrow import keeps every EMPTY member in member order (an
  EMPTY MultiPoint member is NaN ordinates; one with NaN X and Y and
  another ordinate that is not NaN is refused as ambiguous, where PostGIS
  reads an EMPTY member), and an
  imported Arrow table's column reaches its query through that import's
  ISO WKB and the WKB decoder. The SDK's WKT reader also keeps every EMPTY
  member, as PostGIS's `ST_GeomFromText` does, so a CSV WKT column
  publishes it; the GeoJSON reader keeps an empty member (`[]`) as
  `ST_GeomFromGeoJSON` does, which keeps none when every member is empty.
  The FlatGeobuf decoder omits the EMPTY members of a MultiLineString or
  MultiPolygon, and differs from PostGIS here.
- A provider geometry can hold an EMPTY member of a MultiPoint,
  MultiLineString or MultiPolygon, a part with no ring: one uploaded
  through `cugeo_geometry_cuda_geometry_upload`, decoded by
  `cugeo_geometry_cudf_context_decode_wkb_device` or imported by
  `cugeo_geometry_cudf_context_import_geoarrow_device`, including the handle a prepared
  geometry or the GeoParquet writer takes. The stage admits the handle and
  writes the member as PostGIS does: in EWKB, and in WKB for a nonempty
  row, as a Point of NaN ordinates, a LineString of no point or a Polygon
  of no ring, while WKB writes an EMPTY Multi row with no member
  (`cuda_interop/geometry_export.h` of the SDK).
- A WKB column is decoded as planar XY (every predicate and measure reads
  XY only). When its rows reach a result geometry that PostGIS returns with
  their Z and M (the column itself, an overlay or another geometry call of
  it other than ST_Buffer, ST_Centroid and ST_Envelope, which PostGIS
  evaluates in XY) or the bytes of ST_AsBinary or ST_AsEWKB, or when they
  are members of an ST_Collect only ST_Envelope reads (PostGIS refuses to
  collect members of different dimensions), a record with Z or M refuses
  the query
  (`NotExecutable`, "would keep the Z or M ordinates") instead of
  publishing it flattened. Select marks those columns
  (`InputRequirement::axes_kept`, `select/requirements.rs`); the decode
  checks them (`native_grouped_request/projected_load.rs`).
