<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoPackage sources

`src/geopackage_plan.cpp` owns host catalog, rowid B-tree and overflow
planning. `src/geopackage_decode.cu` stages selected pages with KvikIO and
decodes feature records and attributes on the GPU. `src/geopackage_source.cpp`
implements the public source lifecycle using the existing context, column
publication and SDK geometry owners.

An exact nonempty feature-layer name is required. The source holds its file
descriptor and records identity, size, mtime and ctime. The caller keeps the
file quiescent. WAL, shared-memory and journal sidecars and detected file
changes refuse; this is change detection, without snapshot isolation or
concurrent-writer support.

The admitted file is UTF-8 SQLite with an ordinary rowid feature table and
an INTEGER PRIMARY KEY alias. Row occurrences follow increasing signed
rowid, including gaps. Dense ranges address those occurrences, independently
of rowid values. A null range selects all; zero count selects none. Projection
uses unique exact field names. Integer storage widens to Int64, real storage
to Float64, text to UTF-8 Text and blob to Binary. Real-declared fields accept
integer storage converted to Float64. Other storage/declaration mismatches
refuse. NULL and empty scalar values remain distinct. SQL text excludes U+0000.

XY Point, LineString, Polygon and their multi families preserve exact copied
coordinates, member/ring order, holes and NULL/EMPTY. Legacy EMPTY geometries
may carry an all-NaN envelope. Geometry is demanded
separately from attributes. Ordinary-only projections do not validate geometry
payloads, including unsupported collections, SQL/MM curves and extended GPB. Missing trailing serial fields
refuse; no schema-evolution default synthesis runs. Unsupported layer geometry
metadata remains identifiable, with ordinary attributes available.

The local SRS ID validates each GeoPackage header. It never labels output
geometry as an EPSG code. The SRS catalog's EPSG organization/code identifies
the output SRID; undefined SRS IDs 0 and -1 become SRID 0. The definition is
retained verbatim. Defined CRS without an admitted EPSG authority refuses
demanded geometry rather than relabeling it. Reprojection does not run.

Device allocations use the context's input resource and execution stream.
KvikIO worker reads start after stream-ordered allocations are visible, and
all read futures retire before staging buffers are released. Host upload
sources remain live until stream completion, including on failure. Decoder
feedback downloads only size/status summaries. Returned ordinary columns and
SDK geometry own their storage independently of the source and are complete
at publication. Geometry identity must match the resolved catalog SRID.

`cugeo_geometry_cudf_geopackage_source_read` accepts `CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED` with a
`cugeo_geometry_cudf_decode_rejections` output. A safely isolated malformed geometry BLOB,
GPB header, inner WKB or EMPTY-flag inconsistency retains its signed rowid and
complete attributes. Its internal NULL geometry placeholder carries
`CUGEO_GEOMETRY_CUDF_IO_ERROR`, distinct from genuine NULL and typed EMPTY. The shared demand
owner absorbs that error on excluded rows and raises it on demanded values.
Zero options retain strict `CUGEO_GEOMETRY_CUDF_IO_ERROR` decoding.

Malformed SQLite records, catalog, pages, B-tree or overflow chains, invalid
schema or CRS and file/sidecar changes remain immediate source failures with
their existing codes. Valid unsupported records, axes, extended GPB or demanded
geometry remain `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, including when another row has an
admitted malformed BLOB, in either row order.
Context row and materialization extents are `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`; actual
allocator exhaustion uses the existing resource statuses. Public wrappers
clear output handles on failure and publish geometry information and rejection
ownership only after table, geometry and source-change validation succeeds.

`tests/geopackage/oracle.py` generates files and expectations through GDAL.
The normal native and Python/CLI suites compare complete typed rows, exact
copied WKB except EMPTY NaN encodings, geometry consumers, ranges, source
release, file-change guards and capability/invalid controls. Sanitizer entries
exercise the same public source and caller-owned resource path.
