<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-metadata

This host component interprets GeoParquet footer JSON and GeoArrow extension
metadata into declared column facts. It has no CUDA, cuDF, Velox or cugeo-geometry-cudf dependency. Adapters own footer
acquisition, physical type checks and semantic admission. Metadata does not
prove valid WKB or topology.

`parseGeoParquet` retains encoding, family declarations, axes, CRS presence and
JSON, edge interpretation and optional covering paths. Unknown geometry types
leave the family mask undeclared. Unusable covering shapes disable the hint;
invalid JSON is rejected. Input bytes, nesting and column count are bounded.
`datasetDeclaration` returns the canonical JSON of a `geo` value without each
column's `bbox`, which describes only its own file; the files of one dataset
must have equal declarations. `pandasDatasetDeclaration` does the same for the
`pandas` schema metadata pyarrow writes, without the `start`, `stop` and `step`
of each RangeIndex descriptor, and rejects invalid JSON and malformed range
descriptors. `parseGeoArrowMetadata` states a GeoArrow field's `crs`, `crs_type`
and `edges` in the same terms, with `edges_declared` distinguishing an explicit
edge member from its planar default: an omitted or null CRS is unknown, an object
keeps its PROJJSON text and any other value its JSON text. `epsgCode` names
the EPSG code of a PROJJSON root `id` or an `EPSG:<code>` string, and
`postgisSrid` the declared stored SRID. An EPSG or ESRI root `id` in a CRS
object resolves through the pinned `spatial_ref_sys` catalog, independently of
GeoArrow's `crs_type`; an absent pair or any other object stays opaque.
Authority names are ASCII case-insensitive and codes are positive int32 JSON
integers or digit strings. Explicit GeoArrow `crs_type` `srid` string labels
name a stored SRID when the string contains only digits and its value is a
positive int32; leading zeros are accepted. Raw JSON, other strings, omitted CRS
and null CRS retain their format-specific meaning. The catalog aggregate and
bounded data fragments are generated
by `tools/srid_catalog_fixture.py render-native` from the single captured catalog;
`check` rejects missing, stale or extra output. This is metadata
interpretation, not a full
GeoParquet specification validator.

Run the independent host checks with CMake 3.28 or later:

```bash
cmake -S common/metadata -B build/dev/metadata \
  -DCUGEO_GEOMETRY_METADATA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/dev/metadata
ctest --test-dir build/dev/metadata --output-on-failure
```
