<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-velox

**cugeo-geometry-velox runs cuGeo's GPU spatial operations inside native Velox-cuDF plans.**
A Velox application adds spatial joins and spatial functions to a plan; Velox
and its cuDF extension keep the tables, scheduling, grouping, sorting and key
joins, and the data stays on the GPU between spatial and relational operators.

## What can I do with it?

Ask **"how many points lie inside each region?"** over device-resident inputs.
The plan places a `CuGeoSpatialJoin` node between ordinary Velox-cuDF operators:

```text
Points + regions (cuDF tables on the GPU)
      │
      ▼
CuGeoSpatialJoin: Within, carried columns gathered on the GPU
      │ matching point/region rows
      ▼
Velox-cuDF GROUP BY → COUNT → ORDER BY
```

The join decodes WKB on the GPU, prepares one polygon index per query, pages
matching pairs and gathers the carried columns of both sides on the device. A
page that does not fit the SDK's device budget is retried at half the rows.
`examples/cudf_join.cpp` checks the full output rows and the counts against an
independent oracle, including a boundary point, NULL geometry and several batch
and page sizes.

The same adapter provides:

- **Spatial functions.** `CuGeoSpatialFunction` evaluates Area, Centroid,
  Distance, XMin, NPoints and DWithin row by row, with Boolean guards that skip
  rows the query does not demand.
- **Plan insertion.** `insertSpatialFragments` replaces Velox expressions with
  spatial nodes when the frontend declares the function identities and their
  evaluation demand (`registration/rewrite.h`).
- **Parquet sources.** `projectedParquetSource` reads projected columns through
  Velox-cuDF's Hive connector and attaches GeoParquet metadata
  (`registration/source.h`).

## What is supported today?

| Area | Scope |
| --- | --- |
| Spatial join | Inner Point/Polygon `ST_Intersects` in either argument order, `ST_Within(point, polygon)` and `ST_Contains(polygon, point)`, with the Point input on either side; one driver and one resident build per join |
| Spatial functions | Area, Centroid, Distance, XMin, NPoints, scalar-radius DWithin; up to four drivers |
| Semantics | The node's semantic profile: PostGIS planar XY by default, where a boundary point intersects a polygon but is not within it, and NULL and EMPTY follow PostGIS; under the Presto profile, Area, NPoints and Centroid of a Point or Polygon column, Distance of two such columns, each also under a guard that keeps the SQL CASE meaning (Area, NPoints and Centroid), and the `ST_Within(point, polygon)`, `ST_Contains(polygon, point)` and `ST_Intersects` of a Point and a Polygon joins only, decoding WKB as Velox does (Z and M dropped, an EWKB SRID ignored) in functions and on both join inputs; as the recipe's variant says, NPoints counts no ring's closing point and Centroid is NULL for an EMPTY row; NPoints is published as `BIGINT` |
| Inputs | Declared Point/Polygon WKB and primitive carried columns in cuDF tables or projected Parquet |
| Memory | Velox-cuDF's device resource for cuDF and the SDK (`registerCuGeo`) |
| Relational work | Velox and Velox-cuDF operators |

Refusals name their class: unsupported meaning, missing capability or resource
limit. The [capability checkpoint](../../docs/implementation/velox-cudf-capability-checkpoint-2026-10-05.md)
records the tested scope, performance controls and known gaps; the
[integration design](../../docs/implementation/velox-cudf-integration-design.md)
describes how the pieces divide the work.

## How the pieces fit

- **Velox and Velox-cuDF** supply device batches, schedule the spatial
  operators and run the surrounding relational operators.
- **cuGeo's Rust core** binds each spatial fragment to its canonical meaning,
  selects how it runs and returns the recipe the adapter executes
  ([crates/execution-c](../../crates/execution-c)).
- **cugeo-geometry-cudf-interop** opens SDK sessions over Velox-cuDF's device resource,
  hands cuDF WKB columns to the SDK and gathers the carried columns of each
  pair page ([backends/cudf-interop](../cudf-interop)).
- **The cugeo-geometry-cuda SDK** decodes geometry, builds the polygon index and
  computes pairs and function values on the GPU.

## Resource lifetime

Register Velox-cuDF before `registerCuGeo()`. When the embedding finishes,
retire its tasks and output batches, call `cugeo::geometry::velox::unbindEngineResource()`,
then call `cudf_velox::unregisterCudf()`. Start this cleanup responsibility as
soon as `registerCudf()` returns, since `registerCuGeo()` can throw.

Unbinding releases cuGeo's global resource copy. New resource lookups and
sessions require rebinding; resources already returned, SDK sessions and their
children keep their owning copies until ordinary final release. Upstream
unregistration alone preserves the cuGeo binding. Velox restores the exact
prior per-device RMM resource and releases its registration-owned copies on
the installation device. Neither operation forces outstanding children or
failed leases to retire.

If query execution fails, retire its tasks before the same teardown. Report
the primary error and any cleanup failure separately, and exit nonzero. A
failed wait does not establish task retirement. Teardown can throw; a failed
device selection or registry restoration retains pending resource ownership
for explicit cleanup. Do not throw from a destructor.

## Build and check

[DEVELOPMENT.md](DEVELOPMENT.md) builds the adapter against Velox, an installed
cuDF closure and the cugeo-geometry-cuda SDK, and lists the focused checks. After a
build, run the GPU tests with:

```bash
ctest --test-dir <adapter-build> -L gpu --output-on-failure
```

The adapter builds only against the patched cuDF closure that
[`patches/manifest.json`](patches/manifest.json) pins; its libcudf provides
`cudf::apply_retention_mask`, and the configure accepts cuDF 26.08 up to 27 of
that closure. A stock libcudf is not supported.
