<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuGeo integration with Velox cuDF

`cugeo-geometry-velox` runs cuGeo's spatial operations inside native Velox plans whose
relational work runs on Velox's cuDF backend. Velox schedules the query and
owns ordinary relational operators; cuGeo's Rust core binds and selects each
spatial fragment; `cugeo-geometry-cuda` computes it. This page describes how those
pieces divide the work. The adapter's supported scope is in its
[README](../../backends/velox/README.md), and its layers, rules and
checks are in its [AGENTS.md](../../backends/velox/AGENTS.md).

## Ownership and execution boundary

```mermaid
flowchart TD
    N[Native Velox plan or embedding frontend] --> B[cuGeo spatial fragment binding]
    B --> R[Rust canonical validation and Select]
    R --> P[Admitted fragment recipe]
    P --> A[cugeo-geometry-velox operators]
    V[Velox task and pipeline scheduling] --> A
    V --> C[Velox-cuDF scans and ordinary operators]
    C --> D[cuDF device batches]
    D --> A
    A --> S[cugeo-geometry-cuda geometry and spatial results]
    S --> A
    A --> D
    D --> C
```

| Owner | Responsibility |
| --- | --- |
| Embedding frontend | Recognizes its spatial function and type vocabulary and declares the function identities and evaluation demand a rewrite may replace |
| cugeo-geometry-plan | Spatial meaning, types, NULL and empty behavior, evaluation domains, row lineage, CRS and error requirements |
| cugeo-geometry-execution | Select: proves a fragment's eligibility and chooses the provider capability and result form; `cugeo-geometry-execution-c` exposes fragment compilation in C |
| Velox | Query and task lifecycle, pipelines, splits, exchanges, cancellation |
| Velox-cuDF | GPU tables and the ordinary filters, projections, joins, aggregates and sorts it supports; the device memory resource |
| cugeo-geometry-cudf-interop | SDK sessions over the engine's resource, WKB column decode and export, pair gathers |
| cugeo-geometry-velox | Spatial plan nodes and their registration, operation drivers, Velox value adaptation, the binding of Velox-cuDF's output resource, Velox errors |
| cugeo-geometry-cuda | Geometry import and preparation, spatial indexes, exact predicates, measures and constructors, spatial result generation |

The adapter is a sibling of `cugeo-geometry-cudf`. It depends on none of its table
handles, stage runtime, source readers or descriptor ABI; the cuDF-to-SDK
plumbing both use lives in [cudf-interop](../../backends/cudf-interop/AGENTS.md).
A Velox plan is never lowered into `cugeo-geometry-cudf` and returned as one opaque
operator: only the spatial fragment and the relational facts that prove its
evaluation domain and output contract are bound.

## Planning and admission

The adapter links the C fragment bridge
[`cugeo-geometry-execution-c`](../../crates/execution-c/README.md), whose
headers are `cugeo/geometry/fragment.h` and `cugeo/geometry/function.h`. A
fragment declares typed fields, geometry facts, the operation, the semantic
profile, the evaluation domain and the requested result form; Select in
`crates/execution` decides capability and limits, including predicate,
join kind and operand families, and returns the recipe the adapter executes. The
adapter refuses only a shape it cannot express in the fragment ABI. SQL text,
query numbers, aliases, fixture names and file paths select nothing.

Spatial work follows the semantic profile the node names: PostGIS planar XY
by default, or the Presto profile, which admits Area, NPoints and Centroid
of a Point or Polygon column, Distance of two such columns, and Within,
Contains and Intersects joins of a Point and a Polygon column; NPoints counts no ring's closing point and is
published as `BIGINT`, and Centroid is NULL for an EMPTY row. Velox's Presto or Spark functions do not inherit PostGIS
compatibility, and the surrounding Velox
operators keep their engine's semantics: a Velox AVG is not PostgreSQL Float8
AVG. `insertSpatialFragments` (`registration/rewrite.h`) replaces a Velox
expression with a spatial node only for function identities and evaluation
demand the frontend declares (`OrdinaryDemand`); a rewrite that would change
demand, such as one inside a lazy `IF` or `CASE` branch, refuses.

Geometry facts belong to a column or expression: encoding, family, axes, CRS,
nullability, validity assurance and version. Row domain, selection,
multiplicity, ordering, residency and ownership belong to the relation.

Two operator shapes carry spatial work:

| Work | Operator | Output |
| --- | --- | --- |
| Area, Centroid, Distance, XMin, NPoints, scalar-radius DWithin | `CuGeoSpatialFunction`, row by row, with Boolean guards that skip undemanded rows | A nullable cuDF column |
| Inner Point/Polygon `Intersects`, `Within` and `Contains` join | `CuGeoSpatialJoin` build and probe | Device pair pages, then device gathers of the carried columns of both sides |

Refusals carry their class (unsupported meaning, missing capability or
resource limit) as a code from the layer that refuses: a
`CUGEO_GEOMETRY_FRAGMENT_*` status from the fragment compiler, a `CUGEO_GEOMETRY_CUDA_*`
status from the SDK, and a Velox error code from the adapter
(`include/cugeo/geometry/velox/errors/errors.h`). Evaluation errors that match a
PostGIS error, such as invalid WKB, a negative radius, a geometry SRID that
contradicts a nonzero declared SRID (SQLSTATE 22023) or operands of two SRIDs
(XX000), carry their own codes and are not refusals. A contradictory
normalized import under SRID 0 is `CUGEO_GEOMETRY_CUDF_DATA_CONTRACT`, with no PostGIS
SQLSTATE. Final typed row evidence of an encoded SRID an undeclared uniform
SRID-0 decode cannot retain selects `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` (0A000), a missing
capability. Explicit label overrides do not select that context. Callers
decide on the code, never on message text. Spatial execution never falls back to Velox or GEOS.

## Geometry and row transport

Geometry enters as declared Point and Polygon WKB in cuDF columns, from cuDF
tables or from `projectedParquetSource` (`registration/source.h`), which reads
projected columns through Velox-cuDF's Hive connector and attaches GeoParquet
metadata. cudf-interop binds the column's offsets, bytes and validity to the
SDK's device WKB decoder. The adapter does not use the SDK's GeoArrow import
or export.

Geometry crosses ordinary Velox operators as an encoded column. Upstream
operators may build new vectors and tables, so no sidecar is attached to a
cuDF vector in the expectation that it survives them, and no process-local SDK
handle crosses an exchange.

Pair IDs identify occurrences in the input row domains, independently of user
keys: repeated keys and duplicate locations stay separate rows, and nullable
keys stay nullable after a match. The join prepares one polygon index per
query, pages matching pairs, and retries a page that does not fit the SDK's
device budget at half the rows.

## Runtime resources and scheduling

cuDF allocations and the SDK's allocator draw from one device pool:
`registerCudf` installs Velox-cuDF's resources, and `registerCuGeo` binds the
output resource and its CUDA memory pool for every SDK session. The adapter
keeps no per-query device accounting; work fails only when the pool cannot
allocate. Managed memory resources are refused at session creation as a
missing capability.

`registerCuGeo` also registers an operator adapter (`CuGeoDeviceDelivery`)
with Velox-cuDF's `OperatorAdapterRegistry`, which marks the cuGeo operators
as accepting GPU input and producing GPU output, so they stay in Velox-cuDF's
GPU pipelines. A spatial join runs with one driver, because the SDK
context serializes calls and the build owns one resident table; spatial
function pipelines run up to four drivers.

## Module boundaries

`backends/velox/adapter-layers.toml` assigns every handwritten source to
a layer (contracts, errors, interop, runtime, operation drivers, registration,
examples and tests), fixes which layers each may import and sets the line
budgets; `tools/adapter_layers.py --root backends/velox` enforces it.
The contracts layer includes no Velox, cuDF, RMM or CUDA headers, and no layer
includes `cugeo-geometry-cudf` headers, private SDK headers or GEOS. Operation drivers
never import another operation.

## Build closure

`backends/velox/patches/manifest.json` pins the Velox commit and the
patch series with their hashes, and `tools/prepare-velox.py` applies them. The
CMake configure builds Velox with `VELOX_ENABLE_CUDF` on against an installed
cuDF prefix, never a fetched RAPIDS closure; it requires cuDF 26.08 or later
within the 26 series and a matching RMM series. Build steps and focused checks
are in [DEVELOPMENT.md](../../backends/velox/DEVELOPMENT.md).
