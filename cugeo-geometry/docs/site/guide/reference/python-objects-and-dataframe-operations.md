---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python objects and dataframe operations

This reference distinguishes eager dataframes, deferred plans and query results. The package's literal export list and declarations are in {repo}`cugeo.geometry <python/cugeo/geometry/__init__.py>`. Exact dataframe member signatures are in the {repo}`deferred <python/cugeo/geometry/_dataframe.py>` and {repo}`eager <python/cugeo/geometry/_eager.py>` declarations.

## Choose an object

| Purpose | Public names | Work and result |
| --- | --- | --- |
| Describe or read a file | `Table`, `table_from_file`, `scan_file`, `read_file` | A `Table` describes a source. `scan_file` returns a deferred `LazyFrame`. `read_file` immediately returns an eager `GeoDataFrame`. |
| Register in-memory inputs | `RegisteredTable`, `table_from_arrow`, `table_from_cudf` | Register a producer for queries. Ownership depends on the copy choice. |
| Work eagerly | `GeoDataFrame`, `GeoSeries`, `sjoin`, `sjoin_nearest` | Operate on eager containers. Check the supported profile for the operands and operation. |
| Build a deferred query | `LazyFrame`, `LazyGrouped`, `ColumnExpr` | Build a plan and collect it to execute. |
| Run SQL or read chunks | `sql`, `sql_chunked`, `Result`, `ChunkedResultReader` | Return a result or a reader of result chunks. |
| Manage and prepare work | `Session`, `PreparedGeometry`, `PreparedGeometryStats`, `prepare_geometry` | Manage query resources and reuse a prepared Parquet geometry column. |
| Diagnose and configure | `QueryError`, `NATIVE_STATUS`, `BuildIdentity`, `BuildComponent`, `CudaSdkIdentity`, `build_identity`, `set_device_reserve_policy` | Inspect errors or build identity and configure the device reserve policy. |

`table_from_file(path, *, format=None, options=None)` snapshots a file description without reading it. `Table.path` and `Table.format` describe the source. `Table.options` returns a fresh copy of its options. `read_file(path, *, columns=None, geometry=None, active_geometry=None, format=None, options=None, session=None)` reads immediately. Projected column names must be unique and exact. Source occurrences receive a new cuDF `RangeIndex`.

`Session.prepare_geometry(table, *, geometry)` accepts a Parquet `Table` and a geometry column name. It prepares a session object without reading the column immediately. `Session.table_from_arrow(obj, *, geometry=None, copy=False)` uploads host batches or borrows a single CUDA batch when eligible. `Session.table_from_cudf(frame, *, copy, producer_stream=None)` requires an explicit Boolean copy choice. See [passing inputs and results between Python libraries](../how-to/pass-query-inputs-and-results-between-python-libraries.html) for producer lifetime and export choices.

## Eager frames and series

`GeoDataFrame.from_arrow` constructs an eager frame. `geometry` and `active_geometry_name` identify the active geometry. `set_geometry` selects it and `set_crs` sets its CRS metadata. The frame exposes `schema`, `columns`, `index`, indexing, `take`, `dropna`, `drop_duplicates` and export methods. Geometry metadata and occurrence indexes are preserved within the checked profiles of these operations. Active-column delegates operate on the selected geometry.

`GeoSeries` provides measures such as `area`, `length`, `bounds`, `count_coordinates`, `total_bounds` and `distance`, predicates including `intersects`, `within`, `contains`, `covers`, `covered_by`, `touches`, `disjoint` and `dwithin`, and constructions such as `centroid`, `envelope` and `buffer`. It also exposes geometry state, row selection and exports. Check the declaration and supported operand, CRS, argument and result profile for the particular operation.

### Eager spatial joins

The eager method `GeoDataFrame.sjoin(df, how='inner', predicate='intersects', lsuffix='left', rsuffix='right', **kwargs)` has its own admission rules and producer requirements, including the qualified pylibcudf producer. Do not assume that its predicate support matches deferred joins or that either interface transforms coordinates automatically.

## Deferred frames and joins

`LazyFrame.set_geometry`, `select`, `filter`, `sjoin` and `groupby` retain a plan. `collect` executes it and returns a `Result`. `collect_chunked` returns a `ChunkedResultReader`. A `ColumnExpr` represents a scoped expression in that plan.

`LazyFrame.sjoin(right, *, how='inner', predicate='intersects', lsuffix='left', rsuffix='right')` joins the active geometries and retains left columns and right attributes as an unordered bag.

| Option | Accepted planning values |
| --- | --- |
| `how` | `inner`, `left` |
| `predicate` | `intersects`, `contains`, `within`, `covers`, `covered_by`, `touches` |
| Suffixes | Nonempty strings without NUL |

`right`, `full` and `dwithin` are recognized capability refusals. Unrecognized values are invalid. Admission of an option does not guarantee that every runtime geometry shape is supported. The planner tests cover both operand orientations and collisions: suffixes distinguish overlapping labels while expressions retain their input lineage. See the {repo}`join planner tests <crates/execution/tests/planning/dataframe/joins.rs>` for the checked fixtures.

## Results and destinations

`Result.columns`, `types`, `type_metadata`, `schema` and `len(result)` read metadata without copying result data. Together they identify output labels, SQL types, representation and units. `rows` copies to the host on first access. NULL becomes `None`, geometry and bytea become `bytes`, arbitrary numeric values remain lossless text, and temporal values are integer ticks or days.

| Destination | Method | Placement and conditions |
| --- | --- | --- |
| Python values | `rows` | Host row tuples, materialized lazily. |
| Arrow | `to_arrow()` | Independently owned host PyArrow table. |
| pandas | `to_pandas()` | Host ArrowDtype columns with field metadata. Labels must be unique. |
| GeoPandas | `to_geopandas(geometry=None)` | Host GeoDataFrame for qualified geometry layouts and selector conditions. |
| cuDF | `to_cudf()` | Device Arrow export. Refuses geometry, bytea, arbitrary-precision numeric and duplicate labels. |

A geometry value can therefore appear as bytes in `rows` while the same result is refused by `to_cudf`. For device consumers retaining an Arrow export, see [device buffer ordering and release](device-buffers-streams-and-ownership.html).

`ChunkedResultReader` exposes the result schema and `streamed` state. `has_next()` computes the next chunk when needed. `read_chunk()` returns a `Result`, and iteration yields chunks in order. `close()` cancels remaining work. Chunks already read remain valid. A nonstreamed result is returned as one whole chunk and must fit in GPU memory.

```{include} _generated/geometry-python-exports.md
```
