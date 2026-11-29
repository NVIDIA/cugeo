<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry

Find spatial relationships and measure planar geometries on an NVIDIA GPU. Use spatial SQL or a Python dataframe to join map layers, filter features, and aggregate results. A command-line interface and a C/C++ CUDA SDK are available for native applications.

## What it does

- Read map layers from formats including Parquet, Shapefile, FileGDB, GeoPackage, OpenStreetMap PBF, FlatGeobuf, GeoJSON, and CSV with declared geometry mappings. FileGDB and OSM PBF require a layer selection.
- Use spatial predicates such as intersects, contains, and distance-within, alongside relational operations such as joins and grouping.
- Integrate geometry operations and spatial indexes into a native engine with the CUDA SDK.

Geometry works with planar geometry on one GPU and supports a subset of spatial SQL. See [supported SQL and query shapes](https://nvidia.github.io/cugeo/geometry/guide/reference/spatial-sql-and-query-shape-support.html) for the available operations.

## How it fits together

Frontends bind requests to a shared spatial plan. An execution adapter connects the plan to a host engine's relational operations and the CUDA geometry SDK; native applications can also use the SDK directly. The architecture is intended to accommodate different frontends and engines. 

Today, cuDF provides the main execution adapter, and a Velox integration demonstrates another engine path.

```mermaid
flowchart TD
    FRONTEND[SQL, dataframe, or other frontend] --> PLAN[Shared spatial plan]
    PLAN --> EXEC[Validation and execution planning]
    EXEC --> ADAPTER[Engine adapter]
    ADAPTER --> ENGINE[Host engine: relational operations]
    ADAPTER --> SDK[CUDA SDK: geometry, indexes, predicates, measurements]
    NATIVE[Native application] --> SDK
    ENGINE --> RESULT[Query result]
    SDK --> RESULT
```

[Geometry architecture](https://nvidia.github.io/cugeo/geometry/guide/explanation/when-a-dataframe-or-sql-query-does-its-work.html)

## Example

Find points that intersect buildings. This example uses `points.csv` and `buildings.csv`, each with `name` and WKT `shape` columns in the same coordinate system. It requires the eager cuDF interface.

```python
import cugeo.geometry as geo

options = {"geometry": {"type": "wkt", "column": "shape"}}
points = geo.read_file("points.csv", options=options)
buildings = geo.read_file("buildings.csv", options=options)
joined = points.sjoin(buildings, predicate="intersects")
print(joined[["name_left", "name_right"]])
```

## Get started

- [Install Geometry](https://nvidia.github.io/cugeo/geometry/guide/how-to/install-geometry-for-the-interface-you-use.html), or run the `onboard` skill from the repository checkout.
- [Join locations to districts with dataframes](https://nvidia.github.io/cugeo/geometry/guide/tutorial/assign-locations-to-districts-with-dataframes.html) or [run a spatial SQL join](https://nvidia.github.io/cugeo/geometry/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.html).
- [Documentation](https://nvidia.github.io/cugeo/geometry/): supported operations, input formats, and native interfaces.

## Contributing and license

Ideas, bug reports, and feature requests are welcome. cuGeo currently can not accept external code contributions.

Licensed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE) for third-party material.
