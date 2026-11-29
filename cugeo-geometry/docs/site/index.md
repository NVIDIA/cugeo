<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuGeo

cuGeo runs PostGIS-style spatial SQL on NVIDIA GPUs. In Python you name files
as tables: Parquet files or directories of them, Shapefiles, FlatGeobuf,
GeoJSON and CSV files with declared geometry mappings. You write a query with functions such as `ST_Intersects`,
`ST_Contains` or `ST_DWithin`, and cuGeo plans and executes it on one GPU.

The answers follow PostgreSQL 18.6 with PostGIS 3.6.4. PostgreSQL and PostGIS
do not run during a query; cuGeo's tests compare its results with theirs, and
the GPU computation is cuGeo's own.

cuGeo covers planar geometry on one GPU and a bounded subset of
PostgreSQL/PostGIS SQL. It refuses a query it cannot run instead of
approximating it.

````{grid} 1 1 2 2
:gutter: 3

```{grid-item-card} [Tutorials](guide/tutorial/index.md)

Work with SQL, dataframes or device geometry.

- [Find the buildings with the most nearby taxi pickups](guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md)
- [Assign locations to districts with dataframes](guide/tutorial/assign-locations-to-districts-with-dataframes.md)
```

```{grid-item-card} [How-to guides](guide/how-to/index.md)

Load your own data, run spatial operations or integrate a native interface.

- [Install Geometry for the interface you use](guide/how-to/install-geometry-for-the-interface-you-use.md)
- [Query your own map layers](guide/how-to/query-your-own-map-layers.md)
```

```{grid-item-card} [Reference](guide/reference/index.md)

Look up inputs, supported operations and execution contracts.

- [Spatial SQL and query-shape support](guide/reference/spatial-sql-and-query-shape-support.md)
- [File formats, layers and coordinate metadata](guide/reference/file-formats-layers-and-coordinate-metadata.md)
```

```{grid-item-card} [Explanation](guide/explanation/index.md)

Understand how geometry, coordinates and execution affect a query.

- [Why a spatial join returns these rows](guide/explanation/why-a-spatial-join-returns-these-rows.md)
- [When a dataframe or SQL query does its work](guide/explanation/when-a-dataframe-or-sql-query-does-its-work.md)
```
````

For development, see [Agent workflow](agent-workflow.md),
[Writing tests](writing-tests.md), and
<a href="../guide/index.html">Contributing across cuGeo</a>.

```{toctree}
:hidden:
:maxdepth: 2

guide/index
agent-workflow
writing-tests
```
