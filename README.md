<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuGeo

cuGeo is a monorepo of geospatial libraries for NVIDIA GPUs, currently in developer preview. Use it to run vector geometry queries, process raster data, and transform coordinates. Our mission is to provide easy to implement and broad acceleration for anyone using NVIDIA GPUs working on geospatial problems.

While in developer preview we expect to find and fix bugs, add broad functionality, and break APIs and ABIs as necessary for the health of the project. Ideas, bug reports, and feature requests are extremely welcome.

## Get started

From your local checkout, open your agent harness of choice and run the [`onboard` skill](.agents/skills/onboard/SKILL.md) for interactive setup. The onboarding skill helps you choose interfaces, check prerequisites, build the libraries, and run a small check.

To set up a library yourself, please follow its installation guide:

- [Geometry installation](https://nvidia.github.io/cugeo/geometry/guide/how-to/install-geometry-for-the-interface-you-use.html)
- [Proj installation](https://nvidia.github.io/cugeo/proj/guide/how-to/install-proj-for-your-cuda-version.html)
- [Raster installation](https://nvidia.github.io/cugeo/raster/how-to/install.html)

## Libraries

### [cugeo-geometry](cugeo-geometry/README.md)

Query planar vector geometry with familiar spatial SQL or Python dataframes. A command-line interface and a C/C++ CUDA SDK are also available.

Find points that intersect buildings using either API. Both examples use `points.csv` and `buildings.csv`, each with `name` and WKT `shape` columns in the same coordinate system.

**SQL**

```python
import cugeo.geometry as geo

options = {"geometry": {"type": "wkt", "column": "shape"}}
tables = {name: geo.table_from_file(f"{name}.csv", options=options)
          for name in ("points", "buildings")}
result = geo.sql("""
    SELECT p.name AS name_left, b.name AS name_right
    FROM points p JOIN buildings b
    ON ST_Intersects(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(b.geometry))
""", tables=tables)
print(result.rows)
```

**Dataframe** (requires the eager cuDF interface)

```python
import cugeo.geometry as geo

options = {"geometry": {"type": "wkt", "column": "shape"}}
points = geo.read_file("points.csv", options=options)
buildings = geo.read_file("buildings.csv", options=options)
joined = points.sjoin(buildings, predicate="intersects")
print(joined[["name_left", "name_right"]])
```

[Spatial join tutorial](https://nvidia.github.io/cugeo/geometry/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.html)

### [cugeo-proj](cugeo-proj/README.md)

Transform coordinates using Python or native interfaces. Python accepts CuPy arrays for GPU execution and NumPy arrays for host execution.

Transform longitude and latitude to UTM coordinates on the GPU:

```python
import cupy as cp
from cugeo.proj import Transformer

with Transformer.from_crs(4326, 32631, always_xy=True) as transformer:
    east, north, status = transformer.transform_device(
        cp.asarray([3.0, 6.0]), cp.asarray([0.0, 45.0]), return_status=True
    )
    print(east, north, status)
```

[First GPU transform](https://nvidia.github.io/cugeo/proj/guide/tutorial/project-survey-points-onto-a-utm-map.html)

### [cugeo-raster](cugeo-raster/README.md)

Read, write, and process raster data, including GeoTIFF and JPEG 2000 imagery. Operations include resampling, orthorectification, and more.

Read a GeoTIFF into a CuPy array (requires a GPU build with nvTIFF):

```python
import cugeo.raster as raster

with raster.open("image.tif") as src:
    pixels = src.read()
    print(pixels.shape)
```

Replace `image.tif` with a supported GeoTIFF. [Read a file](https://nvidia.github.io/cugeo/raster/tutorials/first-read.html)

## Shared Concepts

### Agent Infrastructure

cuGeo ships with an agent Infrastructure to make it easy for you to locally extend cuGeo in approximately the same way we build it.

### Architecture

The libraries use a similar set of layers, with interfaces and execution paths suited to each library:

- **Python:** Interfaces for working with geometry, coordinates, and raster data from Python.
- **Rust:** Planning and orchestration for operations, including validation and resource management. Raster also exposes a Rust API.
- **C and C++:** Native interfaces for integrating cuGeo into applications and other engines. Geometry also exposes its CUDA SDK directly.
- **CUDA:** GPU kernels and supporting code for spatial computation. Proj and Raster also provide host execution paths.

We are actively experimenting with [cuda-rust](https://github.com/NVIDIA/cuda-rust) and plan to use it fully once it reaches v1.0.

## More information

- [Documentation](https://nvidia.github.io/cugeo/) covers tutorials, guides, and API references.
- [Build the docs locally](docs/site/README.md#build-and-validate) to browse the site offline.
- [AGENTS.md](AGENTS.md) explains the repository's working rules.

## Contributing

cuGeo does not accept external code contributions. There is no contributor
sign-off requirement. Ideas, bug reports and feature requests are welcome as
issues in this repository's issue tracker; the maintainers implement the
changes.

## License

cuGeo is licensed under Apache-2.0; see [LICENSE](LICENSE). Each library's own
LICENSE and NOTICE cover that library:
[cugeo-geometry](cugeo-geometry/LICENSE) ([NOTICE](cugeo-geometry/NOTICE)),
[cugeo-proj](cugeo-proj/LICENSE) ([NOTICE](cugeo-proj/NOTICE)) and
[cugeo-raster](cugeo-raster/LICENSE) ([NOTICE](cugeo-raster/NOTICE)).

[LICENSING.md](LICENSING.md) lists every license and notice file in the
repository with what it covers, states how test data is licensed, and states
that v0.1 releases the source repository only.
