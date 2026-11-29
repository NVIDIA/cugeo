<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-raster

cugeo-raster is a library for raster I/O and geospatial image processing on
NVIDIA GPUs. Read GeoTIFF and JPEG 2000 imagery, resample and reproject it,
and write georeferenced results. Its Rasterio-style Python API works with
CuPy and other GPU arrays that implement the CUDA Array Interface. Rust, C
and C++ interfaces support native applications.

Check the [capability matrix](capabilities.md) for supported input profiles
and required CUDA features before choosing a workflow. cugeo-raster is
unreleased, and local test evidence does not establish portable release
qualification.

````{grid} 1 1 2 2
:gutter: 3

```{grid-item-card} [Tutorials](tutorials/index.md)

Read a GeoTIFF into CuPy, or create GPU data and write a GeoTIFF.

- [Read a file](tutorials/first-read.md)
- [Reproject an image](tutorials/reproject.md)
- [Orthorectify an image onto its terrain grid](guide/tutorial/orthorectify-an-image-onto-its-terrain-grid.md)
- [Calculate statistics over valid pixels](tutorials/valid-pixels.md)
- [Write a file](tutorials/write-file.md)
```

```{grid-item-card} [How-to guides](how-to/index.md)

Read, write or change the grid of a raster.

- [Install and diagnose features](how-to/install.md)
- [Read and resize a raster window](how-to/read-window.md)
- [Read and chip a Sentinel-2 SAFE product](how-to/read-safe.md)
- [Read into a caller-owned PyTorch tensor](how-to/read-into-torch.md)
- [Read chips and queue band reads](how-to/read.md)
- [Write a tiled GeoTIFF from a CUDA array](how-to/write.md)
- [Reproject or orthorectify](how-to/change-grid.md)
```

```{grid-item-card} [Reference](reference/index.md)

Look up API contracts and supported input profiles.

- [Registered geolocation arrays](geolocation.md)
- [Python API](python-api.md)
- [Native entry points](reference/native.md)
- [Capabilities and supported profiles](capabilities.md)
- [Prepared JPEG 2000 reference](guide/reference/prepared-jpeg2000-reference.md)
```

```{grid-item-card} [Explanation](explanation/index.md)

Understand pixel validity, memory layout and execution ownership.

- [Rasterio compatibility](explanation/rasterio-compatibility.md)
- [Layouts and ownership](memory-layout.md)
- [Nodata and sampling](pixel-contract.md#validity-and-boundaries)
- [Streams and receipts](explanation/execution.md)
```
````

<a href="../guide/index.html">Contributing across cuGeo</a>

```{toctree}
:hidden:
:maxdepth: 2

tutorials/index
how-to/index
reference/index
explanation/index
```
