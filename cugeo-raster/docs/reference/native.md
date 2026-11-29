<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native entry points

The C ABI in {repo}`raster.h <cugeo-raster/include/cugeo/raster/raster.h>` is
the native boundary. Link to `libcugeo_raster`; the
[C++20 facade](../cpp-api.md) wraps the same handles and records in move-only
owners. Optional symbols remain present in a host build and return an
unsupported or CUDA-unavailable status when their implementation is absent.

Use the {repo}`C ABI contract <cugeo-raster/docs/api-contract.md>` to look up
descriptor initialization, status codes, ownership and symbol inventories.
The {repo}`golden examples <cugeo-raster/docs/golden-api-examples.md>` link
executable C, C++, Rust and Python consumers. Build and installation recipes
live in the {repo}`library README <cugeo-raster/README.md#requirements-and-installation>`.

For coefficient-based atmospheric correction, the optional
`cugeo.raster.extensions.sentinel2.surface_reflectance` module writes physical reflectance into
caller-owned Float32 CUDA arrays. Its
{repo}`surface-reflectance contract <cugeo-raster/docs/api-contract.md#surface-reflectance>`
describes broadcasting, NaN handling, stream synchronization and the Rust,
C and C++ entry points. The module also loads external Sen2Cor LUTs and provides bounded DDV visibility,
L1B calibration, device quality masks, terrain illumination, adjacency correction
and output encoding. Its contracts keep externally supplied
atmospheric choices explicit.
