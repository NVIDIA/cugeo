<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# API namespace organization

The Python package has no compatibility aliases. Ordinary operations live at
`cugeo.raster`; specialized owners and diagnostics are available only through
their canonical namespaces. Namespace exports preserve the implementation
object's identity and do not change ownership, layout, synchronization, or close
semantics.

## Python paths

| Purpose | Canonical path |
| --- | --- |
| ordinary dataset access and typed layout/CRS values | `cugeo.raster.open`, `DatasetReader`, `Affine`, `CRS`, `DType`, `Layout` |
| shared CRS value | `cugeo.raster.crs.CRS` and `cugeo.raster.CRS`, both owned by cugeo-proj |
| resampling values | `cugeo.raster.enums.Resampling` |
| affine construction, bounds and host coordinate conversion | `cugeo.raster.transform` |
| window values | `cugeo.raster.windows.Window` |
| ordinary one-shot compute and friendly reusable plans | `cugeo.raster.warp.reproject`, `warp_affine`, `orthorectify`, `TemporalComposite`, `OrthorectificationPlan`, `Reducer` |
| host lifecycle owners, policies, cancellations, and explicit layout copy | `cugeo.raster.lowlevel` |
| read plans, requests, results, status, and typed metadata | `cugeo.raster.io` |
| receipts, route/status/result records, sensor evaluation, and capabilities | `cugeo.raster.diagnostics` |
| CUDA lifecycle and bounded resource owners | `cugeo.raster.cuda` |
| nvTIFF and nvImageCodec owners | `cugeo.raster.io.nvtiff`, `cugeo.raster.io.nvimagecodec` |

`TemporalComposite is cugeo.raster.lowlevel.Composite` and
`OrthorectificationPlan is cugeo.raster.lowlevel.Orthorectify` are intentional
identity guarantees. The scalar codec namespaces do not expose crate-private
multi-region experiments.

## Rust paths

Rust keeps root and implementation-named paths as compatibility re-exports
(`CA` in [the API contract](api-contract.md)) beside the canonical paths, and
they are still exported.

| Compatibility path | Canonical path |
| --- | --- |
| root `Dataset` and `Window` | `cugeo_raster::io::Dataset` and `cugeo_raster::io::Window` |
| root `RasterSource` and `SourceInfo` | `cugeo_raster::io::RasterSource` and `cugeo_raster::io::SourceInfo` |
| legacy root `ImageInfo` diagnostic record | typed `cugeo_raster::io::ImageInfo`; these records are distinct |
| raster views and layout-copy types at `cugeo_raster::*` | `cugeo_raster::memory::*` |
| affine/reprojection types at `cugeo_raster::*` | `cugeo_raster::warp::*` |
| composite types at `cugeo_raster::*` | `cugeo_raster::composite::*` |
| orthorectification types at `cugeo_raster::*` | `cugeo_raster::ortho::*` |
| CUDA prepared/execution types at `cugeo_raster::*` | `cugeo_raster::cuda::*` |
| receipt and route records | `cugeo_raster::diagnostics::*` |
| implementation-named pipeline modules | `cugeo_raster::pipeline` and owning operation modules |
| `cugeo_raster::CompositePlan` | `cugeo_raster::composite::TemporalComposite` |
| `cugeo_raster::OrthorectifyPlan` | `cugeo_raster::ortho::OrthorectificationPlan` |

The friendly Rust plan names are type aliases. The C ABI's names are
classified in [the API contract](api-contract.md).

## Verification

`tools/test-api-surface.sh` checks the complete public Rust and Python
inventories. `tests/migration_compatibility.rs` compiles representative Rust
paths. `python_tests.test_migration_compatibility` freezes the small Python
root, canonical namespace inventories, removed-root absence, object identity,
and warning-free plain, canonical, and star imports.
