<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Optional Sentinel-2 physical model

This source implements explicit metadata/calibration/frame preparation and a
CUDA direct-grid producer for the S2B/S2C PB05.13 refined INS-NOBS semantic
profile. Numerical, resource and lifecycle qualification is not established.
Unknown real datum realization and coordinate epoch preclude an absolute
accuracy claim.

`native/` builds `libcugeo_sentinel2_physical.so` separately. It owns native
ERFA 2.0.1 and the sensor CUDA kernel; it links no raster core. A host-only
artifact exposes preparation and reports unavailable device production.
The [build helper](../../../tools/build-sentinel2-physical.py) consumes local
approved ERFA inputs with existing source/build receipts. It generates a lock
offline from the core lock, or checks a supplied component lock; every package
must belong to the approved core closure. Its
`--core-prefix` selects CUDA compilation against an isolated installation
containing both Raster's shared terrain header and PROJ's device headers.
It acquires no resources or dependencies.

Core owns the explicit loader in `loader.rs`, terrain snapshots, allocations,
streams, completion and registered grids. The fixed private table checks
version, size, device descriptor layout and terrain interface. Ordinary import,
open, catalog and capability queries never invoke this loader. Explicit
preparation locates the artifact beside the core library, or at
`CUGEO_RASTER_SENTINEL2_PHYSICAL_LIBRARY`.

The public Rust `PhysicalModel`, common C ABI, explicit C++ `physical_model`
facade and Python `PhysicalModel` bind the same owner. Preparation consumes
caller-supplied product/datastrip, extracted calibration, HGT DEM and matched
EGM96 geoid. GPS/UTC scales, split epochs and metadata millimetre/millisecond
units remain distinct. Orbit interpolation uses positions; spacecraft-position
refining uses supplied velocity and celestial/Earth-rotation rates.

A positive `memory_budget_bytes` admits known native buffers and collection
payloads before allocation, including configuration/file copies, metadata,
calibration, state, reports and row/raw preparations. Retained preparations
share their model's account and keep their charges after model close. Core
composes these facts with terrain, coordinate preparation and live device
storage under the same cap. The private table exposes current native retained
bytes and peak; public inspection's memory facts describe model preparation.
Parser internals, collection-node slack, filesystem/loader resources, allocator
bookkeeping and ERFA/provider/driver backing remain unknown. The cap does not
bound process memory. Core composition and device execution remain unqualified.

Grid preparation uploads immutable row states and detector directions and
shares core terrain with live grid inputs in the same context lifetime. The
model caches weak references; draining the last input owner retires device
terrain. A later grid may upload terrain again. Model close does not require
contexts whose grid and output owners have already closed. Enqueue evaluates
detector rays and terrain intersections on CUDA, writing device Float64 longitude/latitude degrees and
ellipsoidal height metres, with byte node status. Registered fields retain
their resources after model close and feed core's generic inverse/reproject.
The native enqueue path performs no explicit first-party allocation, upload or
synchronization. Opaque driver local-memory reservation may grow on first launch.
Drain releases preparation inputs; output consumers retain output and its
admitted CRS. Close drains submitted work using the captured context; generic
geolocation handles retain their existing process/thread rules. There is no CPU-grid
fallback or physical-to-RPC fitting.

The [notice](NOTICE), [license](LICENSE) and
[ERFA license](native/math/ERFA-LICENSE) retain source attribution. Independent
Sen2VM/GDAL references are oracle infrastructure, never production build or
runtime prerequisites. Authentic resources are externally supplied and are
not distributed with this module.
