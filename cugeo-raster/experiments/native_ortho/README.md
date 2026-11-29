<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Experimental Sentinel-2 L1B orthorectification

These source-only APIs and private C boundaries are experimental. They are
absent from the installed Rust, C, C++ and `cugeo.raster` interfaces.
Installed geolocation descriptors do not enable inverse execution.
The CUDA inverse has finite analytic and authentic-scene qualification;
it provides no universal exactness certificate or CPU inverse fallback.
Image values remain raw DN; radiometric and atmospheric corrections are
outside these APIs.

## Compute geometry and warp imagery

Use `PhysicalModel.open/plan/compute(band, detector)` to compute fresh
longitude/latitude/height nodes from raw L1B resources. Convert a band's result
with `grid.registered_grid(granule_id, source_shape=...)`, then call the local
`WarpSession.warp_geolocation(image, registered, destination=...)` API.
The [callable API guide](WARP.md) describes registration, supported inputs,
caller-owned output, stream ordering, blocking completion, copies and limits.
`split_example.py` supplies independent-grid and physical-producer examples.

`physical_run.py` composes those APIs for one granule or an ordered workload.
It reads no prepared grid or foreign physical engine. Every band keeps its own
viewing directions, timing, source shape and registration. The model reuses
satellite state and terrain; the warp session reuses its codec pool, coordinate
workspace and projector owners. The original native inverse and samplers
remain the numerical authorities of the experiment.

Build the private warp library with `build_cuda.py --session-library` and the
native physical model with `build_cuda.py --physical-library --erfa-prefix
"$ERFA_PREFIX"` under GPU admission. Source both build directories' `run.env`
files and use an isolated NumPy/CuPy uv project without GDAL, Rasterio or
pyerfa in the runtime import graph. Native ERFA is linked statically.
The [physical guide](physical/README.md) describes raw
metadata/terrain restrictions. Supply explicit destination descriptions:

```bash
uv run --offline --no-sync --project "$PHYSICAL_PROJECT" python "$CUGEO_GPU_RUN" \
  --exclusive --quiet --timeout 600 -- \
  uv run --offline --no-sync --project "$PHYSICAL_PROJECT" python \
  cugeo-raster/experiments/native_ortho/physical_run.py \
  --granule "$GRANULE" --datastrip "$DATASTRIP_XML" --gipp "$GIPP_DIRECTORY" \
  --dem "$HGT_DIRECTORY" --geoid "$GEOID_TIFF" \
  --destinations "$DESTINATION_BANDS_JSON" --bands B02 \
  --session-library "$CUGEO_LOCAL_SESSION_LIBRARY" \
  --inverse-library "$CUGEO_FULL_INVERSE_LIBRARY" \
  --helper-library "$CUGEO_FULL_CAST_LIBRARY" --output "$FRESH_OUTPUT"
```

The destination JSON maps each band to its CRS, six geotransform coefficients,
width, height, source shape/path and SHA-256. `--workload` accepts an ordered
`cases` array supplying `id`, `granule`, `datastrip`, `gipp`, `dem`, `geoid` and
that `bands` mapping. `--geometry-only` computes physical nodes without image
warping. No input description contains physical nodes. The [prepared-input controls](CONTROLS.md) describe the separate file-driven
native harnesses and their profiling boundaries.

The runner's combined monotonic clock starts before fresh metadata/context
setup and stops at completed owned resident outputs. It includes physical
preparation, grid snapshot/cell preparation, decode, projection, inversion,
sampling, resource/source provenance hashing and supplied-stream completion. Full result/node exports, downstream
GPU digests, provenance files, TIFF encoding and independent checking follow.
`physical_run.py --grid-preparation device` uses GPU preparation for its device
nodes; `--grid-preparation host` selects the CPU reference. Each job records its
preparation receipt, including coordinate downloads. Keep this choice explicit
when comparing routes on identical inputs.
The receipt separates physical preparation and per-call warp host/device
intervals. This boundary excludes Python import and OS process startup.

`physical_check.py` checks every fresh node against the retained reference and
Sen2VM grids at 1 mm ECEF. It compares every output pixel/mask against the
retained reference and Sen2VM/GDAL outputs: nearest exact, bilinear within
0.01 DN. `warp_run.py` separately feeds retained independent grids and authentic
JP2 inputs to the generic API without importing the physical model;
`warp_check.py` checks every requested output. `warp_tests.py` tests the callable
surface with decoded analytic imagery, nondefault/event-ordered streams,
registration, nodata/fill, lifetime, extent and failure controls. These suites
are on demand and isolated from installed tests/builds.

`build_cuda.py --decoded-library` exposes the same generic warp API without a
codec feature or JPEG2000 SDK. Use it for decoded Float32 device imagery and
independent analytic tests. JP2 requests require the session-library build.

`physical_profile.py` dispatches callable captures to `split_profile.py`, which
checks actual process/context/stream identities, codec reuse and the exact
bounded processing downloads. Full exports must follow resident completion.
The private source/build receipts identify numerical flags and exact binaries;
no installed exports or dependency lock change.

## Reproduce the native builds

Run commands from the repository root. Select Rust 1.85.1, a CUDA toolkit
with NVTX3 and CCCL headers, a C/C++ compiler, and nvJPEG2000 0.12.0.58.
Build a CUDA-enabled cugeo-proj from this checkout using its
[build recipe](../../../cugeo-proj/README.md). Retain its source revision,
build command and library hash with the qualification evidence.

Use separate Python environments for runtime and independent references.
The runtime requires NumPy and a caller-selected CuPy compatible with CUDA.
Set `RUNTIME_PROJECT` to that uv project and `BUILD_ROOT` to a fresh writable
directory. GDAL, Rasterio and Python ERFA belong to reference
environments. Set these explicit build inputs:

```bash
export RUSTUP_TOOLCHAIN=1.85.1
export CUDA_HOME=/path/to/cuda
export NVJPEG2K_ROOT=/path/to/nvjpeg2k
export CUGEO_PROJ_LIBRARY=/path/to/source-built/libcugeo_proj.so
export CUGEO_GPU_RUN="$PWD/cugeo-geometry/tools/gpu_run"
export CARGO_HOME="$BUILD_ROOT/cargo"
export CARGO_TARGET_DIR="$BUILD_ROOT/target"
export UV_CACHE_DIR="$BUILD_ROOT/uv"
export CUPY_CACHE_DIR="$BUILD_ROOT/cupy"
export PYTHONPATH="$PWD/cugeo-raster"
export CUGEO_RASTER_CUDA_ARCHS=89
mkdir -p "$CARGO_HOME" "$CARGO_TARGET_DIR" "$UV_CACHE_DIR"
```

SM 8.9 is the architecture used by these examples. Select the target device's
compute capability consistently for `CUGEO_RASTER_CUDA_ARCHS` and `--arch`.
Builders read the [production numerical flags](../../config/production-build.txt),
including disabled fast math and FMA contraction.
Private CUDA DSOs link the shared CUDA runtime. Keep the matching toolkit's
library directory on `LD_LIBRARY_PATH`, as the session build's `run.env` does.
Allocation fault controls require shared-runtime inverse artifacts, including
when supplying one with `--kernel-library`.

Build native ERFA 2.0.1 from the archive pinned by SHA-256 in
`physical_native/math/build_erfa.py`. `--archive` accepts an already downloaded
copy; omitting it fetches the pinned archive. The helper builds only C code
and retains the source and ERFA license:

```bash
uv run --project "$RUNTIME_PROJECT" python \
  cugeo-raster/experiments/native_ortho/physical_native/math/build_erfa.py \
  --archive "$ERFA_ARCHIVE" --output "$BUILD_ROOT/erfa"
export CUGEO_NATIVE_ERFA_PREFIX="$BUILD_ROOT/erfa"
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Populate the private Cargo cache with the locked dependencies. These fetches
need network access; subsequent builds use `--locked --offline`:

```bash
cargo fetch --locked --manifest-path cugeo-raster/Cargo.toml
cargo fetch --locked --manifest-path \
  cugeo-raster/experiments/native_ortho/physical_native/Cargo.toml
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Build both native libraries under bounded GPU admission:

```bash
uv run --project "$RUNTIME_PROJECT" python "$CUGEO_GPU_RUN" \
  --exclusive --timeout 900 -- \
  uv run --project "$RUNTIME_PROJECT" python \
  cugeo-raster/experiments/native_ortho/build_cuda.py \
  --session-library --output "$BUILD_ROOT/warp" \
  --gpu-run "$CUGEO_GPU_RUN" --arch 89
uv run --project "$RUNTIME_PROJECT" python "$CUGEO_GPU_RUN" \
  --exclusive --timeout 900 -- \
  uv run --project "$RUNTIME_PROJECT" python \
  cugeo-raster/experiments/native_ortho/build_cuda.py \
  --physical-library --erfa-prefix "$CUGEO_NATIVE_ERFA_PREFIX" \
  --output "$BUILD_ROOT/physical" --gpu-run "$CUGEO_GPU_RUN" --arch 89
source "$BUILD_ROOT/warp/run.env"
source "$BUILD_ROOT/physical/run.env"
```

Each build output directory must be absent. `BUILD.json` records source hashes,
the live raster dependency, compiler versions, architecture, flags, commands
and artifact hashes. Builders reject source changes during compilation.
Preserve both receipts and source snapshots. The physical build also emits
`physical-standalone`, which runs without Python. The codec-free
`--decoded-library` build accepts decoded Float32 device imagery.

## Independent qualification

All experiment suites run on demand. Supply fresh output paths and retain
commands, input hashes, source/build receipts and comparison reports.
Run GPU execution and sanitizers through `CUGEO_GPU_RUN` with bounded timeouts.
Use quiet exclusive admission for measurements and profiling.

| Runner | Checks and reference input |
| --- | --- |
| `check_map_reuse.py` | Repeated changed sources/nodata/modes, each destination property, immutable grid identity/registration, workspace growth, close orders and injected native failures. `--cpu-only` checks the analytic oracle and C/Python receipt layout without CUDA initialization. |
| `device_grid_tests.py` | Host/device preparation transparency, independent analytic sampling, clipped/invalid/degenerate cells, event ordering, immutable snapshots, context drift and typed pointer/allocation failures. `--cpu-only` checks analytic controls and C/Python layouts without CUDA initialization. |
| `spatial_index_tests.py` | Independent affine imagery, folded-grid ambiguity and unresolved NaN rows on irregular and thin lattices, plus host/device preparation transparency. |
| `spatial_index_host_tests.cpp` | CPU hierarchy coverage, bounded search domains and ascending candidate enumeration against independent cell boxes, including empty, hole and unresolved rows, columns and scattered cells. No CUDA execution. |
| `warp_tests.py` | Decoded analytic pixels, registration, nodata/fill, caller output, lifetime, context, extent and explicit/event-ordered streams. Use `--decoded-only` with the codec-free build. |
| `qualify_cuda.py analytic` | Encoded input-derived exact inverse controls, using the freshly built inverse DSO. |
| `physical_native/math/tests/run_controls.py` | CPU math against independently generated host arrays; `--mutations` checks deliberate failures. |
| `physical_native_host_tests.py` | Ingestion/planning against frozen independent host arrays, without CUDA initialization. |
| `../surface_reflectance_pipeline/check_solar.py` | CPU solar requests and row/midpoint/linear policies on real metadata against pinned ERFA 2.0.1, independent XML dates and finite-difference velocities; invalid-input classes and shared-state reuse. |
| `physical_native_tests.py` | Native API/context/lifetime controls and authentic nodes with Python physics and CuPy JIT forbidden. |
| `physical_native_compare.py` | All nodes and registrations against an explicitly supplied frozen Python control, at 1 mm ECEF. |
| `physical_check.py` | All nodes and output pixels against the independent engines at the tolerances stated above. |
| `warp_run.py`, `warp_check.py` | Independent external grids and authentic JP2 pixels, without the physical producer. |
| `cuda_validation/boundary_probe.py` | Pinned GDAL/native exact-floor convention differences near integers, recorded separately from ordinary pixel agreement. |

`physical_native_control.py` and the host/terrain fixture generators require an
explicit immutable external Python control archive. Run the available
negative controls; a missing or empty comparison must fail. Native terrain's
strict DEM nodata rule is distinct from the image sampler's contract.
Corpus imagery, calibration, DEM and geoid resources are external inputs;
retain their original licenses and provenance with the qualification packet.
No dataset is bundled by this experiment.

Run the solar control from the repository root with a fresh matching physical
library and explicit prepared band inputs from one granule. NumPy, a C compiler
and the pinned ERFA prefix are required; CuPy and GPU admission are not used:

```bash
uv run --project "$RUNTIME_PROJECT" --no-sync --offline python \
  cugeo-raster/experiments/surface_reflectance_pipeline/check_solar.py \
  --input "$RED_INPUT/input.json" --input "$NIR_INPUT/input.json" \
  --input "$SWIR_INPUT/input.json" --library "$CUGEO_PHYSICAL_MODEL_LIBRARY" \
  --erfa-prefix "$CUGEO_NATIVE_ERFA_PREFIX" --output "$SOLAR_CHECK_OUTPUT"
```

The default checks steps 1 and 64; repeat `--grid-step` to select other lattices.
`--negative` corrupts an independent expected position and must fail. The
descriptor's `solar_line_timing` is `[origin, reference_line, seconds_per_line]`:
`Sensor::date(line)` is `origin + (line-reference_line)*seconds_per_line`
seconds from the model epoch. The control ties this to native sensor-line
labels and raw XML band timestamps, including the half-line time offset.
It checks position within 2 metres. Native velocity uses spin about ITRS z,
omitting the polar-motion tilt of the spin axis and slow frame rates. Its
allowance against an ERFA central difference is
`b = omega*norm(reference_position)*hypot(xp,yp) + residual + roundoff`,
with XML pole angles in radians and nominal Earth spin `omega` in radians/sec.
Constant pole tilt preserves vector norms; its spin-axis error is bounded by
the first term. The residual is the norm of the zero-pole ERFA orbital-plus-z-spin
velocity minus the full zero-pole ERFA central difference. It includes slow
frame rates and finite-difference error, independently of native output.
Roundoff allows `64*eps*norm(reference_position)/h`, with binary64 `eps` and
central-difference half-step `h=0.25` seconds. Linear comparisons allow
`2 + b*abs(elapsed_seconds)` metres.
The bounded ERFA controls include a 10:00 UTC, (0.25, 0.45) arcsecond pole case
whose component error exceeds 20 metres/sec; the input-derived allowance must
accept it. These are component checks, not a universal seasonal or chip error
bound. Reports include allowances and each policy's difference from per-row
ERFA. End-to-end qualification still requires exact physical grids,
chip origins and masks, and chip values within 0.005 DN + 1e-5 relative on the
20-granule, 925,040,640-value workload.

The [physical notices](physical/NOTICE), [Apache license](physical/LICENSE)
and [ERFA license](physical_native/math/ERFA-LICENSE) accompany the adapted
code.

## Check resident inverse-map reuse

Build fresh private libraries with the recipe above. Run the focused controls
on demand with a nondefault stream through GPU admission. Compile the local
fault fixture against the checkout's headers; it forwards to the real inverse,
helper, projection and CUDA libraries and injects preparation, projection,
inverse, status, sampling, workspace-allocation, receipt-copy and cleanup failures. Preload it before
Python starts so CUDA/projection submission failures reach their real owners:

```bash
c++ -std=c++17 -Wall -Wextra -Werror -fPIC -shared \
  -I"$CUDA_HOME/include" -Icugeo-proj/include \
  cugeo-raster/experiments/native_ortho/map_reuse_faults.cpp -ldl \
  -o "$BUILD_ROOT/libmap_reuse_faults.so"
export CUGEO_TEST_INVERSE_LIBRARY="$CUGEO_FULL_INVERSE_LIBRARY"
export CUGEO_TEST_HELPER_LIBRARY="$CUGEO_FULL_CAST_LIBRARY"
uv run --project "$RUNTIME_PROJECT" python "$CUGEO_GPU_RUN" \
  --exclusive --timeout 180 -- \
  env LD_PRELOAD="$BUILD_ROOT/libmap_reuse_faults.so" \
  uv run --project "$RUNTIME_PROJECT" python \
  cugeo-raster/experiments/native_ortho/check_map_reuse.py \
  --library "$CUGEO_LOCAL_SESSION_LIBRARY" \
  --inverse-library "$CUGEO_FULL_INVERSE_LIBRARY" \
  --helper-library "$CUGEO_FULL_CAST_LIBRARY" \
  --fault-library "$BUILD_ROOT/libmap_reuse_faults.so"
```

Keep `CUGEO_PROJ_LIBRARY` set to the fresh projector used by the build, and its
CUDA library directory on `LD_LIBRARY_PATH`. For a codec-free build, add
`--decoded-only`. Omitting the fault fixture runs the ordinary controls,
reports the fault matrix skipped and exits 77. `--cpu-only` requires NumPy,
CuPy and a C compiler, but no private native libraries or GPU admission;
add `--mutate-expected` to require a deliberate oracle failure.
The [warp guide](WARP.md#completion-and-memory) defines hit/miss accounting and
retained memory. GPU, sanitizer and performance qualification require their
own runs on the exact fresh build.

Run `device_grid_tests.py` with the same three library paths, `--fault-library`
and preload environment, plus a fresh `--output` JSON path. Its fault controls
cover device cells/axes allocation failure, retained-map invalidation, padded-tree
fallback after each spatial allocation failure and full scan after both index
allocations fail. They also check byte/transfer/wait receipts and propagation of
non-memory CUDA errors. Without the fault fixture it
reports those controls skipped and exits 77. `--cpu-only --mutate-expected`
requires a deliberate oracle failure. These controls do not establish authentic
granule equivalence, sanitizer cleanliness or performance.

Compile the CPU hierarchy controls with a C++17 compiler; the executable uses
no CUDA runtime and needs no GPU admission:

```bash
c++ -std=c++17 -O3 -Wall -Wextra -Werror \
  cugeo-raster/experiments/native_ortho/spatial_index_host_tests.cpp \
  -o "$BUILD_ROOT/spatial-index-host-tests"
"$BUILD_ROOT/spatial-index-host-tests"
```

These controls exercise the shared region construction and traversal with host
bounds reduction. The unresolved-cell controls compare candidates against a
brute-force oracle and hierarchy bounds against the union of finite cell boxes.
The latter excludes unbounded cells from the spatial search domain, establishing
one root check plus a linear fallback merge for queries outside the root's box
without traversal instrumentation. Device compaction and bounds publication
require the GPU suites above.

## Inverse-kernel launch bounds

The source-only orthorectification inverse kernel uses 128-thread blocks with
an eight-block compiler occupancy target. The compiler can reduce registers
per thread to make room for more resident warps. The target does not guarantee
eight resident blocks and can increase local-memory spilling and per-context
device-memory reservation. Measure completed-workflow throughput and memory
with the CUDA compiler and GPU architecture used for deployment.

Both indexed and full-scan inverse execution use this policy. FP64 equations,
root selection, clipping, status codes and stream ownership are unchanged.
The installed raster API is unaffected.
