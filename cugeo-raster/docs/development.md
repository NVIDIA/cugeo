<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run the development checks

Run the checks from a Git work tree of the cuGeo repository: the fixture and
corpus checks verify tracked files and frozen evidence against Git history,
and fail in a source archive. Fetch the pinned test fixture once, then run
the lanes of the architecture check from this directory:

```console
./scripts/fetch_test_fixture.sh
CUGEO_PROJ_LIBRARY=/path/to/libcugeo_proj.so tools/test-architecture.sh host
tools/test-architecture.sh features
tools/test-architecture.sh packaging
tools/test-architecture.sh gpu
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

The host, feature and packaging lanes include the extension artifact checks in
`tools/test-extension-builds.sh`. Its `host`, `negative-controls` and `packaging`
modes also run separately. The on-demand `cuda-omission` mode requires explicit
`NVJPEG2K_ROOT`, a CUDA toolkit, a matching cugeo-proj build, CuPy and GDAL 3.8.4.
It submits device checks through GPU admission and reports unavailable inputs
as `SKIP`/77.

The host lane's format check, `tools/check-rust-format.py`, runs
`cargo fmt --check` and also checks every `include!` fragment under `src`,
which `cargo fmt` does not read.

The host lane's reprojection, orthorectification, and RPC grid tests need a
cugeo-proj library: `CUGEO_PROJ_LIBRARY`,
or a build in `../cugeo-proj/target`. Its overview oracle needs the GDAL
3.8.4 Python bindings in the lanes' interpreter; `tools/test-native.sh` fails
without them. The `gpu` lane needs a CUDA device and
the CUDA libraries of the features it builds. Its `gpu-jpeg2000-affine` row
runs `tools/test-jpeg2000-affine.sh`, the same-stream JPEG 2000 decode and
affine oracle, which also needs nvJPEG2000
(`NVJPEG2K_ROOT`, else the package in `.venv`). The `gpu-sentinel2-l1b` row
runs `tools/test-sentinel2-l1b.sh`: compact 13-band raw-DN full, window,
reduced, padded-output, explicit-stream and retained-reader checks against GDAL.
It uses the same nvJPEG2000 discovery. All builds require the shared cugeo-proj service. The L1B runner builds and preloads
the real codec failure boundary so partial-failure and retry cases execute.
Set `CUGEO_RASTER_LIBRARY` to reuse a built library with matching native inputs
instead of the L1B runner's default debug build. Both
runners return SKIP/77 when the optional codec is unavailable; the lane reports
`UNTESTED`. The nightly GPU suite runs the complete architecture selection.
The standard GPU suite runs the bounded selection below. The standalone architecture runner
retains its optional-dependency `UNTESTED` results. Nightly CI requires every
architecture row and fails when a required dependency or live result is absent.
Its `gpu-masks-cuda` row runs `tools/test-masks-cuda.sh` against the explicitly
selected `CUGEO_RASTER_LIBRARY` and matching `CUGEO_RASTER_MASKS_TEST_BINARY`
(the CUDA Rust library test executable). It checks the common mask compute
boundary, retained native storage and ordinary TIFF pixels, masks, selections,
fills, streams, budgets and failure retention. The
[CUDA mask reference](../docs/cuda-masks.md) states supported profiles and
unexposed codec costs. Missing build or
compiler inputs return SKIP/77.

Host discovery includes `python_tests.test_nodata_shadow`. Set
`CUGEO_RASTER_ERROR_REFERENCE_PYTHON` to a private source-built Rasterio
1.4.4/GDAL 3.8.4 interpreter to compare complete masks, flags, pixels, warning
counts and filters with freshly generated GDAL sources. The CUDA mask runner
also registers `python_tests.test_nodata_shadow_cuda`: admitted TIFF warning
reads, native JPEG2000 non-warning paths, streams, full output canaries,
real decoder failures and cleanup. For Compute Sanitizer, select its
`NodataShadowCuda` class under exclusive GPU admission. The separate
`NodataShadowCudaNormal` class checks strict Python owner collection after
failed-close recovery in normal runtime; instrumentation can retain launch
frames beyond native cleanup. Run the full module as well as the sanitizer
selection; a six-test sanitizer pass does not establish that collection check.

`tools/test-native.sh` runs the
Rust, ABI, Python, C and C++ checks against the build in `CARGO_TARGET_DIR`,
or `target/` when it is unset. The lanes' Python interpreter contract is in
[AGENTS.md](../AGENTS.md#toolchain-floor).

For focused host geolocation inverse qualification, run
`uv run --no-sync env PYTHON=python tools/test-native.sh --geolocation-native`.
It checks the encoded and numeric generators, pinned GDAL 3.8.4 observations,
independent root-set failure controls, native primitives and Rust execution.
It requires the host cugeo-proj library and makes no CUDA qualification claim.

For focused native CUDA geolocation qualification, select an isolated matching
CUDA-enabled `CUGEO_PROJ_LIBRARY` and lane-owned `CUGEO_RASTER_GPU_TARGET_DIR`,
then run from the repository root:

```bash
uv run --project cugeo-raster --no-sync python cugeo-geometry/tools/gpu_run \
  --exclusive --timeout 1800 -- bash cugeo-raster/tools/test-gpu.sh \
  --geolocation-only --skip-sanitizer
for tool in memcheck initcheck racecheck synccheck; do
  uv run --project cugeo-raster --no-sync python cugeo-geometry/tools/gpu_run \
    --exclusive --timeout 1800 -- bash cugeo-raster/tools/test-gpu.sh \
    --geolocation-sanitizer="$tool"
done
```

The `reference_forward_fields_and_failed_extents` and
`reference_inverse_fields_and_reconstruction` tests accept
`CUGEO_RASTER_GEOLOCATION_CASE_RANGE=begin:end`, a half-open fixture interval in
`tests/data/geolocation_planning/cases.json`; the default selects every case.
The merge GPU tier runs both tests over cases `0:24`, which reach query
reconstruction, a reference defect, a failed suggested grid and failed
planning; every other selection runs the complete corpus.
Use disjoint intervals covering the manifest's complete population when GPU
admission requires separate processes, and check the combined coverage counters
over the complete population. Each interval must contain positive comparisons;
each selected case retains all four coordinate-field residency combinations
and the 16 MiB operation budget.

This plain-CUDA entry requires the pinned GDAL 3.8.4 reference interpreter in
`CUGEO_GDAL_REFERENCE_PYTHON`. It executes complete inverse/source-enclosure and
whole-image comparisons, native stream/lifetime/resource tests, the existing
bounds and shared sampler tests, and memcheck/initcheck/racecheck/synccheck.
Instrumented corpus runs retain every exact case and omit redundant coordinate
presentation/residency permutations; normal runtime covers those permutations.
Missing reference or zero comparisons fail. `--compile-only` and
`--skip-sanitizer` report their runtime or sanitizer coverage as untested.
The [registered array and native TIFF bindings](geolocation.md) consume this native owner.
For focused public Rust/C/C++/Python qualification, select a matching
`CUGEO_RASTER_LIBRARY`, `CUGEO_RASTER_GEOLOCATION_PUBLIC_TEST_BINARY`, GDAL 3.8.4
`CUGEO_GDAL_REFERENCE_PYTHON` and Rasterio 1.4.4
`CUGEO_RASTER_RASTERIO_PYTHON`, then run `tools/test-geolocation-public.sh`
through the raster uv project. The runner acquires GPU admission, compiles
SDK consumers and a real runtime ordering observer, and records source/binary
identities. `--memcheck`, `--initcheck`, `--racecheck` and `--synccheck` select
focused sanitizer runs. Missing required inputs report SKIP/77.
Normal runtime also checks automatic and explicit workspace budgets on larger
coordinate grids. Instrumented runs select the compact public planning,
sampling, stream and lifetime cases; injected resource-error controls run only
in normal runtime.

Ordinary `warp.reproject` can derive a transform for supplied output dimensions
or suggest and allocate CHW output when destination and transform are omitted.
NumPy source allocates NumPy; CUDA source allocates CuPy in the compatible
current context and selected stream. See [Choose a grid](../docs/how-to/change-grid.md)
for resolution and source-affine rules. The merge host runner compares complete
grids and defined pixels using GDAL 3.8.4/Rasterio 1.4.3 fixtures. Host evidence
does not establish CUDA allocation or lifetime compatibility.

The on-demand `tools/test-native.sh --allocating-oracle` entry regenerates and
checks those fixtures, then runs the ordinary allocation tests. It requires
GDAL 3.8.4, Rasterio 1.4.3 linked to that GDAL, and pyproj with PROJ 9.4.0 in
the selected `PYTHON` reference environment, plus the host native libraries.
The merge host lane checks the committed fixture hashes and complete results
without requiring Rasterio or pyproj.

For the on-demand installed allocation qualifier, set `PYTHON` to the installed
CUDA environment and run `tools/test-gpu.sh --allocating-reproject-only`.
It requires product modules, native libraries and SDK headers inside that
installation; the default source-build GPU lane runs its source suites.

The geometry merge gate calls `tools/test-merge-host.sh <build-dir> <log-dir>`
to prepare these host checks. This raster runner builds host cugeo-proj under
`<build-dir>/raster-host`, fetches and verifies the fixture, and runs the
host lane with evidence under `<log-dir>/raster-host-evidence`. Set `PYTHON`
to a base interpreter with `jsonschema`, `packaging` and working GDAL 3.8.4
array bindings paired with NumPy. Keep `uv` on `PATH`. The runner checks the
generator's GDAL pin and the declared NumPy range, then rebuilds a private
test venv at `<build-dir>/raster-host/python`. It installs the hash-pinned
runtime closure from `uv.lock` with NumPy excluded, preserving the base
GDAL/NumPy pair and its import paths even when the base is a venv. Both
interpreters must pass a GDAL band array round trip; the private interpreter
must load affine 3.0.1 from its own environment. Base/private versions and
origins and the exported requirements are recorded with the evidence.
Package downloads need network access or a populated uv cache. The geometry
gate clears earlier evidence and grades the lane's summary and exit status.
The host lane builds no CUDA or codec feature, so library tests behind
`nvtiff` or `nvimagecodec` run only in the `gpu` lane, which runs the library
suite at its feature set.

Raster changes select `raster-gpu` alongside the host checks. From the repository
root, run the same bounded GPU delegate with a fresh log directory:

```console
CUGEO_RASTER_RASTERIO_PYTHON=/path/to/pinned-rasterio/python \
PYTHON=/path/to/gdal-3.8.4/python cugeo-geometry/tools/gpu_run --timeout 7200 -- \
  bash cugeo-raster/tools/test-merge-gpu.sh build/raster-merge gate-logs/raster-merge
```

The delegate builds isolated CUDA-enabled cugeo-proj and Raster libraries and a
private Python environment. It queries compute capability for the CUDA target,
installs the locked nvTIFF, CUDA Python and CuPy dependencies, and preserves the
base GDAL/NumPy pair. Its `cuda,nvtiff,orthorect,extension-sentinel2` selection includes native/Rust
live checks, Python layout, reflectance, reprojection and stream checks, nvTIFF
device reads and corrupt-then-valid C1 recovery, and the GDAL pixel oracle.
Every selected test must execute and pass. Missing SDKs, fixtures or devices,
skips, empty selections and incomplete results fail. Ordered commands, selected
and completed test records, identities, raw logs and JUnit remain under
`raster-gpu-evidence` in the log directory, including on failure.

The native helper-output oracle also requires the source-built Rasterio 1.4.4
reference defined by the [qualification contract](../docs/qualification-contract.md).
`CUGEO_RASTER_RASTERIO_PYTHON` selects that private reference; the delegate
checks its build receipt through the existing CI reference owner before running.

nvImageCodec, Compute Sanitizer and the full architecture
sweep run in the separate nightly job. That job reuses `tools/test-architecture.sh gpu`,
including JPEG2000 affine, Sentinel-2 L1B, masks and point sampling. Individual
qualifiers retain their standalone commands.

To run the nightly delegate locally, use a fresh log directory and exclusive
GPU admission for its stream and retained-allocation checks:

```console
PYTHON=/path/to/gdal-3.8.4/python \
CUGEO_RASTER_RASTERIO_PYTHON=/path/to/pinned-rasterio/python \
  ../cugeo-geometry/tools/gpu_run --exclusive --timeout 1800 -- \
  tools/test-merge-gpu.sh /path/to/build /path/to/fresh-logs --nightly
```

The nightly delegate installs the locked `nvimagecodec`, `cuda` and `test`
extras into its private environment. The nvImageCodec extra supplies nvTIFF,
nvJPEG2000 and nvCOMP. The pinned CI image caches these packages and the
fixture; local runs need those caches or network access. The full lane also
needs `gdal_translate` from GDAL 3.8.4. The CI reference owner checks its package
version against the pinned GDAL headers and records its binary identity.
The job records every
selected architecture row, per-command test selections and outcomes, SDK and
native identities, logs and JUnit under `raster-nightly-evidence`. A failed row,
required skip, zero or partial execution, or malformed report fails the job.
Independent architecture rows continue after a failed row. See the shared
[GPU nightly CI interface](../../tools/AGENTS.md#gpu-nightly-qualification) for
scheduled and explicit validation runs.

The on-demand array-contract suite checks ordinary CuPy allocation, CHW storage,
stream ordering, backing lifetimes and iterator budgets against GDAL 3.8.4.
Build with `cuda,nvtiff,nvcomp,nvjpeg2k,orthorect`, using the matching SDKs and
a CUDA-enabled cugeo-proj library. Set `CUGEO_RASTER_LIBRARY` to that build's
absolute library path and put its SDK libraries on the loader path. With CuPy
and pinned GDAL bindings in the raster uv environment, run from this directory:

```console
CUGEO_RASTER_RUN_ARRAY_CONTRACT_GPU=1 \
uv run --no-sync python ../cugeo-geometry/tools/gpu_run --exclusive --timeout 180 -- \
  uv run --no-sync python -m unittest python_tests.test_array_contract_gpu -v
```

For ordinary RPC arrays and native TIFF paths/readers/Bands, select a matching
`cuda,orthorect,nvtiff,nvcomp,nvjpeg2k` library with `CUGEO_RASTER_LIBRARY`,
its cugeo-proj CUDA provider with `CUGEO_PROJ_LIBRARY`, and the corresponding
SDK library paths. `tools/test-rpc-reproject.sh` checks complete committed
GDAL 3.8.4 RPC pixel/grid/footprint oracles, stream dependencies, retained
backings, bounded file/DEM waves and failure cleanup through GPU admission.
Set `PYTHON`, `CUDA_HOME`, `NVTIFF_ROOT` and a private `CARGO_TARGET_DIR`; the
runner reuses the selected library and compiles its native ordering observer.
Pass `--memcheck` or `--initcheck` for the same pixel/cap matrix and selected
failure/context controls under Compute Sanitizer. The normal run also checks
strict Python owner collection after a gated validity tail. Sanitizer summaries
must contain exactly one zero-error result. Numerical fixtures run without a
runtime GDAL or Rasterio dependency; their generator uses the separately selected
`CUGEO_RASTER_RPC_GDAL_PYTHON` reference interpreter.

For the native ordering invariant, build the observer below and repeat that
command with both `CUGEO_RASTER_NVTIFF_ORDER_TRACE` and `LD_PRELOAD` set to
`"$PWD/target/nvtiff-ordering-trace.so"`. The observer calls the real SDK and
CUDA APIs and checks causal stream/event dependencies around decode. This
checks the selected-stream contract even when the SDK blocks the host and
hides a missing dependency from pixel-only tests. It makes no timing claim.

```console
c++ -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC \
  -I"$CUDA_HOME/include" -I"$NVTIFF_ROOT/include" \
  tests/nvtiff_ordering_trace.cpp -ldl \
  -L"$CUDA_HOME/lib64" -L"$NVTIFF_ROOT/lib" \
  -Wl,--no-as-needed -lcudart -l:libnvtiff.so.0 \
  -o target/nvtiff-ordering-trace.so
```

`scripts/generate_benchmark_data.sh` writes generated benchmark inputs under
`benchmarks/data/generated/`, or under `CUGEO_RASTER_BENCHMARK_DATA_DIR` when
it is set.

The focused scalar JPEG2000 window qualifier needs Rasterio 1.4.4 linked to
GDAL 3.8.4, matching GDAL Python bindings and Affine 3.0.1 in the raster uv
environment. It generates independent references under `.local-evidence` and
checks the shared sampler, ordinary reads, explicit-stream ownership and typed
refusals. With the CUDA and nvJPEG2000 build environment above, run:

```console
uv run --no-sync python ../cugeo-geometry/tools/gpu_run --timeout 360 -- \
  env PYTHON=python tools/test-window-sampling.sh
```

The architecture GPU lane includes this qualifier. Missing pinned reference
dependencies produce exit 77 and an untested result.
Pass `--memcheck` or `--initcheck` to run its six memory, lifetime and error
tests under Compute Sanitizer. The seventh test checks independent progress
while another stream drains; it remains in the normal-runtime run because
instrumentation changes the observed host synchronization progress. These
sanitizer modes establish no seven-test sanitizer or full GPU-wrapper pass.

The `gpu-point-sampling` row runs the native point sampler's public TIFF and
JPEG2000 matrix through `tools/test-point-sampling.sh`. The runner acquires GPU
admission itself and accepts `--memcheck` or `--initcheck`. Its Python interpreter
must provide Rasterio 1.4.4, GDAL 3.8.4 bindings, NumPy and affine 3.0.1. With
the CUDA cugeo-proj service, matching nvTIFF/nvJPEG2000 SDK roots, and the full
native library selected by `CUGEO_RASTER_LIBRARY`, run:

```console
uv run --no-sync env PYTHON=python tools/test-point-sampling.sh
```

The runner checks reference prerequisites before acquiring the GPU or building.
Missing or mismatched prerequisites print `SKIP` and exit 77; that establishes
no GPU qualification. Rasterio's linked GDAL version is recorded separately.

The ordinary suite includes strict coordinate-owner collection and missing-device
visibility controls in `PointSamplingNormalGpu`. The sanitizer modes select
`PointSamplingGpu` for decoder, classifier, gather, stream/data lifetime,
cross-context, bounded-memory and partial-failure checks. Launch instrumentation
retains Python frames and changes child-process device visibility, so those two
normal-only controls are excluded from sanitizer counts. Run the ordinary suite
as well as the selected sanitizer mode.

The runner builds a CUDA-only library for missing-codec checks unless
`CUGEO_RASTER_POINT_NO_CODEC_LIBRARY` selects one. It builds the real SDK failure
boundary, generates independent GDAL 3.8.4 pixels and Rasterio 1.4.4 samples,
and records Rasterio's linked GDAL separately. Its temporary/native outputs
follow `CARGO_TARGET_DIR`; reference arrays follow
`CUGEO_RASTER_POINT_REFERENCE_DIR`. JPEG2000 fixtures embed GeoJP2 metadata and
disable PAM sidecars.

Host discovery always runs the point-sampling argument and native-admission
tests. Its independent oracle test runs only when
`CUGEO_RASTERIO_FILL_PYTHON` selects an interpreter with those reference
dependencies; Rasterio is not a host build prerequisite. To run that test from
the host environment with a separate reference interpreter:

```console
CUGEO_RASTERIO_FILL_PYTHON=/path/to/rasterio-1.4.4/python \
  uv run --no-sync python -m unittest python_tests.test_point_sampling -v
```

Every fixture generation checks independent analytic floor and row-edge
expectations, including in the required GPU runner. GPU pixel comparisons
preserve point and band order against the generated reference.
Missing or mismatched reference dependencies fail the selected oracle run.


To check native JP2/SAFE validity with real nvJPEG2000 decode and the shared
CUDA mask compute, set `NVJPEG2K_ROOT` and `CUDA_HOME` or `CUDA_PATH`, then run:

```console
uv run bash tools/test-jpeg2000-mask-sources.sh
```

The entry uses GPU admission and the canonical CUDA build, including the
registered shared mask kernel and production architectures. It compares original samples
and separate per-band/dataset masks against the GDAL 3.8.4 fixtures, with
selected resolutions, bounded fractional windows, integer boundless coverage,
positive strides and source closure. It checks budget and preflight refusals
before output mutation. Pass `--memcheck` or `--initcheck` for Compute Sanitizer.
This source check does not establish ordinary Python mask execution, explicit
fill or the complete output/failure lifetime contract.

The public JP2/SAFE mask check uses an own CUDA/nvJPEG2000 library and CuPy
interpreter:

```console
CUGEO_RASTER_LIBRARY=/path/to/libcugeo_raster.so \
  CUGEO_RASTERIO_FILL_PYTHON=/path/to/rasterio-1.4.4/python \
  uv run bash tools/test-jpeg2000-masks-cuda.sh
```

It runs C++ source admission, real codec decode, masks and selected pixel fill,
then Python ordinary mask reads, pixel/mask pairs, pool pressure and injected
partial-submission failure. Both consumers compare original samples and masks
separately against GDAL 3.8.4 fixtures. Retained finishing checks compare fills
with the source-built Rasterio 1.4.4/GDAL 3.8.4
[qualification reference](../docs/qualification-contract.md) and cover native and reduced windows, SAFE
nodata and caller release. Ordinary read checks cover selected
bands, fills, padded HW/CHW output, streams, whole-backing budgets and pending
retirement. The C++ consumer releases source, decoder
and caller allocation handles before observing completion. The Python native
admission check covers legacy and async CuPy allocation backings; this alone
does not qualify full mask execution with every allocator. Pass `--memcheck`
or `--initcheck` to instrument both consumers. Native nearest pixel composition
uses the retained decoder partitions for native, reduced and resized reads,
including fractional/clipped bounded windows and integer boundless padding.
Explicit counts retain native tile-grid and destination-size constraints;
codec state capacity limits concurrent decode work independently of that count.

The focused nvTIFF qualifier uses the same pinned reference environment and
shared sampling oracle. With the nvTIFF/nvCOMP build environment above, run:

```console
uv run --no-sync python ../cugeo-geometry/tools/gpu_run --timeout 360 -- \
  env PYTHON=python tools/test-nvtiff-window.sh
```

It checks the existing C3 stripped and C1 tiled profiles, scalar HW/CHW output,
fractional/clipped sampling, boundless fill, padding, validity, context,
retention, retryable close and partial submission. Its `--memcheck` and
`--initcheck` modes run those same tests under Compute Sanitizer. The architecture
GPU lane includes the normal-runtime qualifier. Missing runtime or pinned
reference dependencies produce exit 77.

The specialist RPC uncertainty qualifier runs complete independent derivative,
covariance, circular-Gaussian and typed-status cases with device arrays,
producer streams, retained owners and failure draining. Build a `cuda` raster
library against the matching CUDA cugeo-proj provider, select both DSOs with
`CUGEO_RASTER_LIBRARY` and `CUGEO_PROJ_LIBRARY`, and run
`bash tools/test-rpc-uncertainty.sh`. It acquires exclusive GPU admission before
loading CUDA. `--memcheck` and `--initcheck` instrument native C++ and Python
consumers; strict Python owner collection and the no-reference-runtime child
process run in normal runtime separately.
Missing prerequisites, empty selections, skipped selected tests and incomplete
sanitizer summaries fail qualification. The host merge suite consumes the
committed independent corpus. The reference environment supplies a checkout of
the separately provisioned reference RPC model and its full pinned revision.
Set `CUGEO_REFERENCE_REVISION` to that revision, then regenerate the corpus.
Add `--check` to recompute and verify it.

```bash
uv run --offline --no-sync python scripts/generate_rpc_uncertainty.py \
  --reference-root /path/to/reference --reference-revision "$CUGEO_REFERENCE_REVISION"
```
