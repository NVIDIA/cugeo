<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing

cugeo-proj does not accept external code contributions. There is no
contributor sign-off requirement. Ideas, bug reports and feature requests are
welcome as issues in this repository's issue tracker; the maintainers
implement the changes. The rest of this page is the maintainers' development
and acceptance guide.

The canonical operation list is `registry/operations.json`. Run the generator
after changing it; do not edit generated capability files by hand. New
operations must include their semantic contract, implementation, independent
oracle cases, invalid and boundary cases, benchmark corpus, and source attribution.

For PROJ changes, run the `proj-gpu` and Raster consumer's
`raster-gpu` suites on a GPU host, alongside `raster-host`
and `python-qualification`. The host suites check the host library and wheel.
`proj-gpu` builds a separate CUDA library and runs native harnesses, Rust device
tests, CUDA-enabled Python tests and the matched runtime-PROJ oracle. Claim a
gate pass only from the pipeline's result. Record the actual toolchain, driver,
device, and outcome for any evidence claim.

The GPU delegate is `tools/test-merge-gpu.sh <build-dir> <log-dir>`, called
under the repository's GPU admission. It builds under `<build-dir>/proj-gpu`
and writes raw logs, native executable outcomes, identity and JUnit reports
under `<log-dir>/proj-gpu-evidence`, including on failure. Unavailable hardware,
dependencies, partial native results, skipped required tests and empty or
unknown results fail the suite. The CI image supplies an isolated PROJ 9.9
runtime and builds the locked PyPROJ against it; host libraries cannot satisfy
the CUDA check. Published vertical-grid coverage remains nightly and retained
DEM coverage remains on demand; the delegate names these exclusions in its
identity record.

The candidate-grid guard
`python_tests/test_plan_per_point.py::TestPlanPerPoint::test_candidates_needing_absent_grids_are_untested`
is nightly with the fixture-heavy grid checks. Merge deselects that exact
node; the other core oracle tests remain required, and any selected skip or
failure fails the suite. Identity and report output name the node and tier.

A PROJ-only change builds no geometry native tree.

The Rust registry types own field names. After changing a contract struct,
export its compiled Serde field schema before regenerating capabilities:

```bash
cargo run --locked --bin cugeo-proj-contract-fields > registry/contract-fields.json
uv run python tools/generate.py
```

Python validators consume that export; the Rust registry tests reject a stale
export. Shared semantic controls in `tests/fixtures/coordinate-contract-controls.json`
run through both validators. They check metadata and provenance, not numerical
agreement or computational acceptance of coordinates.

## Routine development checks

These checks are the normal edit/test loop. They do not regenerate release
evidence or run the exhaustive performance matrices.

CPU-only development requires Rust 1.85.1, Python 3.11 or newer, and PROJ 9.4
or newer at runtime. On Debian/Ubuntu, the unversioned PROJ development symlink
is optional because `build.rs` also detects the versioned runtime library.

Some profiles require PROJ 9.8.0 or newer. With an older runtime PROJ, the GPU
harnesses report those profiles as `UNTESTED`. To use another PROJ, set
`PROJ_LIB_DIR` to its library directory before every build. `build.rs` links
that directory and embeds it as the runtime search path of `libcugeo_proj`. Build
PROJ against the system SQLite, TIFF, and curl libraries. A conda PROJ loads a
newer OpenSSL than the system Python accepts, so the Python tests fail with it.

```bash
cmake -S proj-9.8.1 -B proj-9.8.1-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/opt/proj-9.8.1" -DBUILD_TESTING=OFF
cmake --build proj-9.8.1-build -j
cmake --install proj-9.8.1-build
export PROJ_LIB_DIR="$HOME/.local/opt/proj-9.8.1/lib"
```

The PROJ build needs the `sqlite3` command-line program. Set `EXE_SQLITE3` when
it is not on `PATH`.

Operation resolution and host 3D execution read GeoTIFF grids through PROJ.
PROJ therefore needs TIFF support, which `ENABLE_TIFF` enables by default.
The host execution tests write small synthetic GeoTIFF grids, so a PROJ without
TIFF support fails them. `tools/test-native.sh` runs the C resolution test.

cugeo-proj also decodes grids for device execution with libtiff 4.5.1 or newer.
`build.rs` finds libtiff through `pkg-config libtiff-4`. To use another
libtiff, set `TIFF_LIB_DIR` to its library directory before every build. Use
the same libtiff that PROJ links, because both share one process.

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo build --locked --lib
python3 tools/generate.py --check
python3 tools/qa_matrix.py --through implementation
CUGEO_PROJ_LIBRARY=target/debug/libcugeo_proj.so \
  uv run --no-sync python -m pytest -q python_tests
./tools/test-native.sh
```

`tools/test-native.sh` and `tools/test-cpp.sh` use `CXX` (default `c++`)
with `CXXFLAGS` for the primary C++ compiler. `test-cpp.sh` also checks
`CLANGXX` (default `clang++`) with `CLANGXXFLAGS`. Each compiler variable
names one executable; paths may contain spaces. Flags are whitespace-separated
arguments, without shell quoting or expansion. The primary compiler also
builds the C++ example, sanitizer consumer and relocated CMake consumer.
An unavailable primary or explicitly configured secondary compiler fails the
runner; an absent default `clang++` is reported as `UNTESTED`.

For a versioned Clang that needs a particular GCC installation:

```bash
CXX=/usr/bin/g++ CLANGXX=/usr/bin/clang++-18 \
CLANGXXFLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 \
  ./tools/test-native.sh
```

The Python test command selects the Cargo build explicitly. Adjust the library
path when setting `CARGO_TARGET_DIR`. An editable install otherwise uses its
installed native payload; `uv sync --extra test --reinstall-package cugeo-proj`
rebuilds that payload after Rust changes.

For an on-demand check of uv's source-wheel cache, run
`uv run --no-project python tools/test_uv_cache.py`. It builds in temporary
environments and checks Python and Rust source edits against the cached wheel.

`tools/verify.py` runs the same checks as explicit local lanes. It writes a machine-local result under `.local-evidence/` and
does not make a Continuous Integration (CI) or release claim:

```bash
python3 tools/verify.py host
python3 tools/verify.py gpu
python3 tools/verify.py usd
python3 tools/verify.py packaging
python3 tools/verify.py all
```

The host lane uses a clean temporary Cargo target directory. Optional lanes
report `UNTESTED` when their hardware or pinned dependencies are unavailable.
The host and GPU lanes run a separate `proj-oracle` step that requires the
oracle. It runs `python_tests/test_srid_routes.py`,
`python_tests/test_plan_per_point.py` and `python_tests/test_utm_domain.py`,
which grade rows against PyPROJ and require PyPROJ to link the library's PROJ
release. The step runs under the interpreter `CUGEO_PROJ_ORACLE_PYTHON` names,
by default `.venv/bin/python`, and reports the lane `UNTESTED` when that
interpreter's `pyproj` is missing or links another PROJ release than the
library. `verify.py` exits 0 only when every selected lane passed, 1 when one
failed, and 78 otherwise.

The repository's merge gate runs `tools/test-merge-host.sh <build-dir>
<log-dir>` in its `raster-host` suite. It builds the library without CUDA under
`<build-dir>/proj-host` and runs the public C rectangle checks against that
release library. It syncs the `test` extra into an environment there, runs
`tools/generate.py --check`, and runs `python_tests` without the PyPROJ oracle
tests that `tools/verify.py` lists, writing
`<log-dir>/proj-host-evidence/pytest.junit.xml`. The remaining tests still
compare with PyPROJ but pass whichever PROJ release PyPROJ links. The script
exits 1 when a C check fails, the generated files are stale, a Python test
fails, or no Python test passed. The C output is retained in
`<log-dir>/proj-host-evidence/native-rectangle.log`. It runs no GPU or
`proj-oracle` check.

Capture a comparison snapshot of the current build after building the host library:

```bash
CUDACXX=/usr/local/cuda/bin/nvcc cargo build --locked --features cuda
python3 tools/refactor_baseline.py
```

The snapshot is written under `.baselines/`. It records capabilities, plan
explanations, public Python imports, exported C symbols, and bit-level host
coordinate, status, validity, and quiet-NaN fingerprints. Prepared CUDA
explanations are recorded only when a live CUDA lane is available.

The optional OpenUSD adapter has a separate dependency and build lane. After
provisioning the pinned OpenUSD Exchange SDK as described in
[`docs/usd-adapter.md`](docs/usd-adapter.md), run:

```bash
PATH="$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin:$PATH" \
  cargo build --locked --release
cmake -S integrations/usd -B build/usd-u0 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUGEO_PROJ_USD_ENABLE_CUDA=OFF
cmake --build build/usd-u0 --parallel
ctest --test-dir build/usd-u0 --output-on-failure
```

This lane is not part of the default package build. It proves native linkage,
USDC save/reopen behavior, and `usdchecker` validation for the exact configured
Exchange/OpenUSD distribution; it makes no CUDA packing or performance claim.

After a CUDA change to the optional adapter, build cugeo-proj with its CUDA feature
and select the local GPU architecture explicitly:

```bash
PATH="$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin:$PATH" \
CUGEO_PROJ_CUDA_ARCHS=89 \
CUDACXX=/usr/local/cuda/bin/nvcc \
  cargo build --locked --release --features cuda
cmake -S integrations/usd -B build/usd-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/usd-cuda --parallel
ctest --test-dir build/usd-cuda --output-on-failure
```

The device export and checker tests return skip code 77 when no CUDA device is
available. A skipped run is untested, not passing evidence. Run the resulting
device exporter under Compute Sanitizer on the same live-GPU lane before
reviewing changes to compaction, packing, streams, or pinned-array ownership.

For CUDA changes, run the native harnesses. `tools/test-gpu.sh` builds for the
local GPU's architecture, read from `nvidia-smi`, unless `CUGEO_PROJ_CUDA_ARCHS`
is set; with no compute capability it builds the default architectures and says
so:

```bash
CUDACXX=/usr/local/cuda/bin/nvcc ./tools/test-gpu.sh
```

This is the routine GPU development gate. It exercises public execution,
projection surfaces, Helmert/frame composition, Arrow Device integration,
statuses, streams, and lifetimes without running performance sampling. After
changing projection mathematics, add a focused independent-oracle check for
the affected profile; a dirty development record is diagnostic and cannot be
promoted. The registered UTM mathematical regression compares both coefficient
providers with the runtime PROJ, including bisected forward cutoff neighbors.
The host qualifier selects `UtmProfile::current()` once and passes that profile
to `utm_forward` and `utm_inverse`. Its record names the candidate profile and
the loaded PROJ runtime. The helpers are PROJ-derived candidates; each plan's
independently linked runtime PROJ supplies the reference results.
The public regression can also sample a synthetic 201×201 projected rectangle
around the reported off-zone overlap coordinate. It does not read a Sentinel
product:

```bash
target/debug/cugeo_proj_utm_domain --rectangle
```

For broad fixed-seed sampling or concentrated singularity stress, run the
mathematical regression on demand:

```bash
target/debug/cugeo_proj_utm_numerics 100000
target/debug/cugeo_proj_utm_numerics --dense 1000000
```

These checks grade every sampled success against the one-micrometre bound, and
forward rows beyond `1e8` metres of northing against the UTM exception in
[coordinate acceptance](docs/operations.md#coordinate-acceptance-and-numerical-agreement);
finite sampling does not prove agreement for every representable input. The
summary ends with the row that sets each direction's maximum: its zone,
coefficient mode, arithmetic profile, hexadecimal input, PROJ and cuGeo
outputs, error in metres, and whether the row lies beyond `1e8` metres of
northing.

The same registered harness also runs the portable retained inverse controls:
50 EPSG:32613 → EPSG:4326 rows in traditional x/y order, with 47 successful
coordinates and three rejected inputs, through both coefficient providers.
`--retained` runs only those controls and emits their coordinates and statuses.
It needs no DEM and checks one-micrometre horizontal agreement against the
linked runtime PROJ, signed zeros, statuses and rejected-row quiet NaNs
separately. With PROJ 9.4.0 it also verifies the saved oracle coordinates:
exactly on x86-64, where they were captured, and within one micrometre on
other platforms, whose libm rounds PROJ's results differently. Other runtime
profiles query their own reference coordinates.

An on-demand composition check samples the resulting coordinates in external
SRTM HGT rasters. Its inputs, resource basenames/SHA256 digests and interpolation
contract are in `tests/fixtures/utm_retained_inputs.json`. The generated
`utm_retained.json` records the independent PROJ 9.4.0/GDAL 3.8.4 coordinates
and Float32 height cells. GDAL builds the listed HGT mosaic in the recorded
order; heights are EGM96 orthometric metres. Binary64 pixel-centre coordinates
select four finite, non-nodata neighbors for bilinear cardinal-tent
interpolation. Exact rational weights certify each expected nearest-even
Float32 rounding cell. Runtime sampling uses the CuPy interpolation provider
also used by the raster geometry oracle. The comparison retains all 24
covered heights and 26 unavailable queries for each coefficient provider.
This finite composition regression adds no public all-input height guarantee.

Build the registered harnesses with `tools/test-gpu.sh` under GPU admission
as above. With the matching reference runtime, GDAL Python bindings, CuPy
and the six externally supplied HGT files, run from this library directory:

```bash
uv run ../cugeo-geometry/tools/gpu_run --exclusive -- \
  timeout 300 target/debug/cugeo_proj_utm_numerics --retained
uv run ../cugeo-geometry/tools/gpu_run --exclusive -- \
  timeout 300 python -m tools.cugeo_proj_dev.qualification.utm_retained check \
  --harness target/debug/cugeo_proj_utm_numerics --dem-directory /path/to/hgt
```

The resource command prints `SKIP` and exits 77 for missing external resources
or capabilities. Wrong HGT hashes, corrupt/unknown/empty fixtures, missing
comparisons and numerical disagreements fail with exit 1. A qualified height
pass requires the pinned 9.4.0 runtime and arithmetic profile; a newer runtime
must not reuse those height expectations. The optional pytest registration
uses `CUGEO_PROJ_UTM_DEM_DIRECTORY` and `CUGEO_PROJ_UTM_NUMERICS` for these two
explicit paths and requires the same GPU admission.

To reproduce the independent fixture without reading candidate outputs:

```bash
uv run python -m tools.cugeo_proj_dev.qualification.utm_retained generate \
  --dem-directory /path/to/hgt --check
uv run python tools/generate.py --check
```

For a development qualification record, run:

```bash
CUGEO_PROJ_LIBRARY=target/debug/libcugeo_proj.so PYTHONPATH=. \
  python3 tools/qualify_native_profiles.py \
  --profiles wgs84-utm-zone31-north \
  --random-rows 256 \
  --output /tmp/cugeo-proj-dev-qualification.json
```

The default CUDA build emits `sm_75`, `sm_89`, `sm_90`, and `sm_100` SASS plus
a `compute_75` PTX fallback. `sm_100` needs CUDA 12.8 or newer. An older
toolkit omits unsupported default targets and reports the omission. For a
focused local build, set an ordered architecture list such as
`CUGEO_PROJ_CUDA_ARCHS=89`; PTX is emitted for the first listed architecture.

`tools/test-gpu.sh` builds the CUDA backend and compiles the CUDA C and Arrow
Device harnesses for the local device architecture. It then runs every harness
and the Rust tests that need a device, which a plain `cargo test` reports as
ignored, and prints a `GPU RESULT` line. Its exit status is:

- 0 when every case passed.
- 1 when a harness or a Rust device test failed, or a listed Rust device test
  did not run.
- 77 when the driver or device is missing. The result is `UNTESTED`.
- 78 when every run case passed and some cases printed `UNTESTED:`. The result
  is `PARTIAL`. A runtime PROJ older than a profile requires causes this status.

The script does not qualify the backend at status 77 or 78.

`tools/test-device-api.sh` checks the experimental C++ device API. It builds
the CUDA library and compiles the C and C++ header consumers. It runs the
descriptor host test, the installed device consumer and the fused
`experiments/cpp-device-utm` runner. It finds the CUDA compiler through
`CUDACXX`, then `PATH`, then `/usr/local/cuda-13.1/bin/nvcc`. Its exit status
is:

- 0 when every check ran and passed.
- 77 when no CUDA compiler or no CUDA device is available. The script prints a
  `SKIP` line with the reason. The result is `UNTESTED`, not a pass.
- Any other status when a build or check failed.

The host lane runs the Python tests against its own host-only library. Python
CUDA tests report `UNTESTED` as skipped against that library. The GPU lane runs
the Python tests against `target/debug/libcugeo_proj.so` with
`CUGEO_PROJ_REQUIRE_CUDA_TESTS=1`. In that mode a host-only library fails the
CUDA tests.

## Published vertical grids

`python_tests/test_real_vertical_grids.py` checks vertical routes on the
published geoid grids. Its tier is nightly, on a GPU lane. It transforms
100,000 random rows in each direction on the host and on the device. It
compares every row with the runtime PROJ that the library links. Coordinates
must agree within one micrometre. Row statuses and failure causes must be equal.

The test reads these PROJ-data grid files:

| File | Model | Routes |
| --- | --- | --- |
| `us_nga_egm96_15.tif` | EGM96 | `EPSG:4326+5773` and `EPSG:4979` |
| `us_nga_egm08_25.tif` | EGM2008 | `EPSG:4326+3855` and `EPSG:4979` |
| `us_noaa_g2018u0.tif` | GEOID18 | `EPSG:6318+5703` and `EPSG:6319` or `EPSG:9754` |

The repository does not hold the grids, and the test downloads nothing.
`CUGEO_PROJ_RESOURCE_DIRECTORY` names a directory that holds them. Take them
from a PROJ-data package or from `https://cdn.proj.org/`. When the variable is
unset or a grid is absent, the test prints `UNTESTED:` with the grid name. It
then skips the routes of that grid. The required nightly delegate reports
those skips as unsuccessful qualification.

`config/nightly-grids.json` pins the official PROJ-data file sizes, SHA256
hashes and provenance. Regenerate it with
`uv run --no-project python tools/cugeo_proj_dev/qa/grids.py pin /path/to/files.geojson`
using the official PROJ-data inventory; the generator reads the test's declared
grid cases and downloads nothing. The CI image provisions those exact files with
`tools/cugeo_proj_dev/qa/grids.py fetch`; nightly uses `check` before running
the original grid tests. To provision the same published files locally:

```bash
uv run --no-project python tools/cugeo_proj_dev/qa/grids.py fetch /path/to/proj-data
```

The fetcher uses the official OSGeo PROJ-data repository and verifies every
file before publishing it. It downloads no candidate-region grids. A missing
regional grid remains visible in the separate candidate-grid guard.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
CUGEO_PROJ_RESOURCE_DIRECTORY=/path/to/proj-data CUGEO_PROJ_REQUIRE_CUDA_TESTS=1 \
  .venv/bin/python -m pytest -q -rs python_tests/test_real_vertical_grids.py
```

## Expanded CUDA review

Run Compute Sanitizer when a change affects kernels, buffers, streams,
completion handling, or ownership. It is broader and slower than the routine
development gate, but it does not run the release performance matrices.
Build the harnesses with `tools/test-gpu.sh`, then run:

```bash
uv run python -m tools.cugeo_proj_dev.qa.memcheck
```

The lane runs every harness that `tools/test-gpu.sh` builds, in two passes:

- The reporting pass runs each harness with
  `CUGEO_PROJ_TEST_CUDA_API_ERROR_PROBES=skip`. Compute Sanitizer reports
  memory errors and CUDA API errors. Any report fails the lane.
- The probe pass reruns each harness that skipped probes, with its probes
  enabled and `--report-api-errors no`. A probe provokes a CUDA API error on
  purpose and checks how cugeo-proj classifies it. Compute Sanitizer still
  reports memory errors in this pass. The pass must run exactly the probes that
  the reporting pass skipped.

Before the harnesses, the lane runs `tests/sanitizer_controls.cu`, which
`tools/test-gpu.sh` builds, with the options of each pass. The program uses
only the CUDA runtime and driver. Its clean mode must report no error in either
pass. A kernel write past its allocation must be reported in both passes. An
oversized block launch outside any probe must be reported in the reporting
pass and not in the probe pass. A control that memcheck decides otherwise
fails the lane, as does a missing control binary.

The lane prints a `MEMCHECK RESULT` line. Its exit status is 0 when both
passes passed, 1 when a pass failed or printed output the lane does not
recognize, and 77 when a harness found no CUDA device. Use `--sanitizer` for a
Compute Sanitizer other than `/usr/local/cuda/bin/compute-sanitizer`, and
`--harness` to run selected harnesses. The ordinary GPU run leaves
`CUGEO_PROJ_TEST_CUDA_API_ERROR_PROBES` unset and runs every probe.

## Existing-shape comparison

Compare a candidate build with a frozen artifact when a change affects an
existing execution shape. The frozen artifact directory holds a release
`libcugeo_proj.so` and a copy of the `cugeo.proj` package from one commit. It lives
under the ignored `.baselines/` directory.

Freeze an artifact once, then record its shapes:

```bash
PYTHONPATH=. .venv/bin/python -m tools.cugeo_proj_dev.evidence.shape_baseline \
  --baseline-dir .baselines/<name> --output .baselines/<name>/frozen.json \
  freeze --library <release-build>/libcugeo_proj.so
PYTHONPATH=. .venv/bin/python -m tools.cugeo_proj_dev.evidence.shape_baseline \
  --baseline-dir .baselines/<name> --output .baselines/<name>/shapes.json record
```

The shape inventory comes from `registry/operations.json`. Each record holds
explain identities, output digests for contiguous, validity, and strided
layouts, and counts of CUDA runtime calls made by `libcugeo_proj` during enqueue
and completion. A preloaded counter library supplies the call counts.

Run the deterministic check against the working-tree release build. The check
reports only a `proj` difference when the record and the candidate use
different runtime PROJ versions or databases. Record the baseline again with
the candidate's PROJ in that case.

Run the check:

```bash
PYTHONPATH=. .venv/bin/python -m tools.cugeo_proj_dev.evidence.shape_baseline \
  --baseline-dir .baselines/<name> --output .local-evidence/shape-check.json check
```

Run the timing gate at an increment boundary or after a compiled-resource
change:

```bash
PYTHONPATH=. .venv/bin/python -m tools.cugeo_proj_dev.evidence.shape_baseline \
  --baseline-dir .baselines/<name> --output .local-evidence/shape-timing.json time
```

Timing loads both builds in one process. It interleaves 5 warmup pairs and 21
sample pairs per shape with CUDA events on one stream. A shape passes when the
candidate median is at most 1.05 times the baseline median. A failing shape is
repeated once with 51 pairs. Use `--shape <substring>` to limit either command.

Options after `time` select what a measurement covers:

- `--rows N` sets the rows per call. Repeat it to time several sizes. The
  default is 1,048,576.
- `--boundary` selects the timed interval. Repeat it to time several:
  - `adapter` (the default) places CUDA events around the Python adapter
    enqueue.
  - `device-ready` queues enqueues behind a spin kernel, so the events hold
    device work and device-side launch gaps only. Small batches repeat the
    enqueue a power-of-two number of times, until the faster side's median
    chunk reaches 0.5 ms. The output keeps every calibration attempt, and
    samples are per enqueue.
  - `caller` takes the wall time of host-to-device copies, the transform and
    device-to-host copies.
  - `planning` takes the wall time to construct a transformer and complete
    its first execution.
- `--validity` passes an input validity bitmap with every seventh row null.
  The adapter then requests output validity.
- `--warmup-pairs` and `--sample-pairs` set the pair counts and disable the
  retry. Every warmup and sample is kept in the output.
- `--no-host-proj` skips the host PROJ timing.

## Full release acceptance

The remaining commands in this section are manual release gates. Run them only
from an exact clean commit on a dedicated GPU lane. They deliberately favor
coverage and statistically robust tail measurements over development-loop
latency; they are not required for ordinary local changes.

Qualify all registry profiles against an independent pyproj/PROJ oracle on a
live CUDA device. The output retains explicit unsupported records and does not
promote registry status by itself:

```bash
CUGEO_PROJ_CUDA_ARCHS=89 CUDACXX=/usr/local/cuda/bin/nvcc \
  cargo build --release --locked --features cuda
CUGEO_PROJ_LIBRARY=target/release/libcugeo_proj.so PYTHONPATH=. \
  python3 tools/qualify_native_profiles.py \
  --output .local-evidence/native-profiles.json

# Public 3D/4D Helmert profiles and the typed Qatar frame graph.
CUGEO_PROJ_LIBRARY=target/release/libcugeo_proj.so PYTHONPATH=. \
  python3 tools/qualify_helmert.py \
  --random-rows 256 \
  --output .local-evidence/helmert-qualification.json

# Public geographic/geocentric and explicit height-zero surface profiles.
# This runner requires at least 100,000 random rows per profile/direction.
PYTHONPATH=. python3 tools/qualify_geocentric.py \
  --library target/release/libcugeo_proj.so \
  --output .local-evidence/geocentric-qualification.json
```

During development, `--preflight` executes the same live corpus on a dirty
tree but prints an explicitly non-qualifying result and never writes an
evidence file. Omitting it retains the clean-tree requirement above.

Bounded-solver iteration and fallback evidence uses a separate diagnostic
artifact. The feature adds private counters and forced iteration caps; it is
absent from ordinary `cuda` builds and is not part of the public ABI:

```bash
CARGO_TARGET_DIR=/tmp/cugeo-proj-telemetry \
CUGEO_PROJ_CUDA_ARCHS=89 CUDACXX=/usr/local/cuda/bin/nvcc \
  cargo build --locked --release --features qualification-telemetry
PYTHONPATH=. python3 tools/qualify_solver_telemetry.py \
  --library /tmp/cugeo-proj-telemetry/release/libcugeo_proj.so \
  --output .local-evidence/solver-telemetry-sm89.json
```

The runner reuses the independent-oracle hard-case corpus for ordinary
iteration/fallback distributions. It then applies zero- and one-iteration
caps and requires the public enqueue path to return `NUMERICAL_FAILURE` with
quiet-NaN ordinates. Run it only on a dedicated local GPU lane.

Use `--strict-all` only when every registry entry is expected to be executable;
the four documented compatibility dispositions otherwise make that mode fail
by design. `tools/qualify_cuda_cylindrical.py` remains available as a focused
cylindrical check.

Performance work should use a benchmark matching the public execution boundary
being optimized, with device-resident input and preallocated output where
applicable. Record the exact commit, build flags, CUDA runtime, device, corpus,
warmups, and raw samples. External implementations such as PROJ or RAPIDS
cuProj may be reported as contextual comparisons, but they are not a release
qualification dependency.

Measure the supported host concurrency ownership patterns with:

```bash
CUGEO_PROJ_LIBRARY=target/release/libcugeo_proj.so PYTHONPATH=. \
  .venv/bin/python tools/benchmark_host_concurrency.py
```

The command writes ignored development evidence to
`.local-evidence/host-proj-concurrency.json`.

Collect preparation latency and compiled CUDA resources as a separate,
source-bound companion record. Pass the archive and object directory emitted
by the same release build; the collector verifies that every production CUDA C
manifest is covered, that each object is byte-identical to its archive member,
and that every configured SASS architecture plus the PTX fallback is present.
The live preparation run uses fresh processes with eager CUDA module loading
and retains context, module-load, plan, prepare, and workspace samples
separately from steady-state timing:

```bash
CUGEO_PROJ_CUDA_ARCHS=89 CUDACXX=/usr/local/cuda/bin/nvcc \
  python3 tools/collect_cuda_build_evidence.py \
  --library target/release/libcugeo_proj.so \
  --archive target/release/build/cugeo-proj-<build-id>/out/libcugeo_proj_cuda.a \
  --object-dir target/release/build/cugeo-proj-<build-id>/out \
  --measure-preparation \
  --preparation-warmups 5 \
  --preparation-samples 21 \
  --output .local-evidence/cuda-build-sm89.json
```

Resource inspection itself does not require a device. Omitting
`--measure-preparation` emits a non-passing resources-only diagnostic record;
it cannot support a release qualification claim.

Keep locally generated evidence out of git. Validate each record against its
checked-in Draft 2020-12 schema. Release review must bind numerical evidence,
build evidence, compiled resources, and the tested library to the same source
identity. Experimental alternative implementations remain diagnostic until
they have their own numerical evidence.

Build a CPU wheel in its own output directory and verify a clean install without
the Rust device toolchain. Use a separate output directory for a CUDA wheel
because both variants have the same distribution filename. The smoke
check calls `capabilities()` so it loads the packaged native library rather than
stopping after the lazy Python import:

```bash
python3 -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist/cpu
python3 -m venv /tmp/cugeo-proj-wheel-test
/tmp/cugeo-proj-wheel-test/bin/pip install dist/cpu/cugeo_proj-*.whl
/tmp/cugeo-proj-wheel-test/bin/pip check
/tmp/cugeo-proj-wheel-test/bin/python -c 'import cugeo.proj; assert cugeo.proj.__version__ == "0.1.0"; assert cugeo.proj.capabilities()["schema_version"] == 4'
```

Generate an evidence record and run the named CPU benchmark:

```bash
cargo run --locked --bin cugeo-proj-qualify -- .local-evidence/cpu.json
cargo run --release --locked --bin cugeo-proj-bench -- representative 1000000
cargo run --release --locked --bin cugeo-proj-bench -- adversarial 1000000
```

The experimental Rust SIMT backend has an independent pinned toolchain and
build procedure under `experiments/rust-simt`; it is not needed to build
packages or use the host surface. Its benchmark-adapter protocol has
CPU-only parsing, validation, and raw-file serialization tests. They compile
the experiment without creating a CUDA context:

```bash
cd experiments/rust-simt
cargo test --offline --locked
```

See [`docs/rust-simt-adapter.md`](docs/rust-simt-adapter.md) for the live
adapter request, response, timing, and file contracts. Do not treat the
CPU-only test as GPU execution or qualification.

## CRS reference observations

`python_tests/test_crs.py`, `tests/crs.rs` and `tests/native_crs.c` compare
public CRS results with direct calls to linked runtime PROJ. The native
script runs the C test both with its database and in an empty database search
directory. `python_tests/test_crs_rasterio.py` compares the finite public
subset with generated Rasterio observations. These are host checks; they
establish no CUDA or raster file qualification.

Generate the Rasterio observations in a separate environment using the pinned
Rasterio 1.4.3 CPython 3.12 Linux x86-64 wheel and source archive from
[PyPI](https://pypi.org/project/rasterio/1.4.3/#files). Keep those artifacts
outside tracked files. Install the wheel in `target/rasterio-oracle` and run:

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
uv venv --python 3.12 target/rasterio-oracle
uv pip install --python target/rasterio-oracle/bin/python /path/to/rasterio-1.4.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
uv run --no-project --python target/rasterio-oracle/bin/python python tools/crs_rasterio_oracle.py \
  --wheel /path/to/rasterio-1.4.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
  --source /path/to/rasterio-1.4.3.tar.gz
```

Repeat the last command with `--check` to verify the fixture. The generator
checks pinned artifact hashes and installed native/database bytes. It records
the source tag, CRS source digest, wheel digest, native members, GDAL/PROJ
versions and database identity. Empty populations, missing inputs or changed
identities fail. Rasterio remains an oracle dependency in that isolated
environment; it is not a cugeo-proj runtime dependency.
