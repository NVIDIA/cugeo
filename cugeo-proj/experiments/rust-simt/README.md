<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust SIMT experiment

This standalone crate pins cuda-oxide commit
`6abfaa091e29a6275c1943895bfbc97efa306e98`, its required
`nightly-2026-08-28` toolchain, `cuda-core` 0.3.1, and `libm` 0.2.15. It contains
an independently written Karney order-6 forward lane and a
Poder/Engsager order-6 Clenshaw forward/inverse implementation. Each operation
is exposed as a `#[device]` function and called by a bulk kernel, demonstrating
caller-kernel composition inside the same compiled device module.

The crate also contains an experimental cylindrical family for Web Mercator,
ellipsoidal Mercator variants A and B, and ellipsoidal Equidistant Cylindrical.
It also contains a general Transverse Mercator family for the three registered
metre, United States survey foot, and international foot profiles. These
families are joined by the CUDA-backed Lambert Conformal Conic and Polar
Stereographic profiles. The spherical Orthographic, Gnomonic, and Azimuthal
Equidistant profiles are included too. Sinusoidal and Robinson share another
experimental module. The CUDA-backed Albers, Cylindrical Equal Area, and
Lambert Azimuthal Equal Area profiles share an equal-area module. These
are joined by Equal Earth, Mollweide, Eckert IV, Eckert VI, and Natural Earth
in the experimental world module. Hotine Oblique Mercator, Krovak, and
Geostationary Satellite View share an experimental specialized module. These
are joined by Oblique Stereographic and Winkel Tripel in the experimental
repair module. These
projection families are joined by experimental Geocentric conversion, four
Helmert profiles, and the registered Qatar Grid to UTM zone 39N frame
composition. The three-dimensional kernels use typed fp64 parameter packets.
The two dynamic Helmert profiles accept fixed or per-row epochs. The frame
kernel composes device-callable Transverse Mercator, Helmert, and UTM stages in
one launch. The projection families consume the canonical cugeo-proj plan wire
through an opt-in experimental Rust feature. The coordinate-operation kernels
use exact typed parameters from the canonical registry. The regular cugeo-proj
build does not expose or compile this feature.

The Clenshaw artifact also has an experimental compatibility kernel that
consumes a private, by-value lowering of `cugeo_proj_transform_io` ABI 2. The shim
keeps the public C API unchanged while covering strided AoS, exact in-place
operation, sliced input/output validity, row statuses, and a caller-selected
non-default stream. The regular package does not select or ship this backend.

The binary also has a file-based benchmark adapter for all current Rust SIMT
kernels. It consumes external raw little-endian fp64 coordinate files and
either a registered source and target CRS or a registered coordinate-operation
profile. One invocation
retains its context, module, and buffers across a fixed first-call, warmup, and
two-sample schedule, returning helper-owned CUDA-event durations plus final
coordinate and status files. The canonical request and response contract is
[`../../docs/rust-simt-adapter.md`](../../docs/rust-simt-adapter.md). Calling
the binary without arguments runs the exhaustive mode described below.

Install `cargo-oxide` at the pinned commit. It needs no root access; it uses
the `llc` of the pinned toolchain's `llvm-tools` component:

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
cargo +nightly-2026-08-28 install --git https://github.com/NVlabs/cuda-oxide.git \
  --rev 6abfaa091e29a6275c1943895bfbc97efa306e98 cargo-oxide
```

Then run:

```bash
cd experiments/rust-simt
CUDA_OXIDE_DEBUG=off \
  cargo oxide build --arch sm_89 -- --offline --locked --release
CUGEO_PROJ_RUST_SIMT_OUTPUT=/tmp/cugeo-proj-rust-simt-run.json \
  target/release/cugeo-proj-rust-simt
cargo oxide build --lineinfo --arch sm_89 -- --offline --locked --release
/usr/local/cuda/bin/compute-sanitizer --tool memcheck \
  target/release/cugeo-proj-rust-simt
CUDA_OXIDE_DEBUG=off \
  cargo oxide build --arch sm_89 -- --offline --locked --release
/usr/local/cuda/bin/ptxas --gpu-name sm_89 --verbose \
  *.ptx --output-file /tmp/cugeo-proj-rust-simt.cubin
```

Run the commands from this crate directory: invoking `cargo-oxide` from the
repository root selects the main workspace instead. `run` and `sanitize` build
the release profile themselves but cannot forward `--locked` to Cargo. The
sequence above therefore runs the exact binary produced by each locked build.
The line-table build gives Compute Sanitizer source locations and replaces the
generated PTX, so the explicit `CUDA_OXIDE_DEBUG=off` locked build after it
restores the release PTX before `ptxas` resource inspection. If
the root `cugeo-proj` package version changes, refresh this crate's path-dependency
entry once with `cargo update --offline -p cugeo-proj`, review `Cargo.lock`, and
then resume locked builds.

Protocol parsing, validation, and raw-file serialization have CPU-only tests;
they compile the experiment but do not create a CUDA context:

```bash
cargo test --offline --locked
```

The on-demand device arithmetic tests compare FP64 rounding with host libm
and longitude-family kernels with directly linked runtime PROJ. The exhaustive
UTM corpus compares with host `cugeo_proj::Plan`, including its domain guards
and snapping. These checks do not run benchmarks:

```bash
../../../cugeo-geometry/tools/gpu_run --timeout 600 -- \
  env CUDA_OXIDE_DEBUG=off CARGO_BUILD_JOBS=8 \
  cargo oxide test --arch sm_89 -- --offline --locked --release \
    --features device-tests -- \
    --ignored device_tests:: --nocapture --test-threads=1
CARGO_TARGET_DIR="$(mktemp -d /tmp/cugeo-proj-rust-simt-release.XXXXXX)" \
CUDA_OXIDE_DEBUG=off CARGO_BUILD_JOBS=8 \
  cargo oxide build --arch sm_89 -- --offline --locked --release
```

The test build replaces generated PTX with a module containing a test kernel.
Use a fresh release target directory for the next release build: a cached
Cargo build can leave the test PTX in place.

After a release build, a live adapter request runs as:

```bash
target/release/cugeo-proj-rust-simt adapter \
  /tmp/cugeo-proj-rust-simt-request.json \
  /tmp/cugeo-proj-rust-simt-response.json
```

The live command requires a CUDA device and is not part of the CPU-only test.

Compare the adapter's fixed-UTM file protocol with the independently linked
runtime PROJ using the on-demand regression. Select the same PROJ release for
the runner and PyPROJ. Set `LD_LIBRARY_PATH` for the runner when selecting a
non-system PROJ: the library's build search path does not select the library
loaded by a dependent executable. The response reports its actual
`backend.proj_version`; the test requires it to match the oracle and
`--proj-version`. The cases
cover all zones, hemispheres and directions, with numeric, status and NaN
checks kept separate:

```bash
LD_LIBRARY_PATH=/path/to/proj/lib PYTHONPATH=../.. \
uv run --project ../.. python test_utm_adapter.py \
  --runner target/release/cugeo-proj-rust-simt --proj-version 9.9.0
```

The run checks all-zone bidirectional correctness and row status against host
PROJ, exercises the ABI compatibility shape, then benchmarks one million
device-resident rows with preallocated buffers. When
`CUGEO_PROJ_RUST_SIMT_OUTPUT` is set, it writes the raw 101-sample CUDA-event
series and correctness maxima as `cugeo.proj.rust-simt-run.v1` JSON. The
benchmark is not an interleaved A/B measurement against the CUDA C kernels.

The entire crate is experimental. It is a fast-moving CUDA Oxide implementation
surface rather than a production-integration candidate. Individual kernels can
accumulate correctness and performance results without changing that status.
The PTX targets `sm_89`; CUDA 12, `sm_75`, and other GPUs are untested.
