<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Building and developing cugeo-geometry-velox

## Velox-cuDF extension build

The targets exercise device spatial joins, row-preserving spatial functions,
typed plan insertion and Parquet composition with ordinary GPU operators.
`cugeo_geometry_velox_cudf_smoke` checks the ordinary extension boundary independently.
The adapter's ctest entries (`CMakeLists.txt`) are its tested scope.

Use a single installed cuDF/RMM/CCCL closure whose libcudf is built from the
cuDF base and patch series in [`patches/manifest.json`](patches/manifest.json).
The base tree is cuDF at the manifest's commit with the manifest's
`base_patch_ids` applied, as in
[the patched libcudf build](../cudf/patches/build-patched-libcudf.md#3-apply-the-seven-patches);
`tools/prepare-velox.py cudf --source <tree>/cudf` applies the series
and writes `<tree>/cudf.identity.json`. Copy that file into the RAPIDS root as
`cudf.identity.json`: the adapter's configure runs `prepare-velox.py check`,
which compares it and the snapshot's identity file with the manifest and stops
the configure on a mismatch, and reconfigures when the manifest or a patch
changes. The commands below use `build/dev/gb300-cccl-fallback` as the RAPIDS
root of a GB300; substitute a closure built from the manifest. Velox `a4bb8f6ee881edf3e4dc26470e5e8d07f8d0d236` is the last
revision before Velox adopted the newer cuDF mask ABI; a 26.12 version label
alone does not establish compatibility between development snapshots.

Prepare a clean snapshot and apply the checked-in build patches without editing
the original clone:

```bash
uv run python backends/velox/tools/prepare-velox.py velox \
  --source velox --output build/dev/cugeo-geometry-velox-cudf/velox-source
bash backends/velox/tools/ubuntu-deps.sh build/dev/cugeo-geometry-velox-cudf
.venv/bin/cmake -S backends/cuda \
  -B build/dev/cugeo-geometry-velox-cudf/sdk-build -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCUGEO_GEOMETRY_CUDA_ARCHITECTURES=103 \
  -DCUGEO_GEOMETRY_CUDA_CCCL_ROOT="$PWD/build/dev/gb300-cccl-fallback/cudf-install/include/rapids" \
  -DCMAKE_CUDA_FLAGS=-DCCCL_DISABLE_WARPSPEED_SCAN \
  -DCMAKE_CXX_FLAGS=-DCCCL_DISABLE_WARPSPEED_SCAN \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/dev/cugeo-geometry-velox-cudf/sdk-install"
.venv/bin/cmake --build build/dev/cugeo-geometry-velox-cudf/sdk-build --parallel 16
.venv/bin/cmake --install build/dev/cugeo-geometry-velox-cudf/sdk-build
bash backends/velox/tools/configure-cudf.sh \
  build/dev/cugeo-geometry-velox-cudf build/dev/gb300-cccl-fallback \
  build/dev/cugeo-geometry-velox-cudf/sdk-install 103
.venv/bin/cmake --build build/dev/cugeo-geometry-velox-cudf/adapter-build \
  --target cugeo_geometry_velox_cudf_smoke --parallel 16
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

On an x86_64 workstation, two scripts run the same steps from a fresh clone.
`tools/build-cudf.sh` builds the manifest's libcudf offline: it copies the base
base tree (`cudf`, `cccl` and the CPM sources
in `deps`), applies the cuDF series with `prepare-velox.py cudf`, checks that
the copied CCCL headers are the ones the runtime installs under
`include/rapids`, builds libcudf with g++-13 (`--cxx` names another) against
that CUDA and RMM runtime, and writes `<prefix>/rapids`, a RAPIDS root with
`cudf-install/`, `runtime/` and `cudf.identity.json`. `tools/build.sh` checks
that identity, fetches the manifest's Velox commit, prepares the snapshot,
extracts the Ubuntu packages, configures through `configure-cudf.sh` and
builds. `configure-cudf.sh` sets `Python3_EXECUTABLE` to the uv project's
`.venv/bin/python`, which the configure checks and the ctests run whatever
`VIRTUAL_ENV` or `PATH` the caller has, and refuses when it is missing; when `runtime/bin/nvcc` exists, it compiles CUDA so the compiler
matches the closure's CUDA headers.

`$SOURCES` below is that base tree and `$RUNTIME` the CUDA 13 and RMM runtime
whose `include/rapids` holds its CCCL. For an RTX 6000 Ada (architecture 89):

```bash
uv sync --all-groups
backends/velox/tools/build-cudf.sh --sources "$SOURCES" \
  --runtime "$RUNTIME" --prefix build/dev/cudf-patched --arch 89 \
  --jobs 24 --compiler-cache auto
.venv/bin/cmake -S backends/cuda \
  -B build/dev/cugeo-geometry-velox-x86_64/sdk-build -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCUGEO_GEOMETRY_CUDA_ARCHITECTURES=89 \
  -DCCCL_DIR="$RUNTIME/lib/rapids/cmake/cccl" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/dev/cugeo-geometry-velox-x86_64/sdk-install"
.venv/bin/cmake --build build/dev/cugeo-geometry-velox-x86_64/sdk-build --parallel 24
.venv/bin/cmake --install build/dev/cugeo-geometry-velox-x86_64/sdk-build
backends/velox/tools/build.sh --scratch build/dev/cugeo-geometry-velox-x86_64 \
  --rapids build/dev/cudf-patched/rapids \
  --sdk build/dev/cugeo-geometry-velox-x86_64/sdk-install --arch 89 \
  --jobs 24 --compiler-cache auto \
  --velox-clone build/dev/caches/velox --deps-cache build/dev/caches/velox-deps \
  --velox-downloads build/dev/caches/velox-downloads
LD_LIBRARY_PATH="$PWD/build/dev/cugeo-geometry-velox-x86_64/deps/usr/lib/x86_64-linux-gnu" \
  tools/gpu_run -- ctest --test-dir build/dev/cugeo-geometry-velox-x86_64/adapter-build \
  --output-on-failure
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

The three cache options are optional and persist across scratch directories.
`--velox-clone` keeps the Velox clone. `--deps-cache` keeps the extracted
Ubuntu packages. Its stamp covers `ubuntu-deps.sh`, the `.deb` files, the
extracted contents and the resolved `deps/usr` location. `--velox-downloads`
keeps the archives Velox's build downloads (folly, Arrow and the rest, and
Arrow's bundled Boost, RapidJSON, Snappy, LZ4 and googletest), keyed by the
snapshot's inventory digest and checked by sha256 before use
(`tools/build-cache.py`).

When a dependency cache moves, or its `deps` or `deps/usr` is a symlink,
`build.sh` downloads and extracts the packages again. A path alias to the same
ordinary extraction remains valid. With all three caches valid, a build into
a new scratch fetches nothing but crates cargo lacks. The archive overrides
reach CMake through the environment `build.sh` sets, so a reconfigure that
ninja starts outside `build.sh` downloads them again.

`LD_LIBRARY_PATH` is needed at run time: the executables' run path covers
their direct libraries, but not `libglog`'s own dependency on `libgflags`
from the extracted prefix. A closure without the cuDF series of the manifest
fails `velox_arrow_bitmap_contract` with `cudaErrorInvalidValue` in
`from_arrow_host.cu`, the defect `cudf-26.12-arrow-mask-initialization`
fixes.

The merge gate runs this ctest tree as `ctest-cugeo-geometry-velox` from
`<build-dir>/cugeo-geometry-velox/adapter-build`. `tools/build_native.sh --prefix
<build-dir> --velox-rapids build/dev/cudf-patched/rapids velox` builds it
there with `build.sh`, against the SDK of the same prefix, and passes
`--velox-clone`, `--velox-deps` and `--velox-downloads` to `build.sh` as its
cache options ([tools/AGENTS.md](../../tools/AGENTS.md#merge-gate)).

The helper requires an explicit RAPIDS root, SDK prefix and GPU architecture;
103 is specific to this GB300, not a portable default.
The SDK flags above retain this closure's established GB300 scan fallback.
They do not assert qualification or performance parity for that strategy.
The helper configures RAPIDS from installed packages with no bundled fallback, checks matching cuDF/RMM
series, and records the snapshot commit/archive/patch identities beside its
source directory. Set the library search path for this closure and the extracted
host libraries when building or running; do not source an unrelated query
environment. A fresh snapshot/build avoids reapplying dependency patches when
switching source revisions in a populated build cache.
The configure helper disables CMake user package registry lookup for the
adapter. The pinned Velox patch passes the same controls to Arrow's separate
configure. Velox currently passes only the first entry of `CMAKE_PREFIX_PATH`
to Arrow. Arrow can find packages there or in system paths, and builds its
bundled RapidJSON when neither provides it. The build does not change the
user's package registry.

[`patches/README.md`](patches/README.md) states what each patch fixes and when
it can go. Native Velox Parquet support is an explicit
`CUGEO_VELOX_ENABLE_PARQUET` option and requires its FBThrift dependencies.

The module rules in `adapter-layers.toml` cover handwritten C/C++.
Check them with:

```bash
uv run python tools/adapter_layers.py --root backends/velox
uv run python -m unittest discover -s tests/qualification \
  -p test_adapter_layers.py -v
```

The adapter architecture checker can retain a capability size inventory with
`--size-report <new.json>`. It counts production, example/test and shared-root
(`[rules] shared_roots`) sources separately, with
per-layer and operation-driver totals and exact upstream patch hashes and
added/removed lines. The output path must be new. Size counts include
comments and blank lines; vendored dependencies and fixture data are excluded.

The checker also runs as the `velox_adapter_architecture` CTest entry.
Native GPU checks must still execute outside the sandbox. Passing architecture
checks does not establish a built or tested GPU integration.

Requirements: the repository Rust toolchain, CMake 4.0+ (the floor of the
libcudf and RMM package configs), CUDA 13, an installed cugeo-geometry-cuda SDK with
the `wkb_decode_dimensions`
[header capability](../cuda/README.md#header-capabilities), an
installed cuDF closure and a prepared Velox snapshot with its native
dependencies. This target is optional and does not change the root
native build. The Rust static library is built with `cugeo-geometry-execution` default
features disabled. Keep native dependencies and generated files in a separate
scratch directory.

Velox fetches remaining dependencies (Folly, FastFloat, simdjson, xsimd,
stemmer, curl, protobuf, Arrow and Arrow's own); `build.sh --velox-downloads`
caches them. The extracted Ubuntu packages avoid a stale upstream Folly/gflags
patch and a bundled Boost discovery problem. Folly uses its own release
optimization flags.

## Embedding cleanup

The examples use [embedding.h](examples/embedding.h)
to report execution and cleanup failures separately. Their bodies retire tasks
and output before explicit unbinding and upstream unregistration. The parallel
scalar fixture joins its executor while consumer captures remain alive, even
when a bounded wait fails. The file fixture erases its connector after its
tasks retire and before resource teardown.

Velox tracks resource installation independently of completed registration.
An exception after installation restores the saved prior RMM owner without
rolling back process-wide builtin functions or translators. If resource
rollback fails, the primary registration exception is rethrown and the
cleanup failure is reported separately; pending ownership remains reachable
for `unregisterCudf()`.

## Focused checks

```bash
BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)" CARGO_BUILD_JOBS=2 \
  cargo test -p cugeo-geometry-execution-c --locked
BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)" CARGO_BUILD_JOBS=2 \
  cargo clippy -p cugeo-geometry-execution-c --all-targets --locked -- -D warnings
# <scratch> is the build.sh --scratch directory, for example build/dev/cugeo-geometry-velox-x86_64.
# The adapter's executables load glog's libgflags from its extracted prefix.
export LD_LIBRARY_PATH="<scratch>/deps/usr/lib/$(gcc -dumpmachine)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# CPU-only: the layer check and the status-to-class mapping (velox_refusal_contract).
ctest --test-dir <scratch>/adapter-build -LE gpu --output-on-failure
# Run GPU and sanitizer commands outside the Codex sandbox:
tools/gpu_run -- ctest --test-dir <scratch>/adapter-build -L gpu --output-on-failure
```

The registered `velox_cudf_spatial_join_contract_pool_resource_memcheck`
runs the ordinary pooled join workload with full leak checking. Its default
and split-resource counterparts use the same row bags and budgets.
`velox_engine_resource_contract_memcheck` checks explicit unbinding, owning
resource/session lifetime, prior-resource restoration, repeated cycles and
failure cleanup; its `initcheck` counterpart checks the exported device data.
`velox_cudf_spatial_functions_initcheck` runs the full function fixture under
`initcheck --force-blocking-launches`. With concurrent launches from the
parallel Velox drivers, initcheck 2026.3 and 2026.4 intermittently report bytes
a kernel wrote before a synchronized read. Blocking launches can hide a
cross-stream ordering defect from this entry; the ordinary run and the strict
Boolean entries keep concurrent launches.
The sanitizer entries use the SDK's canonical runner and require Compute
Sanitizer 2026.3 or newer. Only an unavailable-tool stub reports a skip;
a real checker failure remains a failure.

Rust tests compare the C bridge's underlying canonical plans against the
ordinary SQL frontend, report every refusal status with its layer and pin the
ABI layout. The GPU tests compare exact rows and counts with independent
oracles in the examples.

## Matched benchmark validation

The Velox and native lanes share a point/overlapping-rectangle workload with
wide row IDs, NULL geometry, boundary exclusions and independently computed
counts. The Velox fixture also verifies actual GPU grouping/sorting and one
prepared index. Validate before collecting measurements:

```bash
<adapter-build>/cugeo_geometry_velox_cudf_benchmark --validate
CUGEO_GEOMETRY_CUDF_LIBRARY=<installed-native-library> uv run python \
  backends/velox/tools/native-benchmark.py --validate <new-fixture-dir> --rows 7
```

Explicit `--benchmark` mode emits JSON observations. The Velox executable
accepts `--benchmark ROWS REPETITIONS BATCH_ROWS PAGE_ROWS` and admits larger
bounded fixtures. The existing native lane accepts `--benchmark <fixture-dir>
--repetitions N` after successful validation. Small native fixtures also verify
the exact occurrence pairs independently before timing.

The Velox lane excludes input packing, registration, pinned-pool startup and
query-context creation, and reports plan construction separately. Query wall time includes task creation,
execution, owned host result consumption and destruction. The native Python query includes Parquet discovery/read, SQL
compilation, execution and owned host results. Those source/planning boundaries
differ, so query-time ratios alone do not establish acceleration. First query
execution in the process is identified separately; it excludes process startup; every query prepares fresh spatial
state, with no cross-query index reuse claim. The native lane can record its context's charged RMM peak with `--profile-output
<new-profile-dir>`; it requires exactly one context observation for this query
and retains the stage log. Leave profiling off for latency measurements and
collect memory/stage attribution in a separate run. These counters exclude
CUDA module/driver memory and do not measure pooled physical reserve.
The GPU benchmark and join expose NVTX ranges for the query, build assembly,
build/probe WKB decode, index preparation, cursor creation, spatial pages,
pair readiness, pair gather and consumer retirement. Velox/cuDF supply ordinary
operator ranges. Use a separate Nsight Systems CUDA/NVTX capture to attribute
kernels, transfers and waits; CPU range duration and projected GPU span are
different measurements. Nested ranges overlap and must not be added together
as query time. None of the query wall measurements is GPU kernel time.

The GPU benchmark and the GPU tests set Velox-cuDF's `memoryResource` to
`async` (`cuda_async_memory_resource`, the Velox default); `registerCudf`
installs it as cuDF's process default and as the output resource, and the SDK
allocates from the same resource. The benchmark requests a zero-sized
pinned-host pool by default. The selected cuDF closure lets
`LIBCUDF_PINNED_POOL_SIZE` override that request; record it and
`LIBCUDF_PINNED_POOL_MAX_SIZE` explicitly when comparing pool settings. A useful
control sets both to `1048576`. This process-global host reserve is separate
from device memory. Pool exhaustion can allocate more pinned
memory upstream, so the pool maximum is not a total host-memory cap. Record
pool policy alongside batch/page sizes; tiny pages and an unpooled staging
resource can dominate otherwise small GPU work. The capability report records reviewed development measurements; qualification and production approval remain open.

`--validate-benchmark ROWS REPETITIONS BATCH_ROWS PAGE_ROWS` also checks exact
small occurrence bags before measured mode; no validation query is hidden inside
measured mode.
