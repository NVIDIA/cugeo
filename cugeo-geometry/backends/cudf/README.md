<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-cudf

This optional package is the libcudf backend; its decision record is the
[backend ADR](../../docs/implementation/cugeo-geometry-cudf-backend-adr.md) and its stage
semantics are the
[stage contracts](contracts/README.md).
It composes installed cugeo-geometry-cuda with libcudf; the independent spatial SDK does
not depend on libcudf or this package.

Scalar row errors follow result demand: AND FALSE and OR TRUE absorb either
operand's error; CASE reads only its selected arm. Filters and LIMIT can
exclude errors belonging solely to discarded output values. Keys, predicates
and aggregate inputs needed to select rows remain demanded. Boolean NULL
retains three-valued logic; filtering NULL can reject an AND condition.
Evaluation order and batching do not emulate PostgreSQL costs. See the
[expression contract](contracts/expressions.md).

## Build from a fresh clone

`tools/build_native.sh` builds this library and the cugeo-geometry-cuda SDK it
composes, against stock libcudf 26.10 from conda packages. Run it from the root
of a clone:

```bash
tools/build_native.sh
export CUGEO_GEOMETRY_CUDF_LIBRARY="$PWD/build/native/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so"
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

For a fresh build prefix, the script selects the CUDA compiler and CUDA host
compiler from its isolated environment even when the shell sets `CUDACXX`
or `CUDAHOSTCXX`. If a previous configure selected a different CUDA host
compiler for this prefix, run `tools/build_native.sh --prefix <fresh-directory>`
instead; CMake keeps the original compiler selection in an existing build directory.

It needs:

- Rust 1.85.1 through the workspace toolchain. Configure generates the native
  semantic profile header and the semantic type-digest test fixtures from the
  cugeo-geometry-plan Rust owner.

- Linux on x86-64 or aarch64 with glibc 2.38 or newer (`ldd --version` prints it). The
  environment's compilers link against a glibc 2.39 sysroot, so the libraries
  they build load only on glibc 2.38 or newer.
- An NVIDIA GPU with a driver for CUDA 13.0 or newer. The script reads the
  GPU's compute capability with `nvidia-smi`; without `nvidia-smi`, pass
  `--arch`.
- One of `micromamba`, `mamba` or `conda` on `PATH`, network access to
  `conda.anaconda.org`, and network access to `github.com` for the source
  archive below, unless `build/native/source-archives` already holds it.
- About 4 GB of disk: about 3 GB under `build/native` and about 1 GB of
  packages in the conda package cache.
- Memory for parallel compiles. `--jobs` defaults to `CUGEO_RUNNER_JOB_CPUS`
  when set, otherwise the number of CPUs. The script requires a set
  `CUGEO_RUNNER_JOB_CPUS` to be a positive integer. The largest compile
  processes reach about 7 GB resident each. On a machine with less memory
  than 7 GB per CPU, pass a smaller `--jobs`.

On a 32-core machine the script takes about 5 minutes. It reads nothing from
`/usr/local/cuda`, an adjacent `cudf`, `rmm` or `cccl` checkout, or an earlier
build. It runs six steps in order; each writes its output under
`build/native` and its log under `build/native/logs`:

1. `env` creates `build/native/env` from the lock of the host's conda
   platform,
   [`dependencies/stock-libcudf-linux-64.lock`](dependencies/stock-libcudf-linux-64.lock)
   on x86-64 or
   [`dependencies/stock-libcudf-linux-aarch64.lock`](dependencies/stock-libcudf-linux-aarch64.lock)
   on aarch64, which pins every package by URL and SHA-256: libcudf 26.10.02, RMM 26.10.00,
   the CCCL 3.5.0 headers RMM installs, the CUDA 13.4 compiler and runtime,
   GCC 13, CMake, Ninja and Python.
2. `sdk` builds the SDK in `cugeo-geometry-cuda-build` against that env's CCCL and
   installs it into `cugeo-geometry-cuda-sdk`, in which a file whose bytes did not
   change keeps its timestamp and any other file has the install time, so
   the next `cudf` recompiles the objects that include a changed header and
   no others.
3. `manifest` writes `evidence/phase0-candidate-manifest.json`, the dependency
   manifest described below, with
   `tools/native/prebuilt_package_manifest.py`.
4. `proj` builds the repository's cugeo-proj with CUDA and installs it into
   `cugeo-proj`, as [ST_Transform through cugeo-proj](#st_transform-through-cugeo-proj)
   describes.
5. `cudf` configures and builds this library in `cugeo-geometry-cudf-build`, in
   stock mode. Configure takes the source archives
   [`dependencies/source-archives.lock`](dependencies/source-archives.lock)
   pins by URL and SHA-256 from `build/native/source-archives`, downloading an
   absent one there, and refuses an archive whose SHA-256 differs. The one
   archive is Apache Arrow nanoarrow 0.8.0, the release libcudf 26.10.02
   vendors; its IPC decoder and the flatcc runtime it vendors build into a
   static library whose symbols carry the `CugeoGeometryCudf` prefix and hidden
   visibility, so `libcugeo_geometry_cudf.so` exports none of them and none binds to
   the `cudf`-prefixed nanoarrow inside libcudf. Its include directories
   precede those of every other dependency, so nanoarrow headers that a
   RAPIDS prefix installs beside libcudf's are never compiled; code includes
   nanoarrow through `src/vendored_nanoarrow.hpp`, which fails to compile
   under any other namespace, and the `*_nanoarrow_binding` ctests fail when
   a library needs a nanoarrow symbol from another library. The archive's
   SHA-256 is part of the build identity's `source-closure` component.
6. `check` loads `libcugeo_geometry_cudf.so` and prints the `export` line above.

The SDK, RMM, libcudf and this library therefore compile against one CCCL.
Configure enforces it. It fails unless the CUB, Thrust and libcudacxx targets
all resolve their headers in one root, their packages sit beside `CCCL_DIR`,
and that root's header digest equals the digest the installed SDK records in
`share/cugeo-geometry-cuda/build-manifest.json`. Configure computes the digest with
the `CcclHeaderDigest.cmake` the SDK installs beside its package
configuration, the same procedure the SDK build used.

Options select the output root (`--prefix`), the CUDA architecture (`--arch`,
default the first GPU's compute capability), the parallel jobs (`--jobs`) and
the test suites (`--tests`); a `--prefix` inside the adjacent `cudf` checkout
is refused. Rerunning the script reuses an env that the `env` step completed
from the same lock and removes any other, so after a failed later step the same
command continues; the CMake builds are incremental. Name steps to rerun only
those, for example `tools/build_native.sh cudf check` after a source change.
The layout matches what `tools/live_tests.py --build-dir build/native` expects.
Reconfigure `build/native` with this script or the env's CMake,
`build/native/env/bin/cmake`, and run its tests with
`build/native/env/bin/ctest`. A system CMake such as `/usr/bin/cmake`
regenerates the tree with its own compiler detection, and the host test
executables then fail to link (`libcuda.so.1 ... not found`,
`cannot find /lib64/libm.so.6`).
The `lock` step re-solves the package spec at the top of the script with
`conda`, holds the builds its `PINNED` list names, and rewrites the lock,
recording both in its header. It refuses `mamba`, whose 2.x releases ignore
the holds, and pins from `CONDA_PINNED_PACKAGES` or a condarc
`pinned_packages`, and it leaves the lock unchanged when the solve lacks a
held build. `tools/build_native.sh lock-check [LOCK...]` runs the same hold
check on the given locks, by default on every committed one, and exits 1
naming each missing hold.

### ST_Transform through cugeo-proj

`CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ` is ON by default in a native build. The
backend then links the installed cugeo-proj package's `cugeo::proj` C target
(`find_package(cugeo_proj CONFIG)`) and executes `ST_Transform` on the GPU
through it ([contract](contracts/expressions.md#coordinate-transformation-st_transform)).
A native configure that finds no `cugeo_proj` package fails and names
`cugeo_proj_DIR` and the OFF option. The descriptor-validation build defaults
the option to OFF and refuses ON.

`tools/build_native.sh` builds that package from this checkout in its `proj`
step, the recipe of
[cugeo-proj's C++ guide](../../../cugeo-proj/docs/cpp-api.md#install-a-native-development-prefix):
Cargo builds `libcugeo_proj.so` with CUDA for `--arch` in
`build/native/cugeo-proj-target`, and cugeo-proj's packaging-only CMake
project installs it with its headers into `build/native/cugeo-proj`. The
CUDA build environment comes from cugeo-proj's
[CUDA build contract](../../../cugeo-proj/tools/cugeo_proj_dev/build/contract.py)
over the env's `nvcc`. The step needs the Rust toolchain, network access or
Cargo's cache for cugeo-proj's `Cargo.lock`, and PROJ 9.4 or newer and
libtiff 4.5.1 or newer with their development files. It links the PROJ in
`PROJ_LIB_DIR`, else the one `pkg-config` describes, and records that
directory in the library's run path, so a process loads the PROJ the library
was built against without `LD_LIBRARY_PATH`. libtiff and PROJ's own
dependencies come from the system loader's path. The `cudf` step then
configures the backend over `build/native/cugeo-proj`, and its run path
locates the installed `libcugeo_proj.so`.

libcudf loads the env's `libcurl.so.4`, and PROJ binds that same library.
With a PROJ built against another libcurl, such as a distribution PROJ, ST_Transform
runs, but `ldd` warns `no version information available` for libcurl and the
`cugeo_geometry_cudf_cuda_libraries` test, which fails on any `ldd` row it does not
recognize, fails. The CI image's PROJ links the env's libcurl. To run the native
tests on a host, build PROJ as
[`tools/ci_image/install-proj-gpu.sh`](../../tools/ci_image/install-proj-gpu.sh)
does, with `build/native/env` in place of `/opt/cugeo/env`, and pass its library
directory as `PROJ_LIB_DIR` to the `proj` step.

Two options change the selection; neither runs the `proj` step:

```bash
tools/build_native.sh --cugeo-proj-prefix <prefix> cudf check  # another install
tools/build_native.sh --without-cugeo-proj cudf check          # OFF
```

`--cugeo-proj-prefix` selects `<prefix>/lib/cmake/cugeo_proj`, a package
installed by the same recipe. `--without-cugeo-proj` configures
`CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=OFF`: the backend then refuses a program that
calls `ST_Transform` at compilation, where `cugeo_geometry_cudf_program_compile_records`
returns `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` (missing capability, SQLSTATE `0A000`) before
it publishes a program. Each `cudf` step sets the option explicitly, so an
existing build directory takes the selection of the current command; when it
changes the directory's earlier value, the step logs
`CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ changes from OFF to ON`. A build directory
configured directly with CMake keeps its cached value, including an OFF
written by an earlier configure; its configure prints the value in effect.

The geometry wheel depends on the cugeo-proj Python package for CRS services.
Its SQL backend uses the native image selected by `CUGEO_GEOMETRY_CUDF_LIBRARY`
and the `libcugeo_proj.so` that image links. While `CUGEO_GEOMETRY_CUDF_LIBRARY` is
set, `cugeo.proj` loads that image and selects the same `libcugeo_proj.so`
([cugeo-proj packaging](../../../cugeo-proj/docs/packaging.md)), so a process
maps one cugeo-proj library and the image's CUDA runtime whether its first
call is a CRS or a query. Keep `build/native/cugeo-proj`
and the PROJ it links in place after installing the geometry wheel. To check
the installed wheels' `ST_Transform` results against stored PostGIS answers,
use the project's development environment and GPU admission:

```bash
CUGEO_RUN_GPU_TESTS=1 \
CUGEO_GEOMETRY_CUDF_LIBRARY="$PWD/build/native/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so" \
  tools/gpu_run -- uv run --no-sync python -m unittest \
    tests.test_cugeo.InstalledTransform -v
```

The check installs the in-repository geometry and proj wheels from
`CUGEO_TEST_WHEEL_DIR`, which `tools/run_all_suites.sh` fills once before the
python-api suite; the check fails when the variable names a directory without
both wheels. Without the variable it builds both wheels into a temporary
directory, with Cargo building into `CARGO_TARGET_DIR`, else `target/`. It
stages NumPy and PyArrow from the locked test group in a fresh environment,
installs the wheels with dependency resolution, and checks the installed
dependencies. It runs SQL queries in an
isolated Python process over typed GeoArrow input with the stored CRS, with
no `LD_LIBRARY_PATH`, `LD_PRELOAD`, `CUGEO_PROJ_LIBRARY` or PROJ path
override: `ST_Transform` from EPSG:4326 to 3857 and to 32618, each within
1e-6 m of its stored PostGIS answer. The 32618 answer is the stored 4326 to
32631 row of the native transform oracle with every input longitude moved
78 degrees west, which leaves a UTM zone's projected coordinates unchanged.
The check reads the builder's identity JSON beside the selected native image
and checks that the loaded image reports the same architecture identity. It
runs the queries in two fresh processes, one that creates a `cugeo.proj` CRS
first and one that queries first. Each process must map one cugeo-proj
library, the one that identity records, as `cugeo.proj` selects; both
processes must map the same cugeo-proj, PROJ, libtiff, SQLite and CUDA
runtime files.
With an image built `--without-cugeo-proj`, set `CUGEO_TEST_CUGEO_PROJ=OFF`
to require `NOT_EXECUTABLE`, `missing_capability` and SQLSTATE `0A000` for
both queries, a query without a transform to run on the same image, and
`cugeo.proj` to select the installed wheel's library in both processes. A
missing native dependency is a bootstrap failure, distinct from a loaded
image's missing optional transform capability.

The gate's native build runs the `proj` step. In the CI image it sets
`PROJ_LIB_DIR=/opt/cugeo/proj-gpu/lib`, the image's isolated PROJ 9.9.0 install
with its database and matching libtiff, SQLite and curl, which cugeo-proj's
`proj-gpu` suite also selects; the stored transform cases depend on that
profile's operation selection. The gate's `ctest-cugeo-geometry-cudf` and
`python-api` suites run the native Transform tests and `InstalledTransform`.
A skip of `cugeo_geometry_cudf_live_stage_transform_test` has no skip declaration,
so a gate whose image refuses `ST_Transform` fails test membership.

An explicit qualification of a separately produced install uses the pinned
CI image's toolchain (`CUDACXX=/opt/cugeo/env/bin/nvcc`) and cached
dependencies, and the Cargo and packaging-only CMake recipe above offline
(`cargo build --locked --release --offline --features cuda --lib`), with
`PROJ_LIB_DIR=/opt/cugeo/proj-gpu/lib`,
`PROJ_DATA=/opt/cugeo/proj-gpu/share/proj`, `PROJ_DIR=/opt/cugeo/proj-gpu`,
`PKG_CONFIG_PATH=/opt/cugeo/proj-gpu/lib/pkgconfig` and `PROJ_NETWORK=OFF`.
cugeo-proj's
[runtime selection guide](../../../cugeo-proj/CONTRIBUTING.md#routine-development-checks)
describes the dependency overrides.

Set `CUGEO_CI_PROJ_PREFIX` to the absolute cugeo-proj native install produced
by those steps, only for an individual qualification run; merge-train
pipelines refuse it. Each qualification step receives only that
producer-owned install as a read-only mount and searches its `lib/` first
through `LD_LIBRARY_PATH`. For the host fallback, provide a matching isolated
copy of the pinned GPU PROJ install and database, with the same dependency
closure. Select that copy through the PROJ variables above and the loader
path for both build and qualification. Reconfigure the consumer with
`tools/build_native.sh` and its `--cugeo-proj-prefix` option before running
the checks.
The gate downloads no projection dependency and mounts no host PROJ
installation into the image.
It retains the native and installed Python transform checks in the gate scope
and records the dependency in the backend identity artifact. Enable GPU suites
for that qualification. An ON gate
requires its GPU checks in the same run. It reuses no earlier suite
results, and its results cannot replace a standard gate's checks.

The option and the cugeo-proj library and headers it links are part of the
build identity's `architecture` component ([BUILD_IDENTITY.md](BUILD_IDENTITY.md)),
so a build with it and one without have different complete digests. In an
OFF build, `cugeo_geometry_cudf_live_stage_transform_test` and its sanitizer entries
run the refusal and SRID-catalog checks, then exit 77 (SKIP).

### Compiler cache

`--compiler-cache ccache`, or `CUGEO_COMPILER_CACHE=ccache` in the
environment, compiles C, C++ and CUDA through ccache 4.8 or newer. Each build
step then logs its cache hits, for example
`sdk-build: compiler cache Hits: 159 / 160 (99.38%)`, or `no compiles`.

```bash
tools/build_native.sh --compiler-cache ccache
```

The cache can run when ccache 4.8 or newer is on `PATH`, the cache directory
can be created and written, and none of `NVCC_APPEND_FLAGS`,
`NVCC_PREPEND_FLAGS`, `NVCC_CCBIN`, `GCC_EXEC_PREFIX` or `COMPILER_PATH` is
set: these change what the compiler does, and ccache does not hash them. When
the cache cannot run, `ccache` mode stops before the first step with exit
status 1 and names the reason, and `auto` compiles directly. `none`, the
default, compiles directly and reads none of the settings below. It configures
exactly as without this option, except that it clears a launcher an earlier
`ccache` or `auto` run left in the build directory; a launcher the user set
stays.

The cache is `~/.cache/cugeo-ccache` (`CUGEO_CCACHE_DIR`, or
`$XDG_CACHE_HOME/cugeo-ccache`), capped at 40 GB (`CUGEO_CCACHE_MAX_SIZE`).
`tools/compiler_cache.sh` writes every setting onto the launcher command line
of each compile, where it overrides `CCACHE_*` variables, the cache
directory's `ccache.conf` and `/etc/ccache.conf`; ccache never reads the
user's `ccache.conf` or writes its default cache. The launcher pins every
setting that decides what a hit is or whether ccache runs: no sloppiness, the
compiler checked by size and modification time, the working directory hashed,
no ignored options or headers, no remote storage, prefix command or compiler
override, and caching enabled. The script's header lists them all. `CCACHE_*`
variables still set logging, compression and temporary files.

All worktrees of the repository share the cache. Before hashing, ccache
rewrites every path under the project root to a path relative to the build
directory, and the conda env lives under the prefix. ccache does not rewrite
the path in nvcc's `-ccbin=<env>/bin/<triplet>-g++`, so the CUDA
launcher hashes that compiler's contents instead of the option. A second
worktree whose build uses the default `build/native` prefix computes the same
hashes and reuses the first worktree's objects. A prefix outside the checkout
still caches, but only a later build from the same worktree into the same
prefix reuses its entries.

ccache runs the compiler with those relative paths, so a cached build records
some paths differently from an uncached one:

- `__FILE__` expands to a path relative to the build directory.
- nvcc names internal-linkage symbols with a hash of the source path, so
  those names differ. The device code (SASS, and PTX outside its debug
  sections) is the same; g++ may order a function's stack slots differently.
- Line tables from nvcc's `-lineinfo` name the absolute directory of the
  build that first compiled the file. compute-sanitizer and Nsight can
  therefore show source paths in another worktree. Build without the cache
  when those paths matter.
- The build identity's `compiler-abi` section records the launcher, so a
  cached and an uncached build of one commit have different identities.

A compile whose command line carries an absolute path inside a value, such as
the SDK tests' `-DCUGEO_GEOMETRY_CUDA_SOURCE_DIR="..."`, hashes that path, so it hits
only entries from the same worktree. A `-g` compile hashes its working
directory and hits only entries from the same build directory.

To configure a CMake build by hand behind the same cache, add the arguments
`tools/compiler_cache.sh --mode ccache cmake-args` prints, one per line, and
build without the variables listed above. With
`--cuda-host-compiler FILE`, configure `CMAKE_CUDA_HOST_COMPILER` to that
same file: the CUDA launcher hashes FILE in place of nvcc's `-ccbin`, so
another host compiler would reuse objects compiled by FILE.
`build_native.sh` checks this after each configure and stops on a mismatch.
`tools/compiler_cache.sh --mode ccache stats` prints the cache's totals.

## Stock and patched libcudf

cugeo-geometry-cudf passes an output and a temporary memory resource to every libcudf
call. Stock libcudf honours the temporary resource only on some entry points
and allocates other temporaries from the RMM current device resource. The
patches in [`patches/`](patches/README.md) add explicit-resource entry points
to a libcudf 26.12 development build. When the dependency manifest lists every
patch in `CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS` (`CMakeLists.txt`), the build
uses those entry points and records `strict_temporary_routing=ON` in its build
identity. Otherwise it builds in stock mode and records `OFF`.

Stock libcudf 26.10.02 also has two defects that the stock build does not
correct:

- `cudf::detail::copy_bitmask` copies the whole allocation of a mask, and the
  masks libcudf builds in `bools_to_mask`, `concatenate` and gather leave the
  padding bytes after the last mask word unwritten. The mask bits are correct,
  but `compute-sanitizer --tool initcheck` reports the copy as a Host API
  read of uninitialized memory. Some initcheck entries disable Host API checks
  for this defect ([patches/README.md](patches/README.md#retired-patches)).
  `cugeo_geometry_cudf_live_wkb_type_test_initcheck` keeps Host API checks enabled.
  It reports a named external-defect SKIP only when the complete run matches
  `libcudf-copy-bitmask-padding`; a clean run passes.
- libcudf's default pinned memory resource (`cudf::get_pinned_memory_resource`)
  allocates its RMM pinned pool with `new` in `cpp/src/utilities/host_memory.cpp`
  and never deletes it. Neither libcudf nor RMM offers a call that releases the
  pool: `cudf::set_pinned_memory_resource` replaces the resource but leaves the
  pool allocated. The pool's initial reservation, 0.5% of device memory capped
  at 64 MiB unless `LIBCUDF_PINNED_POOL_SIZE` or
  `cudf::config_default_pinned_memory_resource` sets it, therefore stays
  allocated until the process exits, and `compute-sanitizer --tool memcheck
  --leak-check full` reports it as leaked. A program that only calls
  `cudf::get_pinned_memory_resource()` reports 67,109,128 bytes leaked in one
  allocation. No issue reports this upstream yet (searched NVIDIA/cudf,
  formerly rapidsai/cudf, on 2026-11-09). For memcheck entries with
  `--leak-check full`, `_cugeo_geometry_cudf_add_entry` in
  [`cmake/CugeoGeometryCudfTest.cmake`](cmake/CugeoGeometryCudfTest.cmake) adds
  `LIBCUDF_PINNED_POOL_SIZE=0` and `LIBCUDF_PINNED_POOL_MAX_SIZE=0` unless
  the entry uses `DEFAULT_PINNED_POOL`. A zero pool reserves nothing at
  creation, and libcudf serves each pinned allocation with `cudaHostAlloc`
  and frees it with `cudaFreeHost`; these entries leak-check those
  allocations without exercising the pool allocator. Three entries preserve
  the pool: `cugeo_geometry_cudf_libcudf_pinned_pool_leak_memcheck` checks the default
  getter reservation; `cugeo_geometry_cudf_libcudf_configured_pinned_pool_memcheck`
  and `cugeo_geometry_cudf_pinned_pool_construction_failure_memcheck` check a
  configured 4096-byte pool. The configured allowance admits only one
  4360-byte allocation from an approved libcudf/RMM library hash pair with
  that pair's captured nine-frame prefix. Valid other images run strictly
  without an allowance or removal expectation. No report is suppressed:
  the getter and approved configured checks require their known reservation
  leak and fail on any other finding. They also fail when the reservation
  is released, signalling removal of the allowance and expectation
  ([`cmake/CugeoGeometryCudfSanitizerTests.cmake`](cmake/CugeoGeometryCudfSanitizerTests.cmake)).

A sanitizer report reproduced by a minimal program without cuGeo code, kept
outside the repository with its description, is an external defect.
`cugeo_geometry_cuda_sanitizer_external_defect` in
[ComputeSanitizer.cmake](../cuda/cmake/ComputeSanitizer.cmake)
declares its name, tool, expected exit status and output signatures. An entry
naming it exits 77 only when its status and every signature match and every
diagnostic is covered by a signature, a benign line or a summary, printing
`SANITIZER EXTERNAL DEFECT WAIVED: <defect>:`. A clean run passes; remove the
waiver when the defect is known fixed. `tools/test_membership.py check` accepts
the skip only with that line. `cugeo_geometry_cudf_live_wkb_type_test_initcheck`
declares `libcudf-copy-bitmask-padding` for the 64-byte Host API copy of
unwritten mask padding. Its named SKIP is not a clean diagnostic pass; its
ordinary functional and memcheck entries run independently. When
`cugeo_geometry_cudf_libcudf_defect_copy-bitmask` fails with "libcudf no longer shows",
remove this declaration and restore Host API checks in entries that disable
them once the libcudf floor includes the fix.
`cugeo_geometry_cudf_live_stage_knn_top_k_test_target_partitions_memcheck`
declares `cub-device-topk-memcheck`: memcheck stops
`cub::DeviceTopK::MaxKeys<double>` in sm_103 code with an illegal instruction
(error 715) though the call returns the right keys unsanitized, and the sticky
error fails every later call. The entry is a named SKIP while that holds, so
the run's PostgreSQL-oracle checks past the first TopK are unchecked under
memcheck; they run in the unsanitized entries.
`cugeo_geometry_cudf_bag_comparison_test_initcheck` declares
`cub-scan-tail-initcheck` for initcheck's report of the last 8 bytes
`cub::DeviceScan::InclusiveSum` writes off a 16-byte boundary, on compute
capability 10.3, as uninitialized; they hold the bags' last end offset. Remove
it when the CUDA and CCCL reproducer kept outside the repository runs clean.

`-DCUGEO_GEOMETRY_CUDF_STOCK_CUDF=ON` requires an unpatched libcudf, and
`tools/build_native.sh` sets it. Configure fails when a source manifest
records applied patches. For a prebuilt package, the manifest generator checks
every installed file of the libcudf and RMM packages against the SHA-256
digests in their conda install records and fails on any difference. Configure
then checks every file under `include/cudf` and the libcudf library against the
digests the generator recorded, so a patch from the series, which changes a
header or the library, fails configure.

### Router coverage and cost

The `*_router_coverage*` ctests rerun stage tests with
`CUGEO_GEOMETRY_CUDF_TEST_ROUTER_COVERAGE=1` (`tests/live_stage_router_coverage.hpp`).
They count every allocation libcudf makes from the RMM current device
resource as routed to the calling context, passed through on a thread inside
a call, or passed through on a thread outside every call, and print the
counts and bytes per section and query path. An allocation passed through on
a thread inside a call fails the test. `cugeo_geometry_cudf_live_stage_router_test`
checks that a deliberate escape fails that verdict, that concurrent contexts'
temporaries are charged to their own contexts, and that a Parquet read
escapes nothing. These reruns run nightly, every section but the fault,
pool, exhaustion, adversarial, spill, stress, page and chunking groups;
KNN top-k's `target_partitions_merge_<n>` reruns also run in the merge tier. In the merge tier,
one `*_router_coverage_paths` entry per stage test runs the sections that
reach each query path (stage implementations and delivery mode) of those
reruns, each case in one form per path, and fails when the paths it reached
differ from `tests/router_coverage_paths.tsv`. After changing those sections
or their cases, regenerate the file from the entries' ctest log with
`uv run python tests/router_coverage_paths.py LastTest.log`. The `cugeo_geometry_cudf_router_coverage_sql_*` entries apply the same verdict
to the Rust and SQL query tier. They run a set of the crate's live SQL tests,
each against its own oracle, on `cugeo_geometry_cudf_router_coverage.so`. That build-tree image is
`libcugeo_geometry_cudf.so`'s objects with the same exports, plus a counter of its
router's allocations (`tests/support/router_coverage_image.cpp`). Each entry
prints each test's counts, and fails when a test fails, reports an
allocation passed through on a thread inside a call, or routes nothing.
The router test's on-demand entries `_cost` and `_host_overhead` print the
router's cost per allocate/free pair against the device pool, and its cost
to other threads' allocations while queries run.
`../../tools/router_spatialbench.py` times SpatialBench with the router and
with an RMM pool as the current resource instead.

### CSV reads with doublequote handling

A CSV read allocates on libcudf's worker threads, and some of those allocations
are not counted toward the context's device memory limit. The CSV source reads
with `doublequote(true)` (`src/csv_source.cpp`, the `read_csv` options) and
passes the context's input resource to `cudf::io::read_csv`. In libcudf 26.10.02,
the string columns are built on `cudf::detail::host_worker_pool()` threads, and
the doublequote replacement runs there for the columns with quoted rows
([`reader_impl.cu`](https://github.com/rapidsai/cudf/blob/v26.10.02/cpp/src/io/csv/reader_impl.cu#L971-L1062)). The read takes this path whenever it has a quote
character, doublequote handling on and a string column. Every read this source
makes meets those conditions with its default `"` quote, including a file with
no quoted field: the quoted-row count runs on the worker threads too.

The router binds a context to the thread that calls into it. A worker thread
has no binding, so an allocation there that uses the current device resource
goes to RMM's initial resource and is not counted. Those allocations are:

- on every string column, quoted rows or not: the quoted-row count
  (`thrust::count`, which runs before the quoted and unquoted paths split), the
  null-count scalar that the strings factory's validity pass allocates
  ([`valid_if.cuh` L94](https://github.com/rapidsai/cudf/blob/83c9721faf472db991f07b51706fe339335c50b4/cpp/include/cudf/detail/valid_if.cuh#L94)),
  which takes the current resource because the factory passes one resource
  ([`memory_resource.hpp` L65](https://github.com/rapidsai/cudf/blob/83c9721faf472db991f07b51706fe339335c50b4/cpp/include/cudf/utilities/memory_resource.hpp#L65)),
  and the temporary storage of the batched copy that builds the characters,
  whose copy environment names the current resource
  ([`strings_children.cuh` L107-L111](https://github.com/rapidsai/cudf/blob/83c9721faf472db991f07b51706fe339335c50b4/cpp/include/cudf/strings/detail/strings_children.cuh#L107-L111));
- on a column with quoted rows: the decoded column before replacement, which
  libcudf builds with the current device resource
  ([`reader_impl.cu` L1010-L1011](https://github.com/rapidsai/cudf/blob/83c9721faf472db991f07b51706fe339335c50b4/cpp/src/io/csv/reader_impl.cu#L1010-L1011)),
  so its offsets, characters and null mask are uncounted; the device view of
  the column (its default resource is the current one); and the temporaries
  inside libcudf's replacement and conditional copy of the quoted rows, which
  use the current device resource.

The final columns take the resource the read passes in, so the context counts
their offsets, characters and null mask: each string column on the unquoted
path, and the output of the replacement and of the conditional copy on the
quoted path. The device memory a CSV read uses
is therefore only partly in the context's counters. The spill and split
decisions made from those counters do not see the rest, so a read the counters
admit can still exhaust the device.

When a host owns the current device resource, such as Sirius, the same
allocations land in that resource and outside every context count. cuGeo cannot
route these allocations itself, because libcudf's worker threads take the
current resource in its own code. Routing them needs libcudf to pass the
caller's resource into its worker tasks.

### Out-of-memory behavior of hash joins

cugeo-geometry-cudf calls libcudf's hash joins only through `src/cudf_compat.cu`:
`hash_join::inner_join_size` and `inner_join` for equality joins,
`cudf::inner_join`, and `cudf::distinct_hash_join` for the ORDERED Float8
AVG's key levels. Their CUB scratch allocations report a failure as
`cudf::cuda_error` with `cudaErrorMemoryAllocation`, and a device pool
installed as the RMM current resource reports its exhaustion as
`cuda::cuda_error`; `src/cudf_compat.cu` rethrows both as
`rmm::out_of_memory`. The `cugeo_geometry_cudf_hash_join_policy` test fails when any
other file under `src/` calls a hash-join size or join function. An
allocation failure on a join therefore reaches the stage's spill, retry and
split handling, and otherwise returns `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`. An equality
join that cannot hold one probe range's pairs probes each half of the range
in turn.

The tests that fail allocations one at a time run on this path:
`cugeo_geometry_cudf_cudf_compat_join_test` fails each allocation of a join, and the
`pool` sections of `cugeo_geometry_cudf_live_stage_hull_aggregate_test` and
`cugeo_geometry_cudf_live_stage_equi_join_test` fail each allocation of a whole
program; none terminates. They do not cover every libcudf call cugeo-geometry-cudf
makes, so a terminate inside another libcudf function is not ruled out.

### Host engines that own device and pinned host memory

A host engine such as Sirius installs its own RMM current device resource and
passes a `cugeo_geometry_cudf_allocator` as `cugeo_geometry_cudf_context_desc.device_allocator`
(`include/cugeo/geometry/cudf/api.h`). cugeo-geometry-cudf then leaves the current resource
in place. Every byte the context owns comes through the allocator and counts
toward its limit. libcudf temporaries go to the engine's resource, are not
counted, and the context reports `libcudf_temporaries_routed = 0`. No context
creates the process device pool.

An engine that also owns pinned host memory passes a second `cugeo_geometry_cudf_allocator`,
of kind `CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST`, as `cugeo_geometry_cudf_context_desc.host_allocator`. Its
blocks must be page-locked and have a device address in the context's CUDA
context: memory from `cudaHostAlloc`, or registered with `cudaHostRegister`
and mapped, as cuCascade's allocator makes it on a NUMA node. They are not
stream-ordered. cugeo-geometry-cudf checks the first block it receives; a block that
is pageable, or has no device address in the context, goes back to the
allocator and the call fails with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`, with the
reason in the diagnostic.

While a call on such a context runs, a router is libcudf's process pinned
resource. When the last of these calls returns, normally or with an error,
libcudf's resource is again the one the engine set. The pinned-allocation
threshold (`cudf::set_allocate_host_as_pinned_threshold`) is the engine's,
with one exception. When any visible device reads pageable memory through the
host's page tables (`cudaDevAttrPageableMemoryAccessUsesHostPageTables`, as on
Grace), context creation and the start of every call on a context raise a
threshold below 16 MiB to 16 MiB, for every context in the process. A larger
value stays. A lower value the engine sets after context creation holds until
the next call starts. The raise reads the threshold and then sets it, so a
larger value set concurrently with a context creation or a call's start can be
replaced by 16 MiB; set it before creating contexts. The reason: libcudf copies
host memory with `cudaMemcpyBatchAsync` in stream order, pageable sources
included, and some of its calls free a pageable host vector before the copy
runs, which such a device reads when the copy runs. Pinned host vectors are
freed in stream order. libcudf host vectors above 16 MiB, and its pageable
sources that are not host vectors, stay exposed. In that process, host vectors
up to 16 MiB inside a call are the allocator's to serve or refuse. The engine
must not set libcudf's pinned resource while a call runs; Sirius sets it at
initialization and shutdown. If it does, its resource stays, and the
context reports `libcudf_staging_routed = 0`.

On a thread inside the call, libcudf's pinned staging (host vectors, Parquet
and Shapefile reads) and the cugeo-geometry-cuda child's copy destinations come from
the allocator, not from libcudf's pinned pool or the child's own
`cudaHostAlloc`. Allocations on other threads go to the engine's resource. When
the allocator refuses, the call fails with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`;
nothing stages through other memory instead. `cugeo_geometry_cudf_context_get_host_memory` reports
the bytes the context holds through the allocator and their peak. Not covered
are pinned allocations that libcudf and KvikIO make on their own threads,
KvikIO bounce buffers regardless of the allocating thread, and the CUDA
driver's own staging of pageable copies.

With KvikIO 26.10.00 and libcudf 26.10.02, a completed Parquet read can
return a CUDA-pinned POSIX bounce buffer to KvikIO's process-wide pool
([POSIX read path](https://github.com/rapidsai/kvikio/blob/v26.10.00/cpp/include/kvikio/detail/posix_io.hpp#L214-L266)).
The [pool contract](https://github.com/rapidsai/kvikio/blob/v26.10.00/cpp/include/kvikio/bounce_buffer.hpp#L98-L267)
retains buffers for reuse and deliberately leaves cached allocations at process
exit to avoid CUDA cleanup after context destruction.
`cugeo_geometry_cudf_io_pinned_cache_trim(device_ordinal, &released_bytes, diagnostic)`
explicitly frees currently available cached buffers under the pool mutex.
Outstanding borrowers stay valid, may return later, and later reads may refill
the cache. The ordinal supplies a live primary CUDA context for portable host
frees; it does not select a per-device subset of this process-wide cache.
Frees hold the shared mutex and can make later readers allocate replacements.

The call publishes KvikIO's measured freed bytes only after context cleanup
succeeds. Every error leaves the output zero, even if some frees succeeded.
Cleanup failures take precedence over a throwing clear; a failed driver pop
can prevent restoration of the caller's context. The header specifies the
typed statuses and optional diagnostic contract.

Applications seeking clean exit must complete their relevant I/O and return
its buffers before explicitly trimming, while CUDA remains available. The
operation neither drains I/O nor synchronizes arbitrary streams. Releasing a
table, source or context, or setting process-owner policy, does not trim or
establish process-wide completion. A successful zero-byte result is no durable
empty-cache guarantee. Other KvikIO specializations, device reserve and libcudf's
default pinned pool remain separate. Retention from that default pool can still
fail a full leak check after the I/O cache is trimmed.

File sources change process-wide I/O state that a host engine shares:

- **KvikIO thread pool.** Before the first file source opens a file,
  cugeo-geometry-cudf configures KvikIO for the whole process. If `KVIKIO_NTHREADS`
  is unset and nothing has resized KvikIO's thread pool, it sizes the pool to
  the process's usable CPUs, at least 4 and at most 16
  (`src/kvikio_setup.hpp`). A host that sets `KVIKIO_NTHREADS`, or sizes the
  pool first, keeps its size, except a pool sized to 1: KvikIO's unconfigured
  pool also has 1 thread, so cugeo-geometry-cudf cannot tell them apart and resizes
  it. A host that needs one thread sets `KVIKIO_NTHREADS=1`.
- **Bounce buffers.** Each pool thread can hold one 16 MiB pinned bounce
  buffer during a read. The bounce buffers outside the allocator can
  therefore reach 256 MiB (16 × 16 MiB), where libcudf's default pool of 4
  holds 64 MiB.
- **Read-ahead thread.** Each Parquet source starts one thread at its first
  read. The thread asks the kernel to read the column chunks of the current
  read and the next into the page cache (`posix_fadvise`,
  `POSIX_FADV_WILLNEED`). It opens one dataset file at a time while advising
  and closes it afterwards. It runs only while KvikIO reads through the page
  cache: compatibility mode, with `KVIKIO_AUTO_DIRECT_IO_READ` off.
  Releasing the source stops and joins the thread.
- **Page cache.** The pages read ahead belong to the kernel's page cache,
  which reclaims them under memory pressure. On a GPU that shares memory with
  the host, they occupy the memory the GPU allocates from until then.

The `*_application_resource_*` ctests run the executor, KNN top-k and
equality-join stage tests in this configuration, with both allocators
(`CUGEO_GEOMETRY_CUDF_TEST_APPLICATION_RESOURCE=1`, see `tests/live_stage_context.hpp`).
The application sets Sirius's pinned-allocation threshold. The executor's host
allocator uses `cuMemHostAlloc`; KNN top-k's and the equality join's register
their blocks with `cuMemHostRegister`. After each call, including a
failing one, the tests check that libcudf's pinned resource and threshold are
the application's, with the threshold raised as above when a visible device
reads pageable memory through the host's page tables. In that mode, `to_host` also compares the Arrow device
export of each BOOLEAN column with its host copy.

### Build the patched libcudf 26.12

[Build the patched libcudf 26.12](patches/build-patched-libcudf.md) gives the
manual steps from an empty work directory: it fetches CCCL, RMM and cuDF at
pinned commits, applies the seven 26.12 patches in the order of
`patches/patch-ids.json`, builds RMM and then libcudf against the same CCCL
clone, builds the SDK, writes the dependency manifest with
`backends/cudf/tools/generate_phase0_manifest.py` and configures cugeo-geometry-cudf against the
result. No script runs those steps and no CI job builds them.

## Dependency manifest

Native configuration accepts libcudf 26.10.02 and RMM 26.10.0 through 26.x, CCCL `>=3.3,<4`, CUDA
Toolkit 13.x, and cugeo-geometry-cuda 0.1.x. cuDF and RMM must use the same release
series. `CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST` points to the manifest for the
selected installed dependency closure. Configuration verifies the manifest's
declared source, patch, compiler, library, runtime and used-header hashes, and the
generated build identity records the exact resolved versions and artifacts.
For ID-indexed provenance, configuration finds each applied patch by its ID in this checkout's
[`patches/patch-ids.json`](patches/patch-ids.json), which lists every
`patches/*.patch` file with its ID, and requires the file's SHA-256 to be the
recorded digest; the path a manifest records is never read, so a closure
built from another checkout or worktree configures unchanged. An ID missing
from the index, a digest that matches no file with that ID, or a patch file
the index leaves out fails configuration. A closure built with a patch the
index no longer lists is refused with each such ID named; rebuild it from the
current patch set. `generate_phase0_manifest.py` takes
each patch as `ID=PATH`, requires the index to list `PATH` under `ID`, and
records the path relative to `cugeo-geometry/`, or absolute when `--patch-dir`
names a patch set outside it. The
ranges are a source-compatibility policy; they do not make different dependency
bytes interchangeable or qualified.

For a cuDF prepared by Velox's patch owner, pass
`--velox-manifest <patches>/manifest.json --cudf-identity <sources>/cudf.identity.json` to
`generate_phase0_manifest.py`, without `--patch`. The generator records both
input-file hashes, the base commit, base inventory and ordered base identifiers,
and every ordered patch name and digest. The existing Velox validator checks
the authority's patch files and the prepared identity. Configure and development
rebinding repeat those checks against `CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST` and
`--velox-manifest`, respectively; both default to this checkout's Velox manifest.
Select the authority that prepared the candidate. Its content must match the
recorded hash exactly, even when its directory moves. The prepared identity
must remain at its recorded path with unchanged bytes.

Velox names and base identifiers retain their original spelling. They grant no
Phase-0 ID-based resource capabilities. The build identity records the named
patches' actual count, order and digests, with `unavailable` for their
inapplicable IDs; its candidate-manifest hash binds the complete provenance.
Stock mode rejects either form of patched candidate.

Source origins must have their own Git metadata. For materialized snapshots,
pass `--origin-records <original-snapshots.json>` instead. Its `snapshots` array
records each component's `name`, original `source` path, `commit`, `tree`,
`archive_sha256`, `file_count` and `inventory_sha256`. The generator verifies
RMM and CCCL snapshot bytes against those inventories. A Velox cuDF snapshot
also requires `--cudf-base-inventory <original-base.json>`, whose `source`,
`files`, `file_count` and `inventory_sha256` identify the retained base tree.
The generator verifies that base against the Velox authority, applies the
ordered series to a temporary copy through the existing preparation owner,
and compares every prepared file with the candidate source. It creates no Git
identity for a snapshot and never inherits an enclosing repository's identity.
The manifest binds the original records by their hashes; configure and rebinding
repeat the snapshot checks. Keep those records and original source inputs
available and unchanged, with outputs outside their protected directories.

A manifest describes one of two origins. A source build
(`backends/cudf/tools/generate_phase0_manifest.py`) names the patched libcudf source tree,
its patches and its CMake cache. A prebuilt package
(`tools/native/prebuilt_package_manifest.py`, `candidate_origin`
`prebuilt-package`) names the installed conda packages, their archive digests
and the libcudf, RMM, CCCL and CUDA versions; configure requires the resolved
versions to equal them. Its package record lists each package's installed
files with the digests the generator checked against the conda install
record, so a prebuilt manifest records no applied patches only for files as
the package published them.

The record also names where the prebuilt CCCL and CUDA came from: the package
that installed the CCCL package configuration (`librmm` in the stock lock),
and the packages that installed `nvcc`, the CUDA runtime library and
`cuda_runtime.h`. The generator records and checks those packages like libcudf
and RMM. Configure re-hashes `librmm`, the RMM version configuration, both CCCL
configuration files, `nvcc`, the CUDA runtime library and `cuda_runtime.h`.
It requires each to be the file
the record names, with its published digest, prints the publishing packages,
and writes them under `provenance` in `cugeo-geometry-cudf-build-identity.json`. It
does not re-hash the other CCCL and CUDA headers. The build identity covers the
record through the manifest digest. Each runtime origin is authenticated
independently: a source record repeats the own-Git or snapshot checks, and a
package record checks the selected release and the RMM and CCCL marker files
against exactly one of two package proofs, replayed at configure:

- **Conda install records** (`packages`): each listed package's
  `conda-meta` record is unchanged and still lists the marker's current
  digest.
- **Wheel RECORDs** (`wheels`, from `--python-environment <env>`): for a
  prefix staged from wheels. The record
  names the Python environment and the staging mapping (`<top>/lib64` to
  `lib`, `<top>/include` to `include`, `<name>.libs` to `lib`, with `<top>`
  one top-level site-packages directory; generation refuses other layouts).
  Each listed wheel's dist-info RECORD in that environment's site-packages
  keeps its recorded digest, and each marker is a file the mapping reaches
  that still has its RECORD digest; a marker the mapping does not reach is
  refused. Generation also refuses a site-packages path two wheels' RECORDs
  list (two wheels' different files may stage one prefix path with the same
  digest), a file installed in a wheel's `lib64`, `include` or `.libs`
  directory without a digest in that wheel's RECORD, such a directory no rule
  stages, and a prefix file no RECORD lists under a directory those installed
  trees stage into (each directory in a wheel's `include`, in its `lib64`
  except `cmake`, and in its `lib64/cmake`). `lib`, `include` and `lib/cmake`
  themselves are shared with other packages and unchecked. The wheel form
  needs one staged prefix (the candidate root is the runtime root), records no
  CCCL or CUDA provenance and names no lock. By default it records
  `libcudf-cu<N>` and `librmm-cu<N>`, with `<N>` the CUDA major version.

The candidate's `prebuilt-package` label grants no origin exemption.
Configure refuses package-form runtime origins whose record has neither
proof, and stock mode refuses a record without a lock.

Given `--lock`, a conda explicit lock such as
[`dependencies/stock-libcudf-linux-64.lock`](dependencies/stock-libcudf-linux-64.lock),
the generator matches every recorded package to a lock entry by name, version,
build and archive sha256. Only install records that match a lock entry publish
provenance files or vouch for a file another package overwrote. Configure
rejects a record that lists a package twice, or whose install records changed
or name another package. Stock mode also requires the record's lock, unchanged,
to hold an entry for every recorded package. `tools/build_native.sh` passes
its lock.

The native test matrix also replays historical cuDF 26.12 resource patches,
and checks the 26.12 view and gather seams, against cuDF at the commit the
patch series is based on: `cudf.commit` in
[`../velox/patches/manifest.json`](../velox/patches/manifest.json).
They read that commit's files from the cuDF git checkout
`CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_SOURCE_DIR` names (default: the checkout beside
the repository; the patched build recipe passes its own clone) with `git cat-file` (`backends/cudf/tools/pinned_cudf.py`), so the
checkout's HEAD and work tree do not matter, and they never fetch, check out
or write there. A checkout without that commit fails these tests with a message
naming it; an absent checkout skips the seam checks with exit 77
(`tests/membership/skips/ctest-cugeo-geometry-cudf`) and fails the patch validators. This test-only
path never supplies build headers or selects the runtime library.

`CUGEO_GEOMETRY_CUDA_PREFIX` selects the installed cugeo-geometry-cuda 0.1.x SDK and defaults
to the manifest's `cugeo_geometry_cuda_sdk` root. The SDK bytes are not gated. The
build identity records its library and header hashes. Before reading SDK
descriptors, cugeo-geometry-cudf compares the loaded `cugeo_geometry_cuda_contract_digest()` with
its compiled `CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST`. At context creation, it also checks the
provider, profile, implementation string and
`CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED` qualification class. Descriptor size, bounds
and reserved-field checks still apply.
It requires the SDK to report exactly the capability set recorded at build time.
Configuration requires the
[header capabilities](../cuda/README.md#header-capabilities) listed in
`CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_CAPABILITIES` (`CMakeLists.txt`) as `find_package`
components, and fails on an SDK prefix holding a stale header. With
`CUGEO_GEOMETRY_CUDF_BUILD_TESTS=ON` it also requires the SDK's `test_support`
component, which an SDK built with `BUILD_TESTING` installs; the build
identity does not depend on it. Reinstalling the SDK needs a cugeo-geometry-cudf rebuild, not a new
manifest.

CMake generates `CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST` from `include/cugeo/geometry/cudf/api.h`.
Before descriptor-dependent calls, pass its 64 bytes and length to
`cugeo_geometry_cudf_get_build_identity`. A contract mismatch returns `CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH`
without accessing the output or diagnostic. Program descriptors carry the same
digest, checked before their record arrays. Exact descriptor sizes and bounds
remain required. Interface changes follow the repository's
[direct-interface rule](../../../AGENTS.md#architecture-rules).

Native package builds consume installed roots named by the manifest and reject
accidental header mixing with an adjacent `../../cudf` checkout. Native consumers
must use a runtime/toolchain ABI compatible with the selected libcudf build. The
public API remains strict C99, while loading the native shared library also loads
its recorded C++ dependency closure. The dependency-free descriptor package
remains relocatable.

Development-manifest preparation accepts only the current content-derived source
and Phase-0 schema identities. It replays the retained inventories and captures
the source manifest through the current producer before writing new development
state:

```sh
uv run python tools/native/prepare_native_dev_manifest.py \
  --retained-manifest <closure>/evidence/phase0-candidate-manifest.json \
  --output-dir <new-directory>
```

The command verifies source, patches, selected artifacts and complete
candidate/runtime/SDK inventories. Retained inputs stay unchanged. It rejects
missing, unknown and mismatched identities before reading their payloads.
A historical source manifest must be verified with its frozen producer; it is
not accepted or converted by the current preparation command. Produce a current
manifest with `backends/cudf/tools/generate_phase0_manifest.py` from the actual dependency
inputs to use a closure for current development.

The optional `--cugeo-geometry-cuda-sdk-root` selects an isolated installed SDK. The
output directory must be fresh and outside every input and selected SDK.
Publication is atomic. The output is mutable development state.

## Package

The `cugeo::geometry_cudf` shared library is the build and
install product. Package tests are opt-in through `CUGEO_GEOMETRY_CUDF_BUILD_TESTS`.
`CUGEO_GEOMETRY_CUDF_BUILD_PROBES` builds the Phase 0 feasibility probes in `probes/`.
`CUGEO_GEOMETRY_CUDF_Q5_RESOURCE_PROBES` adds the explicit-resource probe
`probes/q5_explicit_resources.cpp`. It calls the entry points of the q5 patch
and checks that no temporary reaches a zero-budget current resource, which
stock libcudf does not guarantee, so configure refuses the option unless the
build is in strict-routing mode ([Stock and patched libcudf](#stock-and-patched-libcudf)).

The installed CMake package and `cugeo/geometry/cudf/build_identity.h` expose
`CUGEO_GEOMETRY_CUDF_BUILD_MODE` and `CUGEO_GEOMETRY_CUDF_OPERATIONAL_BACKEND`. The installed
`share/cugeo-geometry-cudf/cugeo-geometry-cudf-build-identity.json`, available through the
CMake variable `CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_FILE`, records the same values as
`build_mode` and `operational_backend`:

| Build | Build mode | Operational flag | JSON operational value |
| --- | --- | --- | --- |
| Native | `native-context` | `1` | `true` |
| Descriptor validation | `descriptor-validation` | `0` | `false` |

A native build executes admitted programs through libcudf and the installed
cugeo-geometry-cuda SDK, imports tables and returns results through the public C ABI.
The flag describes that execution capability; each native router admits only
the operations it implements. It does not promise support for every program
or establish qualification. The JSON `qualification` field remains `false`
in both modes; each exact dependency and hardware build requires independent
qualification. A native build with a custom dependency closure follows the
same rule, regardless of GPU model.

`cugeo_geometry_cudf_get_build_identity` reports the SDK provider, profile and qualification
digest. At configure time, `tools/generate_sdk_identity.py` reads the installed
SDK and generates `native_authority.h` and the private SDK identity that
context creation verifies. A caller obtains the qualification digest for its
context descriptor from the `CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE` record. The complete
backend identity records the sources, toolchain and dependency artifacts
([BUILD_IDENTITY.md](BUILD_IDENTITY.md)).

After installing a native build into its configured prefix, check the package
from a separate consumer build. Replace `<native-prefix>` with that prefix:

```sh
.venv/bin/cmake -S backends/cudf/tests/installed-client \
  -B build/cugeo-geometry-cudf-native-client \
  -DCMAKE_PREFIX_PATH="<native-prefix>" \
  -DCUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND=1
.venv/bin/cmake --build build/cugeo-geometry-cudf-native-client
.venv/bin/ctest --test-dir build/cugeo-geometry-cudf-native-client --output-on-failure
```

The client checks the CMake, header and JSON capability values and keeps
qualification separate. It compiles C99 and C++20 consumers and checks public
ABI calls without creating a CUDA context or executing a query.


## Descriptor-validation build

CPU CI can validate descriptors, install rules, CMake package discovery, and C/C++
consumer compilation without native dependencies. The package toolchain contract
requires C++20 and CMake 3.28 or newer, because this mode loads neither libcudf
nor RMM. Every other configure of this tree needs CMake 4.0, the floor of the
libcudf and RMM package configs, and an older CMake stops before `project()`
with a message naming 4.0. The installed client needs CMake 3.28. The recipe
uses the `.venv/bin/cmake` that `uv sync --all-groups` installs:

```sh
.venv/bin/cmake -S backends/cudf -B build/cugeo-geometry-cudf-package \
  -DCUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY=ON \
  -DCUGEO_GEOMETRY_CUDF_BUILD_TESTS=ON \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/cugeo-geometry-cudf-package/install"
.venv/bin/cmake --build build/cugeo-geometry-cudf-package
.venv/bin/ctest --test-dir build/cugeo-geometry-cudf-package --output-on-failure
.venv/bin/cmake --install build/cugeo-geometry-cudf-package
.venv/bin/cmake -S backends/cudf/tests/installed-client \
  -B build/cugeo-geometry-cudf-installed-client \
  -DCMAKE_PREFIX_PATH="$PWD/build/cugeo-geometry-cudf-package/install" \
  -DCUGEO_GEOMETRY_CUDF_EXPECT_OPERATIONAL_BACKEND=0
.venv/bin/cmake --build build/cugeo-geometry-cudf-installed-client
.venv/bin/ctest --test-dir build/cugeo-geometry-cudf-installed-client --output-on-failure
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

That mode is intentionally marked `build_mode=descriptor-validation`,
`operational_backend=false`, and `qualification=false` in the installed
`share/cugeo-geometry-cudf/cugeo-geometry-cudf-build-identity.json`. It supplies build identity
reporting, external-owner lifetime management, and CPU descriptor validation,
normalization, digesting and deep copy. It
cannot execute queries or be selected as an operational backend.


## cuDF producer streams

Before invoking a cuDF producer that may read pending device data, call
`cugeo_geometry_cudf_context_order_cudf_producer` with the selected context and the live
producer stream. It orders that stream's prior work onto public
`cudf::get_default_stream()` without blocking the host. The current CUDA
context must match the selected context and both streams must be outside
capture. The call preserves the current context and leaves stream ownership
with the caller. Descriptor-validation builds return `CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL`.

## Local Parquet sources

The native C ABI has a two-stage Parquet source lifecycle for SQL planning and
projected execution:

1. `cugeo_geometry_cudf_parquet_source_open` accepts a local `.parquet` file or a directory
   whose top-level `.parquet` files form one dataset. It reads footer schema and
   key-value metadata only. Column and source accessors expose SQL-facing types,
   raw Parquet binary versus UTF-8, and optional GeoParquet metadata before SQL
   compilation.
2. `cugeo_geometry_cudf_parquet_source_read` accepts the plan-derived column names and returns
   a normal ref-counted `cugeo_geometry_cudf_table`. Missing columns are errors. libcudf owns
   the projected device columns; releasing the table retires its stream work,
   allocation reservation, and buffers. The read decodes whole row groups,
   each estimated from its footer as its pages and decoded columns. On the
   context's own device memory it takes as few batches as the device memory
   the context has available admits: when every row group fits, one libcudf
   read returns the table. With an application `device_allocator`, whose
   reuse of freed blocks cuGeo cannot see, each batch holds row groups up to
   an eighth of the read's decoded columns, so a pool that keeps the blocks
   it lent keeps no whole read's pages. Each batch is copied into the output
   before the next is read,
   so the device peak is the output plus one batch's pages and columns. A
   batch's estimate leaves out libcudf's own reader workspace; a batch the
   device memory refuses runs again smaller, and every later batch stays at
   or below half its bytes, or below the largest batch admitted since the
   previous refusal when that is larger
   (`src/parquet_source_complete_read.cpp`). A UTF-8 or binary column whose
   row groups lack the unencoded byte-array size statistic, or whose
   statistics total more bytes than the device can allocate, is assembled
   after the last batch and holds its batch columns until then. The statistic
   sizes the column but does not bound it: when the decoded bytes differ, the
   column's characters are reallocated to the decoded bytes, and the table is
   the one a single read returns. `cugeo_geometry_cudf_parquet_source_read_filtered`
   reads a row filter's column, then decodes the row groups holding a
   selected row, each in batches sized from the device memory the context
   has available. A text equality on a BYTE_ARRAY column filters a batch
   during one libcudf read of the row groups whose TYPE_ORDER min and max
   statistics do not exclude the literal, when that read's literal, pages,
   decoded column, file and row indices and copied matches take no more
   device memory than filtering the whole batch with a BOOL8 mask and INT64
   ordinals would. Every other batch, including one whose decoded row groups
   have dictionary or DELTA_BYTE_ARRAY pages, whose characters the footer
   does not bound, is decoded whole and filtered with the mask and
   ordinals. It gathers each batch's selected
   rows before the next batch decodes. Its device peak while decoding is one
   batch's pages and columns, plus the rows kept so far, plus one more column
   of the kept rows while several batches are joined. A batch's estimate leaves out libcudf's
   own reader workspace; a batch the device memory refuses runs again in
   halves (`src/parquet_source_filtered_read.cpp`).
3. `cugeo_geometry_cudf_table_borrow_column_cuda` exposes a retained table's device buffers.
   A binary/WKB column is represented as offsets, byte chars, and an
   optional Arrow-compatible LSB validity bitmap, with the owning CUDA context
   and producer stream. Both libcudf `STRING` and `LIST<UINT8>` materializations
   of Parquet BYTE_ARRAY use this same borrow shape. Offsets are Int32, or
   Int64 for a consumer that sets `CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS` (`api.h`);
   a column with Int64 offsets refuses any other consumer with
   `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`. Offsets address the exposed
   chars base and may begin above zero for a slice. This is the zero-host-copy
   handoff to cugeo-geometry-cuda WKB decode. The caller must retain the table for the
   complete borrow.

The files of a directory dataset agree on the Parquet schema, the GeoParquet
`geo` declaration and the decoded `ARROW:schema`; a column's `bbox` describes
its own file and may differ between files, also inside the `geo` entry that
`ARROW:schema` carries when the writer put `geo` in the table's schema
metadata (`pq.write_table`, geopandas). The `ARROW:schema` comparison covers
field names, types and their parameters, nullability, dictionary encodings,
children, field metadata and every schema metadata entry, exactly except for
entry order, which Arrow does not compare either, and except for the `pandas`
entry pyarrow and geopandas write: the `start`, `stop` and `step` of each
RangeIndex in its `index_columns` record the file's own rows and may differ,
so files of unequal row count form one dataset; its column entries, index
names and every other index must match as JSON values. Any other difference,
a `pandas` entry that is not JSON or holds a RangeIndex without one integer
`start`, `stop` and nonzero `step`, and an `ARROW:schema` that does not begin
with an Arrow IPC Schema message, is `CUGEO_GEOMETRY_CUDF_IO_ERROR`; a field type newer than
the Arrow format of the pinned nanoarrow is `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. The source keeps every file's key-value
metadata, with its file's source index.

GeoParquet's `geo` key enriches geometry encoding/family/axes/CRS when present;
Parquet WKB columns remain binary and need an explicit SQL decode such as
`ST_GeomFromWKB`. Recognized native GeoParquet columns enter SQL as typed
Geometry and can be selected directly; see
[Input formats](../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md#what-does-this-geometry-column-contain).
Reads materialize only the selected columns.

A source records each file's stamp when it opens (`cugeo_geometry_cudf_file_stamp`, from
`cugeo_geometry_cudf_parquet_source_get_file_stamp` for each of `file_count` files): its
device and inode, size, and nanosecond modification and status-change times.
Every read checks the stamps and fails with `CUGEO_GEOMETRY_CUDF_IO_ERROR` when any differs.

## GeoPackage sources

`cugeo_geometry_cudf_geopackage_source_open` plans one exact feature layer in a clean,
caller-quiescent local file. `cugeo_geometry_cudf_geopackage_source_read` uses batched
KvikIO page reads and device record decoding on the context resource and
stream. Typed attributes and optional Geometry share the selected row
occurrences. Outputs own their storage after source release. The
[GeoPackage contract](contracts/geopackage.md) specifies CRS resolution,
projection, lifetime and structured refusals. Python and `cugeo-geometry-query` use this
ordinary source; no separate probe build is required.

The FileGDB, KML, OSM-PBF and GeoPackage read interfaces accept
`CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED` with a `cugeo_geometry_cudf_decode_rejections` output.
Recoverable malformed geometry retains its attributes and source row identity
until shared query demand requires the geometry. Strict zero options keep
immediate decode errors. The [geometry-input contract](contracts/geometry-inputs.md)
lists the format-specific codes and failures that remain fatal.

## KML sources

Local uncompressed KML uses the [KML source contract](contracts/kml.md).
`cugeo_geometry_cudf_kml_source_open` selects an exact logical layer; omission is accepted
for a single-layer document. The source stages payload bytes through KvikIO
and decodes projected attributes and geometry on the native stream/resource.
Rust, Python and `cugeo-geometry-query` share its layer and format validation.

## Prepared geometry objects

`cugeo_geometry_cudf_prepared_geometry_create` keeps a decoded geometry, and optionally the
Parquet source and its WKB Binary or recognized native GeoParquet column, on
its context under an identity minted once (`src/prepared_geometry.cpp`). A table
whose geometry sidecar names that geometry, its version and the object's identity as the
geometry owner binds the object. The first execution over a frame dense over
every row of the geometry prepares the region index and the object retains
it; later executions, over any table that binds the object, use it instead of
preparing one. A selected, reordered or repeating frame prepares its own.
The retained geometry and index are context bytes
(`cugeo_geometry_cudf_context_get_device_memory`), counted once. An execution leases the
index while it runs; `cugeo_geometry_cudf_prepared_geometry_evict_index` releases an index
no execution leases, and the next use prepares it again. A source-backed
object checks its files' stamps on every execution that binds it and on
`cugeo_geometry_cudf_prepared_geometry_check_source`, and fails with `CUGEO_GEOMETRY_CUDF_IO_ERROR` when
one changed. `cugeo_geometry_cudf_prepared_geometry_get_info` reports the identity, bytes
and the index's preparations, hits, evictions and leases. The geometry and
index are released with the object's last reference and the last execution
using them; tables and results made from them stay valid.
`cugeo-geometry-execution`'s `QuerySession::prepare_geometry` and its registered
tables create objects lazily, at the first query that reads the column whole;
under device memory pressure the session releases idle indexes first and then
idle objects, and the next query that names one creates it again.

`cugeo_geometry_cudf_table_import_arrow` keeps a planar XY native GeoArrow column as the
geometry a query would decode from its member-preserving EWKB (CUGEO_GEOMETRY_CUDA_ANY,
planar XY), rather than the encoded column (`src/arrow_table_import.cpp`). `cugeo_geometry_cudf_table_get_source_geometry` hands
it out, and `cugeo-geometry-execution` makes the table's object for the column from
it at registration, with no decode and no eviction. Each
`cugeo_geometry_cudf_table_select_source_columns` that selects the column exports the WKB
of the selected rows again into storage the selection owns: one blocking
CugeoGeometryCuda export and a copy of the payload per query that reads the column
raw or decodes it as another kind. `cugeo_geometry_cudf_table_select_source_columns_zero_rows`
selects the same columns as zero rows under fresh identities, with no export:
`cugeo-geometry-execution` loads a registered input that no executed stage reads
(every consumer passes a `LIMIT 0`) this way.

`cugeo_geometry_cudf_table_import_arrow_begin`, `_append` and `_finish` register an Arrow
source a batch at a time, as `cugeo_geometry_cudf_table_import_arrow` with
`CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY` registers it in one call. Each append normalizes
its batch into device storage the import owns, charges it to the input
envelope and returns without keeping a reference to the batch, so a stream's
producer holds one batch at a time. Finish concatenates the batches column by
column, so its device peak is the normalized batches plus one column.
`cugeo-geometry-execution` reads Arrow streams this way.

### WGS84 geography

Explicit geography inputs and geometry-to-geography casts use the SDK's
[WGS84 distance-pairs operation](../cuda/contracts/distance-pairs.md#wgs84-geography).
Both distance and radius use meters in sphere and spheroid modes. A NULL mode
returns NULL. Construction retains row states and Z/M for WKT CSV and WKB
sources, including bytea decoded by
`ST_GeomFromWKB` and schema-declared `geoarrow.wkb`. Vector-file sources such
as GeoJSON retain their XY-only admission. Construction folds longitude/latitude
ranges. A registered Arrow field carries explicit geography meaning in
`spatial-cudf.logical-type`. Its GeoArrow extension metadata declares
`"edges":"spherical"` for geographic
edge topology; the Distance Boolean independently selects sphere or spheroid
measurement. SRID and spherical edges alone do not select geography. Mixed
dimension columns declare `CUGEO_GEOMETRY_CUDF_AXES_ANY` and retain each row's axes.

On Arrow import, `spatial-cudf.logical-type=geography` implies spherical
edges when the extension metadata omits `edges`. An explicit `"edges":"planar"`
contradicts that logical type and returns `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`; other
unsupported edge modes return `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. Point Geography results
in native GeoArrow or WKB retain this meaning through registration and host Arrow
round trips, including Auto encoding of XY Points.

An optional installed `cugeo::proj` target supplies CRS classification for
casts with other stored SRIDs. Its library and header identities are recorded
in the native build identity. Without it those casts refuse missing capability;
ordinary planar calls and WGS84 construction do not require it. Casts from a
resolved projected CRS raise `CUGEO_GEOMETRY_CUDF_INVALID_GEOGRAPHY_CRS` (`22023`).
Geography distance and DWithin require the WGS84 SRID 4326.

### Retained source geometry

`cugeo_geometry_cudf_table_geometry_source` selects finite XY Point, LineString and polygonal
columns into the existing source-table owner. A column mixing LineString with
MultiPolygon requires every MultiPolygon row to be EMPTY;
Point/Polygon/MultiPolygon mixtures admit nonempty MultiPolygon. Encoded ingress
decodes once; an existing canonical geometry is retained.
`cugeo_geometry_cudf_table_gather_geometry` adopts the SDK gather directly, preserving
families and EMPTY members.
These operations use SDK row-state leases under the context's host budget.

Native provider admission accepts Point declarations backed by SDK Region
storage, which a gather can retain when only Point rows remain. Family, axes,
SRID, row-domain, identity and allocation checks still apply. Direct Point
ingress retains its Point storage and specialization.

`cugeo_geometry_cudf_table_get_source_geometry` returns a canonical SDK handle for a column
stored solely as geometry. `has_decode_report` distinguishes genuine WKB
provenance from direct adoption or gather. `present_family_mask` excludes NULL
rows, including a typed column whose every row is NULL. Callers must not read
the report when it is absent.

`cugeo_geometry_cudf_table_export_geometry_arrow` exports independent CPU Arrow records
through the table's retained context, including after the caller releases its
context reference. A null array requests metadata only. Qualified Point and
Polygon fields retain native layouts; multipart, LineString or mixed values use
member-preserving EWKB. This export submits no query and retains no encoded
geometry cache. A frontend's logical Session closure still rejects new
computation through that Session.

## OpenStreetMap PBF sources

`cugeo_geometry_cudf_osm_pbf_source_open` requires one exact logical layer and retains its
GPU-decoded source state. Read ordinary projections and optional row ranges
through `cugeo_geometry_cudf_osm_pbf_source_read`; demanded geometry uses the common SDK
records and owner. Points, ways, routes and assembled multipolygons remain
on the device. See the [OSM PBF contract](contracts/osm-pbf-source.md) for
schema, dependency resolution, lifetime, malformed-input and codec semantics.

With `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`, source open emits an `osm_pbf_source` JSON event
on standard error. It separates host framing, context setup/range planning,
completed staging, decode, assembly and host publication in milliseconds,
with compressed/raw/staged/expanded byte and reference counts. Profiling waits
for staging before starting the decode interval; decode and assembly already
complete their streams. Use unprofiled runs for end-to-end latency.

The `osm_pbf_read` event separates ordinary attributes, geometry materialization
(GPU WKB output and SDK normalization), and table publication. Attribute work
completes before the profiled geometry interval begins. These are host-clock
wall intervals, including the calls and waits of each phase, rather than
kernel-only durations.
