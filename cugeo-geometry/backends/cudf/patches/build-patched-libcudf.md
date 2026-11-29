<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Build the patched libcudf 26.12

This page builds the optional patched libcudf 26.12 that gives cugeo-geometry-cudf
strict temporary-resource routing, from a fresh clone and an empty work
directory. The default build, `tools/build_native.sh` with stock libcudf 26.10,
needs none of it
([build from a fresh clone](../README.md#build-from-a-fresh-clone)).

The seven patches add explicit output and temporary resources to the libcudf
entry points cugeo-geometry-cudf calls ([patch inventory](README.md)). When the
dependency manifest lists the six patches in `CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS`
(`CMakeLists.txt`), cugeo-geometry-cudf's configure selects those entry points and
records `strict_temporary_routing=ON` in the build identity.

RMM, libcudf, the cugeo-geometry-cuda SDK and cugeo-geometry-cudf must compile against one
CCCL source tree, because `cuda::mr` resource types cross the libcudf boundary.
Steps 2, 5 and 6 below build RMM and libcudf from the same CCCL clone, and
step 6 checks that every libcudf object that reaches CCCL included that clone.
Step 7 builds the SDK against the CCCL that RMM installed from it, and
cugeo-geometry-cudf's configure rejects an SDK whose recorded CCCL header digest
differs.

## Requirements

- Linux on x86-64 with glibc 2.38 or newer, and `gcc-13` and `g++-13`
  (GCC 13.3 on Ubuntu 24.04). The manifest records the `g++-13` file's hash,
  and cugeo-geometry-cudf's configure requires nvcc's host compiler to be that file.
- `git`, `uv`, and one of `mamba`, `micromamba` or `conda`. The recipe runs
  the repository's standard-library Python scripts with `uv run --no-project`,
  which needs a Python 3.12 or newer and none of the project's dependencies.
  A plain `uv run` would first build the project's Rust extension.
- Network access to `github.com`, `conda.anaconda.org` and NVIDIA's download
  servers. libcudf's configure fetches its other dependencies and the nvCOMP
  binary; their versions come from the rapids-cmake clone pinned in step 2.
- An NVIDIA GPU with a driver for CUDA 13 to run cugeo-geometry-cudf's tests. The
  builds themselves need no GPU.
- About 10 GB of disk in the work directory. Lower `JOBS` on a machine with
  less memory than the one in [What has run](#what-has-run).

## 1. Choose the work directories

Run every command from the `cugeo-geometry` directory of a clone. The sources,
builds and installs go under `WORK`, an empty directory outside the clone;
conda keeps its package cache where it usually lives. `JOBS` is the number of
parallel compiles.

```bash
export WORK=$HOME/patched-libcudf
export RUNTIME=$WORK/runtime
export PATCHES=$PWD/backends/cudf/patches
export JOBS=12
mkdir -p "$WORK/src" "$WORK/build"
```

## 2. Fetch the sources

Fetch each repository at the commit in the table. A fetch by commit needs no
clone of the history.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

| Repository | Commit | Checkout |
| --- | --- | --- |
| CCCL, `https://github.com/NVIDIA/cccl.git` | `0e63d0793e27c2c4a1fe244aa3a1241c9eb6aa5f` | `$WORK/src/cccl` |
| RMM, `https://github.com/rapidsai/rmm.git` | `80d281c51e20fa6af2b964562a1c85e3084c8676` | `$WORK/src/rmm` |
| cuDF, `https://github.com/rapidsai/cudf.git` | `b181934555d271dc59cc783417c30a633dfcebbe` | `$WORK/src/cudf` |
| rapids-cmake, `https://github.com/rapidsai/rapids-cmake.git` | `2e831aab82f4e1f4430d5d3c1b05db26b6089288` | `$WORK/src/rapids-cmake` |

The cuDF commit is the one the patch series applies to
(`cudf.commit` in `backends/velox/patches/manifest.json`). The RMM and
CCCL commits are the ones the cugeo-geometry-cudf closure was built from; their
`VERSION` file and CMake package report 26.12.00 and 3.6.0. rapids-cmake is
the newest commit on its `main` branch that is not later than the cuDF
commit. RMM and cuDF both fetch rapids-cmake from `main` at configure time
unless a source directory is given, and rapids-cmake carries the versions of
every other libcudf dependency, so the recipe passes this clone to both. No
tracked file records which rapids-cmake commit the patched build was first made
with; this one is the recipe's choice.

```bash
fetch() {
  git init -q "$1" && git -C "$1" remote add origin "$2" &&
    git -C "$1" fetch -q --depth 1 origin "$3" && git -C "$1" checkout -q --detach FETCH_HEAD
}
fetch "$WORK/src/cccl" https://github.com/NVIDIA/cccl.git 0e63d0793e27c2c4a1fe244aa3a1241c9eb6aa5f
fetch "$WORK/src/rmm" https://github.com/rapidsai/rmm.git 80d281c51e20fa6af2b964562a1c85e3084c8676
fetch "$WORK/src/cudf" https://github.com/rapidsai/cudf.git b181934555d271dc59cc783417c30a633dfcebbe
fetch "$WORK/src/rapids-cmake" https://github.com/rapidsai/rapids-cmake.git 2e831aab82f4e1f4430d5d3c1b05db26b6089288
```

To build another commit, change the table and the commands together, and
expect the patches to stop applying: the cuDF patches record the preimage
they apply to.

## 3. Apply the seven patches

Apply the first seven 26.12 patches of `patches/patch-ids.json` to the cuDF
clone, in this order. The tool differs per patch because patch 2 has
miscounted hunk headers that only `git apply --recount` accepts and patch 4
fails under GNU patch. The remaining patches use GNU patch, which leaves
`.orig` backups that belong to the pinned source inventory.

| Order | Patch ID | Patch file | Tool |
| --- | --- | --- | --- |
| 1 | `arrow_bool_explicit_temporary_resource` | `cudf-26.12-arrow-bool-explicit-temporary-resource.patch` | GNU patch |
| 2 | `cudf_26_12_cccl_3_6_nvcc13_bool_constant` | `cudf-26.12-cccl-3.6-nvcc13-bool-constant.patch` | `git apply` |
| 3 | `cudf_26_12_streaming_explicit_resources` | `cudf-26.12-streaming-explicit-resources.patch` | GNU patch |
| 4 | `cudf_26_12_streaming_gather_explicit_temporary` | `cudf-26.12-streaming-gather-explicit-temporary.patch` | `git apply` |
| 5 | `cudf_26_12_concatenate_explicit_resources` | `cudf-26.12-concatenate-explicit-resources.patch` | GNU patch |
| 6 | `q5_partition_sort_resources_and_bounded_join` | `cudf-26.12-q5-partition-sort-explicit-resources.patch` | GNU patch |
| 7 | `cudf_26_12_row_preprocessing_explicit_resources` | `cudf-26.12-row-preprocessing-explicit-resources.patch` | GNU patch |

The 26.12 patches after these in `patch-ids.json` (equality and nullable
logic) are not part of this build.

```bash
apply() {
  if [ "$1" = gnu ]; then
    patch -p1 --batch --forward -s -d "$WORK/src/cudf" < "$PATCHES/cudf-26.12-$2.patch"
  else
    git -C "$WORK/src/cudf" apply --recount -p1 "$PATCHES/cudf-26.12-$2.patch"
  fi
}
apply gnu arrow-bool-explicit-temporary-resource
apply git cccl-3.6-nvcc13-bool-constant
apply gnu streaming-explicit-resources
apply git streaming-gather-explicit-temporary
apply gnu concatenate-explicit-resources
apply gnu q5-partition-sort-explicit-resources
apply gnu row-preprocessing-explicit-resources
rm -f "$WORK/src/cudf/cpp/include/cudf/detail/concatenate_masks.hpp.orig" \
      "$WORK/src/cudf/cpp/src/copying/concatenate.cu.orig"
```

The two `rm` targets are backups GNU patch leaves when it applies patch 5 and
that the pinned inventory does not contain.

Check the patched tree against that inventory. The check hashes every file
outside `.git` (4,884 files) and compares the digest with
`cudf.base_inventory_sha256` in the manifest; a patch applied with the wrong
tool, out of order or twice changes the digest and the command exits 1.

```bash
uv run --no-project python - "$WORK/src/cudf" <<'PY'
import json, sys
from pathlib import Path
from tools.native.source_inventory import inventory, inventory_digest

files = inventory(Path(sys.argv[1]))
expected = json.load(open("backends/velox/patches/manifest.json"))["cudf"]["base_inventory_sha256"]
actual = inventory_digest(files)
print(len(files), "files", actual)
sys.exit(0 if actual == expected else 1)
PY
```

## 4. Create the CUDA runtime prefix

The runtime prefix holds the CUDA toolkit, CMake and Ninja. Steps 5 and 6 install
RMM and CCCL into it, so cugeo-geometry-cudf's configure finds the toolkit, RMM and
CCCL under one root.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
mamba create -y -p "$RUNTIME" --override-channels -c conda-forge \
  cuda-version=13.4 cuda-nvcc cuda-cudart-dev cuda-profiler-api \
  cuda-nvrtc-dev libnvjitlink-dev libcufile-dev "cmake>=4.0" ninja
```

conda resolves the newest builds of these packages for CUDA 13.4. The manifest
in step 8 records the resulting files, so a later resolve produces a different
manifest.

## 5. Build and install RMM

Configure RMM with the CCCL clone as its source. RMM's install copies that
CCCL into `$RUNTIME/include/rapids` and its CMake package into
`$RUNTIME/lib/rapids/cmake/cccl`, which the SDK and cugeo-geometry-cudf use.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
"$RUNTIME/bin/cmake" -S "$WORK/src/rmm/cpp" -B "$WORK/build/rmm" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$RUNTIME/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER="$RUNTIME/bin/nvcc" \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCUDAToolkit_ROOT="$RUNTIME" -DCMAKE_PREFIX_PATH="$RUNTIME" \
  -DCMAKE_INSTALL_PREFIX="$RUNTIME" -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF \
  -DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE="$WORK/src/rapids-cmake" \
  -DCPM_CCCL_SOURCE="$WORK/src/cccl"
"$RUNTIME/bin/cmake" --build "$WORK/build/rmm" --parallel "$JOBS"
"$RUNTIME/bin/cmake" --install "$WORK/build/rmm"
```

`CMAKE_CUDA_ARCHITECTURES=89` is the Ada architecture of the machine in
[What has run](#what-has-run). Use your GPU's compute capability (`nvidia-smi
--query-gpu=compute_cap --format=csv,noheader`, without the dot) here and in
steps 6 to 9.

## 6. Build and install libcudf

Configure libcudf with `CPM_CCCL_SOURCE` set to the same CCCL clone and
install it into its own prefix. libcudf's CMake sets the library's install
RPATH to `$ORIGIN` whatever the caller passes, so after the install
`backends/cudf/tools/set_libcudf_rpath.cmake` sets the run path to
`$ORIGIN` and the runtime library directory, and fails unless `readelf` reads
that run path back.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
"$RUNTIME/bin/cmake" -S "$WORK/src/cudf/cpp" -B "$WORK/build/cudf" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$RUNTIME/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER="$RUNTIME/bin/nvcc" \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCUDAToolkit_ROOT="$RUNTIME" -DCMAKE_PREFIX_PATH="$RUNTIME" \
  -DCMAKE_INSTALL_PREFIX="$WORK/cudf-install" \
  -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DCUDF_BUILD_TESTUTIL=OFF \
  -DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE="$WORK/src/rapids-cmake" \
  -DCPM_CCCL_SOURCE="$WORK/src/cccl"
"$RUNTIME/bin/cmake" --build "$WORK/build/cudf" --parallel "$JOBS"
"$RUNTIME/bin/cmake" --install "$WORK/build/cudf"
"$RUNTIME/bin/cmake" -DLIBRARY="$WORK/cudf-install/lib/libcudf.so" -DRUNPATH="$RUNTIME/lib" \
  -P backends/cudf/tools/set_libcudf_rpath.cmake
```

Check that libcudf compiled against the CCCL clone and no other. CPM must have
resolved CCCL to the clone and fetched none, and every object that reaches
CCCL must list a header from the clone. Each command fails when it finds
nothing to compare.

```bash
grep -x "CCCL_SOURCE_DIR:STATIC=$WORK/src/cccl" "$WORK/build/cudf/CMakeCache.txt"
test ! -e "$WORK/build/cudf/_deps/cccl-src"
(cd "$WORK/build/cudf" && "$RUNTIME/bin/ninja" -t deps) |
  grep "__cccl/version.h" | sort | uniq -c | tee "$WORK/build/cudf-cccl-version-deps.txt"
test -s "$WORK/build/cudf-cccl-version-deps.txt"
! grep -v "$WORK/src/cccl/" "$WORK/build/cudf-cccl-version-deps.txt" | grep -q .
```

## 7. Build and install the cugeo-geometry-cuda SDK

Build the SDK against the CCCL package RMM installed. Build it with
`BUILD_TESTING=ON` when step 9 builds cugeo-geometry-cudf's tests, which need the SDK's
`test_support` component.

```bash
LINK="-Wl,-rpath,$RUNTIME/lib -Wl,-rpath-link,$RUNTIME/lib -L$RUNTIME/lib"
"$RUNTIME/bin/cmake" -S backends/cuda -B "$WORK/build/cugeo-geometry-cuda" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$RUNTIME/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER="$RUNTIME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCUDAToolkit_ROOT="$RUNTIME" -DCCCL_DIR="$RUNTIME/lib/rapids/cmake/cccl" \
  -DCMAKE_EXE_LINKER_FLAGS="$LINK" -DCMAKE_SHARED_LINKER_FLAGS="$LINK" \
  -DCMAKE_MODULE_LINKER_FLAGS="$LINK" \
  -DCUGEO_GEOMETRY_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON \
  -DCMAKE_INSTALL_PREFIX="$WORK/cugeo-geometry-cuda-sdk"
"$RUNTIME/bin/cmake" --build "$WORK/build/cugeo-geometry-cuda" --parallel "$JOBS"
"$RUNTIME/bin/cmake" --install "$WORK/build/cugeo-geometry-cuda"
```

## 8. Write the dependency manifest

cugeo-geometry-cudf's configure verifies a manifest of the installed closure: the patched
source tree and its patches, the libcudf, RMM and compiler files, and the
installed inventories of libcudf, the runtime prefix and the SDK
(`cmake/VerifyNativeDependencies.cmake`).
`tools/generate_phase0_manifest.py` writes it under
`$WORK/evidence/` from the paths below. Write it after the last install into
`$RUNTIME`, because the manifest hashes every file of that prefix. Pass the
seven patches as `ID=PATH`, in the order of step 3; the generator requires
`patches/patch-ids.json` to list each file under its ID.

```bash
uv run --no-project python backends/cudf/tools/generate_phase0_manifest.py \
  --closure-root "$WORK" \
  --cudf-source "$WORK/src/cudf" --cudf-origin "$WORK/src/cudf" \
  --rmm-origin "$WORK/src/rmm" --cccl-origin "$WORK/src/cccl" \
  --candidate-root "$WORK/cudf-install" --runtime-root "$RUNTIME" \
  --spatial-root "$WORK/cugeo-geometry-cuda-sdk" \
  --candidate-library "$WORK/cudf-install/lib/libcudf.so" \
  --rmm-library "$RUNTIME/lib/librmm.so" \
  --cmake-cache "$WORK/build/cudf/CMakeCache.txt" \
  --cccl-dir "$RUNTIME/lib/rapids/cmake/cccl" \
  --cuda-compiler "$RUNTIME/bin/nvcc" --cxx-compiler /usr/bin/g++-13 \
  --cuda-version 13.4 \
  --patch arrow_bool_explicit_temporary_resource=$PATCHES/cudf-26.12-arrow-bool-explicit-temporary-resource.patch \
  --patch cudf_26_12_cccl_3_6_nvcc13_bool_constant=$PATCHES/cudf-26.12-cccl-3.6-nvcc13-bool-constant.patch \
  --patch cudf_26_12_streaming_explicit_resources=$PATCHES/cudf-26.12-streaming-explicit-resources.patch \
  --patch cudf_26_12_streaming_gather_explicit_temporary=$PATCHES/cudf-26.12-streaming-gather-explicit-temporary.patch \
  --patch cudf_26_12_concatenate_explicit_resources=$PATCHES/cudf-26.12-concatenate-explicit-resources.patch \
  --patch q5_partition_sort_resources_and_bounded_join=$PATCHES/cudf-26.12-q5-partition-sort-explicit-resources.patch \
  --patch cudf_26_12_row_preprocessing_explicit_resources=$PATCHES/cudf-26.12-row-preprocessing-explicit-resources.patch
```

The generator prints the path of `phase0-candidate-manifest.json`. The
manifest records the SDK's files, but configure reads the SDK from
`CUGEO_GEOMETRY_CUDA_PREFIX`, so reinstalling the SDK needs a cugeo-geometry-cudf rebuild and
no new manifest. It stores absolute paths: move none of the directories after
this step.

## 9. Configure, build and test cugeo-geometry-cudf

Configure cugeo-geometry-cudf against the libcudf install, the runtime prefix, the
SDK and the manifest. The configure runs the manifest checks first and stops at
the first mismatch, naming the file or digest. `CMAKE_PREFIX_PATH` must hold
only the libcudf install and the runtime prefix. The SDK comes from
`CUGEO_GEOMETRY_CUDA_PREFIX`. `CUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_SOURCE_DIR` names the cuDF
clone, which the patch-contract tests read at the pinned commit with
`git cat-file`. libcudf links kvikio statically and installs no package for it,
so `kvikio_DIR` names the kvikio build tree of the libcudf build; only the
tests use it. That static library needs `libcurl` after it on the link line,
which `CMAKE_CXX_STANDARD_LIBRARIES` supplies from the runtime prefix.
`CUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR` holds the SHA-256-checked source
archives configure downloads. `Python3_EXECUTABLE` is that interpreter, which runs the manifest checks
and the tests' repository scripts. `LINK` is the variable of step 7.
The `cugeo_geometry_cudf_libcudf_defect_*` tests expect `minmax-allocation-failure`
fixed from the configured libcudf version, which is 26.12 here (fixed in 26.10.00
by rapidsai/cudf#23752), so the recipe passes no defect list.
`CUGEO_GEOMETRY_CUDF_LIBCUDF_FIXED_DEFECTS` is for defects a patch fixes in a libcudf
below the recorded fix version.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
PYTHON=$(uv run --no-project python -c 'import sys; print(sys.executable)')
"$RUNTIME/bin/cmake" -S backends/cudf -B "$WORK/build/cugeo-geometry-cudf" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$RUNTIME/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER="$RUNTIME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCUDAToolkit_ROOT="$RUNTIME" -DCCCL_DIR="$RUNTIME/lib/rapids/cmake/cccl" \
  -DCMAKE_PREFIX_PATH="$WORK/cudf-install;$RUNTIME" \
  -DCMAKE_EXE_LINKER_FLAGS="$LINK" -DCMAKE_SHARED_LINKER_FLAGS="$LINK" \
  -DCMAKE_MODULE_LINKER_FLAGS="$LINK" -DCMAKE_CXX_STANDARD_LIBRARIES=-lcurl \
  -DCUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST="$WORK/evidence/phase0-candidate-manifest.json" \
  -DCUGEO_GEOMETRY_CUDA_PREFIX="$WORK/cugeo-geometry-cuda-sdk" \
  -DCUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR="$WORK/source-archives" \
  -DCUGEO_GEOMETRY_CUDF_PATCH_CONTRACT_SOURCE_DIR="$WORK/src/cudf" \
  -DCUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES=89 -DCUGEO_GEOMETRY_CUDF_BUILD_TESTS=ON \
  -Dkvikio_DIR="$WORK/build/cudf/_deps/kvikio-build" \
  -DPython3_EXECUTABLE="$PYTHON"
"$RUNTIME/bin/cmake" --build "$WORK/build/cugeo-geometry-cudf" --parallel "$JOBS"
```

The configure fails when the manifest and the installed files disagree. After
a successful configure, `$WORK/build/cugeo-geometry-cudf/cugeo-geometry-cudf-build-identity.json`
records `strict_temporary_routing` as `ON` and the resolved libcudf 26.12.0
and CCCL 3.6.0.

Run the tests through the GPU admission wrapper:

```bash
tools/gpu_run -- "$RUNTIME/bin/ctest" --test-dir "$WORK/build/cugeo-geometry-cudf" --output-on-failure
```

The library is `$WORK/build/cugeo-geometry-cudf/libcugeo_geometry_cudf.so`.

## Scope

- The build has no reviewed or production-approved status.
- conda resolves the runtime prefix when step 4 runs, and the rapids-cmake
  commit is the recipe's choice (step 2). A later run writes its own manifest
  and need not reproduce an earlier run's digests.

## What has run

- The recipe ran with the nine-patch series this page applied before
  `configurable-install-rpath` and `concatenate-initcheck-initialization`
  were retired, on an x86-64 machine with an Ada GPU (compute capability 8.9)
  and 125 GB of memory, with `JOBS=12`; conda resolved CUDA 13.4.92 and
  CMake 4.4.4.
- With the seven patches, step 3 has run: the patched tree reproduces the
  pinned inventory, 4,884 files. Steps 4 to 9, the `set_libcudf_rpath.cmake`
  run path and the CTest run with `minmax-allocation-failure` expected fixed
  have not run with the seven patches.
