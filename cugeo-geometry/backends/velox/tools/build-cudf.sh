#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the libcudf of patches/manifest.json, the manifest's cuDF base with its
# cuDF series applied, offline, and lay it out as a RAPIDS root for build.sh.
#
# Builder. Owns: the layout of <prefix> below. It fetches nothing and never
# writes to --sources or --runtime.
#
#   backends/velox/tools/build-cudf.sh --sources DIR --runtime DIR
#       --prefix DIR --arch SM [--jobs N] [--cxx FILE] [--compiler-cache MODE]
#
#   --sources DIR   the base tree: DIR/cudf (inventory equal to the manifest's
#                   base_inventory_sha256), DIR/cccl and the CPM sources in DIR/deps
#   --runtime DIR   installed CUDA and RMM runtime whose include/rapids holds that CCCL
#                   (bin/nvcc, lib/librmm.so, lib/cmake/rmm, include/curl, lib/libcurl.so)
#   --prefix DIR    output root; refused when DIR/sources exists:
#                   sources/        copies of cudf (patched in place, with
#                                   cudf.identity.json), cccl and deps
#                   build/cudf/     libcudf's CMake tree
#                   install/cudf/   installed libcudf, run path $ORIGIN and --runtime/lib
#                   rapids/         cudf-install -> install/cudf, runtime -> --runtime,
#                                   and cudf.identity.json, written last; the --rapids
#                                   ROOT of build.sh, whose configure compares that
#                                   identity with the manifest
#   --arch SM       CUDA architecture, for example 89
#   --jobs N        parallel build jobs (default: nproc)
#   --cxx FILE      C++ and CUDA host compiler (default:
#                   /usr/bin/<gcc -dumpmachine>-g++-13, the compiler of the
#                   cugeo-geometry-cudf closure)
#   --compiler-cache MODE
#                   none, auto or ccache (tools/compiler_cache.sh; default
#                   $CUGEO_COMPILER_CACHE, else none)
#
# prepare-velox.py cudf refuses a base whose inventory differs from the
# manifest (exit 7) and a series that does not apply (exit 8). The copied CCCL
# must hold the headers --runtime installs under include/rapids (cuda, nv, cub,
# thrust), byte for byte and with the same CCCL_VERSION; a missing, empty or
# different set exits 1 before configure. Configure fails when CPM resolves
# CCCL anywhere but sources/cccl. CURL headers and its shared target must resolve
# inside --runtime. Publication requires a nonempty set of libcudf CURL imports,
# their definitions in that library, and its required ELF dependency. Exit status
# is nonzero on the first failing step.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
usage() { sed -n '8,9p' "$0" >&2; exit 2; }
cxx=/usr/bin/$(gcc -dumpmachine)-g++-13

sources="" runtime="" prefix="" arch="" jobs=$(nproc) cache=${CUGEO_COMPILER_CACHE:-none}
while [ $# -gt 0 ]; do
  case $1 in
    --sources) sources=${2:?}; shift 2 ;;
    --runtime) runtime=${2:?}; shift 2 ;;
    --prefix) prefix=${2:?}; shift 2 ;;
    --arch) arch=${2:?}; shift 2 ;;
    --jobs) jobs=${2:?}; shift 2 ;;
    --cxx) cxx=${2:?}; shift 2 ;;
    --compiler-cache) cache=${2:?}; shift 2 ;;
    *) usage ;;
  esac
done
[ -n "$sources" ] && [ -n "$runtime" ] && [ -n "$prefix" ] && [ -n "$arch" ] || usage
for path in "$sources/cudf/cpp/CMakeLists.txt" "$sources/cccl" "$sources/deps/CPM_0.42.0.cmake" \
    "$runtime/bin/nvcc" "$runtime/include/curl/curl.h" "$runtime/lib/libcurl.so" \
    "$repo/.venv/bin/cmake" "$repo/.venv/bin/python" "$cxx"; do
  [ -e "$path" ] || { echo "build-cudf.sh: missing $path" >&2; exit 1; }
done
sources=$(realpath "$sources") runtime=$(realpath "$runtime")
for path in "$runtime/include/curl"/* "$runtime/lib/libcurl.so"; do
  case $(realpath "$path") in
    "$runtime"/*) ;;
    *) echo "build-cudf.sh: CURL input $path resolves outside $runtime" >&2; exit 1 ;;
  esac
done
mkdir -p "$prefix"
prefix=$(realpath "$prefix")
src=$prefix/sources
[ ! -e "$src" ] || { echo "build-cudf.sh: $src exists; use a new --prefix" >&2; exit 1; }
log() { printf '[cugeo-geometry-velox build-cudf] %s\n' "$*" >&2; }
cache_args=$("$repo/tools/compiler_cache.sh" --mode "$cache" cmake-args) ||
  { echo "build-cudf.sh: tools/compiler_cache.sh refused --compiler-cache $cache" >&2; exit 1; }

log "copy the base tree into $src"
mkdir -p "$src"
cp -a "$sources/cudf" "$sources/cccl" "$sources/deps" "$src/"
"$repo/.venv/bin/python" "$here/prepare-velox.py" cudf --source "$src/cudf"
"$repo/.venv/bin/python" - "$src/cccl" "$runtime" <<'PY'
import hashlib
import re
import sys
from pathlib import Path

cccl, runtime = Path(sys.argv[1]), Path(sys.argv[2])
pairs = [("libcudacxx/include/cuda", "include/rapids/cuda"), ("libcudacxx/include/nv", "include/rapids/nv"),
         ("cub/cub", "include/rapids/cub"), ("thrust/thrust", "include/rapids/thrust")]


def version(path: Path) -> str | None:
    found = re.search(r"#\s*define\s+CCCL_VERSION\s+(\d+)", path.read_text()) if path.is_file() else None
    return found.group(1) if found else None


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


copied = version(cccl / "libcudacxx/include/cuda/std/__cccl/version.h")
installed = version(runtime / "include/rapids/cuda/std/__cccl/version.h")
if copied is None or installed is None or copied != installed:
    sys.exit(f"build-cudf.sh: CCCL_VERSION {copied} in {cccl} and {installed} in {runtime}/include/rapids "
             "must both exist and match")
count = differ = 0
for source, target in pairs:
    for header in sorted(p for p in (cccl / source).rglob("*") if p.is_file()):
        count += 1
        other = runtime / target / header.relative_to(cccl / source)
        differ += not other.is_file() or digest(header) != digest(other)
    for header in (p for p in (runtime / target).rglob("*") if p.is_file()):
        differ += not (cccl / source / header.relative_to(runtime / target)).is_file()
if not count or differ:
    sys.exit(f"build-cudf.sh: {cccl} holds {count} CCCL headers, {differ} of them missing from or different in "
             f"{runtime}/include/rapids, or present only there; the runtime installs another CCCL")
print(f"CCCL {copied}: {count} headers match {runtime}/include/rapids")
PY

cpm=()
for dep in bs_thread_pool cuco dlpack flatbuffers kvikio nanoarrow roaring rtcx xxhash zstd; do
  cpm+=("-DCPM_${dep}_SOURCE=$src/deps/$dep-src")
done
launcher=()
[ -z "$cache_args" ] || mapfile -t launcher <<<"$cache_args"
mkdir -p "$prefix/build"
cat >"$prefix/build/runtime-curl.cmake" <<'CMAKE'
find_package(CURL MODULE REQUIRED GLOBAL)
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/curl-library.txt" CONTENT "$<TARGET_FILE:CURL::libcurl>\n")
CMAKE
log "configure $prefix/build/cudf (sm_$arch)"
"$repo/.venv/bin/cmake" -S "$src/cudf/cpp" -B "$prefix/build/cudf" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$repo/.venv/bin/ninja" "${launcher[@]}" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DCMAKE_CUDA_COMPILER="$runtime/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$cxx" -DCMAKE_CXX_COMPILER="$cxx" \
  -DCUDAToolkit_ROOT="$runtime" -DCMAKE_PREFIX_PATH="$runtime" \
  -DCMAKE_PROJECT_CUDF_INCLUDE="$prefix/build/runtime-curl.cmake" \
  -DCURL_NO_CURL_CMAKE=ON -DCURL_INCLUDE_DIR="$runtime/include" \
  -DCURL_LIBRARY_RELEASE="$runtime/lib/libcurl.so" -DCURL_LIBRARY_DEBUG="$runtime/lib/libcurl.so" \
  -DCMAKE_INSTALL_PREFIX="$prefix/install/cudf" \
  -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DCUDF_BUILD_TESTUTIL=OFF \
  -DCPM_DOWNLOAD_LOCATION="$src/deps/CPM_0.42.0.cmake" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_RAPIDS-CMAKE="$src/deps/rapids-cmake-src" \
  -DFETCHCONTENT_SOURCE_DIR_NVCOMP_PROPRIETARY_BINARY="$src/deps/nvcomp_proprietary_binary-src" \
  -DCPM_CCCL_SOURCE="$src/cccl" "${cpm[@]}"
if [ "$(realpath "$(cat "$prefix/build/cudf/curl-library.txt")")" != "$(realpath "$runtime/lib/libcurl.so")" ]; then
  echo "build-cudf.sh: CURL target did not resolve to $runtime/lib/libcurl.so" >&2
  exit 1
fi
if ! grep -qx "CCCL_SOURCE_DIR:STATIC=$src/cccl" "$prefix/build/cudf/CMakeCache.txt" ||
    [ -d "$prefix/build/cudf/_deps/cccl-src" ]; then
  echo "build-cudf.sh: CPM did not resolve CCCL to $src/cccl" >&2
  exit 1
fi
log "build with $jobs jobs"
"$repo/.venv/bin/cmake" --build "$prefix/build/cudf" --parallel "$jobs"
"$repo/.venv/bin/cmake" --install "$prefix/build/cudf" >/dev/null
"$repo/.venv/bin/cmake" -DLIBRARY="$prefix/install/cudf/lib/libcudf.so" -DRUNPATH="$runtime/lib" \
  -P "$repo/backends/cudf/tools/set_libcudf_rpath.cmake"
"$repo/.venv/bin/python" - "$prefix/install/cudf/lib/libcudf.so" "$runtime/lib/libcurl.so" <<'PY'
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

library, curl = (Path(value).resolve() for value in sys.argv[1:])


def symbols(path, mode):
    text = subprocess.check_output(["nm", "-D", mode, str(path)], text=True)
    return {line.split()[-1].split("@")[0] for line in text.splitlines() if line.split()}


imports = {name for name in symbols(library, "--undefined-only") if name.startswith("curl_")}
missing = imports - symbols(curl, "--defined-only")
dynamic = subprocess.check_output(["readelf", "-d", str(library)], text=True)
curl_dynamic = subprocess.check_output(["readelf", "-d", str(curl)], text=True)
soname = re.findall(r"\(SONAME\).*\[([^\]]+)\]", curl_dynamic)
needed = re.findall(r"\(NEEDED\).*\[([^\]]+)\]", dynamic)
if not imports or missing or len(soname) != 1 or soname[0] not in needed:
    sys.exit(f"build-cudf.sh: invalid CURL closure: {len(imports)} imports, missing definitions "
             f"{sorted(missing)}, SONAME {soname}, required libraries {needed}")
print(json.dumps({"library": str(library), "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
                  "curl": str(curl), "curl_sha256": hashlib.sha256(curl.read_bytes()).hexdigest(),
                  "curl_imports": sorted(imports), "needed": needed}, sort_keys=True))
PY
mkdir -p "$prefix/rapids"
ln -sfn "$prefix/install/cudf" "$prefix/rapids/cudf-install"
ln -sfn "$runtime" "$prefix/rapids/runtime"
cp "$src/cudf.identity.json" "$prefix/rapids/cudf.identity.json"
log "built; pass --rapids $prefix/rapids to build.sh"
