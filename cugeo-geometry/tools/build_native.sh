#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build cuGeo's native libraries from a fresh clone against stock libcudf.
#
# Builder. Owns: the stock-libcudf dependency spec below, its generated lock
# per conda platform, backends/cudf/dependencies/stock-libcudf-linux-64.lock
# on x86-64 and stock-libcudf-linux-aarch64.lock on aarch64 (each written only
# by the `lock` step on a host of that platform), and the layout of <prefix>.
#
#   tools/build_native.sh [--prefix DIR] [--jobs N] [--arch SM] [--tests]
#                         [--sanitizer PATH] [--compiler-cache MODE]
#                         [--cugeo-proj-prefix DIR | --without-cugeo-proj]
#                         [--velox-rapids ROOT] [--velox-clone DIR]
#                         [--velox-deps DIR] [--velox-downloads DIR] [step...]
#   tools/build_native.sh lock-check [LOCK...]
#
# Steps (default: env sdk manifest proj cudf check; proj is left out with
# --cugeo-proj-prefix or --without-cugeo-proj):
#   env       create <prefix>/env from the lock: libcudf, RMM, the CCCL that RMM
#             installs, the CUDA toolkit, GCC, CMake, Ninja and Python. An env
#             this step completed from the same lock is reused; any other
#             <prefix>/env is removed and created again
#   sdk       build cugeo-geometry-cuda into <prefix>/cugeo-geometry-cuda-build, compiled
#             against the env's CCCL, install it into an emptied staging
#             prefix and replace <prefix>/cugeo-geometry-cuda-sdk with that install
#             once it is complete. A file with the bytes of the replaced
#             install keeps its timestamp and every other file has the install
#             time, so an incremental cugeo-geometry-cudf build recompiles what
#             includes a changed header and nothing else
#   manifest  write <prefix>/evidence/phase0-candidate-manifest.json for the env
#             (tools/native/prebuilt_package_manifest.py)
#   proj      build this checkout's cugeo-proj with CUDA for --arch with Cargo
#             (target directory <prefix>/cugeo-proj-target) and install it,
#             with its packaging-only CMake project, into <prefix>/cugeo-proj
#             (cugeo-proj/docs/cpp-api.md). The CUDA build environment is
#             cugeo-proj's (tools/cugeo_proj_dev/build/contract.py) over the
#             env's nvcc. PROJ is the one PROJ_LIB_DIR names, else the one
#             pkg-config describes, and the library's run path holds its
#             directory, so a process loads the PROJ it was built against
#   cudf      configure and build cugeo-geometry-cudf in <prefix>/cugeo-geometry-cudf-build,
#             with the source archives of
#             backends/cudf/dependencies/source-archives.lock kept in
#             <prefix>/source-archives, and CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ ON over
#             the cugeo-proj install in <prefix>/cugeo-proj or the one
#             --cugeo-proj-prefix names, or OFF with --without-cugeo-proj. Each
#             configure sets the option; one that changes the tree's earlier
#             value logs the change
#   check     load <prefix>/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so with the env's
#             Python and print the export line below
#   interop   configure and build cudf-interop in <prefix>/cugeo-geometry-cudf-interop-build
#             against the env's libcudf and <prefix>/cugeo-geometry-cuda-sdk; with
#             --tests its ctests run repository tools with the uv project's
#             <checkout>/.venv/bin/python, refused when it is missing
#   velox     build the cugeo-geometry-velox adapter and its ctests in
#             <prefix>/cugeo-geometry-velox (backends/velox/tools/build.sh)
#             against <prefix>/cugeo-geometry-cuda-sdk and the patched cuDF of
#             --velox-rapids, with the host's g++-13 and that root's nvcc;
#             refused without --velox-rapids
#   pylibcudf build the pinned Python Arrow owner-release producer with
#             tools/pylibcudf/build.py, using this prefix's env; see
#             tools/pylibcudf/README.md for its wheel and uv lock contract
#   lock      re-solve the spec for the host's platform with conda, holding
#             that platform's PINNED builds through CONDA_PINNED_PACKAGES, and
#             rewrite its lock only when lock-check passes on the solve.
#             Refuses mamba, whose 2.x releases ignore CONDA_PINNED_PACKAGES,
#             and CONDA_PINNED_PACKAGES and condarc pinned_packages from the
#             caller
#
# lock-check verifies that each LOCK (default: every committed
# backends/cudf/dependencies/stock-libcudf-*.lock) has a
# `# platform:` line naming linux-64 or linux-aarch64 and a package row for
# every build PINNED_<that platform> holds. It prints each failure and exits
# 1 if any LOCK fails.
#
# Options:
#   --prefix DIR  output root (default: <checkout>/build/native); refused when
#                 inside the cudf checkout beside this one, whose headers
#                 cugeo-geometry-cudf's configure rejects
#   --jobs N      parallel compile jobs (default: $CUGEO_RUNNER_JOB_CPUS, the CPUs
#                 a CI runner pool gives one job, else nproc); a set
#                 CUGEO_RUNNER_JOB_CPUS that is not a positive integer exits 2
#                 before any step
#   --arch SM     CUDA architecture, for example 89 (default: the first GPU's
#                 compute capability from nvidia-smi); a given SM that is not
#                 a positive integer exits 2 before any step
#   --tests       also build the SDK, cugeo-geometry-cudf and cudf-interop test suites
#   --sanitizer PATH
#                 the compute-sanitizer the SDK, cugeo-geometry-cudf and cudf-interop
#                 sanitizer ctests run (CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER;
#                 default: the env's, whose version can be older than a ctest
#                 needs, and that ctest then skips)
#   --cugeo-proj-prefix DIR
#                 build cugeo-geometry-cudf over the installed cugeo::proj C target in
#                 DIR/lib/cmake/cugeo_proj instead of <prefix>/cugeo-proj
#   --without-cugeo-proj
#                 configure cugeo-geometry-cudf with CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=OFF:
#                 ST_Transform is refused as missing_capability
#   --compiler-cache MODE
#                 none, auto or ccache (default: $CUGEO_COMPILER_CACHE, else
#                 none): compile through the ccache settings of
#                 tools/compiler_cache.sh, whose header lists them. Each build
#                 step logs its hits; with the default prefix, worktrees share
#                 entries
#   --velox-rapids ROOT
#                 the RAPIDS root of backends/velox/tools/build-cudf.sh
#                 (<its prefix>/rapids): the libcudf of
#                 backends/velox/patches/manifest.json and its runtime
#   --velox-clone DIR, --velox-deps DIR, --velox-downloads DIR
#                 persistent caches the velox step passes to build.sh as
#                 --velox-clone, --deps-cache and --velox-downloads; without
#                 them it fetches Velox, its Ubuntu packages and its
#                 third-party archives into <prefix>/cugeo-geometry-velox
#
# Needs: Linux on x86-64 or aarch64 with glibc 2.38 or newer, an NVIDIA driver for CUDA 13.0
# or newer, network access to conda.anaconda.org for `env` and to github.com
# for a source archive <prefix>/source-archives lacks, for the proj step the
# Rust toolchain, PROJ 9.4 or newer and libtiff 4.5.1 or newer with their
# development files (cugeo-proj/AGENTS.md) and crates.io or Cargo's cache for
# cugeo-proj's Cargo.lock, and one of micromamba,
# mamba or conda (CONDA selects one explicitly; `lock` needs conda). Every compiler,
# CMake, library and the CUDA toolkit (13.4) of the SDK, cugeo-geometry-cudf and
# cudf-interop come from the env; nothing is read from /usr/local/cuda or an
# adjacent checkout except the compute-sanitizer --sanitizer names. The interop
# step with --tests needs `uv sync`. The velox step also needs the host's
# g++-13 and gcc-13, `uv sync --all-groups` (its CMake and Python come from
# <checkout>/.venv), the Rust toolchain and network access for what its caches
# lack.
#
# Runs on one prefix wait for each other (<prefix>/.build_native.lock).
#
# Prints `export CUGEO_GEOMETRY_CUDF_LIBRARY=...` when the library is built. Exit
# status is nonzero on the first failing step.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
# The host's conda platform and conda compiler triplet; the env, its lock and
# every compiler path follow them.
case $(uname -m) in
  x86_64) PLATFORM=linux-64 ;;
  aarch64) PLATFORM=linux-aarch64 ;;
  *) echo "build_native: unsupported host architecture $(uname -m); needs x86_64 or aarch64" >&2; exit 2 ;;
esac
TRIPLET=$(uname -m)-conda-linux-gnu
LOCK=$REPO/backends/cudf/dependencies/stock-libcudf-$PLATFORM.lock
# cuda-version is 13.3 or newer: an older ptxas emits Blackwell cubins without
# the BSYNC workaround (EIATTR_NVSAL_SW_WAR), which an r615 or newer driver then
# recompiles at load on datacenter parts, a warning compute-sanitizer counts as
# an error.
SPEC=(
  "libcudf=26.10.02=cuda13*"
  "librmm=26.10"
  "cuda-version=13.4"
  "cuda-nvcc"
  "cuda-cudart-dev"
  "cuda-profiler-api"
  "gcc_$PLATFORM=13"
  "gxx_$PLATFORM=13"
  "cmake>=4.0"
  "ninja"
  "python=3.12"
)
# Per platform, the builds the lock step holds and lock-check requires, so that
# a re-solve moves only the packages SPEC changes; drop a hold to let its
# package move.
PINNED_linux_64=(
  "binutils_impl_linux-64==2.46.1=default_hfdba357_102"
  "binutils_linux-64==2.46.1=default_h4852527_102"
  "ld_impl_linux-64==2.46.1=default_hbd61a6d_102"
  "libcurl==8.22.0=ha042cf0_0"
  "libedit==3.1.20250104=pl5321h373387f_1"
  "libpython==3.12.15=h0c77377_0_cpython"
  "libsqlite==3.53.4=h0737f62_102"
  "libsystemd0==262=h26e0ef7_2"
  "libudev1==262=h26e0ef7_2"
  "python==3.12.15=h5f976f7_0_cpython"
)
PINNED_linux_aarch64=(
  "binutils_impl_linux-aarch64==2.46.1=default_h5f4c503_103"
  "binutils_linux-aarch64==2.46.1=default_hf1166c9_103"
  "ld_impl_linux-aarch64==2.46.1=default_h1979696_103"
  "libedit==3.1.20260512=pl5321hc48eb74_0"
  "libpython==3.12.15=h3cfa5a6_2_cpython"
  "libsqlite==3.54.1=h399dd60_0"
  "libsystemd0==262=hd1ea486_2"
  "libudev1==262=hd1ea486_2"
  "python==3.12.15=h94ad73b_2_cpython"
)
pinned=PINNED_${PLATFORM//-/_}[@]
PINNED=("${!pinned}")
CHANNELS=(-c rapidsai -c conda-forge)

PREFIX=$REPO/build/native
JOBS=
ARCH= ARCH_GIVEN=
TESTS=OFF
CUGEO_PROJ_PREFIX= WITH_CUGEO_PROJ=ON
SANITIZER=
CACHE_MODE=${CUGEO_COMPILER_CACHE:-none}
VELOX_RAPIDS= VELOX_CLONE= VELOX_DEPS= VELOX_DOWNLOADS=
STEPS=()
LOCK_CHECK=()
if [ "${1:-}" = lock-check ]; then
  shift
  LOCK_CHECK=("$@")
  [ $# -gt 0 ] || LOCK_CHECK=("$REPO"/backends/cudf/dependencies/stock-libcudf-*.lock)
  set --
fi
while [ $# -gt 0 ]; do
  case $1 in
    --prefix) PREFIX=$2; shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    --arch) ARCH=$2; ARCH_GIVEN=1; shift 2 ;;
    --tests) TESTS=ON; shift ;;
    --cugeo-proj-prefix) CUGEO_PROJ_PREFIX=$2; shift 2 ;;
    --without-cugeo-proj) WITH_CUGEO_PROJ=OFF; shift ;;
    --sanitizer) SANITIZER=$2; shift 2 ;;
    --compiler-cache) CACHE_MODE=$2; shift 2 ;;
    --velox-rapids) VELOX_RAPIDS=$2; shift 2 ;;
    --velox-clone) VELOX_CLONE=$2; shift 2 ;;
    --velox-deps) VELOX_DEPS=$2; shift 2 ;;
    --velox-downloads) VELOX_DOWNLOADS=$2; shift 2 ;;
    -h|--help) sed -n '/^set -euo/q;2,$p' "$0"; exit 0 ;;
    env|sdk|manifest|proj|cudf|check|interop|velox|pylibcudf|lock) STEPS+=("$1"); shift ;;
    *) echo "build_native: unknown argument $1" >&2; exit 2 ;;
  esac
done
if [ -n "$CUGEO_PROJ_PREFIX" ] && [ "$WITH_CUGEO_PROJ" = OFF ]; then
  echo "build_native: --cugeo-proj-prefix and --without-cugeo-proj exclude each other" >&2
  exit 2
fi
if [ ${#STEPS[@]} -eq 0 ]; then
  STEPS=(env sdk manifest proj cudf check)
  [ -z "$CUGEO_PROJ_PREFIX" ] && [ "$WITH_CUGEO_PROJ" = ON ] || STEPS=(env sdk manifest cudf check)
fi
if [ -n "${CUGEO_RUNNER_JOB_CPUS+set}" ] && ! [[ $CUGEO_RUNNER_JOB_CPUS =~ ^[1-9][0-9]*$ ]]; then
  echo "build_native: CUGEO_RUNNER_JOB_CPUS must be a positive integer, not '$CUGEO_RUNNER_JOB_CPUS'" >&2
  exit 2
fi
if [ -n "$ARCH_GIVEN" ] && ! [[ $ARCH =~ ^[1-9][0-9]*$ ]]; then
  echo "build_native: --arch must be a CUDA architecture number such as 86, not '$ARCH'" >&2
  exit 2
fi
[ -n "$JOBS" ] || JOBS=${CUGEO_RUNNER_JOB_CPUS:-$(nproc)}

log() { printf '[build_native] %s\n' "$*" >&2; }
fail() { log "error: $*"; exit 1; }

# Prints one line per failure of lock FILE: an unreadable file, package rows
# of other than one platform subdirectory (linux-64 or linux-aarch64), a
# `# platform:` line missing or naming another, or a build PINNED_<platform>
# holds that no package row names.
lock_hold_problems() {
  local file=$1 platform pins pin row holds
  if [ ! -r "$file" ]; then echo "$file: unreadable"; return; fi
  platform=$(grep -v '^#' "$file" | grep -o '/linux-[a-z0-9_]*/' | sort -u | tr -d /)
  if [ "$platform" != linux-64 ] && [ "$platform" != linux-aarch64 ]; then
    echo "$file: package rows name platforms '${platform//$'\n'/ }', not one of linux-64 and linux-aarch64"
    return
  fi
  [ "$(sed -n 's/^# platform: //p' "$file")" = "$platform" ] ||
    echo "$file: no single '# platform: $platform' line"
  pins=PINNED_${platform//-/_}[@]
  holds=("${!pins}")
  [ ${#holds[@]} -gt 0 ] || echo "PINNED_${platform//-/_}: holds no build"
  for pin in "${holds[@]}"; do
    if ! [[ $pin =~ ^([^=]+)==([^=]+)=([^=]+)$ ]]; then
      echo "PINNED_${platform//-/_}: $pin is not name==version=build"
      continue
    fi
    row=/${BASH_REMATCH[1]}-${BASH_REMATCH[2]}-${BASH_REMATCH[3]}
    # One reader: a `grep | grep -q` pipeline under pipefail fails when the
    # match ends the reader before the writer is done (SIGPIPE).
    awk -v conda="$row.conda" -v bz2="$row.tar.bz2" \
      '!/^#/ && (index($0, conda) || index($0, bz2)) { found = 1; exit } END { exit !found }' "$file" ||
      echo "$file: no package row holds $pin"
  done
}

# lock-check reads no prefix and exits before any step.
if [ ${#LOCK_CHECK[@]} -gt 0 ]; then
  failed=
  for file in "${LOCK_CHECK[@]}"; do
    problems=$(lock_hold_problems "$file")
    if [ -n "$problems" ]; then
      printf '%s\n' "$problems" >&2
      failed=1
    else
      log "lock-check: $file has a package row for every hold of its platform"
    fi
  done
  [ -z "$failed" ] || fail "lock-check: a lock failed"
  exit 0
fi

# The cudf checkout cugeo-geometry-cudf's configure rejects (_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT
# in backends/cudf/CMakeLists.txt): beside this checkout, or for a
# linked worktree beside the checkout that owns the git metadata.
forbidden_cudf_root() {
  local root common
  root=$(realpath -m "$REPO/../../cudf")
  if [ ! -e "$root" ] && common=$(git -C "$REPO" rev-parse --path-format=absolute \
      --git-common-dir 2>/dev/null); then
    root=$(realpath -m "$(dirname "$common")/../cudf")
  fi
  echo "$root"
}

FORBIDDEN=$(forbidden_cudf_root)
if [ -e "$FORBIDDEN" ]; then
  case "$(realpath -m "$PREFIX")/" in
    "$FORBIDDEN"/*) fail "--prefix $PREFIX is inside the cudf checkout $FORBIDDEN" ;;
  esac
fi
mkdir -p "$PREFIX"
PREFIX=$(cd "$PREFIX" && pwd)
# One build_native.sh at a time per prefix: the sdk step replaces the installed
# prefix, and every later step reads it.
exec 9>"$PREFIX/.build_native.lock"
flock -n 9 || { log "waiting for another build_native.sh on $PREFIX"; flock 9; }
ENV=$PREFIX/env
LOGS=$PREFIX/logs
mkdir -p "$LOGS"
CACHE_STATS=$LOGS/compiler-cache.stats
CACHE_PROBE=$("$REPO/tools/compiler_cache.sh" --mode "$CACHE_MODE" cmake-args)
CACHE_ON=0
[ -z "$CACHE_PROBE" ] || CACHE_ON=1

HOST_COMPILER=$ENV/bin/$TRIPLET-g++

# Sets CACHE_ARGS for a configure of build directory $1. With the cache on,
# the launchers of tools/compiler_cache.sh; the env must exist, because the
# CUDA launcher hashes its host compiler. With the cache off, an empty
# launcher only for a language whose cached launcher is cuGeo's (namespace
# cugeo), so a launcher the user set stays and a fresh configure is main's.
cache_args() {
  local language
  CACHE_ARGS=()
  if [ "$CACHE_ON" = 1 ]; then
    mapfile -t CACHE_ARGS < <("$REPO/tools/compiler_cache.sh" --mode "$CACHE_MODE" \
      --stats-log "$CACHE_STATS" --cuda-host-compiler "$HOST_COMPILER" cmake-args)
    [ ${#CACHE_ARGS[@]} -eq 3 ] || fail "tools/compiler_cache.sh printed no launcher"
    return
  fi
  for language in C CXX CUDA; do
    if grep -q "^CMAKE_${language}_COMPILER_LAUNCHER:[A-Z]*=.*;namespace=cugeo;" "$1/CMakeCache.txt" 2>/dev/null; then
      CACHE_ARGS+=("-DCMAKE_${language}_COMPILER_LAUNCHER=")
    fi
  done
}

# Fails unless the compiler record of this CMake matches the selected host
# compiler. A cache entry alone can change while a compiler record does not.
check_host_compiler() {
  local build=$1 language=$2 selected configured record compiler launcher resolved pair label value
  local version cache_key
  selected=$(realpath -e -- "$HOST_COMPILER") || fail "selected host compiler $HOST_COMPILER is missing"
  version=$("$ENV/bin/cmake" --version) || fail "cannot identify CMake for $build; use a fresh build directory/prefix"
  version=${version%%$'\n'*}
  [[ $version =~ ^cmake\ version\ ([0-9]+\.[0-9]+\.[0-9]+)$ ]] ||
    fail "cannot identify CMake version for $build; use a fresh build directory/prefix"
  version=${BASH_REMATCH[1]}
  case $language in
    CUDA) cache_key=CMAKE_CUDA_HOST_COMPILER ;;
    CXX) cache_key=CMAKE_CXX_COMPILER ;;
    *) fail "unknown compiler language $language for $build" ;;
  esac
  record=$build/CMakeFiles/$version/CMake${language}Compiler.cmake
  [ -f "$record" ] ||
    fail "$build has no current CMake $language compiler record; use a fresh build directory/prefix"
  [ -f "$build/CMakeCache.txt" ] ||
    fail "$build has no CMake cache; use a fresh build directory/prefix"
  configured=$(sed -n "s/^${cache_key}:[A-Z]*=//p" "$build/CMakeCache.txt")
  compiler=$(sed -n "s/^set(${cache_key} \"\\([^\"]*\\)\")$/\\1/p" "$record")
  local comparisons=("cache:$configured" "compiler record:$compiler")
  if [ "$language" = CUDA ]; then
    launcher=$(sed -n 's/^set(CMAKE_CUDA_HOST_LINK_LAUNCHER "\([^"]*\)")$/\1/p' "$record")
    comparisons+=("host link launcher:$launcher")
  fi
  for pair in "${comparisons[@]}"; do
    label=${pair%%:*} value=${pair#*:}
    resolved=
    if [[ $value = /* ]]; then resolved=$(realpath -e -- "$value" 2>/dev/null) || resolved=; fi
    [ -n "$resolved" ] && [ "$resolved" = "$selected" ] ||
      fail "$build $language $label is '${value}', not $HOST_COMPILER; use a fresh build directory/prefix"
  done
}

# Runs a command with its output in <prefix>/logs/<name>.log and reports the
# elapsed time; on failure prints the log's tail.
run() {
  local name=$1; shift
  local start=$SECONDS
  log "$name: running (log: $LOGS/$name.log)"
  if ! "$@" >"$LOGS/$name.log" 2>&1; then
    tail -n 40 "$LOGS/$name.log" >&2
    fail "$name failed after $((SECONDS - start)) s; full log: $LOGS/$name.log"
  fi
  log "$name: done in $((SECONDS - start)) s"
}

# CMake gives CUDAHOSTCXX precedence over CMAKE_CUDA_HOST_COMPILER. These
# configures select the CUDA host compiler explicitly in toolchain_args.
run_toolchain_configure() {
  local name=$1; shift
  run "$name" env -u CUDAHOSTCXX "$@"
}

# Runs a build step like `run`, and with the compiler cache on logs the step's
# cache hits from the stats log ccache appends to.
run_build() {
  local name=$1
  if [ "$CACHE_ON" = 1 ]; then : >"$CACHE_STATS"; fi
  run "$@"
  [ "$CACHE_ON" = 1 ] || return 0
  local hits
  "$REPO/tools/compiler_cache.sh" --mode "$CACHE_MODE" log-stats "$CACHE_STATS" >"$LOGS/$name.compiler-cache.log"
  hits=$(sed -n '/^ *Hits:/{s/^ *//;s/  */ /g;p;q;}' "$LOGS/$name.compiler-cache.log")
  log "$name: compiler cache ${hits:-no compiles}"
}

conda_tool() {
  if [ -n "${CONDA:-}" ]; then echo "$CONDA"; return; fi
  local tool
  for tool in micromamba mamba conda; do
    if command -v "$tool" >/dev/null 2>&1; then command -v "$tool"; return; fi
  done
  fail "none of micromamba, mamba or conda is on PATH; install one (for example Miniforge) or set CONDA"
}

detect_arch() {
  [ -n "$ARCH" ] && return
  command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is not on PATH; pass --arch"
  ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')
  [[ $ARCH =~ ^[0-9]+$ ]] || fail "could not read a compute capability from nvidia-smi; pass --arch"
}

# The sanitizer of an SDK, cugeo-geometry-cudf or cudf-interop configure, set on
# every configure so that neither PATH nor an earlier --sanitizer chooses it.
sanitizer_args() {
  local sanitizer=${SANITIZER:-$ENV/bin/compute-sanitizer}
  [ -x "$sanitizer" ] || fail "compute-sanitizer $sanitizer is not an executable"
  SANITIZER_ARGS=(-DCUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER="$sanitizer")
}

# Sets TOOLCHAIN for a configure of build directory $1 and asks CMake's file
# API there for the codemodel and the configure inputs, which
# tools/gate_scope_map.py reads.
toolchain_args() {
  cache_args "$1"
  mkdir -p "$1/.cmake/api/v1/query"
  touch "$1/.cmake/api/v1/query/codemodel-v2" "$1/.cmake/api/v1/query/cmakeFiles-v1"
  # The conda linker searches only its sysroot; without an activated env it
  # needs the env's lib for the transitive closure (libcudart, libstdc++), and
  # executables need it at run time.
  local link="-Wl,-rpath,$ENV/lib -Wl,-rpath-link,$ENV/lib -L$ENV/lib"
  TOOLCHAIN=(
    -DCMAKE_EXE_LINKER_FLAGS="$link"
    -DCMAKE_SHARED_LINKER_FLAGS="$link"
    -DCMAKE_MODULE_LINKER_FLAGS="$link"
    -G Ninja
    -DCMAKE_MAKE_PROGRAM="$ENV/bin/ninja"
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER="$ENV/bin/$TRIPLET-gcc"
    -DCMAKE_CXX_COMPILER="$HOST_COMPILER"
    -DCMAKE_CUDA_COMPILER="$ENV/bin/nvcc"
    -DCMAKE_CUDA_HOST_COMPILER="$HOST_COMPILER"
    -DCUDAToolkit_ROOT="$ENV"
    -DCCCL_DIR="$ENV/lib/rapids/cmake/cccl"
    "${CACHE_ARGS[@]}"
  )
}

step_lock() {
  local tool scratch pins problems
  tool=${CONDA:-conda}
  tool=$(command -v "$tool") || fail "lock cannot find $tool; it needs conda (CONDA=...)"
  [ "$(basename "$tool")" = conda ] ||
    fail "lock refuses $tool: it solves with conda, because mamba 2 ignores the CONDA_PINNED_PACKAGES holds (CONDA=...)"
  [ -z "${CONDA_PINNED_PACKAGES+set}" ] || fail "lock refuses CONDA_PINNED_PACKAGES from the caller; holds live in PINNED_${PLATFORM//-/_}"
  [ "$("$tool" config --show pinned_packages)" = "pinned_packages: []" ] ||
    fail "lock refuses condarc pinned_packages ($tool config --show pinned_packages); holds live in PINNED_${PLATFORM//-/_}"
  pins=$(IFS='&'; echo "${PINNED[*]}")
  scratch=$(mktemp -d "$PREFIX/lock.XXXXXX")
  CONDA_PINNED_PACKAGES=$pins run lock-solve "$tool" create -y -q -p "$scratch/env" --override-channels "${CHANNELS[@]}" "${SPEC[@]}"
  {
    echo "# Generated by tools/build_native.sh lock; do not edit."
    echo "# Spec: ${SPEC[*]}"
    echo "# Pinned: ${PINNED[*]}"
    echo "# Channels: ${CHANNELS[*]}"
    "$tool" list --explicit --sha256 -p "$scratch/env" | grep -v '^# \(This file\|\$ conda\|created-by\)'
  } >"$scratch/lock"
  problems=$(lock_hold_problems "$scratch/lock")
  [ -z "$problems" ] || { printf '%s\n' "$problems" >&2; fail "lock: the solve fails lock-check; kept it in $scratch/lock, $LOCK unchanged"; }
  mkdir -p "$(dirname "$LOCK")"
  mv "$scratch/lock" "$LOCK"
  rm -rf "$scratch"
  log "wrote $LOCK"
}

# <prefix>/env.lock-sha256 holds the SHA-256 of the lock the env step last
# completed; it is absent while the step runs or after it fails.
step_env() {
  [ -f "$LOCK" ] || fail "missing lock $LOCK"
  local stamp=$PREFIX/env.lock-sha256 digest
  digest=$(sha256sum "$LOCK" | cut -d' ' -f1)
  if [ -e "$ENV" ]; then
    if [ "$(cat "$stamp" 2>/dev/null)" = "$digest" ]; then
      log "env: reusing $ENV, created from this lock"
      return
    fi
    log "env: $ENV is incomplete or from another lock; removing it"
    rm -rf "$ENV"
  fi
  rm -f "$stamp"
  run env "$(conda_tool)" create -y -q -p "$ENV" --file "$LOCK"
  [ -d "$ENV/lib/rapids/cmake/cccl" ] || fail "the env has no RAPIDS CCCL package"
  echo "$digest" >"$stamp"
}

# cmake --install gives a header the timestamp of its source, which a consumer's
# object built in between can postdate, and ninja then keeps that object. So
# every file installed into $1 that has the bytes of its copy in the installed
# prefix $2 takes that copy's timestamp, and every other file, a new header
# included, the current time. Without $2 every file is new. A link is dated
# after the files, by its logical path: unchanged when its text and the bytes it
# resolves to are, else the file it resolves to is new. Every link in $1 must
# resolve to a file inside $1, whether or not it changed. A scan that fails
# stops the step, before the install is published.
date_installed_files() {
  local file target root scan
  root=$(realpath "$1")
  scan=$PREFIX/cugeo-geometry-cuda-sdk.scan
  rm -rf "$scan"
  mkdir "$scan"
  (cd "$1" && find . -type f -print0) >"$scan/files" || fail "listing the files installed in $1 failed"
  (cd "$1" && find . -type l -print0) >"$scan/links" || fail "listing the links installed in $1 failed"
  while IFS= read -r -d '' file; do
    target=$(realpath -e "$1/$file") && [[ $target == "$root"/* ]] ||
      fail "the installed link $file does not resolve to a file inside $1"
  done <"$scan/links"
  while IFS= read -r -d '' file; do
    if [ -f "$2/$file" ] && cmp -s "$1/$file" "$2/$file"; then
      touch -r "$2/$file" "$1/$file"
    else
      touch "$1/$file"
    fi
  done <"$scan/files"
  while IFS= read -r -d '' file; do
    if [ "$(readlink "$1/$file")" = "$(readlink "$2/$file" 2>/dev/null)" ] && cmp -s "$1/$file" "$2/$file" 2>/dev/null; then
      touch -h -r "$2/$file" "$1/$file"
    else
      touch "$(realpath -e "$1/$file")"
      touch -h "$1/$file"
    fi
  done <"$scan/links"
  rm -rf "$scan"
}

step_sdk() {
  detect_arch
  toolchain_args "$PREFIX/cugeo-geometry-cuda-build"
  sanitizer_args
  run_toolchain_configure sdk-configure "$ENV/bin/cmake" -S "$REPO/backends/cuda" \
    -B "$PREFIX/cugeo-geometry-cuda-build" "${TOOLCHAIN[@]}" "${SANITIZER_ARGS[@]}" \
    -DCUGEO_GEOMETRY_CUDA_ARCHITECTURES="$ARCH" -DBUILD_TESTING="$TESTS" \
    -DCMAKE_INSTALL_PREFIX="$PREFIX/cugeo-geometry-cuda-sdk"
  check_host_compiler "$PREFIX/cugeo-geometry-cuda-build" CUDA
  run_build sdk-build "$ENV/bin/cmake" --build "$PREFIX/cugeo-geometry-cuda-build" --parallel "$JOBS"
  # The installed package rejects a prefix holding headers it did not install,
  # so each install goes into an emptied staging prefix that no consumer reads.
  # Only a complete, dated install replaces the installed prefix.
  local sdk=$PREFIX/cugeo-geometry-cuda-sdk staged=$PREFIX/cugeo-geometry-cuda-sdk.staged
  rm -rf "$staged"
  run sdk-install "$ENV/bin/cmake" --install "$PREFIX/cugeo-geometry-cuda-build" --prefix "$staged"
  date_installed_files "$staged" "$sdk"
  rm -rf "$sdk"
  mv "$staged" "$sdk"
}

step_manifest() {
  [ -d "$PREFIX/cugeo-geometry-cuda-sdk" ] || fail "run the sdk step first"
  run manifest "$ENV/bin/python" "$REPO/tools/native/prebuilt_package_manifest.py" \
    --output-root "$PREFIX" --candidate-root "$ENV" \
    --spatial-root "$PREFIX/cugeo-geometry-cuda-sdk" \
    --cxx-compiler "$HOST_COMPILER" --lock "$LOCK"
}

CUGEO_PROJ_SOURCE=$(realpath -m "$REPO/../cugeo-proj")

step_proj() {
  [ -z "$CUGEO_PROJ_PREFIX" ] && [ "$WITH_CUGEO_PROJ" = ON ] ||
    fail "proj installs into $PREFIX/cugeo-proj, which --cugeo-proj-prefix and --without-cugeo-proj do not select"
  [ -f "$CUGEO_PROJ_SOURCE/Cargo.toml" ] || fail "no cugeo-proj source at $CUGEO_PROJ_SOURCE"
  [ -x "$ENV/bin/nvcc" ] || fail "run the env step first"
  command -v cargo >/dev/null 2>&1 || fail "proj needs cargo, the Rust toolchain of $CUGEO_PROJ_SOURCE/rust-toolchain.toml"
  detect_arch
  local proj_lib=${PROJ_LIB_DIR:-} cuda=() target=$PREFIX/cugeo-proj-target
  if [ -z "$proj_lib" ]; then
    proj_lib=$(pkg-config --variable=libdir proj) && [ -n "$proj_lib" ] ||
      fail "proj needs PROJ: pkg-config describes no proj; install its development files or set PROJ_LIB_DIR"
  fi
  [ -d "$proj_lib" ] || fail "PROJ library directory $proj_lib does not exist"
  mapfile -t cuda < <(cd "$CUGEO_PROJ_SOURCE" && CUDACXX="$ENV/bin/nvcc" "$ENV/bin/python" -c '
from tools.cugeo_proj_dev.build.contract import cuda_environment
for name, value in cuda_environment().items():
    print(f"{name}={value}")') && [ ${#cuda[@]} -gt 0 ] ||
    fail "cugeo-proj's CUDA build contract found no CUDA build environment under $ENV"
  log "proj: PROJ from $proj_lib, CUDA architecture $ARCH"
  run_build proj-build env -C "$CUGEO_PROJ_SOURCE" "${cuda[@]}" PROJ_LIB_DIR="$proj_lib" CUGEO_PROJ_CUDA_ARCHS="$ARCH" \
    cargo build --locked --release --features cuda --lib --jobs "$JOBS" --target-dir "$target"
  run proj-configure "$ENV/bin/cmake" -S "$CUGEO_PROJ_SOURCE" -B "$PREFIX/cugeo-proj-package" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$ENV/bin/ninja" \
    -DCUGEO_PROJ_LIBRARY_FILE="$target/release/libcugeo_proj.so" \
    -DCMAKE_INSTALL_PREFIX="$PREFIX/cugeo-proj"
  run proj-install "$ENV/bin/cmake" --install "$PREFIX/cugeo-proj-package"
}

# Sets PROJ_ARGS, the CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ arguments of the cudf
# configure.
proj_args() {
  PROJ_ARGS=(-DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=OFF)
  [ "$WITH_CUGEO_PROJ" = ON ] || return 0
  local prefix=${CUGEO_PROJ_PREFIX:-$PREFIX/cugeo-proj} package
  package=$(realpath -e "$prefix/lib/cmake/cugeo_proj") ||
    fail "no installed cugeo_proj package in $prefix: run the proj step, pass --cugeo-proj-prefix or --without-cugeo-proj"
  [ -f "$package/cugeo_proj-config.cmake" ] || fail "missing $package/cugeo_proj-config.cmake"
  PROJ_ARGS=(-DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=ON -Dcugeo_proj_DIR="$package")
}

step_cudf() {
  detect_arch
  proj_args
  toolchain_args "$PREFIX/cugeo-geometry-cudf-build"
  local manifest=$PREFIX/evidence/phase0-candidate-manifest.json
  local parquet_args=() previous= cache=$PREFIX/cugeo-geometry-cudf-build/CMakeCache.txt
  [ ! -f "$cache" ] || previous=$(sed -n 's/^CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=//p' "$cache")
  if [ -n "$previous" ] && [ "$previous" != "$WITH_CUGEO_PROJ" ]; then
    log "cudf: CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ changes from $previous to $WITH_CUGEO_PROJ in $PREFIX/cugeo-geometry-cudf-build"
  fi
  if [ "$TESTS" = ON ]; then
    parquet_args=(-DCUGEO_GEOMETRY_CUDF_LIVE_PARQUET_SOURCE="$REPO/crates/execution/tests/fixtures/spatialbench-q8-local-files/building-nonnull.parquet")
  fi
  [ -f "$manifest" ] || fail "run the manifest step first"
  sanitizer_args
  run_toolchain_configure cudf-configure "$ENV/bin/cmake" -S "$REPO/backends/cudf" \
    -B "$PREFIX/cugeo-geometry-cudf-build" "${TOOLCHAIN[@]}" "${SANITIZER_ARGS[@]}" \
    -DCUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST="$manifest" \
    -DCUGEO_GEOMETRY_CUDA_PREFIX="$PREFIX/cugeo-geometry-cuda-sdk" \
    -DCUGEO_GEOMETRY_CUDF_STOCK_CUDF=ON "${PROJ_ARGS[@]}" \
    -DCUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR="$PREFIX/source-archives" \
    -DCUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES="$ARCH" \
    -DCUGEO_GEOMETRY_CUDF_BUILD_TESTS="$TESTS" "${parquet_args[@]}" \
    -DPython3_EXECUTABLE="$ENV/bin/python"
  check_host_compiler "$PREFIX/cugeo-geometry-cudf-build" CUDA
  run_build cudf-build "$ENV/bin/cmake" --build "$PREFIX/cugeo-geometry-cudf-build" --parallel "$JOBS"
}

step_pylibcudf() {
  detect_arch
  run pylibcudf uv run --no-project python "$REPO/tools/pylibcudf/build.py" \
    --native-env "$ENV" --work-dir "$PREFIX/pylibcudf-build" \
    --wheel-dir "${CUGEO_PYLIBCUDF_WHEEL_DIR:-$REPO/../build/dev/pylibcudf/wheels}" --arch "$ARCH" --jobs "$JOBS"
}

step_check() {
  local library=$PREFIX/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so
  [ -f "$library" ] || fail "run the cudf step first"
  run check "$ENV/bin/python" - "$library" <<'PY'
import ctypes, sys
library = ctypes.CDLL(sys.argv[1])
print(f"loaded {sys.argv[1]}")
PY
  echo "export CUGEO_GEOMETRY_CUDF_LIBRARY=$library"
}

step_interop() {
  interop_preflight
  toolchain_args "$PREFIX/cugeo-geometry-cudf-interop-build"
  [ -d "$PREFIX/cugeo-geometry-cuda-sdk" ] || fail "run the sdk step first"
  sanitizer_args
  run_toolchain_configure interop-configure "$ENV/bin/cmake" -S "$REPO/backends/cudf-interop" \
    -B "$PREFIX/cugeo-geometry-cudf-interop-build" "${TOOLCHAIN[@]}" "${SANITIZER_ARGS[@]}" \
    -DCMAKE_PREFIX_PATH="$ENV;$PREFIX/cugeo-geometry-cuda-sdk" \
    -DCUGEO_GEOMETRY_CUDF_INTEROP_BUILD_TESTS="$TESTS" \
    -DPython3_EXECUTABLE="$TOOL_PYTHON"
  check_host_compiler "$PREFIX/cugeo-geometry-cudf-interop-build" CXX
  run_build interop-build "$ENV/bin/cmake" --build "$PREFIX/cugeo-geometry-cudf-interop-build" --parallel "$JOBS"
}

# The interpreter of the ctests that run repository tools: the uv project's,
# whose groups hold the tools' imports, which the env's Python lacks.
TOOL_PYTHON=$REPO/.venv/bin/python
interop_preflight() {
  [ "$TESTS" = OFF ] || [ -x "$TOOL_PYTHON" ] ||
    fail "interop --tests: no $TOOL_PYTHON, which runs the cudf-interop layer check; run uv sync in $REPO"
}

velox_preflight() {
  [ -n "$VELOX_RAPIDS" ] || fail "velox needs --velox-rapids, the <prefix>/rapids root that backends/velox/tools/build-cudf.sh writes"
  [ -e "$VELOX_RAPIDS/cudf.identity.json" ] ||
    fail "velox: $VELOX_RAPIDS has no cudf.identity.json; build it with backends/velox/tools/build-cudf.sh"
}

step_velox() {
  velox_preflight
  [ -d "$PREFIX/cugeo-geometry-cuda-sdk" ] || fail "run the sdk step first"
  detect_arch
  local triplet caches=()
  triplet=$(gcc -dumpmachine)
  [ -z "$VELOX_CLONE" ] || caches+=(--velox-clone "$VELOX_CLONE")
  [ -z "$VELOX_DEPS" ] || caches+=(--deps-cache "$VELOX_DEPS")
  [ -z "$VELOX_DOWNLOADS" ] || caches+=(--velox-downloads "$VELOX_DOWNLOADS")
  run velox "$REPO/backends/velox/tools/build.sh" --scratch "$PREFIX/cugeo-geometry-velox" \
    --rapids "$VELOX_RAPIDS" --sdk "$PREFIX/cugeo-geometry-cuda-sdk" --arch "$ARCH" --jobs "$JOBS" \
    --compiler-cache "$CACHE_MODE" "${caches[@]}" \
    -- -DCMAKE_CXX_COMPILER="/usr/bin/$triplet-g++-13" -DCMAKE_C_COMPILER="/usr/bin/$triplet-gcc-13"
}

for step in "${STEPS[@]}"; do
  case $step in interop) interop_preflight ;; velox) velox_preflight ;; esac
done
for step in "${STEPS[@]}"; do "step_$step"; done
