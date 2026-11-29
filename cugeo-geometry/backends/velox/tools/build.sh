#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the cugeo-geometry-velox adapter and its ctest tree from a fresh clone.
#
# Builder. Owns: the layout of <scratch> and of the cache directories below.
#
#   backends/velox/tools/build.sh --scratch DIR --rapids ROOT --sdk PREFIX --arch SM
#       [--velox-clone DIR] [--deps-cache DIR] [--velox-downloads DIR] [--jobs N]
#       [--compiler-cache MODE] [-- extra CMake arguments]
#
#   --scratch DIR   output root, created when missing:
#                   velox-clone/   Velox clone holding the manifest commit (unless --velox-clone)
#                   velox-source/  patched snapshot (prepare-velox.py velox) and its .identity.json
#                   deps/, debs/   ubuntu-deps.sh prefix and deps.stamp.json (deps/ links to
#                                  --deps-cache when given)
#                   adapter-build/ the adapter's CMake tree; ctest --test-dir runs it
#   --rapids ROOT   installed closure with cudf-install/, runtime/ and cudf.identity.json
#                   (build-cudf.sh writes all three). When ROOT/runtime/bin/nvcc exists it
#                   compiles CUDA, with ROOT/runtime as CUDAToolkit_ROOT, so the
#                   compiler matches the closure's CUDA headers; otherwise
#                   configure-cudf.sh's /usr/local/cuda/bin/nvcc does.
#   --sdk PREFIX    installed cugeo-geometry-cuda SDK (DEVELOPMENT.md builds one)
#   --arch SM       CUDA architecture, for example 89 or 103
#   --velox-clone DIR
#                   persistent Velox clone, kept clean: created when DIR is missing or
#                   empty, and the manifest commit fetched into it when it lacks it
#   --deps-cache DIR
#                   persistent ubuntu-deps.sh prefix (DIR/debs, DIR/deps,
#                   DIR/deps.stamp.json); <scratch>/deps links to DIR/deps
#   --velox-downloads DIR
#                   persistent cache of Velox's third-party archives (build-cache.py
#                   downloads): the build uses the archives DIR holds for this
#                   snapshot, and the ones it downloads are added after it succeeds
#   --jobs N        parallel build jobs (default: nproc)
#   --compiler-cache MODE
#                   none, auto or ccache (tools/compiler_cache.sh; default
#                   $CUGEO_COMPILER_CACHE, else none)
#
# Network: the manifest's Velox commit when the clone lacks it; the packages of
# ubuntu-deps.sh (apt-get download) when the prefix has no matching stamp;
# during the build, the archives of Velox's dependencies (folly, Arrow, curl,
# protobuf, simdjson, xsimd, fast_float) and Arrow's bundled ones (Boost,
# RapidJSON, Snappy, LZ4, googletest) that --velox-downloads does not hold;
# cargo's crates when ~/.cargo lacks them. With all three caches filled and
# the crates present, the build fetches nothing.
#
# Checks, each exiting nonzero with its reason before the build: ROOT/cudf.identity.json
# must name the manifest's cuDF base and series (prepare-velox.py check); a
# reused velox-source/ must match its identity file and the manifest, inventory
# included; a prefix whose stamp is missing or differs from ubuntu-deps.sh, its
# .deb files, extracted contents or resolved extraction location, or whose
# deps or deps/usr is a symlink, is extracted again; a cached archive
# whose sha256 differs from its index stops the build; a reused adapter-build/
# with CMAKE_EXE_LINKER_FLAGS set is refused. The adapter's configure repeats
# the Velox and cuDF identity checks and reconfigures when patches/manifest.json
# changes. Arguments after `--` reach configure-cudf.sh after its own, so they
# override them. The archive overrides reach CMake as environment variables at
# configure time; a regeneration that ninja starts outside build.sh uses the
# upstream URLs again.
#
# Exit status is nonzero on the first failing step.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
usage() { sed -n '6,8p' "$0" >&2; exit 2; }

scratch="" rapids="" sdk="" arch="" clone="" deps_cache="" downloads="" jobs=$(nproc)
cache=${CUGEO_COMPILER_CACHE:-none}
while [ $# -gt 0 ]; do
  case $1 in
    --scratch) scratch=${2:?}; shift 2 ;;
    --rapids) rapids=${2:?}; shift 2 ;;
    --sdk) sdk=${2:?}; shift 2 ;;
    --arch) arch=${2:?}; shift 2 ;;
    --velox-clone) clone=${2:?}; shift 2 ;;
    --deps-cache) deps_cache=${2:?}; shift 2 ;;
    --velox-downloads) downloads=${2:?}; shift 2 ;;
    --jobs) jobs=${2:?}; shift 2 ;;
    --compiler-cache) cache=${2:?}; shift 2 ;;
    --) shift; break ;;
    *) usage ;;
  esac
done
[ -n "$scratch" ] && [ -n "$rapids" ] && [ -n "$sdk" ] && [ -n "$arch" ] || usage
python=$repo/.venv/bin/python
for path in "$repo/.venv/bin/cmake" "$python"; do
  [ -x "$path" ] || { echo "build.sh: no $path; run uv sync --all-groups" >&2; exit 1; }
done
for path in "$rapids/cudf-install/include/cudf" "$rapids/runtime" "$sdk/lib"; do
  [ -e "$path" ] || { echo "build.sh: missing $path" >&2; exit 1; }
done
mkdir -p "$scratch"
scratch=$(realpath "$scratch") rapids=$(realpath "$rapids") sdk=$(realpath "$sdk")
log() { printf '[cugeo-geometry-velox build] %s\n' "$*" >&2; }
launcher=$("$repo/tools/compiler_cache.sh" --mode "$cache" cmake-args) ||
  { echo "build.sh: tools/compiler_cache.sh refused --compiler-cache $cache" >&2; exit 1; }
"$python" "$here/prepare-velox.py" check --cudf-identity "$rapids/cudf.identity.json"
if [ -f "$scratch/adapter-build/CMakeCache.txt" ] &&
    grep -q '^CMAKE_EXE_LINKER_FLAGS:STRING=.' "$scratch/adapter-build/CMakeCache.txt"; then
  echo "build.sh: $scratch/adapter-build sets $(grep '^CMAKE_EXE_LINKER_FLAGS:STRING=' \
    "$scratch/adapter-build/CMakeCache.txt"); remove $scratch/adapter-build to link without them" >&2
  exit 1
fi

if [ -d "$scratch/velox-source" ]; then
  if ! "$python" "$here/prepare-velox.py" check --velox-source "$scratch/velox-source"; then
    echo "build.sh: $scratch/velox-source is not the manifest's patched snapshot; remove it and" \
      "$scratch/adapter-build to rebuild" >&2
    exit 1
  fi
  log "reuse $scratch/velox-source"
else
  manifest=$here/../patches/manifest.json
  commit=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["velox"]["commit"])' "$manifest")
  repository=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["velox"]["repository"])' "$manifest")
  clone=${clone:-$scratch/velox-clone}
  if [ ! -e "$clone/.git" ]; then
    if [ -e "$clone" ] && [ -n "$(ls -A "$clone")" ]; then
      echo "build.sh: $clone is neither a git clone nor empty" >&2
      exit 1
    fi
    git init -q "$clone"
  fi
  if ! git -C "$clone" cat-file -e "$commit^{commit}" 2>/dev/null; then
    log "fetch Velox $commit into $clone"
    git -C "$clone" fetch -q --depth 1 "$repository" "$commit"
  fi
  "$python" "$here/prepare-velox.py" velox --source "$clone" --output "$scratch/velox-source"
fi

deps_root=${deps_cache:-$scratch}
mkdir -p "$deps_root"
deps_root=$(realpath "$deps_root")
if ! "$python" "$here/build-cache.py" deps check --root "$deps_root"; then
  log "extract the ubuntu-deps.sh packages into $deps_root"
  rm -rf "$deps_root/deps.stamp.json" "$deps_root/deps" "$deps_root/debs"
  bash "$here/ubuntu-deps.sh" "$deps_root"
  "$python" "$here/build-cache.py" deps stamp --root "$deps_root"
fi
if [ "$deps_root" != "$scratch" ]; then
  if [ -e "$scratch/deps" ] && [ ! -L "$scratch/deps" ]; then
    echo "build.sh: $scratch/deps is a directory; remove it to use --deps-cache $deps_root" >&2
    exit 1
  fi
  ln -sfn "$deps_root/deps" "$scratch/deps"
fi

if [ -n "$downloads" ]; then
  overrides=$("$python" "$here/build-cache.py" downloads env --cache "$downloads" --velox-source "$scratch/velox-source")
  count=0
  while IFS= read -r line; do
    [ -z "$line" ] || { export "${line?}"; count=$((count + 1)); }
  done <<<"$overrides"
  log "$count archive override variables from $downloads"
fi

extra=()
[ -z "$launcher" ] || mapfile -t extra <<<"$launcher"
if [ -x "$rapids/runtime/bin/nvcc" ]; then
  extra+=("-DCMAKE_CUDA_COMPILER=$rapids/runtime/bin/nvcc" "-DCUDAToolkit_ROOT=$rapids/runtime")
fi
log "configure $scratch/adapter-build (sm_$arch)"
bash "$here/configure-cudf.sh" "$scratch" "$rapids" "$sdk" "$arch" "${extra[@]}" "$@"
log "build with $jobs jobs"
PATH="$HOME/.cargo/bin:$repo/.venv/bin:$PATH" "$repo/.venv/bin/cmake" --build "$scratch/adapter-build" --parallel "$jobs"
if [ -n "$downloads" ]; then
  "$python" "$here/build-cache.py" downloads harvest --cache "$downloads" \
    --velox-source "$scratch/velox-source" --build "$scratch/adapter-build"
fi
log "built; run: LD_LIBRARY_PATH=$scratch/deps/usr/lib/$(gcc -dumpmachine)" \
  "ctest --test-dir $scratch/adapter-build --output-on-failure"
