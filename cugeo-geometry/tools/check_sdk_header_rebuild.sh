#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Check that an incremental native build recompiles every cugeo-geometry-cudf object
# that includes an SDK header a rebuild reinstalled with new content, and
# recompiles none because of an SDK header whose content did not change.
#
# Check. Owns: the two build sequences below. Writes <prefix> and three files
# of the checkout: the SDK header cugeo/geometry/cuda/api.hpp, which it changes for
# the first sequence, and the timestamps of one SDK source and one cugeo-geometry-cudf
# source, which it touches. Do not run it beside other work on the checkout or
# on <prefix>.
#
#   tools/check_sdk_header_rebuild.sh [--prefix DIR] [--jobs N] [--arch SM]
#                                     [--compiler-cache MODE] [--sanitizer PATH]
#
# The options are tools/build_native.sh's. <prefix> must hold a completed
# `build_native.sh` build (steps env sdk manifest, proj unless the build
# selected --cugeo-proj-prefix or --without-cugeo-proj, and cudf); the check
# runs `sdk manifest cudf` first. It builds with the test configuration, CUDA
# architecture and sanitizer recorded in <prefix>/cugeo-geometry-cuda-build and the
# cugeo-proj selection recorded in <prefix>/cugeo-geometry-cudf-build, so that
# running it changes nothing the prefix builds, unless an option names another.
#
# Changed header: api.hpp gains a macro definition, and a cugeo-geometry-cudf source
# that includes it is touched so that `build_native.sh cudf` recompiles that
# object against the SDK installed before the change; the check fails unless
# that object was rebuilt and the installed header still lacks the change.
# `sdk manifest cudf` then reinstalls the header. Every cugeo-geometry-cudf object
# whose dependencies listed the header must be newer than the start of that step.
#
# Unchanged headers: an SDK source is touched, which rebuilds the SDK without
# changing any installed header; the installed headers must keep their
# timestamps, and ninja must give no SDK header as the reason of any cugeo-geometry-cudf
# rebuild that follows.
#
# Exit 0: every sequence passed; api.hpp is restored byte for byte and with its
# timestamp, the prefix was rebuilt from it, and the two touched sources keep
# their content. Exit 1: a sequence failed, a command failed or the check
# compared nothing; api.hpp is restored, and the prefix can hold objects built
# from the changed header, which the next build recompiles. Exit 2: usage.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
PREFIX=$REPO/build/native
JOBS=${CUGEO_RUNNER_JOB_CPUS:-$(nproc)}
ARGS=()
GIVEN=" "
while [ $# -gt 0 ]; do
  case $1 in
    --prefix) PREFIX=$2; ARGS+=("$1" "$2"); shift 2 ;;
    --jobs) JOBS=$2; ARGS+=("$1" "$2"); shift 2 ;;
    --arch|--compiler-cache|--sanitizer) GIVEN+="$1 "; ARGS+=("$1" "$2"); shift 2 ;;
    *) echo "check_sdk_header_rebuild: unknown argument $1" >&2; exit 2 ;;
  esac
done

SDK_SOURCE=$REPO/backends/cuda
HEADER=cugeo/geometry/cuda/api.hpp
SDK_HEADER=$SDK_SOURCE/include/$HEADER
CONSUMER_SOURCE=$REPO/backends/cudf/src/arrow_table_import.cpp
SDK_UNIT=$SDK_SOURCE/src/runtime/query.cu

log() { printf '[check_sdk_header_rebuild] %s\n' "$*" >&2; }
fail() { log "error: $*"; exit 1; }

PREFIX=$(cd "$PREFIX" && pwd) || fail "no prefix $PREFIX"
NINJA=$PREFIX/env/bin/ninja
CUDF_BUILD=$PREFIX/cugeo-geometry-cudf-build
SDK_BUILD=$PREFIX/cugeo-geometry-cuda-build
INSTALLED=$PREFIX/cugeo-geometry-cuda-sdk/include
[ -x "$NINJA" ] && [ -f "$CUDF_BUILD/CMakeCache.txt" ] && [ -f "$SDK_BUILD/CMakeCache.txt" ] ||
  fail "$PREFIX holds no completed build; run tools/build_native.sh --prefix $PREFIX first"
[ -f "$SDK_HEADER" ] && [ -f "$SDK_UNIT" ] && [ -f "$CONSUMER_SOURCE" ] || fail "a source this check edits is missing"

# The value of cache entry $2 of build directory $1.
cached() { sed -n "s/^$2:[A-Z]*=//p" "$1/CMakeCache.txt" | head -n 1; }

tests=$(cached "$SDK_BUILD" BUILD_TESTING)
case $tests in
  ON) ARGS+=(--tests) ;;
  OFF) ;;
  *) fail "$SDK_BUILD/CMakeCache.txt records no BUILD_TESTING" ;;
esac
if [[ $GIVEN != *" --arch "* ]]; then
  arch=$(cached "$SDK_BUILD" CUGEO_GEOMETRY_CUDA_ARCHITECTURES)
  [ -z "$arch" ] || ARGS+=(--arch "$arch")
fi
if [[ $GIVEN != *" --sanitizer "* ]]; then
  sanitizer=$(cached "$SDK_BUILD" CUGEO_GEOMETRY_CUDA_COMPUTE_SANITIZER)
  [ -z "$sanitizer" ] || ARGS+=(--sanitizer "$sanitizer")
fi
case $(cached "$CUDF_BUILD" CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ) in
  OFF) ARGS+=(--without-cugeo-proj) ;;
  ON)
    package=$(cached "$CUDF_BUILD" cugeo_proj_DIR)
    [ "$(realpath -m "$package")" = "$(realpath -m "$PREFIX/cugeo-proj/lib/cmake/cugeo_proj")" ] ||
      ARGS+=(--cugeo-proj-prefix "${package%/lib/cmake/cugeo_proj}") ;;
  *) fail "$CUDF_BUILD/CMakeCache.txt records no CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ" ;;
esac

WORK=$(mktemp -d)
cp -p "$SDK_HEADER" "$WORK/header"
trap 'cp -p "$WORK/header" "$SDK_HEADER"; rm -rf "$WORK"' EXIT

build() {
  "$REPO/tools/build_native.sh" "${ARGS[@]}" "$@" >"$WORK/build.log" 2>&1 || {
    tail -n 40 "$WORK/build.log" >&2
    fail "build_native.sh $* failed"
  }
}

# Whether file $2 has a line matching $1: status 0 for a match, 1 for none; any
# other status of grep stops the check.
matches() {
  local status=0
  grep -q -- "$1" "$2" || status=$?
  [ "$status" -le 1 ] || fail "grep failed with status $status on $2"
  [ "$status" -eq 0 ]
}

# Writes to $2 the cugeo-geometry-cudf objects, as ninja names them, whose dependencies
# list the installed header $1.
dependents() {
  "$NINJA" -C "$CUDF_BUILD" -t deps >"$WORK/deps" || fail "ninja -t deps failed in $CUDF_BUILD"
  awk -v header="cugeo-geometry-cuda-sdk/include/$1" '
    /^[^ ]/ { object = $0; sub(/: #deps .*$/, "", object); next }
    { dependency = $0; sub(/^ +/, "", dependency)
      if (length(dependency) >= length(header) && substr(dependency, length(dependency) - length(header) + 1) == header)
        print object }' "$WORK/deps" >"$2" || fail "reading the dependencies of $CUDF_BUILD failed"
  [ -s "$2" ] || fail "no cugeo-geometry-cudf object lists $1; the check compared nothing"
}

header_stamps() { (cd "$INSTALLED" && find . -type f -printf '%p %T@\n' | sort); }

log "bringing $PREFIX up to date"
build sdk manifest cudf
dependents "$HEADER" "$WORK/dependents"
consumer=$(grep '/arrow_table_import\.cpp\.o$' "$WORK/dependents") && [ "$(wc -l <<<"$consumer")" = 1 ] ||
  fail "$CONSUMER_SOURCE is not compiled by exactly one object of $CUDF_BUILD that lists $HEADER"

log "changed header: $HEADER"
printf '\n#define CUGEO_GEOMETRY_CUDA_HEADER_REBUILD_PROBE %s\n' "$$" >>"$SDK_HEADER"
touch "$WORK/consumer-start"
touch "$CONSUMER_SOURCE"
build cudf
[ "$CUDF_BUILD/$consumer" -nt "$WORK/consumer-start" ] || fail "$consumer was not rebuilt after $CONSUMER_SOURCE changed"
! matches CUGEO_GEOMETRY_CUDA_HEADER_REBUILD_PROBE "$INSTALLED/$HEADER" || fail "the installed $HEADER has the change before the SDK was reinstalled"
touch "$WORK/reinstall-start"
build sdk manifest cudf
cmp -s "$SDK_HEADER" "$INSTALLED/$HEADER" || fail "$HEADER was not reinstalled with its new content"
: >"$WORK/stale"
while IFS= read -r object; do
  [ "$CUDF_BUILD/$object" -nt "$WORK/reinstall-start" ] || echo "$object" >>"$WORK/stale"
done <"$WORK/dependents"
if [ -s "$WORK/stale" ]; then
  log "stale: compiled against the previous $HEADER:"
  sed 's/^/  /' "$WORK/stale" >&2
  fail "$(wc -l <"$WORK/stale") of $(wc -l <"$WORK/dependents") objects that include $HEADER were not recompiled"
fi
log "ok: all $(wc -l <"$WORK/dependents") objects that include $HEADER were recompiled"

cp -p "$WORK/header" "$SDK_HEADER"
build sdk manifest cudf

log "unchanged headers: SDK rebuilt with no header change"
header_stamps >"$WORK/stamps-before"
[ -s "$WORK/stamps-before" ] || fail "no installed header; the check compared nothing"
touch "$SDK_UNIT"
build sdk manifest
header_stamps >"$WORK/stamps-after"
cmp -s "$WORK/stamps-before" "$WORK/stamps-after" || {
  diff "$WORK/stamps-before" "$WORK/stamps-after" >&2
  fail "an SDK rebuild that changed no header reinstalled one with a new timestamp"
}
"$NINJA" -C "$CUDF_BUILD" -d explain -j "$JOBS" >"$WORK/explain.log" 2>&1 || {
  tail -n 40 "$WORK/explain.log" >&2
  fail "ninja failed in $CUDF_BUILD"
}
if matches 'cugeo-geometry-cuda-sdk/include' "$WORK/explain.log"; then
  grep 'cugeo-geometry-cuda-sdk/include' "$WORK/explain.log" >&2
  fail "cugeo-geometry-cudf was rebuilt because of an SDK header that did not change"
fi
build cudf
reasons=$(awk '/^ninja explain/ { n++ } END { print n + 0 }' "$WORK/explain.log")
log "ok: $(wc -l <"$WORK/stamps-after") installed headers kept their timestamps; $reasons cugeo-geometry-cudf rebuild reasons, none an SDK header"
