#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds this checkout's commit and runs one tier's suites on it, as a caller outside the merge gate needs.
#
#   tools/build_and_run.sh [--tier merge|nightly|on-demand] [--arch SM] [--sanitizer PATH]
#                          [--tier2-refs DIR] --log-dir DIR <build-dir> <sf1-dir>
#
# Relative paths in the arguments are the caller's. Refuses, exit 2 before anything runs, bad usage (an option without
# its value, an unknown tier, an empty path) and a checkout whose `git status` fails or shows changes, so every run
# names the commit it built. Writes the 40-hex HEAD to DIR/commit, then runs `uv sync --all-groups --locked` and
# tools/build_native.sh --prefix <build-dir> --tests with the steps tools/run_all_suites.sh reads (env sdk manifest
# proj cudf check interop, and velox with --velox-rapids "$CUGEO_VELOX_RAPIDS" when that is set, with CUGEO_VELOX_CLONE,
# CUGEO_VELOX_DEPS and CUGEO_VELOX_DOWNLOADS as its caches when set), logging both to DIR/build.log. --arch and
# --sanitizer go to build_native.sh. A failed build prints `FAIL build rc=<rc> log=DIR/build.log` and exits 1. Then it
# runs tools/run_all_suites.sh --tier (default merge) --log-dir DIR --ordinary-admission [--tier2-refs DIR] <build-dir>
# <sf1-dir>, with --leave-out ctest-cugeo-geometry-velox when velox was not built, and exits with its status: its summary goes to
# stdout and its logs and JUnit reports to DIR. As in the merge gate, both run without CUDACXX, CUDAHOSTCXX and
# CMAKE_PREFIX_PATH, so the toolchain comes from build_native.sh's env alone.
set -euo pipefail
usage() { sed -n '7,8p' "$0" >&2; exit 2; }
value() { [ $# -ge 2 ] || usage; }
tools=$(cd "$(dirname "$0")" && pwd)
tier=merge logs="" build_options=() run_options=()
while [ $# -gt 0 ]; do
  case $1 in
    --tier) value "$@"; tier=$2; shift 2 ;;
    --arch) value "$@"; build_options+=("$1" "$2"); shift 2 ;;
    --sanitizer) value "$@"; path=$(realpath -m -- "$2"); build_options+=("$1" "$path"); shift 2 ;;
    --tier2-refs) value "$@"; path=$(realpath -m -- "$2"); run_options+=("$1" "$path"); shift 2 ;;
    --log-dir) value "$@"; logs=$2; shift 2 ;;
    -*) usage ;;
    *) break ;;
  esac
done
[ $# -eq 2 ] && [ -n "$1" ] && [ -n "$2" ] && [ -n "$logs" ] || usage
# The tiers of tools/tiers.py.
case $tier in merge | nightly | on-demand) ;; *) usage ;; esac
logs=$(realpath -m -- "$logs")
build=$(realpath -m -- "$1")
sf1=$(realpath -m -- "$2")
clean=(env -u CUDACXX -u CUDAHOSTCXX -u CMAKE_PREFIX_PATH)
cd "$tools/.."
if ! changes=$(git status --porcelain); then
  echo "build_and_run: git status failed; run it on a clean checkout of the commit" >&2
  exit 2
fi
if [ -n "$changes" ]; then
  echo "build_and_run: the checkout has changes; run it on a clean checkout of the commit" >&2
  exit 2
fi
mkdir -p "$logs"
git rev-parse HEAD >"$logs/commit"
steps=(env sdk manifest proj cudf check interop)
if [ -n "${CUGEO_VELOX_RAPIDS:-}" ]; then
  build_options+=(--velox-rapids "$CUGEO_VELOX_RAPIDS" ${CUGEO_VELOX_CLONE:+--velox-clone "$CUGEO_VELOX_CLONE"}
    ${CUGEO_VELOX_DEPS:+--velox-deps "$CUGEO_VELOX_DEPS"}
    ${CUGEO_VELOX_DOWNLOADS:+--velox-downloads "$CUGEO_VELOX_DOWNLOADS"})
  steps+=(velox)
else
  run_options+=(--leave-out ctest-cugeo-geometry-velox)
fi
rc=0
{ uv sync --all-groups --locked &&
    "${clean[@]}" "$tools/build_native.sh" --prefix "$build" --tests "${build_options[@]}" "${steps[@]}"; } \
  >"$logs/build.log" 2>&1 || rc=$?
if [ "$rc" -ne 0 ]; then
  echo "FAIL build rc=$rc log=$logs/build.log"
  exit 1
fi
exec "${clean[@]}" "$tools/run_all_suites.sh" --tier "$tier" --log-dir "$logs" --ordinary-admission \
  "${run_options[@]}" "$build" "$sf1"
