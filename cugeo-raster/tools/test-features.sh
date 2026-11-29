#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
target_dir=${CARGO_TARGET_DIR:-/tmp/cugeo-raster-architecture-features}

case "$#:${1:-}" in
  0:|1:--coordinate-stage-only) ;;
  *) echo "usage: $0 [--coordinate-stage-only]" >&2; exit 2 ;;
esac

cd "$repo_dir"

tools/check-build-contract.py

run() {
  env CARGO_TARGET_DIR="$target_dir" "$cargo_bin" "$@"
}

coordinate_stage() {
  if [[ ! -x ${CUDACXX:-/usr/local/cuda/bin/nvcc} ||
        ( -z ${CUGEO_PROJ_LIBRARY:-} && -z ${CUGEO_PROJ_ROOT:-} ) ]]; then
    echo "SKIP coordinate-stage build requires nvcc and cugeo-proj" >&2
    return 77
  fi
  run build --locked --no-default-features --features cuda --lib
}

if [[ ${1:-} == --coordinate-stage-only ]]; then
  coordinate_stage
  echo "coordinate-stage non-test feature build passed"
  exit 0
fi

run test --locked --no-default-features --all-targets

optional_status=()
if [[ -x ${CUDACXX:-/usr/local/cuda/bin/nvcc} ]]; then
  run test --locked --no-default-features --features cuda --lib --tests --no-run
  optional_status+=("cuda=PASS(compile)")
  cuda_root=${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}
  if [[ -f "$cuda_root/include/cufile.h" && -f "$cuda_root/lib64/libcufile.so" ]]; then
    run test --locked --no-default-features --features gds --lib --tests --no-run
    optional_status+=("gds=PASS(compile)")
  else
    optional_status+=("gds=UNTESTED(cufile headers/library unavailable)")
  fi
else
  optional_status+=("cuda=UNTESTED(nvcc unavailable)" "gds=UNTESTED(nvcc unavailable)")
fi

run test --locked --no-default-features --features orthorect --lib --tests --no-run
optional_status+=("orthorect=PASS(compile)")
if [[ -x ${CUDACXX:-/usr/local/cuda/bin/nvcc} ]]; then
  coordinate_stage
  optional_status+=("cuda=PASS(non-test build)")
  run test --locked --no-default-features --features cuda,orthorect --lib --tests --no-run
  optional_status+=("cuda+orthorect=PASS(compile)")
else
  optional_status+=("cuda+orthorect=UNTESTED(nvcc unavailable)")
fi

printf 'feature lane passed: default-host=PASS'
printf ' %s' "${optional_status[@]}"
printf '\n'
