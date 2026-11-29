#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
source "$repo_dir/tools/gpu-evidence.sh"
source "$repo_dir/tools/jpeg2000-environment.sh"
configure_nvjpeg2k_root "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
if [[ -z ${CUGEO_RASTER_LIBRARY:-} ]]; then
  cargo build --locked --no-default-features --features nvjpeg2k
  export CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so"
elif [[ ! -f "$CUGEO_RASTER_LIBRARY" ]]; then
  echo "CUGEO_RASTER_LIBRARY does not name a built library" >&2
  exit 2
fi
cuda_root=${CUDA_HOME:-/usr/local/cuda}
boundary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-l1b-boundary.XXXXXX")
trap 'rm -rf "$boundary_dir"' EXIT
build_jpeg2000_failure_boundary "$boundary_dir/jpeg2000-failure-boundary.so"
export CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY="$boundary_dir/jpeg2000-failure-boundary.so"
export LD_PRELOAD="$CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$NVJPEG2K_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$repo_dir"
export CUGEO_RASTER_RUN_L1B_GPU=1
command=("${PYTHON:-python3}" -m python_tests.test_sentinel2_l1b_gpu -v)
if [[ -n ${CUGEO_RASTER_L1B_SANITIZER:-} ]]; then
  sanitizer=${COMPUTE_SANITIZER:-${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer}
  if [[ ! -x "$sanitizer" ]]; then
    echo "SKIP L1B sanitizer unavailable: $sanitizer"
    exit 77
  fi
  sanitizer_options=(--tool "$CUGEO_RASTER_L1B_SANITIZER" --error-exitcode 99)
  if [[ $CUGEO_RASTER_L1B_SANITIZER == memcheck ]]; then
    sanitizer_options+=(--track-stream-ordered-races all)
  fi
  command=("$sanitizer" "${sanitizer_options[@]}" "${command[@]}")
fi
if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then
  "$repo_dir/../cugeo-geometry/tools/gpu_run" --timeout 120 -- \
    bash -c 'source "$1/tools/gpu-evidence.sh"; repo_dir=$1; shift; run_qualification "$@"' _ "$repo_dir" "${command[@]}"
else
  "$repo_dir/../cugeo-geometry/tools/gpu_run" --timeout 120 -- \
    uv run --project "$repo_dir" --no-sync --offline "${command[@]}"
fi
