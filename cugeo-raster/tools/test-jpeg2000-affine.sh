#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo_dir"
source "$repo_dir/tools/gpu-evidence.sh"
compile_only=0
if [[ "${1:-}" == "--compile-only" ]]; then
  compile_only=1
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--compile-only]" >&2
  exit 2
fi

source "$repo_dir/tools/jpeg2000-environment.sh"
configure_nvjpeg2k_root "$repo_dir"
nvjpeg2k_root=$NVJPEG2K_ROOT
cargo build --locked --no-default-features --features nvjpeg2k
cargo test --locked --no-default-features --features nvjpeg2k --lib --tests --no-run
run_qualification cargo test --locked --no-default-features --features nvjpeg2k --test raster_write --

target_dir="${CARGO_TARGET_DIR:-target}"
if [[ "$target_dir" != /* ]]; then
  target_dir="$PWD/$target_dir"
fi
nvcc="${CUDACXX:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}"
"$nvcc" -std=c++17 -O2 -Iinclude tests/jpeg2000_affine_runtime.cu \
  -L"$target_dir/debug" -lcugeo_raster -lcuda -lcudart \
  -Xlinker -rpath -Xlinker "$target_dir/debug" \
  -Xlinker -rpath -Xlinker "$nvjpeg2k_root/lib" \
  -o "$target_dir/debug/jpeg2000-affine-runtime"

# grep reads saved output, never a pipe: with pipefail, its early exit makes the
# writer's SIGPIPE fail or pass the pipeline by scheduling.
dynamic=$(readelf -d "$target_dir/debug/libcugeo_raster.so")
if ! grep -q 'libnvjpeg2k.so.0' <<<"$dynamic"; then
  echo "JPEG2000 affine feature libcugeo_raster.so does not link libnvjpeg2k.so.0" >&2
  exit 1
fi
if grep -Eqi 'gdal|openjp|nvimgcodec' <<<"$dynamic"; then
  echo "JPEG2000 affine feature linked a forbidden fallback/comparator" >&2
  exit 1
fi
if [[ "$compile_only" -eq 1 ]]; then
  echo "same-stream JPEG2000 affine compile rail passed"
  exit 0
fi

export LD_LIBRARY_PATH="$target_dir/debug:$nvjpeg2k_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then
  run_qualification "$target_dir/debug/jpeg2000-affine-runtime"
else
  timeout 120 "$target_dir/debug/jpeg2000-affine-runtime"
fi
