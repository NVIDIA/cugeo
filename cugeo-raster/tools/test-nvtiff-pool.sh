#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
nvcc_bin=${CUDACXX:-/usr/local/cuda/bin/nvcc}
cuobjdump_bin=${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}
nvtiff_root=${NVTIFF_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvtiff}
fixture=${CUGEO_RASTER_GPU_FIXTURE:-$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif}
target_dir=${CUGEO_RASTER_NVTIFF_POOL_TARGET_DIR:-$repo_dir/target/nvtiff-pool-qualification}
evidence_binary=${CUGEO_RASTER_NVTIFF_POOL_BINARY:-}
inspection_output=${CUGEO_RASTER_NVTIFF_POOL_INSPECTION_OUTPUT:-$repo_dir/.local-evidence/architecture/nvtiff-pool-cuda-artifacts.json}
mode=${1:-}

if [[ -n "$mode" && "$mode" != "--compile-only" ]]; then
  echo "usage: $0 [--compile-only]" >&2
  exit 2
fi

cd "$repo_dir"
NVTIFF_ROOT="$nvtiff_root" CUGEO_RASTER_CUDA_ARCHS=${CUGEO_RASTER_CUDA_ARCHS:-75,89} CARGO_TARGET_DIR="$target_dir" \
  "$cargo_bin" build --locked --no-default-features --features nvtiff

python3 tools/inspect-cuda-artifact.py \
  --library "$target_dir/debug/libcugeo_raster.so" \
  --contract config/production-build.txt \
  --cuobjdump "$cuobjdump_bin" \
  --output "$inspection_output"

if [[ -n "$evidence_binary" ]]; then
  binary=$evidence_binary
  mkdir -p "$(dirname "$binary")"
  cleanup_binary=0
else
  binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-nvtiff-pool.XXXXXX")
  cleanup_binary=1
fi
trap '[[ $cleanup_binary -eq 0 ]] || rm -f "$binary"' EXIT
"$nvcc_bin" -std=c++20 -O2 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude tests/nvtiff_pool_runtime.cu \
  -L"$target_dir/debug" -Xlinker -rpath -Xlinker "$target_dir/debug" \
  -Xlinker -rpath-link -Xlinker "$nvtiff_root/lib" \
  -lcugeo_raster -Xlinker "$nvtiff_root/lib/libnvtiff.so.0" \
  -lcuda -lcudart -o "$binary"

if [[ "$mode" == "--compile-only" ]]; then
  echo "cugeo-raster nvTIFF decoder-pool runtime compiled"
  exit 0
fi

LD_LIBRARY_PATH="$nvtiff_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  timeout --signal=TERM --kill-after=5s 120s \
  "$binary" "$fixture" 1001 1001
