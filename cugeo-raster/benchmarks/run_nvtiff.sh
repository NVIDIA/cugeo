#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
nvcc_bin=${CUDACXX:-/usr/local/cuda/bin/nvcc}
nvtiff_root=${NVTIFF_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvtiff}

if ! command -v gdal-config >/dev/null 2>&1; then
  echo "gdal-config is required for the benchmark's external oracle" >&2
  exit 2
fi

cd "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
NVTIFF_ROOT="$nvtiff_root" CUGEO_RASTER_CUDA_ARCHS=${CUGEO_RASTER_CUDA_ARCHS:-89} \
  "$cargo_bin" build --locked --release --features nvtiff

benchmark_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-nvtiff-benchmark.XXXXXX")
trap 'rm -f "$benchmark_binary"' EXIT
read -r -a gdal_cflags <<<"$(gdal-config --cflags)"
read -r -a gdal_libs <<<"$(gdal-config --libs)"
"$nvcc_bin" -std=c++17 -O3 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude -Itests "${gdal_cflags[@]}" benchmarks/benchmark_nvtiff.cu \
  -L"$target_dir/release" -Xlinker -rpath -Xlinker "$target_dir/release" \
  -lcugeo_raster -lcuda -lcudart "${gdal_libs[@]}" -o "$benchmark_binary"
"$benchmark_binary" "$@"
