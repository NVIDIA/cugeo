#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
nvcc_bin=${CUDACXX:-/usr/local/cuda/bin/nvcc}
nvtiff_root=${NVTIFF_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvtiff}

cd "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
NVTIFF_ROOT="$nvtiff_root" CUGEO_RASTER_CUDA_ARCHS=${CUGEO_RASTER_CUDA_ARCHS:-89} \
  "$cargo_bin" build --locked --release --features nvtiff

benchmark_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-nvtiff-device-benchmark.XXXXXX")
trap 'rm -f "$benchmark_binary"' EXIT
"$nvcc_bin" -std=c++17 -O3 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude benchmarks/benchmark_nvtiff_device.cu \
  -L"$target_dir/release" -Xlinker -rpath -Xlinker "$target_dir/release" \
  -L"$nvtiff_root/lib" -Xlinker -rpath -Xlinker "$nvtiff_root/lib" \
  -lcugeo_raster -Xlinker "$nvtiff_root/lib/libnvtiff.so.0" -lcuda -lcudart \
  -o "$benchmark_binary"
LD_LIBRARY_PATH="$nvtiff_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$benchmark_binary" "$@"
