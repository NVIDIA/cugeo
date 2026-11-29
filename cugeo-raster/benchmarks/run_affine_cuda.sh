#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
nvcc_bin=${CUDACXX:-/usr/local/cuda/bin/nvcc}

cd "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
CUGEO_RASTER_CUDA_ARCHS=${CUGEO_RASTER_CUDA_ARCHS:-89} \
  "$cargo_bin" build --locked --release --no-default-features --features npp

benchmark_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-gpu-benchmark.XXXXXX")
trap 'rm -f "$benchmark_binary"' EXIT
"$nvcc_bin" -std=c++17 -O3 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude -I. benchmarks/benchmark_cuda.cu \
  -L"$target_dir/release" -Xlinker -rpath -Xlinker "$target_dir/release" \
  -lcugeo_raster -lcuda -lcudart -o "$benchmark_binary"
"$benchmark_binary" "$@"
