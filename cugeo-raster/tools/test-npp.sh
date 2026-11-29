#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cuda_root=${CUDA_HOME:-/usr/local/cuda}
nvcc_bin=${CUDACXX:-$cuda_root/bin/nvcc}
target_dir=${CUGEO_RASTER_NPP_TARGET_DIR:-$repo_dir/target/npp}
binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-npp-smoke.XXXXXX")
trap 'rm -f "$binary"' EXIT

cd "$repo_dir"
CARGO_TARGET_DIR="$target_dir" CUDA_HOME="$cuda_root" \
  CUGEO_RASTER_CUDA_ARCHS="${CUGEO_RASTER_CUDA_ARCHS:-75,89}" \
  cargo build --locked --no-default-features --features cuda,npp --lib
"$nvcc_bin" -std=c++17 -O2 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude -I. tests/npp_smoke.cu \
  -L"$target_dir/debug" -Xlinker -rpath -Xlinker "$target_dir/debug" \
  -lcugeo_raster -o "$binary"
"$binary"
