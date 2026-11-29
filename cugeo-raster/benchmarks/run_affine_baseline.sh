#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
cuda_root=${CUDA_HOME:-/usr/local/cuda}
nvcc_bin=${CUDACXX:-$cuda_root/bin/nvcc}
compiled_sm=${CUGEO_RASTER_CUDA_ARCH:-89}
target_dir=${CUGEO_RASTER_AF1_TARGET_DIR:-$repo_dir/target/af1}
output=${CUGEO_RASTER_AF1_OUTPUT:-$repo_dir/.local-evidence/af1/affine-baseline.json}
device_ordinal=${CUGEO_RASTER_AF1_DEVICE_ORDINAL:-0}
strip_bin=${STRIP:-strip}
compile_only=0

if [[ ${1:-} == --compile-only ]]; then
  compile_only=1
  shift
fi
if [[ $# -ne 0 ]]; then
  echo "usage: $0 [--compile-only]" >&2
  exit 2
fi
if [[ ! "$compiled_sm" =~ ^[0-9]+$ ]]; then
  echo "CUGEO_RASTER_CUDA_ARCH must be one numeric SM version" >&2
  exit 2
fi

engine=$target_dir/release/cugeo-raster-affine-stages

cd "$repo_dir"
CUDA_HOME="$cuda_root" CUGEO_RASTER_CUDA_ARCHS="$compiled_sm" \
  CARGO_TARGET_DIR="$target_dir" \
  "$cargo_bin" build --locked --release --no-default-features --features cuda --lib

"$nvcc_bin" -std=c++17 -O3 --fmad=false --prec-div=true --prec-sqrt=true \
  -arch="sm_$compiled_sm" -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude benchmarks/benchmark_affine_stages.cu \
  -L"$target_dir/release" -Xlinker -rpath -Xlinker "$target_dir/release" \
  -lcugeo_raster -lcuda -lcudart -o "$engine"
"$strip_bin" --strip-all "$engine"

if [[ $compile_only -eq 1 ]]; then
  echo "AF1 affine baseline engine compile-only passed (sm_$compiled_sm)"
  exit 0
fi

CUGEO_RASTER_CUDA_ARCH="$compiled_sm" \
  LD_LIBRARY_PATH="$target_dir/release${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  python3 benchmarks/benchmark_affine_baseline.py --engine "$engine" \
    --device-ordinal "$device_ordinal" --output "$output"
echo "wrote $output"
