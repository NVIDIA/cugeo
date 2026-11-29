#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
nvcc_bin=${CUDACXX:-/usr/local/cuda/bin/nvcc}
cargo_bin=${CARGO:-cargo}
compiled_sm=${CUGEO_RASTER_CUDA_ARCH:-89}
benchmark_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-compute-specialization.XXXXXX")
trap 'rm -f "$benchmark_binary"' EXIT

cd "$repo_dir"
if [[ ! "$compiled_sm" =~ ^[0-9]+$ ]]; then
  echo "CUGEO_RASTER_CUDA_ARCH must be one numeric SM version" >&2
  exit 2
fi

export CUGEO_RASTER_BENCH_REVISION
CUGEO_RASTER_BENCH_REVISION=$(git rev-parse HEAD)
export CUGEO_RASTER_BENCH_CARGO_LOCK_SHA256
CUGEO_RASTER_BENCH_CARGO_LOCK_SHA256=$(sha256sum Cargo.lock | awk '{print $1}')
export CUGEO_RASTER_BENCH_WORKTREE_STATE
if [[ -n "$(git status --porcelain)" ]]; then
  CUGEO_RASTER_BENCH_WORKTREE_STATE=dirty
else
  CUGEO_RASTER_BENCH_WORKTREE_STATE=clean
fi
export CUGEO_RASTER_BENCH_COMPILED_SM="$compiled_sm"

"$nvcc_bin" -std=c++17 -O3 --fmad=false --prec-div=true --prec-sqrt=true \
  -arch="sm_$compiled_sm" -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude benchmarks/benchmark_compute_specialization.cu \
  kernels/cuda/warp.cu -lcudart -o "$benchmark_binary"
"$benchmark_binary" "$@"

cuda_root=${CUDA_HOME:-$(cd "$(dirname "$nvcc_bin")/.." && pwd)}
CUDA_HOME="$cuda_root" \
CUGEO_RASTER_CUDA_ARCHS="$compiled_sm" \
CUGEO_RASTER_RUN_CUDA_BENCHMARK=1 \
"$cargo_bin" test --locked --release --no-default-features --features cuda --lib \
  composite_cuda::tests::benchmark_pitched_bip_specialized_against_identical_layout_generic_reference \
  -- --exact --ignored --nocapture --test-threads=1
