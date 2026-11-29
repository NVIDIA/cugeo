#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Comparison only. This calls a crate-private Rust harness so
# it does not publish the unqualified multi-region path through the C/Python ABI.
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
nvtiff_root=${NVTIFF_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvtiff}
iterations=${1:-3}

if [[ ! "$iterations" =~ ^[1-9][0-9]*$ ]]; then
  echo "usage: $0 [positive-iterations]" >&2
  exit 2
fi
if [[ ! -f "$nvtiff_root/lib/libnvtiff.so.0" ]]; then
  echo "nvTIFF root is invalid: $nvtiff_root" >&2
  exit 2
fi

cd "$repo_dir"
LD_LIBRARY_PATH="$nvtiff_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  NVTIFF_ROOT="$nvtiff_root" CUGEO_RASTER_CUDA_ARCHS=${CUGEO_RASTER_CUDA_ARCHS:-89} \
  CUGEO_RASTER_RUN_NVTIFF_BATCH_BENCHMARK=1 \
  CUGEO_RASTER_NVTIFF_BATCH_BENCHMARK_ITERATIONS="$iterations" \
  "$cargo_bin" test --locked --release --no-default-features --features nvtiff \
    --lib nvtiff::tests::benchmark_prepared_true_batch_against_independent_decoders \
    -- --ignored --exact --test-threads=1 --nocapture
