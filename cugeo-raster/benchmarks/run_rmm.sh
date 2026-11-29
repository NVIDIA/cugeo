#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: benchmarks/run_rmm.sh <explicit-RMM_ROOT>" >&2
  exit 2
fi

rmm_root=$(realpath "$1")
rmm="$rmm_root/librmm"
logger="$rmm_root/rapids_logger"
commit=42d059f127b4a2aef21367930a0491de3a01bfc7
grep -qx "$commit" "$rmm/GIT_COMMIT"
grep -q '#define RMM_VERSION_MAJOR 26' "$rmm/include/rmm/version_config.hpp"
grep -q '#define RMM_VERSION_MINOR 8' "$rmm/include/rmm/version_config.hpp"
grep -q '#define RMM_VERSION_PATCH 0' "$rmm/include/rmm/version_config.hpp"
grep -q '#define CCCL_VERSION 3004003' "$rmm/include/rapids/cuda/std/__cccl/version.h"
grep -q '0.2.3' "$logger/VERSION"

# grep reads saved output, never a pipe: with pipefail, its early exit makes the
# writer's SIGPIPE fail or pass the pipeline by scheduling.
compute_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if grep -q '[0-9]' <<<"$compute_apps"; then
  echo "STOP: GPU has active compute processes; benchmark requires a quiescent host" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2
  exit 3
fi

output=${CUGEO_RASTER_RMM_BENCHMARK_OUTPUT:-target/rmm-benchmark}
mkdir -p "$output"
binary="$output/rmm_allocator_compare"
result="$output/result.json"
identity="$output/identity.txt"
nvcc=${CUDACXX:-/usr/local/cuda/bin/nvcc}
"$nvcc" -std=c++17 -O3 -lineinfo -Xcompiler -Wall -Xcompiler -Wextra \
  -Xcompiler -Werror -I"$rmm/include" -I"$rmm/include/rapids" \
  -I"$logger/include" benchmarks/rmm_allocator_compare.cu -o "$binary" \
  -L"$rmm/lib64" -L"$logger/lib64" \
  "-Xlinker=-rpath=$rmm/lib64" "-Xlinker=-rpath=$logger/lib64" \
  -lrmm -lrapids_logger -lcudart -ldl

"$binary" "$rmm_root" >"$result"
{
  echo "result=$result"
  echo "git_commit=$(git rev-parse HEAD)"
  echo "benchmark_sha256=$(sha256sum benchmarks/rmm_allocator_compare.cu | cut -d' ' -f1)"
  echo "binary_bytes=$(stat -c %s "$binary")"
  echo "rmm_commit=$commit"
  echo "rmm_root=$rmm_root"
  nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader
  "$nvcc" --version
  echo "linked_dependencies:"
  ldd "$binary"
} >"$identity"
echo "result=$result"
echo "identity=$identity"
