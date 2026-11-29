#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

configure_nvjpeg2k_root() {
  local repo_dir=$1 candidate
  local nvjpeg2k_root=${NVJPEG2K_ROOT:-}
  if [[ -z "$nvjpeg2k_root" ]]; then
    for candidate in "$repo_dir"/.venv/lib/python*/site-packages/nvidia/nvjpeg2k; do
      if [[ -f "$candidate/include/nvjpeg2k.h" ]]; then
        nvjpeg2k_root=$candidate
        break
      fi
    done
  fi
  if [[ -z "$nvjpeg2k_root" ]]; then
    echo "SKIP nvJPEG2000 unavailable: set NVJPEG2K_ROOT to the pinned nvidia.nvjpeg2k package root"
    return 77
  fi
  if [[ ! -f "$nvjpeg2k_root/include/nvjpeg2k.h" || ! -f "$nvjpeg2k_root/lib/libnvjpeg2k.so.0" ]]; then
    echo "NVJPEG2K_ROOT is not an nvidia.nvjpeg2k package root: $nvjpeg2k_root" >&2
    return 2
  fi
  NVJPEG2K_ROOT=$(cd "$nvjpeg2k_root" && pwd)
  export NVJPEG2K_ROOT
}


build_jpeg2000_failure_boundary() {
  local output=$1
  "${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -pthread \
    -I"${CUDA_HOME:-/usr/local/cuda}/include" -I"$NVJPEG2K_ROOT/include" \
    "$repo_dir/tests/jpeg2000_failure_boundary.cpp" -ldl \
    -L"${CUDA_HOME:-/usr/local/cuda}/lib64" -lcudart \
    -L"$NVJPEG2K_ROOT/lib" -Wl,--no-as-needed -l:libnvjpeg2k.so.0 \
    -Wl,-rpath,"$NVJPEG2K_ROOT/lib" -o "$output"
}
