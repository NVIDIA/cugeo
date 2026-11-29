#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
nvcc_bin=${CUDACXX:-/usr/local/cuda/bin/nvcc}
nvimagecodec_root=${NVIMGCODEC_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvimgcodec}
fixture=${CUGEO_RASTER_GPU_FIXTURE:-$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif}
pass_timeout=${CUGEO_RASTER_NVIMAGECODEC_PASS_TIMEOUT:-30}
hang_timeout=${CUGEO_RASTER_NVIMAGECODEC_HANG_TIMEOUT:-8}
probe=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-nvimagecodec-scheduler.XXXXXX")
trap 'rm -f "$probe"' EXIT

if [[ ! -f "$nvimagecodec_root/libnvimgcodec.so.0" ||
      ! -f "$nvimagecodec_root/include/nvimgcodec.h" ||
      ! -f "$nvimagecodec_root/extensions/libnvtiff_ext.so.0.9.0" ]]; then
  echo "nvImageCodec 0.9 runtime layout is unavailable under $nvimagecodec_root" >&2
  exit 2
fi

cd "$repo_dir"
"$nvcc_bin" -std=c++17 -O2 \
  -Xcompiler=-Wall,-Wextra,-Werror,-Wno-missing-field-initializers \
  -I"$nvimagecodec_root/include" tests/nvimagecodec_scheduler_runtime.cu \
  -L"$nvimagecodec_root" -Xlinker -l:libnvimgcodec.so.0 -o "$probe"

LD_LIBRARY_PATH="$nvimagecodec_root${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  timeout --signal=TERM --kill-after=2s "${pass_timeout}s" \
  "$probe" "$fixture" "$nvimagecodec_root/extensions" 1

set +e
LD_LIBRARY_PATH="$nvimagecodec_root${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  timeout --signal=TERM --kill-after=2s "${hang_timeout}s" \
  "$probe" "$fixture" "$nvimagecodec_root/extensions" 2
two_thread_status=$?
set -e
if [[ $two_thread_status -ne 124 ]]; then
  echo "expected two-thread nvImageCodec probe timeout (124), observed $two_thread_status" >&2
  exit 1
fi

echo "nvImageCodec scheduler A/B passed: one thread completed; two threads timed out after ${hang_timeout}s"
