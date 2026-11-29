#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
cuda_root=${CUDA_HOME:-/usr/local/cuda}
nvcc_bin=${CUDACXX:-$cuda_root/bin/nvcc}
nvimagecodec_root=${NVIMGCODEC_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvimgcodec}
nvjpeg2k_root=${NVJPEG2K_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvjpeg2k}
target_dir=${CUGEO_RASTER_JPEG2000_TARGET_DIR:-$repo_dir/target/jpeg2000-qualification}
runtime_timeout=${CUGEO_RASTER_JPEG2000_TIMEOUT:-120}
compile_only=0

if [[ ${1:-} == --compile-only ]]; then
  compile_only=1
  shift
fi
if [[ $# -ne 0 ]]; then
  echo "usage: $0 [--compile-only]" >&2
  exit 2
fi
if [[ ! -x "$nvcc_bin" ]]; then
  echo "CUDA compiler is unavailable: $nvcc_bin" >&2
  exit 2
fi
if [[ ! -f "$nvimagecodec_root/libnvimgcodec.so.0" ||
      ! -f "$nvimagecodec_root/include/nvimgcodec.h" ||
      ! -f "$nvimagecodec_root/extensions/libnvjpeg2k_ext.so.0.9.0" ]]; then
  echo "nvImageCodec 0.9 nvJPEG2000 extension layout is unavailable under $nvimagecodec_root" >&2
  exit 2
fi
if [[ ! -f "$nvjpeg2k_root/lib/libnvjpeg2k.so.0" ]]; then
  echo "nvJPEG2000 runtime is unavailable under $nvjpeg2k_root" >&2
  exit 2
fi

binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-jpeg2000.XXXXXX")
cleanup() {
  rm -f "$binary"
}
trap cleanup EXIT

cd "$repo_dir"
env CARGO_TARGET_DIR="$target_dir" CUDA_HOME="$cuda_root" \
  NVIMGCODEC_ROOT="$nvimagecodec_root" \
  "$cargo_bin" build --locked --no-default-features --features nvimagecodec --lib
env CARGO_TARGET_DIR="$target_dir" CUDA_HOME="$cuda_root" \
  NVIMGCODEC_ROOT="$nvimagecodec_root" \
  "$cargo_bin" test --locked --no-default-features --features nvimagecodec \
  --lib --tests --no-run

"$nvcc_bin" -std=c++17 -O2 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude tests/jpeg2000_runtime.cu \
  -L"$target_dir/debug" -Xlinker -rpath -Xlinker "$target_dir/debug" \
  -Xlinker -rpath-link -Xlinker "$nvimagecodec_root" \
  -lcugeo_raster -lcuda -o "$binary"

if [[ $compile_only -eq 1 ]]; then
  echo "JPEG2000 compile-only qualification passed"
  exit 0
fi

runtime_library_path="$target_dir/debug:$nvimagecodec_root:$nvjpeg2k_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "JPEG2000 qualification matrix:"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$nvcc_bin" --version | tail -n 1
"$repo_dir/.venv/bin/python" - <<'PY'
import importlib.metadata as metadata
for name in ("nvidia-nvimgcodec-cu13", "nvidia-nvjpeg2k-cu13"):
    print(f"{name}={metadata.version(name)}")
PY
gdalinfo --version
sha256sum tests/data/jpeg2000/*.jp2 tests/data/jpeg2000/*.j2k \
  tests/data/jpeg2000/*.oracle.bip

LD_LIBRARY_PATH="$runtime_library_path" \
  timeout --signal=TERM --kill-after=5s "${runtime_timeout}s" \
  "$binary" \
  tests/data/jpeg2000/geojp2_u8_c1.jp2 \
  tests/data/jpeg2000/geojp2_u8_c1.oracle.bip \
  tests/data/jpeg2000/geojp2_u16_c3.jp2 \
  tests/data/jpeg2000/geojp2_u16_c3.oracle.bip \
  tests/data/jpeg2000/raw_u8_c1.j2k \
  tests/data/jpeg2000/raw_u8_c1.oracle.bip

CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
  CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU=1 PYTHONPATH="$repo_dir" \
  LD_LIBRARY_PATH="$runtime_library_path" \
  timeout --signal=TERM --kill-after=5s "${runtime_timeout}s" \
  "$repo_dir/.venv/bin/python" -m unittest -v \
  python_tests.test_jpeg2000_batch_gpu.Jpeg2000BatchGpuTests.test_explicit_comparator_selected_roi_matches_gdal_components
