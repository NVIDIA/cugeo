#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
mode=${1:-}
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --memcheck && "$mode" != --initcheck ) ]]; then
  echo "usage: $0 [--memcheck|--initcheck]" >&2
  exit 2
fi
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
source "$repo_dir/tools/gpu-evidence.sh"
python_bin=${PYTHON:-python3}
nvtiff_root=${NVTIFF_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvtiff}
nvcomp_root=${NVCOMP_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/libnvcomp}
sanitizer=${COMPUTE_SANITIZER:-${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer}
if [[ ! -f "$nvtiff_root/lib/libnvtiff.so.0" || ! -f "$nvcomp_root/lib64/libnvcomp.so.6" ]]; then
  echo "SKIP nvTIFF or nvCOMP runtime unavailable"
  exit 77
fi
if [[ -n "$mode" && ! -x "$sanitizer" ]]; then
  echo "SKIP Compute Sanitizer unavailable: $sanitizer"
  exit 77
fi
if ! "$python_bin" -c 'import affine, rasterio; from osgeo import gdal; assert (affine.__version__, rasterio.__version__, rasterio.__gdal_version__, gdal.VersionInfo("RELEASE_NAME")) == ("3.0.1", "1.4.4", "3.8.4", "3.8.4")'; then
  echo "SKIP nvTIFF sampling requires Rasterio1.4.4/GDAL3.8.4/Affine3.0.1"
  exit 77
fi
NVTIFF_ROOT="$nvtiff_root" cargo build --locked --no-default-features --features nvtiff
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -I"${CUDA_HOME:-/usr/local/cuda}/include" \
  tests/nvtiff_sampling_failure_boundary.cpp -ldl \
  -L"${CUDA_HOME:-/usr/local/cuda}/lib64" -Wl,--no-as-needed -lcudart \
  -o "$target_dir/debug/nvtiff-sampling-failure-boundary.so"
export CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY="$target_dir/debug/nvtiff-sampling-failure-boundary.so"
export LD_PRELOAD="$CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$nvtiff_root/lib:$nvcomp_root/lib64:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so"
export CUGEO_RASTER_RUN_NVTIFF_WINDOW_GPU=1
export CUGEO_RASTER_NVTIFF_WINDOW_REFERENCE_DIR=${CUGEO_RASTER_NVTIFF_WINDOW_REFERENCE_DIR:-$repo_dir/.local-evidence/architecture/nvtiff-window}
command=("$python_bin" -m unittest -v python_tests.test_nvtiff_window_gpu)
if [[ -n "$mode" ]]; then
  command=("$sanitizer" --tool "${mode#--}" --target-processes all --error-exitcode 93 "${command[@]}")
fi
run_qualification "${command[@]}"
