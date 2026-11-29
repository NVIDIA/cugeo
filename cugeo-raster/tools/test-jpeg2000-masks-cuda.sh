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
python_bin=${PYTHON:-python3}
library=${CUGEO_RASTER_LIBRARY:-}
if [[ ! -f "$library" ]]; then
  echo 'SKIP JPEG2000 masks require CUGEO_RASTER_LIBRARY from an own CUDA/nvJPEG2000 build'
  exit 77
fi
export CUGEO_RASTER_RUN_JP2_MASKS_CUDA=1
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -x "${CUGEO_RASTERIO_FILL_PYTHON:-}" ]]; then
  echo 'SKIP JP2 finishing requires CUGEO_RASTERIO_FILL_PYTHON with Rasterio 1.4.4/GDAL 3.8.4'
  exit 77
fi
"$python_bin" - <<'PY'
import importlib.util
import sys
from cugeo.raster import _core
if importlib.util.find_spec('cupy') is None:
    print('SKIP JPEG2000 masks require CuPy')
    sys.exit(77)
facts = _core.capabilities()
if not facts['cuda'] or not facts['nvjpeg2k']:
    print('SKIP JPEG2000 masks require native CUDA/nvJPEG2000 features')
    sys.exit(77)
PY
cuda_root=${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}
if [[ ! -f "${NVJPEG2K_ROOT:-}/include/nvjpeg2k.h" || ! -f "$cuda_root/include/cuda_runtime_api.h" ]]; then
  echo 'SKIP real mask failure qualification requires CUDA and NVJPEG2K_ROOT headers'
  exit 77
fi
build_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}/jpeg2000-mask-public")
mkdir -p "$build_dir"
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -I"$cuda_root/include" -I"$NVJPEG2K_ROOT/include" \
  tests/jpeg2000_failure_boundary.cpp -ldl -L"$cuda_root/lib64" -lcudart \
  -L"$NVJPEG2K_ROOT/lib" -Wl,--no-as-needed -l:libnvjpeg2k.so.0 \
  -Wl,-rpath,"$NVJPEG2K_ROOT/lib" -o "$build_dir/failure-boundary.so"
export CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY="$build_dir/failure-boundary.so"
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -Iinclude -I"$cuda_root/include" \
  tests/masks_wait_observer.cpp -ldl \
  -o "$build_dir/wait-observer.so"
export CUGEO_RASTER_MASK_WAIT_OBSERVER="$build_dir/wait-observer.so"
export LD_PRELOAD="$CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY:$CUGEO_RASTER_MASK_WAIT_OBSERVER${LD_PRELOAD:+:$LD_PRELOAD}"
sha256sum "$library" tests/data/jpeg2000_masks/SOURCE_MANIFEST.json "$CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"
library=$(realpath "$library")
library_dir=$(dirname "$library")
"${CXX:-c++}" -std=c++20 -O2 -Iinclude -I"$cuda_root/include" tests/jpeg2000_masks_runtime.cpp \
  "$library" -L"$cuda_root/lib64" -lcuda -lcudart \
  -Wl,-rpath,"$library_dir" -o "$build_dir/jpeg2000-masks-runtime"
cpp_command=("$build_dir/jpeg2000-masks-runtime")
instrument=()
if [[ -n "$mode" ]]; then
  sanitizer=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
  if [[ ! -x "$sanitizer" ]]; then
    echo "SKIP Compute Sanitizer unavailable: $sanitizer"
    exit 77
  fi
  cpp_command=("$sanitizer" --tool "${mode#--}" --target-processes all --error-exitcode 93 "${cpp_command[@]}")
  instrument=("$sanitizer" --tool "${mode#--}" --target-processes all --error-exitcode 93)
fi
"$python_bin" ../cugeo-geometry/tools/gpu_run --timeout 300 -- "${cpp_command[@]}"
for module in python_tests.test_pixels_cuda \
              python_tests.test_jpeg2000_masks_cuda \
              python_tests.test_jpeg2000_mask_lanes_cuda \
              python_tests.test_jpeg2000_pixel_finishing_cuda \
              python_tests.test_jpeg2000_native_streams_cuda \
              python_tests.test_jpeg2000_public_masks_cuda \
              python_tests.test_jpeg2000_public_mask_fills_cuda \
              python_tests.test_jpeg2000_public_mask_partition_pairs_cuda \
              python_tests.test_jpeg2000_public_mask_sampling_cuda \
              python_tests.test_jpeg2000_public_mask_stream_lifetimes_cuda \
              python_tests.test_jpeg2000_public_mask_windows_cuda; do
  "$python_bin" ../cugeo-geometry/tools/gpu_run --timeout 300 -- \
    "${instrument[@]}" "$python_bin" -m unittest "$module" -v
done
