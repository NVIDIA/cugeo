#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-}
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --memcheck && "$mode" != --initcheck ) ]]; then
  echo "usage: $0 [--memcheck|--initcheck]" >&2
  exit 2
fi
python_bin=${PYTHON:-python3}
if ! "$python_bin" -c 'import affine, numpy, rasterio
from osgeo import gdal
versions = (affine.__version__, rasterio.__version__, gdal.VersionInfo("RELEASE_NAME"))
if versions != ("3.0.1", "1.4.4", "3.8.4") or int(numpy.__version__.split(".", 1)[0]) < 2:
    raise SystemExit(f"unsupported point sampling reference versions: {versions}, NumPy {numpy.__version__}")
print(f"Point reference: Affine {versions[0]}, Rasterio {versions[1]}, linked GDAL {rasterio.__gdal_version__}, native GDAL {versions[2]}, NumPy {numpy.__version__}")'; then
  echo "SKIP point sampling requires Rasterio 1.4.4, native GDAL 3.8.4 bindings, Affine 3.0.1 and NumPy 2 or newer"
  exit 77
fi
if [[ -z ${CUGEO_GPU_HELD:-} ]]; then
  exec "$python_bin" "$repo_dir/../cugeo-geometry/tools/gpu_run" --timeout 600 -- \
    bash "$repo_dir/tools/test-point-sampling.sh" "$@"
fi
"$python_bin" "$repo_dir/../cugeo-geometry/tools/gpu_run" --held
if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "SKIP point sampling requires an accessible NVIDIA driver/device"
  exit 77
fi
cd "$repo_dir"
source "$repo_dir/tools/jpeg2000-environment.sh"
source "$repo_dir/tools/gpu-evidence.sh"
export PYTHONPATH="$repo_dir:$repo_dir/../cugeo-proj${PYTHONPATH:+:$PYTHONPATH}"
export NVJPEG2K_ROOT=${NVJPEG2K_ROOT:-$("$python_bin" -c 'import pathlib, nvidia.nvjpeg2k; print(pathlib.Path(nvidia.nvjpeg2k.__file__).parent)')}
export NVTIFF_ROOT=${NVTIFF_ROOT:-$("$python_bin" -c 'import pathlib, nvidia.nvtiff; print(pathlib.Path(nvidia.nvtiff.__file__).parent)')}
nvcomp_root=${NVCOMP_ROOT:-$("$python_bin" -c 'import pathlib, nvidia.libnvcomp; print(pathlib.Path(nvidia.libnvcomp.__file__).parent)')}
export LD_LIBRARY_PATH="$NVJPEG2K_ROOT/lib:$NVTIFF_ROOT/lib:$nvcomp_root/lib:$nvcomp_root/lib64:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
if [[ -z ${CUGEO_RASTER_LIBRARY:-} ]]; then
  cargo build --locked --no-default-features --features nvtiff,nvjpeg2k
  export CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so"
fi
if [[ -z ${CUGEO_RASTER_POINT_NO_CODEC_LIBRARY:-} ]]; then
  CARGO_TARGET_DIR="$target_dir/point-no-codec" cargo build --locked --no-default-features --features cuda
  export CUGEO_RASTER_POINT_NO_CODEC_LIBRARY="$target_dir/point-no-codec/debug/libcugeo_raster.so"
fi
mkdir -p "$target_dir/debug"
build_jpeg2000_failure_boundary "$target_dir/debug/point-sampling-failure-boundary.so"
export CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY="$target_dir/debug/point-sampling-failure-boundary.so"
export LD_PRELOAD="$CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY${LD_PRELOAD:+:$LD_PRELOAD}"
export CUGEO_RASTER_POINT_REFERENCE_DIR=${CUGEO_RASTER_POINT_REFERENCE_DIR:-$repo_dir/.local-evidence/point-sampling}
"$python_bin" scripts/generate_point_sampling_reference.py "$CUGEO_RASTER_POINT_REFERENCE_DIR"
export CUGEO_RASTER_RUN_POINT_SAMPLING_GPU=1
test_target=python_tests.test_point_sampling_gpu
if [[ -n "$mode" ]]; then
  test_target+=.PointSamplingGpu
  echo "Normal-only controls excluded from sanitizer: PointSamplingNormalGpu (owner collection and missing-device visibility)"
fi
"$python_bin" -c 'import sys, unittest
suite = unittest.TestLoader().loadTestsFromName(sys.argv[1])
if not suite.countTestCases():
    raise SystemExit("empty point sampling GPU inventory")
print(f"point sampling: {suite.countTestCases()} on-demand tests from {sys.argv[1]}")' "$test_target"
command=("$python_bin" -m unittest -v "$test_target")
if [[ -n "$mode" ]]; then
  sanitizer=${COMPUTE_SANITIZER:-${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer}
  if [[ ! -x "$sanitizer" ]]; then
    echo "SKIP Compute Sanitizer unavailable: $sanitizer"
    exit 77
  fi
  command=("$sanitizer" --tool "${mode#--}" --target-processes all --error-exitcode 93 "${command[@]}")
fi
run_qualification "${command[@]}"
