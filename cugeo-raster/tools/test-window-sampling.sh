#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
mode=${1:-}
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --memcheck && "$mode" != --initcheck ) ]]; then
  echo "usage: $0 [--memcheck|--initcheck]" >&2
  exit 2
fi
sanitizer=${COMPUTE_SANITIZER:-${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer}
if [[ -n "$mode" && ! -x "$sanitizer" ]]; then
  echo "SKIP Compute Sanitizer unavailable: $sanitizer"
  exit 77
fi
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
source "$repo_dir/tools/gpu-evidence.sh"
source "$repo_dir/tools/jpeg2000-environment.sh"
configure_nvjpeg2k_root "$repo_dir"
python_bin=${PYTHON:-python3}
if ! "$python_bin" -c 'import affine, rasterio; from osgeo import gdal; assert (affine.__version__, rasterio.__version__, rasterio.__gdal_version__, gdal.VersionInfo("RELEASE_NAME")) == ("3.0.1", "1.4.4", "3.8.4", "3.8.4")'; then
  echo "SKIP window sampling requires Rasterio 1.4.4 linked GDAL 3.8.4 and Affine 3.0.1"
  exit 77
fi
cargo build --locked --no-default-features --features nvjpeg2k
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
export CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so"
export LD_LIBRARY_PATH="$NVJPEG2K_ROOT/lib:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
build_jpeg2000_failure_boundary "$target_dir/debug/window-sampling-failure-boundary.so"
export CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY="$target_dir/debug/window-sampling-failure-boundary.so"
export LD_PRELOAD="$CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY${LD_PRELOAD:+:$LD_PRELOAD}"
export CUGEO_RASTER_RUN_WINDOW_SAMPLING_GPU=1
export CUGEO_RASTER_WINDOW_REFERENCE_DIR=${CUGEO_RASTER_WINDOW_REFERENCE_DIR:-$repo_dir/.local-evidence/architecture/window-sampling}
tests=(
  python_tests.test_window_sampling_gpu.WindowSamplingGpuTests.test_shared_pixels_status_validity_and_padding \
  python_tests.test_window_sampling_gpu.WindowSamplingGpuTests.test_jpeg2000_ordinary_pixels_frames_identity_and_padding \
  python_tests.test_window_sampling_gpu.WindowSamplingGpuTests.test_native_window_ownership_context_and_early_close \
  python_tests.test_window_sampling_gpu.WindowSamplingGpuTests.test_native_window_nodata_preservation_and_union_validity \
  python_tests.test_window_sampling_gpu.WindowSamplingGpuTests.test_native_window_failed_close_retains_lease_until_retry \
  python_tests.test_window_sampling_gpu.WindowSamplingGpuTests.test_excluded_geometry_refuses_before_device_writes
)
command=("$python_bin" -m unittest -v "${tests[@]}")
if [[ -z "$mode" ]]; then
  command+=(python_tests.test_window_sampling_gpu.WindowSamplingGpuTests.test_native_window_close_allows_independent_pool_progress)
else
  command=("$sanitizer" --tool "${mode#--}" --target-processes all --error-exitcode 93 "${command[@]}")
fi
run_qualification "${command[@]}"
