#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -uo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
evidence_root=${CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT:-$repo_dir/.local-evidence/architecture}
lane=${1:-all}
if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then set -x; fi
gpu_rows=(gpu gpu-gdal-oracle gpu-nvtiff-device-read gpu-nvimagecodec gpu-sanitizer
  gpu-nvtiff-window gpu-window-sampling gpu-sentinel2-l1b gpu-jpeg2000-affine
  gpu-masks-cuda gpu-point-sampling)
if [[ $lane == --list-gpu && $# -eq 1 ]]; then
  printf '%s\n' "${gpu_rows[@]}"
  exit 0
fi
cd "$repo_dir"

usage() {
  echo "usage: $0 {host|features|gpu|packaging|all}" >&2
}

case "$lane" in
  host|features|gpu|packaging|all) ;;
  *) usage; exit 2 ;;
esac

mkdir -p "$evidence_root/runs"
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
summary="$evidence_root/runs/$run_id.tsv"
target_root=${CUGEO_RASTER_ARCHITECTURE_TARGET_ROOT:-/tmp/cugeo-raster-architecture-$run_id}
: >"$summary"

record() {
  printf '%s\t%s\t%s\n' "$1" "$2" "$3" | tee -a "$summary"
}

run_lane() {
  local name=$1
  local log="$evidence_root/runs/$run_id-$name.log"
  shift
  if "$@" >"$log" 2>&1; then
    record "$name" PASS "$log"
    return 0
  else
    local status=$?
    record "$name" FAIL "$log"
    tail -80 "$log" >&2
    return "$status"
  fi
}

host() {
  local status=0
  run_lane host-format "${PYTHON:-python3}" "$repo_dir/tools/check-rust-format.py" || status=$?
  run_lane host-native env \
    -u CUGEO_RASTER_RUN_CUDA_LAYOUT_PYTHON \
    -u CUGEO_RASTER_RUN_CUDA_RUNTIME \
    -u CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU \
    CARGO_TARGET_DIR="$target_root/host" tools/test-native.sh || status=$?
  run_lane host-extensions env CUGEO_RASTER_EXTENSION_BUILD_ROOT="$target_root/extensions" tools/test-extension-builds.sh host || status=$?
  return "$status"
}

features() {
  run_lane features env CARGO_TARGET_DIR="$target_root/features" tools/test-features.sh || return $?
  run_lane features-extension-controls env CUGEO_RASTER_EXTENSION_BUILD_ROOT="$target_root/extensions" tools/test-extension-builds.sh negative-controls
}

gpu() {
  if ! nvidia-smi -L >/dev/null 2>&1; then
    for row in "${gpu_rows[@]}"; do record "$row" UNTESTED "live NVIDIA GPU unavailable"; done
    return 0
  fi
  if [[ -z ${CUGEO_PROJ_LIBRARY:-} && -z ${CUGEO_PROJ_ROOT:-} ]]; then
    record gpu UNTESTED "CUGEO_PROJ_LIBRARY/CUGEO_PROJ_ROOT unset"
    local independent_status=0
    jpeg2000_affine || independent_status=$?
    masks_cuda || independent_status=$?
    point_sampling || independent_status=$?
    return "$independent_status"
  fi
  local arguments=()
  local gdal_skipped=0
  local sanitizer_skipped=0
  local nvimagecodec_skipped=0
  if ! command -v gdal-config >/dev/null 2>&1; then
    arguments+=(--skip-gdal-oracle)
    gdal_skipped=1
    record gpu-gdal-oracle UNTESTED "gdal-config unavailable"
  fi
  local nvimagecodec_root=${NVIMGCODEC_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvimgcodec}
  if [[ ! -f "$nvimagecodec_root/libnvimgcodec.so.0" ||
        ! -f "$nvimagecodec_root/include/nvimgcodec.h" ]]; then
    arguments+=(--skip-nvimagecodec)
    nvimagecodec_skipped=1
    record gpu-nvimagecodec UNTESTED "nvImageCodec runtime unavailable"
  fi
  local compute_sanitizer=${COMPUTE_SANITIZER:-${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer}
  if [[ ! -x "$compute_sanitizer" ]]; then
    arguments+=(--skip-sanitizer)
    sanitizer_skipped=1
    record gpu-sanitizer UNTESTED "Compute Sanitizer unavailable"
  fi
  local status=0
  if run_lane gpu env CUGEO_RASTER_GPU_TARGET_DIR="$target_root/gpu" \
    CUGEO_RASTER_GPU_ROW=gpu CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU=1 COMPUTE_SANITIZER="$compute_sanitizer" \
    tools/test-gpu.sh "${arguments[@]}"; then
    record gpu-nvtiff-device-read PASS "included in GPU lane"
    if [[ $gdal_skipped -eq 0 ]]; then record gpu-gdal-oracle PASS "included in GPU lane"; fi
    if [[ $nvimagecodec_skipped -eq 0 ]]; then
      record gpu-nvimagecodec PASS "scalar decode included in GPU lane"
    fi
    if [[ $sanitizer_skipped -eq 0 ]]; then
      record gpu-sanitizer PASS "$evidence_root/compute-sanitizer"
    fi
  else
    status=$?
    record gpu-nvtiff-device-read UNTESTED "GPU lane exited $status; see its log and command results"
    if [[ $gdal_skipped -eq 0 ]]; then record gpu-gdal-oracle UNTESTED "GPU lane exited $status; see its log and command results"; fi
    if [[ $nvimagecodec_skipped -eq 0 ]]; then record gpu-nvimagecodec UNTESTED "GPU lane exited $status; see its log and command results"; fi
    if [[ $sanitizer_skipped -eq 0 ]]; then record gpu-sanitizer UNTESTED "GPU lane exited $status; see its log and command results"; fi
  fi
  jpeg2000_affine || status=$?
  masks_cuda || status=$?
  point_sampling || status=$?
  return "$status"
}

point_sampling() {
  local log="$evidence_root/runs/$run_id-gpu-point-sampling.log"
  local status=0
  env CUGEO_RASTER_GPU_ROW=gpu-point-sampling CARGO_TARGET_DIR="$target_root/point-sampling" tools/test-point-sampling.sh >"$log" 2>&1 || status=$?
  if [[ $status -eq 0 ]]; then
    record gpu-point-sampling PASS "$log"
  elif [[ $status -eq 77 ]] && grep -q '^SKIP ' "$log"; then
    record gpu-point-sampling UNTESTED "$(grep -m 1 '^SKIP ' "$log")"
  else
    record gpu-point-sampling FAIL "$log"
    tail -80 "$log" >&2
    return "$status"
  fi
}

masks_cuda() {
  local log="$evidence_root/runs/$run_id-gpu-masks-cuda.log"
  local status=0
  CUGEO_RASTER_GPU_ROW=gpu-masks-cuda tools/test-masks-cuda.sh >"$log" 2>&1 || status=$?
  if [[ $status -eq 0 ]]; then
    record gpu-masks-cuda PASS "$log"
  elif [[ $status -eq 77 ]] && grep -q '^SKIP ' "$log"; then
    record gpu-masks-cuda UNTESTED "$(grep -m 1 '^SKIP ' "$log")"
  else
    record gpu-masks-cuda FAIL "$log"
    tail -80 "$log" >&2
    return "$status"
  fi
}

jpeg2000_affine() {
  local tiff_log="$evidence_root/runs/$run_id-gpu-nvtiff-window.log"
  local tiff_status=0
  env CUGEO_RASTER_GPU_ROW=gpu-nvtiff-window CARGO_TARGET_DIR="$target_root/nvtiff-window" tools/test-nvtiff-window.sh >"$tiff_log" 2>&1 || tiff_status=$?
  if [[ $tiff_status -eq 0 ]]; then
    record gpu-nvtiff-window PASS "$tiff_log"
  elif [[ $tiff_status -eq 77 ]] && grep -q '^SKIP ' "$tiff_log"; then
    record gpu-nvtiff-window UNTESTED "$(grep -m 1 '^SKIP ' "$tiff_log")"
  else
    record gpu-nvtiff-window FAIL "$tiff_log"
    tail -80 "$tiff_log" >&2
  fi
  local window_log="$evidence_root/runs/$run_id-gpu-window-sampling.log"
  local window_status=0
  env CUGEO_RASTER_GPU_ROW=gpu-window-sampling CARGO_TARGET_DIR="$target_root/jpeg2000-affine" tools/test-window-sampling.sh >"$window_log" 2>&1 || window_status=$?
  if [[ $window_status -eq 0 ]]; then
    record gpu-window-sampling PASS "$window_log"
  elif [[ $window_status -eq 77 ]] && grep -q '^SKIP ' "$window_log"; then
    record gpu-window-sampling UNTESTED "$(grep -m 1 '^SKIP ' "$window_log")"
  else
    record gpu-window-sampling FAIL "$window_log"
    tail -80 "$window_log" >&2
  fi
  local l1b_log="$evidence_root/runs/$run_id-gpu-sentinel2-l1b.log"
  local l1b_status=0
  env CUGEO_RASTER_GPU_ROW=gpu-sentinel2-l1b CARGO_TARGET_DIR="$target_root/jpeg2000-affine" tools/test-sentinel2-l1b.sh >"$l1b_log" 2>&1 || l1b_status=$?
  if [[ $l1b_status -eq 0 ]]; then
    record gpu-sentinel2-l1b PASS "$l1b_log"
  elif [[ $l1b_status -eq 77 ]] && grep -q '^SKIP ' "$l1b_log"; then
    record gpu-sentinel2-l1b UNTESTED "$(grep -m 1 '^SKIP ' "$l1b_log")"
  else
    record gpu-sentinel2-l1b FAIL "$l1b_log"
    tail -80 "$l1b_log" >&2
  fi
  local log="$evidence_root/runs/$run_id-gpu-jpeg2000-affine.log"
  local status=0
  env CUGEO_RASTER_GPU_ROW=gpu-jpeg2000-affine CARGO_TARGET_DIR="$target_root/jpeg2000-affine" tools/test-jpeg2000-affine.sh >"$log" 2>&1 || status=$?
  if [[ $status -eq 0 ]]; then
    record gpu-jpeg2000-affine PASS "$log"
  elif [[ $status -eq 77 ]] && grep -q '^SKIP ' "$log"; then
    record gpu-jpeg2000-affine UNTESTED "$(grep -m 1 '^SKIP ' "$log")"
  else
    record gpu-jpeg2000-affine FAIL "$log"
    tail -80 "$log" >&2
    return "$status"
  fi
  if [[ $l1b_status -ne 0 && $l1b_status -ne 77 ]]; then return "$l1b_status"; fi
  if [[ $tiff_status -ne 0 && $tiff_status -ne 77 ]]; then return "$tiff_status"; fi
  return "$window_status"
}

packaging() {
  run_lane packaging env CARGO_TARGET_DIR="$target_root/packaging" tools/test-wheel.sh || return $?
  run_lane packaging-extensions env CUGEO_RASTER_EXTENSION_BUILD_ROOT="$target_root/extensions" tools/test-extension-builds.sh packaging
}

result=0
case "$lane" in
  host) host || result=$? ;;
  features) features || result=$? ;;
  gpu) gpu || result=$? ;;
  packaging) packaging || result=$? ;;
  all)
    host || result=1
    features || result=1
    gpu || result=1
    packaging || result=1
    ;;
esac

echo "architecture lane summary: $summary"
cat "$summary"
exit "$result"
