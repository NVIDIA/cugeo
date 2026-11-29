#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
nvimagecodec_root=${NVIMGCODEC_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvimgcodec}
runtime_timeout=${CUGEO_RASTER_NVIMAGECODEC_MULTI_ROI_TIMEOUT:-240}
mode=${1:---smoke}

case "$mode" in
  --smoke|--qualification|--all) ;;
  *)
    echo "usage: $0 [--smoke|--qualification|--all]" >&2
    exit 2
    ;;
esac

if [[ ! -f "$nvimagecodec_root/libnvimgcodec.so.0" ||
      ! -f "$nvimagecodec_root/include/nvimgcodec.h" ||
      ! -f "$nvimagecodec_root/extensions/libnvtiff_ext.so.0.9.0" ]]; then
  echo "exact nvImageCodec 0.9/nvTIFF extension layout is unavailable under $nvimagecodec_root" >&2
  exit 2
fi
if ! command -v timeout >/dev/null 2>&1; then
  echo "GNU timeout is required; nvImageCodec runtime probes may not run unbounded" >&2
  exit 2
fi
if ! /usr/bin/python3 -c 'from osgeo import gdal' >/dev/null 2>&1; then
  echo "system Python GDAL is required only as the external correctness oracle" >&2
  exit 2
fi

source_state=clean
if [[ -n $(git status --porcelain) ]]; then
  source_state=dirty
fi
if [[ "$mode" != "--smoke" && "$source_state" != "clean" ]]; then
  echo "STOP: qualification evidence requires a clean exact source revision" >&2
  exit 2
fi

hash_file() {
  sha256sum "$1" | awk '{print $1}'
}

# Digest of the per-file digests of every Rust source under $1, by path.
hash_tree() {
  local listing
  if ! listing=$(cd "$1" && find . -type f -name '*.rs' -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum); then
    echo "STOP: cannot hash every Rust source under $1" >&2
    exit 2
  fi
  if [[ -z $listing ]]; then
    echo "STOP: no Rust sources under $1" >&2
    exit 2
  fi
  printf '%s\n' "$listing" | sha256sum | awk '{print $1}'
}

revision=$(git rev-parse HEAD)
cargo_lock_sha256=$(hash_file Cargo.lock)
fixture_path=${CUGEO_RASTER_GPU_FIXTURE:-$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif}
fixture_sha256=$(hash_file "$fixture_path")
adapter_rust_sha256=$(hash_tree src/nvimagecodec)
# Digest of the per-file digests of the adapter translation unit's sources.
adapter_cpp_sha256=$(cd kernels/io &&
  sha256sum nvimgcodec.cpp io_common.hpp nvimgcodec/*.hpp | sha256sum | awk '{print $1}')
runtime_sha256=$(hash_file "$nvimagecodec_root/libnvimgcodec.so.0")
header_sha256=$(hash_file "$nvimagecodec_root/include/nvimgcodec.h")
extension_sha256=$(hash_file "$nvimagecodec_root/extensions/libnvtiff_ext.so.0.9.0")
gpu_identity=$(nvidia-smi \
  --query-gpu=name,uuid,driver_version,memory.total \
  --format=csv,noheader,nounits | sed -n '1p')
toolkit_identity=$(${CUDACXX:-/usr/local/cuda/bin/nvcc} --version | tail -n 1)
rustc_identity=$(rustc --version)
cargo_identity=$($cargo_bin --version)
oracle_identity=$(/usr/bin/python3 -c \
  'import platform,numpy; from osgeo import gdal; print("Python {}; GDAL {}; NumPy {}".format(platform.python_version(),gdal.VersionInfo("RELEASE_NAME"),numpy.__version__))')

printf 'identity.revision=%s\n' "$revision"
printf 'identity.source_state=%s\n' "$source_state"
printf 'identity.cargo_lock_sha256=%s\n' "$cargo_lock_sha256"
printf 'identity.fixture_path=%s\n' "$fixture_path"
printf 'identity.fixture_sha256=%s\n' "$fixture_sha256"
printf 'identity.adapter_rust_sha256=%s\n' "$adapter_rust_sha256"
printf 'identity.adapter_cpp_sha256=%s\n' "$adapter_cpp_sha256"
printf 'identity.nvimagecodec_runtime_sha256=%s\n' "$runtime_sha256"
printf 'identity.nvimagecodec_header_sha256=%s\n' "$header_sha256"
printf 'identity.nvtiff_extension_sha256=%s\n' "$extension_sha256"
printf 'identity.gpu=%s\n' "$gpu_identity"
printf 'identity.cuda_toolkit=%s\n' "$toolkit_identity"
printf 'identity.rustc=%s\n' "$rustc_identity"
printf 'identity.cargo=%s\n' "$cargo_identity"
printf 'identity.oracle=%s\n' "$oracle_identity"
printf 'protocol.mode=%s\n' "$mode"
printf 'protocol.hard_timeout_seconds=%s\n' "$runtime_timeout"

run_runtime() {
  set +e
  timeout --signal=TERM --kill-after=5s "${runtime_timeout}s" "$@"
  local status=$?
  set -e
  if [[ $status -eq 124 || $status -eq 137 ]]; then
    echo "STOP: nvImageCodec runtime probe exceeded the hard ${runtime_timeout}s timeout" >&2
    exit 124
  fi
  return "$status"
}

run_test() {
  local test_name=$1
  run_runtime env \
    LD_LIBRARY_PATH="$nvimagecodec_root${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    NVIMGCODEC_ROOT="$nvimagecodec_root" \
    "$cargo_bin" test --locked --no-default-features --features nvimagecodec \
      --lib "$test_name" -- --ignored --exact --nocapture --test-threads=1
}

cd "$repo_dir"
NVIMGCODEC_ROOT="$nvimagecodec_root" \
  "$cargo_bin" test --locked --no-default-features --features nvimagecodec \
    --lib --no-run

run_test nvimagecodec::tests::live_exact_multi_roi_batch_and_atomic_preflight

if [[ "$mode" == "--qualification" || "$mode" == "--all" ]]; then
  run_test nvimagecodec::tests::live_exact_64_request_multi_roi_matrix
fi

if [[ "$mode" == "--all" ]]; then
  NVIMGCODEC_ROOT="$nvimagecodec_root" \
    CUGEO_RASTER_NVIMAGECODEC_PASS_TIMEOUT="$runtime_timeout" \
    "$repo_dir/tools/test-nvimagecodec-scheduler.sh"
fi

echo "nvImageCodec exact-extension multi-ROI $mode rail passed"
