#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds and runs the C, C++ and CUDA device API consumers.
# Exit status: 0 when every check ran and passed; 77 when the CUDA compiler or
# a CUDA device is unavailable, after printing "SKIP <reason>"; any other
# nonzero status is a failure.
set -euo pipefail
# 77 is reserved for a reported skip; any other step exiting 77 is a failure.
trap 'failed=$?; if (( failed == 77 )); then exit 1; fi' ERR

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${CARGO_TARGET_DIR:-$repo_dir/target}/debug"
rustc_bin="${RUSTC:-$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin/rustc}"
cargo_bin="${CARGO:-$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin/cargo}"
nvcc_bin="${CUDACXX:-}"
if [[ -z "$nvcc_bin" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    nvcc_bin="$(command -v nvcc)"
  elif [[ -x /usr/local/cuda-13.1/bin/nvcc ]]; then
    nvcc_bin=/usr/local/cuda-13.1/bin/nvcc
  else
    echo "SKIP CUDA compiler unavailable; set CUDACXX or put nvcc on PATH"
    exit 77
  fi
fi
cuda_root="$(cd "$(dirname "$nvcc_bin")/.." && pwd)"
test_root="$(mktemp -d /tmp/cugeo-proj-device-api.XXXXXX)"
trap 'rm -rf "${test_root}"' EXIT

python3 "$repo_dir/tests/cpp/device_adapter_test.py"

RUSTC="$rustc_bin" CUDACXX="$nvcc_bin" CUDA_HOME="$cuda_root" \
  CUGEO_PROJ_CUDA_ARCHS=89 "$cargo_bin" build --locked --features cuda

cc -std=c11 -Wall -Wextra -Werror -pedantic -I"$repo_dir/include" \
  "$repo_dir/tests/cpp/device_header_c.c" -fsyntax-only

c++ -std=c++20 -Wall -Wextra -Werror -pedantic \
  -I"$repo_dir/include" "$repo_dir/tests/cpp/device_descriptor_host.cpp" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" \
  -lcugeo_proj -o "$test_root/descriptor-host"
"$test_root/descriptor-host"

for format in stale unknown arithmetic; do
  overlay="$test_root/$format/cugeo/proj"
  mkdir -p "$overlay"
  case "$format" in
    stale) sed 's/API_VERSION 4u/API_VERSION 3u/' \
      "$repo_dir/include/cugeo/proj/device_utm_experimental.h" > "$overlay/device_utm_experimental.h" ;;
    unknown) sed 's/API_VERSION 4u/API_VERSION 5u/' \
      "$repo_dir/include/cugeo/proj/device_utm_experimental.h" > "$overlay/device_utm_experimental.h" ;;
    arithmetic) sed -e 's/DOUBLE_ANGLE = 1/DOUBLE_ANGLE = 11/' \
      -e 's/AUXILIARY_LATITUDE = 2/AUXILIARY_LATITUDE = 12/' \
      -e 's/AUXILIARY_LATITUDE_SOUTH_POLE_STRICT = 3/AUXILIARY_LATITUDE_SOUTH_POLE_STRICT = 13/' \
      -e 's/DOUBLE_ANGLE_FUSED = 4/DOUBLE_ANGLE_FUSED = 14/' \
      -e 's/AUXILIARY_LATITUDE_FUSED = 5/AUXILIARY_LATITUDE_FUSED = 15/' \
      -e 's/AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED = 6/AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED = 16/' \
      -e 's/DOUBLE_ANGLE_FUSED_LOOP = 7/DOUBLE_ANGLE_FUSED_LOOP = 17/' \
      -e 's/AUXILIARY_LATITUDE_FUSED_LOOP = 8/AUXILIARY_LATITUDE_FUSED_LOOP = 18/' \
      -e 's/AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP = 9/AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP = 19/' \
      "$repo_dir/include/cugeo/proj/device_utm_experimental.h" > "$overlay/device_utm_experimental.h" ;;
  esac
  "$nvcc_bin" -std=c++20 -arch=sm_89 -I"$test_root/$format" -I"$repo_dir/include" \
    "$repo_dir/tests/cpp/device_format_rejection.cu" \
    -L"$build_dir" -Xlinker -rpath -Xlinker "$build_dir" \
    -lcugeo_proj -o "$test_root/reject-$format"
  "$test_root/reject-$format"
  echo "PASS: device UTM rejects $format descriptor interpretation"
done

cmake -S "$repo_dir" -B "$test_root/package-build" \
  -DCUGEO_PROJ_LIBRARY_FILE="$build_dir/libcugeo_proj.so" \
  -DCMAKE_INSTALL_PREFIX="$test_root/prefix"
cmake --install "$test_root/package-build"
env CUDACXX="$nvcc_bin" cmake \
  -S "$repo_dir/tests/cpp/device_install_consumer" \
  -B "$test_root/consumer-build" \
  -DCMAKE_PREFIX_PATH="$test_root/prefix"
cmake --build "$test_root/consumer-build"
env CUDACXX="$nvcc_bin" python3 \
  "$repo_dir/experiments/cpp-device-utm/build.py" \
  --prefix "$test_root/prefix" \
  --build "$test_root/fused-build" \
  --architecture 89
fused_status=0
python3 "$repo_dir/tests/cpp/device_adapter_test.py" \
  "$test_root/fused-build/cugeo-proj-device-utm-fused-runner" || fused_status=$?
runtime_status=0
LD_LIBRARY_PATH="$test_root/prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$test_root/consumer-build/cugeo-proj-device-install-consumer" || runtime_status=$?
for status in "$fused_status" "$runtime_status"; do
  if [[ $status -ne 0 && $status -ne 77 ]]; then
    exit "$status"
  fi
done

"$cuda_root/bin/cuobjdump" --dump-resource-usage \
  "$build_dir/libcugeo_proj.so" | \
  grep -A4 'transform_contiguous_kernel' | head -n5

if [[ $fused_status -eq 77 || $runtime_status -eq 77 ]]; then
  echo "SKIP CUDA device unavailable; device runtime and numerical checks did not run"
  exit 77
fi
