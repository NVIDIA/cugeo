#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n ${CARGO:-} ]]; then
  cargo_bin=$CARGO
elif command -v cargo >/dev/null 2>&1; then
  cargo_bin=$(command -v cargo)
else
  cargo_bin=$HOME/.cargo/bin/cargo
fi
stage_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-cpp-stage.XXXXXX")
trap 'rm -rf "$stage_dir"' EXIT

cd "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
source "$repo_dir/tools/native-test-environment.sh"
"$cargo_bin" build --locked
mkdir -p "$stage_dir/include/cugeo/raster/detail" "$stage_dir/lib" "$stage_dir/bin"
cp -R include/cugeo/raster/. "$stage_dir/include/cugeo/raster/"
cp "$target_dir/debug/libcugeo_raster.so" "$stage_dir/lib/"

select_raster_test_library "$stage_dir/lib/libcugeo_raster.so"

flags=(
  -std=c++20 -pedantic-errors -Wall -Wextra -Werror -Wconversion
  -Wsign-conversion -Wshadow -Wold-style-cast
  -I"$stage_dir/include"
)
link=(-L"$stage_dir/lib" -lcugeo_raster -Wl,-rpath,"$stage_dir/lib")
fixture="$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif"

compilers=()
for compiler in "${CXX:-c++}" g++ clang++; do
  if command -v "$compiler" >/dev/null 2>&1; then
    resolved=$(command -v "$compiler")
    seen=0
    for existing in "${compilers[@]:-}"; do
      if [[ "$existing" == "$resolved" ]]; then
        seen=1
      fi
    done
    if [[ $seen == 0 ]]; then
      compilers+=("$resolved")
    fi
  fi
done

if [[ ${#compilers[@]} == 0 ]]; then
  echo "a C++20 compiler is required" >&2
  exit 1
fi

# cuda_driver.hpp includes the CUDA driver header; examples/layout_cuda_smoke.cu
# compiles it in tools/test-gpu.sh.
standalone_headers=()
while IFS= read -r header; do
  header=${header#"$stage_dir/include/"}
  if [[ $header != cugeo/raster/cuda_driver.hpp ]]; then
    standalone_headers+=("$header")
  fi
done < <(find "$stage_dir/include/cugeo/raster" -name "*.hpp" -type f | LC_ALL=C sort)

for compiler in "${compilers[@]}"; do
  label=$(basename "$compiler")
  "$compiler" "${flags[@]}" -x c++ tests/crs_writer.c "${link[@]}" -lproj -o "$stage_dir/bin/crs-writer-$label"
  "$stage_dir/bin/crs-writer-$label" "$stage_dir" "$fixture"

  for header in "${standalone_headers[@]}"; do
    printf '#include <%s>\n' "$header" |
      "$compiler" "${flags[@]}" -x c++ -fsyntax-only -
  done
  for negative_case in CUGEO_RASTER_TEST_CONST_MUTABLE_VIEW \
    CUGEO_RASTER_TEST_CONST_WARP_DESTINATION; do
    negative_log="$stage_dir/$label-$negative_case.log"
    if "$compiler" "${flags[@]}" -D"$negative_case" -fsyntax-only \
      tests/cpp/negative_const_destination.cpp >"$negative_log" 2>&1; then
      echo "$label accepted const storage as a writable destination" >&2
      exit 1
    fi
    if ! grep -Eq 'must not be const|destinations must be mutable' \
      "$negative_log"; then
      cat "$negative_log" >&2
      echo "$label failed the const-destination test for an unexpected reason" >&2
      exit 1
    fi
  done
  "$compiler" "${flags[@]}" tests/cpp/facade.cpp "${link[@]}" \
    -o "$stage_dir/bin/facade-$label"
  "$stage_dir/bin/facade-$label" "$fixture"
  "$compiler" "${flags[@]}" tests/cpp/metadata.cpp "${link[@]}" \
    -o "$stage_dir/bin/metadata-$label"
  "$stage_dir/bin/metadata-$label" "$repo_dir/tests/data/dataset_metadata"
  "$compiler" "${flags[@]}" tests/cpp/rpc.cpp "${link[@]}" \
    -o "$stage_dir/bin/rpc-$label"
  "$stage_dir/bin/rpc-$label"
  "$compiler" "${flags[@]}" tests/cpp/rpc_uncertainty.cpp "${link[@]}" \
    -o "$stage_dir/bin/rpc-uncertainty-$label"
  "$stage_dir/bin/rpc-uncertainty-$label"
  "$compiler" "${flags[@]}" tests/cpp/async_facade.cpp "${link[@]}" \
    -o "$stage_dir/bin/async-facade-$label"
  "$stage_dir/bin/async-facade-$label"
  "$stage_dir/bin/async-facade-$label" --surface \
    >"$stage_dir/$label-async-surface.txt"
  diff -u tests/cpp/snapshots/async-owners.txt \
    "$stage_dir/$label-async-surface.txt"
  set +e
  "$stage_dir/bin/async-facade-$label" --destructor-failure
  destructor_status=$?
  set -e
  if [[ $destructor_status -ne 77 ]]; then
    echo "$label async destructor did not fail closed (status $destructor_status)" >&2
    exit 1
  fi
  set +e
  "$stage_dir/bin/async-facade-$label" --destroy-destructor-failure
  destroy_destructor_status=$?
  set -e
  if [[ $destroy_destructor_status -ne 77 ]]; then
    echo "$label pointer-close destructor did not fail closed (status $destroy_destructor_status)" >&2
    exit 1
  fi
  "$compiler" "${flags[@]}" examples/native.cpp "${link[@]}" \
    -o "$stage_dir/bin/example-$label"
  "$stage_dir/bin/example-$label" "$fixture"
done

cmake -S "$repo_dir/../cugeo-proj" -B "$stage_dir/proj-package-build" \
  -DCUGEO_PROJ_LIBRARY_FILE="$CUGEO_PROJ_LIBRARY" \
  -DCMAKE_INSTALL_PREFIX="$stage_dir/prefix"
cmake --install "$stage_dir/proj-package-build"
cmake -S . -B "$stage_dir/package-build" \
  -DCUGEO_RASTER_LIBRARY_FILE="$target_dir/debug/libcugeo_raster.so" \
  -DCMAKE_INSTALL_PREFIX="$stage_dir/prefix"
cmake --build "$stage_dir/package-build"
cmake --install "$stage_dir/package-build"
cmake -S tests/cpp/install_consumer -B "$stage_dir/consumer-build" \
  -DCMAKE_PREFIX_PATH="$stage_dir/prefix" \
  -DCMAKE_CXX_COMPILER="${compilers[0]}"
cmake --build "$stage_dir/consumer-build"
select_raster_test_library "$stage_dir/prefix/lib/libcugeo_raster.so"
"$stage_dir/consumer-build/cugeo-raster-cpp-install-consumer" "$fixture"
"$stage_dir/consumer-build/cugeo-raster-cpp-rpc-consumer"
"$stage_dir/consumer-build/cugeo-raster-cpp-rpc-uncertainty-consumer"

echo "installed-stage C++20 host and async facades and ${#standalone_headers[@]} standalone headers passed with ${#compilers[@]} compiler(s)"
