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
stage_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-c-stage.XXXXXX")
trap 'rm -rf "$stage_dir"' EXIT

cd "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
source "$repo_dir/tools/native-test-environment.sh"
"$cargo_bin" build --locked
mkdir -p "$stage_dir/include/cugeo/raster" "$stage_dir/lib" "$stage_dir/bin"
cp include/cugeo/raster/raster.h "$stage_dir/include/cugeo/raster/"
cp "$target_dir/debug/libcugeo_raster.so" "$stage_dir/lib/"
select_raster_test_library "$target_dir/debug/libcugeo_raster.so"
cp examples/native.c "$stage_dir/cugeo-raster-c-golden.c"

strict_flags=(
  -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wconversion
  -Wsign-conversion -Wshadow -Wstrict-prototypes -Wmissing-prototypes
)
fixture="$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif"

compilers=()
for compiler in "${CC:-cc}" gcc clang; do
  if command -v "$compiler" >/dev/null 2>&1; then
    resolved=$(command -v "$compiler")
    identity=$(readlink -f "$resolved")
    seen=0
    for existing in "${compilers[@]:-}"; do
      if [[ $(readlink -f "$existing") == "$identity" ]]; then
        seen=1
      fi
    done
    if [[ $seen == 0 ]]; then
      compilers+=("$resolved")
    fi
  fi
done

if [[ ${#compilers[@]} == 0 ]]; then
  echo "a C11 compiler is required" >&2
  exit 1
fi

for compiler in "${compilers[@]}"; do
  select_raster_test_library "$target_dir/debug/libcugeo_raster.so"
  label=$(basename "$compiler")
  "$compiler" "${strict_flags[@]}" -Iinclude tests/crs_writer.c -L"$target_dir/debug" -lcugeo_raster -lproj -Wl,-rpath,"$target_dir/debug" -o "$stage_dir/bin/crs-writer-$label"
  "$stage_dir/bin/crs-writer-$label" "$stage_dir" "$fixture"

  "$compiler" "${strict_flags[@]}" -Iinclude tests/rpc_values.c \
    -L"$target_dir/debug" -Wl,-rpath,"$target_dir/debug" -lcugeo_raster \
    -o "$stage_dir/bin/rpc-values-$label"
  "$stage_dir/bin/rpc-values-$label"

  "$compiler" "${strict_flags[@]}" -Iinclude examples/native.c \
    -L"$target_dir/debug" -Wl,-rpath,"$target_dir/debug" -lcugeo_raster \
    -o "$stage_dir/bin/source-$label"
  "$stage_dir/bin/source-$label" "$fixture"

  (
    cd "$stage_dir"
    "$compiler" "${strict_flags[@]}" -I"$stage_dir/include" \
      cugeo-raster-c-golden.c -L"$stage_dir/lib" -lcugeo_raster \
      -Wl,-rpath,"$stage_dir/lib" -o "bin/installed-$label"
    select_raster_test_library "$stage_dir/lib/libcugeo_raster.so"
    "bin/installed-$label" "$fixture"
    "$compiler" "${strict_flags[@]}" -I"$stage_dir/include" \
      "$repo_dir/tests/rpc_values.c" -L"$stage_dir/lib" -lcugeo_raster \
      -Wl,-rpath,"$stage_dir/lib" -o "bin/installed-rpc-values-$label"
    "bin/installed-rpc-values-$label"
  )
done

ldd "$stage_dir/lib/libcugeo_raster.so" >"$stage_dir/ldd.txt"
if grep -q 'not found' "$stage_dir/ldd.txt"; then
  cat "$stage_dir/ldd.txt" >&2
  echo "staged libcugeo_raster.so has an unresolved dependency" >&2
  exit 1
fi
if grep -qi 'gdal' "$stage_dir/ldd.txt"; then
  cat "$stage_dir/ldd.txt" >&2
  echo "default C consumer must not load GDAL" >&2
  exit 1
fi

echo "source-tree and installed-stage strict C11 golden example passed with ${#compilers[@]} compiler(s)"
