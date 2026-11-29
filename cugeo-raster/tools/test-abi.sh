#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -Eeuo pipefail
trap 'echo "test-abi.sh: line $LINENO exited $?: $BASH_COMMAND" >&2' ERR

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
c_compiler=${CC:-cc}
cxx_compiler=${CXX:-c++}
cargo_bin=${CARGO:-cargo}
nm_bin=${NM:-nm}
readelf_bin=${READELF:-readelf}
python_bin=${PYTHON:-python3}
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-abi.XXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT

cd "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
source "$repo_dir/tools/native-test-environment.sh"

# grep -q reads files, never a pipe: with pipefail, its early exit makes the
# writer's SIGPIPE fail or pass the pipeline by scheduling.
require_version_node() {
  local binary=$1
  local listing="$temporary_dir/version-info.txt"
  "$readelf_bin" --version-info "$binary" >"$listing"
  if ! grep -q 'Name: CUGEO_RASTER_8\.0' "$listing"; then
    echo "$binary has no CUGEO_RASTER_8.0 version node" >&2
    return 1
  fi
}

check_stable_elf_version() {
  local library=$1
  local dynamic="$temporary_dir/dynamic.txt"
  "$readelf_bin" -d "$library" >"$dynamic"
  if grep -q 'Library soname' "$dynamic"; then
    echo "Cargo libcugeo_raster.so must not advertise an uninstalled SONAME" >&2
    return 1
  fi
  require_version_node "$library"
  "$readelf_bin" --dyn-syms --wide "$library" |
    awk '
      $8 ~ /^cugeo_raster_/ {
        seen = 1
        if ($8 !~ /@@CUGEO_RASTER_8\.0$/) {
          print "public ELF symbol outside CUGEO_RASTER_8.0: " $8 > "/dev/stderr"
          bad = 1
        }
      }
      END {
        if (!seen) print "no cugeo_raster_ dynamic symbol" > "/dev/stderr"
        if (!seen || bad) exit 1
      }
    '
}

c_flags=(
  -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wconversion
  -Wsign-conversion -Wshadow -Wstrict-prototypes -Wmissing-prototypes
  -Iinclude
)
cxx_flags=(
  -std=c++20 -pedantic-errors -Wall -Wextra -Werror -Wconversion
  -Wsign-conversion -Wshadow -Iinclude
)

"$c_compiler" "${c_flags[@]}" -fsyntax-only tests/abi/header.c
"$cxx_compiler" "${cxx_flags[@]}" -fsyntax-only tests/abi/header.cpp

"$python_bin" tests/abi/inspect_header.py signatures include/cugeo/raster/raster.h \
  >"$temporary_dir/function_signatures.txt"
diff -u tests/abi/snapshots/function-signatures.txt \
  "$temporary_dir/function_signatures.txt"
"$python_bin" tests/abi/inspect_header.py signature-probe \
  tests/abi/snapshots/function-signatures.txt \
  >"$temporary_dir/signature_probe.c"
"$c_compiler" "${c_flags[@]}" -fsyntax-only \
  "$temporary_dir/signature_probe.c"
"$cxx_compiler" "${cxx_flags[@]}" -x c++ -fsyntax-only \
  "$temporary_dir/signature_probe.c"

"$python_bin" tests/abi/inspect_header.py layout-probe include/cugeo/raster/raster.h \
  >"$temporary_dir/layout_probe.c"
"$c_compiler" "${c_flags[@]}" "$temporary_dir/layout_probe.c" \
  -o "$temporary_dir/layout_c"
"$cxx_compiler" "${cxx_flags[@]}" -x c++ "$temporary_dir/layout_probe.c" \
  -o "$temporary_dir/layout_cxx"
"$temporary_dir/layout_c" >"$temporary_dir/layout_c.txt"
"$temporary_dir/layout_cxx" >"$temporary_dir/layout_cxx.txt"
diff -u tests/abi/snapshots/layout-lp64.txt "$temporary_dir/layout_c.txt"
diff -u tests/abi/snapshots/layout-lp64.txt "$temporary_dir/layout_cxx.txt"

"$python_bin" tests/abi/inspect_header.py mirror-check include/cugeo/raster/raster.h
"$python_bin" tests/abi/inspect_header.py mirror-tests include/cugeo/raster/raster.h \
  >"$temporary_dir/expected_mirror_tests.txt"
"$cargo_bin" test --locked --lib abi_mirror_layouts -- --list \
  >"$temporary_dir/rust_tests.txt"
sed -n '/::abi_mirror_layouts: test$/p' "$temporary_dir/rust_tests.txt" | \
  LC_ALL=C sort >"$temporary_dir/actual_mirror_tests.txt"
diff -u "$temporary_dir/expected_mirror_tests.txt" "$temporary_dir/actual_mirror_tests.txt"
"$cargo_bin" test --locked --lib abi_mirror_layouts

"$python_bin" tests/abi/inspect_header.py constants-probe include/cugeo/raster/raster.h \
  >"$temporary_dir/constants_probe.c"
"$c_compiler" "${c_flags[@]}" "$temporary_dir/constants_probe.c" \
  -o "$temporary_dir/constants_c"
"$cxx_compiler" "${cxx_flags[@]}" -x c++ \
  "$temporary_dir/constants_probe.c" -o "$temporary_dir/constants_cxx"
"$temporary_dir/constants_c" >"$temporary_dir/constants_c.txt"
"$temporary_dir/constants_cxx" >"$temporary_dir/constants_cxx.txt"
diff -u tests/abi/snapshots/constants-enums.txt \
  "$temporary_dir/constants_c.txt"
diff -u tests/abi/snapshots/constants-enums.txt \
  "$temporary_dir/constants_cxx.txt"

if [[ ${CUGEO_RASTER_ABI_SKIP_BUILD:-0} != 1 ]]; then
  "$cargo_bin" build --locked
fi
case "$(uname -s)" in
  Linux) shared_library="$target_dir/debug/libcugeo_raster.so" ;;
  *)
    echo "ABI symbol snapshot currently supports ELF/Linux only" >&2
    exit 1
    ;;
esac
select_raster_test_library "$shared_library"
"$c_compiler" "${c_flags[@]}" tests/abi/typed_metadata.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/typed_metadata"
"$temporary_dir/typed_metadata"
"$cxx_compiler" "${cxx_flags[@]}" tests/abi/memory_admission_runtime.cpp \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/memory_admission_runtime"
"$temporary_dir/memory_admission_runtime"
"$c_compiler" "${c_flags[@]}" tests/abi/read_geometry.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/read_geometry_c"
"$temporary_dir/read_geometry_c"
"$cxx_compiler" "${cxx_flags[@]}" -Wno-missing-field-initializers -x c++ tests/abi/read_geometry.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/read_geometry_cpp"
"$temporary_dir/read_geometry_cpp"
"$c_compiler" "${c_flags[@]}" tests/abi/affine_coordinates.c \
  -L"$target_dir/debug" -lcugeo_raster -lm -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/affine_coordinates_c"
"$temporary_dir/affine_coordinates_c"
"$cxx_compiler" "${cxx_flags[@]}" -Wno-missing-field-initializers -x c++ tests/abi/affine_coordinates.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/affine_coordinates_cpp"
"$temporary_dir/affine_coordinates_cpp"
"$python_bin" - "$temporary_dir/rpc-image.tif" <<'PY'
import json
from pathlib import Path
import sys
payload = json.loads(Path("tests/data/rpc_pixels.json").read_text())["payload"]
Path(sys.argv[1]).write_bytes(bytes.fromhex(payload["image"]))
PY
"$cxx_compiler" "${cxx_flags[@]}" tests/abi/rpc_reproject.cpp \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/rpc_reproject_cpp"
"$temporary_dir/rpc_reproject_cpp" "$temporary_dir/rpc-image.tif"
"$c_compiler" "${c_flags[@]}" tests/abi/dataset_masks.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/dataset_masks_c"
"$temporary_dir/dataset_masks_c"
"$cxx_compiler" "${cxx_flags[@]}" -Wno-missing-field-initializers -x c++ tests/abi/dataset_masks.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/dataset_masks_cpp"
"$temporary_dir/dataset_masks_cpp"
"$c_compiler" "${c_flags[@]}" tests/abi/jpeg2000_masks.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/jpeg2000_masks_c"
"$temporary_dir/jpeg2000_masks_c"
"$cxx_compiler" "${cxx_flags[@]}" -Wno-missing-field-initializers -x c++ tests/abi/jpeg2000_masks.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/jpeg2000_masks_cpp"
"$temporary_dir/jpeg2000_masks_cpp"
"$c_compiler" "${c_flags[@]}" tests/abi/masks_cuda.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/masks_cuda_c"
"$temporary_dir/masks_cuda_c"
"$cxx_compiler" "${cxx_flags[@]}" -Wno-missing-field-initializers -x c++ tests/abi/masks_cuda.c \
  -L"$target_dir/debug" -lcugeo_raster -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/masks_cuda_cpp"
"$temporary_dir/masks_cuda_cpp"
"$c_compiler" "${c_flags[@]}" tests/abi/reproject_abi.c \
  -L"$target_dir/debug" -lcugeo_raster -lproj -lm -Wl,-rpath,"$target_dir/debug" \
  -o "$temporary_dir/reproject_abi"
"$c_compiler" "${c_flags[@]}" -I../cugeo-proj/include -fPIC -shared \
  tests/abi/proj_abi_mismatch.c -o "$temporary_dir/proj_abi_mismatch.so"
"$temporary_dir/reproject_abi"
LD_PRELOAD="$temporary_dir/proj_abi_mismatch.so${LD_PRELOAD:+:$LD_PRELOAD}" \
  "$temporary_dir/reproject_abi" --mismatch-identity
LD_PRELOAD="$temporary_dir/proj_abi_mismatch.so${LD_PRELOAD:+:$LD_PRELOAD}" \
  "$temporary_dir/reproject_abi" --mismatch-operation
require_version_node "$temporary_dir/typed_metadata"
"$nm_bin" -D --defined-only "$shared_library" |
  awk '{ name=$NF; sub(/@.*/, "", name); if (name ~ /^cugeo_raster_/) print name }' |
  LC_ALL=C sort -u >"$temporary_dir/exported_symbols.txt"
"$python_bin" tests/abi/inspect_header.py symbols include/cugeo/raster/raster.h \
  >"$temporary_dir/header_symbols.txt"
diff -u tests/abi/snapshots/exported-symbols.txt \
  "$temporary_dir/exported_symbols.txt"
diff -u tests/abi/snapshots/exported-symbols.txt \
  "$temporary_dir/header_symbols.txt"
"$nm_bin" -D --defined-only "$shared_library" |
  awk '{ name=$NF; sub(/@.*/, "", name); if (name != "CUGEO_RASTER_8.0") print name }' |
  LC_ALL=C sort -u >"$temporary_dir/all_dynamic_definitions.txt"
diff -u tests/abi/snapshots/exported-symbols.txt \
  "$temporary_dir/all_dynamic_definitions.txt"
cat tests/abi/snapshots/exported-symbols.txt \
  tests/abi/snapshots/experimental-exported-symbols.txt |
  LC_ALL=C sort -u >"$temporary_dir/all_expected_symbols.txt"
mapfile -t rust_sources < <(rg --files src extensions -g '*.rs' | LC_ALL=C sort)
"$python_bin" tests/abi/inspect_header.py rust-symbols \
  "${rust_sources[@]}" >"$temporary_dir/rust_symbols.txt"
diff -u "$temporary_dir/all_expected_symbols.txt" \
  "$temporary_dir/rust_symbols.txt"

check_stable_elf_version "$shared_library"

if "$c_compiler" "${c_flags[@]}" tests/abi/header.c \
  -Wl,--cugeo-raster-version-wrapper-required \
  -o "$temporary_dir/sentinel-bypass" \
  >"$temporary_dir/sentinel-bypass.log" 2>&1; then
  echo "real linker unexpectedly accepted the version-wrapper sentinel" >&2
  exit 1
fi
if ! grep -q 'cugeo-raster-version-wrapper-required' \
  "$temporary_dir/sentinel-bypass.log"; then
  cat "$temporary_dir/sentinel-bypass.log" >&2
  echo "real linker rejected the version-wrapper sentinel without naming it" >&2
  exit 1
fi

unexpected_target="$temporary_dir/unexpected-map-target"
if CARGO_TARGET_DIR="$unexpected_target" "$cargo_bin" rustc --locked --lib \
  -- -C link-arg=-Wl,--version-script=/dev/null \
  >"$temporary_dir/unexpected-map.log" 2>&1; then
  echo "ELF wrapper unexpectedly discarded a caller version script" >&2
  exit 1
fi
if ! grep -q 'refusing to replace unexpected version script /dev/null' \
  "$temporary_dir/unexpected-map.log"; then
  cat "$temporary_dir/unexpected-map.log" >&2
  echo "ELF wrapper rejected a caller version script without naming it" >&2
  exit 1
fi

gold_linker=$($c_compiler -print-prog-name=ld.gold)
if command -v "$gold_linker" >/dev/null 2>&1; then
  gold_target="$temporary_dir/gold-target"
  CARGO_TARGET_DIR="$gold_target" \
    RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-fuse-ld=gold" \
    "$cargo_bin" build --locked
  check_stable_elf_version "$gold_target/debug/libcugeo_raster.so"
fi

echo "ABI snapshots passed: strict C11 ABI and C++20 facade headers, signatures, enums/constants, LP64 layouts, typed C metadata runtime, CUGEO_RASTER_8.0 ELF map (default and available override linkers), experimental export inventory"
