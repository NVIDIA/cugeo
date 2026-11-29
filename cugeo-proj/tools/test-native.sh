#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${CARGO_TARGET_DIR:-$repo_dir/target}/debug"
rustc_bin="${RUSTC:-$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin/rustc}"
cargo_bin="${CARGO:-$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin/cargo}"
cxx_bin="${CXX-c++}"
read -r -a cxx_flags <<< "${CXXFLAGS:-}"
if ! command -v "$cxx_bin" >/dev/null 2>&1; then
  echo "C++ compiler unavailable: $cxx_bin" >&2
  exit 1
fi
scratch_dir="$(mktemp -d "${TMPDIR:-/tmp}/cugeo-proj-native.XXXXXX")"
trap 'rm -rf "${scratch_dir}"' EXIT

RUSTC="$rustc_bin" "$cargo_bin" build --locked
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" "$repo_dir/examples/native.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj -o "$scratch_dir/native-c"
"$cxx_bin" "${cxx_flags[@]}" -std=c++17 -Wall -Wextra -Werror -I"$repo_dir/include" "$repo_dir/examples/header_cpp.cpp" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj -o "$scratch_dir/header-cpp"
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" "$repo_dir/tests/native_geocentric.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj -lm \
  -o "$scratch_dir/native-geocentric-c"
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" "$repo_dir/tests/error_abi.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj \
  -o "$scratch_dir/error-abi-c"
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" \
  "$repo_dir/tests/cpp/helmert_abi.c" -L"$build_dir" \
  -Wl,-rpath,"$build_dir" -lcugeo_proj -o "$scratch_dir/helmert-abi-c"
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" "$repo_dir/tests/native_resolution.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj -lm \
  -o "$scratch_dir/native-resolution-c"
proj_libdir="$(pkg-config --variable=libdir proj)"
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" \
  $(pkg-config --cflags proj) "$repo_dir/tests/native_local_frame.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj \
  -L"$proj_libdir" -Wl,-rpath,"$proj_libdir" -lproj -lm \
  -o "$scratch_dir/native-local-frame-c"
"$scratch_dir/native-local-frame-c"
# The runtime PROJ is this test's oracle for invalid CRS definitions.
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" \
  $(pkg-config --cflags proj) "$repo_dir/tests/native_crs.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj \
  -L"$proj_libdir" -Wl,-rpath,"$proj_libdir" -lproj \
  -o "$scratch_dir/native-crs-c"
"$scratch_dir/native-crs-c"
cc -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -I"$repo_dir/include" \
  $(pkg-config --cflags proj) "$repo_dir/tests/native_error_classes.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj \
  -L"$proj_libdir" -Wl,-rpath,"$proj_libdir" -lproj -lm \
  -o "$scratch_dir/native-error-classes-c"
cc -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror -I"$repo_dir/include" \
  $(pkg-config --cflags proj) "$repo_dir/tests/native_convergence.c" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lcugeo_proj \
  -L"$proj_libdir" -Wl,-rpath,"$proj_libdir" -lproj -lm \
  -o "$scratch_dir/native-convergence-c"
"$scratch_dir/native-convergence-c"
"$scratch_dir/native-c"
"$scratch_dir/header-cpp"
"$scratch_dir/native-geocentric-c"
"$scratch_dir/error-abi-c"
"$scratch_dir/helmert-abi-c"
"$scratch_dir/native-resolution-c"
cc -std=c11 -Wall -Wextra -Werror -I"$repo_dir/include" \
  "$repo_dir/tests/native_rectangle.c" -L"$build_dir" \
  -Wl,-rpath,"$build_dir" -lcugeo_proj -o "$scratch_dir/native-rectangle-c"
env -u LD_LIBRARY_PATH "$scratch_dir/native-rectangle-c"
TMPDIR="$scratch_dir" "$scratch_dir/native-error-classes-c"
mkdir "$scratch_dir/empty-proj-data"
PROJ_DATA="$scratch_dir/empty-proj-data" TMPDIR="$scratch_dir" \
  "$scratch_dir/native-error-classes-c" --without-proj-database
PROJ_DATA="$scratch_dir/empty-proj-data" \
  "$scratch_dir/native-crs-c" --without-proj-database
"$repo_dir/tools/test-cpp.sh"
