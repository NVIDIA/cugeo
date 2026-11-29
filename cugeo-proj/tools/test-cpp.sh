#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${CARGO_TARGET_DIR:-$repo_dir/target}/debug"
rustc_bin="${RUSTC:-$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin/rustc}"
cargo_bin="${CARGO:-$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin/cargo}"
cxx_bin="${CXX-c++}"
clangxx_bin="${CLANGXX-clang++}"
read -r -a cxx_flags <<< "${CXXFLAGS:-}"
read -r -a clangxx_flags <<< "${CLANGXXFLAGS:-}"
if ! command -v "$cxx_bin" >/dev/null 2>&1; then
  echo "C++ compiler unavailable: $cxx_bin" >&2
  exit 1
fi
if [[ ${CLANGXX+x} ]] && ! command -v "$clangxx_bin" >/dev/null 2>&1; then
  echo "C++ compiler unavailable: $clangxx_bin" >&2
  exit 1
fi
test_root="$(mktemp -d "${TMPDIR:-/tmp}/cugeo-proj-cpp-test.XXXXXX")"
trap 'rm -rf "${test_root}"' EXIT

RUSTC="$rustc_bin" "$cargo_bin" build --locked

for compiler_role in primary clang; do
  compiler="$cxx_bin"
  compiler_flags=("${cxx_flags[@]}")
  if [[ $compiler_role == clang ]]; then
    compiler="$clangxx_bin"
    compiler_flags=("${clangxx_flags[@]}")
  fi
  if ! command -v "$compiler" >/dev/null 2>&1; then
    echo "C++ compiler unavailable: $compiler (UNTESTED)"
    continue
  fi
  while IFS= read -r header; do
    "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
      -I"$repo_dir/include" -include "$header" -x c++ /dev/null -fsyntax-only
  done < <(find "$repo_dir/include/cugeo/proj" -type f -name '*.hpp' | sort)
  "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
    -I"$repo_dir/include" "$repo_dir/tests/cpp/header_compile.cpp" -fsyntax-only
  "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
    -I"$repo_dir/include" "$repo_dir/tests/cpp/host_wrapper.cpp" \
    -L"$build_dir" -Wl,-rpath,"$build_dir" \
    -lcugeo_proj -o "$test_root/host-$compiler_role"
  "$test_root/host-$compiler_role"
  "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
    -I"$repo_dir/include" "$repo_dir/tests/cpp/geocentric_wrapper.cpp" \
    -L"$build_dir" -Wl,-rpath,"$build_dir" \
    -lcugeo_proj -o "$test_root/geocentric-$compiler_role"
  "$test_root/geocentric-$compiler_role"
  "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
    -I"$repo_dir/include" "$repo_dir/tests/cpp/enqueue_allocation.cpp" \
    -o "$test_root/enqueue-allocation-$compiler_role"
  "$test_root/enqueue-allocation-$compiler_role"
  "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
    -I"$repo_dir/include" "$repo_dir/tests/cpp/arrow_ownership.cpp" \
    -o "$test_root/arrow-ownership-$compiler_role"
  "$test_root/arrow-ownership-$compiler_role"
  "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
    -I"$repo_dir" "$repo_dir/tests/cpp/execution_release.cpp" \
    -o "$test_root/execution-release-$compiler_role"
  "$test_root/execution-release-$compiler_role"
  "$compiler" "${compiler_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
    -I"$repo_dir/include" "$repo_dir/tests/cpp/helmert_ownership.cpp" \
    -o "$test_root/helmert-ownership-$compiler_role"
  "$test_root/helmert-ownership-$compiler_role"
done

"$cxx_bin" "${cxx_flags[@]}" -std=c++20 -Wall -Wextra -Werror -pedantic \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -I"$repo_dir/include" "$repo_dir/tests/cpp/host_wrapper.cpp" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" \
  -lcugeo_proj -o "$test_root/host-sanitized"
# LeakSanitizer cannot attach under the managed ptrace sandbox. AddressSanitizer
# and UndefinedBehaviorSanitizer still exercise the wrapper in this lane.
ASAN_OPTIONS=detect_leaks=0 "$test_root/host-sanitized"

cmake -S "$repo_dir" -B "$test_root/package-build" \
  -DCUGEO_PROJ_LIBRARY_FILE="$build_dir/libcugeo_proj.so" \
  -DCMAKE_INSTALL_PREFIX="$test_root/prefix"
cmake --build "$test_root/package-build"
cmake --install "$test_root/package-build"
mv "$test_root/prefix" "$test_root/relocated-prefix"
if rg -F "$repo_dir" "$test_root/relocated-prefix/lib/cmake/cugeo_proj"; then
  echo "installed cugeo_proj CMake metadata contains a source-tree path" >&2
  exit 1
fi
for installed_header in \
  cugeo/proj/proj.h cugeo/proj/arrow.h cugeo/proj/frame.h cugeo/proj/geocentric.h \
  cugeo/proj/helmert.h cugeo/proj/resolution.h cugeo/proj/proj.hpp cugeo/proj/arrow.hpp \
  cugeo/proj/frame.hpp cugeo/proj/geocentric.hpp cugeo/proj/helmert.hpp \
  cugeo/proj/local_frame.h cugeo/proj/local_frame.hpp; do
  test -f "$test_root/relocated-prefix/include/$installed_header"
done
cmake -S "$repo_dir/tests/cpp/install_consumer" \
  -B "$test_root/consumer-build" \
  -DCMAKE_PREFIX_PATH="$test_root/relocated-prefix" \
  -DCMAKE_CXX_COMPILER="$cxx_bin" \
  -DCMAKE_CXX_FLAGS="${CXXFLAGS:-}"
cmake --build "$test_root/consumer-build"
LD_LIBRARY_PATH="$test_root/relocated-prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$test_root/consumer-build/cugeo-proj-cpp-install-consumer"
