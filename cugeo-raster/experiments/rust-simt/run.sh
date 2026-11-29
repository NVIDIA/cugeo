#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cargo_oxide=${CUGEO_RASTER_CARGO_OXIDE:-cargo-oxide}
cargo_bin=${CARGO:-cargo}
mode=${1:---compile-only}

if [[ "$mode" != "--compile-only" && "$mode" != "--run" ]]; then
  echo "usage: $0 [--compile-only|--run]" >&2
  exit 2
fi
if ! command -v "$cargo_oxide" >/dev/null 2>&1; then
  echo "cargo-oxide is unavailable; set CUGEO_RASTER_CARGO_OXIDE to its executable" >&2
  exit 2
fi
if ! command -v "$cargo_bin" >/dev/null 2>&1; then
  echo "cargo is unavailable; set CARGO to its executable" >&2
  exit 2
fi

cargo_dir=$(dirname "$(command -v "$cargo_bin")")
cd "$repo_dir/experiments/rust-simt"
PATH="$cargo_dir:$PATH" "$cargo_oxide" build --arch sm_75 --no-fmad

ptx=cugeo_raster_rust_simt.ptx
test -s "$ptx"
for entry in affine_nearest_u16 affine_bilinear_u16 pack_validity; do
  if ! rg -q "\\.entry $entry\\(" "$ptx"; then
    echo "generated PTX is missing $entry" >&2
    exit 1
  fi
done
sha256sum "$ptx"

if [[ "$mode" == "--run" ]]; then
  PATH="$cargo_dir:$PATH" "$cargo_oxide" run --arch sm_75 --no-fmad
else
  echo "cugeo-raster Rust SIMT PTX compiled"
fi
