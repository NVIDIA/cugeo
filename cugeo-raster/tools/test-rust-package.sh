#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
package_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-rust-package.XXXXXX")
trap 'rm -rf "$package_dir"' EXIT

cd "$repo_dir"
"$cargo_bin" package --locked --allow-dirty --no-verify \
  --target-dir "$package_dir/target"
archive=$(find "$package_dir/target/package" -maxdepth 1 \
  -name 'cugeo-raster-*.crate' -print -quit)
if [[ -z "$archive" ]]; then
  echo "Cargo package produced no cugeo-raster source artifact" >&2
  exit 1
fi

mkdir -p "$package_dir/unpacked"
tar -xzf "$archive" -C "$package_dir/unpacked"
source_dir=$(find "$package_dir/unpacked" -mindepth 1 -maxdepth 1 \
  -type d -name 'cugeo-raster-*' -print -quit)
if [[ -z "$source_dir" ]]; then
  echo "Cargo package did not contain a cugeo-raster source directory" >&2
  exit 1
fi
if [[ ! -f "$source_dir/examples/native.rs" ]]; then
  echo "Cargo package omitted the Rust golden example" >&2
  exit 1
fi

"$cargo_bin" run --locked --manifest-path "$source_dir/Cargo.toml" \
  --target-dir "$package_dir/installed-target" --example native -- \
  "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif"
