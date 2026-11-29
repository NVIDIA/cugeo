#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Test runner: prepare raster host dependencies and execute its architecture lane.
# Usage: tools/test-merge-host.sh <build-dir> <log-dir>
set -euo pipefail

raster=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
checkout=$(cd "$raster/.." && pwd)
[ "$#" -eq 2 ] || { echo "usage: $0 <build-dir> <log-dir>" >&2; exit 2; }
build=$(realpath -m -- "$1")
logs=$(realpath -m -- "$2")
target=$build/raster-host
evidence=$logs/raster-host-evidence
library=$target/proj/release/libcugeo_proj.so
fixture=$raster/tests/data/sentinel2_bgr_10m_1001x1001.tif

history=$(git -C "$checkout" rev-parse --is-shallow-repository) || exit 1
if [ "$history" != false ] || ! git -C "$checkout" rev-parse --verify HEAD >/dev/null; then
  echo "raster host requires a full Git history" >&2
  exit 1
fi

python=$(command -v "${PYTHON:-python3}") || exit 1
python=$(realpath -sm -- "$python")
rm -rf -- "$target"
mkdir -p "$target" "$evidence"
(
  cd "$checkout/cugeo-proj"
  CARGO_TARGET_DIR="$target/proj" cargo build --release --locked
)
if [ ! -s "$library" ]; then
  echo "raster host cugeo-proj library missing: $library" >&2
  exit 1
fi
if ! CUGEO_PROJ_LIBRARY="$library" PYTHONDONTWRITEBYTECODE=1 "$python" "$raster/tools/prepare-host-python.py" "$target/python" "$evidence"; then
  echo "raster host requires base NumPy, jsonschema, packaging and generator-pinned GDAL; private Python provisioning failed" >&2
  exit 1
fi
python=$target/python/bin/python

"$raster/scripts/fetch_test_fixture.sh"
if [ ! -s "$fixture" ]; then
  echo "raster host fixture missing: $fixture" >&2
  exit 1
fi

cd "$raster"
CARGO_TARGET_DIR="$target/raster/host" CUGEO_PROJ_LIBRARY="$library" cargo build --locked
CUGEO_RASTER_PREBUILT_LIBRARY="$target/raster/host/debug/libcugeo_raster.so" \
  CUGEO_PROJ_LIBRARY="$library" \
  uv pip install --python "$python" --no-deps --no-build-isolation --editable "$raster"

PATH="$target/python/bin:$PATH" PYTHONPATH= PYTHONDONTWRITEBYTECODE=1 \
  PYTHON="$python" CUGEO_PROJ_LIBRARY="$library" \
  CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT="$evidence" \
  CUGEO_RASTER_ARCHITECTURE_TARGET_ROOT="$target/raster" \
  tools/test-architecture.sh host
