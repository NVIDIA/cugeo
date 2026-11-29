#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build_python="${CUGEO_RASTER_BUILD_PYTHON:-python3}"
runtime_python="${CUGEO_RASTER_RUNTIME_PYTHON:-$repo_dir/.venv/bin/python}"
safe_path="${CUGEO_RASTER_L1C_SAFE_DIRECTORY:-}"
source_path="${CUGEO_RASTER_SENTINEL2_B02:-}"
if [[ -z "$source_path" && -n "$safe_path" ]]; then
  source_path=$(find "$safe_path/GRANULE" -path '*/IMG_DATA/*_B02.jp2' -print -quit)
fi

nvjpeg2k_root="${NVJPEG2K_ROOT:-}"
if [[ -z "$nvjpeg2k_root" ]]; then
  for candidate in "$repo_dir"/.venv/lib/python*/site-packages/nvidia/nvjpeg2k; do
    if [[ -f "$candidate/include/nvjpeg2k.h" ]]; then
      nvjpeg2k_root="$candidate"
      break
    fi
  done
fi
if [[ ! -f "$nvjpeg2k_root/include/nvjpeg2k.h" ||
      ! -f "$nvjpeg2k_root/lib/libnvjpeg2k.so.0" ]]; then
  echo "set NVJPEG2K_ROOT to the nvidia.nvjpeg2k package root" >&2
  exit 2
fi
nvjpeg2k_root=$(cd "$nvjpeg2k_root" && pwd)

cd "$repo_dir"
stage=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-nvjpeg2k-sdist-wheel.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/sdist" "$stage/wheel" "$stage/install" "$stage/run"

"$build_python" setup.py sdist --dist-dir "$stage/sdist" >/dev/null
sdist=$(find "$stage/sdist" -maxdepth 1 -name '*.tar.gz' -print -quit)
if [[ -z "$sdist" ]]; then
  echo "nvjpeg2k source-package build produced no archive" >&2
  exit 1
fi

CUGEO_RASTER_BUILD_NVJPEG2K=1 \
NVJPEG2K_ROOT="$nvjpeg2k_root" \
CARGO_TARGET_DIR="$stage/cargo-target" \
"$build_python" -m pip wheel "$sdist" --no-deps --no-build-isolation \
  --wheel-dir "$stage/wheel"
wheel=$(find "$stage/wheel" -maxdepth 1 -name '*.whl' -print -quit)
if [[ -z "$wheel" ]]; then
  echo "nvjpeg2k feature-wheel build from sdist produced no artifact" >&2
  exit 1
fi
"$build_python" -m pip install --no-deps --target "$stage/install" "$wheel" >/dev/null

library="$stage/install/cugeo/raster/libcugeo_raster.so"
test -f "$library"
test -f "$stage/install/cugeo/raster/libnvjpeg2k.so.0"
# grep reads saved output, never a pipe: with pipefail, its early exit makes the
# writer's SIGPIPE fail or pass the pipeline by scheduling.
dynamic=$(readelf -d "$library")
if ! grep -q 'libnvjpeg2k.so.0' <<<"$dynamic"; then
  echo "installed direct nvJPEG2000 feature wheel does not link libnvjpeg2k.so.0" >&2
  exit 1
fi
if ! grep -q '\$ORIGIN' <<<"$dynamic"; then
  echo "installed direct nvJPEG2000 feature wheel has no \$ORIGIN runpath" >&2
  exit 1
fi
if grep -Eqi 'gdal|openjp|nvimgcodec' <<<"$dynamic"; then
  echo "installed direct nvJPEG2000 feature wheel linked a forbidden fallback/comparator" >&2
  exit 1
fi

cd "$stage/run"
PYTHONPATH="$stage/install" "$runtime_python" - \
  "$repo_dir/tests/data/sentinel2_safe" "$stage/install" <<'PY'
import pathlib, sys

import cupy as cp
import numpy as np

import cugeo.raster

fixtures, install = map(pathlib.Path, sys.argv[1:])
if not pathlib.Path(cugeo.raster.__file__).resolve().is_relative_to(install.resolve()):
    sys.exit(f"imported {cugeo.raster.__file__}, not the installed wheel")
stream = cp.cuda.Stream(non_blocking=True)
with cugeo.raster.open(fixtures / "S2A_MSIL1C_SYNTHETIC.SAFE") as product:
    for name, oracle in (("B01", "band_60m"), ("B02", "band_10m"), ("B05", "band_20m")):
        with product.open_band(name) as reader:
            expected = np.fromfile(fixtures / f"{oracle}.u16", dtype="<u2")
            expected = expected.reshape(reader.height, reader.width)
            out = cp.zeros(expected.shape, dtype=cp.uint16)
            with stream:
                _, receipt = reader.read(indexes=1, out=out, stream=stream, return_receipt=True)
            if receipt.fallback or not np.array_equal(out.get(), expected):
                sys.exit(f"installed synthetic SAFE {name} read is not exact")
PY
echo "installed synthetic Sentinel-2 SAFE device reads are exact"

if [[ -n "$source_path" ]]; then
  PYTHONPATH="$stage/install" \
  "$runtime_python" "$repo_dir/tools/test-jpeg2000-installed-wheel.py" "$source_path"
fi
if [[ -n "$safe_path" ]]; then
  report="${CUGEO_RASTER_SENTINEL2_REPORT:-$stage/run/sentinel2-safe.json}"
  PYTHONPATH="$stage/install" \
  "$runtime_python" "$repo_dir/tools/qualify-sentinel2-safe.py" \
    "$safe_path" --output "$report" >/dev/null
  "$runtime_python" - "$report" "$stage/install" <<'PY'
import json, pathlib, sys
module = pathlib.Path(json.loads(pathlib.Path(sys.argv[1]).read_text())["identity"]["cugeo_raster_module"])
if not module.resolve().is_relative_to(pathlib.Path(sys.argv[2]).resolve()):
    sys.exit(f"SAFE qualification imported {module}, not the installed wheel")
PY
  echo "installed Sentinel-2 SAFE qualification passed"
fi
echo "nvjpeg2k sdist feature-wheel isolated-install runtime passed"
