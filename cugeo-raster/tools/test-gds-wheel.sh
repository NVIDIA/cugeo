#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
wheel_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-gds-wheel.XXXXXX")
sdist_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-gds-sdist.XXXXXX")
install_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-gds-install.XXXXXX")
source_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-gds-source.XXXXXX")
target_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-gds-target.XXXXXX")
trap 'rm -rf "$wheel_dir" "$sdist_dir" "$install_dir" "$source_dir" "$target_dir"' EXIT

cd "$repo_dir"
python3 setup.py sdist --dist-dir "$sdist_dir"
sdist=$(find "$sdist_dir" -maxdepth 1 -name '*.tar.gz' -print -quit)
test -n "$sdist"
tar -xzf "$sdist" -C "$source_dir"
source_root=$(find "$source_dir" -mindepth 1 -maxdepth 1 -type d -print -quit)
test -n "$source_root"
test -f "$source_root/build_support/gds.rs"
test -f "$source_root/kernels/io/cufile.cpp"
test -f "$source_root/kernels/io/cufile_cleanup.hpp"
(
  cd "$source_dir"
  CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" CUGEO_RASTER_BUILD_GDS=1 \
    CARGO_TARGET_DIR="$target_dir" python3 -m pip wheel "$source_root" \
      --no-deps --no-build-isolation --wheel-dir "$wheel_dir"
)
wheel=$(find "$wheel_dir" -maxdepth 1 -name '*.whl' -print -quit)
test -n "$wheel"

python3 - "$wheel" <<'PY'
import pathlib
import sys
import zipfile

wheel = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(wheel) as archive:
    names = archive.namelist()
    metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
    metadata = archive.read(metadata_name).decode()
assert "cugeo/raster/libcugeo_raster.so" in names
assert not any(pathlib.PurePosixPath(name).name.startswith("libcufile.so") for name in names)
for requirement in metadata.splitlines():
    if requirement.startswith("Requires-Dist:"):
        assert "kvikio" not in requirement.lower(), requirement
PY

python3 -m pip install --no-deps --target "$install_dir" "$wheel"
(
cd "$install_dir"
PYTHONPATH="$install_dir" CUGEO_RASTER_LIBRARY="$install_dir/cugeo/raster/libcugeo_raster.so" \
  PYTHONWARNINGS=error python3 - <<'PY'
import ctypes as ct
import pathlib
import struct
import subprocess

import cugeo.raster
from cugeo.raster import _core
from cugeo.raster.io import gds

library = pathlib.Path(cugeo.raster.__file__).with_name("libcugeo_raster.so")
dynamic = subprocess.run(
    ["readelf", "-d", library], check=True, capture_output=True, text=True
).stdout
assert "libcufile.so" in dynamic
assert hasattr(_core._lib(), "cugeo_raster_dataset_read_gds_tile_v1")
assert ct.sizeof(gds._GdsReadReceiptV1) == 344
assert cugeo.raster.diagnostics.capabilities()["cuda"] is True
assert cugeo.raster.diagnostics.capabilities()["gds"] is True

def short(tag, value):
    return struct.pack("<HHIH", tag, 3, 1, value) + b"\0\0"

def long(tag, value):
    return struct.pack("<HHII", tag, 4, 1, value)

offsets = (4096, 8192, 12288, 16384)
counts = (4096,) * 4
arrays = 8 + 2 + 11 * 12 + 4
entries = [
    long(256, 128), long(257, 128), short(258, 8), short(259, 1),
    short(262, 1), short(277, 1), short(284, 1), long(322, 64),
    long(323, 64), struct.pack("<HHII", 324, 4, 4, arrays),
    struct.pack("<HHII", 325, 4, 4, arrays + 16),
]
header = (
    b"II" + struct.pack("<HIH", 42, 8, len(entries)) + b"".join(entries)
    + struct.pack("<I4I4I", 0, *offsets, *counts)
)
path = pathlib.Path("aligned-gds-wheel.tif")
path.write_bytes(header + bytes(4096 - len(header)) + bytes(4 * 4096))

class MisalignedDevice:
    __cuda_array_interface__ = {
        "version": 3,
        "shape": (64, 64),
        "typestr": "|u1",
        "data": (0x10001, False),
        "strides": None,
    }

with cugeo.raster.open(path) as dataset:
    try:
        gds.read_tile_into(dataset, MisalignedDevice(), window=cugeo.raster.windows.Window(0, 0, 64, 64))
    except cugeo.raster.CugeoRasterError as error:
        assert "4096-aligned exact packed-BIP tile" in str(error)
    else:
        raise AssertionError("installed GDS feature wheel bypassed native alignment checks")
PY
)

echo "installed GDS feature wheel passed: $(basename "$wheel")"
