# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture GeoTIFF casts by writing and reopening with pinned Rasterio.

From cugeo-raster, run the following command. Append --check to verify the fixture.

uv run --python 3.12 --no-sync --with rasterio==1.4.4 --with numpy==1.26.4 \
    python scripts/generate_geotiff_write_cast.py
"""

import argparse
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


FIXTURE = Path(__file__).resolve().parents[1] / "tests/data/geotiff_write_cast.json"


def capture(root):
    versions = (rasterio.__version__, rasterio.__gdal_version__, np.__version__)
    if versions != ("1.4.4", "3.10.3", "1.26.4") or platform.machine() != "x86_64":
        raise SystemExit(f"expected Rasterio 1.4.4/GDAL 3.10.3/NumPy 1.26.4 on x86_64, got {versions} on {platform.machine()}")
    floats = [
        -np.inf, -1e38, -2147483649.0, -2147483648.5, -2147483648.0,
        -32769.9, -32768.0, -257.0, -2.9, -1.5, -0.5, -0.0,
        0.0, 0.5, 1.5, 2.9, 255.9, 256.0, 65535.0, 65536.0,
        2147483647.9, 2147483648.0, 1e38, np.inf, np.nan,
    ]
    inputs = {
        "uint8": [0, 1, 127, 128, 255],
        "uint16": [0, 1, 255, 256, 32767, 32768, 65535],
        "int16": [-32768, -257, -1, 0, 255, 256, 32767],
        "int32": [-2147483648, -65537, -32769, -257, -1, 0, 255, 256,
                  32768, 65536, 16777217, 2147483647],
        "float32": floats,
        "float64": floats + [-1e40, -1e-45, 1e-45, 1 + 2**-24, 1 + 3 * 2**-24,
                             float(np.finfo(np.float32).max) + 2**102, 1e40],
    }
    result = {"oracle": {
        "rasterio": versions[0], "gdal": versions[1], "numpy": versions[2],
        "architecture": platform.machine(),
    }, "cases": {}}
    path = root / "cast.tif"
    for src_dtype, values in inputs.items():
        array = np.array([values], dtype=src_dtype)
        outputs = {}
        for dst_dtype in inputs:
            with rasterio.open(
                path, "w", driver="GTiff", width=array.shape[1],
                height=1, count=1, dtype=dst_dtype, transform=from_origin(10, 10, 1, 1),
            ) as writer, np.errstate(over="ignore", invalid="ignore"):
                writer.write(array, 1)
            with rasterio.open(path) as reader:
                actual = reader.read(1)
                if actual.shape != array.shape or actual.dtype != np.dtype(dst_dtype):
                    raise AssertionError((src_dtype, dst_dtype, actual.shape, actual.dtype))
                outputs[dst_dtype] = actual.tobytes().hex()
        result["cases"][src_dtype] = {"input": array.tobytes().hex(), "outputs": outputs}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        generated = json.dumps(capture(Path(directory)), indent=2) + "\n"
    if args.check:
        if FIXTURE.read_text() != generated:
            raise SystemExit("GeoTIFF write cast fixture differs from Rasterio")
    else:
        FIXTURE.write_text(generated)
    print("GeoTIFF casts: Rasterio 1.4.4, GDAL 3.10.3, NumPy 1.26.4 (x86_64)")
