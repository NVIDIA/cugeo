#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert a pinned NAVD88/3DEP DEM with GEOID18 for offline RPC work."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import subprocess
import tempfile


def digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", type=pathlib.Path)
    parser.add_argument("geoid", type=pathlib.Path, help="NOAA GEOID18 us_noaa_g2018u0.tif")
    parser.add_argument("output", type=pathlib.Path, help="uncompressed ellipsoidal GeoTIFF")
    parser.add_argument("--dem-sha256", required=True)
    parser.add_argument("--geoid-sha256", required=True)
    parser.add_argument("--control", action="append", nargs=4, type=float,
                        metavar=("X", "Y", "HEIGHT", "TOLERANCE"), required=True,
                        help="independently determined output height at EPSG:4979 XY")
    parser.add_argument("--receipt", type=pathlib.Path)
    args = parser.parse_args()
    if len(args.control) < 3:
        parser.error("at least three independent height controls are required")
    for path, expected in ((args.dem, args.dem_sha256), (args.geoid, args.geoid_sha256)):
        if not path.is_file() or digest(path) != expected.lower():
            parser.error(f"missing file or SHA-256 mismatch: {path}")
    if args.output.exists():
        parser.error("output exists; choose a new path")
    try:
        from osgeo import gdal, osr
    except ImportError:
        parser.error("offline preprocessing requires the external GDAL Python bindings")
    gdal.UseExceptions()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        working = pathlib.Path(temporary) / "ellipsoid.tif"
        source_crs = (
            "+proj=longlat +datum=NAD83 "
            f"+geoidgrids={args.geoid.resolve()} +geoid_crs=horizontal_crs +type=crs"
        )
        command = [
            "gdalwarp", "-overwrite", "-s_srs", source_crs,
            "-t_srs", "EPSG:4979", "-r", "bilinear",
            "-srcnodata", "-999999", "-dstnodata", "-9999",
            "-co", "TILED=YES", "-co", "COMPRESS=NONE",
            str(args.dem), str(working),
        ]
        subprocess.run(command, check=True)
        dataset = gdal.Open(str(working))
        if dataset is None or dataset.RasterCount != 1:
            raise RuntimeError("converted DEM is not a single-band GeoTIFF")
        inverse = gdal.InvGeoTransform(dataset.GetGeoTransform())
        observations = []
        for x, y, expected, tolerance in args.control:
            if not all(map(math.isfinite, (x, y, expected, tolerance))) or tolerance < 0:
                raise ValueError("control coordinates, height and tolerance must be finite")
            col, row = gdal.ApplyGeoTransform(inverse, x, y)
            ix, iy = math.floor(col), math.floor(row)
            if not (0 <= ix < dataset.RasterXSize and 0 <= iy < dataset.RasterYSize):
                raise ValueError(f"control ({x}, {y}) is outside the converted DEM")
            actual = float(dataset.GetRasterBand(1).ReadAsArray(ix, iy, 1, 1)[0, 0])
            if actual == -9999 or not math.isfinite(actual) or abs(actual - expected) > tolerance:
                raise ValueError(f"control ({x}, {y}) differs: actual={actual}, expected={expected}, tolerance={tolerance}")
            observations.append({"x": x, "y": y, "expected": expected,
                                 "actual": actual, "tolerance": tolerance})
        dataset = None
        output_hash = digest(working)
        os.replace(working, args.output)
    receipt = {
        "input_dem": {"path": str(args.dem.resolve()), "sha256": args.dem_sha256.lower()},
        "geoid": {"model": "NOAA GEOID18 CONUS", "path": str(args.geoid.resolve()),
                   "sha256": args.geoid_sha256.lower()},
        "output": {"path": str(args.output.resolve()), "sha256": output_hash,
                   "vertical_reference": "WGS84 ellipsoid metres", "compression": "none"},
        "gdal": gdal.VersionInfo("--version"),
        "proj": ".".join(str(part) for part in
                          (osr.GetPROJVersionMajor(), osr.GetPROJVersionMinor(),
                           osr.GetPROJVersionMicro())),
        "controls": observations,
        "assumption": "3DEP NAD83 realization is treated as NAD83(2011) for GEOID18",
    }
    rendered = json.dumps(receipt, indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
