#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare an external RPC/DEM scene to a pinned raw GDAL oracle window."""

from __future__ import annotations

from affine import Affine

import argparse
import hashlib
import json
import pathlib

import numpy as np

import cugeo.raster


def digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=pathlib.Path)
    parser.add_argument("dem", type=pathlib.Path)
    parser.add_argument("oracle_window", type=pathlib.Path,
                        help="raw row-major pixels in the image native dtype")
    parser.add_argument(
        "--terrain-vertical-reference", required=True, choices=("wgs84_ellipsoid",),
        help="declare the DEM heights as WGS84 ellipsoidal; no conversion is performed",
    )
    parser.add_argument("--image-sha256", required=True)
    parser.add_argument("--dem-sha256", required=True)
    parser.add_argument("--oracle-sha256", required=True)
    parser.add_argument("--shape", nargs=2, type=int, required=True,
                        metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--transform", nargs=6, type=float, required=True,
                        metavar=("C", "A", "B", "F", "D", "E"))
    parser.add_argument("--crs", type=int, required=True)
    parser.add_argument("--fill", type=float, default=65535)
    parser.add_argument("--tolerance", type=float, default=0)
    parser.add_argument("--planner-height-range", nargs=2, type=float,
                        metavar=("MIN", "MAX"),
                        help="also compare a full-image EPSG:4326 plan against GDAL RPC boundary samples")
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    for path, expected in ((args.image, args.image_sha256),
                           (args.dem, args.dem_sha256),
                           (args.oracle_window, args.oracle_sha256)):
        if not path.is_file() or digest(path) != expected.lower():
            parser.error(f"file missing or SHA-256 mismatch: {path}")
    if min(args.shape) <= 0 or args.tolerance < 0:
        parser.error("shape must be positive and tolerance nonnegative")
    with cugeo.raster.open(args.image) as source:
        info = source.metadata.images[0]
        if info.bands != 1:
            parser.error("this external oracle command expects one source band")
        dtype = np.dtype(info.dtype.value)
    expected_bytes = args.shape[0] * args.shape[1] * dtype.itemsize
    if args.oracle_window.stat().st_size != expected_bytes:
        parser.error("oracle raw byte length does not match shape and source dtype")
    oracle = np.fromfile(args.oracle_window, dtype=dtype).reshape(args.shape)
    out = np.empty(args.shape, dtype=dtype)
    result = cugeo.raster.orthorectify(
        args.image, args.dem, out=out,
        destination_transform=cugeo.raster.Affine.from_gdal(*args.transform),
        destination_crs=args.crs, resampling=cugeo.raster.enums.Resampling.nearest, output_fill=args.fill,
        terrain_vertical_reference=args.terrain_vertical_reference,
        return_status=True, return_receipt=True,
    )
    differences = np.abs(out.astype(np.float64) - oracle.astype(np.float64))
    mismatches = int(np.count_nonzero(differences > args.tolerance))
    report = {
        "image_sha256": args.image_sha256.lower(),
        "dem_sha256": args.dem_sha256.lower(),
        "terrain_vertical_reference": args.terrain_vertical_reference,
        "oracle_sha256": args.oracle_sha256.lower(),
        "shape": list(args.shape), "crs": args.crs,
        "transform": args.transform,
        "exact_pixels": int(np.count_nonzero(differences == 0)),
        "pixel_count": int(out.size), "mismatches": mismatches,
        "maximum_absolute_difference": float(np.max(differences)),
        "route": result.receipt.route,
        "fallback": result.receipt.fallback,
        "output_residency": result.receipt.output_residency,
    }
    if args.planner_height_range:
        if args.crs != 4326:
            parser.error("planner oracle currently requires EPSG:4326")
        from osgeo import gdal
        gdal.UseExceptions()
        plan = cugeo.raster.plan_rpc_grid(
            args.image, destination_crs=4326,
            resolution=(abs(args.transform[1]), abs(args.transform[5])),
            height_range=tuple(args.planner_height_range),
        )
        with cugeo.raster.open(args.image) as source:
            source_info = source.metadata.images[0]
        reference = gdal.Open(str(args.image))
        points = []
        low, high = args.planner_height_range
        for height in (low, (low + high) / 2, high):
            transformer = gdal.Transformer(
                reference, None,
                ["METHOD=RPC", f"RPC_HEIGHT={height}", "RPC_PIXEL_ERROR_THRESHOLD=0.001"],
            )
            for index in range(9):
                t = index / 8
                for sample, line in (
                    (source_info.width * t, 0),
                    (source_info.width * t, source_info.height),
                    (0, source_info.height * t),
                    (source_info.width, source_info.height * t),
                ):
                    success, coordinate = transformer.TransformPoint(0, sample, line)
                    if not success:
                        raise RuntimeError(f"GDAL inverse RPC failed at ({sample}, {line}, {height})")
                    points.append(coordinate[:2])
        west = plan.transform.c
        east = west + plan.shape[1] * plan.resolution[0]
        north = plan.transform.f
        south = north - plan.shape[0] * plan.resolution[1]
        maximum_outside = max(
            max(west - x, x - east, south - y, y - north, 0)
            for x, y in points
        )
        report["planner_oracle"] = {
            "sample_count": len(points), "height_range": args.planner_height_range,
            "proposal_shape": plan.shape,
            "proposal_bounds": [west, south, east, north],
            "maximum_reference_outside_degrees": maximum_outside,
            "within_one_tenth_pixel": maximum_outside <= 0.1 * min(plan.resolution),
        }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    grid_passed = report.get("planner_oracle", {}).get("within_one_tenth_pixel", True)
    return 0 if mismatches == 0 and not result.receipt.fallback and grid_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
