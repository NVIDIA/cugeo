#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orthorectify an RPC image over a NAVD88 DEM with a direct GEOID18 conversion.

The DEM keeps its orthometric heights. ``cugeo.raster.orthorectify`` samples the
DEM, sends each ground point's X/Y/height through cugeo-proj together
(``EPSG:6318+5703`` -> WGS84(G2139): GEOID18 grid shift, then the
time-dependent NAD83(2011) -> ITRF2014 Helmert), and evaluates the RPC with
the returned coordinates. Pixels outside the geoid grid get a
coordinate-failure status; no uncorrected height is used.

Inputs are uncompressed TIFFs (``gdal_translate -co COMPRESS=NONE`` converts a
3DEP tile). ``--grid-directory`` must contain ``us_noaa_g2018u0.tif`` from
PROJ-data; it is the only directory searched and nothing is downloaded. The
output grid uses the DEM's horizontal CRS, so the DEM lookup needs no datum
shift. ``--cuda`` uses UInt16 single-band imagery, decodes TIFF windows on the
host, and stages them to caller-owned CuPy memory on an explicit stream.
Pixel status is a NumPy array in both modes.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
from typing import Any

import numpy as np

import cugeo.raster


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=pathlib.Path, help="Uncompressed RPC00B TIFF")
    parser.add_argument("dem", type=pathlib.Path, help="Uncompressed NAVD88 DEM TIFF")
    parser.add_argument("--grid-directory", type=pathlib.Path, required=True)
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        required=True,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="Output extent in degrees of the DEM's horizontal CRS",
    )
    parser.add_argument("--resolution", type=float, default=1e-5, help="Degrees per pixel")
    parser.add_argument(
        "--terrain-crs",
        default="EPSG:6318+5703",
        help="DEM compound CRS; its horizontal part replaces the DEM file's tag",
    )
    epoch = parser.add_mutually_exclusive_group(required=True)
    epoch.add_argument("--epoch", type=float, help="Coordinate epoch as a decimal year")
    epoch.add_argument(
        "--acquired",
        type=datetime.datetime.fromisoformat,
        help="Acquisition time (ISO 8601, UTC if no offset), used as the epoch",
    )
    parser.add_argument("--cuda", action="store_true", help="Write to CuPy memory")
    return parser.parse_args()


def decimal_year(moment: datetime.datetime) -> float:
    """Elapsed fraction of the UTC calendar year."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    moment = moment.astimezone(datetime.timezone.utc)
    start = datetime.datetime(moment.year, 1, 1, tzinfo=datetime.timezone.utc)
    end = datetime.datetime(moment.year + 1, 1, 1, tzinfo=datetime.timezone.utc)
    return moment.year + (moment - start) / (end - start)


def consume(image: Any, status: Any, transform: cugeo.raster.Affine, crs: str) -> None:
    """Consume NumPy/CuPy imagery and NumPy status; status 0 marks valid pixels."""
    del image, status, transform, crs


def main() -> None:
    args = arguments()
    west, south, east, north = args.bounds
    if (
        not all(math.isfinite(value) for value in (*args.bounds, args.resolution))
        or not (west < east and south < north)
        or args.resolution <= 0
    ):
        raise SystemExit("bounds must be WEST SOUTH EAST NORTH with a positive resolution")
    epoch = args.epoch if args.epoch is not None else decimal_year(args.acquired)
    horizontal_crs = args.terrain_crs.split("+", 1)[0]
    shape = (round((north - south) / args.resolution), round((east - west) / args.resolution))
    if min(shape) <= 0:
        raise SystemExit("bounds and resolution must produce at least one output pixel")
    transform = cugeo.raster.Affine(args.resolution, 0, west, 0, -args.resolution, north)

    options = dict(
        destination_transform=transform,
        destination_crs=horizontal_crs,
        terrain_vertical_reference=args.terrain_crs,
        terrain_grid_directory=args.grid_directory,
        terrain_coordinate_epoch=epoch,
        return_status=True,
        return_receipt=True,
    )
    with cugeo.raster.open(args.image) as source:
        dtype = source.dtypes[0]
        output_shape = shape if source.count == 1 else (source.count, *shape)
        if args.cuda:
            if source.count != 1 or dtype != "uint16":
                raise SystemExit("--cuda requires UInt16 single-band RPC imagery")
            import cupy as cp

            stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                out = cp.empty(output_shape, dtype=dtype)
                result = cugeo.raster.orthorectify(source, args.dem, out=out, stream=stream, **options)
        else:
            out = np.empty(output_shape, dtype=dtype)
            result = cugeo.raster.orthorectify(source, args.dem, out=out, **options)
    status = np.asarray(result.status)
    consume(out, status, transform, horizontal_crs)

    receipt = result.receipt
    vertical = receipt.native_details["vertical_datum"]
    selected = vertical["operation"]["resolution"]["selected"]
    print(
        json.dumps(
            {
                "shape": list(out.shape),
                "crs": horizontal_crs,
                "transform": transform.to_gdal(),
                "valid_pixels": int((status == 0).sum()),
                "status_counts": {
                    str(code): int(count)
                    for code, count in enumerate(np.bincount(status.ravel()))
                    if count
                },
                "vertical_datum": {
                    "source_crs": vertical["source_crs"],
                    "target_crs": vertical["target_crs"],
                    "epoch": vertical["epoch"],
                    "operation": selected.get("name"),
                    "stated_accuracy_metres": selected.get("accuracy_metres"),
                },
                "route": receipt.route,
                "fallback": receipt.fallback,
                "host_to_device_bytes": receipt.host_to_device_bytes,
                "device_to_host_bytes": receipt.device_to_host_bytes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
