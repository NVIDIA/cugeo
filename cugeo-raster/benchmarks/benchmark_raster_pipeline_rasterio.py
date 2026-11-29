#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rasterio end-to-end comparator used by benchmark_raster_pipeline.py."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import time

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import reproject


def summary(values: list[float]) -> dict[str, object]:
    ordered = sorted(values)
    return {
        "seconds": values,
        "minimum_seconds": ordered[0],
        "median_seconds": statistics.median(ordered),
        "maximum_seconds": ordered[-1],
        "iterations": len(values),
    }


def write_output(path: pathlib.Path, pixels: np.ndarray, transform: Affine, crs: str) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=pixels.shape[2],
        height=pixels.shape[1],
        count=pixels.shape[0],
        dtype="uint16",
        transform=transform,
        crs=crs,
        nodata=65535,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        interleave="pixel",
        compress="none",
    ) as dataset:
        dataset.colorinterp = (
            (ColorInterp.gray,)
            if pixels.shape[0] == 1
            else (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        )
        dataset.write(pixels)
    with path.open("rb") as completed:
        os.fsync(completed.fileno())


def reproject_once(
    source_path: pathlib.Path,
    output: pathlib.Path,
    source: np.ndarray,
    destination: np.ndarray,
    destination_transform: Affine,
) -> None:
    with rasterio.open(source_path) as dataset:
        dataset.read(out=source)
        reproject(
            source,
            destination,
            src_transform=dataset.transform,
            src_crs=dataset.crs,
            src_nodata=dataset.nodata,
            dst_transform=destination_transform,
            dst_crs="EPSG:3857",
            dst_nodata=65535,
            resampling=Resampling.nearest,
            tolerance=0.0,
        )
    write_output(output, destination, destination_transform, "EPSG:3857")


def orthorect_once(
    image_path: pathlib.Path,
    dem_path: pathlib.Path,
    output: pathlib.Path,
    source: np.ndarray,
    destination: np.ndarray,
    destination_transform: Affine,
) -> None:
    with rasterio.open(image_path) as dataset:
        dataset.read(out=source)
        reproject(
            source,
            destination,
            rpcs=dataset.rpcs,
            src_crs=dataset.crs,
            src_nodata=dataset.nodata,
            dst_transform=destination_transform,
            dst_crs="EPSG:4326",
            dst_nodata=65535,
            resampling=Resampling.nearest,
            RPC_DEM=str(dem_path),
        )
    write_output(output, destination, destination_transform, "EPSG:4326")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reproject", "orthorect"))
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--dem", type=pathlib.Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--transform", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    arguments = parser.parse_args()
    transform = Affine.from_gdal(*(float(value) for value in arguments.transform.split(",")))
    with rasterio.open(arguments.source) as dataset:
        source = np.empty((dataset.count, dataset.height, dataset.width), dtype=np.uint16)
    destination = np.empty((source.shape[0], arguments.height, arguments.width), dtype=np.uint16)
    if arguments.mode == "orthorect" and arguments.dem is None:
        parser.error("orthorect requires --dem")

    def operation() -> None:
        if arguments.mode == "reproject":
            reproject_once(arguments.source, arguments.output, source, destination, transform)
        else:
            orthorect_once(
                arguments.source,
                arguments.dem,
                arguments.output,
                source,
                destination,
                transform,
            )

    for _ in range(arguments.warmup):
        operation()
    durations = []
    for _ in range(arguments.iterations):
        started = time.perf_counter()
        operation()
        durations.append(time.perf_counter() - started)
    report = summary(durations)
    report.update(
        timing_boundary="Rasterio source open/read, warp planning/execution, GTiff open/write/close, and file fsync; process startup and caller arrays excluded",
        rasterio_version=rasterio.__version__,
        gdal_version=rasterio.__gdal_version__,
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
