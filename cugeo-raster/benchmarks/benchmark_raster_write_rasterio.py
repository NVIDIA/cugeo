#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rasterio host-write comparator used by benchmark_raster_write.py."""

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
from rasterio.enums import ColorInterp


def summary(values: list[float]) -> dict[str, object]:
    ordered = sorted(values)
    return {
        "seconds": values,
        "minimum_seconds": ordered[0],
        "median_seconds": statistics.median(ordered),
        "maximum_seconds": ordered[-1],
        "iterations": len(values),
    }


def write_once(
    path: pathlib.Path,
    source: np.ndarray,
    driver: str,
    compression: str,
    block_size: int,
) -> None:
    height, width = source.shape[1:]
    options: dict[str, object] = {
        "driver": driver,
        "width": width,
        "height": height,
        "count": source.shape[0],
        "dtype": "uint16",
        "transform": Affine(10, 0, 590590, 0, -10, 5790520),
        "crs": "EPSG:32631",
        "nodata": 65535,
    }
    if driver == "GTiff":
        options.update(
            tiled=True,
            blockxsize=block_size,
            blockysize=block_size,
            interleave="pixel",
            compress=compression,
            bigtiff="if_safer",
        )
        if compression == "lzw":
            options["predictor"] = 2
    elif driver == "JP2OpenJPEG":
        options.update(reversible=True, quality=100)
    elif driver == "COG":
        options.update(
            blocksize=512,
            compress=compression,
            overviews="auto",
            resampling="nearest",
            bigtiff="if_safer",
        )
    else:
        raise ValueError(driver)

    with rasterio.open(path, "w", **options) as dataset:
        dataset.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        dataset.scales = (0.25, 1.25, 2.25)
        dataset.offsets = (-2.5, -1.5, -0.5)
        dataset.write(source)
    with path.open("rb") as completed:
        os.fsync(completed.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--driver", required=True, choices=("GTiff", "JP2OpenJPEG", "COG"))
    parser.add_argument("--compression", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=512)
    arguments = parser.parse_args()
    height, width, bands = (int(value) for value in arguments.shape.split("x"))
    bip = np.memmap(arguments.source, dtype=np.uint16, mode="r", shape=(height, width, bands))
    source = np.ascontiguousarray(np.moveaxis(bip, 2, 0))
    for _ in range(arguments.warmup):
        write_once(
            arguments.output,
            source,
            arguments.driver,
            arguments.compression,
            arguments.block_size,
        )
    durations = []
    for _ in range(arguments.iterations):
        started = time.perf_counter()
        write_once(
            arguments.output,
            source,
            arguments.driver,
            arguments.compression,
            arguments.block_size,
        )
        durations.append(time.perf_counter() - started)
    report = summary(durations)
    report.update(
        driver=arguments.driver,
        compression=arguments.compression,
        logical_bytes=source.nbytes,
        file_bytes=arguments.output.stat().st_size,
        timing_boundary="Rasterio open/write/close from preloaded band-first NumPy plus file fsync",
        source_residency="host",
        rasterio_version=rasterio.__version__,
        gdal_version=rasterio.__gdal_version__,
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
