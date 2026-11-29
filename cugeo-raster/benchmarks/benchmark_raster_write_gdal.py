#!/usr/bin/env /usr/bin/python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GDAL host-write comparator used by benchmark_raster_write.py."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import time

import numpy as np
from osgeo import gdal, osr


def summary(values: list[float]) -> dict[str, object]:
    ordered = sorted(values)
    return {
        "seconds": values,
        "minimum_seconds": ordered[0],
        "median_seconds": statistics.median(ordered),
        "maximum_seconds": ordered[-1],
        "iterations": len(values),
    }


def memory_source(source: np.ndarray):
    height, width, bands = source.shape
    dataset = gdal.GetDriverByName("MEM").Create("", width, height, bands, gdal.GDT_UInt16)
    if dataset is None:
        raise RuntimeError("GDAL MEM Create failed")
    dataset.SetGeoTransform((590590.0, 10.0, 0.0, 5790520.0, 0.0, -10.0))
    spatial_reference = osr.SpatialReference()
    if spatial_reference.ImportFromEPSG(32631) != 0:
        raise RuntimeError("GDAL could not construct EPSG:32631")
    dataset.SetProjection(spatial_reference.ExportToWkt())
    dataset.SetMetadataItem("AREA_OR_POINT", "Area")
    colors = (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)
    for index in range(bands):
        band = dataset.GetRasterBand(index + 1)
        band.SetColorInterpretation(colors[index])
        band.SetNoDataValue(65535)
        band.SetScale(0.25 + index)
        band.SetOffset(-2.5 + index)
    status = dataset.WriteRaster(
        0,
        0,
        width,
        height,
        source,
        buf_xsize=width,
        buf_ysize=height,
        buf_type=gdal.GDT_UInt16,
        band_list=[1, 2, 3],
        buf_pixel_space=source.strides[1],
        buf_line_space=source.strides[0],
        buf_band_space=source.strides[2],
    )
    if status != gdal.CE_None:
        raise RuntimeError(f"GDAL MEM WriteRaster returned {status}")
    return dataset


def write_once(
    path: pathlib.Path,
    source_dataset,
    driver_name: str,
    compression: str,
    block_size: int,
) -> None:
    if driver_name == "GTiff":
        options = [
            "TILED=YES",
            f"BLOCKXSIZE={block_size}",
            f"BLOCKYSIZE={block_size}",
            "INTERLEAVE=PIXEL",
            f"COMPRESS={compression.upper()}",
            "BIGTIFF=IF_SAFER",
        ]
        if compression.upper() == "LZW":
            options.append("PREDICTOR=2")
    elif driver_name == "JP2OpenJPEG":
        options = ["REVERSIBLE=YES", "QUALITY=100"]
    elif driver_name == "COG":
        options = [
            "BLOCKSIZE=512",
            f"COMPRESS={compression.upper()}",
            "OVERVIEWS=AUTO",
            "RESAMPLING=NEAREST",
            "BIGTIFF=IF_SAFER",
        ]
    else:
        raise ValueError(driver_name)
    driver = gdal.GetDriverByName(driver_name)
    if driver is None:
        raise RuntimeError(f"GDAL driver {driver_name} is unavailable")
    dataset = driver.CreateCopy(str(path), source_dataset, strict=1, options=options)
    if dataset is None:
        raise RuntimeError(f"GDAL {driver_name} CreateCopy failed")
    dataset.FlushCache()
    dataset = None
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
    source = np.memmap(
        arguments.source,
        dtype=np.uint16,
        mode="r",
        shape=(height, width, bands),
    )
    source_dataset = memory_source(source)
    for _ in range(arguments.warmup):
        write_once(
            arguments.output,
            source_dataset,
            arguments.driver,
            arguments.compression,
            arguments.block_size,
        )
    durations = []
    for _ in range(arguments.iterations):
        started = time.perf_counter()
        write_once(
            arguments.output,
            source_dataset,
            arguments.driver,
            arguments.compression,
            arguments.block_size,
        )
        durations.append(time.perf_counter() - started)
    report = summary(durations)
    report.update(
        {
            "driver": arguments.driver,
            "compression": arguments.compression,
            "logical_bytes": source.nbytes,
            "file_bytes": arguments.output.stat().st_size,
            "timing_boundary": "GDAL CreateCopy from preloaded MEM dataset through FlushCache, close, and file fsync",
            "source_residency": "host",
        }
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
