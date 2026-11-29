#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark read → reproject/orthorectify → write pipelines against GDAL."""

from __future__ import annotations

from affine import Affine

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cugeo.raster  # noqa: E402
from benchmarks.benchmark_raster_write import (  # noqa: E402
    CudaArray,
    CudaRuntime,
    native_library_identity,
)


def summary(values: list[float]) -> dict[str, object]:
    return {
        "seconds": values,
        "minimum_seconds": min(values),
        "median_seconds": statistics.median(values),
        "maximum_seconds": max(values),
        "iterations": len(values),
    }


def measure(warmup: int, iterations: int, operation):
    for index in range(warmup):
        operation(-(index + 1))
    values = []
    result = None
    for index in range(iterations):
        started = time.perf_counter()
        result = operation(index)
        values.append(time.perf_counter() - started)
    return result, values


def run(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        arguments,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"{' '.join(arguments)}\n{completed.stderr}")
    return completed


def run_and_fsync(arguments: list[str], output: pathlib.Path) -> None:
    run(arguments)
    with output.open("rb") as completed:
        os.fsync(completed.fileno())


def rasterio_pipeline(
    mode: str,
    source: pathlib.Path,
    output: pathlib.Path,
    width: int,
    height: int,
    transform: list[float],
    warmup: int,
    iterations: int,
    dem: pathlib.Path | None = None,
) -> dict[str, object]:
    arguments = [
        sys.executable,
        str(ROOT / "benchmarks/benchmark_raster_pipeline_rasterio.py"),
        mode,
        str(source),
        str(output),
        "--width",
        str(width),
        "--height",
        str(height),
        "--transform",
        ",".join(str(value) for value in transform),
        "--warmup",
        str(warmup),
        "--iterations",
        str(iterations),
    ]
    if dem is not None:
        arguments.extend(("--dem", str(dem)))
    return json.loads(run(arguments).stdout)


def gdal_array(path: pathlib.Path, root: pathlib.Path) -> np.ndarray:
    info = json.loads(run(["gdalinfo", "-json", str(path)]).stdout)
    width, height = info["size"]
    bands = len(info["bands"])
    dtype = {"UInt16": np.uint16}[info["bands"][0]["type"]]
    raw = root / f"{path.stem}.bin"
    run(["gdal_translate", "-q", "-of", "ENVI", "-co", "INTERLEAVE=BIP", str(path), str(raw)])
    shape = (height, width) if bands == 1 else (height, width, bands)
    return np.fromfile(raw, dtype=dtype).reshape(shape)


def agreement(actual: np.ndarray, expected: np.ndarray, nodata: int) -> dict[str, object]:
    if actual.shape != expected.shape:
        return {"shape_agreement": False, "actual_shape": list(actual.shape), "expected_shape": list(expected.shape)}
    different = actual != expected
    pixel_different = different if actual.ndim == 2 else np.any(different, axis=2)
    comparable = (actual != nodata) & (expected != nodata)
    delta = actual.astype(np.int32) - expected.astype(np.int32)
    return {
        "shape_agreement": True,
        "exact_sample_fraction": float(1.0 - different.sum() / different.size),
        "exact_pixel_fraction": float(1.0 - pixel_different.sum() / pixel_different.size),
        "different_samples": int(different.sum()),
        "different_pixels": int(pixel_different.sum()),
        "nodata_mismatch_samples": int(((actual == nodata) != (expected == nodata)).sum()),
        "overlap_max_absolute_difference": int(np.abs(delta[comparable]).max(initial=0)),
        "overlap_root_mean_square_difference": float(
            np.sqrt(np.mean(np.square(delta[comparable], dtype=np.float64)))
        ),
    }


def exact_agreement(result: dict[str, object]) -> bool:
    return bool(result.get("shape_agreement")) and result.get("different_samples") == 0


def write_profile(
    width: int,
    height: int,
    count: int,
    transform: list[float],
    epsg: int,
) -> cugeo.raster.RasterWriteProfile:
    colors = ("gray",) if count == 1 else ("red", "green", "blue")
    return cugeo.raster.RasterWriteProfile(
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype="uint16",
        transform=cugeo.raster.Affine(
            transform[1], transform[2], transform[0], transform[4], transform[5], transform[3]
        ),
        crs=cugeo.raster.CRS.from_epsg(epsg),
        pixel_interpretation="area",
        nodata=65535,
        colorinterp=colors,
        compression="none",
        block_shape=(512, 512),
    )


def reproject_benchmark(
    source_path: pathlib.Path,
    root: pathlib.Path,
    cuda: CudaRuntime,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    vrt = root / "gdal-reproject-grid.vrt"
    run(
        [
            "gdalwarp",
            "-q",
            "-of",
            "VRT",
            "-et",
            "0",
            "-t_srs",
            "EPSG:3857",
            "-r",
            "near",
            str(source_path),
            str(vrt),
        ]
    )
    grid = json.loads(run(["gdalinfo", "-json", str(vrt)]).stdout)
    destination_width, destination_height = grid["size"]
    destination_transform = grid["geoTransform"]
    output = root / "cugeo-raster-reproject.tif"
    gdal_output = root / "gdal-reproject.tif"
    profile = write_profile(
        destination_width, destination_height, 3, destination_transform, 3857
    )
    stage_samples = {"read": [], "reproject": [], "write": []}
    source_device = None
    destination_device = None
    status = None
    scratch = None
    plan = None
    prepared = None
    reader = cugeo.raster.open(source_path)
    try:
        source_device = CudaArray(
            cuda, (reader.height, reader.width, reader.count), np.dtype("uint16")
        )
        destination_device = CudaArray(
            cuda,
            (destination_height, destination_width, 3),
            np.dtype("uint16"),
        )
        status = CudaArray(
            cuda, (destination_height * destination_width,), np.dtype("uint8")
        )
        plan = cugeo.raster.lowlevel.Reproject(
            (reader.count, reader.height, reader.width),
            (3, destination_height, destination_width),
            np.uint16,
            reader.transform,
            Affine.from_gdal(*destination_transform),
            source_crs=reader.crs,
            destination_crs=3857,
            resampling=cugeo.raster.enums.Resampling.nearest,
            source_nodata=reader.nodata,
            output_fill=65535,
        )
        prepared = plan.prepare_cuda(maximum_pixels=destination_width * destination_height)
        scratch = CudaArray(cuda, (plan.cuda_scratch_bytes(),), np.dtype("uint8"))
        last: dict[str, object] = {}

        def operation(_index: int) -> dict[str, object]:
            started = time.perf_counter()
            _, read_receipt = reader.read(
                out=source_device,
                stream=cuda,
                return_receipt=True,
            )
            after_read = time.perf_counter()
            execution = prepared.enqueue(
                source_device, destination_device, status, scratch, stream=cuda
            )
            execution.wait()
            compute_receipt = execution.compute_receipt
            execution.close()
            after_reproject = time.perf_counter()
            with cugeo.raster.open(output, "w", profile=profile) as writer:
                writer.write(destination_device, stream=cuda)
            write_receipt = writer.receipt
            finished = time.perf_counter()
            if _index >= 0:
                stage_samples["read"].append(after_read - started)
                stage_samples["reproject"].append(after_reproject - after_read)
                stage_samples["write"].append(finished - after_reproject)
            last.update(
                read_receipt=asdict(read_receipt),
                compute_receipt=asdict(compute_receipt),
                write_receipt=asdict(write_receipt),
            )
            return last

        _, values = measure(warmup, iterations, operation)
    finally:
        if prepared is not None:
            prepared.close()
        if plan is not None:
            plan.close()
        reader.close()
        for value in (scratch, status, destination_device, source_device):
            if value is not None:
                value.close()

    x_min = destination_transform[0]
    y_max = destination_transform[3]
    x_max = x_min + destination_transform[1] * destination_width
    y_min = y_max + destination_transform[5] * destination_height
    gdal_command = [
        "gdalwarp", "-q", "-overwrite", "-et", "0", "-t_srs", "EPSG:3857",
        "-te", str(x_min), str(y_min), str(x_max), str(y_max),
        "-ts", str(destination_width), str(destination_height),
        "-r", "near", "-dstnodata", "65535",
        "-co", "TILED=YES", "-co", "BLOCKXSIZE=512", "-co", "BLOCKYSIZE=512",
        "-co", "INTERLEAVE=PIXEL", "-co", "COMPRESS=NONE",
        str(source_path), str(gdal_output),
    ]
    _, gdal_values = measure(
        warmup, iterations, lambda _index: run_and_fsync(gdal_command, gdal_output)
    )
    rasterio_output = root / "rasterio-reproject.tif"
    rasterio_result = rasterio_pipeline(
        "reproject",
        source_path,
        rasterio_output,
        destination_width,
        destination_height,
        destination_transform,
        warmup,
        iterations,
    )
    actual = gdal_array(output, root)
    expected = gdal_array(gdal_output, root)
    rasterio_expected = gdal_array(rasterio_output, root)
    gdal_agreement = agreement(actual, expected, 65535)
    rasterio_agreement = agreement(actual, rasterio_expected, 65535)
    return {
        "workload": "read-reproject-write",
        "source": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "destination_shape": [3, destination_height, destination_width],
        "destination_transform": destination_transform,
        "cugeo-raster": {
            **summary(values),
            "timing_boundary": "open plans and caller allocations excluded; synchronous nvTIFF read + CUDA reproject wait + metadata-complete nvTIFF write included",
            "stages": {name: summary(samples) for name, samples in stage_samples.items()},
            "receipts": last,
        },
        "gdal": {
            **summary(gdal_values),
            "timing_boundary": "one gdalwarp process per iteration, including open, planning, read, reproject, GTiff write, close, file fsync, and process startup",
        },
        "rasterio": rasterio_result,
        "correctness_against_gdal": gdal_agreement,
        "correctness_against_rasterio": rasterio_agreement,
        "timing_valid": exact_agreement(gdal_agreement)
        and exact_agreement(rasterio_agreement),
    }


def rpc_values() -> np.ndarray:
    values = np.zeros(92, dtype=np.float64)
    values[2:4] = -0.5
    values[7:12] = 1.0
    values[14] = values[32] = values[53] = values[72] = 1.0
    return values


def orthorect_benchmark(
    size: int,
    root: pathlib.Path,
    cuda: CudaRuntime,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    rows, columns = np.indices((size, size), dtype=np.uint32)
    image = ((rows * 1009 + columns * 9176) % 65521).astype(np.uint16)
    dem = np.zeros((size, size), dtype=np.float32)
    rpc_coefficients = rpc_values()
    input_transform = cugeo.raster.Affine(1, 0, 0, 0, 1, 0)
    crs = cugeo.raster.CRS.from_epsg(4326)
    image_path = root / "orthorect-image.tif"
    dem_path = root / "orthorect-dem.tif"
    output = root / "cugeo-raster-orthorect.tif"
    gdal_output = root / "gdal-orthorect.tif"
    image_profile = cugeo.raster.RasterWriteProfile(
        driver="GTiff", width=size, height=size, count=1, dtype="uint16",
        transform=input_transform, crs=crs, pixel_interpretation="area",
        colorinterp=("gray",), rpcs=cugeo.raster.rpc.RPC._from_native(rpc_coefficients),
        compression="none", rows_per_strip=min(size, 128),
    )
    with cugeo.raster.open(image_path, "w", profile=image_profile) as writer:
        writer.write(image, indexes=1)
    dem_profile = cugeo.raster.RasterWriteProfile(
        driver="GTiff", width=size, height=size, count=1, dtype="float32",
        transform=input_transform, crs=crs, pixel_interpretation="area",
        colorinterp=("gray",), compression="none", rows_per_strip=min(size, 128),
    )
    with cugeo.raster.open(dem_path, "w", profile=dem_profile) as writer:
        writer.write(dem, indexes=1)
    rpc = cugeo.raster.lowlevel.RpcModel.from_geotiff(rpc_coefficients)
    terrain = cugeo.raster.lowlevel.Terrain.raster(
        shape=(size, size), transform=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)), crs=4326,
        dtype=np.float32, resampling=cugeo.raster.enums.Resampling.nearest, units="metre",
        vertical_reference="wgs84_ellipsoid",
    )
    plan = cugeo.raster.lowlevel.Orthorectify(
        rpc, terrain, source_shape=(size, size), destination_shape=(size, size),
        dtype=np.uint16, destination_transform=Affine.from_gdal(*(0, 1, 0, size, 0, -1)),
        destination_crs=4326, resampling=cugeo.raster.enums.Resampling.nearest, output_fill=65535,
    )
    tile = min(size, 512)
    file_plan = plan.file_plan(
        image_path, dem_path, budget_bytes=512 * 1024 * 1024,
        backend_policy={
            "dem_decoder": "native-tiff", "image_decoder": "native-tiff",
            "geometry": "cuda", "sampler": "cuda",
        },
        preferred_shape=(tile, tile), minimum_shape=(64, 64),
    )
    with plan.prepare_cuda(maximum_pixels=tile * tile) as prepared:
        scratch_bytes = prepared.scratch_layout((0, 0, tile, tile))["bytes"]
        context = prepared.context
    destination = CudaArray(cuda, (size, size), np.dtype("uint16"))
    arena = {
        "terrain": CudaArray(cuda, (tile * tile * 4,), np.dtype("uint8")),
        "scratch": CudaArray(cuda, (scratch_bytes,), np.dtype("uint8")),
        "image": CudaArray(cuda, (tile * tile * 2,), np.dtype("uint8")),
        "status": CudaArray(cuda, (tile * tile,), np.dtype("uint8")),
        "validity": CudaArray(cuda, ((tile * tile + 7) // 8,), np.dtype("uint8")),
    }
    profile = write_profile(size, size, 1, [0, 1, 0, size, 0, -1], 4326)
    stage_samples = {"read_orthorectify": [], "write": []}
    last: dict[str, object] = {}
    try:
        def operation(_index: int) -> dict[str, object]:
            started = time.perf_counter()
            execution = file_plan.execute_cuda(
                destination, stream=cuda, context=context,
                maximum_pixels=tile * tile, arena=arena,
            )
            after_orthorect = time.perf_counter()
            with cugeo.raster.open(output, "w", profile=profile) as writer:
                writer.write(destination, indexes=1, stream=cuda)
            write_receipt = writer.receipt
            finished = time.perf_counter()
            if _index >= 0:
                stage_samples["read_orthorectify"].append(after_orthorect - started)
                stage_samples["write"].append(finished - after_orthorect)
            last.update(
                orthorect_receipt=dict(execution.receipt),
                write_receipt=asdict(write_receipt),
            )
            execution.close()
            return last

        _, values = measure(warmup, iterations, operation)
    finally:
        for value in arena.values():
            value.close()
        destination.close()
        file_plan.close()
        plan.close()
        terrain.close()
        rpc.close()

    gdal_command = [
        "gdalwarp", "-q", "-overwrite", "-rpc", "-to", f"RPC_DEM={dem_path}",
        "-t_srs", "EPSG:4326", "-te", "0", "0", str(size), str(size),
        "-ts", str(size), str(size), "-r", "near", "-dstnodata", "65535",
        "-co", "TILED=YES", "-co", "BLOCKXSIZE=512", "-co", "BLOCKYSIZE=512",
        "-co", "COMPRESS=NONE", str(image_path), str(gdal_output),
    ]
    _, gdal_values = measure(
        warmup, iterations, lambda _index: run_and_fsync(gdal_command, gdal_output)
    )
    rasterio_output = root / "rasterio-orthorect.tif"
    rasterio_result = rasterio_pipeline(
        "orthorect",
        image_path,
        rasterio_output,
        size,
        size,
        [0, 1, 0, size, 0, -1],
        warmup,
        iterations,
        dem=dem_path,
    )
    actual = gdal_array(output, root)
    expected = gdal_array(gdal_output, root)
    rasterio_expected = gdal_array(rasterio_output, root)
    gdal_agreement = agreement(actual, expected, 65535)
    rasterio_agreement = agreement(actual, rasterio_expected, 65535)
    return {
        "workload": "read-orthorectify-write",
        "fixture": "generated analytic identity RPC with zero-height Float32 DEM",
        "fixture_image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "fixture_dem_sha256": hashlib.sha256(dem_path.read_bytes()).hexdigest(),
        "destination_shape": [size, size, 1],
        "cugeo-raster": {
            **summary(values),
            "timing_boundary": "open plans and caller arenas excluded; host TIFF reads + explicit H2D + CUDA RPC/DEM geometry and sampling + metadata-complete nvTIFF write included",
            "stages": {name: summary(samples) for name, samples in stage_samples.items()},
            "receipts": last,
        },
        "gdal": {
            **summary(gdal_values),
            "timing_boundary": "one gdalwarp -rpc process per iteration, including open, planning, reads, RPC/DEM warp, GTiff write, close, file fsync, and process startup",
        },
        "rasterio": rasterio_result,
        "correctness_against_gdal": gdal_agreement,
        "correctness_against_rasterio": rasterio_agreement,
        "timing_valid": exact_agreement(gdal_agreement)
        and exact_agreement(rasterio_agreement),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("--orthorect-size", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--output", type=pathlib.Path)
    arguments = parser.parse_args()
    if arguments.orthorect_size < 64 or arguments.warmup < 0 or arguments.iterations < 1:
        parser.error("orthorect-size must be >=64, warmup nonnegative, iterations positive")
    cuda = CudaRuntime()
    try:
        with tempfile.TemporaryDirectory(prefix="cugeo-raster-pipeline-benchmark-") as directory:
            root = pathlib.Path(directory)
            report = {
                "schema_version": 1,
                "identity": {
                    "revision": run(["git", "rev-parse", "HEAD"]).stdout.strip(),
                    "dirty": bool(run(["git", "status", "--porcelain"]).stdout.strip()),
                    "cargo_lock_sha256": hashlib.sha256((ROOT / "Cargo.lock").read_bytes()).hexdigest(),
                    "gpu": run([
                        "nvidia-smi",
                        "--query-gpu=name,uuid,driver_version,pstate,power.draw,power.limit,clocks.sm,clocks.mem,memory.total",
                        "--format=csv,noheader",
                    ]).stdout.strip(),
                    "cuda": run(["/usr/local/cuda/bin/nvcc", "--version"]).stdout.splitlines()[-1],
                    "gdal": run(["gdalinfo", "--version"]).stdout.strip(),
                    "rasterio": run(
                        [sys.executable, "-c", "import rasterio; print(rasterio.__version__, rasterio.__gdal_version__)"]
                    ).stdout.strip(),
                    "cugeo_raster_library": native_library_identity(),
                },
                "protocol": {
                    "warmup_iterations": arguments.warmup,
                    "measurement_iterations": arguments.iterations,
                    "cache_policy": "warm OS page cache; no privileged cache drop",
                    "power_policy": "uncontrolled; identity records observed state",
                    "statistics": "minimum, median, maximum wall time",
                },
                "pipelines": [
                    reproject_benchmark(
                        arguments.source.resolve(), root, cuda,
                        arguments.warmup, arguments.iterations,
                    ),
                    orthorect_benchmark(
                        arguments.orthorect_size, root, cuda,
                        arguments.warmup, arguments.iterations,
                    ),
                ],
            }
            encoded = json.dumps(report, indent=2, sort_keys=True)
            if arguments.output is not None:
                arguments.output.parent.mkdir(parents=True, exist_ok=True)
                arguments.output.write_text(encoded + "\n")
            print(encoded)
    finally:
        cuda.close()


if __name__ == "__main__":
    main()
