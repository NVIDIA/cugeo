#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark metadata-complete cugeo-raster writes against GDAL host writes."""

from __future__ import annotations

import argparse
import ctypes as ct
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
from typing import Callable

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cugeo.raster  # noqa: E402


WRITE_TIMING_FIELDS = (
    "codec_setup_ns",
    "codec_encode_ns",
    "codec_finalize_ns",
    "encoded_write_ns",
    "codec_cleanup_ns",
    "staging_parse_ns",
    "container_assembly_ns",
    "file_sync_ns",
    "verification_ns",
    "publication_ns",
)


def native_library_identity() -> dict[str, str | None]:
    configured = os.environ.get("CUGEO_RASTER_LIBRARY")
    if configured is None:
        return {"path": None, "sha256": None}
    path = pathlib.Path(configured).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class CudaRuntime:
    def __init__(self) -> None:
        self.lib = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDART", "libcudart.so"))
        for function, arguments in (
            ("cudaSetDevice", [ct.c_int]),
            ("cudaStreamCreateWithFlags", [ct.POINTER(ct.c_void_p), ct.c_uint]),
            ("cudaStreamDestroy", [ct.c_void_p]),
            ("cudaMalloc", [ct.POINTER(ct.c_void_p), ct.c_size_t]),
            ("cudaFree", [ct.c_void_p]),
            ("cudaMemcpy", [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]),
        ):
            value = getattr(self.lib, function)
            value.argtypes = arguments
            value.restype = ct.c_int
        self.check(self.lib.cudaSetDevice(0), "cudaSetDevice")
        stream = ct.c_void_p()
        self.check(
            self.lib.cudaStreamCreateWithFlags(ct.byref(stream), 1),
            "cudaStreamCreateWithFlags",
        )
        self.ptr = int(stream.value)

    @staticmethod
    def check(code: int, operation: str) -> None:
        if code:
            raise RuntimeError(f"{operation} failed with CUDA Runtime status {code}")

    def close(self) -> None:
        if self.ptr:
            self.check(self.lib.cudaStreamDestroy(ct.c_void_p(self.ptr)), "cudaStreamDestroy")
            self.ptr = 0


class CudaArray:
    def __init__(self, runtime: CudaRuntime, shape: tuple[int, ...], dtype: np.dtype) -> None:
        self.runtime = runtime
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(shape)) * self.dtype.itemsize
        pointer = ct.c_void_p()
        runtime.check(runtime.lib.cudaMalloc(ct.byref(pointer), self.nbytes), "cudaMalloc")
        self.ptr = int(pointer.value)

    @classmethod
    def from_host(cls, runtime: CudaRuntime, source: np.ndarray) -> "CudaArray":
        source = np.ascontiguousarray(source)
        value = cls(runtime, source.shape, source.dtype)
        runtime.check(
            runtime.lib.cudaMemcpy(
                ct.c_void_p(value.ptr),
                ct.c_void_p(int(source.ctypes.data)),
                source.nbytes,
                1,
            ),
            "cudaMemcpy(host-to-device)",
        )
        return value

    @property
    def __cuda_array_interface__(self) -> dict[str, object]:
        return {
            "version": 3,
            "shape": ((self.shape[2], *self.shape[:2]) if len(self.shape) == 3 else self.shape),
            "typestr": self.dtype.str,
            "data": (self.ptr, False),
            "strides": ((self.dtype.itemsize, self.shape[1] * self.shape[2] * self.dtype.itemsize, self.shape[2] * self.dtype.itemsize) if len(self.shape) == 3 else None),
            "stream": self.runtime.ptr,
        }

    def copy_to(self, destination: np.ndarray) -> None:
        if destination.nbytes != self.nbytes or destination.dtype != self.dtype:
            raise ValueError("host destination differs from CUDA allocation")
        self.runtime.check(
            self.runtime.lib.cudaMemcpy(
                ct.c_void_p(int(destination.ctypes.data)),
                ct.c_void_p(self.ptr),
                self.nbytes,
                2,
            ),
            "cudaMemcpy(device-to-host)",
        )

    def close(self) -> None:
        if self.ptr:
            self.runtime.check(self.runtime.lib.cudaFree(ct.c_void_p(self.ptr)), "cudaFree")
            self.ptr = 0


def timing_summary(values: list[float], logical_bytes: int) -> dict[str, object]:
    ordered = sorted(values)
    median = statistics.median(ordered)
    return {
        "seconds": values,
        "minimum_seconds": ordered[0],
        "median_seconds": median,
        "maximum_seconds": ordered[-1],
        "iterations": len(values),
        "median_logical_gib_per_second": logical_bytes / median / (1024**3),
    }


def measure(warmup: int, iterations: int, operation: Callable[[int], object]):
    for index in range(warmup):
        operation(-(index + 1))
    values = []
    result = None
    for index in range(iterations):
        started = time.perf_counter()
        result = operation(index)
        values.append(time.perf_counter() - started)
    return result, values


def write_stage_summary(samples: dict[str, list[int]]) -> dict[str, object]:
    return {
        name.removesuffix("_ns"): {
            "nanoseconds": values,
            "minimum_nanoseconds": min(values),
            "median_nanoseconds": statistics.median(values),
            "maximum_nanoseconds": max(values),
        }
        for name, values in samples.items()
    }


def profile(driver: str, size: int, compression: str) -> cugeo.raster.RasterWriteProfile:
    arguments: dict[str, object] = {
        "driver": driver,
        "width": size,
        "height": size,
        "count": 3,
        "dtype": "uint16",
        "transform": cugeo.raster.Affine(10, 0, 590590, 0, -10, 5790520),
        "crs": cugeo.raster.CRS.from_epsg(32631),
        "pixel_interpretation": "area",
        "nodata": 65535,
        "colorinterp": ("red", "green", "blue"),
        "scales": (0.25, 1.25, 2.25),
        "offsets": (-2.5, -1.5, -0.5),
        "compression": compression,
    }
    if driver == "nvJPEG2000":
        arguments["bigtiff"] = "auto"
    elif driver == "COG":
        factors = []
        factor = 2
        while True:
            factors.append(factor)
            if (size + factor - 1) // factor <= 512:
                break
            factor *= 2
        arguments.update(
            block_shape=(512, 512),
            bigtiff="auto",
            overview_factors=tuple(factors),
            overview_resampling=cugeo.raster.enums.Resampling.nearest,
        )
    else:
        block_size = 64 if compression == "lzw" else 512
        arguments.update(block_shape=(block_size, block_size), bigtiff="auto")
    return cugeo.raster.RasterWriteProfile(**arguments)


def host_writer_benchmark(
    implementation: str,
    raw: pathlib.Path,
    output: pathlib.Path,
    size: int,
    driver: str,
    compression: str,
    warmup: int,
    iterations: int,
    block_size: int,
) -> dict[str, object]:
    completed = subprocess.run(
        [
            "/usr/bin/python3" if implementation == "gdal" else os.sys.executable,
            str(ROOT / f"benchmarks/benchmark_raster_write_{implementation}.py"),
            str(raw),
            str(output),
            "--shape",
            f"{size}x{size}x3",
            "--driver",
            driver,
            "--compression",
            compression,
            "--warmup",
            str(warmup),
            "--iterations",
            str(iterations),
            "--block-size",
            str(block_size),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr)
    return json.loads(completed.stdout)


def external_digest(path: pathlib.Path, root: pathlib.Path) -> str:
    raw = root / f"oracle-{path.stem}.bin"
    completed = subprocess.run(
        ["gdal_translate", "-q", "-of", "ENVI", "-co", "INTERLEAVE=BIP", str(path), str(raw)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr)
    return hashlib.sha256(raw.read_bytes()).hexdigest()


def command_output(arguments: list[str]) -> str:
    return subprocess.run(arguments, text=True, stdout=subprocess.PIPE, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--output", type=pathlib.Path)
    arguments = parser.parse_args()
    if arguments.size < 512 or arguments.warmup < 0 or arguments.iterations < 1:
        parser.error("size must be >=512, warmup nonnegative, and iterations positive")

    size = arguments.size
    y, x, band = np.indices((size, size, 3), dtype=np.uint32)
    source = ((x * 1009 + y * 9176 + band * 7919) % 65521).astype(np.uint16)
    source[0, 0, :] = 65535
    source = np.ascontiguousarray(source)
    logical_bytes = source.nbytes
    expected_digest = hashlib.sha256(source).hexdigest()
    cuda = CudaRuntime()
    device = CudaArray.from_host(cuda, source)
    host_copy = np.empty_like(source)

    try:
        with tempfile.TemporaryDirectory(prefix="cugeo-raster-write-benchmark-") as directory:
            root = pathlib.Path(directory)
            raw = root / "source-u16-c3.bip"
            source.tofile(raw)
            rows = []
            receipts = {}
            for name, driver, compression, extension in (
                ("geotiff-none", "GTiff", "none", "tif"),
                ("geotiff-lzw", "GTiff", "lzw", "tif"),
                ("jp2-lossless", "nvJPEG2000", "jpeg2000-lossless", "jp2"),
            ):
                output = root / f"cugeo-raster-{name}.{extension}"
                selected_profile = profile(driver, size, compression)
                stage_samples = {field: [] for field in WRITE_TIMING_FIELDS}

                def write_device_once(
                    index: int,
                    output: pathlib.Path = output,
                    selected_profile: cugeo.raster.RasterWriteProfile = selected_profile,
                ):
                    with cugeo.raster.open(output, "w", profile=selected_profile) as writer:
                        writer.write(device, stream=cuda)
                    completed = writer.receipt
                    if index >= 0:
                        for field in WRITE_TIMING_FIELDS:
                            stage_samples[field].append(getattr(completed, field))
                    return completed

                receipt, durations = measure(
                    arguments.warmup,
                    arguments.iterations,
                    write_device_once,
                )
                receipts[name] = asdict(receipt)
                row = timing_summary(durations, logical_bytes)
                row.update(
                    name=f"cugeo-raster-device-{name}",
                    source_residency="cuda-device",
                    timing_boundary="profile marshal, codec, encoded D2H, container assembly, fsync, native reopen, atomic rename",
                    file_bytes=receipt.file_bytes,
                    exact_gdal_pixel_digest=external_digest(output, root),
                    correct=external_digest(output, root) == expected_digest,
                    stage_timings=write_stage_summary(stage_samples),
                )
                rows.append(row)

            _, copy_durations = measure(
                arguments.warmup,
                arguments.iterations,
                lambda _index: device.copy_to(host_copy),
            )
            copy_row = timing_summary(copy_durations, logical_bytes)
            copy_row.update(
                name="cuda-device-to-host-copy",
                source_residency="cuda-device",
                timing_boundary="synchronous cudaMemcpy D2H into preallocated NumPy",
                correct=hashlib.sha256(host_copy).hexdigest() == expected_digest,
            )
            rows.append(copy_row)

            for name, driver, compression, extension in (
                ("geotiff-none", "GTiff", "none", "tif"),
                ("geotiff-lzw", "GTiff", "lzw", "tif"),
                ("jp2-lossless", "JP2OpenJPEG", "none", "jp2"),
                ("cog-deflate", "COG", "deflate", "tif"),
            ):
                output = root / f"gdal-{name}.{extension}"
                block_size = 64 if name == "geotiff-lzw" else 512
                row = host_writer_benchmark(
                    "gdal",
                    raw,
                    output,
                    size,
                    driver,
                    compression,
                    arguments.warmup,
                    arguments.iterations,
                    block_size,
                )
                row["name"] = f"gdal-host-{name}"
                row["median_logical_gib_per_second"] = logical_bytes / row["median_seconds"] / (1024**3)
                row["exact_gdal_pixel_digest"] = external_digest(output, root)
                row["correct"] = row["exact_gdal_pixel_digest"] == expected_digest
                row["device_origin_median_seconds"] = row["median_seconds"] + copy_row["median_seconds"]
                rows.append(row)

                rasterio_output = root / f"rasterio-{name}.{extension}"
                rasterio_row = host_writer_benchmark(
                    "rasterio",
                    raw,
                    rasterio_output,
                    size,
                    driver,
                    compression,
                    arguments.warmup,
                    arguments.iterations,
                    block_size,
                )
                rasterio_row["name"] = f"rasterio-host-{name}"
                rasterio_row["median_logical_gib_per_second"] = (
                    logical_bytes / rasterio_row["median_seconds"] / (1024**3)
                )
                rasterio_row["exact_gdal_pixel_digest"] = external_digest(
                    rasterio_output, root
                )
                rasterio_row["correct"] = (
                    rasterio_row["exact_gdal_pixel_digest"] == expected_digest
                )
                rasterio_row["device_origin_median_seconds"] = (
                    rasterio_row["median_seconds"] + copy_row["median_seconds"]
                )
                rows.append(rasterio_row)

            cog_output = root / "cugeo-raster-cog-deflate.tif"
            cog_profile = profile("COG", size, "deflate")
            cog_stage_samples = {field: [] for field in WRITE_TIMING_FIELDS}

            def write_cog_once(index: int):
                with cugeo.raster.open(cog_output, "w", profile=cog_profile) as writer:
                    writer.write(source.transpose(2, 0, 1))
                completed = writer.receipt
                if index >= 0:
                    for field in WRITE_TIMING_FIELDS:
                        cog_stage_samples[field].append(getattr(completed, field))
                return completed

            cog_receipt, cog_durations = measure(
                arguments.warmup,
                arguments.iterations,
                write_cog_once,
            )
            receipts["cog-deflate"] = asdict(cog_receipt)
            cog_row = timing_summary(cog_durations, logical_bytes)
            cog_row.update(
                name="cugeo-raster-host-cog-deflate",
                source_residency="host",
                timing_boundary="profile marshal, overview generation, compression, container assembly, fsync, native reopen, atomic rename",
                file_bytes=cog_receipt.file_bytes,
                exact_gdal_pixel_digest=external_digest(cog_output, root),
                correct=external_digest(cog_output, root) == expected_digest,
                stage_timings=write_stage_summary(cog_stage_samples),
            )
            rows.append(cog_row)

            report = {
                "schema_version": 1,
                "identity": {
                    "revision": command_output(["git", "rev-parse", "HEAD"]),
                    "dirty": bool(command_output(["git", "status", "--porcelain"])),
                    "cargo_lock_sha256": hashlib.sha256((ROOT / "Cargo.lock").read_bytes()).hexdigest(),
                    "gpu": command_output([
                        "nvidia-smi",
                        "--query-gpu=name,uuid,driver_version,pstate,power.draw,power.limit,clocks.sm,clocks.mem,memory.total",
                        "--format=csv,noheader",
                    ]),
                    "cuda": command_output(["/usr/local/cuda/bin/nvcc", "--version"]).splitlines()[-1],
                    "gdal": command_output(["gdalinfo", "--version"]),
                    "rasterio": command_output(
                        [
                            os.sys.executable,
                            "-c",
                            "import rasterio; print(rasterio.__version__, rasterio.__gdal_version__)",
                        ]
                    ),
                    "python": command_output([os.sys.executable, "--version"]),
                    "cugeo_raster_library": native_library_identity(),
                    "source_sha256": expected_digest,
                    "source_shape": list(source.shape),
                    "source_dtype": str(source.dtype),
                    "logical_bytes": logical_bytes,
                },
                "protocol": {
                    "warmup_iterations": arguments.warmup,
                    "measurement_iterations": arguments.iterations,
                    "cache_policy": "warm OS page cache; no privileged cache drop",
                    "power_policy": "uncontrolled; identity records observed state",
                    "allocation_policy": "device and host pixel buffers allocated outside timed regions; output planning occurs inside cugeo-raster calls",
                    "statistics": "minimum, median, maximum over wall-clock synchronous calls",
                },
                "rows": rows,
                "receipts": receipts,
            }
            encoded = json.dumps(report, indent=2, sort_keys=True)
            if arguments.output is not None:
                arguments.output.parent.mkdir(parents=True, exist_ok=True)
                arguments.output.write_text(encoded + "\n")
            print(encoded)
    finally:
        device.close()
        cuda.close()


if __name__ == "__main__":
    main()
