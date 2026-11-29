#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare common high-performance CPU TIFF read paths on one contract.

Each invocation measures one backend in an isolated process.  Full-image,
fixed-window, scan, and deterministic random-window workloads use pre-opened
sources and caller-owned output buffers whenever the backend supports them.
Parallel runs use one independent source handle per worker; they never call a
stateful GDAL/libtiff-backed dataset concurrently from multiple threads.
"""

from __future__ import annotations

from cugeo.raster.windows import Window as _WindowValue

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import pathlib
import random
import resource
import statistics
import sys
import time
from collections.abc import Iterable, Sequence
from typing import Any


@dataclasses.dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    bands: int
    dtype: str
    block_width: int
    block_height: int


@dataclasses.dataclass(frozen=True)
class Request:
    path_index: int
    x: int
    y: int
    width: int
    height: int


def parse_window(value: str) -> tuple[int, int, int, int]:
    try:
        result = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("window values must be integers") from error
    if len(result) != 4 or min(result) < 0 or result[2] < 1 or result[3] < 1:
        raise argparse.ArgumentTypeError("window must be x,y,width,height")
    return result  # type: ignore[return-value]


def resource_snapshot() -> dict[str, float | int]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_multiplier = 1024 if sys.platform.startswith("linux") else 1
    return {
        "user_seconds": usage.ru_utime,
        "system_seconds": usage.ru_stime,
        "maximum_rss_bytes": usage.ru_maxrss * rss_multiplier,
        "minor_faults": usage.ru_minflt,
        "major_faults": usage.ru_majflt,
        "voluntary_context_switches": usage.ru_nvcsw,
        "involuntary_context_switches": usage.ru_nivcsw,
    }


def resource_delta(
    before: dict[str, float | int], after: dict[str, float | int]
) -> dict[str, float | int]:
    result = {
        key: after[key] - before[key]
        for key in before
        if key != "maximum_rss_bytes"
    }
    result["maximum_rss_bytes"] = after["maximum_rss_bytes"]
    return result


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class Reader:
    name: str
    version: str
    output_layout: str
    allocation_in_read: bool = False

    def info(self, path_index: int) -> ImageInfo:
        raise NotImplementedError

    def read(self, request: Request) -> Any:
        raise NotImplementedError

    def canonical(self, result: Any) -> Any:
        return result

    def diagnostics(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        pass


class CugeoRasterReader(Reader):
    name = "cugeo-raster-native"
    output_layout = "pixel-interleaved"

    def __init__(self, paths: Sequence[pathlib.Path], cache_bytes: int, _: argparse.Namespace):
        import cugeo.raster
        import numpy as np

        self._np = np
        self.version = getattr(cugeo.raster, "__version__", "0.1.0")
        self._sources = [cugeo.raster.open(path, cache_bytes=cache_bytes) for path in paths]
        self._buffers: dict[tuple[int, int, int], Any] = {}

    def info(self, path_index: int) -> ImageInfo:
        image = self._sources[path_index].metadata.images[0]
        return ImageInfo(
            image.width,
            image.height,
            image.bands,
            image.dtype.value,
            image.block_width,
            image.block_height,
        )

    def read(self, request: Request) -> Any:
        info = self.info(request.path_index)
        key = (request.width, request.height, request.path_index)
        output = self._buffers.get(key)
        if output is None:
            if info.bands == 1:
                output = self._np.empty((request.height, request.width), dtype=info.dtype)
            else:
                output = self._np.empty(
                    (request.height, request.width, info.bands), dtype=info.dtype
                ).transpose(2, 0, 1)
            self._buffers[key] = output
        return self._sources[request.path_index].read(
            out=output, indexes=1 if info.bands == 1 else None,
            window=_WindowValue(request.x, request.y, request.width, request.height),
        )

    def canonical(self, result: Any) -> Any:
        return result if result.ndim == 2 else self._np.moveaxis(result, 0, -1)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "sources": [dataclasses.asdict(source.refresh()) for source in self._sources]
        }

    def close(self) -> None:
        for source in self._sources:
            source.close()


class GdalReader(Reader):
    name = "gdal-direct-python"
    output_layout = "pixel-interleaved"

    def __init__(self, paths: Sequence[pathlib.Path], _: int, arguments: argparse.Namespace):
        import numpy as np
        from osgeo import gdal

        self._np = np
        self._gdal = gdal
        gdal.UseExceptions()
        self.version = gdal.VersionInfo("--version")
        if arguments.gdal_cache_bytes is not None:
            gdal.SetCacheMax(arguments.gdal_cache_bytes)
        for key, value in {
            "GDAL_NUM_THREADS": arguments.codec_threads,
            "GTIFF_DIRECT_IO": "YES" if arguments.gdal_io == "direct" else "NO",
            "GTIFF_VIRTUAL_MEM_IO": "YES" if arguments.gdal_io == "virtual" else "NO",
        }.items():
            gdal.SetConfigOption(key, str(value))
        self._datasets = [
            gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_READONLY, allowed_drivers=["GTiff"])
            for path in paths
        ]
        if any(dataset is None for dataset in self._datasets):
            raise RuntimeError("GDAL failed to open a benchmark source")
        self._buffers: dict[tuple[int, int, int], Any] = {}

    def info(self, path_index: int) -> ImageInfo:
        dataset = self._datasets[path_index]
        band = dataset.GetRasterBand(1)
        dtype = {
            self._gdal.GDT_Byte: "uint8",
            self._gdal.GDT_UInt16: "uint16",
            self._gdal.GDT_Float32: "float32",
        }.get(band.DataType)
        if dtype is None:
            raise RuntimeError("unsupported GDAL benchmark dtype")
        block_width, block_height = band.GetBlockSize()
        return ImageInfo(
            dataset.RasterXSize,
            dataset.RasterYSize,
            dataset.RasterCount,
            dtype,
            block_width,
            block_height,
        )

    def read(self, request: Request) -> Any:
        dataset = self._datasets[request.path_index]
        info = self.info(request.path_index)
        key = (request.width, request.height, request.path_index)
        shape = (
            (request.height, request.width)
            if info.bands == 1
            else (request.height, request.width, info.bands)
        )
        output = self._buffers.get(key)
        if output is None:
            output = self._np.empty(shape, dtype=info.dtype)
            self._buffers[key] = output
        result = dataset.ReadAsArray(
            xoff=request.x,
            yoff=request.y,
            xsize=request.width,
            ysize=request.height,
            buf_obj=output,
            interleave="pixel",
        )
        if result is None:
            raise RuntimeError("GDAL RasterIO failed")
        return result

    def diagnostics(self) -> dict[str, Any]:
        return {
            "block_cache_capacity_bytes": self._gdal.GetCacheMax(),
            "block_cache_used_bytes": self._gdal.GetCacheUsed(),
        }

    def close(self) -> None:
        self._datasets.clear()


class RasterioReader(Reader):
    name = "rasterio"
    output_layout = "band-planar"
    _shared_environment: Any = None
    _environment_users = 0

    def __init__(self, paths: Sequence[pathlib.Path], _: int, arguments: argparse.Namespace):
        import numpy as np
        import rasterio

        self._np = np
        self._rasterio = rasterio
        self.version = rasterio.__version__
        if RasterioReader._shared_environment is None:
            RasterioReader._shared_environment = rasterio.Env(
                GDAL_NUM_THREADS=str(arguments.codec_threads),
                GDAL_CACHEMAX=(arguments.gdal_cache_bytes or 0) // (1024 * 1024),
                GTIFF_DIRECT_IO="YES" if arguments.gdal_io == "direct" else "NO",
                GTIFF_VIRTUAL_MEM_IO="YES" if arguments.gdal_io == "virtual" else "NO",
            )
            RasterioReader._shared_environment.__enter__()
        RasterioReader._environment_users += 1
        self._datasets = [rasterio.open(path, sharing=False) for path in paths]
        self._buffers: dict[tuple[int, int, int], Any] = {}

    def info(self, path_index: int) -> ImageInfo:
        dataset = self._datasets[path_index]
        block_height, block_width = dataset.block_shapes[0]
        return ImageInfo(
            dataset.width,
            dataset.height,
            dataset.count,
            dataset.dtypes[0],
            block_width,
            block_height,
        )

    def read(self, request: Request) -> Any:
        from rasterio.windows import Window

        dataset = self._datasets[request.path_index]
        info = self.info(request.path_index)
        key = (request.width, request.height, request.path_index)
        output = self._buffers.get(key)
        if output is None:
            output = self._np.empty(
                (info.bands, request.height, request.width), dtype=info.dtype
            )
            self._buffers[key] = output
        return dataset.read(
            out=output,
            window=Window(request.x, request.y, request.width, request.height),
        )

    def canonical(self, result: Any) -> Any:
        if result.shape[0] == 1:
            return result[0]
        return self._np.moveaxis(result, 0, -1)

    def diagnostics(self) -> dict[str, Any]:
        return {"gdal_runtime": self._rasterio.__gdal_version__}

    def close(self) -> None:
        for dataset in self._datasets:
            dataset.close()
        RasterioReader._environment_users -= 1
        if RasterioReader._environment_users == 0:
            RasterioReader._shared_environment.__exit__(None, None, None)
            RasterioReader._shared_environment = None


class TifffileReader(Reader):
    name = "tifffile-imagecodecs"
    output_layout = "pixel-interleaved"

    def __init__(self, paths: Sequence[pathlib.Path], _: int, arguments: argparse.Namespace):
        import numpy as np
        import tifffile

        self._np = np
        self._tifffile = tifffile
        self.version = tifffile.__version__
        self._workers = int(arguments.codec_threads)
        self._files = [tifffile.TiffFile(path) for path in paths]
        self._pages = [value.pages[0] for value in self._files]
        self._buffers: dict[int, Any] = {}

    def info(self, path_index: int) -> ImageInfo:
        page = self._pages[path_index]
        shape = page.shape
        if len(shape) == 2:
            height, width = shape
            bands = 1
        elif len(shape) == 3 and page.planarconfig == 1:
            height, width, bands = shape
        elif len(shape) == 3:
            bands, height, width = shape
        else:
            raise RuntimeError(f"unsupported tifffile shape {shape}")
        return ImageInfo(
            int(width),
            int(height),
            int(bands),
            str(page.dtype),
            int(page.tilewidth or width),
            int(page.tilelength or page.rowsperstrip or height),
        )

    def read(self, request: Request) -> Any:
        info = self.info(request.path_index)
        if (
            request.x == 0
            and request.y == 0
            and request.width == info.width
            and request.height == info.height
        ):
            output = self._buffers.get(request.path_index)
            if output is None:
                output = self._np.empty(self._pages[request.path_index].shape, dtype=info.dtype)
                self._buffers[request.path_index] = output
            return self._pages[request.path_index].asarray(
                out=output, maxworkers=self._workers
            )
        raise RuntimeError(
            "tifffile partial selection is unavailable in this benchmark environment: "
            "its documented Zarr adapter does not complete with the installed compatible stack"
        )

    def canonical(self, result: Any) -> Any:
        page = self._pages[0]
        if getattr(result, "ndim", 0) == 3 and page.planarconfig == 2:
            return self._np.moveaxis(result, 0, -1)
        return result

    def diagnostics(self) -> dict[str, Any]:
        try:
            import imagecodecs

            codec_version = imagecodecs.__version__
        except ImportError:
            codec_version = None
        return {"imagecodecs_version": codec_version}

    def close(self) -> None:
        for value in self._files:
            value.close()


READERS: dict[str, type[Reader]] = {
    "cugeo-raster": CugeoRasterReader,
    "gdal": GdalReader,
    "rasterio": RasterioReader,
    "tifffile": TifffileReader,
}


def build_requests(
    operation: str,
    infos: Sequence[ImageInfo],
    window: tuple[int, int, int, int] | None,
    request_size: int,
    request_count: int,
    seed: int,
) -> list[Request]:
    if operation == "full":
        return [Request(index, 0, 0, info.width, info.height) for index, info in enumerate(infos)]
    if operation == "window":
        if window is None:
            raise ValueError("--window is required for the window operation")
        requests = []
        for index, info in enumerate(infos):
            x, y, width, height = window
            if x + width > info.width or y + height > info.height:
                raise ValueError("window exceeds a source image")
            requests.append(Request(index, x, y, width, height))
        return requests
    if operation == "scan":
        requests = []
        for index, info in enumerate(infos):
            for y in range(0, info.height, request_size):
                for x in range(0, info.width, request_size):
                    requests.append(
                        Request(
                            index,
                            x,
                            y,
                            min(request_size, info.width - x),
                            min(request_size, info.height - y),
                        )
                    )
        return requests
    rng = random.Random(seed)
    requests = []
    for request_index in range(request_count):
        path_index = request_index % len(infos)
        info = infos[path_index]
        width = min(request_size, info.width)
        height = min(request_size, info.height)
        requests.append(
            Request(
                path_index,
                rng.randrange(info.width - width + 1),
                rng.randrange(info.height - height + 1),
                width,
                height,
            )
        )
    return requests


def advise_drop(paths: Iterable[pathlib.Path]) -> bool:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
    return True


def run_workers(readers: Sequence[Reader], requests: Sequence[Request]) -> list[Any]:
    chunks = [requests[index :: len(readers)] for index in range(len(readers))]

    def run_chunk(reader: Reader, chunk: Sequence[Request]) -> list[Any]:
        return [reader.read(request) for request in chunk]

    if len(readers) == 1:
        return run_chunk(readers[0], chunks[0])
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(readers)) as executor:
        futures = [executor.submit(run_chunk, reader, chunk) for reader, chunk in zip(readers, chunks)]
        results: list[Any] = []
        for future in futures:
            results.extend(future.result())
        return results


def canonical_digest(readers: Sequence[Reader], requests: Sequence[Request]) -> str:
    digest = hashlib.sha256()
    reader = readers[0]
    for request in requests:
        value = reader.canonical(reader.read(request))
        contiguous = reader._np.ascontiguousarray(value)  # type: ignore[attr-defined]
        digest.update(memoryview(contiguous))
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    parser.add_argument("--backend", choices=sorted(READERS), required=True)
    parser.add_argument("--operation", choices=("full", "window", "scan", "random"), default="full")
    parser.add_argument("--window", type=parse_window)
    parser.add_argument("--request-size", type=int, default=512)
    parser.add_argument("--request-count", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--codec-threads", default="1")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--cache-state", choices=("warm", "fadvise-cold"), default="warm")
    parser.add_argument("--cugeo-raster-cache-bytes", type=int, default=0)
    parser.add_argument("--gdal-cache-bytes", type=int)
    parser.add_argument("--gdal-io", choices=("default", "direct", "virtual"), default="default")
    arguments = parser.parse_args()
    if min(arguments.request_size, arguments.request_count, arguments.threads, arguments.iterations) < 1:
        parser.error("sizes, counts, threads, and iterations must be positive")
    if arguments.warmup < 0:
        parser.error("--warmup must be nonnegative")
    for path in arguments.paths:
        if not path.is_file():
            parser.error(f"source does not exist: {path}")

    reader_type = READERS[arguments.backend]
    readers = [
        reader_type(arguments.paths, arguments.cugeo_raster_cache_bytes, arguments)
        for _ in range(arguments.threads)
    ]
    try:
        infos = [readers[0].info(index) for index in range(len(arguments.paths))]
        if any(info != infos[0] for info in infos[1:]):
            raise RuntimeError("all batch sources must have the same image schema")
        requests = build_requests(
            arguments.operation,
            infos,
            arguments.window,
            arguments.request_size,
            arguments.request_count,
            arguments.seed,
        )
        requested_bytes = sum(
            request.width
            * request.height
            * infos[request.path_index].bands
            * {"uint8": 1, "uint16": 2, "float32": 4}[infos[request.path_index].dtype]
            for request in requests
        )
        cold_advice = advise_drop(arguments.paths) if arguments.cache_state == "fadvise-cold" else False
        before = resource_snapshot()
        cold_started = time.perf_counter()
        run_workers(readers, requests)
        cold_seconds = time.perf_counter() - cold_started
        for _ in range(arguments.warmup):
            run_workers(readers, requests)
        durations = []
        for _ in range(arguments.iterations):
            if arguments.cache_state == "fadvise-cold":
                advise_drop(arguments.paths)
            started = time.perf_counter()
            run_workers(readers, requests)
            durations.append(time.perf_counter() - started)
        after = resource_snapshot()
        digest = canonical_digest(readers, requests)
        median = statistics.median(durations)
        report = {
            "schema_version": 1,
            "role": "cpu-tiff-comparator",
            "backend": readers[0].name,
            "backend_version": readers[0].version,
            "paths": [str(path) for path in arguments.paths],
            "path_count": len(arguments.paths),
            "total_file_bytes": sum(path.stat().st_size for path in arguments.paths),
            "image": dataclasses.asdict(infos[0]),
            "workload": {
                "operation": arguments.operation,
                "request_count": len(requests),
                "request_size": arguments.request_size,
                "threads": arguments.threads,
                "codec_threads": arguments.codec_threads,
                "output_layout": readers[0].output_layout,
                "allocation_in_read": readers[0].allocation_in_read,
                "requested_decoded_bytes": requested_bytes,
                "cache_state": arguments.cache_state,
                "fadvise_dontneed_applied": cold_advice,
                "seed": arguments.seed,
            },
            "timing": {
                "boundary": "pre-opened source through completed reads into host arrays",
                "cold_seconds": cold_seconds,
                "warmup_iterations": arguments.warmup,
                "iterations": arguments.iterations,
                "seconds": durations,
                "minimum_seconds": min(durations),
                "median_seconds": median,
                "p95_seconds": percentile(durations, 0.95),
                "median_decoded_gib_per_second": requested_bytes / median / (1024**3),
                "median_requests_per_second": len(requests) / median,
            },
            "correctness": {"canonical_sha256": digest},
            "resources": resource_delta(before, after),
            "configuration": {
                "cugeo_raster_cache_bytes": arguments.cugeo_raster_cache_bytes,
                "gdal_cache_bytes": arguments.gdal_cache_bytes,
                "gdal_io": arguments.gdal_io,
            },
            "diagnostics": readers[0].diagnostics(),
            "python": sys.version,
            "platform": sys.platform,
        }
        print(json.dumps(report, sort_keys=True))
    finally:
        for reader in readers:
            reader.close()


if __name__ == "__main__":
    main()
