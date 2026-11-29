#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare batched nvCOMP Deflate TIFF reads with threaded Rasterio reads.

Both paths finish with UInt16 pixels in CuPy device arrays. Every run is
checked against Rasterio before timing. Timing uses host monotonic wall time
from submission of the first request to completion of the last.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import platform
import statistics
import threading
import time

import cupy as cp
import numpy as np
import rasterio
from rasterio.windows import Window

from cugeo.raster import lowlevel
from cugeo.raster.io.nvcomp import DeflateTiffReader, DeflateTiffRequest


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def workload(args: argparse.Namespace, width: int, height: int) -> list[tuple[int, tuple[int, int, int, int]]]:
    if args.workload == "full":
        return [(copy, (0, 0, width, height)) for copy in range(args.copies)]
    generator = np.random.default_rng(args.seed)
    size = args.chip
    items = []
    for _ in range(args.chips):
        copy = int(generator.integers(args.copies))
        x = int(generator.integers(0, width - size + 1))
        y = int(generator.integers(0, height - size + 1))
        items.append((copy, (x, y, size, size)))
    return items


def run_cugeo_raster(path, items, args, check=None):
    readers = args.readers
    groups = [items[index::readers] for index in range(readers)]
    sources = [lowlevel.RasterSource(path) for _ in range(args.copies)]
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(readers)]
    owners = []
    for stream in streams:
        with stream:
            owners.append(DeflateTiffReader(stream=stream, host_threads=args.host_threads))
    outputs = [
        [cp.empty((window[3], window[2]), dtype=cp.uint16) for _, window in group]
        for group in groups
    ]
    receipts = [None] * readers

    def one(index: int) -> None:
        group = groups[index]
        batch = args.batch or len(group)
        with streams[index]:
            for start in range(0, len(group), batch):
                requests = [
                    DeflateTiffRequest(sources[copy], lowlevel.Window(*window), outputs[index][start + offset])
                    for offset, (copy, window) in enumerate(group[start : start + batch])
                ]
                with owners[index].submit_many_into(requests) as pending:
                    receipts[index] = pending.complete()

    def once() -> float:
        begin = time.perf_counter()
        if readers == 1:
            one(0)
        else:
            threads = [threading.Thread(target=one, args=(index,)) for index in range(readers)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        return time.perf_counter() - begin

    once()
    if check is not None:
        for group, outs in zip(groups, outputs):
            for (copy, window), out in zip(group, outs):
                check(window, out)
    samples = [once() for _ in range(args.repeats)]
    receipt = receipts[0]
    facts = {
        "readers": readers,
        "host_threads": args.host_threads,
        "batch_requests": args.batch or max(len(group) for group in groups),
        "last_receipt_reader0": {
            name: getattr(receipt, name)
            for name in (
                "request_count",
                "tile_count",
                "piece_count",
                "storage_read_bytes",
                "host_to_device_bytes",
                "decompressed_bytes",
                "output_bytes",
                "pinned_capacity_bytes",
                "device_capacity_bytes",
                "host_read_ns",
                "host_prepare_ns",
                "device_ns",
                "total_ns",
            )
        },
    }
    for owner in owners:
        owner.close()
    return samples, facts


def run_rasterio(path, items, args, gdal_threads):
    stream = cp.cuda.Stream(non_blocking=True)
    local = threading.local()

    def read(item):
        copy, (x, y, w, h) = item
        dataset = getattr(local, "dataset", None)
        if dataset is None:
            dataset = local.dataset = rasterio.open(path)
        return dataset.read(1, window=Window(x, y, w, h))

    def once() -> float:
        begin = time.perf_counter()
        with rasterio.Env(GDAL_NUM_THREADS=gdal_threads):
            with concurrent.futures.ThreadPoolExecutor(args.cpu_threads) as pool:
                host = list(pool.map(read, items))
        with stream:
            device = [cp.asarray(array) for array in host]
        stream.synchronize()
        del device
        return time.perf_counter() - begin

    once()
    return [once() for _ in range(args.repeats)]


def summary(samples, pixels, tiles):
    median = statistics.median(samples)
    ordered = sorted(samples)
    return {
        "samples": len(samples),
        "median_s": median,
        "p90_s": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "min_s": ordered[0],
        "megapixels_per_s": pixels / median / 1e6,
        "tiles_per_s": tiles / median,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("--workload", choices=("full", "chips"), default="full")
    parser.add_argument("--copies", type=int, default=8, help="independent open handles of the file")
    parser.add_argument("--chips", type=int, default=2048)
    parser.add_argument("--chip", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--readers", type=int, default=2)
    parser.add_argument("--host-threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=0, help="requests per call; 0 means all")
    parser.add_argument("--cpu-threads", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-rasterio", action="store_true")
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()

    path = str(args.path)
    with rasterio.open(path) as dataset:
        width, height = dataset.width, dataset.height
        tile_width, tile_height = dataset.block_shapes[0][::-1]
        profile = {
            "width": width,
            "height": height,
            "dtype": dataset.dtypes[0],
            "bands": dataset.count,
            "block": [tile_width, tile_height],
            "compression": str(dataset.compression),
            "predictor": dataset.tags(ns="IMAGE_STRUCTURE").get("PREDICTOR"),
            "overviews": dataset.overviews(1),
        }
        reference = dataset.read(1) if args.workload == "full" or width * height <= 1 << 28 else None
    items = workload(args, width, height)
    pixels = sum(window[2] * window[3] for _, window in items)
    tiles = 0
    for _, (x, y, w, h) in items:
        tiles += ((x + w - 1) // tile_width - x // tile_width + 1) * (
            (y + h - 1) // tile_height - y // tile_height + 1
        )

    def check(window, out):
        x, y, w, h = window
        if not np.array_equal(out.get(), reference[y : y + h, x : x + w]):
            raise SystemExit(f"cugeo-raster output differs from Rasterio for window {window}")

    result = {
        "identity": {
            "file": path,
            "sha256": sha256(args.path),
            "profile": profile,
            "host": platform.node(),
            "cpu_count": os.cpu_count(),
            "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
            "cupy": cp.__version__,
            "page_cache": "warm after one untimed warmup per path",
        },
        "workload": {
            "kind": args.workload,
            "requests": len(items),
            "copies": args.copies,
            "chip": args.chip if args.workload == "chips" else None,
            "seed": args.seed if args.workload == "chips" else None,
            "pixels": pixels,
            "request_tile_visits": tiles,
        },
        "boundary": "host wall time from first submission to all pixels resident in CuPy device arrays",
    }
    samples, facts = run_cugeo_raster(path, items, args, check)
    result["cugeo_raster_nvcomp"] = summary(samples, pixels, tiles) | facts
    result["cugeo_raster_nvcomp"]["exact_vs_rasterio"] = True
    if not args.skip_rasterio:
        for label, gdal_threads in (("rasterio_threadpool", "1"), ("rasterio_threadpool_gdal_all_cpus", "ALL_CPUS")):
            result[label] = summary(run_rasterio(path, items, args, gdal_threads), pixels, tiles) | {
                "cpu_threads": args.cpu_threads,
                "gdal_num_threads": gdal_threads,
            }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
