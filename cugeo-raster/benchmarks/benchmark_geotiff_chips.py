#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check and measure ordinary GeoTIFF chip iteration against Rasterio pixels."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import time

import cupy as cp
import numpy as np
import rasterio

import cugeo.raster


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_state() -> dict:
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,utilization.gpu,memory.used", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    others = [line for line in processes.stdout.splitlines()
              if line.strip() and int(line.split(",")[0]) != os.getpid()]
    return {"gpu": gpu.stdout.strip(), "other_processes": others, "contended": bool(others)}


def loaded_codec() -> dict:
    paths = {line.split()[-1] for line in pathlib.Path("/proc/self/maps").read_text().splitlines()
             if "libnvcomp.so" in line}
    return {path: sha256(pathlib.Path(path)) for path in sorted(paths)}


def cuda_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    root = pathlib.Path(os.environ.get("CUDA_HOME", os.environ.get("CUDA_PATH", "/usr/local/cuda")))
    return str(root / "bin" / name)


def check_batches(batches: list, expected: np.ndarray) -> str:
    digest = hashlib.sha256()
    covered = np.zeros(expected.shape, dtype=bool)
    for batch in batches:
        actual = cp.asnumpy(batch.data)
        for index, window in enumerate(batch.windows):
            x, y, width, height = window.flatten()
            np.testing.assert_array_equal(actual[index, 0], expected[y:y + height, x:x + width])
            covered[y:y + height, x:x + width] = True
            digest.update(np.asarray(window.flatten(), dtype="<u8").tobytes())
            digest.update(actual[index, 0].astype("<u2", copy=False).tobytes())
    if not covered.all():
        raise AssertionError("chip iteration did not cover the complete source")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("--chip", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--decode-tiles", default="32,64,128")
    parser.add_argument("--memory-budget-bytes", type=int, default=1 << 30)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.decode_tiles.split(","))
    if min(args.chip, args.batch_size, args.memory_budget_bytes, args.repeats, *counts) <= 0:
        parser.error("sizes, counts, budgets, and repeats must be positive")
    before = gpu_state()
    with rasterio.open(args.path) as reference:
        expected = reference.read(1)
        source_profile = {
            "bands": reference.count, "block_shapes": reference.block_shapes,
            "compression": reference.compression.name,
            "interleave": reference.profile.get("interleave"),
            "overviews": reference.overviews(1), "nodata": reference.nodatavals,
            "mask_flags": [[flag.name for flag in band] for band in reference.mask_flag_enums],
            "crs": reference.crs.to_wkt() if reference.crs else None,
            "transform": tuple(reference.transform),
        }
    library = pathlib.Path(os.environ["CUGEO_RASTER_LIBRARY"]).resolve()
    cuda_elfs = subprocess.check_output([cuda_tool("cuobjdump"), "--list-elf", str(library)], text=True)
    identity = {
        "path": str(args.path.resolve()), "source_sha256": sha256(args.path),
        "source_shape": list(expected.shape), "source_dtype": str(expected.dtype),
        "source_pixels_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
        "source_profile": source_profile,
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "cargo_lock_sha256": sha256(pathlib.Path("Cargo.lock")),
        "library_path": str(library), "library_sha256": sha256(library),
        "compiled_cuda_sms": sorted(set(re.findall(r"sm_\d+", cuda_elfs))),
        "feature_path": "cuda,nvcomp; native TIFF parser, local pread, UInt16 C1 BSQ output",
        "nvcomp_package": importlib.metadata.version("nvidia-libnvcomp-cu13"),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "cuda_toolkit": subprocess.check_output([cuda_tool("nvcc"), "--version"], text=True).strip(),
        "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "python": platform.python_version(), "host": platform.platform(),
        "cpu": platform.processor(),
        "cupy": cp.__version__, "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
        "cache_policy": "warm OS page cache; reference full read precedes checks and timing",
        "timing_boundary": "consume iter_chips, including plan, output allocation, submission, and completion; dataset open and oracle copies excluded",
        "repeats": args.repeats, "warmups": 1, "power_clock_policy": "uncontrolled",
        "stream_count": 1, "memory_budget_bytes": args.memory_budget_bytes,
        "chip_size": args.chip, "batch_size": args.batch_size,
    }
    results = []
    for count in counts:
        with cugeo.raster.open(args.path) as dataset:
            def once():
                start = time.perf_counter_ns()
                iterator = dataset.iter_chips(args.chip, batch_size=args.batch_size,
                                              decode_tiles=count, memory_budget_bytes=args.memory_budget_bytes)
                first = next(iterator)
                first_ns = time.perf_counter_ns() - start
                batches = [first, *iterator]
                return batches, first_ns, time.perf_counter_ns() - start

            batches, cold_first_ns, cold_total_ns = once()
            fingerprint = check_batches(batches, expected)
            receipts = {id(batch.receipt): batch.receipt for batch in batches}
            result = {"decode_tiles": count, "exact_vs_rasterio": True, "output_sha256": fingerprint,
                      "chips": sum(len(batch.windows) for batch in batches),
                      "waves": len(receipts), "unique_tile_decodes": sum(r.tile_count for r in receipts.values()),
                      "cold_receipts": [dataclasses.asdict(r) for r in receipts.values()]}
            del batches
            if not args.correctness_only and not before["contended"]:
                warm, _, _ = once()
                check_batches(warm, expected)
                del warm
                samples, first_samples = [], []
                for _ in range(args.repeats):
                    batches, first_ns, total_ns = once()
                    samples.append(total_ns)
                    first_samples.append(first_ns)
                    check_batches(batches, expected)
                    receipts = {id(batch.receipt): batch.receipt for batch in batches}
                    del batches
                result.update(cold_first_batch_ns=cold_first_ns, cold_total_ns=cold_total_ns,
                              samples_ns=samples, median_ns=int(statistics.median(samples)),
                              min_ns=min(samples), max_ns=max(samples),
                              first_batch_samples_ns=first_samples,
                              first_batch_median_ns=int(statistics.median(first_samples)),
                              warm_receipts=[dataclasses.asdict(r) for r in receipts.values()])
            results.append(result)
    after = gpu_state()
    valid_timing = not args.correctness_only and not before["contended"] and not after["contended"]
    if not valid_timing:
        for result in results:
            for field in ("cold_first_batch_ns", "cold_total_ns", "samples_ns", "median_ns",
                          "min_ns", "max_ns", "first_batch_samples_ns", "first_batch_median_ns", "warm_receipts"):
                result.pop(field, None)
    identity["loaded_nvcomp_sha256"] = loaded_codec()
    args.output.write_text(json.dumps({"status": "measured" if valid_timing else "correctness-only",
                                     "identity": identity, "gpu_before": before, "gpu_after": after,
                                     "results": results}, indent=2) + "\n")
    print(f"{len(results)} exact configurations; timing {'recorded' if valid_timing else 'deferred'}; {args.output}")


if __name__ == "__main__":
    main()
