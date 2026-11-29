#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline host timings for SAFE discovery, JP2 open, and RPC grid planning."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
from typing import Callable

import cugeo.raster
from cugeo.raster import _core
from cugeo.raster.io.jpeg2000 import Jpeg2000Source
from osgeo import gdal

gdal.UseExceptions()

PRODUCT_XML_SHA256 = "7611a65ed87462be5cb9eabe2013d495d0b6c166b445164882a452e445dc0a40"
B02_SHA256 = "20cc8b4a5a81f91f83fdf2e1ed2acec1e27b18401bb38229c244ad3c71304ac0"
RPC_SHA256 = "d2dcbe1064e0b1b5fe773137369787356419561b71505d73ebfb3ee813860f42"


def _hash(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    at = (len(ordered) - 1) * fraction
    low = math.floor(at)
    high = math.ceil(at)
    return ordered[low] * (high - at) + ordered[high] * (at - low) if high != low else ordered[low]


def _timed(action: Callable[[], object]) -> tuple[float, object]:
    start = time.perf_counter_ns()
    value = action()
    return (time.perf_counter_ns() - start) / 1e6, value


def _run_group(lanes: dict[str, Callable[[], object]], warmup: int, samples: int) -> dict:
    first = {name: _timed(action)[0] for name, action in lanes.items()}
    for _ in range(warmup):
        for action in lanes.values():
            action()
    measurements: dict[str, list[float]] = {name: [] for name in lanes}
    names = list(lanes)
    for iteration in range(samples):
        for name in (names if iteration % 2 == 0 else names[::-1]):
            milliseconds, _ = _timed(lanes[name])
            measurements[name].append(milliseconds)
    return {
        name: {
            "first_timed_ms": first[name], "warm_median_ms": statistics.median(values),
            "warm_p10_ms": _percentile(values, .1),
            "warm_p90_ms": _percentile(values, .9),
            "warm_samples": len(values),
        }
        for name, values in measurements.items()
    }


def _gdal_rpc_bounds(path: pathlib.Path, low: float, high: float,
                     resolution: float, edge_samples: int) -> dict:
    source = gdal.Open(str(path), gdal.GA_ReadOnly)
    if source is None or len(source.GetMetadata("RPC")) != 16:
        raise RuntimeError("GDAL cannot open the same RPC model")
    width, height = source.RasterXSize, source.RasterYSize
    points = []
    for altitude in (low, (low + high) / 2, high):
        transformer = gdal.Transformer(
            source, None, ["METHOD=RPC", f"RPC_HEIGHT={altitude}",
                           "RPC_PIXEL_ERROR_THRESHOLD=0.001"])
        for index in range(edge_samples):
            t = index / (edge_samples - 1)
            for sample, line in ((width * t, 0), (width * t, height),
                                 (0, height * t), (width, height * t)):
                success, coordinate = transformer.TransformPoint(0, sample, line)
                if not success:
                    raise RuntimeError("GDAL inverse RPC failed")
                points.append(coordinate[:2])
    west = math.floor(min(x for x, _ in points) / resolution) * resolution
    east = math.ceil(max(x for x, _ in points) / resolution) * resolution
    south = math.floor(min(y for _, y in points) / resolution) * resolution
    north = math.ceil(max(y for _, y in points) / resolution) * resolution
    return {"bounds": [west, south, east, north], "shape":
            [round((north - south) / resolution), round((east - west) / resolution)],
            "sample_count": len(points)}


def _revision() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safe", type=pathlib.Path, required=True)
    parser.add_argument("--rpc", type=pathlib.Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    if args.samples < 5 or args.warmup < 0:
        parser.error("samples must be at least 5 and warmup nonnegative")
    safe = args.safe.resolve()
    rpc = args.rpc.resolve()
    product_xml = safe / "MTD_MSIL1C.xml"
    if (_hash(product_xml) != PRODUCT_XML_SHA256 or
            _hash(rpc) != RPC_SHA256):
        parser.error("product XML or RPC crop does not match the pinned benchmark input")
    product = cugeo.raster.open(safe)
    if product.level != "L1C" or product.crs.to_epsg() != 32619:
        parser.error("this focused run expects the pinned L1C EPSG:32619 profile")
    band = next(band for band in product.bands if band.name == "B02")
    band_path = safe / band.path
    if _hash(band_path) != B02_SHA256:
        parser.error("B02 JP2 does not match the pinned benchmark input")
    if len(product.missing_spectral_assets) != 12 or band.resolution_metres != 10:
        parser.error("this focused run expects the pinned partial B02 SAFE")
    with product.open_band("B02") as native_jp2:
        info = native_jp2.metadata.images[0]
        precision = info.band_info[0].bits_per_sample
        if (info.width, info.height, precision, info.bands) != (10980, 10980, 15, 1):
            parser.error("native B02 JP2 structure changed")
    product.close()
    reference_jp2 = gdal.Open(str(band_path), gdal.GA_ReadOnly)
    if (reference_jp2 is None or reference_jp2.GetDriver().ShortName != "JP2OpenJPEG" or
            (reference_jp2.RasterXSize, reference_jp2.RasterYSize,
             reference_jp2.RasterCount) != (10980, 10980, 1)):
        parser.error("GDAL B02 JP2 structure differs")
    reference_jp2 = None
    reference_product = gdal.Open(str(product_xml), gdal.GA_ReadOnly)
    if (reference_product is None or reference_product.GetDriver().ShortName != "SENTINEL2" or
            len(reference_product.GetSubDatasets()) != 4):
        parser.error("GDAL could not discover the partial SAFE product")
    reference_product = None
    low, high, resolution, edge_samples = 100.0, 400.0, .00001, 9
    proposed = cugeo.raster.plan_rpc_grid(rpc, destination_crs=4326,
                                      resolution=resolution, height_range=(low, high),
                                      boundary_samples_per_edge=edge_samples)
    reference_bounds = _gdal_rpc_bounds(rpc, low, high, resolution, edge_samples)
    west = proposed.transform.c
    east = west + proposed.shape[1] * resolution
    north = proposed.transform.f
    south = north - proposed.shape[0] * resolution
    gw, gs, ge, gn = reference_bounds["bounds"]
    if max(west - gw, ge - east, south - gs, gn - north) > resolution * .1:
        parser.error("cugeo-raster proposal does not contain the GDAL inverse-RPC envelope")

    def gdal_product_open() -> None:
        dataset = gdal.Open(str(product_xml), gdal.GA_ReadOnly)
        if dataset is None:
            raise RuntimeError("GDAL SAFE metadata open failed")
        dataset = None

    safe_timings = _run_group({
        "cugeo_raster_safe_discovery": lambda: cugeo.raster.open(safe).close(),
        "gdal_safe_metadata_open": gdal_product_open,
    }, args.warmup, args.samples)

    def native_jp2_open() -> None:
        with Jpeg2000Source(band_path):
            pass

    def gdal_jp2_open() -> None:
        dataset = gdal.Open(str(band_path), gdal.GA_ReadOnly)
        if dataset is None:
            raise RuntimeError("GDAL B02 JP2 open failed")
        dataset = None

    jp2_timings = _run_group({
        "cugeo_raster_b02_open": native_jp2_open,
        "gdal_b02_open": gdal_jp2_open,
    }, args.warmup, args.samples)
    rpc_timings = _run_group({
        "cugeo_raster_rpc_grid": lambda: cugeo.raster.plan_rpc_grid(
            rpc, destination_crs=4326, resolution=resolution,
            height_range=(low, high), boundary_samples_per_edge=edge_samples),
        "gdal_inverse_rpc_grid": lambda: _gdal_rpc_bounds(
            rpc, low, high, resolution, edge_samples),
    }, args.warmup, args.samples)
    auto_plan = cugeo.raster.plan_rpc_grid(rpc, height_range=(low, high))
    if auto_plan.crs.to_epsg() != 32616 or min(auto_plan.shape) <= 0:
        parser.error("automatic UTM grid planning changed")
    rpc_auto_timings = _run_group({
        "cugeo_raster_auto_utm_rpc_grid": lambda: cugeo.raster.plan_rpc_grid(
            rpc, height_range=(low, high)),
    }, args.warmup, args.samples)
    native_capabilities = _core.capabilities()
    report = {
        "contract": {
            "cache_policy": "warm filesystem cache; no page-cache drop",
            "first_timed_semantics": "first timed call follows correctness preflight; not a process- or storage-cold measurement",
            "timing_unit": "wall-clock milliseconds per completed synchronous call",
            "warmup": args.warmup, "samples": args.samples,
            "pixel_decode": False, "gpu_work": False, "network_work": False,
            "device_transfers": False, "per_lane_peak_memory_measured": False,
            "safe_comparison_limit": "GDAL metadata view advertises missing spectral bands; cugeo-raster reports actual files",
            "rpc_comparison_limit": "both sample the same 108 points and snap bounds; inverse solvers and convergence thresholds differ",
            "auto_utm_comparison_limit": "cugeo-raster auto-UTM planning has no matched GDAL lane in this packet",
        },
        "environment": {
            "revision": _revision(), "worktree_dirty": bool(subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True).stdout),
            "cargo_lock_sha256": _hash(pathlib.Path("Cargo.lock")),
            "python": sys.version.split()[0], "gdal": gdal.VersionInfo("--version"),
            "host": platform.platform(), "processor": platform.processor(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "cpu_model": next((line.split(":", 1)[1].strip() for line in
                               pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                               if line.startswith("model name")), "unknown"),
            "cugeo_raster_library": os.environ.get("CUGEO_RASTER_LIBRARY", "package/default"),
            "native_capabilities": {key: native_capabilities[key] for key in
                                    ("cugeo_proj", "rpc00b", "orthorect_host", "cuda")},
            "gdal_safe_driver": "SENTINEL2", "gdal_jp2_driver": "JP2OpenJPEG",
        },
        "inputs": {
            "product_xml": {"path": str(product_xml), "sha256": _hash(product_xml)},
            "b02_jp2": {"path": str(band_path), "bytes": band_path.stat().st_size,
                        "sha256": _hash(band_path)},
            "rpc_tiff": {"path": str(rpc), "bytes": rpc.stat().st_size,
                         "sha256": _hash(rpc)},
        },
        "correctness": {
            "safe_level": product.level, "safe_crs_epsg": product.crs.to_epsg(),
            "present_bands": [band.name for band in product.bands if band.present],
            "missing_band_count": len(product.missing_spectral_assets),
            "b02_shape": [info.height, info.width], "b02_precision_bits": precision,
            "rpc_sample_count": reference_bounds["sample_count"],
            "cugeo_raster_rpc_shape": list(proposed.shape),
            "gdal_rpc_shape": reference_bounds["shape"],
            "cugeo_raster_rpc_bounds": [west, south, east, north],
            "gdal_rpc_bounds": reference_bounds["bounds"],
            "auto_utm_crs_epsg": auto_plan.crs.to_epsg(),
            "auto_utm_shape": list(auto_plan.shape),
            "auto_utm_resolution": list(auto_plan.resolution),
        },
        "timings": {"safe": safe_timings, "jp2": jp2_timings,
                    "rpc": rpc_timings, "rpc_auto_utm": rpc_auto_timings},
    }
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
