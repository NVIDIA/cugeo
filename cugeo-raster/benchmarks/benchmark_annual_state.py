#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one annual-state mosaic lane with bounded scene-at-a-time tiles."""

from __future__ import annotations

from affine import Affine

import argparse
import contextlib
import hashlib
import json
import math
import pathlib
import resource
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def validate_manifest(path: pathlib.Path) -> tuple[dict[str, Any], pathlib.Path]:
    manifest = json.loads(path.read_text())
    if manifest.get("status") != "complete" or manifest.get("schema_version") != 1:
        raise RuntimeError("annual-state manifest is not a complete v1 corpus")
    root = path.parent
    complete_path = root / "COMPLETE"
    if not complete_path.is_file():
        raise RuntimeError("annual-state completion marker is missing")
    completion = json.loads(complete_path.read_text())
    if completion.get("manifest_sha256") != sha256_file(path):
        raise RuntimeError("annual-state completion marker does not match the manifest")
    for scene in manifest["scenes"]:
        for role in ("imagery", "qa"):
            candidate = root / scene[role]
            if not candidate.is_file() or sha256_file(candidate) != scene[f"{role}_sha256"]:
                raise RuntimeError(f"annual-state fixture hash mismatch: {candidate}")
    return manifest, root


@dataclass
class StageTimes:
    window_planning: float = 0.0
    read_decode: float = 0.0
    affine_mapping: float = 0.0
    qa: float = 0.0
    reduction: float = 0.0
    output_hash: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "window_planning": self.window_planning,
            "read_decode": self.read_decode,
            "affine_mapping": self.affine_mapping,
            "qa": self.qa,
            "reduction": self.reduction,
            "output_hash": self.output_hash,
        }


class CugeoRasterLane:
    name = "cugeo-raster-python"

    def __init__(
        self, root: pathlib.Path, manifest: dict[str, Any], cache_max_bytes: int
    ):
        import cugeo.raster as cugeo_raster

        self.cugeo_raster = cugeo_raster
        self.Window = cugeo_raster.windows.Window
        self.manifest = manifest
        self.images = [cugeo_raster.open(root / scene["imagery"]) for scene in manifest["scenes"]]
        self.qa = [cugeo_raster.open(root / scene["qa"]) for scene in manifest["scenes"]]
        self._composites: dict[tuple[int, int], Any] = {}
        self.maximum_state_bytes = 0

    def close(self) -> None:
        for dataset in self.images + self.qa:
            dataset.close()
        for composite in self._composites.values():
            composite.close()

    def _read_aligned(self, scene: int, window: Any, stages: StageTimes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        started = time.perf_counter()
        native_window = self.cugeo_raster.windows.Window(
            window.col_off, window.row_off, window.width, window.height
        )
        image = self.images[scene].read(
            window=native_window, out=np.empty((4, window.height, window.width), np.uint16),
        )
        quality = self.qa[scene].read(
            1, window=native_window, out=np.empty((window.height, window.width), np.uint16),
        )
        stages.read_decode += time.perf_counter() - started
        return image, quality, np.ones(quality.shape, dtype=bool)

    @staticmethod
    def _source_window(
        coefficients: list[float], x: int, y: int, width: int, height: int, size: int
    ) -> tuple[int, int, int, int]:
        c0, c1, c2, c3, c4, c5 = coefficients
        points = [
            (c0 + c1 * px + c2 * py, c3 + c4 * px + c5 * py)
            for px in (x, x + width)
            for py in (y, y + height)
        ]
        x0 = max(0, math.floor(min(value[0] for value in points)) - 1)
        y0 = max(0, math.floor(min(value[1] for value in points)) - 1)
        x1 = min(size, math.ceil(max(value[0] for value in points)) + 1)
        y1 = min(size, math.ceil(max(value[1] for value in points)) + 1)
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    def _read_affine(
        self, scene: int, window: Any, stages: StageTimes
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cugeo_raster = self.cugeo_raster
        size = self.manifest["recipe"]["size"]
        coefficients = self.manifest["scenes"][scene]["destination_to_source"]
        started = time.perf_counter()
        source_window = self._source_window(
            coefficients, window.col_off, window.row_off, window.width, window.height, size
        )
        stages.window_planning += time.perf_counter() - started
        started = time.perf_counter()
        sx, sy, sw, sh = source_window
        source_image = self.images[scene].read(
            window=source_window, out=np.empty((4, sh, sw), np.uint16),
        )
        source_qa = self.qa[scene].read(
            1, window=source_window, out=np.empty((sh, sw), np.uint16),
        )
        stages.read_decode += time.perf_counter() - started
        c0, c1, c2, c3, c4, c5 = coefficients
        local = (
            c0 + c1 * window.col_off + c2 * window.row_off - sx,
            c1,
            c2,
            c3 + c4 * window.col_off + c5 * window.row_off - sy,
            c4,
            c5,
        )
        started = time.perf_counter()
        image_warp = cugeo_raster.lowlevel.AffineWarp(
            (4, sh, sw),
            (4, window.height, window.width),
            np.uint16,
            Affine.from_gdal(*local),
            resampling=cugeo_raster.enums.Resampling.nearest,
            output_fill=0,
        )
        qa_warp = cugeo_raster.lowlevel.AffineWarp(
            (sh, sw),
            (window.height, window.width),
            np.uint16,
            Affine.from_gdal(*local),
            resampling=cugeo_raster.enums.Resampling.nearest,
            output_fill=7,
        )
        try:
            image, image_valid, _ = image_warp.warp(source_image, return_status=True)
            quality, qa_valid, _ = qa_warp.warp(source_qa, return_status=True)
        finally:
            image_warp.close()
            qa_warp.close()
        stages.affine_mapping += time.perf_counter() - started
        return image, quality, image_valid & qa_valid

    def tile(
        self, window: Any, stages: StageTimes
    ) -> dict[str, np.ndarray]:
        shape = (window.height, window.width)
        composite = self._composites.get(shape)
        if composite is None:
            composite = self.cugeo_raster.TemporalComposite(
                shape,
                bands=4,
                dtype=np.uint16,
                reducer=self.cugeo_raster.Reducer.last_valid(fill=65535, provenance=True),
            )
            self._composites[shape] = composite
            self.maximum_state_bytes = max(
                self.maximum_state_bytes, composite.state_bytes()
            )
        started = time.perf_counter()
        session = composite.host_session()
        stages.reduction += time.perf_counter() - started
        with session:
            for ordinal, scene in enumerate(self.manifest["scenes"]):
                if self.manifest["recipe"]["geometry"] == "aligned":
                    image, quality, geometry_valid = self._read_aligned(ordinal, window, stages)
                else:
                    image, quality, geometry_valid = self._read_affine(ordinal, window, stages)
                started = time.perf_counter()
                valid = geometry_valid & ((quality & np.uint16(7)) == 0)
                stages.qa += time.perf_counter() - started
                started = time.perf_counter()
                session.accumulate(
                    image,
                    validity=valid,
                    scene_id=scene["scene_id"],
                    timestamp=scene["timestamp_seconds"],
                    ordinal=ordinal,
                )
                stages.reduction += time.perf_counter() - started
            started = time.perf_counter()
            result = session.finalize()
            stages.reduction += time.perf_counter() - started
        return {
            "mosaic": result.data.transpose(1, 2, 0),
            "validity": result.validity,
            "status": result.status,
            "count": result.count,
            "scene_id": result.scene_id,
            "timestamp": result.timestamp,
            "scene_ordinal": result.scene_ordinal,
        }


class RasterioLane:
    name = "rasterio-numpy-streaming"

    def __init__(
        self, root: pathlib.Path, manifest: dict[str, Any], cache_max_bytes: int
    ):
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.vrt import WarpedVRT

        self.rasterio = rasterio
        self.Window = rasterio.windows.Window
        self._environment = rasterio.Env(GDAL_CACHEMAX=cache_max_bytes)
        self._environment.__enter__()
        self.manifest = manifest
        self.images = [rasterio.open(root / scene["imagery"]) for scene in manifest["scenes"]]
        self.qa = [rasterio.open(root / scene["qa"]) for scene in manifest["scenes"]]
        self._owners = self.images + self.qa
        if manifest["recipe"]["geometry"] == "affine":
            base = rasterio.Affine.from_gdal(*manifest["recipe"]["base_transform"])
            size = manifest["recipe"]["size"]
            self.images = [
                WarpedVRT(dataset, crs="EPSG:5070", transform=base, width=size, height=size, resampling=Resampling.nearest)
                for dataset in self.images
            ]
            self.qa = [
                WarpedVRT(
                    dataset,
                    crs="EPSG:5070",
                    transform=base,
                    width=size,
                    height=size,
                    resampling=Resampling.nearest,
                    nodata=7,
                )
                for dataset in self.qa
            ]

    def close(self) -> None:
        for dataset in self.images + self.qa + self._owners:
            with contextlib.suppress(Exception):
                dataset.close()
        self._environment.__exit__(None, None, None)

    def tile(self, window: Any, stages: StageTimes) -> dict[str, np.ndarray]:
        rio_window = self.rasterio.windows.Window(window.col_off, window.row_off, window.width, window.height)
        output = np.full((window.height, window.width, 4), 65535, dtype=np.uint16)
        validity = np.zeros((window.height, window.width), dtype=bool)
        count = np.zeros((window.height, window.width), dtype=np.uint64)
        scene_id = np.full(validity.shape, np.iinfo(np.uint64).max, dtype=np.uint64)
        timestamp = np.full(validity.shape, np.iinfo(np.int64).min, dtype=np.int64)
        ordinal_output = np.full(validity.shape, np.iinfo(np.uint64).max, dtype=np.uint64)
        for ordinal, scene in enumerate(self.manifest["scenes"]):
            started = time.perf_counter()
            image = np.moveaxis(self.images[ordinal].read(window=rio_window), 0, -1)
            quality = self.qa[ordinal].read(1, window=rio_window)
            stages.read_decode += time.perf_counter() - started
            started = time.perf_counter()
            valid = (quality & np.uint16(7)) == 0
            stages.qa += time.perf_counter() - started
            started = time.perf_counter()
            count += valid
            output[valid] = image[valid]
            validity |= valid
            scene_id[valid] = scene["scene_id"]
            timestamp[valid] = scene["timestamp_seconds"]
            ordinal_output[valid] = ordinal
            stages.reduction += time.perf_counter() - started
        status = np.where(validity, 0, 1).astype(np.uint8)
        return {
            "mosaic": output,
            "validity": np.packbits(validity, bitorder="little"),
            "status": status,
            "count": count,
            "scene_id": scene_id,
            "timestamp": timestamp,
            "scene_ordinal": ordinal_output,
        }


def run_iteration(lane: Any, manifest: dict[str, Any], tile_size: int) -> dict[str, Any]:
    size = manifest["recipe"]["size"]
    stages = StageTimes()
    hashes = {name: hashlib.sha256() for name in ("mosaic", "validity", "status", "count", "provenance")}
    valid_pixels = 0
    started_total = time.perf_counter()
    for y in range(0, size, tile_size):
        height = min(tile_size, size - y)
        for x in range(0, size, tile_size):
            width = min(tile_size, size - x)
            window = lane.Window(x, y, width, height)
            products = lane.tile(window, stages)
            started = time.perf_counter()
            for name in ("mosaic", "validity", "status", "count"):
                hashes[name].update(memoryview(np.ascontiguousarray(products[name])).cast("B"))
            for name in ("scene_id", "timestamp", "scene_ordinal"):
                hashes["provenance"].update(memoryview(np.ascontiguousarray(products[name])).cast("B"))
            valid_pixels += int(np.count_nonzero(products["status"] == 0))
            stages.output_hash += time.perf_counter() - started
    return {
        "total_seconds": time.perf_counter() - started_total,
        "stages_seconds": stages.as_dict(),
        "hashes": {name: digest.hexdigest() for name, digest in hashes.items()},
        "valid_pixels": valid_pixels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=pathlib.Path)
    parser.add_argument("--backend", choices=("cugeo-raster", "rasterio"), required=True)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--gdal-cache-max-bytes", type=int, default=256 * 1024**2)
    arguments = parser.parse_args()
    if (
        arguments.tile_size < 1
        or arguments.warmup < 0
        or arguments.iterations < 1
        or arguments.gdal_cache_max_bytes < 0
    ):
        parser.error("tile size and iterations must be positive; warmup must be nonnegative")
    manifest, root = validate_manifest(arguments.manifest.resolve())
    opened = time.perf_counter()
    lane_type = CugeoRasterLane if arguments.backend == "cugeo-raster" else RasterioLane
    lane = lane_type(root, manifest, arguments.gdal_cache_max_bytes)
    open_seconds = time.perf_counter() - opened
    try:
        cold_result = run_iteration(lane, manifest, arguments.tile_size)
        for _ in range(max(0, arguments.warmup - 1)):
            run_iteration(lane, manifest, arguments.tile_size)
        results = [run_iteration(lane, manifest, arguments.tile_size) for _ in range(arguments.iterations)]
    finally:
        lane.close()
    first_hashes = results[0]["hashes"]
    if cold_result["hashes"] != first_hashes or any(
        result["hashes"] != first_hashes for result in results[1:]
    ):
        raise RuntimeError("annual-state output changed between repetitions")
    totals = [result["total_seconds"] for result in results]
    stage_names = results[0]["stages_seconds"]
    stage_samples = {
        name: [result["stages_seconds"][name] for result in results]
        for name in stage_names
    }
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_multiplier = 1024 if sys.platform.startswith("linux") else 1
    size = manifest["recipe"]["size"]
    edge = min(arguments.tile_size, size)
    if arguments.backend == "cugeo-raster":
        # Native state owns all output products; add one imagery/QA source ROI
        # and the two transient Boolean validity arrays, including affine halo.
        planned_tile_bytes = lane.maximum_state_bytes + (edge + 2) ** 2 * 14
    else:
        # NumPy outputs/provenance, one imagery/QA candidate, and transient
        # validity/indexing arrays. GDAL cache is reported separately below.
        planned_tile_bytes = edge * edge * 56
    print(
        json.dumps(
            {
                "schema_version": 1,
                "role": "annual-state-mosaic-lane",
                "status": "passed",
                "backend": lane.name,
                "fixture": {
                    "manifest": str(arguments.manifest.resolve()),
                    "manifest_sha256": sha256_file(arguments.manifest.resolve()),
                    "recipe": manifest["recipe"],
                    "actual_bytes": manifest["actual_bytes"],
                },
                "workload": {
                    "reducer": "last-valid",
                    "qa_invalid_bits": 7,
                    "tile_size": arguments.tile_size,
                    "scene_count": len(manifest["scenes"]),
                    "output_products": ["mosaic", "validity", "status", "count", "scene_id", "timestamp", "scene_ordinal"],
                    "scene_cube": False,
                    "gdal_cache_max_bytes": (
                        arguments.gdal_cache_max_bytes
                        if arguments.backend == "rasterio"
                        else None
                    ),
                },
                "correctness": {"hashes": first_hashes, "valid_pixels": results[0]["valid_pixels"]},
                "timing": {
                    "clock": "time.perf_counter host monotonic",
                    "open_metadata_seconds": open_seconds,
                    "cold_wall_seconds": cold_result["total_seconds"],
                    "warmups": arguments.warmup,
                    "iterations": arguments.iterations,
                    "total_seconds": totals,
                    "median_seconds": statistics.median(totals),
                    "p10_seconds": percentile(totals, 0.10),
                    "p90_seconds": percentile(totals, 0.90),
                    "stage_samples_seconds": stage_samples,
                    "boundary": "pre-opened scene sources through tiled reads, explicit QA reduction, and incremental output hashes",
                },
                "memory": {
                    "planned_tile_live_bytes": planned_tile_bytes,
                    "configured_library_cache_bytes": (
                        arguments.gdal_cache_max_bytes
                        if arguments.backend == "rasterio"
                        else 0
                    ),
                    "peak_rss_bytes": usage.ru_maxrss * rss_multiplier,
                    "known_exclusions": [
                        "allocator-retained memory",
                        "filesystem page cache",
                    ],
                },
                "bytes": {
                    "logical_input_bytes": size * size * len(manifest["scenes"]) * 10,
                    "logical_output_bytes": size * size * (8 + 1 + 1 + 8 + 8 + 8 + 8),
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
