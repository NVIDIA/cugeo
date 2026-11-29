#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NumPy baselines for cugeo-raster's generated temporal-composite contract."""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from typing import Any

import numpy as np


FIXTURE_SEED = 0x4355524153544552
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3


def fnv1a(value: np.ndarray) -> str:
    result = FNV_OFFSET
    for byte in memoryview(np.ascontiguousarray(value)).cast("B"):
        result ^= byte
        result = (result * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return f"{result:016x}"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def effective_validity(pixels: np.ndarray, scene: int) -> np.ndarray:
    selector = pixels + scene * 13
    return (selector % 31 != 0) & (selector % 113 != 0) & (selector % 47 != 0)


class StreamingComposite:
    def __init__(self, reducer: str, pixels: int, bands: int):
        self.reducer = reducer
        self.pixels = pixels
        self.input_bands = bands
        self.output_bands = 1 if reducer == "quantile" else bands
        self.pixel_indices = np.arange(pixels, dtype=np.uint64)
        self.base = (
            self.pixel_indices[:, None] * np.uint64(17)
            + np.arange(bands, dtype=np.uint64)[None, :] * np.uint64(97)
            + np.uint64(FIXTURE_SEED)
        )
        self.candidate = np.empty((pixels, bands), dtype=np.float64)

    def generate(self, scene: int) -> tuple[np.ndarray, np.ndarray]:
        np.add(self.base, np.uint64(scene * 29), out=self.base)
        np.remainder(self.base, np.uint64(65_521), out=self.base)
        np.copyto(self.candidate, self.base, casting="unsafe")
        # Restore the immutable base without allocating a time x pixel cube.
        self.base[:] = (
            self.pixel_indices[:, None] * np.uint64(17)
            + np.arange(self.input_bands, dtype=np.uint64)[None, :] * np.uint64(97)
            + np.uint64(FIXTURE_SEED)
        )
        return self.candidate, effective_validity(self.pixel_indices, scene)

    def run(self, scenes: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        count = np.zeros(self.pixels, dtype=np.uint64)
        validity = np.zeros(self.pixels, dtype=bool)
        generation_seconds = 0.0
        compute_seconds = 0.0
        if self.reducer == "first":
            output = np.zeros((self.pixels, self.output_bands), dtype=np.float64)
            scene_id = np.full(self.pixels, np.iinfo(np.uint64).max, dtype=np.uint64)
            timestamp = np.full(self.pixels, np.iinfo(np.int64).min, dtype=np.int64)
            ordinal = np.full(self.pixels, np.iinfo(np.uint64).max, dtype=np.uint64)
        elif self.reducer == "mean":
            output = np.zeros((self.pixels, self.output_bands), dtype=np.float64)
            total = np.zeros_like(output)
            scene_id = timestamp = ordinal = None
        else:
            # A commonly used exact lower-quantile baseline needs a materialized
            # stack; this bounded streaming class intentionally does not fake one.
            raise RuntimeError("NumPy has no comparable bounded exact-quantile primitive")

        driver_started = time.perf_counter()
        for scene in range(scenes):
            started = time.perf_counter()
            candidate, valid = self.generate(scene)
            generation_seconds += time.perf_counter() - started
            started = time.perf_counter()
            count += valid
            if self.reducer == "first":
                selected = valid & ~validity
                output[selected] = candidate[selected]
                scene_id[selected] = 1_000 + scene
                timestamp[selected] = 1_700_000_000 + scene * 86_400
                ordinal[selected] = scene
                validity |= valid
            else:
                total[valid] += candidate[valid]
                validity |= valid
            compute_seconds += time.perf_counter() - started
        started = time.perf_counter()
        if self.reducer == "mean":
            np.divide(total, count[:, None], out=output, where=validity[:, None])
            np.rint(output, out=output)
        status = np.where(validity, 0, 1).astype(np.uint8)
        bitmap = np.packbits(validity, bitorder="little")
        compute_seconds += time.perf_counter() - started
        products = {
            "pixels": output,
            "validity": bitmap,
            "status": status,
            "count": count,
        }
        if scene_id is not None:
            products |= {
                "scene_id": scene_id,
                "timestamp": timestamp,
                "scene_ordinal": ordinal,
            }
        return products, {
            "driver_total_seconds": time.perf_counter() - driver_started,
            "fixture_regeneration_seconds": generation_seconds,
            "library_compute_total_seconds": compute_seconds,
        }


class MaterializedComposite:
    def __init__(self, reducer: str, pixels: int, bands: int, scenes: int):
        self.reducer = reducer
        self.pixels = pixels
        self.input_bands = bands
        self.output_bands = 1 if reducer == "quantile" else bands
        scene_index = np.arange(scenes, dtype=np.uint64)[:, None, None]
        pixel_index = np.arange(pixels, dtype=np.uint64)[None, :, None]
        band_index = np.arange(bands, dtype=np.uint64)[None, None, :]
        self.values = (
            (
                pixel_index * np.uint64(17)
                + band_index * np.uint64(97)
                + scene_index * np.uint64(29)
                + np.uint64(FIXTURE_SEED)
            )
            % np.uint64(65_521)
        ).astype(np.float64)
        selector = np.arange(pixels, dtype=np.uint64)[None, :] + np.arange(
            scenes, dtype=np.uint64
        )[:, None] * np.uint64(13)
        self.valid = (
            (selector % 31 != 0)
            & (selector % 113 != 0)
            & (selector % 47 != 0)
        )

    def run(self, scenes: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        started = time.perf_counter()
        count = self.valid.sum(axis=0, dtype=np.uint64)
        validity = count != 0
        if self.reducer == "first":
            selected = self.valid.argmax(axis=0)
            output = self.values[selected, np.arange(self.pixels), :].copy()
            output[~validity] = 0
            scene_id = (1_000 + selected).astype(np.uint64)
            timestamp = (1_700_000_000 + selected.astype(np.int64) * 86_400).astype(np.int64)
            ordinal = selected.astype(np.uint64)
            scene_id[~validity] = np.iinfo(np.uint64).max
            timestamp[~validity] = np.iinfo(np.int64).min
            ordinal[~validity] = np.iinfo(np.uint64).max
        elif self.reducer == "mean":
            output = np.zeros((self.pixels, self.input_bands), dtype=np.float64)
            np.sum(
                self.values,
                axis=0,
                dtype=np.float64,
                out=output,
                where=self.valid[:, :, None],
            )
            np.divide(output, count[:, None], out=output, where=validity[:, None])
            np.rint(output, out=output)
            scene_id = timestamp = ordinal = None
        else:
            scalar = self.values[:, :, 0].copy()
            scalar[~self.valid] = 65_536.0
            scalar.sort(axis=0)
            # count is unsigned, so subtracting before clamping wraps empty
            # pixels to UINT64_MAX.  Select rank zero for those pixels and
            # overwrite them with the invalid output below.
            rank = np.where(validity, (count - 1) // 2, 0)
            output = np.take_along_axis(
                scalar, rank[None, :].astype(np.intp), axis=0
            ).reshape(self.pixels, 1)
            output[~validity] = 0
            scene_id = timestamp = ordinal = None
        status = np.where(validity, 0, 1).astype(np.uint8)
        bitmap = np.packbits(validity, bitorder="little")
        compute = time.perf_counter() - started
        products = {
            "pixels": output,
            "validity": bitmap,
            "status": status,
            "count": count,
        }
        if scene_id is not None:
            products |= {
                "scene_id": scene_id,
                "timestamp": timestamp,
                "scene_ordinal": ordinal,
            }
        return products, {
            "driver_total_seconds": compute,
            "fixture_regeneration_seconds": 0.0,
            "library_compute_total_seconds": compute,
        }


def hashes(products: dict[str, np.ndarray]) -> dict[str, str | None]:
    return {
        name: fnv1a(products[name]) if name in products else None
        for name in (
            "pixels",
            "validity",
            "status",
            "count",
            "scene_id",
            "timestamp",
            "scene_ordinal",
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reducer", choices=("first", "mean", "quantile"), required=True)
    parser.add_argument("--algorithm", choices=("streaming", "materialized"), required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--bands", type=int, required=True)
    parser.add_argument("--scenes", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--materialized-byte-limit", type=int, default=8 * 1024**3)
    arguments = parser.parse_args()
    if min(arguments.width, arguments.height, arguments.bands, arguments.scenes, arguments.iterations) < 1:
        parser.error("shape, scenes, and iterations must be positive")
    pixels = arguments.width * arguments.height
    predicted_cube_bytes = arguments.scenes * pixels * arguments.bands * 8
    predicted_validity_bytes = arguments.scenes * pixels
    if arguments.algorithm == "materialized" and predicted_cube_bytes + predicted_validity_bytes > arguments.materialized_byte_limit:
        print(
            json.dumps(
                {
                    "status": "capacity-rejected",
                    "predicted_materialized_bytes": predicted_cube_bytes + predicted_validity_bytes,
                    "limit_bytes": arguments.materialized_byte_limit,
                }
            )
        )
        return
    factory: Any = StreamingComposite if arguments.algorithm == "streaming" else MaterializedComposite
    construction_started = time.perf_counter()
    constructed = factory(arguments.reducer, pixels, arguments.bands, *(
        (arguments.scenes,) if factory is MaterializedComposite else ()
    ))
    construction_seconds = time.perf_counter() - construction_started
    cold_products, cold_timing = constructed.run(arguments.scenes)
    for _ in range(max(0, arguments.warmup - 1)):
        constructed.run(arguments.scenes)
    timings = []
    products = None
    for _ in range(arguments.iterations):
        products, timing = constructed.run(arguments.scenes)
        timings.append(timing)
    assert products is not None
    if hashes(cold_products) != hashes(products):
        raise RuntimeError("cold and warm composite outputs differ")
    compute = [value["library_compute_total_seconds"] for value in timings]
    driver = [value["driver_total_seconds"] for value in timings]
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_multiplier = 1024 if sys.platform.startswith("linux") else 1
    report = {
        "schema_version": 1,
        "status": "passed",
        "backend": "numpy",
        "numpy_version": np.__version__,
        "algorithm": arguments.algorithm,
        "reducer": arguments.reducer,
        "shape": [arguments.height, arguments.width, arguments.bands],
        "scenes": arguments.scenes,
        "semantic_identity": "cugeo-raster generated composite fixture v1",
        "timing": {
            "boundary": (
                "streaming driver total includes per-scene fixture regeneration; "
                "materialized compute excludes the separately reported cube construction"
            ),
            "setup_or_materialization_seconds": construction_seconds,
            "cold_library_compute_seconds": cold_timing["library_compute_total_seconds"],
            "cold_driver_total_seconds": cold_timing["driver_total_seconds"],
            "warmup": arguments.warmup,
            "iterations": arguments.iterations,
            "library_compute_seconds": compute,
            "library_compute_median_seconds": statistics.median(compute),
            "library_compute_p95_seconds": percentile(compute, 0.95),
            "driver_total_seconds": driver,
            "driver_total_median_seconds": statistics.median(driver),
        },
        "memory": {
            "predicted_materialized_cube_bytes": predicted_cube_bytes,
            "predicted_materialized_validity_bytes": predicted_validity_bytes,
            "process_peak_rss_bytes": usage.ru_maxrss * rss_multiplier,
        },
        "correctness": {"algorithm": "fnv1a64-le-v1", "hashes": hashes(products)},
    }
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
