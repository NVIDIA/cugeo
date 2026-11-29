#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched cugeo-raster/NumPy host affine correctness and timing study."""

from __future__ import annotations

from affine import Affine

import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
from typing import Any

import numpy as np

import cugeo.raster


TRANSFORMS = {
    "identity": lambda width, height: (0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    "integer-translation": lambda width, height: (1.0, 1.0, 0.0, 1.0, 0.0, 1.0),
    "fractional-translation": lambda width, height: (0.25, 1.0, 0.0, 0.25, 0.0, 1.0),
    "scale": lambda width, height: (0.0, 0.875, 0.0, 0.0, 0.0, 0.875),
    "rotation-shear": lambda width, height: (
        width * 0.02,
        0.98,
        0.02,
        height * 0.02,
        -0.02,
        0.98,
    ),
}


def parse_csv(value: str) -> list[str]:
    return [part for part in value.split(",") if part]


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def reference(
    source: np.ndarray,
    coefficients: tuple[float, ...],
    interpolation: str,
    fill: int | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = source.shape[:2]
    bands = 1 if source.ndim == 2 else source.shape[2]
    yy, xx = np.indices((height, width), dtype=np.float64)
    corner_x = xx + 0.5
    corner_y = yy + 0.5
    c0, c1, c2, c3, c4, c5 = coefficients
    mapped_x = c0 + c1 * corner_x + c2 * corner_y
    mapped_y = c3 + c4 * corner_x + c5 * corner_y
    destination = np.full(source.shape, fill, dtype=source.dtype)
    status = np.ones((height, width), dtype=np.uint8)
    if interpolation == "nearest":
        ix = np.floor(mapped_x).astype(np.int64)
        iy = np.floor(mapped_y).astype(np.int64)
        valid = (ix >= 0) & (iy >= 0) & (ix < width) & (iy < height)
        if bands == 1:
            destination[valid] = source[iy[valid], ix[valid]]
        else:
            destination[valid] = source[iy[valid], ix[valid], :]
    else:
        index_x = mapped_x - 0.5
        index_y = mapped_y - 0.5
        x0 = np.floor(index_x).astype(np.int64)
        y0 = np.floor(index_y).astype(np.int64)
        wx = index_x - x0
        wy = index_y - y0
        x1 = x0 + (wx != 0)
        y1 = y0 + (wy != 0)
        valid = (
            (index_x >= 0)
            & (index_y >= 0)
            & (index_x <= width - 1)
            & (index_y <= height - 1)
            & (x1 < width)
            & (y1 < height)
        )
        indices = np.nonzero(valid)
        vx0, vy0 = x0[indices], y0[indices]
        vx1, vy1 = x1[indices], y1[indices]
        vwx, vwy = wx[indices], wy[indices]
        if bands == 1:
            values = (
                source[vy0, vx0] * (1 - vwx) * (1 - vwy)
                + source[vy0, vx1] * vwx * (1 - vwy)
                + source[vy1, vx0] * (1 - vwx) * vwy
                + source[vy1, vx1] * vwx * vwy
            )
        else:
            values = (
                source[vy0, vx0, :] * (1 - vwx[:, None]) * (1 - vwy[:, None])
                + source[vy0, vx1, :] * vwx[:, None] * (1 - vwy[:, None])
                + source[vy1, vx0, :] * (1 - vwx[:, None]) * vwy[:, None]
                + source[vy1, vx1, :] * vwx[:, None] * vwy[:, None]
            )
        destination[valid] = np.rint(values).astype(source.dtype)
    status[valid] = 0
    return destination, valid, status


def summarize(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "samples_seconds": samples,
        "median_seconds": statistics.median(samples),
        "minimum_seconds": ordered[0],
        "maximum_seconds": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--bands", type=int, default=3)
    parser.add_argument("--dtype", choices=("uint8", "uint16", "float32"), default="uint16")
    parser.add_argument("--cases", default="identity,integer-translation,fractional-translation,scale,rotation-shear")
    parser.add_argument("--interpolation", default="nearest,bilinear")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260914)
    arguments = parser.parse_args()
    if min(arguments.width, arguments.height, arguments.bands, arguments.iterations) < 1 or arguments.warmup < 0:
        parser.error("shape and iterations must be positive; warmup must be nonnegative")
    cases = parse_csv(arguments.cases)
    interpolations = parse_csv(arguments.interpolation)
    if not set(cases) <= set(TRANSFORMS):
        parser.error(f"cases must be selected from {sorted(TRANSFORMS)}")
    if not set(interpolations) <= {"nearest", "bilinear"}:
        parser.error("interpolation must be nearest and/or bilinear")
    rng = np.random.default_rng(arguments.seed)
    dtype = np.dtype(arguments.dtype)
    shape = (arguments.height, arguments.width, arguments.bands)
    if dtype.kind in "ui":
        source = rng.integers(0, min(np.iinfo(dtype).max + 1, 65536), size=shape, dtype=dtype)
        fill: int | float = int(np.iinfo(dtype).max)
    else:
        source = rng.standard_normal(shape, dtype=np.float32)
        fill = -9999.0
    source_chw = source.transpose(2, 0, 1)
    results = []
    for case in cases:
        coefficients = tuple(TRANSFORMS[case](arguments.width, arguments.height))
        for interpolation in interpolations:
            plan_started = time.perf_counter()
            warp = cugeo.raster.lowlevel.AffineWarp(
                source_chw.shape,
                source_chw.shape,
                dtype,
                Affine.from_gdal(*coefficients),
                resampling=cugeo.raster.enums.Resampling[interpolation],
                output_fill=fill,
            )
            plan_seconds = time.perf_counter() - plan_started
            destination = np.empty_like(source).transpose(2, 0, 1)
            expected_started = time.perf_counter()
            expected, expected_validity, expected_status = reference(
                source, coefficients, interpolation, fill
            )
            reference_construction_seconds = time.perf_counter() - expected_started
            cold_started = time.perf_counter()
            actual, validity, status = warp.warp_into(source_chw, destination, return_status=True)
            cugeo_raster_cold_seconds = time.perf_counter() - cold_started
            actual = actual.transpose(1, 2, 0)
            if dtype.kind in "ui":
                pixel_match = bool(
                    np.max(
                        np.abs(
                            actual.astype(np.int64) - expected.astype(np.int64)
                        )
                    )
                    <= (1 if interpolation == "bilinear" else 0)
                )
                tolerance = {"absolute_samples": 1 if interpolation == "bilinear" else 0}
            else:
                pixel_match = bool(np.allclose(actual, expected, rtol=1e-6, atol=1e-6))
                tolerance = {"absolute": 1e-6, "relative": 1e-6}
            if (
                not pixel_match
                or not np.array_equal(validity, expected_validity)
                or not np.array_equal(status, expected_status)
            ):
                raise RuntimeError(f"affine oracle mismatch for {case}/{interpolation}")
            for _ in range(arguments.warmup):
                warp.warp_into(source_chw, destination, return_status=True)
            cugeo_raster_samples = []
            for _ in range(arguments.iterations):
                started = time.perf_counter()
                warp.warp_into(source_chw, destination, return_status=True)
                cugeo_raster_samples.append(time.perf_counter() - started)
            numpy_samples = []
            for _ in range(arguments.iterations):
                started = time.perf_counter()
                reference(source, coefficients, interpolation, fill)
                numpy_samples.append(time.perf_counter() - started)
            results.extend(
                [
                    {
                        "status": "passed",
                        "backend": "cugeo-raster-host",
                        "case": case,
                        "interpolation": interpolation,
                        "coefficients": coefficients,
                        "plan_construction_seconds": plan_seconds,
                        "timing": summarize(cugeo_raster_samples),
                        "route": warp.explain(),
                        "correctness": {
                            "output_sha256": array_hash(actual),
                            "validity_sha256": array_hash(validity),
                            "status_sha256": array_hash(status),
                            "oracle": "independent vectorized NumPy pixel-center implementation",
                            "tolerance": tolerance,
                        },
                    },
                    {
                        "status": "passed",
                        "backend": "numpy-reference",
                        "case": case,
                        "interpolation": interpolation,
                        "coefficients": coefficients,
                        "plan_construction_seconds": reference_construction_seconds,
                        "timing": summarize(numpy_samples),
                        "route": {"compute": "NumPy vectorized reference"},
                        "correctness": {
                            "output_sha256": array_hash(expected),
                            "validity_sha256": array_hash(expected_validity),
                            "status_sha256": array_hash(expected_status),
                            "oracle": "self",
                            "tolerance": tolerance,
                        },
                    },
                ]
            )
            results[-2]["timing"]["cold_wall_seconds"] = cugeo_raster_cold_seconds
            results[-1]["timing"]["cold_wall_seconds"] = reference_construction_seconds
            warp.close()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_multiplier = 1024 if sys.platform.startswith("linux") else 1
    print(
        json.dumps(
            {
                "schema_version": 1,
                "role": "affine-host-matched-study",
                "status": "passed",
                "fixture": {
                    "recipe": "numpy default_rng packed BIP",
                    "seed": arguments.seed,
                    "shape": shape,
                    "dtype": arguments.dtype,
                    "sha256": array_hash(source),
                },
                "protocol": {
                    "warmups": arguments.warmup,
                    "iterations": arguments.iterations,
                    "timing_boundary": "reused plan and caller source/destination through completed host sample, validity, and status outputs",
                    "allocation_note": "cugeo-raster output data is reused; validity and status convenience arrays are allocated per call",
                },
                "memory": {
                    "source_bytes": source.nbytes,
                    "output_bytes": source.nbytes,
                    "peak_rss_bytes": usage.ru_maxrss * rss_multiplier,
                },
                "results": results,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
