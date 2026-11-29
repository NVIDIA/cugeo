#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed live direct-cuFile TIFF-tile qualification."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import statistics
import sys
import time


SCHEMA = "cugeo.raster.tiff-gds-qualification/v1"


class EnvironmentUnavailable(RuntimeError):
    pass


class CorrectnessFailure(RuntimeError):
    pass


def _dependencies():
    try:
        import cupy as cp
    except ImportError as error:
        raise EnvironmentUnavailable(f"missing CuPy: {error}") from error
    try:
        import numpy as np
    except ImportError as error:
        raise EnvironmentUnavailable(f"missing NumPy: {error}") from error
    try:
        from osgeo import gdal
    except ImportError as error:
        raise EnvironmentUnavailable(f"missing GDAL Python oracle: {error}") from error
    try:
        import cugeo.raster as cugeo_raster
    except ImportError as error:
        raise EnvironmentUnavailable(f"missing installed cugeo-raster wheel: {error}") from error
    return cp, np, gdal, cugeo_raster


def _environment_failure(error: Exception) -> bool:
    message = str(error)
    return any(
        fragment in message
        for fragment in (
            "require the gds feature on Linux",
            "CUDA unavailable:",
            "cuFile driver allow_compat_mode is enabled",
            "cuFile compatibility/POSIX routing is enabled",
            "cuFile statistics level 3 must already be active",
            "O_DIRECT transport unavailable",
            "descriptor is not O_DIRECT",
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("tile_x", type=int)
    parser.add_argument("tile_y", type=int)
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    cp, np, gdal, cugeo_raster = _dependencies()
    opened = time.perf_counter_ns()
    with cugeo_raster.open(args.path) as dataset:
        image = dataset.metadata.images[0]
        window = cugeo_raster.windows.Window(
            args.tile_x * image.block_width,
            args.tile_y * image.block_height,
            image.block_width,
            image.block_height,
        )
        dtype = np.dtype(image.dtype.value)
        nbytes = image.block_width * image.block_height * image.bands * dtype.itemsize
        storage = cp.empty(nbytes + 4095, dtype=cp.uint8)
        offset = (-int(storage.data.ptr)) % 4096
        output = storage[offset : offset + nbytes].view(dtype).reshape(
            image.block_height, image.block_width, image.bands
        )
        # Complete allocation work before publishing the API's enforceable
        # null-producer-stream precondition. This preparation sync is not part
        # of any measured read.
        cp.cuda.get_current_stream().synchronize()

        class QuiescentCudaView:
            def __init__(self, owner):
                self.owner = owner
                interface = dict(owner.__cuda_array_interface__)
                interface["stream"] = None
                self.__cuda_array_interface__ = interface

        quiescent_output = QuiescentCudaView(output)
        oracle_dataset = gdal.Open(str(args.path), gdal.GA_ReadOnly)
        if oracle_dataset is None:
            raise RuntimeError("GDAL failed to open the TIFF oracle")
        x, y, width, height = window.flatten()
        oracle = oracle_dataset.ReadAsArray(x, y, width, height)
        if oracle is None:
            raise RuntimeError("GDAL failed to read the requested oracle tile")
        if image.bands == 1:
            oracle = oracle.reshape(height, width, 1)
        else:
            oracle = oracle.transpose(1, 2, 0)
        preparation_ns = time.perf_counter_ns() - opened

        def read_and_validate():
            result = cugeo_raster.io.gds.read_tile_into(dataset, quiescent_output, window=window)
            actual = cp.asnumpy(output)
            if not np.array_equal(actual, oracle):
                raise CorrectnessFailure(
                    "direct-cuFile output differs from the GDAL oracle"
                )
            return result

        try:
            cold = read_and_validate()
            samples = []
            result = cold
            for _ in range(args.samples):
                started = time.perf_counter_ns()
                result = cugeo_raster.io.gds.read_tile_into(dataset, quiescent_output, window=window)
                samples.append(time.perf_counter_ns() - started)
                actual = cp.asnumpy(output)
                if not np.array_equal(actual, oracle):
                    raise CorrectnessFailure(
                        "a measured direct-cuFile read differs from the GDAL oracle"
                    )
        except cugeo_raster.CugeoRasterError as error:
            if _environment_failure(error):
                raise EnvironmentUnavailable(str(error)) from error
            raise

    packet = {
        "schema": SCHEMA,
        "status": "qualified-local-cell",
        "input": {"path": str(args.path.resolve()), "window": list(window.flatten())},
        "preparation_ns": preparation_ns,
        "cold_execution_ns": cold.receipt.execution_time_ns,
        "warm_execution_ns": {
            "samples": samples,
            "median": int(statistics.median(samples)),
            "minimum": min(samples),
            "maximum": max(samples),
        },
        "receipt": dataclasses.asdict(result.receipt),
        "correctness": {
            "oracle": "GDAL RasterIO",
            "exact": True,
            "validated_reads": args.samples + 1,
            "validation_device_to_host_bytes": int(nbytes * (args.samples + 1)),
        },
        "limitations": [
            "one complete aligned uncompressed contiguous tile",
            "native-endian BlackIsZero/RGB uint8, uint16, or float32 packed BIP only",
            "synchronous cuFileRead with one explicit host wait per read",
            "one unmeasured caller-side stream sync establishes a null CAI producer stream",
            "cuFile level-3 statistics must already be active",
            "no automatic route or fallback",
            "foreign cuFile memory is unknown",
        ],
    }
    print(json.dumps(packet, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except EnvironmentUnavailable as error:
        status, exit_code, reason = "unavailable", 2, str(error)
    except CorrectnessFailure as error:
        status, exit_code, reason = "failed", 1, str(error)
    except Exception as error:
        status, exit_code, reason = "error", 1, str(error)
    print(
        json.dumps(
            {"schema": SCHEMA, "status": status, "reason": reason},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    raise SystemExit(exit_code)
