#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract driver for direct Sentinel-2 JP2 decode plus CUDA affine."""

from __future__ import annotations

import argparse
import ctypes as ct
import dataclasses
import os
import pathlib
import time

import cugeo.raster

from _scorecard import (
    emit,
    failed,
    input_identity,
    new_scorecard,
    set_cupy_identity,
    set_input_profile,
    set_output,
    unavailable,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--band", default="B02", help="spectral band when source is a .SAFE directory")
    parser.add_argument(
        "--resolution",
        type=int,
        help="band resolution in metres when a SAFE references the band at several",
    )
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--scorecard")
    return parser.parse_args()


def _current_cuda_context() -> int:
    driver = ct.CDLL("libcuda.so.1")
    driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
    driver.cuCtxGetCurrent.restype = ct.c_int
    context = ct.c_void_p()
    status = driver.cuCtxGetCurrent(ct.byref(context))
    if status != 0 or not context.value:
        raise RuntimeError(
            f"CuPy did not establish a current CUDA context (driver status {status})"
        )
    return int(context.value)


def main() -> int:
    args = arguments()
    started = time.perf_counter_ns()
    card = new_scorecard(
        "sentinel2-jp2-affine",
        support="experimental",
        route="direct-nvjpeg2000+cugeo-raster-cuda-affine",
    )
    card["limitations"] = [
        "the demo runs no external GDAL correctness oracle",
        "direct decode is qualified on pinned L1C and L2A B02 inputs; retained exact scalar and managed-partition composed-affine evidence is limited to L1C",
        "codec scratch high-water/capacity remains unknown when nvJPEG2000 does not expose it",
        "legacy cudaMalloc/cudaHostAlloc calls may block the submitting host thread",
        "the nvImageCodec JPEG2000 comparator is never substituted as a fallback",
    ]
    try:
        if args.scale <= 0:
            raise ValueError("--scale must be positive")
        source_path = pathlib.Path(args.source)
        metadata_paths = []
        product_band = None
        if source_path.is_dir():
            with cugeo.raster.open(source_path) as product:
                product_band = product.open_band(
                    args.band, resolution_metres=args.resolution
                )
                root = pathlib.Path(product.path)
                level = product.level
            source_path = pathlib.Path(product_band.name)
            granule = source_path.relative_to(root).parts[1]
            metadata_paths = [
                root / f"MTD_MSI{level}.xml",
                root / "GRANULE" / granule / "MTD_TL.xml",
            ]
            card["limitations"].append(
                "SAFE selection opens one spectral band; product scale and offset are reported, not applied, and no mosaic is built"
            )
        card["identity"]["inputs"] = [input_identity(source_path, format_hint="jp2")]
        card["identity"]["inputs"].extend(
            input_identity(path, format_hint="sentinel2-safe-metadata")
            for path in metadata_paths
        )
        capabilities = cugeo.raster.diagnostics.capabilities()
        card["identity"]["native_capabilities"] = capabilities
        if not capabilities.get("nvjpeg2k", False):
            unavailable(card, "the installed wheel was built without direct nvJPEG2000")
            return 2
        try:
            import cupy as cp
        except ImportError:
            unavailable(card, "CuPy is required for the caller-owned device destination")
            return 2
        set_cupy_identity(card, cp)
        with product_band or cugeo.raster.open(source_path) as dataset:
            info = dataset.metadata.images[0]
            window = cugeo.raster.windows.Window(0, 0, info.width, info.height)
            set_input_profile(
                card["identity"]["inputs"][0], info, dataset=dataset, window=window
            )
            height = max(1, round(info.height * args.scale))
            width = max(1, round(info.width * args.scale))
            shape = (height, width) if info.bands == 1 else (height, width, info.bands)
            indexes = 1 if info.bands == 1 else None
            with cp.cuda.Stream(non_blocking=True) as stream:
                destination = cp.empty(shape, dtype=info.dtype.value)
                if destination.ndim == 3:
                    destination = destination.transpose(2, 0, 1)
                context = _current_cuda_context()
                before = time.perf_counter_ns()
                _, receipt = dataset.read(
                    indexes=indexes,
                    out=destination,
                    resampling=cugeo.raster.enums.Resampling.bilinear,
                    overview_policy="base",
                    backend="nvjpeg2k",
                    context=context,
                    stream=stream,
                    max_compressed_bytes=max(1, os.path.getsize(source_path)),
                    return_receipt=True,
                )
                completed = time.perf_counter_ns()
        card["native_receipts"]["read"] = dataclasses.asdict(receipt)
        card["timings_ns"]["cold_execution"] = completed - before
        # The synchronous facade waits before returning, but it does not expose
        # an isolated aggregate wait duration separate from I/O/decode/affine.
        card["timings_ns"]["synchronization"] = None
        card["transfers_bytes"].update(
            storage_to_host=receipt.storage_read_bytes,
            host_to_device=receipt.host_to_device_bytes,
            device_to_host=receipt.device_to_host_bytes,
            device_to_device=receipt.device_to_device_bytes,
        )
        card["memory_bytes"].update(
            retained_plan_requested=receipt.retained_host_bytes,
            reported_device=receipt.intermediate_device_capacity_bytes,
            reported_pinned_host=receipt.pinned_scratch_capacity_bytes,
            codec_scratch=receipt.device_scratch_high_water_bytes,
        )
        card["execution"].update(
            source_residency="storage+retained-compressed-host-snapshot",
            decoded_pixel_host_round_trip=(
                receipt.decoded_pixel_host_round_trip_bytes != 0
            ),
            synchronizations=[
                f"{receipt.wait_count} decode-plus-affine lane completion wait(s)"
            ],
        )
        set_output(card, destination, "cuda-device")
        card["status"] = "completed"
        card["message"] = "no fallback and no decoded-pixel host round trip"
        return 0
    except (cugeo.raster.UnsupportedError, ImportError) as error:
        unavailable(card, str(error))
        return 2
    except Exception as error:
        failed(card, error)
        return 1
    finally:
        total = time.perf_counter_ns() - started
        card["timings_ns"]["setup"] = total - (
            card["timings_ns"]["cold_execution"] or 0
        )
        card["timings_ns"]["total"] = total
        emit(card, args.scorecard)


if __name__ == "__main__":
    raise SystemExit(main())
