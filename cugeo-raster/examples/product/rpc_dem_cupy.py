#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orthorectify an RPC TIFF plus DEM into caller-owned CuPy output."""

from __future__ import annotations

import argparse
import dataclasses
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
    parser.add_argument("image")
    parser.add_argument("dem")
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument(
        "--transform",
        nargs=6,
        type=float,
        metavar=("C", "A", "B", "F", "D", "E"),
    )
    parser.add_argument("--crs", type=int, help="destination EPSG code; defaults to UTM planning")
    parser.add_argument("--resolution", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--height", type=float, default=0, help="ellipsoidal planning height in metres")
    parser.add_argument("--height-range", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument(
        "--terrain-vertical-reference", required=True, choices=("wgs84_ellipsoid",),
        help="declare the DEM heights as WGS84 ellipsoidal; no conversion is performed",
    )
    parser.add_argument("--scorecard")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    started = time.perf_counter_ns()
    card = new_scorecard(
        "rpc-dem-cupy",
        support="experimental",
        route="native-tiff-host-staged-cuda-orthorectify",
    )
    card["limitations"] = [
        "the ordinary NumPy and CuPy APIs are implemented; this script exercises the caller-owned CuPy route",
        "the practical CUDA file route is currently limited to uncompressed UInt16 C1 TIFF imagery",
        "native TIFF ROI decode occurs on host followed by an explicit H2D transfer",
        f"DEM heights are caller-declared {args.terrain_vertical_reference}; no vertical conversion is performed",
        "real-product promotion remains unavailable until a real sensor image with an RPC model is a qualified fixture",
        "this minimal demo does not run GDAL or Rasterio as an in-process oracle",
    ]
    try:
        if args.shape is not None and any(value <= 0 for value in args.shape):
            raise ValueError("--shape values must be positive")
        if (args.shape is None) != (args.transform is None):
            raise ValueError("--shape and --transform must be supplied together")
        if args.shape is not None and args.crs is None:
            raise ValueError("--crs is required with --shape and --transform")
        card["identity"]["inputs"] = [
            input_identity(args.image, format_hint="tiff-rpc-image"),
            input_identity(args.dem, format_hint="tiff-dem"),
        ]
        capabilities = cugeo.raster.diagnostics.capabilities()
        card["identity"]["native_capabilities"] = capabilities
        if not capabilities.get("orthorect_host", False) or not capabilities.get(
            "cuda", False
        ):
            card["support"] = "unavailable"
            unavailable(
                card, "the installed wheel was built without CUDA orthorectification"
            )
            return 2
        try:
            import cupy as cp
        except ImportError:
            card["support"] = "unavailable"
            unavailable(
                card, "CuPy is not installed; the wheel does not install CuPy implicitly"
            )
            return 2
        set_cupy_identity(card, cp)
        with cugeo.raster.open(args.image) as image, cugeo.raster.open(args.dem) as dem:
            image_info = image.metadata.images[0]
            dem_info = dem.metadata.images[0]
            set_input_profile(
                card["identity"]["inputs"][0],
                image_info,
                dataset=image,
                window=cugeo.raster.windows.Window(0, 0, image_info.width, image_info.height),
            )
            set_input_profile(
                card["identity"]["inputs"][1],
                dem_info,
                dataset=dem,
                window=cugeo.raster.windows.Window(0, 0, dem_info.width, dem_info.height),
            )
            if args.shape is None:
                proposal = cugeo.raster.plan_rpc_grid(
                    image,
                    destination_crs=args.crs,
                    resolution=tuple(args.resolution) if args.resolution else None,
                    height=args.height,
                    height_range=tuple(args.height_range) if args.height_range else None,
                )
                output_shape = proposal.shape
                destination_transform = proposal.transform
                destination_crs = proposal.crs.to_epsg()
                card["limitations"].append(
                    "grid planning samples RPC boundaries at declared heights; terrain-aware edge coverage is not guaranteed"
                )
            else:
                output_shape = tuple(args.shape)
                destination_transform = cugeo.raster.Affine.from_gdal(*args.transform)
                destination_crs = args.crs
            out = cp.empty(output_shape, dtype=image_info.dtype.value)
            with cp.cuda.Stream(non_blocking=True) as stream:
                before = time.perf_counter_ns()
                result = cugeo.raster.orthorectify(
                    image,
                    dem,
                    out=out,
                    destination_transform=destination_transform,
                    destination_crs=destination_crs,
                    terrain_vertical_reference=args.terrain_vertical_reference,
                    stream=stream.ptr,
                    return_status=True,
                    return_receipt=True,
                )
                elapsed = time.perf_counter_ns() - before
        receipt = result.receipt
        if receipt is None:
            raise RuntimeError("orthorectification did not return its requested receipt")
        card["native_receipts"]["orthorectification"] = dataclasses.asdict(receipt)
        card["execution"].update(
            source_residency="storage-and-host-staging",
            decoded_pixel_host_round_trip=True,
            synchronizations=["explicit CUDA stream drained before return"],
        )
        card["timings_ns"]["cold_execution"] = elapsed
        card["timings_ns"]["synchronization"] = None
        card["transfers_bytes"].update(
            storage_to_host=receipt.storage_read_bytes,
            host_to_device=receipt.host_to_device_bytes,
            device_to_host=receipt.device_to_host_bytes,
            device_to_device=receipt.device_to_device_bytes,
        )
        card["memory_bytes"].update(
            total_peak_host=receipt.retained_host_bytes,
            total_peak_device=None,
            execution_allocation_requested=receipt.device_arena_capacity_bytes,
        )
        card["memory_bytes"]["accounting"].update(
            requested_bytes_exact=True,
            allocator_bytes_exact=False,
            allocator_bytes_measured=False,
        )
        set_output(card, out, "cuda-device")
        card["status"] = "completed"
        card["message"] = "no GDAL/Rasterio runtime fallback was used"
        return 0
    except cugeo.raster.UnsupportedError as error:
        card["support"] = "unavailable"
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
