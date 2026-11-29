#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read TIFF/BigTIFF/COG pixels into caller-owned NumPy or CuPy."""

from __future__ import annotations

import argparse
import time

import cugeo.raster

from _scorecard import (
    emit,
    failed,
    input_identity,
    json_safe_nodata,
    new_scorecard,
    read_receipt,
    set_cupy_identity,
    set_input_profile,
    set_output,
    unavailable,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--output", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--window", nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), type=int)
    parser.add_argument("--scorecard")
    return parser.parse_args()


def _lowlevel_tiff_profile(
    source_info: dict, image_info: dict, selected: tuple[int, int, int, int]
) -> dict:
    """Translate the public low-level TIFF metadata into scorecard fields."""
    block_width = (
        image_info["tile_width"] if image_info["tiled"] else image_info["width"]
    )
    block_height = (
        image_info["tile_height"]
        if image_info["tiled"]
        else (image_info["rows_per_strip"] or image_info["height"])
    )
    return {
        "format": "bigtiff" if source_info["bigtiff"] else "classic-tiff",
        "width": int(image_info["width"]),
        "height": int(image_info["height"]),
        "bands": int(image_info["bands"]),
        "dtype": image_info["dtype"],
        "layout": (
            "bip" if image_info["planar_configuration"] == "contiguous" else "bsq"
        ),
        "compression": image_info["compression_name"],
        "tiled": bool(image_info["tiled"]),
        "block_width": int(block_width),
        "block_height": int(block_height),
        "overviews": int(image_info["sub_ifd_count"]),
        "nodata": json_safe_nodata(source_info["nodata"]),
        "crs": (
            None if source_info["epsg"] is None else f"EPSG:{int(source_info['epsg'])}"
        ),
        "transform": (
            None
            if source_info["transform"] is None
            else [float(value) for value in source_info["transform"]]
        ),
        "window": [int(value) for value in selected],
    }


def main() -> int:
    args = arguments()
    started = time.perf_counter_ns()
    route = "native-tiff-portable" if args.output == "numpy" else "direct-nvtiff"
    support = "supported" if args.output == "numpy" else "experimental"
    card = new_scorecard("tiff-read", support=support, route=route)
    card["limitations"] = [
        "no external correctness oracle is run by this minimal demo",
        "the CuPy route is a narrow explicit nvTIFF route and does not claim GDS",
    ]
    try:
        card["identity"]["native_capabilities"] = cugeo.raster.diagnostics.capabilities()
        card["identity"]["inputs"] = [input_identity(args.source, format_hint="tiff")]
        window = None if args.window is None else cugeo.raster.windows.Window(*args.window)
        if args.output == "numpy":
            import numpy as np

            with cugeo.raster.open(args.source) as dataset:
                info = dataset.metadata.images[0]
                selected = cugeo.raster.windows.Window(0, 0, info.width, info.height) if window is None else window
                set_input_profile(
                    card["identity"]["inputs"][0],
                    info,
                    dataset=dataset,
                    window=selected,
                )
                shape = (
                    (selected.height, selected.width)
                    if info.bands == 1
                    else (info.bands, selected.height, selected.width)
                )
                out = np.empty(shape, dtype=info.dtype.value)
                before = time.perf_counter_ns()
                batch = dataset.read_many((selected,), out=(out,),
                    indexes=1 if info.bands == 1 else None)
                elapsed = time.perf_counter_ns() - before
            receipt = batch.receipt
            card["native_receipts"]["read"] = read_receipt(receipt)
            card["timings_ns"]["io"] = receipt.storage_read_time_ns
            card["timings_ns"]["decode"] = receipt.decode_endian_predictor_time_ns
            card["timings_ns"]["compute"] = receipt.scatter_conversion_time_ns
            card["timings_ns"]["synchronization"] = 0
            card["transfers_bytes"].update(
                storage_to_host=receipt.stored_bytes,
                host_to_device=receipt.host_to_device_transfer_bytes,
                device_to_host=receipt.device_to_host_transfer_bytes,
                device_to_device=0,
            )
            card["memory_bytes"].update(
                planned_payload_arena_high_water=receipt.peak_planned_live_bytes,
                active_payload_high_water=receipt.active_payload_high_water_bytes,
                transient_host_requested_high_water=receipt.transient_host_high_water_bytes,
                retained_plan_requested=receipt.retained_plan_requested_bytes,
                execution_allocation_requested=receipt.execution_allocation_bytes,
                reported_device=receipt.device_bytes,
                reported_pinned_host=receipt.pinned_host_bytes,
                codec_scratch=receipt.codec_scratch_bytes,
            )
            card["memory_bytes"]["accounting"].update(
                requested_bytes_exact=receipt.execution_requested_byte_accounting_is_exact,
                allocator_bytes_exact=receipt.execution_allocator_bytes_are_exact,
                allocator_bytes_measured=receipt.execution_allocator_bytes_are_measured,
            )
            card["execution"].update(
                source_residency="storage",
                decoded_pixel_host_round_trip=False,
            )
            card["timings_ns"]["cold_execution"] = elapsed
            set_output(card, out, "host")
        else:
            try:
                import cupy as cp
            except ImportError:
                unavailable(card, "CuPy is not installed; the wheel does not install CuPy implicitly")
                return 2
            set_cupy_identity(card, cp)
            if not cugeo.raster.diagnostics.capabilities().get("nvtiff", False):
                unavailable(card, "the installed wheel was built without direct nvTIFF")
                return 2
            with cp.cuda.Stream(non_blocking=True) as stream, cugeo.raster.lowlevel.RasterSource(args.source) as source:
                source_info = source.info
                info = source_info["images"][0]
                selected = (0, 0, info["width"], info["height"]) if window is None else window.flatten()
                card["identity"]["inputs"][0]["profile"].update(
                    _lowlevel_tiff_profile(source_info, info, selected)
                )
                shape = (selected[3], selected[2], info["bands"])
                out = cp.empty(shape, dtype=info["dtype"]).transpose(2, 0, 1)
                before = time.perf_counter_ns()
                execution = source.read_device_into_nvtiff(out, stream=stream.ptr, window=cugeo.raster.windows.Window(*selected))
                submitted = time.perf_counter_ns()
                try:
                    execution.wait()
                    explanation = execution.explain()
                finally:
                    execution.close()
                finished = time.perf_counter_ns()
            card["native_receipts"]["decode"] = explanation
            # The public execution exposes host submission and a final wait,
            # but no same-stream device event around decode itself.
            card["timings_ns"]["synchronization"] = finished - submitted
            card["timings_ns"]["cold_execution"] = finished - before
            card["execution"].update(
                source_residency="storage",
                decoded_pixel_host_round_trip=False,
                synchronizations=["nvTIFF execution wait"],
            )
            card["transfers_bytes"]["host_to_device"] = None
            set_output(card, out, "cuda-device")
        card["status"] = "completed"
        card["message"] = "no GDAL/Rasterio runtime fallback was used"
        return 0
    except cugeo.raster.UnsupportedError as error:
        unavailable(card, str(error))
        return 2
    except Exception as error:
        failed(card, error)
        return 1
    finally:
        total = time.perf_counter_ns() - started
        card["timings_ns"]["total"] = total
        card["timings_ns"]["setup"] = total - (
            card["timings_ns"]["cold_execution"] or 0
        )
        emit(card, args.scorecard)


if __name__ == "__main__":
    raise SystemExit(main())
