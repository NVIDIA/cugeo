#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise an installed nvjpeg2k wheel on pinned Sentinel-2 B02."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

import cugeo.raster
from cugeo.raster.io.jpeg2000 import Jpeg2000Source


ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/data/product-qualification-inputs-v1.json"
L1C_DATASET_ID = "sentinel2.l1c-s2a-19tcg-20260912-n0512"
L1C_B02_MEMBER = (
    "S2A_MSIL1C_20260912T153711_N0512_R111_T19TCG_20260912T204527.SAFE"
    "/GRANULE/L1C_T19TCG_A058624_20260912T153709"
    "/IMG_DATA/T19TCG_20260912T153711_B02.jp2"
)


def cuda_ok(status: int, operation: str) -> None:
    if status != 0:
        raise RuntimeError(f"{operation} failed with CUDA status {status}")


class DeviceRaster:
    def __init__(self, pointer: int, pitch: int, shape: tuple[int, int], stream: int):
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": "<u2",
            "data": (pointer, False),
            "strides": (pitch, 2),
            "stream": stream,
        }


def source_profiles() -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    datasets = {item["id"]: item for item in manifest["datasets"]}
    l2a = datasets["sentinel2.l2a-s2b-31udq-20200624-n0500"]
    l2a_asset = next(item for item in l2a["assets"] if item["id"] == "b02-10m-jp2")
    profiles = [
        {
            "dataset_id": l2a["id"],
            "processing_level": "L2A",
            "bytes": l2a_asset["bytes"],
            "sha256": l2a_asset["sha256"],
            "auto_overview": (
                (5_490, 5_490),
                "e6f3cd18b246005fca0f4920b42c79dfef899a8f357d6eecd13023094b6127d6",
            ),
            "cases": (
                (
                    0,
                    (10_980, 10_980),
                    None,
                    "fbe8c82aba9d4832225c4ad17e05a0c13e59a17fa6ce16058aa78f1178468062",
                ),
                (
                    0,
                    (377, 513),
                    (137, 211, 513, 377),
                    "5fe31f96899a7b3daa3851c72eb30724b0fd3560d3dcd83fdc1f64be994059a9",
                ),
                (
                    4,
                    (687, 687),
                    None,
                    "e6971dd516ca02986cd00cd54baf3af7db3a9020c8e0a778be5c6d6e8fa52d8f",
                ),
            ),
        }
    ]
    l1c = datasets[L1C_DATASET_ID]
    archive = next(item for item in l1c["assets"] if item["id"] == "safe-archive")
    member = next(
        item for item in archive["archive_members"] if item["name"] == L1C_B02_MEMBER
    )
    profiles.append(
        {
            "dataset_id": l1c["id"],
            "processing_level": "L1C",
            "bytes": member["bytes"],
            "sha256": member["sha256"],
            "auto_overview": (
                (5_490, 5_490),
                "9084a7b04a827517f45cfba26218ea42a6b97aa715b1f12395d31e09f5b7067c",
            ),
            "cases": (
                (
                    0,
                    (10_980, 10_980),
                    None,
                    "ba136b76baf09af7755801682bd0853cc35e844e69a77dafd35125da8418daff",
                ),
                (
                    0,
                    (377, 513),
                    (137, 211, 513, 377),
                    "cb610d17d597a1833cd77be04f5a08f295b7fa9427b86c23ff20aac71f756be0",
                ),
                (
                    4,
                    (687, 687),
                    None,
                    "0dfcb403b7e3c842c09dd0f3e66772f0c9adffcb2375f5993ffcd93d1f7a43ff",
                ),
            ),
        }
    )
    return profiles


def select_profile(source_path: pathlib.Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with source_path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    for profile in source_profiles():
        if (
            source_path.stat().st_size == profile["bytes"]
            and digest.hexdigest() == profile["sha256"]
        ):
            return profile
    raise RuntimeError("Sentinel B02 does not match a pinned L1C or L2A product")


def bilinear_half_reference(source: np.ndarray) -> np.ndarray:
    """Apply the ordinary 2x pixel-corner transform with bounded host memory."""
    height, width = source.shape
    if height % 2 or width % 2:
        raise RuntimeError("partitioned affine qualification requires an even source")
    output = np.empty((height // 2, width // 2), dtype=np.uint16)
    rows_per_chunk = 128
    for start in range(0, output.shape[0], rows_per_chunk):
        stop = min(output.shape[0], start + rows_per_chunk)
        top = slice(2 * start, 2 * stop, 2)
        bottom = slice(2 * start + 1, 2 * stop, 2)
        values = source[top, 0::2].astype(np.uint32)
        values += source[top, 1::2]
        values += source[bottom, 0::2]
        values += source[bottom, 1::2]
        output[start:stop] = np.rint(values / 4.0).astype(np.uint16)
    return output


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test-jpeg2000-installed-wheel.py SENTINEL_B02.jp2")
    source_path = pathlib.Path(sys.argv[1])
    profile = select_profile(source_path)

    cudart = ct.CDLL("libcudart.so.13")
    driver = ct.CDLL("libcuda.so.1")
    cudart.cudaSetDevice.argtypes = [ct.c_int]
    cudart.cudaSetDevice.restype = ct.c_int
    cudart.cudaStreamCreateWithFlags.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint]
    cudart.cudaStreamCreateWithFlags.restype = ct.c_int
    cudart.cudaStreamDestroy.argtypes = [ct.c_void_p]
    cudart.cudaStreamDestroy.restype = ct.c_int
    cudart.cudaMallocPitch.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_size_t),
        ct.c_size_t,
        ct.c_size_t,
    ]
    cudart.cudaMallocPitch.restype = ct.c_int
    cudart.cudaFree.argtypes = [ct.c_void_p]
    cudart.cudaFree.restype = ct.c_int
    cudart.cudaMemset2D.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_int,
        ct.c_size_t,
        ct.c_size_t,
    ]
    cudart.cudaMemset2D.restype = ct.c_int
    cudart.cudaMemcpy2D.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_int,
    ]
    cudart.cudaMemcpy2D.restype = ct.c_int
    driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
    driver.cuCtxGetCurrent.restype = ct.c_int

    cuda_ok(cudart.cudaSetDevice(0), "cudaSetDevice")
    stream = ct.c_void_p()
    cuda_ok(cudart.cudaStreamCreateWithFlags(ct.byref(stream), 1), "cudaStreamCreate")
    context = ct.c_void_p()
    cuda_ok(driver.cuCtxGetCurrent(ct.byref(context)), "cuCtxGetCurrent")
    if not context.value or not stream.value:
        raise RuntimeError("CUDA context or non-default stream is null")

    try:
        roi_reference = None
        full_reference = None
        with Jpeg2000Source(source_path) as source:
            if source.info.metadata_authority != "gmljp2":
                raise RuntimeError("installed wheel did not retain GMLJP2 authority")
            for discard, shape, fields, expected in profile["cases"]:
                window = None if fields is None else cugeo.raster.windows.Window(*fields)
                height, width = shape
                pointer = ct.c_void_p()
                pitch = ct.c_size_t()
                cuda_ok(
                    cudart.cudaMallocPitch(
                        ct.byref(pointer), ct.byref(pitch), width * 2, height
                    ),
                    "cudaMallocPitch",
                )
                if window is not None and pitch.value == width * 2:
                    raise RuntimeError("ROI qualification destination is not padded")
                try:
                    cuda_ok(
                        cudart.cudaMemset2D(
                            pointer, pitch.value, 0xA5, pitch.value, height
                        ),
                        "poison full pitched destination",
                    )
                    destination = DeviceRaster(
                        pointer.value, pitch.value, shape, stream.value
                    )
                    execution = source.read_device_into(
                        destination,
                        context=context.value,
                        stream=stream.value,
                        max_compressed_bytes=128 * 1024 * 1024,
                        discard_levels=discard,
                        window=window,
                        backend="nvjpeg2k",
                    )
                    execution.wait()
                    facts = execution.explain()
                    if facts["fallback"] or facts["output_allocation_calls"] != 0:
                        raise RuntimeError(
                            "installed direct route drifted to fallback/allocation"
                        )
                    if facts["device_completion"] != "complete":
                        raise RuntimeError("installed direct execution is not complete")
                    if facts["device_scratch_allocation_calls"] == 0:
                        raise RuntimeError(
                            "post-wait allocator receipt was not refreshed"
                        )
                    if not facts["allocator_calls_may_synchronize_device"]:
                        raise RuntimeError(
                            "direct receipt hid the legacy allocator synchronization risk"
                        )
                    execution.close()
                    pitched = np.empty(pitch.value * height, dtype=np.uint8)
                    cuda_ok(
                        cudart.cudaMemcpy2D(
                            pitched.ctypes.data,
                            pitch.value,
                            pointer,
                            pitch.value,
                            pitch.value,
                            height,
                            2,
                        ),
                        "cudaMemcpy2D device-to-host",
                    )
                    logical = np.empty(width * height * 2, dtype=np.uint8)
                    for row in range(height):
                        row_data = pitched[row * pitch.value : (row + 1) * pitch.value]
                        logical[row * width * 2 : (row + 1) * width * 2] = row_data[
                            : width * 2
                        ]
                        if np.any(row_data[width * 2 :] != 0xA5):
                            raise RuntimeError(
                                "direct decode modified pitched row padding"
                            )
                    actual = hashlib.sha256(logical.tobytes()).hexdigest()
                    if actual != expected:
                        raise RuntimeError(
                            f"discard {discard} installed-wheel oracle mismatch: {actual}"
                        )
                    if discard == 0 and window is None:
                        full_reference = logical.view("<u2").reshape(height, width)
                    if window is not None:
                        roi_reference = logical.view("<u2").reshape(height, width).copy()
                    print(
                        f"installed-wheel level={profile['processing_level']} "
                        f"discard={discard} shape={width}x{height} "
                        f"window={window} pitch={pitch.value} "
                        f"sha256={actual} exact=true fallback=false"
                    )
                    print(
                        json.dumps(
                            {
                                "record": "installed-wheel-execution",
                                "dataset_id": profile["dataset_id"],
                                "processing_level": profile["processing_level"],
                                "discard_levels": discard,
                                "window": fields,
                                "width": width,
                                "height": height,
                                "row_pitch_bytes": pitch.value,
                                "sha256": actual,
                                "preparation_duration_ns": facts[
                                    "preparation_duration_ns"
                                ],
                                "host_submission_ns": facts["host_submission_ns"],
                                "device_scratch_allocation_calls": facts[
                                    "device_scratch_allocation_calls"
                                ],
                                "device_scratch_high_water_bytes": facts[
                                    "device_scratch_high_water_bytes"
                                ],
                                "pinned_scratch_allocation_calls": facts[
                                    "pinned_scratch_allocation_calls"
                                ],
                                "pinned_scratch_high_water_bytes": facts[
                                    "pinned_scratch_high_water_bytes"
                                ],
                                "fallback": facts["fallback"],
                                "cugeo_raster_output_allocation_calls": facts[
                                    "cugeo_raster_output_allocation_calls"
                                ],
                                "device_completion": facts["device_completion"],
                                "full_pitch_checked": True,
                                "padding_sentinel": 0xA5,
                            },
                            sort_keys=True,
                        )
                    )
                finally:
                    cuda_ok(cudart.cudaFree(pointer), "cudaFree")
        if roi_reference is None or roi_reference.shape != (377, 513):
            raise RuntimeError("installed-wheel affine oracle ROI was not captured")
        affine_window = cugeo.raster.windows.Window(137, 211, 512, 376)
        affine_shape = (188, 256)
        source_values = roi_reference[:376, :512].astype(np.uint32)
        expected_affine = np.rint(
            (
                source_values[0::2, 0::2]
                + source_values[0::2, 1::2]
                + source_values[1::2, 0::2]
                + source_values[1::2, 1::2]
            )
            / 4.0
        ).astype(np.uint16)
        pointer = ct.c_void_p()
        pitch = ct.c_size_t()
        cuda_ok(
            cudart.cudaMallocPitch(
                ct.byref(pointer), ct.byref(pitch), affine_shape[1] * 2,
                affine_shape[0]
            ),
            "cudaMallocPitch affine output",
        )
        try:
            cuda_ok(
                cudart.cudaMemset2D(
                    pointer, pitch.value, 0xA5, pitch.value, affine_shape[0]
                ),
                "poison affine output",
            )
            destination = DeviceRaster(
                pointer.value, pitch.value, affine_shape, stream.value
            )
            with cugeo.raster.open(source_path) as dataset:
                returned, read_receipt = dataset.read(
                    indexes=1,
                    window=affine_window,
                    out=destination,
                    resampling=cugeo.raster.enums.Resampling.bilinear,
                    overview_policy="base",
                    backend="nvjpeg2k",
                    context=context.value,
                    stream=stream.value,
                    max_compressed_bytes=128 * 1024 * 1024,
                    return_receipt=True,
                )
            if returned is not destination:
                raise RuntimeError("ordinary affine read replaced caller output")
            if (
                read_receipt.route
                != "direct-nvjpeg2000+cugeo-raster-cuda-affine-synchronous"
                or read_receipt.fallback
                or read_receipt.wait_count != 1
                or read_receipt.decoded_pixel_host_round_trip_bytes != 0
                or read_receipt.device_to_host_bytes not in (None, 0)
                or read_receipt.intermediate_device_capacity_bytes <= 0
                or read_receipt.intermediate_device_allocation_count != 2
                or not read_receipt.device_allocator_calls_may_synchronize_device
            ):
                raise RuntimeError("ordinary affine receipt contract drifted")
            pitched = np.empty(pitch.value * affine_shape[0], dtype=np.uint8)
            cuda_ok(
                cudart.cudaMemcpy2D(
                    pitched.ctypes.data,
                    pitch.value,
                    pointer,
                    pitch.value,
                    pitch.value,
                    affine_shape[0],
                    2,
                ),
                "cudaMemcpy2D affine output",
            )
            actual_affine = np.empty(affine_shape, dtype=np.uint16)
            for row in range(affine_shape[0]):
                row_data = pitched[row * pitch.value : (row + 1) * pitch.value]
                actual_affine[row] = row_data[: affine_shape[1] * 2].view("<u2")
                if np.any(row_data[affine_shape[1] * 2 :] != 0xA5):
                    raise RuntimeError("affine read modified pitched row padding")
            if not np.array_equal(actual_affine, expected_affine):
                mismatch = int(np.count_nonzero(actual_affine != expected_affine))
                raise RuntimeError(f"ordinary affine oracle differs at {mismatch} pixels")
            print(
                json.dumps(
                    {
                        "record": "installed-wheel-jpeg2000-affine",
                        "dataset_id": profile["dataset_id"],
                        "processing_level": profile["processing_level"],
                        "window": list(affine_window.flatten()),
                        "width": affine_shape[1],
                        "height": affine_shape[0],
                        "row_pitch_bytes": pitch.value,
                        "sha256": hashlib.sha256(
                            actual_affine.astype("<u2", copy=False).tobytes()
                        ).hexdigest(),
                        "exact": True,
                        "fallback": False,
                        "caller_owned_destination": True,
                        "decoded_pixel_host_round_trip_bytes": 0,
                        "public_wait_count": read_receipt.wait_count,
                        "retained_compressed_bytes": read_receipt.retained_host_bytes,
                        "intermediate_device_capacity_bytes": (
                            read_receipt.intermediate_device_capacity_bytes
                        ),
                        "allocator_calls_may_block_host": (
                            read_receipt.device_allocator_calls_may_block_host
                        ),
                        "allocator_calls_may_synchronize_device": (
                            read_receipt.device_allocator_calls_may_synchronize_device
                        ),
                    },
                    sort_keys=True,
                )
            )

        finally:
            cuda_ok(cudart.cudaFree(pointer), "cudaFree affine output")
        if full_reference is None:
            raise RuntimeError("installed-wheel full-image oracle was not captured")
        partitioned_reference = bilinear_half_reference(full_reference)
        partitioned_shape = partitioned_reference.shape
        pointer = ct.c_void_p()
        pitch = ct.c_size_t()
        cuda_ok(
            cudart.cudaMallocPitch(
                ct.byref(pointer),
                ct.byref(pitch),
                partitioned_shape[1] * 2,
                partitioned_shape[0],
            ),
            "cudaMallocPitch partitioned affine output",
        )
        try:
            destination = DeviceRaster(
                pointer.value, pitch.value, partitioned_shape, stream.value
            )
            timings = {}
            with cugeo.raster.open(source_path) as dataset:
                cases = (
                    ("single_lane_first", 1),
                    ("single_lane_repeat", 1),
                    ("parallel_first", "auto"),
                    ("parallel_repeat", "auto"),
                )
                for label, partitions in cases:
                    cuda_ok(
                        cudart.cudaMemset2D(
                            pointer,
                            pitch.value,
                            0xA5,
                            pitch.value,
                            partitioned_shape[0],
                        ),
                        "poison partitioned affine output",
                    )
                    started = time.perf_counter_ns()
                    returned, read_receipt = dataset.read(
                        indexes=1,
                        out=destination,
                        resampling=cugeo.raster.enums.Resampling.bilinear,
                        overview_policy="base",
                        backend="nvjpeg2k",
                        context=context.value,
                        stream=stream.value,
                        max_compressed_bytes=128 * 1024 * 1024,
                        decoder_partitions=partitions,
                        return_receipt=True,
                    )
                    timings[label] = time.perf_counter_ns() - started
                    if returned is not destination:
                        raise RuntimeError(
                            "partitioned affine read replaced caller output"
                        )
                    if (
                        read_receipt.route
                        != "direct-nvjpeg2000+cugeo-raster-cuda-affine-partitioned-synchronous"
                        or read_receipt.fallback
                        or (
                            partitions == 1
                            and read_receipt.decoder_partitions_effective != 1
                        )
                        or (
                            partitions == "auto"
                            and read_receipt.decoder_partitions_effective <= 1
                        )
                        or read_receipt.wait_count
                        != read_receipt.decoder_partitions_effective
                        or read_receipt.decoded_pixel_host_round_trip_bytes != 0
                        or read_receipt.device_to_host_bytes not in (None, 0)
                        or read_receipt.intermediate_device_capacity_bytes <= 0
                        or read_receipt.intermediate_device_allocation_count
                        != 2 * read_receipt.decoder_partitions_effective
                        or not read_receipt.device_allocator_calls_may_synchronize_device
                    ):
                        raise RuntimeError(
                            "partitioned affine receipt contract drifted"
                        )
            pitched = np.empty(pitch.value * partitioned_shape[0], dtype=np.uint8)
            cuda_ok(
                cudart.cudaMemcpy2D(
                    pitched.ctypes.data,
                    pitch.value,
                    pointer,
                    pitch.value,
                    pitch.value,
                    partitioned_shape[0],
                    2,
                ),
                "cudaMemcpy2D partitioned affine output",
            )
            actual_partitioned = np.empty(partitioned_shape, dtype=np.uint16)
            for row in range(partitioned_shape[0]):
                row_data = pitched[row * pitch.value : (row + 1) * pitch.value]
                actual_partitioned[row] = row_data[
                    : partitioned_shape[1] * 2
                ].view("<u2")
                if np.any(row_data[partitioned_shape[1] * 2 :] != 0xA5):
                    raise RuntimeError(
                        "partitioned affine read modified pitched row padding"
                    )
            if not np.array_equal(actual_partitioned, partitioned_reference):
                mismatch = int(
                    np.count_nonzero(actual_partitioned != partitioned_reference)
                )
                raise RuntimeError(
                    f"partitioned affine oracle differs at {mismatch} pixels"
                )
            print(
                json.dumps(
                    {
                        "record": "installed-wheel-jpeg2000-affine-partitioned",
                        "dataset_id": profile["dataset_id"],
                        "processing_level": profile["processing_level"],
                        "width": partitioned_shape[1],
                        "height": partitioned_shape[0],
                        "row_pitch_bytes": pitch.value,
                        "sha256": hashlib.sha256(
                            actual_partitioned.astype("<u2", copy=False).tobytes()
                        ).hexdigest(),
                        "exact": True,
                        "fallback": False,
                        "caller_owned_destination": True,
                        "decoder_partitions": (
                            read_receipt.decoder_partitions_effective
                        ),
                        "decoded_pixel_host_round_trip_bytes": 0,
                        "public_wait_count": read_receipt.wait_count,
                        "single_lane_first_call_ns": timings[
                            "single_lane_first"
                        ],
                        "single_lane_repeat_call_ns": timings[
                            "single_lane_repeat"
                        ],
                        "parallel_first_call_ns": timings["parallel_first"],
                        "parallel_repeat_call_ns": timings["parallel_repeat"],
                        "timing_boundary": "dataset.read-return_receipt-complete",
                        "os_page_cache_controlled": False,
                        "retained_compressed_bytes": read_receipt.retained_host_bytes,
                        "intermediate_device_capacity_bytes": (
                            read_receipt.intermediate_device_capacity_bytes
                        ),
                        "intermediate_device_allocation_count": (
                            read_receipt.intermediate_device_allocation_count
                        ),
                        "allocator_calls_may_block_host": (
                            read_receipt.device_allocator_calls_may_block_host
                        ),
                        "allocator_calls_may_synchronize_device": (
                            read_receipt.device_allocator_calls_may_synchronize_device
                        ),
                    },
                    sort_keys=True,
                )
            )

            overview_shape, overview_hash = profile["auto_overview"]
            if tuple(overview_shape) != partitioned_shape:
                raise RuntimeError("auto-overview qualification shape drifted")
            overview_times = []
            with cugeo.raster.open(source_path) as dataset:
                for _ in range(6):
                    cuda_ok(
                        cudart.cudaMemset2D(
                            pointer,
                            pitch.value,
                            0xA5,
                            pitch.value,
                            partitioned_shape[0],
                        ),
                        "poison partitioned overview output",
                    )
                    started = time.perf_counter_ns()
                    returned, overview_receipt = dataset.read(
                        indexes=1,
                        out=destination,
                        resampling=cugeo.raster.enums.Resampling.bilinear,
                        overview_policy="auto",
                        backend="nvjpeg2k",
                        context=context.value,
                        stream=stream.value,
                        max_compressed_bytes=128 * 1024 * 1024,
                        decoder_partitions="auto",
                        return_receipt=True,
                    )
                    overview_times.append(time.perf_counter_ns() - started)
                    if returned is not destination:
                        raise RuntimeError("partitioned overview replaced caller output")
                    if (
                        overview_receipt.route
                        != "direct-nvjpeg2000-resolution-partitioned-synchronous"
                        or overview_receipt.source_resolution_level != 1
                        or overview_receipt.source_resolution_shape
                        != partitioned_shape
                        or overview_receipt.resampling_executed
                        or overview_receipt.fallback
                        or overview_receipt.decoder_partitions_effective <= 1
                        or overview_receipt.wait_count
                        != overview_receipt.decoder_partitions_effective
                        or overview_receipt.intermediate_device_capacity_bytes != 0
                        or overview_receipt.intermediate_device_allocation_count != 0
                        or overview_receipt.decoded_pixel_host_round_trip_bytes != 0
                    ):
                        raise RuntimeError("partitioned overview receipt contract drifted")
            cuda_ok(
                cudart.cudaMemcpy2D(
                    pitched.ctypes.data,
                    pitch.value,
                    pointer,
                    pitch.value,
                    pitch.value,
                    partitioned_shape[0],
                    2,
                ),
                "cudaMemcpy2D partitioned overview output",
            )
            actual_overview = np.empty(partitioned_shape, dtype=np.uint16)
            for row in range(partitioned_shape[0]):
                row_data = pitched[row * pitch.value : (row + 1) * pitch.value]
                actual_overview[row] = row_data[
                    : partitioned_shape[1] * 2
                ].view("<u2")
                if np.any(row_data[partitioned_shape[1] * 2 :] != 0xA5):
                    raise RuntimeError(
                        "partitioned overview modified pitched row padding"
                    )
            actual_overview_hash = hashlib.sha256(
                actual_overview.astype("<u2", copy=False).tobytes()
            ).hexdigest()
            if actual_overview_hash != overview_hash:
                raise RuntimeError(
                    "partitioned overview differs from the GDAL codec-resolution oracle"
                )
            print(
                json.dumps(
                    {
                        "record": "installed-wheel-jpeg2000-auto-overview-partitioned",
                        "dataset_id": profile["dataset_id"],
                        "processing_level": profile["processing_level"],
                        "width": partitioned_shape[1],
                        "height": partitioned_shape[0],
                        "sha256": actual_overview_hash,
                        "exact": True,
                        "source_resolution_level": 1,
                        "resampling_executed": False,
                        "decoder_partitions": overview_receipt.decoder_partitions_effective,
                        "warmup_calls": 1,
                        "measured_call_ns": overview_times[1:],
                        "timing_boundary": "dataset.read-return-receipt-complete",
                        "intermediate_device_capacity_bytes": 0,
                        "decoded_pixel_host_round_trip_bytes": 0,
                    },
                    sort_keys=True,
                )
            )
        finally:
            cuda_ok(
                cudart.cudaFree(pointer), "cudaFree partitioned affine output"
            )
    finally:
        cuda_ok(cudart.cudaStreamDestroy(stream), "cudaStreamDestroy")


if __name__ == "__main__":
    main()
