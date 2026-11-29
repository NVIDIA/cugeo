# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared JSON scorecard support for the installed-wheel product demos."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


SCHEMA = "cugeo.raster.product-demo-scorecard/v1"
STAGES = (
    "setup",
    "preparation",
    "io",
    "transfers",
    "decode",
    "compute",
    "synchronization",
    "cold_execution",
    "warm_execution",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_identity(
    path: os.PathLike[str] | str, *, format_hint: str | None = None
) -> dict[str, Any]:
    source = Path(path)
    return {
        "path": os.fspath(source),
        "bytes": source.stat().st_size,
        "sha256": _sha256(source),
        "profile": {
            "format": format_hint,
            "width": None,
            "height": None,
            "bands": None,
            "dtype": None,
            "layout": None,
            "compression": None,
            "tiled": None,
            "block_width": None,
            "block_height": None,
            "overviews": None,
            "nodata": None,
            "crs": None,
            "transform": None,
            "window": None,
        },
    }


def json_safe_nodata(value: Any) -> float | None | dict[str, str]:
    """Normalize TIFF nodata without relying on non-standard JSON numbers."""
    if value is None:
        return None
    if isinstance(value, str):
        spellings = {
            "NaN": "nan",
            "Infinity": "positive-infinity",
            "+Infinity": "positive-infinity",
            "-Infinity": "negative-infinity",
        }
        try:
            return {"kind": spellings[value]}
        except KeyError as error:
            raise ValueError(f"unexpected textual nodata value {value!r}") from error
    number = float(value)
    if math.isnan(number):
        return {"kind": "nan"}
    if math.isinf(number):
        return {"kind": "positive-infinity" if number > 0 else "negative-infinity"}
    return number


def set_input_profile(
    identity: dict[str, Any], info: Any, *, dataset: Any, window: Any
) -> None:
    georeference = dataset.metadata.georeference
    identity["profile"].update(
        format=dataset.metadata.container,
        width=int(info.width),
        height=int(info.height),
        bands=int(info.bands),
        dtype=info.dtype.value,
        layout=None if info.storage_layout is None else info.storage_layout.value,
        compression=info.compression,
        tiled=bool(info.tiled),
        block_width=int(info.block_width),
        block_height=int(info.block_height),
        overviews=int(info.overview_count),
        nodata=json_safe_nodata(dataset.nodata),
        crs=None if dataset.crs is None else dataset.crs.to_string(),
        transform=(
            None
            if georeference.transform is None
            else [float(value) for value in georeference.transform.to_gdal()]
        ),
        window=[int(value) for value in window.flatten()],
    )


def _build_identity(cugeo_raster: Any) -> dict[str, Any]:
    configured_library = os.environ.get("CUGEO_RASTER_LIBRARY")
    library = (
        Path(configured_library)
        if configured_library
        else Path(cugeo_raster.__file__).with_name("libcugeo_raster.so")
    )
    source_root = Path(__file__).resolve().parents[2]
    cargo_lock = source_root / "Cargo.lock"
    revision = None
    worktree_dirty = None
    try:
        revision_result = subprocess.run(
            ["git", "-C", os.fspath(source_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        revision = revision_result.stdout.strip()
        status_result = subprocess.run(
            ["git", "-C", os.fspath(source_root), "status", "--porcelain", "--", "."],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        worktree_dirty = bool(status_result.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "revision": revision,
        "worktree_dirty": worktree_dirty,
        "native_library_sha256": _sha256(library) if library.is_file() else None,
        "native_library_bytes": library.stat().st_size if library.is_file() else None,
        "cargo_lock_sha256": _sha256(cargo_lock) if cargo_lock.is_file() else None,
    }


def new_scorecard(
    workflow: str,
    *,
    support: str,
    route: str,
    fallback: str = "none",
) -> dict[str, Any]:
    import cugeo.raster as cugeo_raster

    return {
        "schema": SCHEMA,
        "schema_version": 1,
        "workflow": workflow,
        "status": "running",
        "support": support,
        "message": None,
        "identity": {
            "cugeo_raster_version": cugeo_raster.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "build": _build_identity(cugeo_raster),
            "native_capabilities": None,
            "gpu": {
                "device": None,
                "uuid": None,
                "driver": None,
                "runtime": None,
            },
            "optional_runtime_versions": {
                "cupy": None,
                "nvtiff": None,
                "nvimagecodec": None,
                "nvjpeg2000": None,
            },
            "inputs": [],
        },
        "execution": {
            "route": route,
            "fallback": fallback,
            "source_residency": None,
            "destination_residency": None,
            "caller_owned_destination": True,
            "decoded_pixel_host_round_trip": None,
            "gds": "not-used",
            "synchronizations": [],
        },
        "timings_ns": {name: None for name in STAGES} | {"total": None},
        "transfers_bytes": {
            "storage_to_host": None,
            "host_to_device": None,
            "device_to_host": None,
            "device_to_device": None,
        },
        "memory_bytes": {
            "output": None,
            "total_peak_host": None,
            "total_peak_device": None,
            "planned_payload_arena_high_water": None,
            "active_payload_high_water": None,
            "transient_host_requested_high_water": None,
            "retained_plan_requested": None,
            "execution_allocation_requested": None,
            "reported_device": None,
            "reported_pinned_host": None,
            "codec_scratch": None,
            "accounting": {
                "requested_bytes_exact": None,
                "allocator_bytes_exact": None,
                "allocator_bytes_measured": None,
            },
        },
        "output": {"shape": None, "dtype": None, "residency": None},
        "correctness": {
            "status": "not-checked",
            "oracle": None,
            "output_sha256": None,
        },
        "native_receipts": {},
        "limitations": [],
    }


def set_output(scorecard: dict[str, Any], array: Any, residency: str) -> None:
    scorecard["output"] = {
        "shape": [int(value) for value in array.shape],
        "dtype": str(array.dtype),
        "residency": residency,
    }
    scorecard["memory_bytes"]["output"] = int(array.nbytes)
    scorecard["execution"]["destination_residency"] = residency


def set_cupy_identity(scorecard: dict[str, Any], cupy: Any) -> None:
    """Record observable GPU/runtime identity without making availability fatal."""
    versions = scorecard["identity"]["optional_runtime_versions"]
    versions["cupy"] = getattr(cupy, "__version__", None)
    try:
        versions["nvtiff"] = importlib.metadata.version("nvidia-nvtiff-cu13")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        versions["nvjpeg2000"] = importlib.metadata.version(
            "nvidia-nvjpeg2k-cu13"
        )
    except importlib.metadata.PackageNotFoundError:
        pass
    gpu = scorecard["identity"]["gpu"]
    try:
        properties = cupy.cuda.runtime.getDeviceProperties(
            cupy.cuda.runtime.getDevice()
        )
        name = properties.get("name")
        gpu["device"] = name.decode() if isinstance(name, bytes) else str(name)
        uuid = properties.get("uuid")
        gpu["uuid"] = None if uuid is None else str(uuid)
    except Exception:
        pass
    try:
        gpu["driver"] = str(cupy.cuda.runtime.driverGetVersion())
    except Exception:
        pass
    try:
        gpu["runtime"] = str(cupy.cuda.runtime.runtimeGetVersion())
    except Exception:
        pass


def unavailable(scorecard: dict[str, Any], message: str) -> dict[str, Any]:
    scorecard["status"] = "unavailable"
    scorecard["support"] = "unavailable"
    scorecard["message"] = message
    return scorecard


def failed(scorecard: dict[str, Any], error: Exception) -> dict[str, Any]:
    scorecard["status"] = "failed"
    scorecard["message"] = f"{type(error).__name__}: {error}"
    return scorecard


def emit(scorecard: dict[str, Any], destination: str | None) -> None:
    encoded = json.dumps(scorecard, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if destination:
        Path(destination).write_text(encoded, encoding="utf-8")
    sys.stdout.write(encoded)


def enum_value(value: Any) -> Any:
    return getattr(value, "name", getattr(value, "value", value))


def read_receipt(receipt: Any) -> dict[str, Any]:
    """Select stable, useful fields from the native TIFF batch receipt."""
    names = (
        "completion",
        "actual_backend",
        "actual_io_strategy",
        "worker_count",
        "request_count",
        "system_calls",
        "storage_read_time_ns",
        "decode_endian_predictor_time_ns",
        "scatter_conversion_time_ns",
        "requested_bytes",
        "stored_bytes",
        "decoded_bytes",
        "output_bytes",
        "conversion_bytes",
        "peak_planned_live_bytes",
        "active_payload_high_water_bytes",
        "transient_host_high_water_bytes",
        "retained_plan_requested_bytes",
        "execution_allocation_count",
        "execution_allocation_bytes",
        "execution_memory_resource",
        "execution_requested_byte_accounting_is_exact",
        "execution_allocator_bytes_are_exact",
        "execution_allocator_bytes_are_measured",
        "device_bytes",
        "pinned_host_bytes",
        "host_to_device_transfer_bytes",
        "device_to_host_transfer_bytes",
        "codec_scratch_bytes",
    )
    return {name: enum_value(getattr(receipt, name)) for name in names}


def compute_receipt(receipt: Any) -> dict[str, Any]:
    names = (
        "source_layout",
        "destination_layout",
        "route",
        "backend",
        "timing_boundary",
        "logical_bytes",
        "output_bytes",
        "copy_bytes",
        "layout_conversion_bytes",
        "allocation_count",
        "allocated_bytes",
        "host_to_device_transfer_bytes",
        "device_to_host_transfer_bytes",
        "device_to_device_transfer_bytes",
        "preparation_time_ns",
        "submission_time_ns",
        "execution_time_ns",
        "total_time_ns",
    )
    return {name: enum_value(getattr(receipt, name)) for name in names}
