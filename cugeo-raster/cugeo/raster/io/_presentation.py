# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Argument normalization, output presentation, stride checks and host receipts of dataset reads."""

from __future__ import annotations

import math
import operator
import sys
import time
from collections.abc import Sequence
from typing import Any

from .. import _core
from .._ffi.arrays import _admit_read_dtype
from .._ffi.errors import ResourceLimitError, UnsupportedError
from ._types import (
    DatasetReadReceipt,
    DType,
    ImageInfo,
    OverviewPolicy,
    Resampling,
)


def _indexes(
    value: int | Sequence[int] | None, bands: int
) -> tuple[tuple[int, ...], bool]:
    expected = tuple(range(1, bands + 1))
    if value is None:
        return expected, False
    if isinstance(value, (str, bytes)):
        raise TypeError("indexes must be an integer or a sequence of integers")
    scalar_index = False
    try:
        scalar = operator.index(value)
    except TypeError:
        if not isinstance(value, Sequence):
            raise TypeError("indexes must be an integer or an ordered sequence")
        try:
            values = tuple(operator.index(item) for item in value)
        except TypeError as error:
            raise TypeError("each band index must be an integer") from error
    else:
        values = (scalar,)
        scalar_index = True
    if not values:
        raise ValueError("indexes must not be empty")
    if any(index < 1 or index > bands for index in values):
        raise IndexError(f"band indexes must be in the range 1..{bands}")
    return values, scalar_index


def _overview_policy(value: str | OverviewPolicy) -> OverviewPolicy:
    try:
        return OverviewPolicy(value)
    except (TypeError, ValueError) as error:
        raise ValueError("overview_policy must be 'auto' or 'base'") from error


def _jpeg2000_auto_discard_level(
    source_width: float,
    source_height: float,
    output_width: int,
    output_height: int,
    resolution_levels: int,
) -> int:
    """Match GDAL's strict 1.2 overview oversampling threshold."""
    import ctypes as ct

    selected = ct.c_uint32()
    error = _core._error()
    _core._check(_core._lib().cugeo_raster_jpeg2000_auto_discard_level(
        source_width, source_height, output_width, output_height, resolution_levels,
        ct.byref(selected), ct.byref(error)), error)
    return int(selected.value)


def _jpeg2000_resolution_shape(info: ImageInfo, discard_levels: int) -> tuple[int, int]:
    scale = 1 << discard_levels
    return (
        (info.height + scale - 1) // scale,
        (info.width + scale - 1) // scale,
    )


def _rasterio_out_shape(
    value: Sequence[int] | None,
    *,
    band_count: int,
    scalar_index: bool,
) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("out_shape must be an ordered integer sequence")
    try:
        shape = tuple(operator.index(item) for item in value)
    except TypeError as error:
        raise TypeError("out_shape must contain integers") from error
    if scalar_index:
        if len(shape) != 2:
            raise ValueError(
                "out_shape for a scalar band index must be (height, width)"
            )
        height, width = shape
    else:
        if len(shape) != 3 or shape[0] != band_count:
            raise ValueError(
                f"out_shape must be ({band_count}, height, width) for these indexes"
            )
        _, height, width = shape
    if height <= 0 or width <= 0:
        raise ValueError("out_shape dimensions must be positive")
    return height, width


def _presented_shape(
    *,
    height: int,
    width: int,
    bands: int,
    scalar_index: bool,
    request_count: int | None = None,
) -> tuple[int, ...]:
    if scalar_index and request_count is None:
        return height, width
    shape = (bands, height, width)
    return shape if request_count is None else (request_count, *shape)


def _batch_output_presentation(
    out: Any, *, indexes: tuple[int, ...], windows: Sequence[_core.Window],
) -> tuple[str, tuple[int, ...]]:
    first = windows[0]
    if any((window.height, window.width) != (first.height, first.width) for window in windows):
        raise ValueError("device batch windows must have one uniform shape")
    expected = (len(windows), len(indexes), first.height, first.width)
    if out is None:
        return "bsq", expected
    if not hasattr(out, "__cuda_array_interface__"):
        raise TypeError("device batch output requires CUDA Array Interface")
    interface = out.__cuda_array_interface__
    shape = tuple(operator.index(value) for value in interface["shape"])
    if shape != expected:
        raise ValueError(f"out must have NCHW shape {expected}")
    from .._ffi.arrays import _cuda_interface, _physical_layout
    class ImageView:
        __cuda_array_interface__ = {**interface, "shape": shape[1:],
                                    "strides": None if interface.get("strides") is None else interface["strides"][1:]}
    descriptor, _ = _cuda_interface(ImageView(), writable=True, _native=True)
    return _physical_layout(descriptor), expected


def _requested_output_bytes(shape: Sequence[int], itemsize: int) -> int:
    if itemsize <= 0 or any(value <= 0 for value in shape):
        raise ValueError("output dimensions and itemsize must be positive")
    requested = math.prod(shape) * itemsize
    if requested > min(sys.maxsize, (1 << 64) - 1):
        error = ResourceLimitError("requested output exceeds size_t/uint64 capacity", context={"operation": "dataset.read", "origin": "binding"})
        error.code = 8
        raise error
    return requested


def _read_presentation_fields(
    indexes: tuple[int, ...], shape: Sequence[int], layout: str, itemsize: int,
) -> dict[str, Any]:
    return dict(
        source_bands=indexes, output_shape=tuple(shape), output_layout=layout,
        output_bytes=0 if 0 in shape else _requested_output_bytes(shape, itemsize),
    )


def _infer_output_layout(
    out: Any,
    *,
    dtype: Any,
    band_count: int,
    scalar_index: bool,
    requested_size: tuple[int, int] | None,
) -> tuple[str, tuple[int, int]]:
    shape = tuple(int(item) for item in out.shape)
    expected_rank = 2 if scalar_index else 3
    if len(shape) != expected_rank or (not scalar_index and shape[0] != band_count):
        raise ValueError("out must use HW for a scalar index and CHW for a sequence")
    size = shape[-2:]
    if requested_size is not None and size != requested_size:
        raise ValueError(f"out must have spatial shape {requested_size}")
    from .._operations.read_requests import _infer_read_layout
    return _infer_read_layout(out, {"bands": band_count, "dtype": str(getattr(dtype, "value", dtype))},
                              _core.Window(0, 0, size[1], size[0])), size


def _validate_host_output(
    out: Any,
    *,
    dtype: Any,
    shape: tuple[int, ...],
    layout: str,
) -> None:
    import numpy as np

    if type(out) is not np.ndarray:
        raise TypeError("host out must be an exact NumPy ndarray")
    if tuple(out.shape) != shape:
        raise ValueError(f"out for layout '{layout}' must have shape {shape}")
    dtype = np.dtype(dtype.value if isinstance(dtype, DType) else dtype)
    _admit_read_dtype(out.dtype, dtype)
    if not out.flags.writeable:
        raise ValueError("out is not writable")
    if any(stride <= 0 for stride in out.strides):
        raise ValueError("out strides must be positive")
    itemsize = int(out.dtype.itemsize)
    if any(int(stride) % itemsize for stride in out.strides):
        raise ValueError("out strides must be sample-aligned")
    if int(out.ctypes.data) % int(out.dtype.alignment):
        raise ValueError("out data must be sample-aligned")


def _host_extent(array: Any) -> int:
    return sum(
        (int(size) - 1) * int(stride)
        for size, stride in zip(array.shape, array.strides)
    ) + int(array.dtype.itemsize)


def _window(value, *, height=None, width=None, boundless=False):
    from ..windows import _as_window
    return _as_window(value, height=height, width=width, pairs=True, boundless=boundless)


def _requests(
    values: Sequence[_core.ReadRequest | _core.Window],
) -> tuple[_core.ReadRequest, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("requests must be a nonempty ordered sequence")
    normalized = tuple(
        value if isinstance(value, _core.ReadRequest) else _core._as_window(value)
        for value in values
    )
    return _core._normalize_read_requests(normalized)


def _require_complete_host_batch(batch: _core.ReadBatch) -> None:
    if batch.receipt.completion is _core.ReadBatchCompletion.COMPLETE and all(
        result.status is _core.ReadStatus.COMPLETED for result in batch.results
    ):
        return
    raise _core.ReadBatchError(
        "ordinary dataset read did not complete every requested window", batch
    )

def _host_receipt(
    info: ImageInfo,
    window: _core.Window,
    indexes: tuple[int, ...],
    destination: Any,
    layout: str,
    resampling: Resampling,
    overview_policy: OverviewPolicy,
    native: _core.ReadBatchReceipt,
    *,
    route: str,
    hidden_copy_bytes: int,
    transient_extra_bytes: int,
    operation_extra_allocations: int,
    started: int,
    memory_accounting: str,
    resampling_executed: bool,
) -> DatasetReadReceipt:
    codec = (
        "native-uncompressed"
        if info.compression == "none"
        else f"native-portable-{info.compression}"
    )
    return DatasetReadReceipt(
        route=route,
        storage="posix-file",
        parser="cugeo-raster-native-tiff",
        codec=codec,
        image_index=info.index,
        source_window=window.flatten(),
        **_read_presentation_fields(indexes, destination.shape, layout, destination.dtype.itemsize),
        output_residency="host",
        resampling=resampling.name,
        fallback=False,
        synchronized=True,
        wait_count=0,
        storage_read_bytes=(0 if native is None else int(native.stored_bytes)),
        decoded_bytes=(0 if native is None else int(native.decoded_bytes)),
        caller_output_bytes=0 if destination.size == 0 else _host_extent(destination),
        allocated_output_bytes=0,
        hidden_copy_bytes=hidden_copy_bytes,
        host_to_device_bytes=0,
        device_to_host_bytes=0,
        device_to_device_bytes=0,
        transient_host_bytes=(
            (0 if native is None else int(native.transient_host_high_water_bytes)) + transient_extra_bytes
        ),
        retained_host_bytes=(0 if native is None else int(native.retained_plan_requested_bytes)),
        device_scratch_capacity_bytes=0,
        pinned_scratch_capacity_bytes=0,
        device_scratch_high_water_bytes=0,
        pinned_scratch_high_water_bytes=0,
        foreign_device_capacity_bytes=0,
        foreign_device_high_water_bytes=0,
        foreign_pinned_capacity_bytes=0,
        foreign_pinned_high_water_bytes=0,
        operation_allocation_count=(
            (0 if native is None else int(native.execution_allocation_count)) + operation_extra_allocations
        ),
        intermediate_device_capacity_bytes=0,
        intermediate_device_allocation_count=0,
        decoded_pixel_host_round_trip_bytes=0,
        device_allocator_calls_may_block_host=False,
        device_allocator_calls_may_synchronize_device=False,
        host_controller_wait_ns=0,
        total_time_ns=time.perf_counter_ns() - started,
        memory_accounting=memory_accounting,
        decoder_partitions_requested=None,
        decoder_partitions_effective=1,
        overview_policy=overview_policy.value,
        source_resolution_level=0,
        source_resolution_shape=(info.height, info.width),
        resampling_executed=resampling_executed,
    )
