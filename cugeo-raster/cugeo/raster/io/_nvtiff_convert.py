# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversions between nvTIFF device-read records and their ctypes mirrors.

``_locked``, ``_native_source`` and ``_stream`` also serve the nvCOMP reader.
"""

from __future__ import annotations

import contextlib
import ctypes as ct
import operator
from collections.abc import Iterator, Sequence
from typing import Any

from .. import _core
from .._ffi.arrays import _cuda_stream as _stream
from .._memory_resource import MemoryResource, _resource_info
from . import nvtiff
from ._nvtiff_abi import (
    _DestinationSpecV1,
    _PoolInfoV1,
    _PoolReceiptV1,
    _ReceiptV1,
    _RequestSpecV1,
    _ResultV1,
)


def _u64(value: int, name: str) -> int:
    try:
        value = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer") from error
    if value < 0 or value > (1 << 64) - 1:
        raise ValueError(f"{name} must fit uint64")
    return value




def _window(value):
    from ..windows import _integer_window
    normalized = _integer_window(value).flatten()
    x, y, width, height = normalized
    if x + width > ct.c_size_t(-1).value or y + height > ct.c_size_t(-1).value:
        raise OverflowError("window extent overflows size_t")
    return normalized, _core._Window(ct.sizeof(_core._Window), 0, *normalized)


def _destination_spec(value: nvtiff.DeviceReadDestinationSpec) -> _DestinationSpecV1:
    if not isinstance(value, nvtiff.DeviceReadDestinationSpec):
        raise TypeError("destination must be DeviceReadDestinationSpec")
    dtypes = {"uint8": 1, "uint16": 2, "float32": 3}
    if value.dtype not in dtypes:
        raise _core.UnsupportedError("device-read dtype is unsupported")
    if value.residency != "cuda-device":
        raise ValueError("device-read destination residency must be 'cuda-device'")
    descriptor = _DestinationSpecV1()
    descriptor.abi_size = ct.sizeof(descriptor)
    descriptor.width = _u64(value.width, "destination width")
    descriptor.height = _u64(value.height, "destination height")
    descriptor.bands = _u64(value.bands, "destination bands")
    descriptor.dtype = dtypes[value.dtype]
    descriptor.residency = 3
    descriptor.row_stride_bytes = _u64(value.row_stride_bytes, "row stride")
    descriptor.pixel_stride_bytes = _u64(value.pixel_stride_bytes, "pixel stride")
    descriptor.band_stride_bytes = _u64(value.band_stride_bytes, "band stride")
    descriptor.extent_bytes = _u64(value.extent_bytes, "destination extent")
    return descriptor


def _destination_spec_from_raster(raster: _core._Raster) -> nvtiff.DeviceReadDestinationSpec:
    dtype = {1: "uint8", 2: "uint16", 3: "float32"}.get(raster.dtype)
    if dtype is None:
        raise _core.UnsupportedError("unsupported device destination dtype")
    return nvtiff.DeviceReadDestinationSpec(
        raster.width,
        raster.height,
        raster.bands,
        dtype,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        raster.extent_bytes,
    )


def _request_spec(
    value: nvtiff.DeviceReadRequestSpec,
) -> tuple[_RequestSpecV1, tuple[Any, ...]]:
    if not isinstance(value, nvtiff.DeviceReadRequestSpec):
        raise TypeError("specifications must contain DeviceReadRequestSpec values")
    window, c_window = _window(value.window)
    request_id = _u64(value.request_id, "request_id")
    image_index = _u64(value.image_index, "image_index")
    descriptor = _RequestSpecV1()
    descriptor.abi_size = ct.sizeof(descriptor)
    descriptor.request_id = request_id
    descriptor.image_index = image_index
    descriptor.source_window = c_window
    descriptor.destination = _destination_spec(value.destination)
    frozen = (request_id, image_index, window, value.destination)
    return descriptor, frozen


def _result_array(count: int) -> Any:
    values = (_ResultV1 * count)()
    for value in values:
        value.abi_size = ct.sizeof(_ResultV1)
    return values


def _receipt_record() -> _ReceiptV1:
    value = _ReceiptV1()
    value.abi_size = ct.sizeof(value)
    return value


def _backend(value: int) -> str:
    return {1: "nvtiff", 2: "nvimagecodec"}.get(value, f"unknown-{value}")


def _residency(value: int) -> str:
    return {1: "host", 2: "pinned-host", 3: "cuda-device"}.get(value, "unknown")


def _layout(value: int) -> str:
    return {
        1: "tightly-packed-bip",
        2: "pitched-bip",
        3: "tightly-packed-bil",
        4: "pitched-bil",
        5: "tightly-packed-bsq",
        6: "pitched-bsq",
        7: "single-band-packed",
        8: "general-strided",
    }.get(value, "unknown")


def _optional(known: int, value: int) -> int | None:
    return value if known else None


def _results(values: Any) -> tuple[nvtiff.DeviceReadResult, ...]:
    return tuple(
        nvtiff.DeviceReadResult(
            value.request_id,
            value.request_index,
            (
                value.source_window.x,
                value.source_window.y,
                value.source_window.width,
                value.source_window.height,
            ),
            nvtiff.DeviceReadStatus(value.status),
            value.output_bytes,
            value.raw_backend_status if value.raw_backend_status_known else None,
        )
        for value in values
    )


def _receipt(value: _ReceiptV1) -> nvtiff.DeviceReadReceipt:
    return nvtiff.DeviceReadReceipt(
        _backend(value.backend),
        _residency(value.output_residency),
        _layout(value.output_layout_detail),
        bool(value.has_fallback),
        bool(value.device_complete),
        bool(value.caller_output_charged_to_admission),
        value.context,
        value.stream,
        value.request_count,
        value.support_probe_calls,
        value.decode_calls,
        value.subbatch_count,
        value.logical_output_bytes,
        value.addressed_output_bytes,
        value.caller_output_capacity_bytes,
        value.caller_output_allocation_calls,
        value.conversion_bytes,
        value.admission_bytes,
        value.admission_alignment_bytes,
        value.plan_construction_time_ns,
        value.backend_prepare_time_ns,
        value.host_submission_time_ns,
        _optional(value.support_probe_time_ns_known, value.support_probe_time_ns),
        _optional(value.device_execution_time_ns_known, value.device_execution_time_ns),
        _optional(value.enqueue_to_wait_time_ns_known, value.enqueue_to_wait_time_ns),
        _optional(value.h2d_bytes_known, value.h2d_bytes),
        _optional(value.d2h_bytes_known, value.d2h_bytes),
        _optional(value.d2d_bytes_known, value.d2d_bytes),
        _optional(value.storage_read_bytes_known, value.storage_read_bytes),
        _optional(value.foreign_device_bytes_known, value.foreign_device_bytes),
        _optional(value.foreign_pinned_bytes_known, value.foreign_pinned_bytes),
        _optional(value.allocator_bypass_count_known, value.allocator_bypass_count),
        _resource_info(value.device_resource) if value.device_resource_known else None,
        _resource_info(value.pinned_resource) if value.pinned_resource_known else None,
    )


def _pool_info(value: _PoolInfoV1) -> nvtiff.DeviceReadPoolInfo:
    return nvtiff.DeviceReadPoolInfo(
        _backend(value.backend),
        nvtiff.DeviceReadPoolPolicy(value.selection_policy),
        bool(value.default_selection),
        bool(value.retained_capacity_accounting_is_exact),
        bool(value.prepared_retained_accounting_is_exact),
        value.context,
        value.device_ordinal,
        value.decoder_count,
        value.available_decoders,
        value.live_executions,
        value.live_executions_high_water,
        value.retained_capacity_limit_bytes,
        value.retained_capacity_bytes,
        value.prepared_retained_bytes,
        value.preparation_time_ns,
        value.submission_requests,
        value.acquired_submissions,
        value.would_block_submissions,
        value.admission_capacity_bytes,
        value.admission_current_bytes,
        value.admission_peak_bytes,
        value.admission_would_block,
    )


def _pool_receipt(value: _PoolReceiptV1) -> nvtiff.DeviceReadPoolReceipt:
    return nvtiff.DeviceReadPoolReceipt(
        nvtiff.DeviceReadPoolPolicy(value.selection_policy),
        bool(value.default_selection),
        value.decoder_index,
        value.decoder_count,
        value.stream,
        value.retained_capacity_limit_bytes,
        value.retained_capacity_bytes,
        value.prepared_retained_bytes,
    )


def _native_source(dataset: Any) -> ct.c_void_p:
    source = getattr(dataset, "_source", None)
    if isinstance(source, _core.RasterSource):
        source = source._source
    if isinstance(dataset, _core.RasterSource):
        source = dataset._source
    if isinstance(source, ct.c_void_p) and source:
        return source
    raise TypeError("dataset must be an open DatasetReader or lowlevel.RasterSource")


@contextlib.contextmanager
def _locked(*owners: Any) -> Iterator[None]:
    for owner in owners:
        if isinstance(owner, MemoryResource):
            owner._require_creator_process()
    locks = sorted(
        {id(owner._lifecycle_lock): owner._lifecycle_lock for owner in owners}.values(),
        key=id,
    )
    for lock in locks:
        lock.acquire()
    try:
        yield
    finally:
        for lock in reversed(locks):
            lock.release()


def _json_call(function: Any, handle: ct.c_void_p) -> dict[str, Any]:
    return _core._json_call(function, handle)
