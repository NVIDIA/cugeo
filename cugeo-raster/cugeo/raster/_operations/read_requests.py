# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read request normalization, native reads and read receipt conversion."""

from __future__ import annotations

import ctypes as ct
import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

from .._ffi.errors import UnsupportedError
from .._ffi.arrays import _admit_read_dtype
from ..windows import _as_window, _integer_window
from .._ffi.structures import (
    _NATIVE_SAMPLE_TYPES,
    _READ_DEFAULT_MEMORY_BUDGET_BYTES,
    _ReadBatchPlanInfoV1,
    _ReadBatchReceiptV1,
    _ReadRequestSpecV1,
    _ReadResultV1,
    _ReadWorkerDecisionV1,
    _Window,
)
from .._core import (
    IoBackend,
    IoStrategy,
    ReadBackendPolicy,
    ReadBatchCompletion,
    ReadBatchMemoryResource,
    ReadBatchPlanInfo,
    ReadBatchReceipt,
    ReadPolicy,
    ReadRequest,
    ReadResult,
    ReadStatus,
    ReadWorkerDecision,
    ReadWorkerSelection,
    Window,
)

if TYPE_CHECKING:
    from .io import RasterSource


@dataclass(frozen=True, slots=True)
class _ReadSchema:
    sample_type: int
    dtype: str
    width: int
    height: int
    bands: int
    row_stride_bytes: int
    pixel_stride_bytes: int
    band_stride_bytes: int
    minimum_extent_bytes: int
    array_shape: tuple[int, ...] | None = None


def _normalize_read_requests(
    values: Sequence[ReadRequest | Window],
) -> tuple[ReadRequest, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("requests must be a nonempty sequence")
    try:
        inputs = tuple(values)
    except TypeError as error:
        raise TypeError("requests must be a nonempty sequence") from error
    if not inputs:
        raise ValueError("requests must be nonempty")
    requests = tuple(
        value
        if isinstance(value, ReadRequest)
        else ReadRequest(value, request_id=index)
        for index, value in enumerate(inputs)
    )
    request_ids = [request.request_id for request in requests]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("request_id values must be unique within a batch")
    return requests


def _read_window_abi(window: Window) -> _Window:
    window = _integer_window(window)
    return _Window(
        ct.sizeof(_Window),
        0,
        window.col_off,
        window.row_off,
        window.width,
        window.height,
    )


def _read_backend_policy(value: str | ReadBackendPolicy) -> ReadBackendPolicy:
    if isinstance(value, ReadBackendPolicy):
        return value
    choices = {
        "auto": ReadBackendPolicy.AUTO,
        "native": ReadBackendPolicy.NATIVE_TIFF,
        "native-tiff": ReadBackendPolicy.NATIVE_TIFF,
    }
    try:
        return choices[value]
    except (KeyError, TypeError) as error:
        raise ValueError("backend must be 'auto' or 'native-tiff'") from error


def _read_memory_budget(value: int) -> int:
    try:
        budget = operator.index(value)
    except TypeError as error:
        raise TypeError("memory_budget_bytes must be an integer") from error
    if budget <= 0:
        raise ValueError("memory_budget_bytes must be positive")
    if budget > (1 << 64) - 1:
        raise OverflowError("memory_budget_bytes must fit uint64")
    return budget


def _read_max_workers(value: int) -> int:
    try:
        workers = operator.index(value)
    except TypeError as error:
        raise TypeError("max_workers must be an integer") from error
    if workers < 0 or workers > 8:
        raise ValueError("max_workers must be zero or between 1 and 8")
    return workers


def _resolve_read_policy(
    policy: ReadPolicy | None,
    *,
    memory_budget_bytes: int | None,
    backend: str | ReadBackendPolicy | None,
    allow_sub_batches: bool | None,
    max_workers: int | None,
) -> ReadPolicy:
    if policy is not None:
        if not isinstance(policy, ReadPolicy):
            raise TypeError("policy must be a ReadPolicy")
        if any(
            value is not None
            for value in (memory_budget_bytes, backend, allow_sub_batches, max_workers)
        ):
            raise ValueError(
                "policy cannot be combined with individual policy keywords"
            )
        return policy
    return ReadPolicy(
        backend=ReadBackendPolicy.NATIVE_TIFF if backend is None else backend,
        memory_budget_bytes=(
            _READ_DEFAULT_MEMORY_BUDGET_BYTES
            if memory_budget_bytes is None
            else memory_budget_bytes
        ),
        allow_sub_batches=True if allow_sub_batches is None else allow_sub_batches,
        max_workers=0 if max_workers is None else max_workers,
    )


def _read_layout(value: str) -> str:
    if value not in ("bip", "bil", "bsq"):
        raise ValueError("layout must be 'bip', 'bil', or 'bsq'")
    return value


def _read_layouts(
    value: str | Sequence[str] | None, count: int
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return (_read_layout(value),) * count
    if isinstance(value, bytes):
        raise TypeError("layout must be a string or one string per request")
    try:
        layouts = tuple(value)
    except TypeError as error:
        raise TypeError("layout must be a string or one string per request") from error
    if len(layouts) != count:
        raise ValueError("layout must contain one presentation per request")
    return tuple(_read_layout(layout) for layout in layouts)


def _infer_read_layout(
    destination: Any, image: Mapping[str, Any], window: Window
) -> str:
    import numpy as np

    if not isinstance(destination, np.ndarray):
        raise TypeError("each read_many output must be a NumPy array")
    from .._ffi.arrays import _physical_layout
    _, schema = _native_read_raster(destination, image, window, "bsq")
    return _physical_layout(schema, itemsize=np.dtype(schema.dtype).itemsize)


def _read_image_info(source: "RasterSource", request: ReadRequest) -> Mapping[str, Any]:
    try:
        image = source.info["images"][request.image]
    except IndexError as error:
        raise ValueError(
            f"request {request.request_id} image index is unavailable"
        ) from error
    _integer_window(request.window, width=image["width"], height=image["height"])
    if image["dtype"] not in _NATIVE_SAMPLE_TYPES:
        raise UnsupportedError(
            f"request {request.request_id} native host reads do not support "
            f"{image['dtype']} TIFF samples"
        )
    return image


def _allocated_read_schema(
    image: Mapping[str, Any], window: Window, layout: str, out_dtype=None
) -> _ReadSchema:
    import numpy as np

    dtype = np.dtype(image["dtype"]) if out_dtype is None else out_dtype
    itemsize = dtype.itemsize
    width = window.width
    height = window.height
    bands = operator.index(image["bands"])
    if bands == 1:
        pixel_stride = itemsize
        row_stride = width * itemsize
        band_stride = itemsize
    elif layout == "bip":
        band_stride = itemsize
        pixel_stride = bands * itemsize
        row_stride = width * pixel_stride
    elif layout == "bil":
        pixel_stride = itemsize
        band_stride = width * itemsize
        row_stride = bands * band_stride
    else:
        pixel_stride = itemsize
        row_stride = width * itemsize
        band_stride = height * row_stride
    extent = (
        (height - 1) * row_stride
        + (width - 1) * pixel_stride
        + (bands - 1) * band_stride
        + itemsize
    )
    return _ReadSchema(
        _NATIVE_SAMPLE_TYPES[dtype.name],
        dtype.name,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        extent,
    )


def _allocate_read_output(schema: _ReadSchema, layout: str) -> Any:
    import numpy as np

    return np.ndarray((schema.bands, schema.height, schema.width), dtype=schema.dtype,
                      buffer=np.empty(schema.minimum_extent_bytes, dtype=np.uint8),
                      strides=(schema.band_stride_bytes, schema.row_stride_bytes, schema.pixel_stride_bytes))


def _native_read_raster(
    destination: Any,
    image: Mapping[str, Any],
    window: Window,
    layout: str,
    expected_schema: _ReadSchema | None = None,
) -> tuple[int, _ReadSchema]:
    import numpy as np

    if not isinstance(destination, np.ndarray):
        raise TypeError("each read_many output must be a NumPy array")
    height = window.height
    width = window.width
    bands = operator.index(image["bands"])
    from ..io._dtype import admit
    dtype = admit(destination.dtype)
    if not destination.flags.writeable:
        raise ValueError("read_many outputs must be writable")
    if any(stride <= 0 for stride in destination.strides):
        raise ValueError("negative and zero read_many output strides are not supported")
    if any(stride % dtype.itemsize for stride in destination.strides):
        raise ValueError("read_many output strides must be sample-aligned")
    if int(destination.ctypes.data) % dtype.alignment:
        raise ValueError("read_many output data must be sample-aligned")
    shape = tuple(destination.shape)
    if shape == (height, width) and bands == 1:
        row_stride, pixel_stride = destination.strides
        band_stride = dtype.itemsize
    elif shape == (bands, height, width):
        band_stride, row_stride, pixel_stride = destination.strides
    else:
        raise ValueError(f"output must have shape {(bands, height, width)} (or HW for a scalar band)")
    extent = (
        (height - 1) * row_stride
        + (width - 1) * pixel_stride
        + (bands - 1) * band_stride
        + dtype.itemsize
    )
    from .._ffi.arrays import _validate_forward_extent
    _validate_forward_extent(destination, extent)
    schema_fields = (
        _NATIVE_SAMPLE_TYPES[dtype.name],
        dtype.name,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        extent,
    )
    if expected_schema is not None:
        if schema_fields != (
            expected_schema.sample_type,
            expected_schema.dtype,
            expected_schema.width,
            expected_schema.height,
            expected_schema.bands,
            expected_schema.row_stride_bytes,
            expected_schema.pixel_stride_bytes,
            expected_schema.band_stride_bytes,
            expected_schema.minimum_extent_bytes,
        ):
            raise ValueError(
                "output does not match the plan's layout, dtype, shape, or strides"
            )
        return int(destination.ctypes.data), expected_schema
    schema = _ReadSchema(
        *schema_fields, array_shape=shape,
    )
    return int(destination.ctypes.data), schema


def _planned_read_validator(schema: _ReadSchema, layout: str) -> tuple[Any, ...]:
    import numpy as np

    dtype = np.dtype(schema.dtype)
    shape = schema.array_shape or (schema.bands, schema.height, schema.width)
    axes = (0, 1, None) if len(shape) == 2 else (1, 2, 0)
    shape_error = f"output must have shape {shape}"
    return dtype, shape, axes, dtype.itemsize, dtype.alignment, shape_error


def _planned_read_pointer(
    destination: Any, schema: _ReadSchema, validator: tuple[Any, ...]
) -> int:
    import numpy as np

    dtype, shape, axes, itemsize, alignment, shape_error = validator
    if not isinstance(destination, np.ndarray):
        raise TypeError("each read_many output must be a NumPy array")
    _admit_read_dtype(destination.dtype, dtype)
    if not destination.flags.writeable:
        raise ValueError("read_many outputs must be writable")
    strides = destination.strides
    if any(stride <= 0 for stride in strides):
        raise ValueError("negative and zero read_many output strides are not supported")
    if any(stride % itemsize for stride in strides):
        raise ValueError("read_many output strides must be sample-aligned")
    pointer = int(destination.ctypes.data)
    if pointer % alignment:
        raise ValueError("read_many output data must be sample-aligned")
    if destination.shape != shape:
        raise ValueError(shape_error)
    row_axis, pixel_axis, band_axis = axes
    row_stride = strides[row_axis]
    pixel_stride = strides[pixel_axis]
    band_stride = itemsize if band_axis is None else strides[band_axis]
    extent = (
        (schema.height - 1) * row_stride
        + (schema.width - 1) * pixel_stride
        + (schema.bands - 1) * band_stride
        + itemsize
    )
    if (
        row_stride != schema.row_stride_bytes
        or pixel_stride != schema.pixel_stride_bytes
        or band_stride != schema.band_stride_bytes
        or extent != schema.minimum_extent_bytes
    ):
        raise ValueError(
            "output does not match the plan's layout, dtype, shape, or strides"
        )
    from .._ffi.arrays import _validate_forward_extent
    _validate_forward_extent(destination, extent)
    return pointer


def _read_spec(request: ReadRequest, schema: _ReadSchema) -> _ReadRequestSpecV1:
    value = _ReadRequestSpecV1()
    value.abi_size = ct.sizeof(_ReadRequestSpecV1)
    value.request_id = request.request_id
    value.image_index = request.image
    value.window = _read_window_abi(request.window)
    value.destination_sample_type = schema.sample_type
    value.destination_residency = 1
    value.destination_width = schema.width
    value.destination_height = schema.height
    value.destination_bands = schema.bands
    value.destination_row_stride_bytes = schema.row_stride_bytes
    value.destination_pixel_stride_bytes = schema.pixel_stride_bytes
    value.destination_band_stride_bytes = schema.band_stride_bytes
    value.minimum_extent_bytes = schema.minimum_extent_bytes
    return value


def _read_plan_info(value: _ReadBatchPlanInfoV1) -> ReadBatchPlanInfo:
    return ReadBatchPlanInfo(
        value.plan_id,
        value.request_count,
        ReadBackendPolicy(value.backend_policy),
        IoBackend(value.planned_backend),
        IoStrategy(value.planned_io_strategy),
        bool(value.allow_sub_batches),
        value.max_workers,
        value.worker_count,
        value.memory_budget_bytes,
        value.payload_arena_required_bytes,
        value.payload_arena_alignment_bytes,
        value.peak_encoded_staging_bytes,
        value.peak_endian_conversion_scratch_bytes,
        value.schedule_bytes,
        value.workspace_io_scratch_bytes,
        value.worker_stack_count,
        value.worker_stack_bytes,
        value.worker_queue_requested_bytes,
        value.worker_queue_capacity,
        value.total_retained_host_requested_bytes,
        value.retained_allocation_count,
        ReadBatchMemoryResource(value.retained_heap_memory_resource),
        ReadBatchMemoryResource(value.worker_stack_memory_resource),
        bool(value.requested_byte_accounting_is_exact),
        bool(value.allocator_bytes_are_exact),
        bool(value.allocator_bytes_are_measured),
        value.chunk_cache_capacity_bytes,
        value.chunk_cache_resident_bytes,
        value.chunk_cache_high_water_bytes,
        value.device_bytes,
        value.pinned_host_bytes,
        value.host_to_device_transfer_bytes,
        value.device_to_host_transfer_bytes,
        value.codec_scratch_bytes,
        value.planned_subbatch_count,
        value.unique_blocks,
        value.duplicate_blocks,
        value.requested_bytes,
        value.stored_bytes,
        value.decoded_bytes,
        value.output_bytes,
        value.conversion_bytes,
        value.minimum_required_bytes,
        value.peak_planned_live_bytes,
        value.read_amplification if value.has_read_amplification else None,
    )


def _read_worker_decision(value: _ReadWorkerDecisionV1) -> ReadWorkerDecision:
    return ReadWorkerDecision(
        ReadWorkerSelection(value.selection),
        int(value.worker_count),
        int(value.output_bytes),
        int(value.automatic_threshold_bytes),
        int(value.candidate_jobs),
    )


def _read_result(value: _ReadResultV1) -> ReadResult:
    return ReadResult(
        value.request_id,
        ReadStatus(value.status),
        IoBackend(value.actual_backend),
        IoStrategy(value.actual_io_strategy),
        value.selected_blocks,
        value.requested_bytes,
        value.stored_bytes,
        value.decoded_bytes,
        value.output_bytes,
        value.conversion_bytes,
    )


def _read_receipt(value: _ReadBatchReceiptV1) -> ReadBatchReceipt:
    return ReadBatchReceipt(
        value.plan_id,
        ReadBatchCompletion(value.completion),
        IoBackend(value.actual_backend),
        IoStrategy(value.actual_io_strategy),
        value.worker_count,
        value.request_count,
        value.completed_requests,
        value.completed_prefix,
        value.cancelled_requests,
        value.failed_requests,
        value.system_calls,
        value.storage_read_time_ns,
        value.decode_endian_predictor_time_ns,
        value.scatter_conversion_time_ns,
        value.unique_blocks,
        value.duplicate_blocks,
        value.requested_bytes,
        value.stored_bytes,
        value.decoded_bytes,
        value.output_bytes,
        value.conversion_bytes,
        value.cache_hits,
        value.subbatch_count,
        value.peak_planned_live_bytes,
        value.active_payload_high_water_bytes,
        value.transient_host_high_water_bytes,
        value.retained_plan_requested_bytes,
        value.execution_allocation_count,
        value.execution_allocation_bytes,
        ReadBatchMemoryResource(value.execution_memory_resource),
        bool(value.execution_requested_byte_accounting_is_exact),
        bool(value.execution_allocator_bytes_are_exact),
        bool(value.execution_allocator_bytes_are_measured),
        value.physical_storage_range_count,
        value.device_bytes,
        value.pinned_host_bytes,
        value.host_to_device_transfer_bytes,
        value.device_to_host_transfer_bytes,
        value.codec_scratch_bytes,
        value.read_amplification if value.has_read_amplification else None,
    )


def _native_read_descriptor(destination, bands):
    from .._ffi.structures import _NativeRasterV1
    import ctypes as ct
    pointer, schema = _native_read_raster(
        destination, {"bands": bands, "dtype": destination.dtype.name},
        Window(0, 0, destination.shape[-1], destination.shape[-2]), "bsq")
    native_destination = _NativeRasterV1()
    native_destination.abi_size = ct.sizeof(native_destination)
    native_destination.sample_type = schema.sample_type
    native_destination.residency = 1
    native_destination.data = pointer
    native_destination.extent_bytes = schema.minimum_extent_bytes
    native_destination.width, native_destination.height = schema.width, schema.height
    native_destination.bands = schema.bands
    native_destination.row_stride_bytes = schema.row_stride_bytes
    native_destination.pixel_stride_bytes = schema.pixel_stride_bytes
    native_destination.band_stride_bytes = schema.band_stride_bytes
    return native_destination
