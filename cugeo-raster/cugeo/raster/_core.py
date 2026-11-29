# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .rpc import RPC


import ctypes as ct
import enum
import importlib.util
import json
import os
import operator
import pathlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

from ._ffi.errors import (
    CugeoRasterError,
    ReadBatchError,
    operation_context,
    RPCError,
    OrthorectifyFileError,
    UnsupportedError,
    check_cuda_result as _check_cuda,
    check_result as _check,
    error_record as _error,
    native_failure as _native_failure,
)


class PixelStatus(enum.IntEnum):
    VALID = 0
    OUTSIDE_SOURCE = 1
    SOURCE_NODATA = 2
    COORDINATE_FAILURE = 3
    TERRAIN_FAILURE = 4
    SENSOR_FAILURE = 5


class SensorResult(enum.IntEnum):
    SUCCESS = 0
    OUTSIDE_FOOTPRINT = 1
    NUMERICAL_FAILURE = 2


class CandidateStatus(enum.IntEnum):
    VALID = 0
    MASKED = 1
    OUTSIDE_SOURCE = 2
    SOURCE_NODATA = 3
    COORDINATE_FAILURE = 4
    TERRAIN_FAILURE = 5
    SENSOR_FAILURE = 6
    SOURCE_FAILURE = 7


class CompositePixelStatus(enum.IntEnum):
    VALID = 0
    NO_OBSERVATIONS = 1
    NUMERICAL_FAILURE = 2
    MASKED = 16
    OUTSIDE_SOURCE = 17
    SOURCE_NODATA = 18
    COORDINATE_FAILURE = 19
    TERRAIN_FAILURE = 20
    SENSOR_FAILURE = 21
    SOURCE_FAILURE = 22


class ReadBackendPolicy(enum.IntEnum):
    AUTO = 1
    NATIVE_TIFF = 2


class IoBackend(enum.IntEnum):
    UNAVAILABLE = 0
    NATIVE_TIFF = 1
    NVTIFF = 2
    NVIMAGECODEC = 3


class IoStrategy(enum.IntEnum):
    UNKNOWN = 0
    UNAVAILABLE = 1
    DIRECT_PREAD = 2
    DIRECT_PREADV_SCATTER = 3
    BOUNDED_ROW_STAGING = 4
    BOUNDED_CHUNK_CACHE = 5
    BOUNDED_CACHE_AND_ROW_STAGING = 6
    BOUNDED_CHUNK_STAGING = 7


class ReadStatus(enum.IntEnum):
    PENDING = 0
    COMPLETED = 1
    CANCELLED = 2
    FAILED = 3


ReadRequestStatus = ReadStatus


class ReadBatchCompletion(enum.IntEnum):
    COMPLETE = 1
    CANCELLED = 2
    FAILED = 3


class ReadBatchMemoryResource(enum.IntEnum):
    RUST_GLOBAL_ALLOCATOR = 1
    SYSTEM_THREAD_STACK = 2


class ReadWorkerSelection(enum.IntEnum):
    EXPLICIT = 1
    AUTOMATIC_SMALL_OUTPUT = 2
    AUTOMATIC_LARGE_OUTPUT = 3


@dataclass(frozen=True, slots=True)
class ReadWorkerDecision:
    selection: ReadWorkerSelection
    worker_count: int
    output_bytes: int
    automatic_threshold_bytes: int
    candidate_jobs: int


class PreparedLayoutCopyPolicy(enum.IntEnum):
    AUTO = 1
    SERIAL = 2
    REQUIRE_THREADED = 3


class PreparedLayoutCopyRoute(enum.IntEnum):
    SERIAL = 1
    PERSISTENT_WORKERS = 2


@dataclass(frozen=True, slots=True)
class ReadPolicy:
    """Frozen batch policy with a total plan-retained requested-capacity budget."""

    backend: str | ReadBackendPolicy = ReadBackendPolicy.NATIVE_TIFF
    memory_budget_bytes: int = 64 * 1024 * 1024
    allow_sub_batches: bool = True
    max_workers: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", _read_backend_policy(self.backend))
        object.__setattr__(
            self, "memory_budget_bytes", _read_memory_budget(self.memory_budget_bytes)
        )
        if not isinstance(self.allow_sub_batches, bool):
            raise TypeError("allow_sub_batches must be a bool")
        object.__setattr__(self, "max_workers", _read_max_workers(self.max_workers))


from .windows import Window


@dataclass(frozen=True, slots=True)
class ReadRequest:
    window: Window
    image: int = 0
    request_id: int = 0

    def __post_init__(self) -> None:
        from .windows import _integer_window
        window = _integer_window(self.window)
        try:
            image = operator.index(self.image)
        except TypeError as error:
            raise TypeError("image must be an integer") from error
        try:
            request_id = operator.index(self.request_id)
        except TypeError as error:
            raise TypeError("request_id must be an integer") from error
        if image < 0:
            raise ValueError("image must be nonnegative")
        if request_id < 0:
            raise ValueError("request_id must be nonnegative")
        if image > (1 << 64) - 1 or request_id > (1 << 64) - 1:
            raise OverflowError("image and request_id must fit uint64")
        object.__setattr__(self, "window", window)
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "request_id", request_id)


@dataclass(frozen=True, slots=True)
class ReadBatchPlanInfo:
    plan_id: int
    request_count: int
    backend_policy: ReadBackendPolicy
    planned_backend: IoBackend
    planned_io_strategy: IoStrategy
    allow_sub_batches: bool
    max_workers: int
    worker_count: int
    memory_budget_bytes: int
    payload_arena_required_bytes: int
    payload_arena_alignment_bytes: int
    peak_encoded_staging_bytes: int
    peak_endian_conversion_scratch_bytes: int
    schedule_bytes: int
    workspace_io_scratch_bytes: int
    worker_stack_count: int
    worker_stack_bytes: int
    worker_queue_requested_bytes: int
    worker_queue_capacity: int
    total_retained_host_requested_bytes: int
    retained_allocation_count: int
    retained_heap_memory_resource: ReadBatchMemoryResource
    worker_stack_memory_resource: ReadBatchMemoryResource
    requested_byte_accounting_is_exact: bool
    allocator_bytes_are_exact: bool
    allocator_bytes_are_measured: bool
    chunk_cache_capacity_bytes: int
    chunk_cache_resident_bytes: int
    chunk_cache_high_water_bytes: int
    device_bytes: int
    pinned_host_bytes: int
    host_to_device_transfer_bytes: int
    device_to_host_transfer_bytes: int
    codec_scratch_bytes: int
    planned_subbatch_count: int
    unique_blocks: int
    duplicate_blocks: int
    requested_bytes: int
    stored_bytes: int
    decoded_bytes: int
    output_bytes: int
    conversion_bytes: int
    minimum_required_bytes: int
    peak_planned_live_bytes: int
    read_amplification: float | None


@dataclass(frozen=True, slots=True)
class ReadResult:
    request_id: int
    status: ReadStatus
    actual_backend: IoBackend
    actual_io_strategy: IoStrategy
    selected_blocks: int
    requested_bytes: int
    stored_bytes: int
    decoded_bytes: int
    output_bytes: int
    conversion_bytes: int


@dataclass(frozen=True, slots=True)
class ReadBatchReceipt:
    plan_id: int
    completion: ReadBatchCompletion
    actual_backend: IoBackend
    actual_io_strategy: IoStrategy
    worker_count: int
    request_count: int
    completed_requests: int
    completed_prefix: int
    cancelled_requests: int
    failed_requests: int
    system_calls: int | None
    storage_read_time_ns: int | None
    decode_endian_predictor_time_ns: int | None
    scatter_conversion_time_ns: int | None
    unique_blocks: int | None
    duplicate_blocks: int | None
    requested_bytes: int
    stored_bytes: int | None
    decoded_bytes: int | None
    output_bytes: int
    conversion_bytes: int
    cache_hits: int | None
    subbatch_count: int
    peak_planned_live_bytes: int | None
    active_payload_high_water_bytes: int | None
    transient_host_high_water_bytes: int | None
    retained_plan_requested_bytes: int | None
    execution_allocation_count: int | None
    execution_allocation_bytes: int | None
    execution_memory_resource: ReadBatchMemoryResource | None
    execution_requested_byte_accounting_is_exact: bool
    execution_allocator_bytes_are_exact: bool
    execution_allocator_bytes_are_measured: bool
    physical_storage_range_count: int | None
    device_bytes: int
    pinned_host_bytes: int | None
    host_to_device_transfer_bytes: int | None
    device_to_host_transfer_bytes: int | None
    codec_scratch_bytes: int | None
    read_amplification: float | None

    @property
    def completed_prefix_count(self) -> int:
        return self.completed_prefix


@dataclass(frozen=True, slots=True)
class ReadBatch:
    outputs: tuple[Any, ...]
    results: tuple[ReadResult, ...]
    receipt: ReadBatchReceipt


@dataclass(frozen=True, slots=True)
class LayoutCopyReceipt:
    source_layout: str
    destination_layout: str
    source_residency: str
    destination_residency: str
    backend: str
    path: str
    logical_bytes: int
    output_bytes: int
    conversion_bytes: int
    copy_bytes: int
    allocation_count: int
    allocated_bytes: int
    host_to_device_transfer_bytes: int
    device_to_host_transfer_bytes: int
    device_to_device_copy_bytes: int
    execution_time_ns: int


@dataclass(frozen=True, slots=True)
class LayoutCopyResult:
    array: Any
    receipt: LayoutCopyReceipt


@dataclass(frozen=True, slots=True)
class ComputeReceipt:
    """Route and byte accounting for one bound affine-family execution."""

    source_layout: str | None
    destination_layout: str
    route: str
    backend: str
    timing_boundary: str
    logical_bytes: int
    output_bytes: int
    copy_bytes: int
    layout_conversion_bytes: int
    allocation_count: int
    allocated_bytes: int
    host_to_device_transfer_bytes: int
    device_to_host_transfer_bytes: int
    device_to_device_transfer_bytes: int
    preparation_time_ns: int
    submission_time_ns: int | None
    execution_time_ns: int | None
    total_time_ns: int
    preparation_allocation_count: int = 0
    preparation_allocated_bytes: int = 0
    scratch_bytes: int = 0
    workspace_bytes: int = 0
    wait_count: int = 0
    retained_source_bytes: int | None = None
    retained_destination_bytes: int | None = None
    geometry_planning: dict[str, int | None] | None = None



@dataclass(frozen=True, slots=True)
class PreparedLayoutCopyMemory:
    route: PreparedLayoutCopyRoute
    worker_count: int
    worker_thread_count: int
    worker_stack_count: int
    owner_control_requested_bytes: int
    worker_stack_bytes: int
    worker_handle_requested_bytes: int
    shared_control_requested_bytes: int
    queue_requested_bytes: int
    retained_allocation_count: int
    retained_heap_requested_bytes: int
    total_retained_host_requested_bytes: int
    minimum_memory_budget_bytes: int
    required_alignment: int
    memory_resource: str
    requested_byte_accounting_is_exact: bool
    allocator_bytes_are_exact: bool
    allocator_bytes_are_measured: bool


@dataclass(frozen=True, slots=True)
class PreparedLayoutCopyReceipt:
    copy: LayoutCopyReceipt
    route: PreparedLayoutCopyRoute
    worker_count: int
    retained_host_requested_bytes: int
    retained_host_high_water_bytes: int
    execution_allocation_count: int
    execution_allocated_bytes: int
    memory_resource: str
    requested_byte_accounting_is_exact: bool
    allocator_bytes_are_exact: bool
    allocator_bytes_are_measured: bool


@dataclass(frozen=True, slots=True)
class PreparedLayoutCopyResult:
    array: Any
    receipt: PreparedLayoutCopyReceipt


class SensorEvaluation(NamedTuple):
    status: SensorResult
    sample: float | None
    line: float | None

    @property
    def success(self) -> bool:
        return self.status is SensorResult.SUCCESS


from ._ffi.structures import (
    _Error,
    _WarpOptions,
    _Raster,
    _Jpeg2000InfoV1,
    _Jpeg2000GeoreferenceV1,
    _Jpeg2000PrepareOptionsV1,
    _Jpeg2000SelectionV1,
    _Jpeg2000PrepareReceiptV1,
    _Jpeg2000ExecutionReceiptV1,
    _Jpeg2000BatchOptionsV1,
    _Jpeg2000BatchOutputV1,
    _Jpeg2000BatchReceiptV1,
    _Jpeg2000AffineOptionsV1,
    _Jpeg2000WindowOptions,
    _DecodeSamplingIo,
    _Jpeg2000AffinePrepareReceiptV1,
    _Jpeg2000AffineExecutionReceiptV1,
    _LayoutCopyIoV1,
    _LayoutCopyReceiptV1,
    _ComputeReceiptV1,
    _PreparedLayoutCopyOptionsV1,
    _PreparedLayoutCopyMemoryV1,
    _PreparedLayoutCopyReceiptV1,
    _NativeRasterV1,
    _WarpIo,
    _Window,
    _ReadPolicyV1,
    _ReadRequestSpecV1,
    _ReadRequestV1,
    _ReadBatchPlanInfoV1,
    _ReadResultV1,
    _ReadWorkerDecisionV1,
    _ReadBatchReceiptV1,
    _Grid,
    _ReprojectOptions,
    _RpcModelV1,
    _TerrainOptionsV1,
    _OrthorectOptionsV1,
    _TerrainIoV1,
    _OrthorectTileV1,
    _GeometryResultV1,
    _OrthorectResultV1,
    _OrthorectIoV1,
    _OrthorectFileOptionsV1,
    _OrthorectFileOutputV1,
    _ReducerOptionsV1,
    _CompositeOptionsV1,
    _CompositeTileV1,
    _CompositeCandidateV1,
    _CompositeOutputV1,
    _CompositeComputeReceiptV2,
    _DTYPES,
    _LAYOUT_PRESENTATIONS,
    _LAYOUT_DETAILS,
    _LAYOUT_COPY_PATHS,
    _COMPUTE_ROUTES,
    _COMPUTE_BACKENDS,
    _COMPUTE_TIMING_BOUNDARIES,
    _COMPOSITE_DTYPES,
    _COMPOSITE_DTYPE_NAMES,
    _COMPOSITE_BACKENDS,
    _COMPOSITE_PHASES,
    _COMPOSITE_MEMORY_SCOPES,
    _COMPOSITE_ROUTES,
    _NATIVE_SAMPLE_TYPES,
    _READ_DEFAULT_MEMORY_BUDGET_BYTES,
    _TERRAIN_DTYPES,
)
from ._ffi.library import (
    _abort_process,
    _close_raw_handle_or_abort,
    _configure_nvimagecodec_extensions,
    _lib,
    _library_path,
)
from ._ffi.lifecycle import HandleLifecycle


_RPC_MODEL_LIFECYCLE = HandleLifecycle("_model")


def _json_call(function: Any, *prefix: Any) -> dict[str, Any]:
    required = ct.c_size_t()
    error = _error()
    _check(function(*prefix, None, 0, ct.byref(required), ct.byref(error)), error)
    output = ct.create_string_buffer(required.value)
    _check(
        function(*prefix, output, len(output), ct.byref(required), ct.byref(error)),
        error,
    )
    return json.loads(output.value)


def _composite_layout_receipt(
    value: _CompositeComputeReceiptV2, *, destination: bool
) -> dict[str, Any] | None:
    prefix = "destination" if destination else "source"
    if not getattr(value, f"{prefix}_present"):
        return None
    layout = _LAYOUT_DETAILS.get(getattr(value, f"{prefix}_layout"))
    route = _COMPOSITE_ROUTES.get(getattr(value, f"{prefix}_route"))
    if layout is None or route is None:
        raise CugeoRasterError(f"native composite receipt has unknown {prefix} layout or route")
    return {
        "layout": layout,
        "row_stride_bytes": getattr(value, f"{prefix}_row_stride_bytes"),
        "element_bytes": getattr(value, f"{prefix}_element_bytes"),
        "pixel_stride_bytes": getattr(value, f"{prefix}_pixel_stride_bytes"),
        "band_stride_bytes": getattr(value, f"{prefix}_band_stride_bytes"),
        "logical_bytes": getattr(value, f"{prefix}_logical_bytes"),
        "addressed_bytes": getattr(value, f"{prefix}_addressed_bytes"),
        "route": route,
    }


def _composite_compute_receipt(function: Any, handle: Any) -> dict[str, Any]:
    """Query and translate the authoritative typed composite receipt."""
    value = _CompositeComputeReceiptV2()
    value.abi_size = ct.sizeof(_CompositeComputeReceiptV2)
    error = _error()
    _check(function(handle, ct.byref(value), ct.byref(error)), error)
    backend = _COMPOSITE_BACKENDS.get(value.backend)
    phase = _COMPOSITE_PHASES.get(value.phase)
    candidate_dtype = _COMPOSITE_DTYPE_NAMES.get(value.candidate_dtype)
    output_dtype = _COMPOSITE_DTYPE_NAMES.get(value.output_dtype)
    memory_scope = _COMPOSITE_MEMORY_SCOPES.get(value.memory_scope)
    if None in (backend, phase, candidate_dtype, output_dtype, memory_scope):
        raise CugeoRasterError("native composite receipt contains an unknown enum value")
    common = {
        "schema_version": value.schema_version,
        "backend": backend,
        "phase": phase,
        "candidate_dtype": candidate_dtype,
        "output_dtype": output_dtype,
        "bands": value.bands,
        "passes": value.passes,
        "last_source": _composite_layout_receipt(value, destination=False),
        "destination": _composite_layout_receipt(value, destination=True),
        "source_submissions": {
            "f64_pixel_major": value.f64_source_submissions,
            "single_band": value.single_band_submissions,
            "bip": value.bip_submissions,
            "bsq": value.bsq_submissions,
            "bil": value.bil_submissions,
            "general": value.general_submissions,
        },
        "layout_conversion_bytes": value.layout_conversion_bytes,
        "copy_bytes": value.copy_bytes,
        "semantic_conversion": {
            "native_to_f64_input_bytes": value.native_to_f64_input_bytes,
            "native_to_f64_output_bytes": value.native_to_f64_output_bytes,
            "accumulator_to_native_input_bytes": (
                value.accumulator_to_native_input_bytes
            ),
            "accumulator_to_native_output_bytes": (
                value.accumulator_to_native_output_bytes
            ),
            "bytes_exact": bool(value.semantic_conversion_bytes_exact),
        },
        "transfers": {
            "host_to_device_bytes": value.host_to_device_transfer_bytes,
            "device_to_host_bytes": value.device_to_host_transfer_bytes,
            "device_to_device_bytes": value.device_to_device_copy_bytes,
        },
        "memory": {
            "scope": memory_scope,
            "caller_state_bytes": value.caller_state_bytes,
            "caller_state_extent_bytes": value.caller_state_extent_bytes,
            "caller_scratch_bytes": value.caller_scratch_bytes,
            "caller_scratch_extent_bytes": value.caller_scratch_extent_bytes,
            "library_allocation_count": value.library_allocation_count,
            "library_allocated_bytes": value.library_allocated_bytes,
            "active_high_water_bytes": value.active_memory_high_water_bytes,
            "library_allocation_count_exact": bool(
                value.library_allocation_count_exact
            ),
            "library_allocated_bytes_exact": bool(value.library_allocated_bytes_exact),
            "active_high_water_exact": bool(value.active_memory_high_water_exact),
            "allocator_overhead_measured": False,
        },
        "resources": {"cuda_event_count": value.cuda_event_count},
        "timing": {
            "enqueue_ns": value.enqueue_time_ns,
            "completion_ns": value.completion_time_ns,
            "enqueue_scope": "host-api-submit-wall",
            "completion_scope": "host-observation-wall",
            "completion_observed": bool(value.completion_observed),
        },
    }
    common["cuda_backend_built"] = bool(value.cuda_backend_built)
    return common


def capabilities() -> dict[str, Any]:
    return _json_call(_lib().cugeo_raster_capabilities)


def _rpc_values_from_geotiff(
    value: Sequence[float],
) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(
            "GeoTIFF RPC values must be a sequence of numbers"
        )
    try:
        values = tuple(float(coefficient) for coefficient in value)
    except TypeError as error:
        raise TypeError("GeoTIFF RPC values must be an iterable of numbers") from error
    if len(values) != 92:
        raise ValueError("GeoTIFF RPC metadata must contain exactly 92 values")
    return values


class RpcModel:
    """Owned native sensor with plain RPC coefficients and optional correction.

    correction is six finite (a0,a1,a2,b0,b1,b2) parameters applied before
    corner conversion; singular maps support forward geometry. Plain metadata
    export refuses code 2 for nonidentity state. Buffers are copied at creation.
    """

    @operation_context("rpc.model", invalid=RPCError)
    def __init__(self, geotiff_values: Sequence[float] | RPC, *, correction=None) -> None:
        metadata = isinstance(geotiff_values, RPC)
        from .rpc import _creation_values
        values = _rpc_values_from_geotiff(_creation_values(geotiff_values) if metadata else geotiff_values)
        descriptor = _RpcModelV1(
            ct.sizeof(_RpcModelV1),
            int(metadata),
            (ct.c_double * 92)(*values),
            (ct.c_uint64 * 4)(),
        )
        self._model = ct.c_void_p()
        from ._rpc_transform import _correction_array
        correction = None if correction is None else _correction_array(correction)
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_sensor_model_create_rpc(
                    ct.byref(descriptor), correction, ct.byref(self._model), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_sensor_model_close_v1,
                self._model,
                cleanup_error,
            )
            raise

    @classmethod
    def from_geotiff(cls, metadata: Sequence[float] | RPC, *, correction=None) -> "RpcModel":
        """Create from 92 raw model values or detached RPC metadata."""
        return cls(metadata, correction=correction)

    @property
    def geotiff_values(self):
        """Export 92 plain RPC values; nonidentity correction refuses code 2."""
        values = (ct.c_double * 92)()
        required = ct.c_size_t()
        error = _error()
        _check(_lib().cugeo_raster_sensor_model_rpc_values(self._model, values, 92, ct.byref(required), ct.byref(error)), error)
        return tuple(values)

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_sensor_model_explain, self._model)

    def evaluate(
        self, longitude: float, latitude: float, height: float
    ) -> SensorEvaluation:
        """Evaluate ground coordinates with an explicit sensor result status."""
        sample = ct.c_double()
        line = ct.c_double()
        result = ct.c_uint32()
        error = _error()
        _check(
            _lib().cugeo_raster_sensor_model_ground_to_pixel(
                self._model,
                longitude,
                latitude,
                height,
                ct.byref(sample),
                ct.byref(line),
                ct.byref(result),
                ct.byref(error),
            ),
            error,
        )
        status = SensorResult(result.value)
        if status is SensorResult.SUCCESS:
            return SensorEvaluation(status, sample.value, line.value)
        return SensorEvaluation(status, None, None)

    def ground_to_pixel(
        self, longitude: float, latitude: float, height: float
    ) -> SensorEvaluation:
        return self.evaluate(longitude, latitude, height)

    def uncertainty(self, points_ecef, noise=None, known=None, *, frame_anchor,
                    observation_epoch, step_metres, out=None, statuses=None,
                    stream=None, memory_budget_bytes=512*1024*1024, context=None):
        """Predict uncertainty in an explicit static WGS84 ENU frame.

        points_ecef is packed Float64 (N,3), EPSG:4978 metres. noise is (N,41):
        correction6x6 in (a0,a1,a2,b0,b1,b2), mensuration2x2 in sample/line,
        then Up variance. These three zero-mean Gaussian blocks are independent.
        known UInt8 bits 1/2/4 declare each block (default all supplied blocks).
        Missing noise yields typed unknown regardless of known bits or RPC tags.
        frame_anchor is longitude/latitude degrees and ellipsoidal metres;
        observation_epoch is a caller decimal-year declaration, no epoch mapping.
        Height noise is along this frame's Up. Ground partials use the explicit
        central ECEF step_metres. Outputs retain caller identity; CUDA execution
        is asynchronous on the current/explicit stream with retained owners.
        Raw context handles remain caller-lived; a context object is retained.
        """
        from ._rpc_uncertainty import uncertainty
        return uncertainty(self, points_ecef, noise, known, frame_anchor=frame_anchor,
                           observation_epoch=observation_epoch, step_metres=step_metres,
                           out=out, statuses=statuses, stream=stream,
                           memory_budget_bytes=memory_budget_bytes, context=context)

    def close(self) -> None:
        _RPC_MODEL_LIFECYCLE.close(
            self, _lib().cugeo_raster_sensor_model_close_v1, _error, _check
        )

    def __enter__(self) -> "RpcModel":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _RPC_MODEL_LIFECYCLE.finalize(self, _abort)



def _orthorect_tile(tile: Sequence[int]) -> _OrthorectTileV1:
    values = tuple(operator.index(value) for value in tile)
    if len(values) != 4 or any(value < 0 for value in values):
        raise ValueError("tile must be nonnegative (x, y, width, height)")
    return _OrthorectTileV1(
        ct.sizeof(_OrthorectTileV1),
        0,
        *values,
        (ct.c_uint64 * 4)(),
    )


def _geometry_result() -> _GeometryResultV1:
    value = _GeometryResultV1()
    value.abi_size = ct.sizeof(_GeometryResultV1)
    return value


def _orthorect_result() -> _OrthorectResultV1:
    value = _OrthorectResultV1()
    value.abi_size = ct.sizeof(_OrthorectResultV1)
    return value


def _window_from_result(value: Any) -> tuple[int, int, int, int] | None:
    if not value.has_source_window:
        return None
    return (
        int(value.source_x),
        int(value.source_y),
        int(value.source_width),
        int(value.source_height),
    )


def _failure_counts(value: Any) -> dict[str, int]:
    return {
        "horizontal_coordinate": int(value.horizontal_coordinate_failures),
        "terrain_coordinate": int(value.terrain_coordinate_failures),
        "terrain_coverage": int(value.terrain_coverage_failures),
        "terrain_nodata": int(value.terrain_nodata_failures),
        "terrain_vertical": int(value.terrain_vertical_failures),
        "sensor_footprint": int(value.sensor_footprint_failures),
        "sensor_numerical": int(value.sensor_numerical_failures),
        "source_coverage": int(value.source_coverage_failures),
        "source_nodata": int(value.source_nodata_failures),
    }


def _geometry_result_dict(value: _GeometryResultV1) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "tile": (
            int(value.tile_x),
            int(value.tile_y),
            int(value.tile_width),
            int(value.tile_height),
        ),
        "source_window": _window_from_result(value),
        "eligible_pixels": int(value.eligible_pixels),
        "rejected_pixels": int(value.rejected_pixels),
        "failures": _failure_counts(value),
    }


def _orthorect_result_dict(value: _OrthorectResultV1) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "tile": (
            int(value.tile_x),
            int(value.tile_y),
            int(value.tile_width),
            int(value.tile_height),
        ),
        "source_window": _window_from_result(value),
        "source_origin": (
            (int(value.source_origin_x), int(value.source_origin_y))
            if value.has_source_origin
            else None
        ),
        "valid_pixels": int(value.valid_pixels),
        "failures": _failure_counts(value),
    }


from ._ffi.arrays import (
    _bitmap,
    _composite_raster,
    _cuda_array_producer_stream,
    _cuda_interface,
    _device_byte_buffer_info,
    _cuda_stream,
    _layout_copy_raster,
    _normalize_shape,
    _packed_host_array,
    _raster,
    _require_cuda_array_ready,
    _shape,
    _typed_pointer,
    _validity_bits,
)
def _layout_copy_io_value(
    source: Any,
    destination: Any,
) -> _LayoutCopyIoV1:
    source_descriptor, source_shape = _layout_copy_raster(
        source, writable=False
    )
    destination_descriptor, destination_shape = _layout_copy_raster(
        destination, writable=True
    )
    if destination_shape != source_shape:
        raise ValueError("layout-copy source and destination logical shapes must match")
    if destination.dtype != source.dtype:
        raise ValueError("layout-copy source and destination dtypes must match")
    return _LayoutCopyIoV1(
        ct.sizeof(_LayoutCopyIoV1),
        0,
        1,
        1,
        source_descriptor,
        destination_descriptor,
        (ct.c_uint64 * 4)(),
    )


def _layout_copy_receipt(
    native: _LayoutCopyReceiptV1,
    *,
    allocation_count: int | None = None,
    allocated_bytes: int | None = None,
) -> LayoutCopyReceipt:
    return LayoutCopyReceipt(
        source_layout=_LAYOUT_DETAILS[int(native.source_layout)],
        destination_layout=_LAYOUT_DETAILS[int(native.destination_layout)],
        source_residency="host",
        destination_residency="host",
        backend="host",
        path=_LAYOUT_COPY_PATHS[int(native.path)],
        logical_bytes=int(native.logical_bytes),
        output_bytes=int(native.output_bytes),
        conversion_bytes=int(native.conversion_bytes),
        copy_bytes=int(native.copy_bytes),
        allocation_count=(
            int(native.allocation_count)
            if allocation_count is None
            else allocation_count
        ),
        allocated_bytes=(
            int(native.allocated_bytes) if allocated_bytes is None else allocated_bytes
        ),
        host_to_device_transfer_bytes=int(native.host_to_device_transfer_bytes),
        device_to_host_transfer_bytes=int(native.device_to_host_transfer_bytes),
        device_to_device_copy_bytes=int(native.device_to_device_copy_bytes),
        execution_time_ns=int(native.execution_time_ns),
    )


def copy_layout(
    source: Any,
    *,
    out: Any | None = None,
) -> LayoutCopyResult:
    """Copy HW/CHW samples into caller storage or a packed CHW allocation.

    Writable samples and source/destination must be disjoint.
    Caller-owned ``out`` retains identity and authoritative strides.
    """
    import numpy as np

    source_descriptor, (height, width, bands) = _layout_copy_raster(
        source, writable=False
    )
    allocated = out is None
    if allocated:
        destination = np.empty(source.shape, dtype=source.dtype)
    else:
        destination = out
    destination_descriptor, destination_shape = _layout_copy_raster(
        destination, writable=True
    )
    if destination_shape != (height, width, bands):
        raise ValueError("layout-copy source and destination logical shapes must match")
    if destination.dtype != source.dtype:
        raise ValueError("layout-copy source and destination dtypes must match")
    io = _LayoutCopyIoV1(
        ct.sizeof(_LayoutCopyIoV1),
        0,
        1,
        1,
        source_descriptor,
        destination_descriptor,
        (ct.c_uint64 * 4)(),
    )
    native = _LayoutCopyReceiptV1()
    native.abi_size = ct.sizeof(_LayoutCopyReceiptV1)
    error = _error()
    _check(
        _lib().cugeo_raster_layout_copy_host_v1(
            ct.byref(io), ct.byref(native), ct.byref(error)
        ),
        error,
    )
    allocation_count = int(native.allocation_count) + int(allocated)
    allocated_bytes = int(native.allocated_bytes) + (
        int(destination.nbytes) if allocated else 0
    )
    receipt = _layout_copy_receipt(
        native,
        allocation_count=allocation_count,
        allocated_bytes=allocated_bytes,
    )
    return LayoutCopyResult(destination, receipt)


def _compute_receipt(call: Any, handle: ct.c_void_p) -> ComputeReceipt:
    native = _ComputeReceiptV1()
    native.abi_size = ct.sizeof(_ComputeReceiptV1)
    error = _error()
    _check(call(handle, ct.byref(native), ct.byref(error)), error)
    return _compute_receipt_value(native)


def _host_compute_receipt(call: Any, plan: ct.c_void_p, io: _WarpIo) -> ComputeReceipt:
    native = _ComputeReceiptV1()
    native.abi_size = ct.sizeof(_ComputeReceiptV1)
    error = _error()
    _check(call(plan, ct.byref(io), ct.byref(native), ct.byref(error)), error)
    return _compute_receipt_value(native)


def _compute_receipt_value(native: _ComputeReceiptV1) -> ComputeReceipt:
    source_layout = int(native.source_layout)
    timing_boundary = int(native.timing_boundary)
    return ComputeReceipt(
        source_layout=None if source_layout == 0 else _LAYOUT_DETAILS[source_layout],
        destination_layout=_LAYOUT_DETAILS[int(native.destination_layout)],
        route=_COMPUTE_ROUTES[int(native.route)],
        backend=_COMPUTE_BACKENDS[int(native.backend)],
        timing_boundary=_COMPUTE_TIMING_BOUNDARIES[timing_boundary],
        logical_bytes=int(native.logical_bytes),
        output_bytes=int(native.output_bytes),
        copy_bytes=int(native.copy_bytes),
        layout_conversion_bytes=int(native.layout_conversion_bytes),
        allocation_count=int(native.allocation_count),
        allocated_bytes=int(native.allocated_bytes),
        host_to_device_transfer_bytes=int(native.host_to_device_transfer_bytes),
        device_to_host_transfer_bytes=int(native.device_to_host_transfer_bytes),
        device_to_device_transfer_bytes=int(native.device_to_device_transfer_bytes),
        preparation_time_ns=int(native.preparation_time_ns),
        submission_time_ns=int(native.submission_time_ns)
        if timing_boundary == 2
        else None,
        execution_time_ns=int(native.execution_time_ns)
        if native.has_execution_time
        else None,
        total_time_ns=int(native.total_time_ns),
    )


from ._operations.ortho import (
    CudaOrthorectify,
    CudaOrthorectifyExecution,
    CudaOrthorectifyGeometry,
    Orthorectify,
    OrthorectifyCancellation,
    OrthorectifyFileExecution,
    OrthorectifyFilePlan,
    OrthorectifyGeometry,
    OrthorectifyHostBuffers,
    OrthorectifyResult,
    Terrain,
)
from ._operations.memory import PreparedLayoutCopy
from ._operations.warp import (
    AffineWarp,
    CudaExecution,
    CudaReproject,
    CudaReprojectExecution,
    CudaWarp,
    Reproject,
)
from ._operations.io import (
    NvImageCodecExecution,
    NvTiffExecution,
    NvTiffPrepared,
    RasterSource,
    ReadBatchPlan,
    ReadCancellation,
)
from ._operations.read_requests import (
    _as_window,
    _normalize_read_requests,
    _read_backend_policy,
    _read_max_workers,
    _read_memory_budget,
)
from ._operations.composite import (
    _timestamp_value,
    Composite,
    CompositeHostSession,
    CompositeResult,
    Reducer,
)
