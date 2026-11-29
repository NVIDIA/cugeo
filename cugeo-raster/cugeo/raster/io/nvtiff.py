# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advanced explicit nvTIFF multi-region device reads.

``plan_device_reads`` freezes pointer-free specifications. ``prepare`` binds
execution to the explicit caller stream and retains native resources and a
nonblocking admission gate. nvTIFF SDK work and allocator callbacks use a
decoder-owned work stream. Decode submission orders decode work after prior
caller work and before subsequent caller work. ``enqueue`` borrows caller-owned
CUDA arrays through completion and allocates no output.
"""

from __future__ import annotations

import ctypes as ct
import enum
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .. import _core
from .._ffi.errors import DeviceReadSubmissionError, native_failure
from .._memory_resource import (
    MemoryAdmission,
    MemoryResource,
    MemoryResourceInfo,
    _resource_info,
)
from .._core import NvTiffExecution, NvTiffPrepared
from .._ffi.lifecycle import require_creator_process
from ._nvtiff_abi import (
    _BackendPolicyV1, _DEVICE_EXECUTION_LIFECYCLE, _DEVICE_PLAN_LIFECYCLE,
    _DEVICE_POOL_LIFECYCLE, _DEVICE_PREPARED_LIFECYCLE, _library, _PlanInfoV1,
    _PoolInfoV1, _PoolMemberV1, _PoolOptionsV1, _PoolReceiptV1, _PrepareOptionsV1,
    _PrepareReceiptV1, _RequestSpecV1, _RequestV1,
)
from ._nvtiff_convert import (
    _backend, _destination_spec_from_raster, _json_call, _layout, _locked,
    _native_source, _pool_info, _pool_receipt, _receipt, _receipt_record,
    _request_spec, _residency, _result_array, _results, _stream, _u64, _window,
)


_abort_process = os.abort


def configure_default_pool(*, device_resource: MemoryResource, pinned_resource: MemoryResource, slots: int = 1) -> None:
    """Configure shared nvTIFF slots before the first default preparation or read.

    Slots share the finite device/pinned ledgers. Close executions before
    destroying their context. Pool shutdown is terminal for that context.
    """
    if isinstance(slots, bool) or not isinstance(slots, int) or slots <= 0 or slots > ct.c_size_t(-1).value:
        raise ValueError("slots must be a positive size_t")
    library, error = _library(), _core._error()
    with _locked(device_resource, pinned_resource):
        device_resource._require_creator_process()
        pinned_resource._require_creator_process()
        _core._check(library.cugeo_raster_nvtiff_pool_configure_v1(device_resource._handle, pinned_resource._handle, slots, ct.byref(error)), error)


def trim_default_pool() -> None:
    """Retire idle SDK slots; pending executions reject trim."""
    error = _core._error()
    _core._check(_library().cugeo_raster_nvtiff_pool_trim_v1(ct.byref(error)), error)


def shutdown_default_pool() -> None:
    """Stop acquisitions; retained executions complete normally."""
    error = _core._error()
    _core._check(_library().cugeo_raster_nvtiff_pool_shutdown_v1(ct.byref(error)), error)


class DeviceReadStatus(enum.IntEnum):
    PENDING = 0
    SUBMITTED = 1
    COMPLETED = 2
    CANCELLED_BEFORE_SUBMIT = 3
    UNSUPPORTED = 4
    BATCH_INCOMPATIBLE = 5
    CAPACITY_EXHAUSTED = 6
    WOULD_BLOCK = 7
    BACKEND_REJECTED = 8
    DECODE_FAILED = 9


class DeviceReadPoolPolicy(enum.IntEnum):
    """Explicit native decoder selector; no default policy is implied."""

    EXPLICIT_ROUND_ROBIN = 1


@dataclass(frozen=True, slots=True)
class DeviceReadDestinationSpec:
    width: int
    height: int
    bands: int
    dtype: str
    row_stride_bytes: int
    pixel_stride_bytes: int
    band_stride_bytes: int
    extent_bytes: int
    residency: str = "cuda-device"

    @classmethod
    def from_array(cls, destination: Any) -> "DeviceReadDestinationSpec":
        raster, _ = _core._cuda_interface(destination, writable=True)
        return _destination_spec_from_raster(raster)


@dataclass(frozen=True, slots=True)
class DeviceReadRequestSpec:
    request_id: int
    window: _core.Window
    destination: DeviceReadDestinationSpec
    image_index: int = 0


@dataclass(frozen=True, slots=True)
class DeviceReadRequest:
    request_id: int
    window: _core.Window
    destination: Any
    image_index: int = 0

    def specification(self) -> DeviceReadRequestSpec:
        return DeviceReadRequestSpec(
            self.request_id,
            self.window,
            DeviceReadDestinationSpec.from_array(self.destination),
            self.image_index,
        )


@dataclass(frozen=True, slots=True)
class DeviceReadResult:
    request_id: int
    request_index: int
    window: tuple[int, int, int, int]
    status: DeviceReadStatus
    output_bytes: int
    raw_backend_status: int | None


@dataclass(frozen=True, slots=True)
class DeviceReadPlanInfo:
    backend_policy: str
    planned_backend: str
    output_residency: str
    output_layout_detail: str
    has_fallback: bool
    caller_output_charged_to_admission: bool
    request_count: int
    logical_output_bytes: int
    addressed_output_bytes: int
    caller_output_capacity_bytes: int
    caller_output_allocation_calls: int
    conversion_bytes: int
    plan_construction_time_ns: int


@dataclass(frozen=True, slots=True)
class DeviceReadPrepareReceipt:
    backend: str
    output_residency: str
    output_layout_detail: str
    has_fallback: bool
    caller_output_charged_to_admission: bool
    context: int
    stream: int
    request_count: int
    logical_output_bytes: int
    addressed_output_bytes: int
    caller_output_capacity_bytes: int
    conversion_bytes: int
    admission_bytes: int
    admission_alignment_bytes: int
    plan_construction_time_ns: int
    backend_prepare_time_ns: int
    device_resource: MemoryResourceInfo
    pinned_resource: MemoryResourceInfo


@dataclass(frozen=True, slots=True)
class DeviceReadPoolMember:
    stream: Any
    device_resource: MemoryResource
    pinned_resource: MemoryResource


@dataclass(frozen=True, slots=True)
class DeviceReadPoolInfo:
    backend: str
    selection_policy: DeviceReadPoolPolicy
    default_selection: bool
    retained_capacity_accounting_is_exact: bool
    prepared_retained_accounting_is_exact: bool
    context: int
    device_ordinal: int
    decoder_count: int
    available_decoders: int
    live_executions: int
    live_executions_high_water: int
    retained_capacity_limit_bytes: int
    retained_capacity_bytes: int
    prepared_retained_bytes: int
    preparation_time_ns: int
    submission_requests: int
    acquired_submissions: int
    would_block_submissions: int
    admission_capacity_bytes: int
    admission_current_bytes: int
    admission_peak_bytes: int
    admission_would_block: int


@dataclass(frozen=True, slots=True)
class DeviceReadPoolReceipt:
    selection_policy: DeviceReadPoolPolicy
    default_selection: bool
    decoder_index: int
    decoder_count: int
    stream: int
    retained_capacity_limit_bytes: int
    retained_capacity_bytes: int
    prepared_retained_bytes: int


@dataclass(frozen=True, slots=True)
class DeviceReadReceipt:
    backend: str
    output_residency: str
    output_layout_detail: str
    has_fallback: bool
    device_complete: bool
    caller_output_charged_to_admission: bool
    context: int
    stream: int
    request_count: int
    support_probe_calls: int
    decode_calls: int
    subbatch_count: int
    logical_output_bytes: int
    addressed_output_bytes: int
    caller_output_capacity_bytes: int
    caller_output_allocation_calls: int
    conversion_bytes: int
    admission_bytes: int
    admission_alignment_bytes: int
    plan_construction_time_ns: int
    backend_prepare_time_ns: int
    host_submission_time_ns: int
    support_probe_time_ns: int | None
    device_execution_time_ns: int | None
    enqueue_to_wait_time_ns: int | None
    h2d_bytes: int | None
    d2h_bytes: int | None
    d2d_bytes: int | None
    storage_read_bytes: int | None
    foreign_device_bytes: int | None
    foreign_pinned_bytes: int | None
    allocator_bypass_count: int | None
    device_resource: MemoryResourceInfo | None
    pinned_resource: MemoryResourceInfo | None


class DeviceReadPlan:
    def __init__(
        self,
        handle: ct.c_void_p,
        specifications: tuple[tuple[Any, ...], ...],
        *,
        _defer_info: bool = False,
    ) -> None:
        self._lifecycle_lock = threading.RLock()
        self._handle = handle
        self._specifications = specifications
        self.info: DeviceReadPlanInfo | None = None
        if not _defer_info:
            self.info = self._get_info()

    def _get_info(self) -> DeviceReadPlanInfo:
        value = _PlanInfoV1()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(
            _library().cugeo_raster_device_read_plan_get_info_v1(
                self._handle, ct.byref(value), ct.byref(error)
            ),
            error,
        )
        return DeviceReadPlanInfo(
            _backend(value.backend_policy),
            _backend(value.planned_backend),
            _residency(value.output_residency),
            _layout(value.output_layout_detail),
            bool(value.has_fallback),
            bool(value.caller_output_charged_to_admission),
            value.request_count,
            value.logical_output_bytes,
            value.addressed_output_bytes,
            value.caller_output_capacity_bytes,
            value.caller_output_allocation_calls,
            value.conversion_bytes,
            value.plan_construction_time_ns,
        )

    def explain(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("device-read plan is closed")
            return _json_call(
                _library().cugeo_raster_device_read_plan_explain_v1, self._handle
            )

    def prepare(
        self,
        *,
        stream: int | Any = None,
        device_resource: MemoryResource,
        pinned_resource: MemoryResource,
        admission: MemoryAdmission,
    ) -> "DeviceReadPrepared":
        if not isinstance(device_resource, MemoryResource) or not isinstance(
            pinned_resource, MemoryResource
        ):
            raise TypeError(
                "device_resource and pinned_resource must be MemoryResource"
            )
        if not isinstance(admission, MemoryAdmission):
            raise TypeError("admission must be MemoryAdmission")
        stream_value, stream_owner = _stream(stream)
        with _locked(self, device_resource, pinned_resource, admission):
            if not self._handle:
                raise _core.CugeoRasterError("device-read plan is closed")
            if not device_resource._handle or not pinned_resource._handle:
                raise _core.CugeoRasterError("device-read memory resource is closed")
            if not admission._handle:
                raise _core.CugeoRasterError("device-read admission gate is closed")
            options = _PrepareOptionsV1()
            options.abi_size = ct.sizeof(options)
            options.device_resource = device_resource._handle
            options.pinned_resource = pinned_resource._handle
            options.admission = admission._handle
            prepared_owner = DeviceReadPrepared(
                ct.c_void_p(),
                self,
                stream_value,
                stream_owner,
                device_resource,
                pinned_resource,
                admission,
                None,
            )
            receipt = _PrepareReceiptV1()
            receipt.abi_size = ct.sizeof(receipt)
            error = _core._error()
            cleanup_error = _core._error()
            library = _library()
            try:
                _core._check(
                    library.cugeo_raster_device_read_plan_prepare_v1(
                        self._handle,
                        stream_value,
                        ct.byref(options),
                        ct.byref(prepared_owner._handle),
                        ct.byref(receipt),
                        ct.byref(error),
                    ),
                    error,
                )
            except BaseException:
                _core._close_raw_handle_or_abort(
                    library.cugeo_raster_device_read_prepared_close_v1,
                    prepared_owner._handle,
                    cleanup_error,
                )
                raise
        try:
            prepared_receipt = DeviceReadPrepareReceipt(
                _backend(receipt.backend),
                _residency(receipt.output_residency),
                _layout(receipt.output_layout_detail),
                bool(receipt.has_fallback),
                bool(receipt.caller_output_charged_to_admission),
                receipt.context,
                receipt.stream,
                receipt.request_count,
                receipt.logical_output_bytes,
                receipt.addressed_output_bytes,
                receipt.caller_output_capacity_bytes,
                receipt.conversion_bytes,
                receipt.admission_bytes,
                receipt.admission_alignment_bytes,
                receipt.plan_construction_time_ns,
                receipt.backend_prepare_time_ns,
                _resource_info(receipt.device_resource),
                _resource_info(receipt.pinned_resource),
            )
            prepared_owner.receipt = prepared_receipt
            return prepared_owner
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_device_read_prepared_close_v1,
                prepared_owner._handle,
                cleanup_error,
            )
            raise

    def prepare_pool(
        self,
        *,
        members: Sequence[DeviceReadPoolMember],
        admission: MemoryAdmission,
        selection_policy: DeviceReadPoolPolicy,
        retained_capacity_limit_bytes: int,
    ) -> "DeviceReadPool":
        """Prepare an explicitly sized native pool without Python callbacks."""
        values = tuple(members)
        if not values:
            raise ValueError("members must contain at least one pool member")
        if not isinstance(admission, MemoryAdmission):
            raise TypeError("admission must be MemoryAdmission")
        if not isinstance(selection_policy, DeviceReadPoolPolicy):
            raise TypeError("selection_policy must be DeviceReadPoolPolicy")
        limit = _u64(retained_capacity_limit_bytes, "retained_capacity_limit_bytes")
        if limit == 0:
            raise ValueError("retained_capacity_limit_bytes must be positive")
        descriptors = (_PoolMemberV1 * len(values))()
        normalized: list[tuple[int, Any, MemoryResource, MemoryResource]] = []
        resources: list[MemoryResource] = []
        for index, member in enumerate(values):
            if not isinstance(member, DeviceReadPoolMember):
                raise TypeError("members must contain DeviceReadPoolMember values")
            if not isinstance(member.device_resource, MemoryResource) or not isinstance(
                member.pinned_resource, MemoryResource
            ):
                raise TypeError(f"pool member {index} resources must be MemoryResource")
            stream, stream_owner = _stream(member.stream)
            descriptor = descriptors[index]
            descriptor.abi_size = ct.sizeof(descriptor)
            descriptor.stream = stream
            descriptor.device_resource = member.device_resource._handle
            descriptor.pinned_resource = member.pinned_resource._handle
            normalized.append(
                (stream, stream_owner, member.device_resource, member.pinned_resource)
            )
            resources.extend((member.device_resource, member.pinned_resource))
        options = _PoolOptionsV1()
        options.abi_size = ct.sizeof(options)
        options.selection_policy = int(selection_policy)
        options.members = descriptors
        options.member_count = len(values)
        options.admission = admission._handle
        options.retained_capacity_limit_bytes = limit
        normalized_members = tuple(normalized)
        pool_owner = DeviceReadPool(
            ct.c_void_p(), self, normalized_members, admission, None
        )
        info = _PoolInfoV1()
        info.abi_size = ct.sizeof(info)
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        with _locked(self, admission, *resources):
            if not self._handle:
                raise _core.CugeoRasterError("device-read plan is closed")
            if not admission._handle or any(not resource._handle for resource in resources):
                raise _core.CugeoRasterError("decoder-pool resource or admission is closed")
            try:
                _core._check(
                    library.cugeo_raster_device_read_plan_prepare_pool_v1(
                        self._handle,
                        ct.byref(options),
                        ct.byref(pool_owner._handle),
                        ct.byref(info),
                        ct.byref(error),
                    ),
                    error,
                )
            except BaseException:
                _core._close_raw_handle_or_abort(
                    library.cugeo_raster_device_read_pool_close_v1,
                    pool_owner._handle,
                    cleanup_error,
                )
                raise
        try:
            pool_owner.prepare_info = _pool_info(info)
            return pool_owner
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_device_read_pool_close_v1,
                pool_owner._handle,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _DEVICE_PLAN_LIFECYCLE.close(
            self,
            _library().cugeo_raster_device_read_plan_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "DeviceReadPlan":
        if not self._handle:
            raise _core.CugeoRasterError("device-read plan is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _DEVICE_PLAN_LIFECYCLE.finalize(self, _abort)


class DeviceReadPool:
    """Explicit bounded native decoder pool for generic device reads."""

    def __init__(
        self,
        handle: ct.c_void_p,
        plan: DeviceReadPlan,
        members: tuple[tuple[int, Any, MemoryResource, MemoryResource], ...],
        admission: MemoryAdmission,
        prepare_info: DeviceReadPoolInfo | None,
    ) -> None:
        self._creator_pid = os.getpid()
        self._lifecycle_lock = threading.RLock()
        self._handle = handle
        self._plan = plan
        self._members = members
        self._stream_owner = tuple(member[1] for member in members)
        self._device_resource = tuple(member[2] for member in members)
        self._pinned_resource = tuple(member[3] for member in members)
        self._admission = admission
        self.prepare_info = prepare_info

    def configure_default(self) -> None:
        """Install these slots and resources as the context's nvTIFF default.

        Call before preparing or submitting any default scalar or affine read.
        Closing this facade preserves installed slots; use
        ``shutdown_default_pool`` to stop acquisitions through every alias.
        """
        require_creator_process(self._creator_pid, "nvTIFF device-read pool")
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("device-read decoder pool is closed")
            error = _core._error()
            _core._check(_library().cugeo_raster_device_read_pool_configure_default_v1(
                self._handle, ct.byref(error)), error)

    def info(self) -> DeviceReadPoolInfo:
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("device-read decoder pool is closed")
            value = _PoolInfoV1()
            value.abi_size = ct.sizeof(value)
            error = _core._error()
            _core._check(
                _library().cugeo_raster_device_read_pool_get_info_v1(
                    self._handle, ct.byref(value), ct.byref(error)
                ),
                error,
            )
            return _pool_info(value)

    def explain(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("device-read decoder pool is closed")
            return _json_call(_library().cugeo_raster_device_read_pool_explain_v1, self._handle)

    def enqueue(self, requests: Sequence[DeviceReadRequest]) -> "DeviceReadExecution":
        values = tuple(requests)
        if len(values) != len(self._plan._specifications):
            raise ValueError("enqueue request count must exactly match the plan")
        descriptors = (_RequestV1 * len(values))()
        destinations: list[Any] = []
        for index, (request, frozen) in enumerate(
            zip(values, self._plan._specifications)
        ):
            if not isinstance(request, DeviceReadRequest):
                raise TypeError("requests must contain DeviceReadRequest values")
            request_id = _u64(request.request_id, "request_id")
            image_index = _u64(request.image_index, "image_index")
            window, c_window = _window(request.window)
            raster, interface = _core._cuda_interface(request.destination, writable=True)
            if (
                _core._cuda_array_producer_stream(interface, f"destination {index}")
                is not None
            ):
                raise ValueError(
                    f"destination {index} has an explicit producer stream; establish "
                    "readiness for every pool member before enqueue"
                )
            actual = _destination_spec_from_raster(raster)
            if (request_id, image_index, window, actual) != frozen:
                raise ValueError(f"request {index} does not exactly match its plan")
            value = descriptors[index]
            value.abi_size = ct.sizeof(_RequestV1)
            value.request_id = request_id
            value.image_index = image_index
            value.source_window = c_window
            value.destination = raster
            destinations.append(request.destination)
        results = _result_array(len(values))
        receipt = _receipt_record()
        pool_receipt = _PoolReceiptV1()
        pool_receipt.abi_size = ct.sizeof(pool_receipt)
        destinations_tuple = tuple(destinations)
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("device-read decoder pool is closed")
            execution_owners = (
                self._plan,
                self._stream_owner,
                self._device_resource,
                self._pinned_resource,
                self._admission,
            )
            execution_owner = DeviceReadExecution(
                ct.c_void_p(),
                self,
                execution_owners,
                destinations_tuple,
                (),
                None,
                None,
            )
            status = library.cugeo_raster_device_read_pool_enqueue_v1(
                self._handle,
                descriptors,
                len(values),
                results,
                len(values),
                ct.byref(receipt),
                ct.byref(pool_receipt),
                ct.byref(execution_owner._handle),
                ct.byref(error),
            )
            if status:
                _core._close_raw_handle_or_abort(
                    library.cugeo_raster_device_read_execution_close_v1,
                    execution_owner._handle,
                    cleanup_error,
                )
                try:
                    _core._check(status, error)
                except _core.CugeoRasterError as submission:
                    raise native_failure(status, error, lambda message: DeviceReadSubmissionError(
                        message, _results(results)
                    )) from submission
                raise DeviceReadSubmissionError(
                    "device-read pool submission failed without a native error",
                    _results(results),
                )
        try:
            execution_owner.results = _results(results)
            execution_owner.receipt = _receipt(receipt)
            execution_owner.pool_receipt = _pool_receipt(pool_receipt)
            return execution_owner
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_device_read_execution_close_v1,
                execution_owner._handle,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _DEVICE_POOL_LIFECYCLE.close(
            self,
            _library().cugeo_raster_device_read_pool_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "DeviceReadPool":
        if not self._handle:
            raise _core.CugeoRasterError("device-read decoder pool is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _DEVICE_POOL_LIFECYCLE.finalize(self, _abort)


class DeviceReadPrepared:
    def __init__(
        self,
        handle: ct.c_void_p,
        plan: DeviceReadPlan,
        stream: int,
        stream_owner: Any,
        device_resource: MemoryResource,
        pinned_resource: MemoryResource,
        admission: MemoryAdmission,
        receipt: DeviceReadPrepareReceipt | None,
    ) -> None:
        self._lifecycle_lock = threading.RLock()
        self._handle = handle
        self._plan = plan
        self.stream = stream
        self._stream_owner = stream_owner
        self._device_resource = device_resource
        self._pinned_resource = pinned_resource
        self._admission = admission
        self.receipt = receipt

    def enqueue(self, requests: Sequence[DeviceReadRequest]) -> "DeviceReadExecution":
        values = tuple(requests)
        if len(values) != len(self._plan._specifications):
            raise ValueError("enqueue request count must exactly match the plan")
        descriptors = (_RequestV1 * len(values))()
        destinations: list[Any] = []
        for index, (request, frozen) in enumerate(
            zip(values, self._plan._specifications)
        ):
            if not isinstance(request, DeviceReadRequest):
                raise TypeError("requests must contain DeviceReadRequest values")
            request_id = _u64(request.request_id, "request_id")
            image_index = _u64(request.image_index, "image_index")
            window, c_window = _window(request.window)
            raster, interface = _core._cuda_interface(
                request.destination, writable=True
            )
            _core._require_cuda_array_ready(
                interface, self.stream, f"destination {index}"
            )
            actual = _destination_spec_from_raster(raster)
            if (request_id, image_index, window, actual) != frozen:
                raise ValueError(f"request {index} does not exactly match its plan")
            value = descriptors[index]
            value.abi_size = ct.sizeof(_RequestV1)
            value.request_id = request_id
            value.image_index = image_index
            value.source_window = c_window
            value.destination = raster
            destinations.append(request.destination)
        results = _result_array(len(values))
        receipt = _receipt_record()
        destinations_tuple = tuple(destinations)
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("prepared device-read owner is closed")
            # Retain these objects independently of the prepared wrapper. A
            # caller may close the prepared owner as soon as enqueue returns,
            # but its stream and allocator owners must outlive this execution.
            execution_owners = (
                self._plan,
                self._stream_owner,
                self._device_resource,
                self._pinned_resource,
                self._admission,
            )
            execution_owner = DeviceReadExecution(
                ct.c_void_p(),
                self,
                execution_owners,
                destinations_tuple,
                (),
                None,
                None,
            )
            status = library.cugeo_raster_device_read_prepared_enqueue_v1(
                self._handle,
                descriptors,
                len(values),
                results,
                len(values),
                ct.byref(receipt),
                ct.byref(execution_owner._handle),
                ct.byref(error),
            )
            if status:
                _core._close_raw_handle_or_abort(
                    library.cugeo_raster_device_read_execution_close_v1,
                    execution_owner._handle,
                    cleanup_error,
                )
                try:
                    _core._check(status, error)
                except _core.CugeoRasterError as submission:
                    raise native_failure(status, error, lambda message: DeviceReadSubmissionError(
                        message, _results(results)
                    )) from submission
                raise DeviceReadSubmissionError(
                    "device-read submission failed without a native error",
                    _results(results),
                )
        try:
            execution_owner.results = _results(results)
            execution_owner.receipt = _receipt(receipt)
            return execution_owner
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_device_read_execution_close_v1,
                execution_owner._handle,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _DEVICE_PREPARED_LIFECYCLE.close(
            self,
            _library().cugeo_raster_device_read_prepared_close_v1,
            _core._error,
            _core._check,
        )

    def _clear_owners(self) -> None:
        self._plan = None  # type: ignore[assignment]
        self._stream_owner = None
        self._device_resource = None  # type: ignore[assignment]
        self._pinned_resource = None  # type: ignore[assignment]
        self._admission = None  # type: ignore[assignment]

    def __enter__(self) -> "DeviceReadPrepared":
        if not self._handle:
            raise _core.CugeoRasterError("prepared device-read owner is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _DEVICE_PREPARED_LIFECYCLE.finalize(self, _abort)


class DeviceReadExecution:
    def __init__(
        self,
        handle: ct.c_void_p,
        prepared: DeviceReadPrepared | DeviceReadPool,
        owners: tuple[Any, Any, Any, Any, Any],
        destinations: tuple[Any, ...],
        results: tuple[DeviceReadResult, ...],
        receipt: DeviceReadReceipt | None,
        pool_receipt: DeviceReadPoolReceipt | None,
    ) -> None:
        self._lifecycle_lock = threading.RLock()
        self._handle = handle
        self._prepared = prepared
        (
            self._plan,
            self._stream_owner,
            self._device_resource,
            self._pinned_resource,
            self._admission,
        ) = owners
        self._destinations = destinations
        self.results = results
        self.receipt = receipt
        self.pool_receipt = pool_receipt

    def query(self) -> bool:
        with self._lifecycle_lock:
            if not self._handle:
                return True
            complete = ct.c_uint32()
            error = _core._error()
            _core._check(
                _library().cugeo_raster_device_read_execution_query_v1(
                    self._handle, ct.byref(complete), ct.byref(error)
                ),
                error,
            )
            return bool(complete.value)

    def wait(self) -> tuple[tuple[DeviceReadResult, ...], DeviceReadReceipt]:
        with self._lifecycle_lock:
            if not self._handle:
                return self.results, self.receipt
            results = _result_array(len(self.results))
            receipt = _receipt_record()
            error = _core._error()
            _core._check(
                _library().cugeo_raster_device_read_execution_wait_v1(
                    self._handle,
                    results,
                    len(results),
                    ct.byref(receipt),
                    ct.byref(error),
                ),
                error,
            )
            self.results = _results(results)
            self.receipt = _receipt(receipt)
            return self.results, self.receipt

    def explain(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("device-read execution is closed")
            return _json_call(
                _library().cugeo_raster_device_read_execution_explain_v1,
                self._handle,
            )

    def chronology(self) -> dict[str, Any]:
        """Return the opt-in ordered diagnostic view without synchronizing."""
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("device-read execution is closed")
            return _json_call(
                _library().cugeo_raster_device_read_execution_chronology_v1,
                self._handle,
            )

    def close(self) -> None:
        _DEVICE_EXECUTION_LIFECYCLE.close(
            self,
            _library().cugeo_raster_device_read_execution_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "DeviceReadExecution":
        if not self._handle:
            raise _core.CugeoRasterError("device-read execution is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _DEVICE_EXECUTION_LIFECYCLE.finalize(self, _abort)


def plan_device_reads(
    dataset: Any,
    specifications: Sequence[DeviceReadRequestSpec],
    *,
    backend: str = "nvtiff",
) -> DeviceReadPlan:
    """Validate and retain an immutable ordered multi-region device-read plan."""
    backends = {"nvtiff": 1, "nvimagecodec": 2}
    try:
        backend_value = backends[backend]
    except KeyError as error:
        raise ValueError("backend must be 'nvtiff' or 'nvimagecodec'") from error
    values = tuple(specifications)
    if not values:
        raise ValueError("device-read specifications must not be empty")
    descriptors = (_RequestSpecV1 * len(values))()
    frozen: list[tuple[Any, ...]] = []
    request_ids: set[int] = set()
    for index, specification in enumerate(values):
        descriptor, retained = _request_spec(specification)
        if retained[0] in request_ids:
            raise ValueError(f"duplicate request_id at index {index}")
        request_ids.add(retained[0])
        descriptors[index] = descriptor
        frozen.append(retained)
    policy = _BackendPolicyV1()
    policy.abi_size = ct.sizeof(policy)
    policy.backend = backend_value
    specifications_owner = tuple(frozen)
    plan_owner = DeviceReadPlan(
        ct.c_void_p(), specifications_owner, _defer_info=True
    )
    error = _core._error()
    cleanup_error = _core._error()
    library = _library()
    try:
        _core._check(
            library.cugeo_raster_dataset_plan_device_reads_v1(
                _native_source(dataset),
                descriptors,
                len(values),
                ct.byref(policy),
                ct.byref(plan_owner._handle),
                ct.byref(error),
            ),
            error,
        )
        plan_owner.info = plan_owner._get_info()
        return plan_owner
    except BaseException:
        _core._close_raw_handle_or_abort(
            library.cugeo_raster_device_read_plan_close_v1,
            plan_owner._handle,
            cleanup_error,
        )
        raise


__all__ = [
    "configure_default_pool",
    "trim_default_pool",
    "shutdown_default_pool",
    "DeviceReadDestinationSpec",
    "DeviceReadExecution",
    "DeviceReadPlan",
    "DeviceReadPlanInfo",
    "DeviceReadPool",
    "DeviceReadPoolInfo",
    "DeviceReadPoolMember",
    "DeviceReadPoolPolicy",
    "DeviceReadPoolReceipt",
    "DeviceReadPrepareReceipt",
    "DeviceReadPrepared",
    "DeviceReadReceipt",
    "DeviceReadRequest",
    "DeviceReadRequestSpec",
    "DeviceReadResult",
    "DeviceReadStatus",
    "DeviceReadSubmissionError",
    "NvTiffExecution",
    "NvTiffPrepared",
    "plan_device_reads",
]
