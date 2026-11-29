# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded native CUDA resources and nonblocking scheduler admission.

Python deliberately exposes only native constructors.  It cannot install
Python allocation/free callbacks on an asynchronous CUDA path.
"""

from __future__ import annotations

import ctypes as ct
import enum
import operator
import os
import threading
from dataclasses import dataclass
from typing import Any

from . import _core
from ._ffi.lifecycle import HandleLifecycle, require_creator_process
from ._layout_cuda import CudaBipAllocation, _CudaOwnerV1, _OwnerCallback


_abort_process = os.abort
_MEMORY_RESOURCE_LIFECYCLE = HandleLifecycle(
    "_handle", retained=(("_preallocated_owners", ()),), locks=("_lifecycle_lock",)
)
_MEMORY_LEASE_LIFECYCLE = HandleLifecycle(
    "_handle", locks=("_lifecycle_lock",)
)
_MEMORY_ADMISSION_LIFECYCLE = HandleLifecycle(
    "_handle", locks=("_lifecycle_lock",)
)


class MemoryResourceKind(enum.IntEnum):
    PREALLOCATED = 1
    CUDA_ASYNC_POOL = 2
    RMM = 3


@dataclass(frozen=True, slots=True)
class MemoryResourceInfo:
    kind: MemoryResourceKind
    residency: str
    cuda_context: int
    device_ordinal: int
    creator_pid: int
    guaranteed_alignment_bytes: int
    hard_capacity_bytes: int
    record_capacity: int
    allocation_requests: int
    successful_allocations: int
    allocation_failures: int
    requested_bytes: int
    current_bytes: int
    peak_bytes: int
    largest_request_bytes: int
    free_requests: int
    successful_frees: int
    free_failures: int
    freed_bytes: int
    capacity_failures: int
    tracker_failures: int
    invalid_free_count: int
    pending_free_count: int
    live_allocation_count: int
    requested_byte_accounting_is_exact: bool
    closed: bool


@dataclass(frozen=True, slots=True)
class RmmResourceInfo:
    """Pinned RMM provenance and retained-pool observations.

    ``maximum_pool_size_bytes`` is the configured finite retained-pool ceiling
    with allocator slack, not the logical allocation cap.
    ``current_pool_size_bytes`` includes retained free pool blocks. Neither is
    total allocator/device accounting; exact logical requested-byte accounting
    remains in :class:`MemoryResourceInfo`.
    """

    version: tuple[int, int, int]
    cccl_version: int
    git_commit: str
    license: str
    cuda_context: int
    device_ordinal: int
    initial_pool_size_bytes: int
    maximum_pool_size_bytes: int
    current_pool_size_bytes: int
    allocation_calls: int
    deallocation_calls: int
    allocation_failures: int


@dataclass(frozen=True, slots=True)
class MemoryAdmissionInfo:
    capacity_bytes: int
    record_capacity: int
    requested_bytes: int
    current_bytes: int
    peak_bytes: int
    requests: int
    acquired: int
    would_block: int
    tracker_failures: int
    live_leases: int
    requested_byte_accounting_is_exact: bool


class _MemoryResourceOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("kind", ct.c_uint32),
        ("residency", ct.c_uint32),
        ("cuda_context", ct.c_size_t),
        ("device_ordinal", ct.c_int32),
        ("reserved0", ct.c_uint32),
        ("guaranteed_alignment_bytes", ct.c_size_t),
        ("hard_capacity_bytes", ct.c_size_t),
        ("record_capacity", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PreallocatedMemoryV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("data", ct.c_void_p),
        ("extent_bytes", ct.c_size_t),
        ("allocation_alignment_bytes", ct.c_size_t),
        ("owner", ct.c_void_p),
        ("retain", _OwnerCallback),
        ("release", _OwnerCallback),
        ("reserved", ct.c_uint64 * 4),
    ]


class _MemoryResourceInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("kind", ct.c_uint32),
        ("residency", ct.c_uint32),
        ("cuda_context", ct.c_size_t),
        ("device_ordinal", ct.c_int32),
        ("closed", ct.c_uint32),
        ("creator_pid", ct.c_uint64),
        ("guaranteed_alignment_bytes", ct.c_uint64),
        ("hard_capacity_bytes", ct.c_uint64),
        ("record_capacity", ct.c_uint64),
        ("allocation_requests", ct.c_uint64),
        ("successful_allocations", ct.c_uint64),
        ("allocation_failures", ct.c_uint64),
        ("requested_bytes", ct.c_uint64),
        ("current_bytes", ct.c_uint64),
        ("peak_bytes", ct.c_uint64),
        ("largest_request_bytes", ct.c_uint64),
        ("free_requests", ct.c_uint64),
        ("successful_frees", ct.c_uint64),
        ("free_failures", ct.c_uint64),
        ("freed_bytes", ct.c_uint64),
        ("capacity_failures", ct.c_uint64),
        ("tracker_failures", ct.c_uint64),
        ("invalid_free_count", ct.c_uint64),
        ("pending_free_count", ct.c_uint64),
        ("live_allocation_count", ct.c_uint64),
        ("requested_byte_accounting_is_exact", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class _RmmResourceOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("initial_pool_size_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _RmmResourceInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("version_major", ct.c_uint32),
        ("version_minor", ct.c_uint32),
        ("version_patch", ct.c_uint32),
        ("cccl_version", ct.c_uint32),
        ("cuda_context", ct.c_size_t),
        ("device_ordinal", ct.c_int32),
        ("reserved0", ct.c_uint32),
        ("initial_pool_size_bytes", ct.c_uint64),
        ("maximum_pool_size_bytes", ct.c_uint64),
        ("current_pool_size_bytes", ct.c_uint64),
        ("allocation_calls", ct.c_uint64),
        ("deallocation_calls", ct.c_uint64),
        ("allocation_failures", ct.c_uint64),
        ("git_commit", ct.c_char * 41),
        ("license", ct.c_char * 16),
        ("reserved", ct.c_uint64 * 4),
    ]


class _MemoryAdmissionOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("capacity_bytes", ct.c_uint64),
        ("record_capacity", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _MemoryAdmissionInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("capacity_bytes", ct.c_uint64),
        ("record_capacity", ct.c_uint64),
        ("requested_bytes", ct.c_uint64),
        ("current_bytes", ct.c_uint64),
        ("peak_bytes", ct.c_uint64),
        ("requests", ct.c_uint64),
        ("acquired", ct.c_uint64),
        ("would_block", ct.c_uint64),
        ("tracker_failures", ct.c_uint64),
        ("live_leases", ct.c_uint64),
        ("requested_byte_accounting_is_exact", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("reserved", ct.c_uint64 * 4),
    ]


class _MemoryLeaseInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("bytes", ct.c_uint64),
        ("alignment_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


if ct.sizeof(ct.c_size_t) == 8:
    _EXPECTED_SIZES = {
        _MemoryResourceOptionsV1: 88,
        _PreallocatedMemoryV1: 88,
        _MemoryResourceInfoV1: 232,
        _RmmResourceOptionsV1: 48,
        _RmmResourceInfoV1: 184,
        _MemoryAdmissionOptionsV1: 56,
        _MemoryAdmissionInfoV1: 128,
        _MemoryLeaseInfoV1: 56,
    }
    for _descriptor, _expected in _EXPECTED_SIZES.items():
        if ct.sizeof(_descriptor) != _expected:
            raise ImportError(
                f"{_descriptor.__name__} has size "
                f"{ct.sizeof(_descriptor)}, expected {_expected}"
            )


_SYMBOLS = (
    "cugeo_raster_memory_resource_create_cuda_async_pool_v1",
    "cugeo_raster_memory_resource_create_preallocated_v1",
    "cugeo_raster_memory_resource_create_rmm_v1",
    "cugeo_raster_memory_resource_get_info_v1",
    "cugeo_raster_memory_resource_get_rmm_info_v1",
    "cugeo_raster_memory_resource_close_v1",
    "cugeo_raster_memory_resource_release",
    "cugeo_raster_memory_admission_create_v1",
    "cugeo_raster_memory_admission_get_info_v1",
    "cugeo_raster_memory_admission_try_v1",
    "cugeo_raster_memory_admission_release",
    "cugeo_raster_memory_lease_get_info_v1",
    "cugeo_raster_memory_lease_close_v1",
    "cugeo_raster_memory_lease_release",
)


def _library() -> Any:
    library = _core._lib()
    missing = [name for name in _SYMBOLS if not hasattr(library, name)]
    if missing:
        raise _core.UnsupportedError("native library does not expose memory resources")
    if getattr(library, "_cugeo_raster_memory_resource_v1_bound", False) is True:
        return library
    error = ct.POINTER(_core._Error)
    resource = ct.c_void_p
    library.cugeo_raster_memory_resource_create_cuda_async_pool_v1.argtypes = [
        ct.POINTER(_MemoryResourceOptionsV1), ct.POINTER(resource), error
    ]
    library.cugeo_raster_memory_resource_create_cuda_async_pool_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_resource_create_preallocated_v1.argtypes = [
        ct.POINTER(_MemoryResourceOptionsV1),
        ct.POINTER(_PreallocatedMemoryV1),
        ct.POINTER(resource),
        error,
    ]
    library.cugeo_raster_memory_resource_create_preallocated_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_resource_create_rmm_v1.argtypes = [
        ct.POINTER(_MemoryResourceOptionsV1),
        ct.POINTER(_RmmResourceOptionsV1),
        ct.POINTER(resource),
        error,
    ]
    library.cugeo_raster_memory_resource_create_rmm_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_resource_get_info_v1.argtypes = [
        resource, ct.POINTER(_MemoryResourceInfoV1), error
    ]
    library.cugeo_raster_memory_resource_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_resource_get_rmm_info_v1.argtypes = [
        resource, ct.POINTER(_RmmResourceInfoV1), error
    ]
    library.cugeo_raster_memory_resource_get_rmm_info_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_resource_close_v1.argtypes = [ct.POINTER(resource), error]
    library.cugeo_raster_memory_resource_close_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_resource_release.argtypes = [resource]
    library.cugeo_raster_memory_resource_release.restype = None
    library.cugeo_raster_memory_admission_create_v1.argtypes = [
        ct.POINTER(_MemoryAdmissionOptionsV1), ct.POINTER(resource), error
    ]
    library.cugeo_raster_memory_admission_create_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_admission_get_info_v1.argtypes = [
        resource, ct.POINTER(_MemoryAdmissionInfoV1), error
    ]
    library.cugeo_raster_memory_admission_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_admission_try_v1.argtypes = [
        resource,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_uint32),
        ct.POINTER(resource),
        error,
    ]
    library.cugeo_raster_memory_admission_try_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_admission_close_v1.argtypes = [
        ct.POINTER(resource),
        error,
    ]
    library.cugeo_raster_memory_admission_close_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_admission_release.argtypes = [resource]
    library.cugeo_raster_memory_admission_release.restype = None
    library.cugeo_raster_memory_lease_get_info_v1.argtypes = [
        resource, ct.POINTER(_MemoryLeaseInfoV1), error
    ]
    library.cugeo_raster_memory_lease_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_lease_close_v1.argtypes = [ct.POINTER(resource), error]
    library.cugeo_raster_memory_lease_close_v1.restype = ct.c_uint32
    library.cugeo_raster_memory_lease_release.argtypes = [resource]
    library.cugeo_raster_memory_lease_release.restype = None
    library._cugeo_raster_memory_resource_v1_bound = True
    return library


def _positive(value: int, name: str) -> int:
    value = operator.index(value)
    if value <= 0 or value > ct.c_size_t(-1).value:
        raise ValueError(f"{name} must be a positive size_t")
    return value


def _alignment(value: int) -> int:
    value = _positive(value, "alignment_bytes")
    if value & (value - 1):
        raise ValueError("alignment_bytes must be a power of two")
    return value


def _resource_options(
    *,
    kind: MemoryResourceKind,
    residency: int,
    cuda_context: int,
    device_ordinal: int,
    alignment_bytes: int,
    capacity_bytes: int,
    record_capacity: int,
) -> _MemoryResourceOptionsV1:
    context = _positive(cuda_context, "cuda_context")
    device = operator.index(device_ordinal)
    if device < 0 or device > 2**31 - 1:
        raise ValueError("device_ordinal must be a nonnegative int32")
    value = _MemoryResourceOptionsV1()
    value.abi_size = ct.sizeof(value)
    value.kind = kind
    value.residency = residency
    value.cuda_context = context
    value.device_ordinal = device
    value.guaranteed_alignment_bytes = _alignment(alignment_bytes)
    value.hard_capacity_bytes = _positive(capacity_bytes, "capacity_bytes")
    value.record_capacity = _positive(record_capacity, "record_capacity")
    return value


def _resource_info(value: _MemoryResourceInfoV1) -> MemoryResourceInfo:
    return MemoryResourceInfo(
        MemoryResourceKind(value.kind),
        {2: "pinned-host", 3: "cuda-device"}.get(value.residency, "unknown"),
        value.cuda_context,
        value.device_ordinal,
        value.creator_pid,
        value.guaranteed_alignment_bytes,
        value.hard_capacity_bytes,
        value.record_capacity,
        value.allocation_requests,
        value.successful_allocations,
        value.allocation_failures,
        value.requested_bytes,
        value.current_bytes,
        value.peak_bytes,
        value.largest_request_bytes,
        value.free_requests,
        value.successful_frees,
        value.free_failures,
        value.freed_bytes,
        value.capacity_failures,
        value.tracker_failures,
        value.invalid_free_count,
        value.pending_free_count,
        value.live_allocation_count,
        bool(value.requested_byte_accounting_is_exact),
        bool(value.closed),
    )


class MemoryResource:
    """Owned native resource bound to one CUDA context and device.

    Consumers supply their operation stream and retain its owner through work
    completion. The context must remain live through resource close. Info
    reports the native creator PID, including for an adopted native handle.
    Finalization releases this reference; native consumers retain their allocator
    owners. Explicit close requires no retained consumer or lease.
    """

    def __init__(self, handle: ct.c_void_p) -> None:
        self._handle = ct.c_void_p()
        self._creator_pid: int | None = None
        self._lifecycle_lock = threading.RLock()
        if handle:
            self._creator_pid = self._read_info(handle).creator_pid
        self._handle = handle

    @staticmethod
    def _read_info(handle: ct.c_void_p) -> MemoryResourceInfo:
        value = _MemoryResourceInfoV1()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(
            _library().cugeo_raster_memory_resource_get_info_v1(
                handle, ct.byref(value), ct.byref(error)
            ), error,
        )
        return _resource_info(value)

    def _require_creator_process(self) -> None:
        if self._handle:
            require_creator_process(self._creator_pid, "memory resource")

    @classmethod
    def cuda_async_pool(
        cls,
        *,
        cuda_context: int,
        device_ordinal: int,
        capacity_bytes: int,
        record_capacity: int,
        residency: str = "cuda-device",
        alignment_bytes: int = 256,
    ) -> "MemoryResource":
        locations = {"cuda-device": 3, "pinned-host": 2}
        if residency not in locations:
            raise ValueError("residency must be 'cuda-device' or 'pinned-host'")
        options = _resource_options(
            kind=MemoryResourceKind.CUDA_ASYNC_POOL,
            residency=locations[residency],
            cuda_context=cuda_context,
            device_ordinal=device_ordinal,
            alignment_bytes=alignment_bytes,
            capacity_bytes=capacity_bytes,
            record_capacity=record_capacity,
        )
        resource = cls(ct.c_void_p())
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            _core._check(
                library.cugeo_raster_memory_resource_create_cuda_async_pool_v1(
                    ct.byref(options), ct.byref(resource._handle), ct.byref(error)
                ),
                error,
            )
            resource._creator_pid = resource._read_info(resource._handle).creator_pid
            return resource
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_memory_resource_close_v1,
                resource._handle,
                cleanup_error,
            )
            raise

    @classmethod
    def preallocated(
        cls,
        allocation: CudaBipAllocation,
        *,
        capacity_bytes: int | None = None,
        record_capacity: int,
        alignment_bytes: int = 256,
    ) -> "MemoryResource":
        if not isinstance(allocation, CudaBipAllocation):
            raise TypeError("allocation must be a native CudaBipAllocation")
        capacity = (
            allocation.info.capacity_bytes
            if capacity_bytes is None
            else _positive(capacity_bytes, "capacity_bytes")
        )
        declared_alignment = _alignment(alignment_bytes)
        if allocation.info.device_pointer % declared_alignment:
            raise ValueError("allocation pointer does not satisfy alignment_bytes")
        options = _resource_options(
            kind=MemoryResourceKind.PREALLOCATED,
            residency=3,
            cuda_context=allocation.info.context,
            device_ordinal=allocation.info.device_ordinal,
            alignment_bytes=declared_alignment,
            capacity_bytes=capacity,
            record_capacity=record_capacity,
        )
        owner: _CudaOwnerV1 = allocation._owner_descriptor()
        return cls._bind_preallocated(options, owner,
            pointer=allocation.info.device_pointer,
            extent_bytes=allocation.info.capacity_bytes,
            allocation_alignment_bytes=declared_alignment,
            retained_owners=(allocation,))

    @classmethod
    def _bind_preallocated(
        cls, options: _MemoryResourceOptionsV1, owner: _CudaOwnerV1, *,
        pointer: int, extent_bytes: int, allocation_alignment_bytes: int,
        retained_owners: tuple[Any, ...] = (),
    ) -> "MemoryResource":
        """Bind resolved foreign storage; borrowed descriptors need strong owners.

        The caller resolves residency/context/device and whole-backing capacity
        through its native allocation authority. Backing storage is neither
        allocated nor reformatted; the native constructor owns control/event
        construction and context/range/policy validation. Retained owners
        survive failed close and release on success.
        """
        memory = _PreallocatedMemoryV1()
        memory.abi_size = ct.sizeof(memory)
        memory.data = _positive(pointer, "pointer")
        memory.extent_bytes = _positive(extent_bytes, "extent_bytes")
        memory.allocation_alignment_bytes = _alignment(allocation_alignment_bytes)
        memory.owner = owner.owner
        memory.retain = owner.retain
        memory.release = owner.release
        resource = cls(ct.c_void_p())
        resource._preallocated_owners = tuple(retained_owners)
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            _core._check(
                library.cugeo_raster_memory_resource_create_preallocated_v1(
                    ct.byref(options),
                    ct.byref(memory),
                    ct.byref(resource._handle),
                    ct.byref(error),
                ),
                error,
            )
            resource._creator_pid = resource._read_info(resource._handle).creator_pid
            resource._preallocated_base = int(memory.data)
            resource._preallocated_extent_bytes = int(memory.extent_bytes)
            return resource
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_memory_resource_close_v1,
                resource._handle,
                cleanup_error,
            )
            raise

    @classmethod
    def rmm(
        cls,
        *,
        cuda_context: int,
        device_ordinal: int,
        capacity_bytes: int,
        initial_pool_size_bytes: int,
        record_capacity: int,
        alignment_bytes: int = 256,
    ) -> "MemoryResource":
        """Create a private context-bound native RMM adapter."""
        options = _resource_options(
            kind=MemoryResourceKind.RMM,
            residency=3,
            cuda_context=cuda_context,
            device_ordinal=device_ordinal,
            alignment_bytes=alignment_bytes,
            capacity_bytes=capacity_bytes,
            record_capacity=record_capacity,
        )
        rmm = _RmmResourceOptionsV1()
        rmm.abi_size = ct.sizeof(rmm)
        rmm.initial_pool_size_bytes = _positive(
            initial_pool_size_bytes, "initial_pool_size_bytes"
        )
        resource = cls(ct.c_void_p())
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            _core._check(
                library.cugeo_raster_memory_resource_create_rmm_v1(
                    ct.byref(options),
                    ct.byref(rmm),
                    ct.byref(resource._handle),
                    ct.byref(error),
                ),
                error,
            )
            resource._creator_pid = resource._read_info(resource._handle).creator_pid
            return resource
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_memory_resource_close_v1,
                resource._handle,
                cleanup_error,
            )
            raise

    def info(self) -> MemoryResourceInfo:
        self._require_creator_process()
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("memory resource is closed")
            return self._read_info(self._handle)

    def rmm_info(self) -> RmmResourceInfo:
        self._require_creator_process()
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("memory resource is closed")
            value = _RmmResourceInfoV1()
            value.abi_size = ct.sizeof(value)
            error = _core._error()
            _core._check(
                _library().cugeo_raster_memory_resource_get_rmm_info_v1(
                    self._handle, ct.byref(value), ct.byref(error)
                ),
                error,
            )
            return RmmResourceInfo(
                (value.version_major, value.version_minor, value.version_patch),
                value.cccl_version,
                bytes(value.git_commit).split(b"\0", 1)[0].decode("ascii"),
                bytes(value.license).split(b"\0", 1)[0].decode("ascii"),
                value.cuda_context,
                value.device_ordinal,
                value.initial_pool_size_bytes,
                value.maximum_pool_size_bytes,
                value.current_pool_size_bytes,
                value.allocation_calls,
                value.deallocation_calls,
                value.allocation_failures,
            )

    def close(self) -> None:
        self._require_creator_process()
        _MEMORY_RESOURCE_LIFECYCLE.close(
            self,
            _library().cugeo_raster_memory_resource_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "MemoryResource":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        if not getattr(self, "_handle", None):
            return
        try:
            self._require_creator_process()
            _library().cugeo_raster_memory_resource_release(self._handle)
            self._handle = ct.c_void_p()
        except BaseException:
            _abort()


class MemoryLease:
    """One exact scheduler reservation; close releases it."""

    def __init__(self, handle: ct.c_void_p) -> None:
        self._handle = handle
        self._lifecycle_lock = threading.RLock()

    @property
    def bytes(self) -> int:
        return self._info().bytes

    @property
    def alignment_bytes(self) -> int:
        return self._info().alignment_bytes

    def _info(self) -> _MemoryLeaseInfoV1:
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("memory lease is closed")
            value = _MemoryLeaseInfoV1()
            value.abi_size = ct.sizeof(value)
            error = _core._error()
            _core._check(
                _library().cugeo_raster_memory_lease_get_info_v1(
                    self._handle, ct.byref(value), ct.byref(error)
                ),
                error,
            )
            return value

    def close(self) -> None:
        _MEMORY_LEASE_LIFECYCLE.close(
            self,
            _library().cugeo_raster_memory_lease_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "MemoryLease":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _MEMORY_LEASE_LIFECYCLE.finalize(self, _abort)


class MemoryAdmission:
    """Fixed-record nonblocking admission gate for planned peak-live bytes."""

    def __init__(self, capacity_bytes: int, record_capacity: int) -> None:
        options = _MemoryAdmissionOptionsV1()
        options.abi_size = ct.sizeof(options)
        options.capacity_bytes = _positive(capacity_bytes, "capacity_bytes")
        options.record_capacity = _positive(record_capacity, "record_capacity")
        self._handle = ct.c_void_p()
        self._lifecycle_lock = threading.RLock()
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            _core._check(
                library.cugeo_raster_memory_admission_create_v1(
                    ct.byref(options), ct.byref(self._handle), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_memory_admission_close_v1,
                self._handle,
                cleanup_error,
            )
            raise

    def try_admit(self, bytes: int, alignment_bytes: int = 1) -> MemoryLease | None:
        requested = _positive(bytes, "bytes")
        alignment = _alignment(alignment_bytes)
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("memory admission is closed")
            status = ct.c_uint32()
            lease_owner = MemoryLease(ct.c_void_p())
            error = _core._error()
            cleanup_error = _core._error()
            library = _library()
            try:
                _core._check(
                    library.cugeo_raster_memory_admission_try_v1(
                        self._handle,
                        requested,
                        alignment,
                        ct.byref(status),
                        ct.byref(lease_owner._handle),
                        ct.byref(error),
                    ),
                    error,
                )
                if status.value == 2:
                    if lease_owner._handle:
                        raise _core.CugeoRasterError(
                            "memory admission returned a lease for would-block"
                        )
                    return None
                if status.value != 1 or not lease_owner._handle:
                    raise _core.CugeoRasterError(
                        "memory admission returned an invalid result"
                    )
                return lease_owner
            except BaseException:
                _core._close_raw_handle_or_abort(
                    library.cugeo_raster_memory_lease_close_v1,
                    lease_owner._handle,
                    cleanup_error,
                )
                raise

    def info(self) -> MemoryAdmissionInfo:
        with self._lifecycle_lock:
            if not self._handle:
                raise _core.CugeoRasterError("memory admission is closed")
            value = _MemoryAdmissionInfoV1()
            value.abi_size = ct.sizeof(value)
            error = _core._error()
            _core._check(
                _library().cugeo_raster_memory_admission_get_info_v1(
                    self._handle, ct.byref(value), ct.byref(error)
                ),
                error,
            )
            return MemoryAdmissionInfo(
                value.capacity_bytes,
                value.record_capacity,
                value.requested_bytes,
                value.current_bytes,
                value.peak_bytes,
                value.requests,
                value.acquired,
                value.would_block,
                value.tracker_failures,
                value.live_leases,
                bool(value.requested_byte_accounting_is_exact),
            )

    def close(self) -> None:
        _MEMORY_ADMISSION_LIFECYCLE.close(
            self,
            _library().cugeo_raster_memory_admission_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "MemoryAdmission":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _MEMORY_ADMISSION_LIFECYCLE.finalize(self, _abort)


__all__ = [
    "MemoryAdmission",
    "MemoryAdmissionInfo",
    "MemoryLease",
    "MemoryResource",
    "MemoryResourceInfo",
    "MemoryResourceKind",
    "RmmResourceInfo",
]
