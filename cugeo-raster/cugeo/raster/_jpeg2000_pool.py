# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit shared JPEG2000 pools and atomic context-default lookup."""
from __future__ import annotations

import ctypes as ct
import os
import threading
from dataclasses import dataclass
from typing import Any

from . import _core
from ._ffi.lifecycle import HandleLifecycle
from ._memory_resource import (
    MemoryAdmission, MemoryResource, MemoryResourceInfo, _MemoryResourceInfoV1,
    _positive, _resource_info,
)

_LIFECYCLE = HandleLifecycle("_handle", retained=(("_owners", None),), locks=("_lifecycle_lock",))
_abort_process = os.abort


class _Jpeg2000PoolOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("context", ct.c_size_t), ("device_resource", ct.c_void_p),
        ("pinned_resource", ct.c_void_p), ("admission", ct.c_void_p),
        ("decoder_lanes", ct.c_uint32), ("reserved0", ct.c_uint32),
        ("arena_capacity_bytes", ct.c_uint64), ("reserved", ct.c_uint64 * 4),
    ]


class _Jpeg2000PoolInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("device_resource", _MemoryResourceInfoV1), ("pinned_resource", _MemoryResourceInfoV1),
        ("decoder_lanes", ct.c_uint32), ("lane_ceiling", ct.c_uint32),
        ("warmed_lanes", ct.c_uint32), ("state_capacity", ct.c_uint32),
        ("warmed_states", ct.c_uint32), ("leased_states", ct.c_uint32),
        ("pending_banks", ct.c_uint32),
        ("shutdown", ct.c_uint32), ("reserved0", ct.c_uint32),
        ("admission_capacity_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


@dataclass(frozen=True, slots=True)
class Jpeg2000PoolInfo:
    """Lane policy and committed capacity per bank; both banks share one ledger."""

    device_resource: MemoryResourceInfo
    pinned_resource: MemoryResourceInfo
    decoder_lanes: int
    lane_ceiling: int
    warmed_lanes: int
    state_capacity: int
    warmed_states: int
    leased_states: int
    admission_capacity_bytes: int | None
    pending_banks: int
    shutdown: bool


def _library() -> Any:
    library = _core._lib()
    if getattr(library, "_jpeg2000_pool_bound", False) is True:
        return library
    error = ct.POINTER(_core._Error)
    handle = ct.c_void_p
    library.cugeo_raster_jpeg2000_pool_create_v1.argtypes = [ct.POINTER(_Jpeg2000PoolOptionsV1), ct.POINTER(ct.c_uint32), ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_pool_create_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_clone_v1.argtypes = [handle, ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_pool_clone_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_get_info_v1.argtypes = [handle, ct.POINTER(_Jpeg2000PoolInfoV1), error]
    library.cugeo_raster_jpeg2000_pool_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_trim_v1.argtypes = [handle, error]
    library.cugeo_raster_jpeg2000_pool_trim_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_shutdown_v1.argtypes = [handle, error]
    library.cugeo_raster_jpeg2000_pool_shutdown_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_close_v1.argtypes = [ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_pool_close_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_release.argtypes = [handle]
    library.cugeo_raster_jpeg2000_pool_release.restype = None
    library.cugeo_raster_jpeg2000_default_pool_configure_v1.argtypes = [ct.POINTER(_Jpeg2000PoolOptionsV1), error]
    library.cugeo_raster_jpeg2000_default_pool_configure_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_default_pool_lookup_v1.argtypes = [ct.POINTER(ct.c_uint32), ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_default_pool_lookup_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_default_pool_lookup_wait_v1.argtypes = [ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_default_pool_lookup_wait_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_default_pool_shutdown_v1.argtypes = [error]
    library.cugeo_raster_jpeg2000_default_pool_shutdown_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_read_many_device_v1.argtypes = [handle, handle, ct.POINTER(_core._Window), ct.c_size_t, ct.POINTER(_core._Jpeg2000BatchOutputV1), ct.POINTER(_core._Jpeg2000BatchOptionsV1), ct.POINTER(_core._Jpeg2000BatchReceiptV1), error]
    library.cugeo_raster_jpeg2000_pool_read_many_device_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_submit_many_device_v1.argtypes = [handle, handle, ct.POINTER(_core._Window), ct.c_size_t, ct.POINTER(_core._Jpeg2000BatchOutputV1), ct.POINTER(_core._Jpeg2000BatchOptionsV1), ct.POINTER(handle), ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_pool_submit_many_device_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_batch_query_v1.argtypes = [handle, ct.POINTER(ct.c_int), error]
    library.cugeo_raster_jpeg2000_batch_query_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_pool_resolve_output_admission_v1.argtypes = [handle, ct.c_size_t, handle, ct.c_size_t, ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_pool_resolve_output_admission_v1.restype = ct.c_uint32
    library._jpeg2000_pool_bound = True
    return library


def _options(context: int, device_resource: MemoryResource, pinned_resource: MemoryResource,
             decoder_lanes: int | str, arena_capacity_bytes: int | None,
             admission: MemoryAdmission | None) -> tuple[_Jpeg2000PoolOptionsV1, tuple[Any, ...]]:
    import operator
    if not isinstance(device_resource, MemoryResource) or not isinstance(pinned_resource, MemoryResource):
        raise TypeError("device_resource and pinned_resource must be MemoryResource owners")
    if admission is not None and not isinstance(admission, MemoryAdmission):
        raise TypeError("admission must be a MemoryAdmission")
    value = _Jpeg2000PoolOptionsV1()
    value.abi_size = ct.sizeof(value)
    value.context = _positive(context, "context")
    lanes = 0 if decoder_lanes == "auto" else operator.index(decoder_lanes)
    if not 0 <= lanes <= (1 << 32) - 1:
        raise ValueError("decoder_lanes must fit uint32")
    value.decoder_lanes = lanes
    value.arena_capacity_bytes = 0 if arena_capacity_bytes is None else _positive(arena_capacity_bytes, "arena_capacity_bytes")
    value.device_resource = device_resource._handle
    value.pinned_resource = pinned_resource._handle
    value.admission = None if admission is None else admission._handle
    owners = (device_resource, pinned_resource) + (() if admission is None else (admission,))
    return value, owners


class Jpeg2000Pool:
    """Shared bounded owner. Close releases one reference; shutdown stops acquisitions.

    Resources carry explicit finite byte and record capacities. Borrowed context,
    allocator and operation stream owners must outlive retained native work.
    """
    def __init__(self, handle: ct.c_void_p) -> None:
        self._handle = ct.c_void_p()
        self._lifecycle_lock = threading.RLock()
        self._owners: tuple[Any, ...] | None = None
        self._creator_pid: int | None = None
        if handle:
            info = self._read_info(handle)
            self._creator_pid = info.device_resource.creator_pid
        self._handle = handle

    @staticmethod
    def _read_info(handle: ct.c_void_p) -> Jpeg2000PoolInfo:
        value = _Jpeg2000PoolInfoV1()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _core._check(_library().cugeo_raster_jpeg2000_pool_get_info_v1(handle, ct.byref(value), ct.byref(error)), error)
        return Jpeg2000PoolInfo(_resource_info(value.device_resource), _resource_info(value.pinned_resource),
            value.decoder_lanes, value.lane_ceiling, value.warmed_lanes, value.state_capacity,
            value.warmed_states, value.leased_states, value.admission_capacity_bytes or None,
            value.pending_banks, bool(value.shutdown))

    def _require_creator_process(self) -> None:
        if self._handle and self._creator_pid != os.getpid():
            failure = _core.CugeoRasterError("JPEG2000 pool belongs to another process")
            failure.code = 1
            raise failure

    @classmethod
    def create(cls, *, context: int, device_resource: MemoryResource, pinned_resource: MemoryResource,
               decoder_lanes: int | str = "auto", arena_capacity_bytes: int | None = None,
               admission: MemoryAdmission | None = None) -> Jpeg2000Pool | None:
        """Return a lazy owner, or None when the one-time N-byte admission would block."""
        from .io._nvtiff_convert import _locked
        _, owners = _options(context, device_resource, pinned_resource, decoder_lanes, arena_capacity_bytes, admission)
        with _locked(*owners):
            value, owners = _options(context, device_resource, pinned_resource, decoder_lanes, arena_capacity_bytes, admission)
            status, handle, error = ct.c_uint32(), ct.c_void_p(), _core._error()
            _core._check(_library().cugeo_raster_jpeg2000_pool_create_v1(ct.byref(value), ct.byref(status), ct.byref(handle), ct.byref(error)), error)
            return cls._acquired(status.value, handle, owners)

    @classmethod
    def _acquired(cls, status: int, handle: ct.c_void_p, owners: tuple[Any, ...] = ()) -> Jpeg2000Pool | None:
        if status == 2 and not handle:
            return None
        if status != 1 or not handle:
            raise _core.CugeoRasterError("invalid JPEG2000 pool acquisition result")
        try:
            pool = cls(handle)
            pool._owners = owners
            return pool
        except BaseException:
            _core._close_raw_handle_or_abort(_library().cugeo_raster_jpeg2000_pool_close_v1, handle, _core._error())
            raise

    @classmethod
    def configure_default(cls, *, context: int, device_resource: MemoryResource,
                          pinned_resource: MemoryResource, decoder_lanes: int | str = "auto",
                          arena_capacity_bytes: int | None = None, admission: MemoryAdmission | None = None) -> None:
        """Retain native resources before publication without constructing decoder backing.

        Native configuration retains allocator owners even after the Python wrappers
        are dropped. Explicit resource close fails while native consumers retain it.
        Shut down before destroying the borrowed context; process exit performs no
        implicit default shutdown.
        """
        from .io._nvtiff_convert import _locked
        _, owners = _options(context, device_resource, pinned_resource, decoder_lanes, arena_capacity_bytes, admission)
        with _locked(*owners):
            value, _ = _options(context, device_resource, pinned_resource, decoder_lanes, arena_capacity_bytes, admission)
            error = _core._error()
            _core._check(_library().cugeo_raster_jpeg2000_default_pool_configure_v1(ct.byref(value), ct.byref(error)), error)

    @classmethod
    def lookup_default(cls) -> Jpeg2000Pool | None:
        """Clone the current context's pool, constructing it once if unconfigured.

        Device scratch grows on demand without a byte ceiling. Pool info
        reports the maximum native size for that capacity. The device record
        limit is 256, and pinned limits are 64 MiB and 128 records.
        Record/event metadata initializes eagerly;
        byte backing and decoder states grow on demand, up to eight lanes per
        bank and sixteen shared native state slots under the aggregate limits.
        Configure supplied resources before first publication to override.
        Missing context-lifetime identity support raises code 2. Shutdown
        leaves a terminal tombstone; closing this handle releases a reference.
        Keep the current borrowed CUDA context alive through every retained user.
        """
        status, handle, error = ct.c_uint32(), ct.c_void_p(), _core._error()
        _core._check(_library().cugeo_raster_jpeg2000_default_pool_lookup_v1(ct.byref(status), ct.byref(handle), ct.byref(error)), error)
        return cls._acquired(status.value, handle)

    @classmethod
    def _lookup_default_wait(cls) -> Jpeg2000Pool:
        """Wait natively for initial admission; retain configured owners while blocked."""
        handle, error = ct.c_void_p(), _core._error()
        _core._check(_library().cugeo_raster_jpeg2000_default_pool_lookup_wait_v1(
            ct.byref(handle), ct.byref(error)), error)
        result = cls._acquired(1, handle)
        assert result is not None
        return result

    @staticmethod
    def shutdown_default() -> None:
        """Stop default acquisitions permanently for the current context lifetime."""
        error = _core._error()
        _core._check(_library().cugeo_raster_jpeg2000_default_pool_shutdown_v1(ct.byref(error)), error)

    def clone(self) -> Jpeg2000Pool:
        self._require_creator_process()
        with self._lifecycle_lock:
            self._require_open()
            handle, error = ct.c_void_p(), _core._error()
            _core._check(_library().cugeo_raster_jpeg2000_pool_clone_v1(self._handle, ct.byref(handle), ct.byref(error)), error)
            result = self._acquired(1, handle, self._owners or ())
            assert result is not None
            return result

    def _require_open(self) -> None:
        self._require_creator_process()
        if not self._handle:
            raise ValueError("Jpeg2000Pool is closed")

    def info(self) -> Jpeg2000PoolInfo:
        self._require_creator_process()
        with self._lifecycle_lock:
            self._require_open()
            return self._read_info(self._handle)

    def _resolve_output_admission(self, budget_bytes: int | None = None, *,
                                  record_capacity: int,
                                  admission: MemoryAdmission | None = None) -> MemoryAdmission:
        """Resolve the native output gate; record capacity counts live whole backings."""
        from .io._nvtiff_convert import _locked
        self._require_creator_process()
        if admission is not None and not isinstance(admission, MemoryAdmission):
            raise TypeError("admission must be a MemoryAdmission")
        budget = 0 if budget_bytes is None else _positive(budget_bytes, "budget_bytes")
        records = _positive(record_capacity, "record_capacity")
        result = MemoryAdmission.__new__(MemoryAdmission)
        result._handle = ct.c_void_p()
        result._lifecycle_lock = threading.RLock()
        owners = (self,) if admission is None else (self, admission)
        with _locked(*owners):
            self._require_open()
            if admission is not None and not admission._handle:
                raise ValueError("MemoryAdmission is closed")
            error = _core._error()
            _core._check(_library().cugeo_raster_jpeg2000_pool_resolve_output_admission_v1(
                self._handle, budget, None if admission is None else admission._handle,
                records, ct.byref(result._handle), ct.byref(error)), error)
        if not result._handle:
            raise _core.CugeoRasterError("missing JPEG2000 output admission")
        return result

    def trim(self) -> None:
        """Retire idle storage; pending work through any alias raises code 1."""
        self._require_creator_process()
        with self._lifecycle_lock:
            self._require_open()
            error = _core._error()
            _core._check(_library().cugeo_raster_jpeg2000_pool_trim_v1(self._handle, ct.byref(error)), error)

    def shutdown(self) -> None:
        self._require_creator_process()
        with self._lifecycle_lock:
            self._require_open()
            error = _core._error()
            _core._check(_library().cugeo_raster_jpeg2000_pool_shutdown_v1(self._handle, ct.byref(error)), error)

    def close(self) -> None:
        self._require_creator_process()
        _LIFECYCLE.close(self, _library().cugeo_raster_jpeg2000_pool_close_v1, _core._error, _core._check)

    @property
    def closed(self) -> bool:
        return not bool(self._handle)

    def __enter__(self) -> Jpeg2000Pool:
        self._require_open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _LIFECYCLE.finalize(self, _abort)


def _pool_reference(pool: Jpeg2000Pool) -> Jpeg2000Pool:
    if not isinstance(pool, Jpeg2000Pool):
        raise TypeError("pool must be a Jpeg2000Pool")
    return pool.clone()


def _consume_availability(available: ct.c_void_p, wait: bool) -> None:
    if not available:
        raise _core.CugeoRasterError("JPEG2000 submission returned neither execution nor availability")
    library = _core._lib()
    try:
        if wait:
            error = _core._error()
            _core._check(library.cugeo_raster_jpeg2000_batch_availability_wait_v1(
                available, ct.byref(error)), error)
    finally:
        _core._close_raw_handle_or_abort(library.cugeo_raster_jpeg2000_batch_availability_close_v1,
                                        available, _core._error())


__all__ = ["Jpeg2000Pool", "Jpeg2000PoolInfo"]
