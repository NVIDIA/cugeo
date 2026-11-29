# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin CUDA Array Interface binding for explicit positive-stride layout copies."""

from __future__ import annotations

import ctypes as ct
import operator
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from . import _core
from ._ffi import cuda_driver
from ._ffi.lifecycle import HandleLifecycle


_abort_process = os.abort
_EXECUTION_LEASE_LOCK = threading.Lock()
_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_execution",
    retained=(("_owners", ()),),
)
_BIP_ALLOCATION_LIFECYCLE = HandleLifecycle(
    "_allocation", retained=(("_pointer", 0),), locks=("_lifecycle_lock",)
)
_LAYOUT_PREPARED_LIFECYCLE = HandleLifecycle("_prepared")


@dataclass(frozen=True, slots=True)
class _ExecutionLease:
    source_owner: Any
    destination_owner: Any
    stream: int


_OUTSTANDING_EXECUTION_LEASES: dict[object, _ExecutionLease] = {}


class _CudaOwnerV1(ct.Structure):
    pass


_OwnerCallback = ct.CFUNCTYPE(None, ct.c_void_p)
_CudaOwnerV1._fields_ = [
    ("abi_size", ct.c_uint32),
    ("flags", ct.c_uint32),
    ("owner", ct.c_void_p),
    ("retain", _OwnerCallback),
    ("release", _OwnerCallback),
    ("reserved", ct.c_uint64 * 4),
]


class _LayoutCudaOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("cuda_context", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("source_bands", ct.c_size_t),
        ("dtype", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("band_indexes", ct.POINTER(ct.c_uint32)),
        ("band_index_count", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _LayoutCudaIoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("source", _core._Raster),
        ("destination", _core._Raster),
        ("source_owner", _CudaOwnerV1),
        ("destination_owner", _CudaOwnerV1),
        ("reserved", ct.c_uint64 * 4),
    ]


class _LayoutCudaReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("source_layout", ct.c_uint32),
        ("destination_layout", ct.c_uint32),
        ("source_residency", ct.c_uint32),
        ("destination_residency", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("path", ct.c_uint32),
        ("device_complete", ct.c_uint32),
        ("memory_resource", ct.c_uint32),
        ("logical_bytes", ct.c_uint64),
        ("output_bytes", ct.c_uint64),
        ("copy_bytes", ct.c_uint64),
        ("layout_conversion_bytes", ct.c_uint64),
        ("allocation_count", ct.c_uint64),
        ("allocated_bytes", ct.c_uint64),
        ("host_to_device_transfer_bytes", ct.c_uint64),
        ("device_to_host_transfer_bytes", ct.c_uint64),
        ("device_to_device_copy_bytes", ct.c_uint64),
        ("enqueue_time_ns", ct.c_uint64),
        ("device_execution_time_ns", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CudaBipAllocationOptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("cuda_context", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("bands", ct.c_size_t),
        ("dtype", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("row_pitch_alignment_bytes", ct.c_size_t),
        ("capacity_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CudaBipAllocationInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("cuda_context", ct.c_size_t),
        ("device_ordinal", ct.c_int32),
        ("reserved0", ct.c_uint32),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("bands", ct.c_size_t),
        ("dtype", ct.c_uint32),
        ("layout", ct.c_uint32),
        ("device_pointer", ct.c_size_t),
        ("row_pitch_bytes", ct.c_size_t),
        ("row_pitch_alignment_bytes", ct.c_size_t),
        ("minimum_extent_bytes", ct.c_size_t),
        ("requested_bytes", ct.c_size_t),
        ("capacity_bytes", ct.c_size_t),
        ("allocation_high_water_bytes", ct.c_size_t),
        ("allocation_count", ct.c_uint32),
        ("memory_resource", ct.c_uint32),
        ("control_budget_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


if ct.sizeof(ct.c_size_t) == 8:
    _EXPECTED_SIZES = {
        _CudaOwnerV1: 64,
        _LayoutCudaOptionsV1: 96,
        _LayoutCudaIoV1: 312,
        _LayoutCudaReceiptV1: 160,
        _CudaBipAllocationOptionsV1: 96,
        _CudaBipAllocationInfoV1: 160,
    }
    for _descriptor, _expected in _EXPECTED_SIZES.items():
        if ct.sizeof(_descriptor) != _expected:
            raise ImportError(
                f"{_descriptor.__name__} has size {ct.sizeof(_descriptor)}, expected {_expected}"
            )


_SYMBOLS = (
    "cugeo_raster_layout_cuda_prepare_v1",
    "cugeo_raster_layout_cuda_prepared_destroy_v1",
    "cugeo_raster_layout_cuda_enqueue_v1",
    "cugeo_raster_layout_cuda_execution_query_v1",
    "cugeo_raster_layout_cuda_execution_wait_v1",
    "cugeo_raster_layout_cuda_execution_receipt_v1",
    "cugeo_raster_layout_cuda_execution_destroy_v1",
    "cugeo_raster_cuda_bip_allocation_create_v1",
    "cugeo_raster_cuda_bip_allocation_get_info_v1",
    "cugeo_raster_cuda_bip_allocation_get_raster_v1",
    "cugeo_raster_cuda_bip_allocation_get_owner_v1",
    "cugeo_raster_cuda_bip_allocation_destroy_v1",
)


def _library() -> Any:
    library = _core._lib()
    missing = [name for name in _SYMBOLS if not hasattr(library, name)]
    if missing:
        raise _core.UnsupportedError("native library does not expose CUDA layout copy")
    if getattr(library, "_cugeo_raster_layout_cuda_v1_bound", False) is True:
        return library
    error = ct.POINTER(_core._Error)
    library.cugeo_raster_layout_cuda_prepare_v1.argtypes = [
        ct.POINTER(_LayoutCudaOptionsV1),
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_layout_cuda_prepare_v1.restype = ct.c_uint32
    library.cugeo_raster_layout_cuda_prepared_destroy_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_layout_cuda_prepared_destroy_v1.restype = ct.c_uint32
    library.cugeo_raster_layout_cuda_enqueue_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_LayoutCudaIoV1),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_layout_cuda_enqueue_v1.restype = ct.c_uint32
    library.cugeo_raster_layout_cuda_execution_query_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        error,
    ]
    library.cugeo_raster_layout_cuda_execution_query_v1.restype = ct.c_uint32
    library.cugeo_raster_layout_cuda_execution_wait_v1.argtypes = [ct.c_void_p, error]
    library.cugeo_raster_layout_cuda_execution_wait_v1.restype = ct.c_uint32
    library.cugeo_raster_layout_cuda_execution_receipt_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_LayoutCudaReceiptV1),
        error,
    ]
    library.cugeo_raster_layout_cuda_execution_receipt_v1.restype = ct.c_uint32
    library.cugeo_raster_layout_cuda_execution_destroy_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_layout_cuda_execution_destroy_v1.restype = ct.c_uint32
    library.cugeo_raster_cuda_bip_allocation_create_v1.argtypes = [
        ct.POINTER(_CudaBipAllocationOptionsV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_CudaBipAllocationInfoV1),
        error,
    ]
    library.cugeo_raster_cuda_bip_allocation_create_v1.restype = ct.c_uint32
    library.cugeo_raster_cuda_bip_allocation_get_info_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CudaBipAllocationInfoV1),
        error,
    ]
    library.cugeo_raster_cuda_bip_allocation_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_cuda_bip_allocation_get_raster_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_core._Raster),
        error,
    ]
    library.cugeo_raster_cuda_bip_allocation_get_raster_v1.restype = ct.c_uint32
    library.cugeo_raster_cuda_bip_allocation_get_owner_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CudaOwnerV1),
        error,
    ]
    library.cugeo_raster_cuda_bip_allocation_get_owner_v1.restype = ct.c_uint32
    library.cugeo_raster_cuda_bip_allocation_destroy_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_cuda_bip_allocation_destroy_v1.restype = ct.c_uint32
    library._cugeo_raster_layout_cuda_v1_bound = True
    return library


def _check(result: int, error: _core._Error) -> None:
    _core._check_cuda(result, error, "CUDA layout copy is unavailable")




@_OwnerCallback
def _owner_noop(_owner: int) -> None:
    # Python's execution object retains the actual owners. The callbacks make
    # that ownership explicit to the C ABI and remain valid for process life.
    return None


def _python_owner(owner: Any) -> _CudaOwnerV1:
    descriptor = _CudaOwnerV1()
    descriptor.abi_size = ct.sizeof(_CudaOwnerV1)
    descriptor.owner = id(owner)
    descriptor.retain = _owner_noop
    descriptor.release = _owner_noop
    return descriptor


class _RasterView(tuple):
    __slots__ = ()

    @property
    def owner(self) -> Any:
        return self[0]

    @property
    def interface(self) -> dict[str, Any]:
        return self[1]

    @property
    def descriptor(self) -> _core._Raster:
        return self[2]

    @property
    def dtype(self) -> Any:
        return self[3]

    @property
    def logical_shape(self) -> tuple[int, int, int]:
        return self[4]


def _raster(array: Any, name: str, *, writable: bool) -> _RasterView:
    import numpy as np

    descriptor, interface = _core._cuda_interface(array, writable=writable)
    return _RasterView((array, interface, descriptor, np.dtype(interface["typestr"]),
                        (descriptor.bands, descriptor.height, descriptor.width)))


def _register_execution_lease(
    source: _RasterView,
    destination: _RasterView,
    source_owner: Any,
    destination_owner: Any,
    stream: int,
    execution_owner: Any | None = None,
) -> object:
    token = object()
    try:
        with _EXECUTION_LEASE_LOCK:
            lease = _ExecutionLease(
                source_owner,
                destination_owner,
                stream,
            )
            _OUTSTANDING_EXECUTION_LEASES[token] = lease
            if execution_owner is not None:
                execution_owner._lease_token = token
            return token
    except BaseException:
        with _EXECUTION_LEASE_LOCK:
            _OUTSTANDING_EXECUTION_LEASES.pop(token, None)
        if (
            execution_owner is not None
            and getattr(execution_owner, "_lease_token", None) is token
        ):
            execution_owner._lease_token = None
        raise


def _release_execution_lease(token: object | None) -> None:
    if token is None:
        return
    with _EXECUTION_LEASE_LOCK:
        lease = _OUTSTANDING_EXECUTION_LEASES.pop(token, None)
    # Release Python owners only after leaving the registry lock. An owner's
    # finalizer may itself enter a cugeo-raster lifecycle path.
    del lease


_LAYOUTS = {
    1: "tightly-packed-bip",
    2: "pitched-bip",
    5: "tightly-packed-bsq",
    6: "pitched-bsq",
    7: "single-band-packed",
}
_PATHS = {
    101: "cuda-direct-bip",
    102: "cuda-direct-bsq",
    103: "cuda-direct-single-band",
    105: "cuda-bip-to-bsq-c3",
    106: "cuda-bip-to-bsq-c4",
    107: "cuda-bip-to-bsq-c8",
    108: "cuda-bip-to-bsq-generic",
    110: "cuda-bsq-to-bip-c3",
    111: "cuda-bsq-to-bip-c4",
    112: "cuda-bsq-to-bip-c8",
    113: "cuda-bsq-to-bip-generic",
    114: "cuda-generic-strided",
}


@dataclass(frozen=True, slots=True)
class CudaLayoutCopyReceipt:
    source_layout: str
    destination_layout: str
    source_residency: str
    destination_residency: str
    backend: str
    path: str
    logical_bytes: int
    output_bytes: int
    copy_bytes: int
    layout_conversion_bytes: int
    allocation_count: int
    allocated_bytes: int
    memory_resource: str
    host_to_device_transfer_bytes: int
    device_to_host_transfer_bytes: int
    device_to_device_copy_bytes: int
    enqueue_time_ns: int
    device_execution_time_ns: int | None
    device_complete: bool


@dataclass(frozen=True, slots=True)
class CudaLayoutCopyResult:
    array: Any
    receipt: CudaLayoutCopyReceipt


@dataclass(frozen=True, slots=True)
class CudaBipAllocationInfo:
    context: int
    device_ordinal: int
    width: int
    height: int
    bands: int
    dtype: str
    layout: str
    device_pointer: int
    row_pitch_bytes: int
    row_pitch_alignment_bytes: int
    minimum_extent_bytes: int
    requested_bytes: int
    capacity_bytes: int
    allocation_high_water_bytes: int
    allocation_count: int
    memory_resource: str
    control_budget_bytes: int


def _receipt(value: _LayoutCudaReceiptV1) -> CudaLayoutCopyReceipt:
    return CudaLayoutCopyReceipt(
        _LAYOUTS.get(value.source_layout, f"unknown-{value.source_layout}"),
        _LAYOUTS.get(value.destination_layout, f"unknown-{value.destination_layout}"),
        "cuda-device",
        "cuda-device",
        "cuda",
        _PATHS.get(value.path, f"unknown-{value.path}"),
        value.logical_bytes,
        value.output_bytes,
        value.copy_bytes,
        value.layout_conversion_bytes,
        value.allocation_count,
        value.allocated_bytes,
        {0: "none", 1: "cuda-runtime"}.get(value.memory_resource, f"unknown-{value.memory_resource}"),
        value.host_to_device_transfer_bytes,
        value.device_to_host_transfer_bytes,
        value.device_to_device_copy_bytes,
        value.enqueue_time_ns,
        value.device_execution_time_ns if value.device_complete else None,
        bool(value.device_complete),
    )


def _allocation_info(value: _CudaBipAllocationInfoV1) -> CudaBipAllocationInfo:
    return CudaBipAllocationInfo(
        value.cuda_context,
        value.device_ordinal,
        value.width,
        value.height,
        value.bands,
        {1: "uint8", 2: "uint16", 3: "float32"}.get(value.dtype, f"unknown-{value.dtype}"),
        _LAYOUTS.get(value.layout, f"unknown-{value.layout}"),
        value.device_pointer,
        value.row_pitch_bytes,
        value.row_pitch_alignment_bytes,
        value.minimum_extent_bytes,
        value.requested_bytes,
        value.capacity_bytes,
        value.allocation_high_water_bytes,
        value.allocation_count,
        "cuda-runtime" if value.memory_resource == 1 else f"unknown-{value.memory_resource}",
        value.control_budget_bytes,
    )


class CudaBipAllocation:
    """Owned pitched BIP allocation with an explicit CUDA Array Interface."""

    def __init__(self, handle: ct.c_void_p, info: _CudaBipAllocationInfoV1, dtype: Any) -> None:
        self._lifecycle_lock = threading.RLock()
        self._allocation = handle
        self.info: CudaBipAllocationInfo | None = None
        self._dtype = dtype
        self._shape = (0, 0, 0)
        self._pointer = 0
        self._pending_stream: int | None = None
        self._inflight = 0
        self._adopt_info(info, dtype)

    def _adopt_info(self, info: _CudaBipAllocationInfoV1, dtype: Any) -> None:
        public_info = _allocation_info(info)
        shape = (info.bands, info.height, info.width)
        self.info = public_info
        self._dtype = dtype
        self._shape = shape
        self._pointer = info.device_pointer

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            if not self._allocation:
                raise _core.CugeoRasterError("CUDA BIP allocation is closed")
            item = self._dtype.itemsize
            assert self.info is not None
            return {
                "version": 3,
                "shape": self._shape,
                "typestr": self._dtype.str,
                "data": (self._pointer, False),
                "strides": (item, self.info.row_pitch_bytes, self._shape[0] * item),
                "stream": self._pending_stream,
            }

    def _begin_write(self, stream: int) -> None:
        with self._lifecycle_lock:
            if self._inflight:
                raise _core.CugeoRasterError(
                    "CUDA BIP allocation already has an in-flight writer"
                )
            self._inflight += 1
            self._pending_stream = 1 if stream == 0 else stream

    def _complete_write(self) -> None:
        with self._lifecycle_lock:
            if self._inflight:
                self._inflight -= 1
            if not self._inflight:
                self._pending_stream = None

    def _owner_descriptor(self) -> _CudaOwnerV1:
        with self._lifecycle_lock:
            owner = _CudaOwnerV1()
            owner.abi_size = ct.sizeof(_CudaOwnerV1)
            error = _core._error()
            _check(
                _library().cugeo_raster_cuda_bip_allocation_get_owner_v1(
                    self._allocation, ct.byref(owner), ct.byref(error)
                ),
                error,
            )
            return owner

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._allocation and self._inflight:
                raise _core.CugeoRasterError(
                    "CUDA BIP allocation has an in-flight writer"
                )
            _BIP_ALLOCATION_LIFECYCLE.close(
                self,
                _library().cugeo_raster_cuda_bip_allocation_destroy_v1,
                _core._error,
                _check,
            )

    def __enter__(self) -> "CudaBipAllocation":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _BIP_ALLOCATION_LIFECYCLE.finalize(self, _abort)


@contextmanager
def _hold_allocation_lifecycle_locks(
    source: Any, destination: Any
) -> Iterator[None]:
    # Every path takes allocation locks in one stable order and only then
    # enters the execution-lease registry. Completion uses the same
    # allocation-before-registry order, so no global lock cycle is possible.
    allocations = sorted(
        {
            id(owner): owner
            for owner in (source, destination)
            if isinstance(owner, CudaBipAllocation)
        }.values(),
        key=id,
    )
    acquired: list[CudaBipAllocation] = []
    try:
        for allocation in allocations:
            allocation._lifecycle_lock.acquire()
            acquired.append(allocation)
        yield
    finally:
        for allocation in reversed(acquired):
            allocation._lifecycle_lock.release()


def _allocate_bip(shape, dtype, context, *, row_pitch_alignment_bytes, capacity_bytes, include_control=False):
    alignment = operator.index(row_pitch_alignment_bytes)
    capacity = operator.index(capacity_bytes)
    options = _CudaBipAllocationOptionsV1()
    options.abi_size = ct.sizeof(_CudaBipAllocationOptionsV1)
    options.flags = int(include_control)
    options.cuda_context = context
    options.bands, options.height, options.width = shape
    options.dtype = {"uint8": 1, "uint16": 2, "float32": 3}[str(dtype)]
    options.row_pitch_alignment_bytes = alignment
    options.capacity_bytes = capacity
    info = _CudaBipAllocationInfoV1()
    info.abi_size = ct.sizeof(_CudaBipAllocationInfoV1)
    allocation = CudaBipAllocation(ct.c_void_p(), info, dtype)
    error = _core._error()
    cleanup_error = _core._error()
    library = _library()
    try:
        _check(
            library.cugeo_raster_cuda_bip_allocation_create_v1(
                ct.byref(options),
                ct.byref(allocation._allocation),
                ct.byref(info),
                ct.byref(error),
            ),
            error,
        )
        allocation._adopt_info(info, dtype)
        return allocation
    except BaseException:
        _core._close_raw_handle_or_abort(
            library.cugeo_raster_cuda_bip_allocation_destroy_v1,
            allocation._allocation,
            cleanup_error,
        )
        raise


class CudaLayoutCopy:
    """Reusable CUDA layout copy with optional one-based ordered band indexes.

    The input shape is CHW. Repeated indexes occupy independent output bands.
    The first use uploads a selection map, which stays with the preparation.
    """

    def __init__(
        self, shape: tuple[int, int, int], dtype: Any, *, context: int | None = None,
        indexes: Any = None,
    ) -> None:
        self._prepared = ct.c_void_p()
        import numpy as np

        if len(shape) != 3:
            raise ValueError("shape must be (bands, height, width)")
        bands, height, width = (operator.index(value) for value in shape)
        if min(height, width, bands) <= 0:
            raise ValueError("shape dimensions must be positive")
        if max(height, width, bands) > ct.c_size_t(-1).value:
            raise OverflowError("shape dimensions exceed size_t")
        dtype = np.dtype(dtype)
        if not dtype.isnative or str(dtype) not in {"uint8", "uint16", "float32"}:
            raise _core.UnsupportedError("dtype must be native uint8, uint16, or float32")
        if context is None:
            if not _core.capabilities().get("cuda_layout_copy", False):
                raise _core.UnsupportedError("library was built without CUDA layout copy")
            context = cuda_driver.current_context(cuda_driver.driver)
        context = operator.index(context)
        options = _LayoutCudaOptionsV1()
        options.abi_size = ct.sizeof(_LayoutCudaOptionsV1)
        options.cuda_context = context
        options.width = width
        options.height = height
        options.source_bands = bands
        options.dtype = {"uint8": 1, "uint16": 2, "float32": 3}[str(dtype)]
        selected = None
        if indexes is not None:
            values = tuple(operator.index(index) for index in indexes)
            if not values or any(index <= 0 or index > min(bands, 2**32 - 1) for index in values):
                raise ValueError("indexes must be nonempty one-based source bands")
            selected = (ct.c_uint32 * len(values))(*values)
            options.band_indexes = selected
            options.band_index_count = len(values)
        self._source_shape = (bands, height, width)
        self.shape = (bands if selected is None else len(selected), height, width)
        self.dtype = dtype
        self.context = context
        error = _core._error()
        _check(
            _library().cugeo_raster_layout_cuda_prepare_v1(
                ct.byref(options), ct.byref(self._prepared), ct.byref(error)
            ),
            error,
        )

    def allocate_bip(
        self, *, row_pitch_alignment_bytes: int = 128, capacity_bytes: int
    ) -> CudaBipAllocation:
        """Allocate in the bound context synchronously, without selecting a stream."""
        return _allocate_bip(self.shape, self.dtype, self.context,
            row_pitch_alignment_bytes=row_pitch_alignment_bytes, capacity_bytes=capacity_bytes)

    def enqueue(
        self,
        source: Any,
        *,
        out: Any,
        stream: int | Any = None,
    ) -> "CudaLayoutCopyExecution":
        if not self._prepared:
            raise _core.CugeoRasterError("CUDA layout-copy preparation is closed")
        stream_value, stream_owner = _core._cuda_stream(stream)
        with _hold_allocation_lifecycle_locks(source, out):
            source_view = _raster(source, "source", writable=False)
            destination_view = _raster(
                out, "destination", writable=True
            )
            if (
                source_view.logical_shape != self._source_shape
                or destination_view.logical_shape != self.shape
            ):
                raise ValueError("source/destination shape does not match the prepared shape")
            if source_view.dtype != self.dtype or destination_view.dtype != self.dtype:
                raise ValueError("source/destination dtype does not match the prepared dtype")
            _core._require_cuda_array_ready(source_view.interface, stream_value, "source")
            _core._require_cuda_array_ready(
                destination_view.interface, stream_value, "destination"
            )
            owns_allocation_write = isinstance(out, CudaBipAllocation)
            execution_owner = CudaLayoutCopyExecution(
                ct.c_void_p(),
                self,
                source,
                out,
                stream_owner,
                None,
            )
            lease_token: object | None = None
            try:
                lease_token = _register_execution_lease(
                    source_view,
                    destination_view,
                    source,
                    out,
                    stream_value,
                    execution_owner,
                )
                if owns_allocation_write:
                    out._begin_write(stream_value)
                descriptor = _LayoutCudaIoV1()
                descriptor.abi_size = ct.sizeof(_LayoutCudaIoV1)
                descriptor.source = source_view.descriptor
                descriptor.destination = destination_view.descriptor
                descriptor.source_owner = (
                    source._owner_descriptor()
                    if isinstance(source, CudaBipAllocation)
                    else _python_owner(source)
                )
                descriptor.destination_owner = (
                    out._owner_descriptor()
                    if isinstance(out, CudaBipAllocation)
                    else _python_owner(out)
                )
                error = _core._error()
                library = _library()
                _check(
                    library.cugeo_raster_layout_cuda_enqueue_v1(
                        self._prepared,
                        ct.byref(descriptor),
                        stream_value,
                        ct.byref(execution_owner._execution),
                        ct.byref(error),
                    ),
                    error,
                )
                return execution_owner
            except BaseException:
                try:
                    if (
                        lease_token is not None
                        and execution_owner._lease_token is not lease_token
                    ):
                        _release_execution_lease(lease_token)
                        execution_owner._complete = True
                        execution_owner._owners = ()
                    else:
                        execution_owner.close()
                except BaseException:
                    _abort_process()
                raise

    def close(self) -> None:
        _LAYOUT_PREPARED_LIFECYCLE.close(
            self,
            _library().cugeo_raster_layout_cuda_prepared_destroy_v1,
            _core._error,
            _check,
        )

    def __enter__(self) -> "CudaLayoutCopy":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _LAYOUT_PREPARED_LIFECYCLE.finalize(self, _abort)


class CudaLayoutCopyExecution:
    """Explicit completion retaining source, destination, stream, and plan."""

    def __init__(
        self,
        execution: ct.c_void_p,
        prepared: CudaLayoutCopy,
        source: Any,
        destination: Any,
        stream: Any,
        lease_token: object,
    ) -> None:
        self._execution = execution
        self._owners = (prepared, source, destination, stream)
        self.array = destination
        self._complete = False
        self._lease_token: object | None = lease_token

    def _mark_complete(self) -> None:
        if not self._complete and isinstance(self.array, CudaBipAllocation):
            self.array._complete_write()
        if not self._complete:
            _release_execution_lease(self._lease_token)
            self._lease_token = None
        self._complete = True

    @property
    def receipt(self) -> CudaLayoutCopyReceipt:
        if not self._execution:
            raise _core.CugeoRasterError("CUDA layout-copy execution is closed")
        value = _LayoutCudaReceiptV1()
        value.abi_size = ct.sizeof(_LayoutCudaReceiptV1)
        error = _core._error()
        _check(
            _library().cugeo_raster_layout_cuda_execution_receipt_v1(
                self._execution, ct.byref(value), ct.byref(error)
            ),
            error,
        )
        return _receipt(value)

    def query(self) -> bool:
        if not self._execution:
            return True
        complete = _EXECUTION_LIFECYCLE.query(
            self,
            _library().cugeo_raster_layout_cuda_execution_query_v1,
            _core._error,
            _check,
        )
        if complete:
            self._mark_complete()
        return complete

    def wait(self) -> CudaLayoutCopyResult:
        if not self._execution:
            raise _core.CugeoRasterError("CUDA layout-copy execution is closed")
        _EXECUTION_LIFECYCLE.wait(
            self,
            _library().cugeo_raster_layout_cuda_execution_wait_v1,
            _core._error,
            _check,
        )
        self._mark_complete()
        return CudaLayoutCopyResult(self.array, self.receipt)

    def close(self) -> None:
        # enqueue's failure path closes an owner whose native handle was never
        # created; that close must succeed even when the library cannot load.
        destroy = (
            _library().cugeo_raster_layout_cuda_execution_destroy_v1
            if self._execution
            else None
        )
        _EXECUTION_LIFECYCLE.close(self, destroy, _core._error, _check)
        if not self._complete:
            self._mark_complete()

    def __enter__(self) -> "CudaLayoutCopyExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        if not getattr(self, "_execution", None) and getattr(
            self, "_complete", True
        ):
            return
        try:
            self.close()
        except BaseException:
            _abort()


__all__ = [
    "CudaBipAllocation",
    "CudaBipAllocationInfo",
    "CudaLayoutCopy",
    "CudaLayoutCopyExecution",
    "CudaLayoutCopyReceipt",
    "CudaLayoutCopyResult",
]
