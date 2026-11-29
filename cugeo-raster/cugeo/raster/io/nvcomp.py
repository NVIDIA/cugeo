# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched nvCOMP Deflate reads of tiled TIFF windows into CUDA arrays.

This advanced surface requires a native library built with the ``nvcomp``
feature. It reads little-endian tiled UInt16 single-band Deflate TIFF images
with predictor 1 or 2. Every tile's zlib header, nvCOMP status, decompressed
size, and Adler-32 checksum are verified before any destination is written.
Synchronous calls return after device completion; submitted batches retain their
resources until explicit completion and close.
"""

from __future__ import annotations

import ctypes as ct
import enum
import operator
import os
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .. import _core
from .._ffi.structures import _NativeRasterV1
from .._ffi.errors import DatasetIOShapeError, operation_context
from ..windows import _integer_window
from .._ffi.lifecycle import HandleLifecycle
from .._memory_resource import (
    MemoryResource,
    MemoryResourceInfo,
    _MemoryResourceInfoV1,
    _resource_info,
)
from ._nvtiff_convert import _locked, _native_source, _stream

__all__ = [
    "DeflateTiffIntegrityError",
    "DeflateTiffReader",
    "DeflateTiffPending",
    "DeflateTiffReceipt",
    "DeflateTiffRequest",
    "DeflateTiffResult",
    "DeflateTiffStatus",
]

_LIMIT_PINNED = 1
_LIMIT_DEVICE = 2


class DeflateTiffStatus(enum.IntEnum):
    COMPLETED = 0
    ZLIB_HEADER_INVALID = 1
    DECOMPRESS_FAILED = 2
    SIZE_MISMATCH = 3
    CHECKSUM_MISMATCH = 4
    STREAM_TOO_SHORT = 5


@dataclass(frozen=True)
class DeflateTiffRequest:
    dataset: Any
    window: _core.Window
    out: Any
    image_index: int = 0


@dataclass(frozen=True)
class DeflateTiffResult:
    status: DeflateTiffStatus
    failed_tile_count: int
    first_failed_tile: int | None
    nvcomp_status: int | None


@dataclass(frozen=True)
class DeflateTiffReceipt:
    results: tuple[DeflateTiffResult, ...]
    request_count: int
    failed_request_count: int
    tile_count: int
    failed_tile_count: int
    piece_count: int
    storage_read_bytes: int
    host_to_device_bytes: int
    device_to_host_bytes: int
    decompressed_bytes: int
    output_bytes: int
    conversion_bytes: int
    pinned_capacity_bytes: int
    device_capacity_bytes: int
    nvcomp_temp_bytes: int
    host_read_ns: int
    host_prepare_ns: int
    device_ns: int
    total_ns: int
    bank_index: int
    bank_reused: bool
    device_allocation_calls: int
    pinned_allocation_calls: int
    device_resource: MemoryResourceInfo | None
    """Device resource ledger when completion was first observed, if any."""
    pinned_resource: MemoryResourceInfo | None
    """Pinned resource ledger when completion was first observed, if any."""
    iterator_budget_bytes: int | None = None
    iterator_output_capacity_bytes: int | None = None
    iterator_native_capacity_bytes: int | None = None
    iterator_output_retained_bytes: int | None = None
    iterator_output_peak_bytes: int | None = None


class DeflateTiffIntegrityError(_core.CugeoRasterError):
    """Raised when at least one request failed verification.

    Destinations of failed requests are unchanged; completed requests are
    valid and identified by ``receipt.results``.
    """

    def __init__(self, message: str, receipt: DeflateTiffReceipt) -> None:
        super().__init__(message)
        self.receipt = receipt


class _OptionsV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("stream", ct.c_size_t),
        ("max_pinned_bytes", ct.c_uint64),
        ("max_device_bytes", ct.c_uint64),
        ("host_threads", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("device_resource", ct.c_void_p),
        ("pinned_resource", ct.c_void_p),
        ("reserved", ct.c_uint64 * 4),
    ]


class _RequestV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("dataset", ct.c_void_p),
        ("image_index", ct.c_uint64),
        ("window", _core._Window),
        ("destination", _NativeRasterV1),
        ("reserved", ct.c_uint64 * 2),
    ]


class _ResultV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("status", ct.c_uint32),
        ("failed_tile_count", ct.c_uint32),
        ("first_failed_tile", ct.c_uint64),
        ("nvcomp_status", ct.c_int32),
        ("has_nvcomp_status", ct.c_uint32),
        ("reserved", ct.c_uint64 * 2),
    ]


_RECEIPT_COUNTERS = (
    "request_count",
    "failed_request_count",
    "tile_count",
    "failed_tile_count",
    "piece_count",
    "storage_read_bytes",
    "host_to_device_bytes",
    "device_to_host_bytes",
    "decompressed_bytes",
    "output_bytes",
    "conversion_bytes",
    "pinned_capacity_bytes",
    "device_capacity_bytes",
    "nvcomp_temp_bytes",
    "host_read_ns",
    "host_prepare_ns",
    "device_ns",
    "total_ns",
    "bank_index",
    "bank_reused",
    "device_allocation_calls",
    "pinned_allocation_calls",
)


class _ReceiptV1(ct.Structure):
    _fields_ = (
        [("abi_size", ct.c_uint32), ("flags", ct.c_uint32)]
        + [(name, ct.c_uint64) for name in _RECEIPT_COUNTERS]
        + [
            ("device_resource_known", ct.c_uint32),
            ("pinned_resource_known", ct.c_uint32),
            ("device_resource", _MemoryResourceInfoV1),
            ("pinned_resource", _MemoryResourceInfoV1),
            ("reserved", ct.c_uint64 * 4),
        ]
    )


for _structure, _size in ((_OptionsV1, 88), (_RequestV1, 192), (_ResultV1, 48), (_ReceiptV1, 688)):
    assert ct.sizeof(_structure) == _size, _structure.__name__

_SYMBOLS = (
    "cugeo_raster_deflate_tiff_reader_create_v1",
    "cugeo_raster_deflate_tiff_reader_read_many_v1",
    "cugeo_raster_deflate_tiff_reader_release_v1",
    "cugeo_raster_deflate_tiff_reader_submit_many_v1",
    "cugeo_raster_deflate_tiff_batch_query_v1",
    "cugeo_raster_deflate_tiff_batch_complete_v1",
    "cugeo_raster_deflate_tiff_batch_close_v1",
)


def _library() -> Any:
    library = _core._lib()
    if any(not hasattr(library, name) for name in _SYMBOLS):
        raise _core.UnsupportedError(
            "native library does not expose the nvCOMP Deflate TIFF reader"
        )
    if getattr(library, "_cugeo_raster_deflate_tiff_v1_bound", False) is True:
        return library
    error = ct.POINTER(_core._Error)
    library.cugeo_raster_deflate_tiff_reader_create_v1.argtypes = [
        ct.POINTER(_OptionsV1),
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_deflate_tiff_reader_create_v1.restype = ct.c_uint32
    library.cugeo_raster_deflate_tiff_reader_read_many_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_RequestV1),
        ct.c_size_t,
        ct.POINTER(_ResultV1),
        ct.POINTER(_ReceiptV1),
        error,
    ]
    library.cugeo_raster_deflate_tiff_reader_read_many_v1.restype = ct.c_uint32
    library.cugeo_raster_deflate_tiff_reader_release_v1.argtypes = [ct.c_void_p]
    library.cugeo_raster_deflate_tiff_reader_release_v1.restype = None
    library.cugeo_raster_deflate_tiff_reader_submit_many_v1.argtypes = [
        ct.c_void_p, ct.POINTER(_RequestV1), ct.c_size_t, ct.POINTER(ct.c_void_p), error,
    ]
    library.cugeo_raster_deflate_tiff_reader_submit_many_v1.restype = ct.c_uint32
    library.cugeo_raster_deflate_tiff_batch_query_v1.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), error]
    library.cugeo_raster_deflate_tiff_batch_query_v1.restype = ct.c_uint32
    library.cugeo_raster_deflate_tiff_batch_complete_v1.argtypes = [
        ct.c_void_p, ct.POINTER(_ResultV1), ct.c_size_t, ct.POINTER(_ReceiptV1), error,
    ]
    library.cugeo_raster_deflate_tiff_batch_complete_v1.restype = ct.c_uint32
    library.cugeo_raster_deflate_tiff_batch_close_v1.argtypes = [ct.POINTER(ct.c_void_p), error]
    library.cugeo_raster_deflate_tiff_batch_close_v1.restype = ct.c_uint32
    library._cugeo_raster_deflate_tiff_v1_bound = True
    return library


def _limit(value: int | None, name: str) -> int:
    if value is None:
        return 0
    number = operator.index(value)
    if number <= 0 or number >= 1 << 64:
        raise ValueError(f"{name} must be a positive uint64 when provided")
    return number


class DeflateTiffReader:
    """Reusable nvCOMP Deflate reader bound to one CUDA stream and context.

    Two retained banks allow host reads for the next batch to overlap device
    work. Memory limits cover both banks, including pending executions.

    ``device_resource`` and ``pinned_resource`` optionally supply the device
    scratch and pinned staging. Each must be an open :class:`MemoryResource`
    of ``cuda-device`` or ``pinned-host`` residency bound to the current
    context and its device, guaranteeing 256-byte or 64-byte alignment. The
    reader and each pending batch keep it until the reader and its last
    pending batch are closed. Without one, that memory comes from
    ``cudaMalloc`` or ``cudaHostAlloc``. A batch
    whose scratch a resource cannot hold raises ``ResourceLimitError`` with
    ``code`` 8 (``CUGEO_RASTER_RESOURCE_LIMIT``) before any read or write.
    """

    def __init__(
        self,
        *,
        stream: Any = None,
        host_threads: int = 1,
        max_pinned_bytes: int | None = None,
        max_device_bytes: int | None = None,
        device_resource: MemoryResource | None = None,
        pinned_resource: MemoryResource | None = None,
    ) -> None:
        library = _library()
        pointer, self._stream_owner = _stream(stream)
        threads = operator.index(host_threads)
        if not 1 <= threads <= 256:
            raise ValueError("host_threads must be between 1 and 256")
        resources = tuple(
            resource for resource in (device_resource, pinned_resource) if resource is not None
        )
        if any(not isinstance(resource, MemoryResource) for resource in resources):
            raise TypeError("device_resource and pinned_resource must be MemoryResource or None")
        options = _OptionsV1()
        options.abi_size = ct.sizeof(options)
        options.stream = pointer
        options.max_pinned_bytes = _limit(max_pinned_bytes, "max_pinned_bytes")
        options.max_device_bytes = _limit(max_device_bytes, "max_device_bytes")
        options.flags = (_LIMIT_PINNED if max_pinned_bytes is not None else 0) | (
            _LIMIT_DEVICE if max_device_bytes is not None else 0
        )
        options.host_threads = threads
        self._stream = pointer
        self._resources = resources
        self._pending = weakref.WeakSet()
        self._lock = threading.Lock()
        self._handle = ct.c_void_p()
        error = _core._error()
        with _locked(*resources):
            if any(not resource._handle for resource in resources):
                raise _core.CugeoRasterError("Deflate memory resource is closed")
            options.device_resource = None if device_resource is None else device_resource._handle
            options.pinned_resource = None if pinned_resource is None else pinned_resource._handle
            _core._check(
                library.cugeo_raster_deflate_tiff_reader_create_v1(
                    ct.byref(options), ct.byref(self._handle), ct.byref(error)
                ),
                error,
            )

    @property
    def closed(self) -> bool:
        return not self._handle

    def submit_many_into(self, requests: Sequence[DeflateTiffRequest]) -> "DeflateTiffPending":
        """Read compressed ranges and enqueue a batch without a device wait."""
        library = _library()
        requests = tuple(requests)
        if not requests:
            raise ValueError("requests must be nonempty")
        native = (_RequestV1 * len(requests))()
        keep_alive = []
        for index, request in enumerate(requests):
            if not isinstance(request, DeflateTiffRequest):
                raise TypeError("requests must contain DeflateTiffRequest values")
            window = _integer_window(request.window).flatten()
            from ._masks_cuda import _descriptor
            raster, interface = _descriptor(request.out, writable=True)
            _core._require_cuda_array_ready(interface, self._stream, "out")
            item = native[index]
            item.abi_size = ct.sizeof(item)
            item.dataset = _native_source(request.dataset)
            item.image_index = operator.index(request.image_index)
            item.window = _core._Window(ct.sizeof(_core._Window), 0, *window)
            item.destination = raster
            keep_alive.append((request.dataset, request.out))
        pending = DeflateTiffPending(len(requests), keep_alive, self._stream_owner, self._resources)
        error = _core._error()
        with self._lock:
            if not self._handle:
                raise ValueError("DeflateTiffReader is closed")
            with operation_context("dataset.read", buffer=DatasetIOShapeError):
                _core._check(library.cugeo_raster_deflate_tiff_reader_submit_many_v1(
                    self._handle, native, len(requests), ct.byref(pending._handle), ct.byref(error),
                ), error)
        self._pending.add(pending)
        return pending

    def close(self) -> None:
        with self._lock:
            if self._handle:
                _library().cugeo_raster_deflate_tiff_reader_release_v1(self._handle)
                self._handle = ct.c_void_p()
                self._stream_owner = None
                self._resources = ()

    def __enter__(self) -> "DeflateTiffReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()


_PENDING_LIFECYCLE = HandleLifecycle(
    "_handle",
    retained=(("_keep_alive", ()), ("_stream_owner", None), ("_resources", ())),
    locks=("_lock",),
)


class DeflateTiffPending:
    """One asynchronous batch, owning destinations through successful close."""

    def __init__(
        self, count: int, owners: Any, stream_owner: Any, resources: tuple[MemoryResource, ...]
    ) -> None:
        self._handle = ct.c_void_p()
        self._count = count
        self._keep_alive = owners
        self._stream_owner = stream_owner
        self._resources = resources
        self._receipt = None
        self._lock = threading.RLock()

    @property
    def closed(self) -> bool:
        return not self._handle

    def query(self) -> bool:
        with self._lock:
            if self.closed:
                return self._receipt is not None
            return _PENDING_LIFECYCLE.query(
                self, _library().cugeo_raster_deflate_tiff_batch_query_v1, _core._error, _core._check,
            )

    def complete(self) -> DeflateTiffReceipt:
        with self._lock:
            if self._receipt is None:
                if self.closed:
                    raise ValueError("Deflate batch is closed")
                results = (_ResultV1 * self._count)()
                for result in results:
                    result.abi_size = ct.sizeof(result)
                receipt = _ReceiptV1()
                receipt.abi_size = ct.sizeof(receipt)
                error = _core._error()
                _core._check(_library().cugeo_raster_deflate_tiff_batch_complete_v1(
                    self._handle, results, self._count, ct.byref(receipt), ct.byref(error),
                ), error)
                self._receipt = _receipt_value(results, receipt)
            _check_integrity(self._receipt)
            return self._receipt

    def close(self) -> None:
        _PENDING_LIFECYCLE.close(
            self, _library().cugeo_raster_deflate_tiff_batch_close_v1, _core._error, _core._check,
        )

    def __enter__(self) -> "DeflateTiffPending":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        _PENDING_LIFECYCLE.finalize(self, os.abort)


def _receipt_value(results: Any, receipt: Any) -> DeflateTiffReceipt:
    value = DeflateTiffReceipt(
        results=tuple(
            DeflateTiffResult(
                status=DeflateTiffStatus(result.status),
                failed_tile_count=int(result.failed_tile_count),
                first_failed_tile=(
                    None
                    if result.first_failed_tile == (1 << 64) - 1
                    else int(result.first_failed_tile)
                ),
                nvcomp_status=(
                    int(result.nvcomp_status) if result.has_nvcomp_status else None
                ),
            )
            for result in results
        ),
        **{name: (bool if name == "bank_reused" else int)(getattr(receipt, name)) for name in _RECEIPT_COUNTERS},
        device_resource=(
            _resource_info(receipt.device_resource) if receipt.device_resource_known else None
        ),
        pinned_resource=(
            _resource_info(receipt.pinned_resource) if receipt.pinned_resource_known else None
        ),
    )
    return value


def _check_integrity(value: DeflateTiffReceipt) -> None:
    if value.failed_request_count:
        first = next(
            index
            for index, result in enumerate(value.results)
            if result.status != DeflateTiffStatus.COMPLETED
        )
        raise DeflateTiffIntegrityError(
            f"{value.failed_request_count} of {value.request_count} requests failed "
            f"verification; request {first} reported "
            f"{value.results[first].status.name.lower()}",
            value,
        )
