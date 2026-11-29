# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact four-scene UInt16/C3 CUDA sample-to-minimum binding."""

from __future__ import annotations

from ._affine import Affine, to_native

import ctypes as ct
import json
import math
import operator
import threading
from dataclasses import dataclass
from typing import Any, Sequence

from . import _core
from ._resampling import Resampling, admit, imagery_id
from ._ffi import cuda_driver
from ._ffi.arrays import _unmasked_cuda_interface
from ._ffi.lifecycle import HandleLifecycle
from ._layout_cuda import (
    _CudaOwnerV1,
    _python_owner,
    _raster,
)


_PREPARED_LIFECYCLE = HandleLifecycle("_handle", locks=("_lock",))
_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_handle",
    retained=(
        ("_sources", ()),
        ("_prepared", None),
        ("_stream", None),
    ),
    locks=("_lock",),
)


class _SpecV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("destination_width", ct.c_size_t),
        ("destination_height", ct.c_size_t),
        ("interpolation", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("destination_to_source", ct.c_double * 24),
        ("reserved", ct.c_uint64 * 4),
    ]


class _IoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("sources", _core._Raster * 4),
        ("source_owners", _CudaOwnerV1 * 4),
        ("destination", _core._Raster),
        ("destination_owner", _CudaOwnerV1),
        ("status", ct.c_void_p),
        ("status_bytes", ct.c_size_t),
        ("status_owner", _CudaOwnerV1),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ReceiptV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("backend", ct.c_uint32),
        ("scene_count", ct.c_uint32),
        ("kernel_launches", ct.c_uint32),
        ("device_complete", ct.c_uint32),
        ("fallback", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("source_addressed_bytes", ct.c_uint64),
        ("output_logical_bytes", ct.c_uint64),
        ("output_addressed_bytes", ct.c_uint64),
        ("status_bytes", ct.c_uint64),
        ("intermediate_bytes", ct.c_uint64),
        ("scratch_bytes", ct.c_uint64),
        ("known_peak_bytes", ct.c_uint64),
        ("foreign_device_bytes", ct.c_uint64),
        ("foreign_pinned_bytes", ct.c_uint64),
        ("host_to_device_transfer_bytes", ct.c_uint64),
        ("device_to_host_transfer_bytes", ct.c_uint64),
        ("device_to_device_transfer_bytes", ct.c_uint64),
        ("operation_allocation_count", ct.c_uint64),
        ("host_submission_time_ns", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


if ct.sizeof(ct.c_size_t) == 8:
    for descriptor, expected in ((_SpecV1, 256), (_IoV1, 800), (_ReceiptV1, 176)):
        if ct.sizeof(descriptor) != expected:
            raise ImportError(
                f"{descriptor.__name__} has size {ct.sizeof(descriptor)}, expected {expected}"
            )


_SYMBOLS = (
    "cugeo_raster_sample_minimum_prepare_cuda_v1",
    "cugeo_raster_sample_minimum_prepared_release_v1",
    "cugeo_raster_sample_minimum_prepared_close_v1",
    "cugeo_raster_sample_minimum_enqueue_v1",
    "cugeo_raster_sample_minimum_execution_query_v1",
    "cugeo_raster_sample_minimum_execution_wait_v1",
    "cugeo_raster_sample_minimum_execution_explain_v1",
    "cugeo_raster_sample_minimum_execution_close_v1",
    "cugeo_raster_sample_minimum_execution_release_v1",
)


def _library() -> Any:
    library = _core._lib()
    missing = [name for name in _SYMBOLS if not hasattr(library, name)]
    if missing:
        raise _core.UnsupportedError("native library does not expose sample-minimum")
    if getattr(library, "_cugeo_raster_sample_minimum_v1_bound", False) is True:
        return library
    error = ct.POINTER(_core._Error)
    pointer = ct.c_void_p
    library.cugeo_raster_sample_minimum_prepare_cuda_v1.argtypes = [
        ct.POINTER(_SpecV1),
        ct.c_size_t,
        ct.POINTER(pointer),
        error,
    ]
    library.cugeo_raster_sample_minimum_prepare_cuda_v1.restype = ct.c_uint32
    library.cugeo_raster_sample_minimum_prepared_release_v1.argtypes = [pointer]
    library.cugeo_raster_sample_minimum_prepared_release_v1.restype = None
    library.cugeo_raster_sample_minimum_prepared_close_v1.argtypes = [ct.POINTER(pointer), error]
    library.cugeo_raster_sample_minimum_prepared_close_v1.restype = ct.c_uint32
    library.cugeo_raster_sample_minimum_enqueue_v1.argtypes = [
        pointer,
        ct.POINTER(_IoV1),
        ct.c_size_t,
        ct.POINTER(_ReceiptV1),
        ct.POINTER(pointer),
        error,
    ]
    library.cugeo_raster_sample_minimum_enqueue_v1.restype = ct.c_uint32
    library.cugeo_raster_sample_minimum_execution_query_v1.argtypes = [
        pointer,
        ct.POINTER(ct.c_uint32),
        ct.POINTER(_ReceiptV1),
        error,
    ]
    library.cugeo_raster_sample_minimum_execution_query_v1.restype = ct.c_uint32
    library.cugeo_raster_sample_minimum_execution_wait_v1.argtypes = [
        pointer,
        ct.POINTER(_ReceiptV1),
        error,
    ]
    library.cugeo_raster_sample_minimum_execution_wait_v1.restype = ct.c_uint32
    library.cugeo_raster_sample_minimum_execution_explain_v1.argtypes = [
        pointer,
        ct.POINTER(ct.c_char),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_sample_minimum_execution_explain_v1.restype = ct.c_uint32
    library.cugeo_raster_sample_minimum_execution_close_v1.argtypes = [ct.POINTER(pointer), error]
    library.cugeo_raster_sample_minimum_execution_close_v1.restype = ct.c_uint32
    library.cugeo_raster_sample_minimum_execution_release_v1.argtypes = [pointer]
    library.cugeo_raster_sample_minimum_execution_release_v1.restype = None
    library._cugeo_raster_sample_minimum_v1_bound = True
    return library


def _check(code: int, error: _core._Error) -> None:
    _core._check(code, error)


def _receipt_record() -> _ReceiptV1:
    value = _ReceiptV1()
    value.abi_size = ct.sizeof(_ReceiptV1)
    return value


@dataclass(frozen=True, slots=True)
class SampleMinimumReceipt:
    backend: str
    scene_count: int
    kernel_launches: int
    device_complete: bool
    fallback: bool
    source_addressed_bytes: int
    output_logical_bytes: int
    output_addressed_bytes: int
    status_bytes: int
    intermediate_bytes: int
    scratch_bytes: int
    known_peak_bytes: int
    foreign_device_bytes: int
    foreign_pinned_bytes: int
    host_to_device_transfer_bytes: int
    device_to_host_transfer_bytes: int
    device_to_device_transfer_bytes: int
    operation_allocation_count: int
    host_submission_time_ns: int


def _receipt(value: _ReceiptV1) -> SampleMinimumReceipt:
    return SampleMinimumReceipt(
        "cuda-u16-c3-four-scene-sample-minimum",
        int(value.scene_count),
        int(value.kernel_launches),
        bool(value.device_complete),
        bool(value.fallback),
        int(value.source_addressed_bytes),
        int(value.output_logical_bytes),
        int(value.output_addressed_bytes),
        int(value.status_bytes),
        int(value.intermediate_bytes),
        int(value.scratch_bytes),
        int(value.known_peak_bytes),
        int(value.foreign_device_bytes),
        int(value.foreign_pinned_bytes),
        int(value.host_to_device_transfer_bytes),
        int(value.device_to_host_transfer_bytes),
        int(value.device_to_device_transfer_bytes),
        int(value.operation_allocation_count),
        int(value.host_submission_time_ns),
    )




def _status(array: Any, pixels: int, stream: int) -> tuple[int, int, dict[str, Any]]:
    import numpy as np

    try:
        interface = _unmasked_cuda_interface(array, "status")
        pointer, read_only = interface["data"]
        shape = tuple(operator.index(value) for value in interface["shape"])
        dtype = np.dtype(interface["typestr"])
    except (KeyError, TypeError, ValueError) as error:
        raise TypeError("status must expose a valid CUDA Array Interface") from error
    if not pointer or read_only or dtype != np.dtype("uint8") or len(shape) != 1:
        raise ValueError("status must be a writable one-dimensional CUDA uint8 array")
    strides = interface.get("strides")
    if strides not in (None, (1,)) or shape[0] < pixels:
        raise ValueError(f"status must contain at least {pixels} contiguous bytes")
    _core._require_cuda_array_ready(interface, stream, "status")
    return int(pointer), int(shape[0]), interface


class SampleMinimumSpec:
    def __init__(
        self,
        width: int,
        height: int,
        transforms: Sequence[Affine],
        *,
        resampling: Resampling = Resampling.nearest,
    ) -> None:
        resampling = admit(resampling, "sample-minimum")
        self.width = operator.index(width)
        self.height = operator.index(height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("sample-minimum dimensions must be positive")
        transforms = tuple(transforms)
        if len(transforms) != 4:
            raise ValueError("sample-minimum requires exactly four transforms")
        coefficients = tuple(to_native(transform) for transform in transforms)
        if any(not math.isfinite(value) for transform in coefficients for value in transform):
            raise ValueError("sample-minimum transforms must contain only finite coefficients")
        self.transforms = transforms
        self.resampling = resampling

    def prepare_cuda(self, context: int | None = None) -> "SampleMinimumPrepared":
        native = _SpecV1()
        native.abi_size = ct.sizeof(_SpecV1)
        native.destination_width = self.width
        native.destination_height = self.height
        native.interpolation = imagery_id(self.resampling)
        flattened = tuple(value for transform in self.transforms for value in to_native(transform))
        native.destination_to_source[:] = flattened
        context = cuda_driver.current_context(cuda_driver.driver) if context is None else operator.index(context)
        owner = SampleMinimumPrepared(ct.c_void_p(), self, context)
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            _check(
                library.cugeo_raster_sample_minimum_prepare_cuda_v1(
                    ct.byref(native), context, ct.byref(owner._handle), ct.byref(error)
                ),
                error,
            )
            return owner
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_sample_minimum_prepared_close_v1,
                owner._handle,
                cleanup_error,
            )
            raise


class SampleMinimumPrepared:
    def __init__(self, handle: ct.c_void_p, spec: SampleMinimumSpec, context: int) -> None:
        self._handle = handle
        self.spec = spec
        self.context = context
        self._lock = threading.RLock()

    def enqueue(
        self,
        sources: Sequence[Any],
        destination: Any,
        status: Any,
        *,
        stream: int | Any = None,
    ) -> "SampleMinimumExecution":
        stream_value, stream_owner = _core._cuda_stream(stream)
        if len(sources) != 4:
            raise ValueError("sample-minimum requires exactly four sources")
        source_views = tuple(
            _raster(source, f"source[{index}]", writable=False)
            for index, source in enumerate(sources)
        )
        destination_view = _raster(destination, "destination", writable=True)
        for index, source in enumerate(source_views):
            _core._require_cuda_array_ready(
                source.interface, stream_value, f"source[{index}]"
            )
            if str(source.dtype) != "uint16" or source.logical_shape[0] != 3:
                raise _core.UnsupportedError("sample-minimum sources must be UInt16 C3 BIP")
        _core._require_cuda_array_ready(
            destination_view.interface, stream_value, "destination"
        )
        if (
            str(destination_view.dtype) != "uint16"
            or destination_view.logical_shape != (3, self.spec.height, self.spec.width)
        ):
            raise _core.UnsupportedError(
                "sample-minimum destination must match the planned UInt16 C3 BIP shape"
            )
        status_pointer, status_bytes, _ = _status(
            status, self.spec.width * self.spec.height, stream_value
        )
        native = _IoV1()
        native.abi_size = ct.sizeof(_IoV1)
        for index, source in enumerate(source_views):
            native.sources[index] = source.descriptor
            native.source_owners[index] = _python_owner(source.owner)
        native.destination = destination_view.descriptor
        native.destination_owner = _python_owner(destination)
        native.status = status_pointer
        native.status_bytes = status_bytes
        native.status_owner = _python_owner(status)
        receipt = _receipt_record()
        execution_owner = SampleMinimumExecution(
            ct.c_void_p(),
            self,
            tuple(sources),
            destination,
            status,
            stream_owner,
        )
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        with self._lock:
            if not self._handle:
                raise _core.CugeoRasterError("sample-minimum prepared owner is closed")
            try:
                _check(
                    library.cugeo_raster_sample_minimum_enqueue_v1(
                        self._handle,
                        ct.byref(native),
                        stream_value,
                        ct.byref(receipt),
                        ct.byref(execution_owner._handle),
                        ct.byref(error),
                    ),
                    error,
                )
                execution_owner.receipt = _receipt(receipt)
                return execution_owner
            except BaseException:
                _core._close_raw_handle_or_abort(
                    library.cugeo_raster_sample_minimum_execution_close_v1,
                    execution_owner._handle,
                    cleanup_error,
                )
                raise

    def close(self) -> None:
        _PREPARED_LIFECYCLE.close(
            self,
            _library().cugeo_raster_sample_minimum_prepared_close_v1,
            _core._error,
            _check,
        )

    def __enter__(self) -> "SampleMinimumPrepared":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            _library().cugeo_raster_sample_minimum_prepared_release_v1(handle)
            self._handle = ct.c_void_p()


class SampleMinimumExecution:
    def __init__(
        self,
        handle: ct.c_void_p,
        prepared: SampleMinimumPrepared,
        sources: tuple[Any, ...],
        destination: Any,
        status: Any,
        stream: Any,
    ) -> None:
        self._handle = handle
        self._prepared = prepared
        self._sources = sources
        self.destination = destination
        self.status = status
        self._stream = stream
        self.receipt: SampleMinimumReceipt | None = None
        self._lock = threading.RLock()

    def query(self) -> bool:
        with self._lock:
            receipt = _receipt_record()
            complete = ct.c_uint32()
            error = _core._error()
            _check(
                _library().cugeo_raster_sample_minimum_execution_query_v1(
                    self._handle, ct.byref(complete), ct.byref(receipt), ct.byref(error)
                ),
                error,
            )
            self.receipt = _receipt(receipt)
            return bool(complete.value)

    def wait(self) -> SampleMinimumReceipt:
        with self._lock:
            receipt = _receipt_record()
            error = _core._error()
            _check(
                _library().cugeo_raster_sample_minimum_execution_wait_v1(
                    self._handle, ct.byref(receipt), ct.byref(error)
                ),
                error,
            )
            value = _receipt(receipt)
            self.receipt = value
            return value

    def explain(self) -> dict[str, Any]:
        with self._lock:
            required = ct.c_size_t()
            error = _core._error()
            _check(
                _library().cugeo_raster_sample_minimum_execution_explain_v1(
                    self._handle, None, 0, ct.byref(required), ct.byref(error)
                ),
                error,
            )
            buffer = ct.create_string_buffer(required.value)
            _check(
                _library().cugeo_raster_sample_minimum_execution_explain_v1(
                    self._handle,
                    buffer,
                    len(buffer),
                    ct.byref(required),
                    ct.byref(error),
                ),
                error,
            )
            return json.loads(buffer.value)

    def close(self) -> None:
        _EXECUTION_LIFECYCLE.close(
            self,
            _library().cugeo_raster_sample_minimum_execution_close_v1,
            _core._error,
            _check,
        )

    def __enter__(self) -> "SampleMinimumExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            _library().cugeo_raster_sample_minimum_execution_release_v1(handle)
            self._handle = ct.c_void_p()


__all__ = [
    "SampleMinimumExecution",
    "SampleMinimumPrepared",
    "SampleMinimumReceipt",
    "SampleMinimumSpec",
]
