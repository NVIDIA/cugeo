# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA driver and runtime calls the Python package makes outside the C ABI.

Each call takes ``library``, a callable that returns the ``ctypes`` library
resolving its symbols: :func:`driver` for driver-only calls, or an accessor of
the loaded cugeo-raster library, whose CUDA build links the driver and runtime
and passes :func:`runtime_library`. A nonzero CUDA status raises
``CugeoRasterError`` naming the call.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes as ct
from typing import Any

from .errors import CugeoRasterError, UnsupportedError
from .library import _abort_process

_RUNTIME_SYMBOLS = (
    "cuCtxGetCurrent",
    "cuCtxSetCurrent",
    "cudaStreamCreateWithFlags",
    "cudaStreamDestroy",
    "cudaStreamSynchronize",
)


def driver(*, unavailable_error: bool = False) -> ct.CDLL:
    """Return ``libcuda.so.1``.

    A load failure raises the loader's ``OSError``, or, with
    ``unavailable_error``, ``CugeoRasterError("CUDA unavailable: libcuda.so.1
    could not be loaded")`` chained to it.
    """
    try:
        return ct.CDLL("libcuda.so.1")
    except OSError as error:
        if not unavailable_error:
            raise
        raise CugeoRasterError(
            "CUDA unavailable: libcuda.so.1 could not be loaded"
        ) from error


def check_status(status: int, operation: str) -> None:
    if status != 0:
        raise CugeoRasterError(f"{operation} failed with CUDA status {status}")


def runtime_library(library: Any) -> Any:
    """Return ``library``; ``UnsupportedError`` unless it resolves every context and stream call."""
    if any(not hasattr(library, name) for name in _RUNTIME_SYMBOLS):
        raise UnsupportedError(
            "this cugeo-raster native library was built without CUDA device reads"
        )
    return library


def current_context(
    library: Callable[[], Any],
    missing: str = "CUDA unavailable: no CUDA context is current",
    *,
    report_status: bool = False,
) -> int:
    """Return the CUDA context current on the calling thread.

    Raises ``CugeoRasterError(missing)`` when no context is current. A failed
    ``cuCtxGetCurrent`` raises the same error, or, with ``report_status``,
    ``"cuCtxGetCurrent failed with CUDA status <status>"``.
    """
    resolved = library()
    resolved.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
    resolved.cuCtxGetCurrent.restype = ct.c_int
    current = ct.c_void_p()
    status = resolved.cuCtxGetCurrent(ct.byref(current))
    if report_status:
        check_status(status, "cuCtxGetCurrent")
    if status != 0 or not current.value:
        raise CugeoRasterError(missing)
    return int(current.value)


class CudaContext:
    """Make ``context`` current on the calling thread until exit restores the previous one.

    A failed restore aborts the process: the thread's CUDA state is unknown.
    """

    def __init__(self, context: int, library: Callable[[], Any]) -> None:
        self.context = context
        self.previous = ct.c_void_p()
        self._library = library

    def __enter__(self) -> "CudaContext":
        resolved = self._library()
        resolved.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        resolved.cuCtxGetCurrent.restype = ct.c_int
        resolved.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        resolved.cuCtxSetCurrent.restype = ct.c_int
        check_status(
            resolved.cuCtxGetCurrent(ct.byref(self.previous)), "cuCtxGetCurrent"
        )
        check_status(
            resolved.cuCtxSetCurrent(ct.c_void_p(self.context)), "cuCtxSetCurrent"
        )
        return self

    def __exit__(self, *_: Any) -> None:
        status = self._library().cuCtxSetCurrent(self.previous)
        if status != 0:
            _abort_process()


class ManagedCudaStream:
    """Non-blocking stream on ``context``, owned until :meth:`close`.

    ``ptr`` is the ``cudaStream_t`` value, 0 once closed. A finalizer whose
    close fails aborts the process.
    """

    def __init__(self, context: int, library: Callable[[], Any]) -> None:
        self.context = context
        self.ptr = 0
        self._library = library
        resolved = library()
        resolved.cudaStreamCreateWithFlags.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_uint,
        ]
        resolved.cudaStreamCreateWithFlags.restype = ct.c_int
        pointer = ct.c_void_p()
        with CudaContext(context, library):
            check_status(
                resolved.cudaStreamCreateWithFlags(ct.byref(pointer), 1),
                "cudaStreamCreateWithFlags",
            )
        if not pointer.value:
            raise CugeoRasterError("CUDA returned a null managed stream")
        self.ptr = int(pointer.value)

    def close(self) -> None:
        if not self.ptr:
            return
        resolved = self._library()
        resolved.cudaStreamDestroy.argtypes = [ct.c_void_p]
        resolved.cudaStreamDestroy.restype = ct.c_int
        pointer = self.ptr
        with CudaContext(self.context, self._library):
            check_status(
                resolved.cudaStreamDestroy(ct.c_void_p(pointer)),
                "cudaStreamDestroy",
            )
        self.ptr = 0

    def __del__(self, _abort: Any = _abort_process) -> None:
        if not self.ptr:
            return
        try:
            self.close()
        except BaseException:
            _abort()


def synchronize_stream(
    context: int, stream: int | None, library: Callable[[], Any]
) -> None:
    """Wait on ``context`` for ``stream``; ``None`` returns at once."""
    if stream is None:
        return
    resolved = library()
    resolved.cudaStreamSynchronize.argtypes = [ct.c_void_p]
    resolved.cudaStreamSynchronize.restype = ct.c_int
    with CudaContext(context, library):
        check_status(
            resolved.cudaStreamSynchronize(ct.c_void_p(stream)),
            "cudaStreamSynchronize",
        )


def zero_bytes(context: int, pointer: int, count: int, stream: int,
               library: Callable[[], Any]) -> None:
    """Queue zero bytes on the captured context/stream; the owner retains storage."""
    resolved = library()
    resolved.cudaMemsetAsync.argtypes = [ct.c_void_p,ct.c_int,ct.c_size_t,ct.c_void_p]
    resolved.cudaMemsetAsync.restype = ct.c_int
    with CudaContext(context,library):
        check_status(resolved.cudaMemsetAsync(ct.c_void_p(pointer),0,count,ct.c_void_p(stream)),
                     "cudaMemsetAsync")


class RecordedCudaEvent:
    """Producer fence recorded on the calling thread; owns its CUDA event."""

    def __init__(self, context: int, stream: int, library: Callable[[], Any]) -> None:
        self.context = context
        self._library = library
        self.ptr = ct.c_void_p()
        resolved = library()
        resolved.cudaEventCreateWithFlags.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint]
        resolved.cudaEventCreateWithFlags.restype = ct.c_int
        resolved.cudaEventRecord.argtypes = [ct.c_void_p, ct.c_void_p]
        resolved.cudaEventRecord.restype = ct.c_int
        with CudaContext(context, library):
            check_status(resolved.cudaEventCreateWithFlags(ct.byref(self.ptr), 2),
                         "cudaEventCreateWithFlags")
            try:
                check_status(resolved.cudaEventRecord(self.ptr, ct.c_void_p(stream)),
                             "cudaEventRecord")
            except BaseException:
                self.close()
                raise

    def wait(self) -> None:
        resolved = self._library()
        resolved.cudaEventSynchronize.argtypes = [ct.c_void_p]
        resolved.cudaEventSynchronize.restype = ct.c_int
        with CudaContext(self.context, self._library):
            check_status(resolved.cudaEventSynchronize(self.ptr), "cudaEventSynchronize")

    def close(self) -> None:
        if not self.ptr:
            return
        resolved = self._library()
        resolved.cudaEventDestroy.argtypes = [ct.c_void_p]
        resolved.cudaEventDestroy.restype = ct.c_int
        with CudaContext(self.context, self._library):
            check_status(resolved.cudaEventDestroy(self.ptr), "cudaEventDestroy")
        self.ptr = ct.c_void_p()

    def __del__(self, _abort: Any = _abort_process) -> None:
        if not getattr(self, "ptr", None):
            return
        try:
            self.close()
        except BaseException:
            _abort()


def require_uncaptured(stream: int, library: Callable[[], Any]) -> None:
    """Refuse ordinary calls during graph capture before allocation/submission."""
    resolved = library()
    resolved.cudaStreamIsCapturing.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int)]
    resolved.cudaStreamIsCapturing.restype = ct.c_int
    state = ct.c_int()
    check_status(resolved.cudaStreamIsCapturing(ct.c_void_p(stream), ct.byref(state)), "cudaStreamIsCapturing")
    if state.value:
        failure = UnsupportedError("missing capability: operation cannot retain graph replay resources")
        failure.code = 2
        raise failure


def handoff(interfaces: Any, stream: int) -> tuple[Any, ...]:
    """Order declared producer work before stream with retained CUDA events."""
    from .arrays import _cuda_array_producer_stream
    from .facade import library

    producers = {
        _cuda_array_producer_stream(interface, name) for interface, name in interfaces
    }
    producers -= {None, 1 if stream == 0 else stream}
    if not producers:
        return ()
    context = current_context(driver)
    events = []
    resolved = library()
    resolved.cudaStreamWaitEvent.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint]
    resolved.cudaStreamWaitEvent.restype = ct.c_int
    try:
        for producer in producers:
            fence = RecordedCudaEvent(context, producer, library)
            events.append(fence)
            check_status(
                resolved.cudaStreamWaitEvent(ct.c_void_p(stream), fence.ptr, 0),
                "cudaStreamWaitEvent",
            )
        return tuple(events)
    except BaseException:
        synchronize_stream(context, stream, library)
        for fence in events:
            fence.close()
        raise
