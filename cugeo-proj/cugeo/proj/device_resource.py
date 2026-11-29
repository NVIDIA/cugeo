# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-supplied device memory for CUDA preparation and workspaces."""

from __future__ import annotations

import ctypes as ct
import itertools
import threading
from typing import Any, Callable

from ._ffi.library import _check, _current_cuda_context, _error, _lib
from ._ffi.structures import (
    _DeviceAllocate,
    _DeviceDeallocate,
    _DeviceRelease,
    _DeviceResourceOptions,
)
from .execution import _refuse_copy

# cugeo_proj_error_code values the allocate callback returns.
_SUCCESS = 0
_CUDA_ERROR = 7
_OUT_OF_MEMORY = 12

_live: dict[int, "_Callbacks"] = {}
_keys = itertools.count(1)
_pending = threading.local()


class _Callbacks:
    """What the native resource uses until its release callback runs."""

    def __init__(
        self, allocate: Callable[..., int], deallocate: Callable[..., Any], stream: Any
    ):
        self.allocate = allocate
        self.deallocate = deallocate
        self.stream = stream


def _remember(exception: BaseException) -> None:
    _pending.error = exception


def _allocate(owner: int, nbytes: int, alignment: int, stream: int, out: Any) -> int:
    try:
        pointer = int(_live[owner].allocate(nbytes, alignment, stream))
    except MemoryError as exception:
        _remember(exception)
        return _OUT_OF_MEMORY
    except BaseException as exception:  # noqa: BLE001 - must not unwind into C
        _remember(exception)
        return _CUDA_ERROR
    out[0] = pointer
    return _SUCCESS


def _deallocate(owner: int, pointer: int, nbytes: int, alignment: int, stream: int) -> None:
    try:
        _live[owner].deallocate(pointer, nbytes, alignment, stream)
    except BaseException as exception:  # noqa: BLE001 - must not unwind into C
        _remember(exception)


def _release(owner: int) -> None:
    _live.pop(owner, None)


# One set of thunks serves every resource, so no thunk is freed while native
# code may still call it.
_ALLOCATE = _DeviceAllocate(_allocate)
_DEALLOCATE = _DeviceDeallocate(_deallocate)
_RELEASE = _DeviceRelease(_release)


def _check_constructor(result: int, error: Any) -> None:
    """``_check`` for a call that may allocate from a ``DeviceResource``: an
    exception raised by its allocate callback becomes the ``__cause__``."""

    cause = getattr(_pending, "error", None)
    _pending.error = None
    if result == 0:
        return
    try:
        _check(result, error)
    except Exception as exception:
        if cause is not None:
            raise exception from cause
        raise


def _handle(resource: "DeviceResource | None") -> ct.c_void_p | None:
    if resource is None:
        return None
    if not isinstance(resource, DeviceResource):
        raise TypeError("device_resource must be a cugeo.proj.DeviceResource or None")
    return resource._live()


class DeviceResource:
    """Device memory that CUDA preparation and workspaces allocate from.

    ``allocate(nbytes, alignment, stream)`` returns the integer address of
    ``nbytes`` bytes of device memory in ``context``, aligned to
    ``alignment``, usable in order on ``stream``. It raises ``MemoryError``
    (``cupy.cuda.memory.OutOfMemoryError`` is one) when it cannot supply them:
    the preparing call then raises ``OutOfMemoryError``. Any other exception
    makes it raise ``CudaError``. The exception is the ``__cause__`` of
    either. ``deallocate(pointer, nbytes, alignment, stream)`` receives every
    address ``allocate`` returned exactly once, after all work that uses it
    has completed; it must not raise.

    ``stream`` is a CuPy stream or a ``CUstream`` value of ``context``, other
    than the legacy and per-thread default streams; the resource keeps a CuPy
    stream alive until its release. Preparation and workspace creation run
    their initialization on it and wait for it after each allocation, so the
    memory is ready for calls on any stream and they also wait for work queued
    there. ``context`` defaults to the current CUDA context.
    Callbacks run on the thread that prepares or releases, with the GIL held,
    and must not call cugeo-proj.

    Transformers prepared with the resource keep it alive. ``close()`` drops
    this object's reference; the callbacks stay reachable until the last
    transformer, workspace and shared grid that uses them is released.
    """

    __reduce_ex__ = _refuse_copy

    def __init__(
        self,
        allocate: Callable[[int, int, int], int],
        deallocate: Callable[[int, int, int, int], Any],
        *,
        stream: Any,
        context: int | None = None,
    ):
        self._handle = ct.c_void_p()
        stream_value = int(getattr(stream, "ptr", stream))
        context_value = _current_cuda_context() if context is None else int(context)
        create = _lib().cugeo_proj_device_resource_create
        key = next(_keys)
        options = _DeviceResourceOptions(
            ct.sizeof(_DeviceResourceOptions),
            0,
            key,
            _ALLOCATE,
            _DEALLOCATE,
            _RELEASE,
            context_value,
            stream_value,
        )
        error = _error()
        _live[key] = _Callbacks(allocate, deallocate, stream)
        try:
            result = create(ct.byref(options), 0, 0, None, ct.byref(self._handle), ct.byref(error))
        finally:
            if not self._handle:
                _live.pop(key, None)
        _check(result, error)
        self.stream = stream_value

    def _live(self) -> ct.c_void_p:
        if not self._handle:
            raise ValueError("DeviceResource is closed")
        return self._handle

    def close(self) -> None:
        if self._handle:
            _lib().cugeo_proj_device_resource_release(self._handle)
            self._handle = ct.c_void_p()

    def __enter__(self) -> "DeviceResource":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
