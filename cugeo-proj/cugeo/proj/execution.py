# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from functools import wraps
from threading import Lock
from typing import Any

from ._ffi.library import _check, _error, _lib

_ABANDONED_EXECUTIONS: list[Any] = []


def _refuse_copy(self: Any, _protocol: int) -> Any:
    """``__reduce_ex__`` of an object that owns native handles.

    ``copy.copy``, ``copy.deepcopy`` and pickling raise ``TypeError``: a
    duplicate would release the same handles, or outlive the owner that does.
    """

    raise TypeError(
        f"{type(self).__name__} owns native handles and cannot be copied or pickled"
    )


class _NativeHandles:
    def __init__(self) -> None:
        self._lock = Lock()
        self._users = 0
        self._exclusive = False
        self._executions = 0
        self.submission = Lock()

    @contextmanager
    def access(self, *, exclusive=False):
        with self._lock:
            if self._exclusive:
                raise RuntimeError("native handles are busy")
            if exclusive and self._users:
                raise RuntimeError("native handles are busy")
            if exclusive:
                self._exclusive = True
            else:
                self._users += 1
        try:
            yield
        finally:
            with self._lock:
                if exclusive:
                    self._exclusive = False
                else:
                    self._users -= 1

    @property
    def executions(self) -> int:
        with self._lock:
            return self._executions

    def retain_execution(self) -> None:
        with self._lock:
            self._executions += 1

    def release_execution(self) -> None:
        with self._lock:
            self._executions -= 1


def _protect_native_handles(method: Any) -> Any:
    @wraps(method)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._native_handles.access(exclusive=True):
            return method(self, *args, **kwargs)

    return guarded


def _borrow_native_handles(method: Any = None, *, prepare: bool = False) -> Any:
    if method is None:
        return lambda function: _borrow_native_handles(function, prepare=prepare)

    @wraps(method)
    def borrowed(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._native_handles.access():
            if prepare:
                with self._native_handles.submission:
                    self._prepare_cuda()
            return method(self, *args, **kwargs)

    return borrowed


def _submit_native_handles(method: Any) -> Any:
    @_borrow_native_handles
    @wraps(method)
    def submitted(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._native_handles.submission:
            return method(self, *args, **kwargs)

    return submitted


class _ExecutionLifecycle:
    """Retain borrowed owners and centralize completion-handle ownership."""

    __reduce_ex__ = _refuse_copy

    def __init__(
        self,
        handle: Any,
        owners: Iterable[Any],
        result: tuple[Any, ...],
        *,
        query: Callable[[Any], bool],
        wait: Callable[[Any], None],
        release: Callable[[Any], None],
        transformer: Any | None = None,
        closed_is_complete: bool = True,
        wait_before_release: bool = False,
    ) -> None:
        self._native_handles = _NativeHandles()
        self._handle = handle
        self._owners = tuple(owners)
        self.result = result
        self._query_handle = query
        self._wait_handle = wait
        self._release_handle = release
        self._transformer = transformer
        self._closed_is_complete = closed_is_complete
        self._wait_before_release = wait_before_release
        if transformer is not None:
            transformer._native_handles.retain_execution()

    @_borrow_native_handles
    def query(self) -> bool:
        if not self._handle and self._closed_is_complete:
            return True
        return self._query_handle(self._handle)

    @_borrow_native_handles
    def wait(self) -> tuple[Any, ...]:
        if self._handle:
            self._wait_handle(self._handle)
        return self.result

    @_protect_native_handles
    def close(self) -> None:
        if not self._handle:
            return
        handle = self._handle
        try:
            if self._wait_before_release:
                self._wait_handle(handle)
        except BaseException:
            self._release_handle(handle)
            self._finish_close()
            raise
        self._release_handle(handle)
        self._finish_close()

    def _finish_close(self) -> None:
        self._handle = None
        self._owners = ()
        if self._transformer is not None:
            self._transformer._native_handles.release_execution()
            self._transformer = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            # Completion was not established. Retain every owner and native
            # handle instead of letting finalization release borrowed storage.
            _ABANDONED_EXECUTIONS.append(self)


def _native_query(symbol: str, handle: Any) -> bool:
    complete = ct.c_int()
    error = _error()
    _check(
        getattr(_lib(), symbol)(handle, ct.byref(complete), ct.byref(error)),
        error,
    )
    return bool(complete.value)


def _native_wait(symbol: str, handle: Any) -> None:
    error = _error()
    _check(getattr(_lib(), symbol)(handle, ct.byref(error)), error)


def _native_release(symbol: str, handle: Any) -> None:
    error = _error()
    _check(getattr(_lib(), symbol)(handle, ct.byref(error)), error)


class CudaExecution(_ExecutionLifecycle):
    """Completion handle for one ``Transformer`` enqueue.

    ``wait()`` returns the output coordinates followed by the row statuses.
    """

    def __init__(
        self,
        handle: ct.c_void_p,
        owners: Iterable[Any],
        result: tuple[Any, ...],
        transformer: Any,
        *,
        failures: Any | None,
        route: bool = False,
    ) -> None:
        prefix = "cugeo_proj_route_execution" if route else "cugeo_proj_execution"
        super().__init__(
            handle,
            owners,
            result,
            query=lambda value: _native_query(f"{prefix}_query", value),
            wait=lambda value: _native_wait(f"{prefix}_wait", value),
            release=getattr(_lib(), f"{prefix}_release"),
            transformer=transformer,
            closed_is_complete=route,
            wait_before_release=route,
        )
        self._failures = failures

    def failures(self) -> Any:
        """Wait, then return one ``RowFailure`` value per row.

        Raises ``ValueError`` unless the execution was enqueued with
        ``return_failures=True``.
        """

        if self._failures is None:
            raise ValueError("enqueue with return_failures=True to collect row failures")
        self.wait()
        return self._failures


class GeocentricCudaExecution(_ExecutionLifecycle):
    """Completion handle for one typed WGS 84 geocentric operation."""

    def __init__(
        self,
        handle: ct.c_void_p,
        owners: Iterable[Any],
        result: tuple[Any, ...],
        transformer: Any,
    ) -> None:
        super().__init__(
            handle,
            owners,
            result,
            query=lambda value: _native_query(
                "cugeo_proj_geocentric_execution_query_v1", value
            ),
            wait=lambda value: _native_wait(
                "cugeo_proj_geocentric_execution_wait_v1", value
            ),
            release=_lib().cugeo_proj_geocentric_execution_release_v1,
            transformer=transformer,
            wait_before_release=True,
        )


class FrameCudaExecution(_ExecutionLifecycle):
    """Completion handle for a typed cross-datum frame graph."""

    def __init__(
        self,
        handle: ct.c_void_p,
        owners: Iterable[Any],
        result: tuple[Any, ...],
        transformer: Any,
    ) -> None:
        super().__init__(
            handle,
            owners,
            result,
            query=lambda value: _native_query("cugeo_proj_frame_execution_query", value),
            wait=lambda value: _native_wait("cugeo_proj_frame_execution_wait", value),
            release=_lib().cugeo_proj_frame_execution_release,
            transformer=transformer,
            wait_before_release=True,
        )


class HelmertCudaExecution(_ExecutionLifecycle):
    """Retains Helmert owners through the shared opaque execution lifecycle."""

    def __init__(
        self,
        handle: ct.c_void_p,
        owners: Iterable[Any],
        result: tuple[Any, ...],
        prepared: ct.c_void_p,
        workspace: ct.c_void_p,
    ) -> None:
        def release(value: Any) -> None:
            library = _lib()
            _native_release("cugeo_proj_helmert_execution_release_v1", value)
            _native_release("cugeo_proj_helmert_workspace_release_v1", workspace)
            library.cugeo_proj_helmert_prepared_release_v1(prepared)

        super().__init__(
            handle,
            owners,
            result,
            query=lambda value: _native_query(
                "cugeo_proj_helmert_execution_query_v1", value
            ),
            wait=lambda value: _native_wait(
                "cugeo_proj_helmert_execution_wait_v1", value
            ),
            release=release,
        )
