# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution of a two-dimensional pair through a registered projection plan."""

from __future__ import annotations

import ctypes as ct
from typing import Any

from ._ffi.buffers import (
    _bitmap,
    _device_bitmap,
    _device_output_bitmap,
    _device_buffer,
    _device_status,
    _host_buffer,
    _optional_status,
    _status,
)
from ._ffi.library import _check, _current_cuda_context, _error, _lib, _string_call
from ._ffi.structures import _Bitmap, _Io
from .device_resource import DeviceResource, _check_constructor, _handle
from .execution import (
    CudaExecution, _NativeHandles, _borrow_native_handles, _protect_native_handles, _submit_native_handles,
)


class _ProjectionBackend:
    def __init__(self, resolution: Any, device_resource: DeviceResource | None):
        self._plan = ct.c_void_p()
        error = _error()
        _check(
            _lib().cugeo_proj_plan_create_resolution(
                resolution._live(), 0, 0, None,  ct.byref(self._plan), ct.byref(error)
            ),
            error,
        )
        self._prepared = ct.c_void_p()
        self._workspace = ct.c_void_p()
        self._workspace_capacity = 0
        self._native_handles = _NativeHandles()
        if device_resource is not None:
            try:
                self._prepare_cuda(device_resource)
            except BaseException:
                self.close()
                raise

    @_borrow_native_handles
    def explain(self) -> dict[str, Any]:
        return _string_call(_lib().cugeo_proj_plan_explain, self._plan)

    @_borrow_native_handles(prepare=True)
    def prepared_explain(self) -> dict[str, Any]:
        return _string_call(_lib().cugeo_proj_prepared_explain, self._prepared)

    @_borrow_native_handles
    def transform_host(
        self, values: tuple[Any, ...], valid: Any | None, collect_failures: bool
    ) -> tuple[Any, ...]:
        import numpy as np

        x, y = values
        out_x = np.empty(x.size, dtype=np.float64)
        out_y = np.empty(x.size, dtype=np.float64)
        status = np.empty(x.size, dtype=np.uint8)
        failures = np.empty(x.size, dtype=np.uint8) if collect_failures else None
        input_bitmap = output_bitmap = None
        input_ptr = output_ptr = ct.POINTER(_Bitmap)()
        if valid is not None:
            packed = np.packbits(valid, bitorder="little")
            out_packed = np.zeros_like(packed)
            input_bitmap = _bitmap(packed, x.size)
            output_bitmap = _bitmap(out_packed, x.size)
            input_ptr = ct.pointer(input_bitmap)
            output_ptr = ct.pointer(output_bitmap)
        failure_buffer = None if failures is None else _status(failures)
        io = _Io(
            ct.sizeof(_Io),
            0,
            _host_buffer(x),
            _host_buffer(y),
            _host_buffer(out_x),
            _host_buffer(out_y),
            input_ptr,
            output_ptr,
            _status(status),
            _optional_status(failure_buffer),
        )
        error = _error()
        _check(
            _lib().cugeo_proj_transform_host(self._plan, ct.byref(io), 0, 0, None,  ct.byref(error)),
            error,
        )
        return out_x, out_y, status, failures

    def _prepare_cuda(self, device_resource: DeviceResource | None = None) -> None:
        if self._prepared:
            return
        error = _error()
        _check_constructor(
            _lib().cugeo_proj_prepare_cuda(
                self._plan,
                _current_cuda_context(),
                _handle(device_resource), 0, 0, None,
                ct.byref(self._prepared),
                ct.byref(error),
            ),
            error,
        )

    def _ensure_workspace(self, maximum_rows: int) -> None:
        self._prepare_cuda()
        if self._workspace and self._workspace_capacity >= maximum_rows:
            return
        if self._native_handles.executions:
            raise RuntimeError(
                "cannot grow CUDA workspace while an execution is outstanding"
            )
        if self._workspace:
            _lib().cugeo_proj_workspace_release(self._workspace)
            self._workspace = ct.c_void_p()
        error = _error()
        _check_constructor(
            _lib().cugeo_proj_workspace_create_for_count(
                self._prepared, maximum_rows, 0, 0, None,  ct.byref(self._workspace), ct.byref(error)
            ),
            error,
        )
        self._workspace_capacity = maximum_rows

    @_submit_native_handles
    def enqueue(
        self,
        values: tuple[Any, ...],
        valid: Any | None,
        stream: Any,
        owners: list[Any],
        collect_failures: bool,
    ) -> CudaExecution:
        import cupy as cp

        x, y = values
        self._ensure_workspace(int(x.size))
        with stream:
            out_x = cp.empty(x.size, dtype=cp.float64)
            out_y = cp.empty(y.size, dtype=cp.float64)
            status = cp.empty(x.size, dtype=cp.uint8)
            failures = cp.empty(x.size, dtype=cp.uint8) if collect_failures else None
        owners.extend([out_x, out_y, status, failures])
        input_ptr = output_ptr = ct.POINTER(_Bitmap)()
        input_bitmap = output_bitmap = None
        if valid is not None:
            with stream:
                packed = cp.packbits(valid, bitorder="little")
                out_packed = _device_output_bitmap(packed)
            owners.extend([packed, out_packed])
            input_bitmap = _device_bitmap(packed, x.size)
            output_bitmap = _device_bitmap(out_packed, x.size)
            input_ptr = ct.pointer(input_bitmap)
            output_ptr = ct.pointer(output_bitmap)
        failure_buffer = None if failures is None else _device_status(failures)
        io = _Io(
            ct.sizeof(_Io),
            0,
            _device_buffer(x),
            _device_buffer(y),
            _device_buffer(out_x),
            _device_buffer(out_y),
            input_ptr,
            output_ptr,
            _device_status(status),
            _optional_status(failure_buffer),
        )
        execution = ct.c_void_p()
        error = _error()
        result = _lib().cugeo_proj_enqueue(
            self._prepared,
            self._workspace,
            ct.byref(io),
            int(stream.ptr),
            ct.byref(execution),
            ct.byref(error),
        )
        if result != 0:
            if execution:
                _lib().cugeo_proj_execution_release(execution)
            _check(result, error)
        owners.extend([io, input_bitmap, output_bitmap, failure_buffer])
        return CudaExecution(
            execution, owners, (out_x, out_y, status), self, failures=failures
        )

    @_protect_native_handles
    def close(self) -> None:
        if self._native_handles.executions:
            raise RuntimeError(
                "cannot close Transformer while CUDA execution is outstanding"
            )
        if self._workspace:
            _lib().cugeo_proj_workspace_release(self._workspace)
            self._workspace = ct.c_void_p()
            self._workspace_capacity = 0
        if self._prepared:
            _lib().cugeo_proj_prepared_release(self._prepared)
            self._prepared = ct.c_void_p()
        if self._plan:
            _lib().cugeo_proj_plan_release(self._plan)
            self._plan = ct.c_void_p()
