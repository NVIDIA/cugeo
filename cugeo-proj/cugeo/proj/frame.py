# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
from typing import Any

from ._ffi.buffers import (
    _device_bitmap,
    _device_buffer,
    _device_output_bitmap,
    _device_status,
)
from ._ffi.library import (
    _check,
    _current_cuda_context,
    _error,
    _lib,
    _string_call,
)
from ._ffi.structures import _Bitmap, _FramePlanOptions, _Io3d, UnsupportedError
from .device_resource import DeviceResource, _check_constructor, _handle
from ._streams import _device_stream
from .execution import (
    FrameCudaExecution, _NativeHandles, _borrow_native_handles, _protect_native_handles, _refuse_copy,
    _submit_native_handles,
)

class FrameTransformer:
    """A typed immutable native cross-datum coordinate-operation graph."""

    __reduce_ex__ = _refuse_copy

    def __init__(
        self,
        source: str | int,
        target: str | int,
        *,
        device_resource: DeviceResource | None = None,
    ):
        """``device_resource`` makes preparation and workspaces allocate from
        it; the transformer then prepares at construction, in the resource's
        context, which must be current."""

        source = f"EPSG:{source}" if isinstance(source, int) else source.upper()
        target = f"EPSG:{target}" if isinstance(target, int) else target.upper()
        if (source, target) == ("EPSG:2932", "EPSG:32639"):
            direction = 0
        elif (source, target) == ("EPSG:32639", "EPSG:2932"):
            direction = 1
        else:
            raise UnsupportedError(
                "the registered frame graph is EPSG:2932 <-> EPSG:32639"
            )
        options = _FramePlanOptions(
            ct.sizeof(_FramePlanOptions), 1, direction, 3, 1, 0, 0, 0
        )
        self._plan = ct.c_void_p()
        self._prepared = ct.c_void_p()
        self._workspace = ct.c_void_p()
        self._capacity = 0
        self._native_handles = _NativeHandles()
        error = _error()
        _check(
            _lib().cugeo_proj_frame_plan_create(
                ct.byref(options), ct.byref(self._plan), ct.byref(error)
            ),
            error,
        )
        self._selection = _string_call(
            _lib().cugeo_proj_frame_selection_explain, ct.byref(options)
        )
        self.direction = "forward" if direction == 0 else "inverse"
        if device_resource is not None:
            try:
                self._prepare_cuda(device_resource)
            except BaseException:
                self.close()
                raise

    @classmethod
    def from_crs(
        cls,
        source: str | int,
        target: str | int,
        *,
        device_resource: DeviceResource | None = None,
    ) -> "FrameTransformer":
        return cls(source, target, device_resource=device_resource)

    def _prepare_cuda(self, device_resource: DeviceResource | None = None) -> None:
        if self._prepared:
            return
        error = _error()
        _check_constructor(
            _lib().cugeo_proj_frame_prepare_cuda(
                self._plan,
                _current_cuda_context(),
                _handle(device_resource),
                ct.byref(self._prepared),
                ct.byref(error),
            ),
            error,
        )

    @_borrow_native_handles
    def explain(self) -> dict[str, Any]:
        result = _string_call(_lib().cugeo_proj_frame_plan_explain, self._plan)
        result["proj_selection"] = self._selection
        return result

    def _prepare(self, count: int) -> None:
        if self._native_handles.executions:
            raise RuntimeError(
                "frame workspace remains busy until its execution is closed"
            )
        self._prepare_cuda()
        if self._workspace and self._capacity >= count:
            return
        if self._workspace:
            _lib().cugeo_proj_frame_workspace_release(self._workspace)
            self._workspace = ct.c_void_p()
        error = _error()
        _check_constructor(
            _lib().cugeo_proj_frame_workspace_create_for_count(
                self._prepared, count, ct.byref(self._workspace), ct.byref(error)
            ),
            error,
        )
        self._capacity = count

    @_device_stream
    @_submit_native_handles
    def transform_device(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        validity: Any | None = None,
        stream: Any | None = None,
    ) -> FrameCudaExecution:
        import cupy as cp

        source_values = (x, y, z)
        if not all(isinstance(value, cp.ndarray) for value in source_values):
            raise TypeError("frame device execution accepts CuPy arrays explicitly")
        count = int(x.size)
        if any(
            value.ndim != 1
            or int(value.size) != count
            or (value.size and value.strides[0] <= 0)
            for value in source_values
        ):
            raise ValueError(
                "x, y, and z must be matching one-dimensional arrays"
            )
        if any(cp.iscomplexobj(value) for value in source_values):
            raise TypeError("x, y, and z must contain real numeric values")
        self._prepare(count)
        with stream:
            values = tuple(
                cp.asarray(value, dtype=cp.float64) for value in source_values
            )
        if any(value.size and value.strides[0] < 8 for value in values):
            raise ValueError(
                "negative, broadcast, and sub-element strides are unsupported"
            )
        with stream:
            outputs = tuple(cp.empty(count, dtype=cp.float64) for _ in values)
            status = cp.empty(count, dtype=cp.uint8)
        input_ptr = output_ptr = ct.POINTER(_Bitmap)()
        owners: list[Any] = [*source_values, *values, *outputs, status, stream]
        input_bitmap = output_bitmap = None
        if validity is not None:
            with stream:
                supplied = cp.asarray(validity)
            packed_count = (count + 7) // 8
            if (
                supplied.dtype == cp.uint8
                and supplied.ndim == 1
                and int(supplied.size) == packed_count
            ):
                valid = supplied
                packed = supplied
            else:
                with stream:
                    valid = cp.asarray(validity, dtype=cp.bool_)
                if valid.ndim != 1 or int(valid.size) != count:
                    raise ValueError("validity must match the coordinate count")
                with stream:
                    packed = cp.packbits(valid, bitorder="little")
            with stream:
                out_packed = _device_output_bitmap(packed)
            input_bitmap = _device_bitmap(packed, count)
            output_bitmap = _device_bitmap(out_packed, count)
            input_ptr, output_ptr = ct.pointer(input_bitmap), ct.pointer(output_bitmap)
            owners.extend([validity, valid, packed, out_packed])
        io = _Io3d(
            ct.sizeof(_Io3d),
            0,
            *(_device_buffer(value) for value in values),
            *(_device_buffer(value) for value in outputs),
            input_ptr,
            output_ptr,
            _device_status(status),
        )
        execution = ct.c_void_p()
        error = _error()
        enqueue_result = _lib().cugeo_proj_frame_enqueue_3d(
            self._prepared,
            self._workspace,
            ct.byref(io),
            int(stream.ptr),
            ct.byref(execution),
            ct.byref(error),
        )
        if enqueue_result != 0:
            # A multi-stage enqueue can return a cleanup handle when a later
            # stage fails after earlier work was submitted.
            if execution:
                _lib().cugeo_proj_frame_execution_release(execution)
            _check(enqueue_result, error)
        owners.extend([io, input_bitmap, output_bitmap])
        return FrameCudaExecution(execution, owners, (*outputs, status), self)

    def transform_arrow_device(self, *_args: Any, **_kwargs: Any) -> Any:
        raise UnsupportedError(
            "Arrow Device execution is not implemented for three-dimensional frame graphs"
        )

    @_protect_native_handles
    def close(self) -> None:
        if self._native_handles.executions:
            raise RuntimeError(
                "close outstanding frame executions before closing the transformer"
            )
        if self._workspace:
            _lib().cugeo_proj_frame_workspace_release(self._workspace)
            self._workspace = ct.c_void_p()
        if self._prepared:
            _lib().cugeo_proj_frame_prepared_release(self._prepared)
            self._prepared = ct.c_void_p()
        if self._plan:
            _lib().cugeo_proj_frame_plan_release(self._plan)
            self._plan = ct.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
