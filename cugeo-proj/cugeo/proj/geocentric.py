# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
    _status,
    _unused_buffer,
)
from ._ffi.library import (
    _check,
    _current_cuda_context,
    _epsg,
    _error,
    _lib,
    _refuse_unregistered,
    _string_call,
)
from ._ffi.structures import (
    _Bitmap,
    _GeocentricPlan,
    _GeocentricPlanOptions,
    _GeocentricIo,
    UnsupportedError,
)
from .device_resource import DeviceResource, _check_constructor, _handle
from ._streams import _device_stream
from .execution import (
    GeocentricCudaExecution, _NativeHandles, _borrow_native_handles, _protect_native_handles, _refuse_copy,
    _submit_native_handles,
)


class GeocentricTransformer:
    """Exact typed WGS 84 geographic/projected-to-geocentric profiles."""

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

        profiles = {
            (4979, 4978): (1, 0),
            (4978, 4979): (1, 1),
            (4326, 4978): (2, 0),
            (3857, 4978): (3, 0),
            (32631, 4978): (4, 0),
        }
        try:
            profile, direction = profiles[(_epsg(source), _epsg(target))]
        except KeyError:
            _refuse_unregistered(
                (source, target),
                "registered geocentric operations are EPSG:4979 <-> EPSG:4978 "
                "plus EPSG:4326, EPSG:3857, or EPSG:32631 with explicit ellipsoidal height "
                "zero -> EPSG:4978",
            )
        options = _GeocentricPlanOptions(
            ct.sizeof(_GeocentricPlanOptions),
            profile,
            direction,
            3 if profile == 1 else 2,
            1,
            0,
            0,
            0,
        )
        self._plan = _GeocentricPlan()
        self._prepared = ct.c_void_p()
        self._workspace = ct.c_void_p()
        self._capacity = 0
        self._native_handles = _NativeHandles()
        error = _error()
        _check(
            _lib().cugeo_proj_geocentric_plan_create_v1(
                ct.byref(options), ct.byref(self._plan), ct.byref(error)
            ),
            error,
        )
        self._selection = _string_call(
            _lib().cugeo_proj_geocentric_selection_explain_v1, ct.byref(options)
        )
        self.direction = "forward" if direction == 0 else "inverse"
        self.profile = profile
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
    ) -> "GeocentricTransformer":
        return cls(source, target, device_resource=device_resource)

    def _prepare_cuda(self, device_resource: DeviceResource | None = None) -> None:
        if self._prepared:
            return
        error = _error()
        _check_constructor(
            _lib().cugeo_proj_geocentric_prepare_cuda(
                ct.byref(self._plan),
                _current_cuda_context(),
                _handle(device_resource),
                ct.byref(self._prepared),
                ct.byref(error),
            ),
            error,
        )

    def explain(self) -> dict[str, Any]:
        result = _string_call(
            _lib().cugeo_proj_geocentric_plan_explain_v1, ct.byref(self._plan)
        )
        result["proj_selection"] = self._selection
        return result

    @_borrow_native_handles(prepare=True)
    def prepared_explain(self) -> dict[str, Any]:
        """Describe the context-bound CUDA artifact."""
        return _string_call(
            _lib().cugeo_proj_geocentric_prepared_explain_v1, self._prepared
        )

    def _validate_host_values(
        self, x: Any, y: Any, z: Any | None
    ) -> tuple[tuple[Any, Any], Any | None]:
        import numpy as np

        arrays = (np.asarray(x), np.asarray(y))
        count = arrays[0].size
        for name, value in zip(("x", "y"), arrays, strict=True):
            if np.iscomplexobj(value):
                raise TypeError(f"{name} must contain real numeric values")
            if (
                value.ndim != 1
                or value.size != count
                or (value.size and value.strides[0] <= 0)
            ):
                raise ValueError(
                    f"{name} must be a matching one-dimensional array with positive stride"
                )
        arrays = tuple(np.asarray(value, dtype=np.float64) for value in arrays)
        for name, value in zip(("x", "y"), arrays, strict=True):
            if value.size and value.strides[0] < 8:
                raise ValueError(
                    f"{name} must be a matching one-dimensional array with positive stride"
                )
        if self.profile != 1:
            if z is not None:
                raise ValueError(
                    "the selected height-zero surface profile does not accept a z array"
                )
            return arrays, None
        if z is None:
            raise ValueError("the EPSG:4979/EPSG:4978 profile requires z")
        z_array = np.asarray(z)
        if np.iscomplexobj(z_array):
            raise TypeError("z must contain real numeric values")
        if (
            z_array.ndim != 1
            or z_array.size != count
            or (z_array.size and z_array.strides[0] <= 0)
        ):
            raise ValueError(
                "z must be a matching one-dimensional array with positive stride"
            )
        z_array = np.asarray(z_array, dtype=np.float64)
        if z_array.size and z_array.strides[0] < 8:
            raise ValueError(
                "z must be a matching one-dimensional array with positive stride"
            )
        return arrays, z_array

    def transform(
        self,
        x: Any,
        y: Any,
        z: Any | None = None,
        *,
        validity: Any | None = None,
        return_status: bool = False,
        stream: Any | None = None,
    ) -> tuple[Any, ...]:
        supplied = (x, y) if z is None else (x, y, z)
        device_inputs = tuple(
            hasattr(value, "__cuda_array_interface__") for value in supplied
        )
        if any(device_inputs) and not all(device_inputs):
            raise TypeError(
                "geocentric coordinates must all be host arrays or all be CuPy arrays"
            )
        if all(device_inputs):
            execution = self.transform_device(
                x, y, z, validity=validity, stream=stream
            )
            try:
                result = execution.wait()
            finally:
                execution.close()
            return result if return_status else result[:3]
        import numpy as np

        values, z_value = self._validate_host_values(x, y, z)
        count = int(values[0].size)
        valid = None
        if validity is not None:
            valid = np.asarray(validity, dtype=np.bool_)
            if valid.ndim != 1 or int(valid.size) != count:
                raise ValueError("validity must match the coordinate count")
        outputs = tuple(np.empty(count, dtype=np.float64) for _ in range(3))
        status = np.empty(count, dtype=np.uint8)
        input_ptr = output_ptr = ct.POINTER(_Bitmap)()
        input_bitmap = output_bitmap = None
        if valid is not None:
            packed = np.packbits(valid, bitorder="little")
            out_packed = np.zeros_like(packed)
            input_bitmap = _bitmap(packed, count)
            output_bitmap = _bitmap(out_packed, count)
            input_ptr = ct.pointer(input_bitmap)
            output_ptr = ct.pointer(output_bitmap)
        io = _GeocentricIo(
            ct.sizeof(_GeocentricIo),
            0,
            _host_buffer(values[0]),
            _host_buffer(values[1]),
            _unused_buffer() if z_value is None else _host_buffer(z_value),
            *(_host_buffer(value) for value in outputs),
            input_ptr,
            output_ptr,
            _status(status),
        )
        error = _error()
        _check(
            _lib().cugeo_proj_geocentric_transform_host_v1(
                ct.byref(self._plan), ct.byref(io), ct.byref(error)
            ),
            error,
        )
        return (*outputs, status) if return_status else outputs

    def _prepare(self, count: int) -> None:
        if self._native_handles.executions:
            raise RuntimeError(
                "geocentric workspace remains busy until its execution is closed"
            )
        self._prepare_cuda()
        if self._workspace and self._capacity >= count:
            return
        if self._workspace:
            _lib().cugeo_proj_geocentric_workspace_release_v1(self._workspace)
            self._workspace = ct.c_void_p()
        error = _error()
        _check_constructor(
            _lib().cugeo_proj_geocentric_workspace_create_for_count_v1(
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
        z: Any | None = None,
        *,
        validity: Any | None = None,
        stream: Any | None = None,
    ) -> GeocentricCudaExecution:
        import cupy as cp
        import numpy as np

        source_values = (x, y) if z is None else (x, y, z)
        numpy_inputs = tuple(
            isinstance(value, np.ndarray) for value in source_values
        )
        cupy_inputs = tuple(isinstance(value, cp.ndarray) for value in source_values)
        if not (all(numpy_inputs) or all(cupy_inputs)):
            raise TypeError(
                "geocentric inputs must all be NumPy arrays or all be CuPy arrays"
            )
        if self.profile != 1 and z is not None:
            raise ValueError(
                "the selected height-zero surface profile does not accept a z array"
            )
        if self.profile == 1 and z is None:
            raise ValueError("the EPSG:4979/EPSG:4978 profile requires z")
        count = int(x.size)
        if any(
            value.ndim != 1
            or int(value.size) != count
            or (value.size and value.strides[0] <= 0)
            for value in source_values
        ):
            raise ValueError(
                "geocentric inputs must be matching one-dimensional arrays"
            )
        is_complex = np.iscomplexobj if all(numpy_inputs) else cp.iscomplexobj
        if any(is_complex(value) for value in source_values):
            raise TypeError("geocentric inputs must contain real numeric values")
        with stream:
            values = tuple(
                cp.asarray(value, dtype=cp.float64) for value in source_values
            )
        self._prepare(count)
        if any(value.size and value.strides[0] < 8 for value in values):
            raise ValueError(
                "negative, broadcast, and sub-element strides are unsupported"
            )
        x, y = values[:2]
        z = values[2] if len(values) == 3 else None
        with stream:
            outputs = tuple(cp.empty(count, dtype=cp.float64) for _ in range(3))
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
            input_ptr = ct.pointer(input_bitmap)
            output_ptr = ct.pointer(output_bitmap)
            owners.extend([validity, valid, packed, out_packed])
        io = _GeocentricIo(
            ct.sizeof(_GeocentricIo),
            0,
            _device_buffer(x),
            _device_buffer(y),
            _unused_buffer() if z is None else _device_buffer(z),
            *(_device_buffer(value) for value in outputs),
            input_ptr,
            output_ptr,
            _device_status(status),
        )
        execution = ct.c_void_p()
        error = _error()
        enqueue_result = _lib().cugeo_proj_geocentric_enqueue_v1(
            self._prepared,
            self._workspace,
            ct.byref(io),
            int(stream.ptr),
            ct.byref(execution),
            ct.byref(error),
        )
        if enqueue_result != 0:
            if execution:
                _lib().cugeo_proj_geocentric_execution_release_v1(execution)
            _check(enqueue_result, error)
        owners.extend([io, input_bitmap, output_bitmap])
        return GeocentricCudaExecution(execution, owners, (*outputs, status), self)

    def transform_arrow_device(self, *_args: Any, **_kwargs: Any) -> Any:
        raise UnsupportedError(
            "Arrow Device execution is not implemented for three-dimensional geocentric operations"
        )

    @_protect_native_handles
    def close(self) -> None:
        if self._native_handles.executions:
            raise RuntimeError(
                "close outstanding geocentric executions before closing the transformer"
            )
        if self._workspace:
            _lib().cugeo_proj_geocentric_workspace_release_v1(self._workspace)
            self._workspace = ct.c_void_p()
            self._capacity = 0
        if self._prepared:
            _lib().cugeo_proj_geocentric_prepared_release_v1(self._prepared)
            self._prepared = ct.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
