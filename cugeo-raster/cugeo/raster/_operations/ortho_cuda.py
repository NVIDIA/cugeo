# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA terrain sampling and orthorectification lifecycles."""

from __future__ import annotations

import ctypes as ct
import functools
import operator
from collections.abc import Mapping
from typing import Any, Sequence

from .._ffi import cuda_driver
from .._ffi.arrays import (
    _cuda_interface,
    _device_byte_buffer_info,
    _cuda_stream,
    _require_cuda_array_ready,
    _unmasked_cuda_interface,
)
from .._ffi.errors import CugeoRasterError, UnsupportedError
from .._ffi.facade import capabilities, check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import (
    _DTYPES,
    _OrthorectIoV1,
    _Raster,
    _TERRAIN_DTYPES,
    _TerrainIoV1,
)
from .._core import (
    ComputeReceipt,
    _compute_receipt,
    _error,
    _geometry_result,
    _geometry_result_dict,
    _orthorect_result,
    _orthorect_result_dict,
    _orthorect_tile,
)
from .ortho_host import Orthorectify, OrthorectifyResult, Terrain


_CUDA_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_execution",
    retained=(("_owners", ()), ("_geometry", None)),
)
_CUDA_GEOMETRY_LIFECYCLE = HandleLifecycle(
    "_geometry",
    retained=(("_owners", ()),),
)
_ORTHORECT_PREPARED_LIFECYCLE = HandleLifecycle("_prepared")
_current_cuda_context = functools.partial(
    cuda_driver.current_context,
    functools.partial(cuda_driver.driver, unavailable_error=True),
)


def _terrain_cuda_io(
    terrain: Terrain,
    array: Any,
    *,
    origin: tuple[int, int] = (0, 0),
    validity: Any | None = None,
) -> tuple[_TerrainIoV1, tuple[Any, ...], tuple[Mapping[str, Any], ...]]:
    import numpy as np

    interface = _unmasked_cuda_interface(array, "terrain raster")
    if interface.get("version", 0) < 2:
        raise UnsupportedError("CUDA Array Interface version 2 or newer is required")
    shape = tuple(operator.index(value) for value in interface["shape"])
    if len(shape) != 2 or any(value <= 0 for value in shape):
        raise ValueError(
            "device terrain raster must have nonempty shape (height, width)"
        )
    height, width = shape
    dtype = np.dtype(interface["typestr"])
    if dtype != terrain.dtype or not dtype.isnative:
        raise ValueError("device terrain dtype does not match the terrain plan")
    pointer, _read_only = interface["data"]
    if not pointer:
        raise ValueError("device terrain pointer is null")
    strides = interface.get("strides")
    if strides is None:
        row_stride = width * dtype.itemsize
        pixel_stride = dtype.itemsize
    elif len(strides) == 2:
        row_stride, pixel_stride = (operator.index(value) for value in strides)
    else:
        raise ValueError("device terrain strides do not match rank two")
    if row_stride <= 0 or pixel_stride <= 0:
        raise ValueError("negative and zero device terrain strides are unsupported")
    extent = (height - 1) * row_stride + (width - 1) * pixel_stride + dtype.itemsize
    origin_x, origin_y = (operator.index(value) for value in origin)
    if origin_x < 0 or origin_y < 0:
        raise ValueError("terrain origin must be nonnegative")
    validity_owner = None
    validity_pointer = 0
    validity_bytes = 0
    interfaces: list[Mapping[str, Any]] = [interface]
    if validity is not None:
        validity_owner, validity_pointer, validity_bytes, validity_interface = (
            _device_byte_buffer_info(
                validity,
                (width * height + 7) // 8,
                "terrain_validity",
                writable=False,
            )
        )
        interfaces.append(validity_interface)
    descriptor = _TerrainIoV1()
    descriptor.abi_size = ct.sizeof(_TerrainIoV1)
    descriptor.data = pointer
    descriptor.extent_bytes = extent
    descriptor.origin_x = origin_x
    descriptor.origin_y = origin_y
    descriptor.width = width
    descriptor.height = height
    descriptor.row_stride_bytes = row_stride
    descriptor.pixel_stride_bytes = pixel_stride
    descriptor.dtype = _TERRAIN_DTYPES[str(dtype)]
    descriptor.validity = ct.cast(validity_pointer, ct.POINTER(ct.c_uint8))
    descriptor.validity_bytes = validity_bytes
    return descriptor, (array, validity_owner), tuple(interfaces)


class CudaOrthorectifyExecution:
    """Asynchronous sample execution retaining every CUDA allocation owner."""

    def __init__(
        self,
        handle: ct.c_void_p,
        geometry: "CudaOrthorectifyGeometry",
        destination: Any,
        destination_validity: Any | None,
        owners: tuple[Any, ...],
    ) -> None:
        self._execution = handle
        self._geometry = geometry
        self.destination = destination
        self.destination_validity = destination_validity
        self.status = geometry.status
        self._receipt: dict[str, Any] | None = None
        self._owners = owners

    @property
    def receipt(self) -> dict[str, Any]:
        return self.result()

    @property
    def compute_receipt(self) -> ComputeReceipt:
        if not self._execution:
            raise CugeoRasterError("CUDA orthorectification execution is closed")
        return _compute_receipt(
            _lib().cugeo_raster_orthorect_execution_compute_receipt_v1,
            self._execution,
        )

    def query(self) -> bool:
        if not self._execution:
            raise CugeoRasterError("CUDA orthorectification execution is closed")
        return _CUDA_EXECUTION_LIFECYCLE.query(
            self,
            _lib().cugeo_raster_orthorect_execution_query,
            _error,
            _check,
        )

    def wait(self) -> OrthorectifyResult:
        if not self._execution:
            raise CugeoRasterError("CUDA orthorectification execution is closed")
        _CUDA_EXECUTION_LIFECYCLE.wait(
            self,
            _lib().cugeo_raster_orthorect_execution_wait,
            _error,
            _check,
        )
        return OrthorectifyResult(
            self.destination,
            self.destination_validity,
            self.status,
            self.result(),
        )

    def result(self) -> dict[str, Any]:
        """Return the post-sampling receipt after device completion."""
        if self._receipt is not None:
            return self._receipt
        if not self._execution:
            raise CugeoRasterError("CUDA orthorectification execution is closed")
        value = _orthorect_result()
        error = _error()
        _check(
            _lib().cugeo_raster_orthorect_execution_result(
                self._execution, ct.byref(value), ct.byref(error)
            ),
            error,
        )
        self._receipt = _orthorect_result_dict(value)
        return self._receipt

    def close(self) -> None:
        # Release drains without materializing the optional result. Any
        # failure leaves this object and all owners untouched so close can be
        # retried.
        _CUDA_EXECUTION_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_orthorect_execution_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "CudaOrthorectifyExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _CUDA_EXECUTION_LIFECYCLE.finalize(self, _abort)


class CudaOrthorectifyGeometry:
    """One CUDA geometry phase retaining DEM, scratch, status, stream, and plan."""

    def __init__(
        self,
        handle: ct.c_void_p,
        prepared: "CudaOrthorectify",
        tile: tuple[int, int, int, int],
        status: Any,
        owners: tuple[Any, ...],
    ) -> None:
        self._geometry = handle
        self._prepared = prepared
        self._tile = tile
        self.status = status
        self._owners = owners
        self._receipt: dict[str, Any] | None = None

    @property
    def tile(self) -> tuple[int, int, int, int]:
        return self._tile

    @property
    def receipt(self) -> dict[str, Any]:
        return self.result()

    @property
    def source_window(self) -> tuple[int, int, int, int] | None:
        return self.result()["source_window"]

    def query(self) -> bool:
        if not self._geometry:
            raise CugeoRasterError("CUDA orthorectification geometry is closed")
        return _CUDA_GEOMETRY_LIFECYCLE.query(
            self,
            _lib().cugeo_raster_orthorect_geometry_query,
            _error,
            _check,
        )

    def wait(self) -> "CudaOrthorectifyGeometry":
        if not self._geometry:
            raise CugeoRasterError("CUDA orthorectification geometry is closed")
        _CUDA_GEOMETRY_LIFECYCLE.wait(
            self,
            _lib().cugeo_raster_orthorect_geometry_wait,
            _error,
            _check,
        )
        self.result()
        return self

    def result(self) -> dict[str, Any]:
        if self._receipt is None:
            value = _geometry_result()
            error = _error()
            _check(
                _lib().cugeo_raster_orthorect_geometry_result(
                    self._geometry, ct.byref(value), ct.byref(error)
                ),
                error,
            )
            self._receipt = _geometry_result_dict(value)
        return self._receipt

    def sample(
        self,
        source: Any | None,
        destination: Any,
        *,
        stream: int | Any = None,
        source_origin: tuple[int, int] | None = None,
        source_validity: Any | None = None,
        destination_validity: Any | None = None,
    ) -> CudaOrthorectifyExecution:
        if not self._geometry:
            raise CugeoRasterError("CUDA orthorectification geometry is closed")
        geometry_owners = self._owners
        receipt = self.result()
        stream_value, stream = _cuda_stream(stream)
        destination_raster, destination_interface = _cuda_interface(
            destination, writable=True
        )
        _, _, width, height = self.tile
        plan = self._prepared._plan
        if (
            destination_raster.height,
            destination_raster.width,
            destination_raster.bands,
            destination_raster.dtype,
        ) != (height, width, plan._destination_dimensions[2], _DTYPES[str(plan.dtype)]):
            raise ValueError(
                "device destination shape or dtype does not match the tile"
            )
        interfaces: list[tuple[Mapping[str, Any], str]] = [
            (destination_interface, "destination")
        ]
        source_owner = source
        source_validity_owner = source_validity
        if receipt["source_window"] is None:
            if (
                source is not None
                or source_origin is not None
                or source_validity is not None
            ):
                raise ValueError(
                    "empty geometry requires no source, origin, or validity"
                )
            source_raster = _Raster()
            source_validity_pointer = 0
            source_validity_bytes = 0
        else:
            if source is None:
                raise ValueError("completed geometry requires a device source ROI")
            if source_origin is None:
                source_origin = receipt["source_window"][:2]
            if (
                tuple(operator.index(v) for v in source_origin)
                != receipt["source_window"][:2]
            ):
                raise ValueError(
                    "source_origin must equal the exact geometry ROI origin"
                )
            source_raster, source_interface = _cuda_interface(source, writable=False)
            if (
                source_raster.bands != plan._source_dimensions[2]
                or source_raster.dtype != _DTYPES[str(plan.dtype)]
                or source_raster.width < receipt["source_window"][2]
                or source_raster.height < receipt["source_window"][3]
            ):
                raise ValueError("device source does not cover the exact geometry ROI")
            interfaces.append((source_interface, "source"))
            source_validity_pointer = 0
            source_validity_bytes = 0
            if source_validity is not None:
                (
                    source_validity_owner,
                    source_validity_pointer,
                    source_validity_bytes,
                    source_validity_interface,
                ) = _device_byte_buffer_info(
                    source_validity,
                    (source_raster.width * source_raster.height + 7) // 8,
                    "source_validity",
                    writable=False,
                )
                interfaces.append((source_validity_interface, "source_validity"))
        destination_validity_owner = destination_validity
        destination_validity_pointer = 0
        destination_validity_bytes = 0
        if destination_validity is not None:
            (
                destination_validity_owner,
                destination_validity_pointer,
                destination_validity_bytes,
                destination_validity_interface,
            ) = _device_byte_buffer_info(
                destination_validity,
                (width * height + 7) // 8,
                "destination_validity",
            )
            interfaces.append((destination_validity_interface, "destination_validity"))
        status_owner, status_pointer, status_bytes, status_interface = (
            _device_byte_buffer_info(self.status, width * height, "status")
        )
        interfaces.append((status_interface, "status"))
        for interface, name in interfaces:
            _require_cuda_array_ready(interface, stream_value, name)
        io = _OrthorectIoV1()
        io.abi_size = ct.sizeof(_OrthorectIoV1)
        io.has_source = int(source is not None)
        io.source = source_raster
        if source_origin is not None:
            io.source_origin_x, io.source_origin_y = source_origin
        io.destination = destination_raster
        io.source_validity = ct.cast(source_validity_pointer, ct.POINTER(ct.c_uint8))
        io.source_validity_bytes = source_validity_bytes
        io.destination_validity = ct.cast(
            destination_validity_pointer, ct.POINTER(ct.c_uint8)
        )
        io.destination_validity_bytes = destination_validity_bytes
        io.status = ct.cast(status_pointer, ct.POINTER(ct.c_uint8))
        io.status_bytes = status_bytes
        execution_owner = CudaOrthorectifyExecution(
            ct.c_void_p(),
            self,
            destination,
            destination_validity_owner,
            (
                self,
                *geometry_owners,
                source_owner,
                destination,
                source_validity_owner,
                destination_validity_owner,
                status_owner,
                stream,
            ),
        )
        error = _error()
        cleanup_error = _error()
        library = _lib()
        try:
            _check(
                library.cugeo_raster_orthorect_sample_cuda_enqueue(
                    self._geometry,
                    ct.byref(io),
                    stream_value,
                    ct.byref(execution_owner._execution),
                    ct.byref(error),
                ),
                error,
            )
            return execution_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_execution_close_v1,
                execution_owner._execution,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _CUDA_GEOMETRY_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_orthorect_geometry_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "CudaOrthorectifyGeometry":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _CUDA_GEOMETRY_LIFECYCLE.finalize(self, _abort)


class CudaOrthorectify:
    """Reusable CUDA orthorectification state bound to one current context."""

    def __init__(
        self,
        plan: Orthorectify,
        *,
        context: int | None = None,
        maximum_pixels: int | None = None,
    ) -> None:
        available = capabilities()
        if not available.get("orthorect_cuda", False):
            raise UnsupportedError(
                "this cugeo-raster native library was built without CUDA orthorectification"
            )
        if context is None:
            context = _current_cuda_context()
        context = operator.index(context)
        if context <= 0:
            raise ValueError("CUDA context must be an explicit non-null handle")
        destination_pixels = plan._destination_dimensions[0] * plan._destination_dimensions[1]
        if maximum_pixels is None:
            maximum_pixels = destination_pixels
        maximum_pixels = operator.index(maximum_pixels)
        if maximum_pixels <= 0 or maximum_pixels > destination_pixels:
            raise ValueError("maximum_pixels must fit the nonempty destination")
        self._plan = plan
        self.context = context
        self.maximum_pixels = maximum_pixels
        self._prepared = ct.c_void_p()
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_orthorect_prepare_cuda(
                    plan._plan,
                    context,
                    maximum_pixels,
                    ct.byref(self._prepared),
                    ct.byref(error),
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_prepared_close_v1,
                self._prepared,
                cleanup_error,
            )
            raise

    def scratch_layout(self, tile: Sequence[int]) -> dict[str, int]:
        descriptor = _orthorect_tile(tile)
        byte_count = ct.c_size_t()
        alignment = ct.c_size_t()
        workspace = ct.c_size_t()
        error = _error()
        _check(
            _lib().cugeo_raster_orthorect_cuda_scratch_bytes(
                self._prepared,
                ct.byref(descriptor),
                ct.byref(byte_count),
                ct.byref(alignment),
                ct.byref(workspace),
                ct.byref(error),
            ),
            error,
        )
        return {
            "bytes": byte_count.value,
            "alignment": alignment.value,
            "coordinate_workspace_upper_bound": workspace.value,
        }

    def result_transfer_bytes(self) -> int:
        """Return the fixed device-to-host byte count for a final receipt."""
        if not self._prepared:
            raise CugeoRasterError("prepared CUDA orthorectification is closed")
        byte_count = ct.c_size_t()
        error = _error()
        _check(
            _lib().cugeo_raster_orthorect_cuda_result_transfer_bytes(
                ct.byref(byte_count), ct.byref(error)
            ),
            error,
        )
        return int(byte_count.value)

    def plan_geometry(
        self,
        dem: Any,
        *,
        tile: Sequence[int],
        scratch: Any,
        status: Any,
        stream: int | Any = None,
        terrain_origin: tuple[int, int] = (0, 0),
        terrain_validity: Any | None = None,
    ) -> CudaOrthorectifyGeometry:
        if not self._prepared:
            raise CugeoRasterError("prepared CUDA orthorectification is closed")
        tile_values = tuple(operator.index(value) for value in tile)
        tile_descriptor = _orthorect_tile(tile_values)
        layout = self.scratch_layout(tile_values)
        scratch_owner, scratch_pointer, scratch_bytes, scratch_interface = (
            _device_byte_buffer_info(scratch, layout["bytes"], "scratch")
        )
        if scratch_pointer % layout["alignment"]:
            raise ValueError(f"scratch must be {layout['alignment']}-byte aligned")
        pixels = tile_values[2] * tile_values[3]
        status_owner, status_pointer, status_bytes, status_interface = (
            _device_byte_buffer_info(status, pixels, "status")
        )
        terrain_io, terrain_owners, terrain_interfaces = _terrain_cuda_io(
            self._plan.terrain,
            dem,
            origin=terrain_origin,
            validity=terrain_validity,
        )
        stream_value, stream = _cuda_stream(stream)
        for interface, name in (
            (scratch_interface, "scratch"),
            (status_interface, "status"),
            *((interface, "terrain" if index == 0 else "terrain_validity")
              for index, interface in enumerate(terrain_interfaces)),
        ):
            _require_cuda_array_ready(interface, stream_value, name)
        geometry_owner = CudaOrthorectifyGeometry(
            ct.c_void_p(),
            self,
            tile_values,
            status_owner,
            (self, terrain_owners, scratch_owner, status_owner, stream),
        )
        error = _error()
        cleanup_error = _error()
        library = _lib()
        try:
            _check(
                library.cugeo_raster_orthorect_geometry_cuda_enqueue(
                    self._prepared,
                    ct.byref(terrain_io),
                    ct.byref(tile_descriptor),
                    scratch_pointer,
                    scratch_bytes,
                    ct.cast(status_pointer, ct.POINTER(ct.c_uint8)),
                    status_bytes,
                    stream_value,
                    ct.byref(geometry_owner._geometry),
                    ct.byref(error),
                ),
                error,
            )
            return geometry_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_geometry_close_v1,
                geometry_owner._geometry,
                cleanup_error,
            )
            raise

    geometry = plan_geometry

    def sample(
        self,
        geometry: CudaOrthorectifyGeometry,
        source: Any | None,
        destination: Any,
        **kwargs: Any,
    ) -> CudaOrthorectifyExecution:
        if not isinstance(geometry, CudaOrthorectifyGeometry):
            raise TypeError("geometry must be a CudaOrthorectifyGeometry")
        if geometry._prepared is not self:
            raise ValueError("geometry belongs to another prepared plan")
        return geometry.sample(source, destination, **kwargs)

    def close(self) -> None:
        _ORTHORECT_PREPARED_LIFECYCLE.close(
            self, _lib().cugeo_raster_orthorect_prepared_close_v1, _error, _check
        )

    def __enter__(self) -> "CudaOrthorectify":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _ORTHORECT_PREPARED_LIFECYCLE.finalize(self, _abort)
