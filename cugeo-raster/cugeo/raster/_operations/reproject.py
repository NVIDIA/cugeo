# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CRS reprojection operation lifecycles."""

from __future__ import annotations

import ctypes as ct
from dataclasses import replace
import operator
from typing import Any, Sequence
from .._affine import Affine, to_native
from .._crs import CRS, encode, normalize, preparation_bytes, transport_bytes

from .._ffi import cuda_driver
from .._ffi.arrays import (
    _bitmap,
    unpack_validity,
    _cuda_interface,
    _device_byte_buffer_info,
    _cuda_stream,
    _normalize_shape,
    _raster,
    _require_cuda_array_ready,
    _shape,
)
from .._resampling import Resampling, admit, imagery_id
from .._ffi.errors import CugeoRasterError, UnsupportedError, ResourceLimitError
from .._ffi.errors import operation_context, WarpOptionsError
from .._ffi.facade import capabilities, check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import _DTYPES, _Error, _Grid, _ReprojectOptions, _WarpIo
from .._core import (
    ComputeReceipt,
    _compute_receipt,
    _error,
    _host_compute_receipt,
    _json_call,
)

_CUDA_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_execution", retained=(("_owners", ()),)
)
_REPROJECT_PLAN_LIFECYCLE = HandleLifecycle("_plan")
_REPROJECT_PREPARED_LIFECYCLE = HandleLifecycle("_prepared")

class Reproject:
    """Materialized host reprojection through cugeo-proj plus cugeo-raster sampling."""

    @operation_context("warp.options", invalid=WarpOptionsError)
    def __init__(
        self,
        source_shape: Sequence[int],
        destination_shape: Sequence[int],
        dtype: Any,
        source_transform: Affine,
        destination_transform: Affine,
        *,
        source_crs: Any,
        destination_crs: Any,
        resampling: Resampling = Resampling.nearest,
        source_nodata: float | None = None,
        output_fill: float = 0,
        nodata_policy: int = 0,
        invalid_output_policy: int = 0,
        _rpc=None,
        host_memory_budget_bytes=None,
        retained_input_bytes=0,
    ) -> None:
        import numpy as np

        resampling = admit(resampling, "reprojection")

        source_shape = tuple(source_shape)
        destination_shape = tuple(destination_shape)
        if len(destination_shape) == 2 and len(source_shape) == 3:
            destination_shape = (source_shape[0], *destination_shape)
        self.source_shape = source_shape
        self.destination_shape = destination_shape
        source_height, source_width, source_bands = _normalize_shape(source_shape)
        destination_height, destination_width, destination_bands = _normalize_shape(
            destination_shape
        )
        if source_bands != destination_bands:
            raise ValueError("source and destination band counts differ")
        dtype = np.dtype(dtype)
        if str(dtype) not in _DTYPES:
            raise UnsupportedError("dtype must be uint8, uint16, or float32")
        source_coefficients = to_native(source_transform, "source_transform")
        destination_coefficients = to_native(destination_transform, "destination_transform")
        from .._grid import _count
        budget = None if host_memory_budget_bytes is None else _count(host_memory_budget_bytes, "host memory budget")
        retained = _count(retained_input_bytes, "retained input bytes", zero=True)
        if budget is None and retained:
            raise ValueError("plan retained input requires a host cap")
        controls = (2*ct.sizeof(_Grid)+ct.sizeof(_ReprojectOptions)
            +2*ct.sizeof(_Error)+3*ct.sizeof(ct.c_void_p)+ct.sizeof(ct.c_size_t))
        if budget is not None and retained+controls > budget:
            raise ResourceLimitError("reprojection preparation controls exceed capacity", code=8)
        source_grid = _Grid(
            ct.sizeof(_Grid),
            0,
            source_width,
            source_height,
            (ct.c_double * 6)(*source_coefficients),
        )
        destination_grid = _Grid(
            ct.sizeof(_Grid),
            0,
            destination_width,
            destination_height,
            (ct.c_double * 6)(*destination_coefficients),
        )
        source_crs, source_preparation = normalize(source_crs, memory_budget_bytes=budget,
            retained_input_bytes=retained+controls)
        source_bytes = preparation_bytes(source_preparation)
        destination_crs, destination_preparation = normalize(destination_crs, memory_budget_bytes=budget,
            retained_input_bytes=retained+controls+source_bytes)
        self.coordinate_preparation = tuple(facts for facts in (source_preparation, destination_preparation) if facts is not None)
        created_bytes = source_bytes+preparation_bytes(destination_preparation)
        capacity = None if budget is None else budget-retained-controls-created_bytes
        source_definition = encode(source_crs, capacity_bytes=capacity)
        destination_definition = encode(destination_crs, capacity_bytes=None if capacity is None else capacity-transport_bytes(source_definition))
        native_retained = 0 if budget is None else (retained+controls+created_bytes
            +transport_bytes(source_definition)+transport_bytes(destination_definition))
        options = _ReprojectOptions(
            ct.sizeof(_ReprojectOptions),
            source_definition,
            destination_definition,
            _DTYPES[str(dtype)],
            imagery_id(resampling),
            source_nodata is not None,
            0,
            source_bands,
            0 if source_nodata is None else source_nodata,
            output_fill,
            source_grid,
            destination_grid,
            nodata_policy,
            invalid_output_policy,
        )
        self._plan = ct.c_void_p()
        self._source_dimensions = (source_height, source_width, source_bands)
        self._destination_dimensions = (
            destination_height,
            destination_width,
            destination_bands,
        )
        self.resampling = resampling
        self.dtype = dtype
        self.source_crs = source_crs
        self.destination_crs = destination_crs
        self.source_transform = source_transform
        self.destination_transform = destination_transform
        library = _lib()
        error = _error()
        cleanup_error = _error()
        owned = ct.c_size_t()
        try:
            if _rpc is not None:
                with _rpc._lock:
                    _rpc._require_open()
                    _check(library.cugeo_raster_rpc_reproject_plan_create(
                        _rpc._handle, source_width, source_height, source_bands,
                        _DTYPES[str(dtype)], ct.byref(destination_grid),
                        destination_definition, imagery_id(resampling),
                        source_nodata is not None,
                        0 if source_nodata is None else source_nodata,
                        output_fill, nodata_policy, invalid_output_policy,
                        0 if budget is None else budget, native_retained, ct.byref(owned),
                        ct.byref(self._plan), ct.byref(error)), error)
                self._file_retained_bytes = owned.value+created_bytes
                return
            _check(
                library.cugeo_raster_reproject_plan_create(
                    ct.byref(options), 0 if budget is None else budget, native_retained, ct.byref(owned), ct.byref(self._plan), ct.byref(error)
                ),
                error,
            )
            self._file_retained_bytes = owned.value+created_bytes
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_reproject_plan_close_v1,
                self._plan,
                cleanup_error,
            )
            raise

    @property
    def memory_info(self):
        """Read-only requested host preparation facts, or None when unbounded."""
        from types import MappingProxyType
        facts = self.explain()["host_preparation"]
        return None if facts is None else MappingProxyType(facts)

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_reproject_plan_explain, self._plan)

    def cuda_scratch_bytes(self, destination_shape: Sequence[int] | None = None) -> int:
        """Return caller-owned scratch bytes for a full destination or tile."""
        if destination_shape is None:
            height, width = self._destination_dimensions[:2]
        else:
            height, width, _ = _normalize_shape(destination_shape)
        required = ct.c_size_t()
        error = _error()
        _check(
            _lib().cugeo_raster_reproject_plan_cuda_scratch_bytes(
                self._plan,
                width,
                height,
                ct.byref(required),
                ct.byref(error),
            ),
            error,
        )
        return required.value

    def prepare_cuda(
        self,
        *,
        context: int | None = None,
        maximum_pixels: int | None = None,
        stream=None,
    ) -> "CudaReproject":
        """Bind CUDA state with a bounded maximum active destination tile."""
        return CudaReproject(
            self, context=context, maximum_pixels=maximum_pixels
        )

    def warp(
        self,
        source: Any,
        *,
        source_validity: Any | None = None,
        return_status: bool = False,
        return_receipt: bool = False,
    ) -> Any:
        import numpy as np

        destination = np.empty(self.destination_shape, dtype=self.dtype)
        return self.warp_into(
            source,
            destination,
            source_validity=source_validity,
            return_status=return_status,
            return_receipt=return_receipt,
        )

    def warp_into(
        self,
        source: Any,
        destination: Any,
        *,
        destination_origin: tuple[int, int] = (0, 0),
        source_validity: Any | None = None,
        return_status: bool = False,
        return_receipt: bool = False,
    ) -> Any:
        import numpy as np

        source = np.asarray(source)
        destination = np.asarray(destination)
        if _shape(source) != self._source_dimensions or source.dtype != self.dtype:
            raise ValueError("source shape or dtype does not match the plan")
        destination_shape = _shape(destination)
        if (
            destination_shape[2] != self._destination_dimensions[2]
            or destination.dtype != self.dtype
        ):
            raise ValueError("destination band count or dtype does not match the plan")
        source_bits = None
        source_pointer = ct.POINTER(ct.c_uint8)()
        if source_validity is not None:
            source_bits = _bitmap(source_validity, self._source_dimensions[:2])
            source_pointer = source_bits.ctypes.data_as(ct.POINTER(ct.c_uint8))
        output_bits = np.zeros(
            (destination_shape[0] * destination_shape[1] + 7) // 8, dtype=np.uint8
        )
        status = np.empty(destination_shape[:2], dtype=np.uint8)
        io = _WarpIo(
            ct.sizeof(_WarpIo),
            0,
            _raster(source, writable=False),
            _raster(destination, writable=True),
            source_pointer,
            0 if source_bits is None else source_bits.nbytes,
            output_bits.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            output_bits.nbytes,
            status.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            status.nbytes,
            destination_origin[0],
            destination_origin[1],
        )
        receipt = _host_compute_receipt(
            _lib().cugeo_raster_reproject_host_with_receipt_v1, self._plan, io
        )
        validity = unpack_validity(output_bits, status.shape)
        if return_status:
            result = (destination, validity, status)
            return (*result, receipt) if return_receipt else result
        if return_receipt:
            return destination, receipt
        return destination

    def close(self) -> None:
        _REPROJECT_PLAN_LIFECYCLE.close(
            self, _lib().cugeo_raster_reproject_plan_close_v1, _error, _check
        )

    def __del__(self, _abort: Any = _abort_process) -> None:
        _REPROJECT_PLAN_LIFECYCLE.finalize(self, _abort)


class CudaReprojectExecution:
    """An asynchronous cugeo-proj + cugeo-raster execution retaining device owners."""

    def __init__(self, handle: ct.c_void_p, owners: tuple[Any, ...]) -> None:
        self._execution = handle
        self._owners = owners

    def query(self) -> bool:
        return _CUDA_EXECUTION_LIFECYCLE.query(
            self,
            _lib().cugeo_raster_reproject_execution_query,
            _error,
            _check,
        )

    @property
    def compute_receipt(self) -> ComputeReceipt:
        if not self._execution:
            raise CugeoRasterError("CUDA reproject execution is closed")
        receipt = _compute_receipt(
            _lib().cugeo_raster_reproject_execution_receipt_v1, self._execution
        )
        memory = _json_call(_lib().cugeo_raster_reproject_execution_memory,self._execution)
        return replace(receipt,scratch_bytes=memory["scratch_bytes"],wait_count=memory["wait_count"])

    def wait(self) -> tuple[Any, Any, Any]:
        _CUDA_EXECUTION_LIFECYCLE.wait(
            self,
            _lib().cugeo_raster_reproject_execution_wait,
            _error,
            _check,
        )
        return self._owners[1], self._owners[3], self._owners[2]

    def close(self) -> None:
        _CUDA_EXECUTION_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_reproject_execution_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "CudaReprojectExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _CUDA_EXECUTION_LIFECYCLE.finalize(self, _abort)


class CudaReproject:
    """A cugeo-proj coordinate plan and cugeo-raster sampler bound to one context."""

    def __init__(
        self,
        plan: Reproject,
        *,
        context: int | None = None,
        maximum_pixels: int | None = None,
    ) -> None:
        available = capabilities()
        if not available.get("cuda"):
            raise UnsupportedError(
                "this cugeo-raster native library was built without CUDA"
            )
        if context is None:
            context = cuda_driver.current_context(cuda_driver.driver)
        destination_pixels = plan._destination_dimensions[0] * plan._destination_dimensions[1]
        if maximum_pixels is None:
            maximum_pixels = destination_pixels
        maximum_pixels = operator.index(maximum_pixels)
        if maximum_pixels <= 0 or maximum_pixels > destination_pixels:
            raise ValueError("maximum_pixels must fit the nonempty destination")
        self._plan = plan
        self.maximum_pixels = maximum_pixels
        self._prepared = ct.c_void_p()
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_reproject_prepare_cuda(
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
                library.cugeo_raster_reproject_prepared_close_v1,
                self._prepared,
                cleanup_error,
            )
            raise

    def memory(self) -> dict[str, Any]:
        """Return native requested workspace and preparation facts without waiting."""
        return _json_call(_lib().cugeo_raster_reproject_prepared_explain, self._prepared)

    def enqueue(
        self,
        source: Any,
        destination: Any,
        status: Any,
        scratch: Any,
        *,
        stream: int | Any = None,
        destination_origin: tuple[int, int] = (0, 0),
        source_validity: Any | None = None,
        destination_validity: Any | None = None,
        producer_handoff: bool = False,
    ) -> CudaReprojectExecution:
        source_raster, source_interface = _cuda_interface(source, writable=False)
        destination_raster, destination_interface = _cuda_interface(
            destination, writable=True
        )
        if (
            (source_raster.height, source_raster.width, source_raster.bands)
            != self._plan._source_dimensions
            or destination_raster.bands != self._plan._destination_dimensions[2]
            or source_raster.dtype != _DTYPES[str(self._plan.dtype)]
            or destination_raster.dtype != _DTYPES[str(self._plan.dtype)]
        ):
            raise ValueError("device raster shape or dtype does not match the plan")
        pixel_count = destination_raster.width * destination_raster.height
        if pixel_count > self.maximum_pixels:
            raise ValueError(
                f"destination tile has {pixel_count} pixels but prepared capacity is "
                f"{self.maximum_pixels}"
            )
        status, status_pointer, _, status_interface = _device_byte_buffer_info(
            status, pixel_count, "status"
        )
        required_scratch = self._plan.cuda_scratch_bytes(
            (destination_raster.height, destination_raster.width)
        )
        scratch, scratch_pointer, _, scratch_interface = _device_byte_buffer_info(
            scratch, required_scratch, "scratch"
        )
        source_pointer = 0
        source_validity_interface = None
        if source_validity is not None:
            (
                source_validity,
                source_pointer,
                _,
                source_validity_interface,
            ) = _device_byte_buffer_info(
                source_validity,
                (source_raster.width * source_raster.height + 7) // 8,
                "source_validity",
                writable=False,
            )
        destination_pointer = 0
        destination_validity_interface = None
        if destination_validity is not None:
            (
                destination_validity,
                destination_pointer,
                _,
                destination_validity_interface,
            ) = _device_byte_buffer_info(
                destination_validity,
                (pixel_count + 7) // 8,
                "destination_validity",
            )
        stream_value, stream = _cuda_stream(stream, "CUDA reprojection")
        interfaces = [
            (source_interface, "source"),
            (destination_interface, "destination"),
            (status_interface, "status"),
            (scratch_interface, "scratch"),
        ]
        if source_validity_interface is not None:
            interfaces.append((source_validity_interface, "source_validity"))
        if destination_validity_interface is not None:
            interfaces.append((destination_validity_interface, "destination_validity"))
        dependencies = cuda_driver.handoff(interfaces, stream_value) if producer_handoff else ()
        if not producer_handoff:
            for interface, name in interfaces:
                _require_cuda_array_ready(interface, stream_value, name)
        io = _WarpIo(
            ct.sizeof(_WarpIo),
            0,
            source_raster,
            destination_raster,
            ct.cast(source_pointer, ct.POINTER(ct.c_uint8)),
            0
            if source_validity is None
            else (source_raster.width * source_raster.height + 7) // 8,
            ct.cast(destination_pointer, ct.POINTER(ct.c_uint8)),
            0 if destination_validity is None else (pixel_count + 7) // 8,
            ct.cast(status_pointer, ct.POINTER(ct.c_uint8)),
            pixel_count,
            destination_origin[0],
            destination_origin[1],
        )
        execution_owner = CudaReprojectExecution(
            ct.c_void_p(),
            (
                source,
                destination,
                status,
                destination_validity,
                source_validity,
                scratch,
                self,
                stream,
                dependencies,
            ),
        )
        error = _error()
        cleanup_error = _error()
        library = _lib()
        try:
            _check(
                library.cugeo_raster_reproject_cuda_enqueue(
                    self._prepared,
                    ct.byref(io),
                    scratch_pointer,
                    required_scratch,
                    stream_value,
                    ct.byref(execution_owner._execution),
                    ct.byref(error),
                ),
                error,
            )
            return execution_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_reproject_execution_close_v1,
                execution_owner._execution,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _REPROJECT_PREPARED_LIFECYCLE.close(
            self, _lib().cugeo_raster_reproject_prepared_close_v1, _error, _check
        )

    def __del__(self, _abort: Any = _abort_process) -> None:
        _REPROJECT_PREPARED_LIFECYCLE.finalize(self, _abort)



for _compatibility_class in (Reproject, CudaReprojectExecution, CudaReproject):
    _compatibility_class.__module__ = "cugeo.raster._core"
del _compatibility_class
