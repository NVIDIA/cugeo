# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Affine and CRS warp operation lifecycles."""

from __future__ import annotations

import ctypes as ct
from typing import Any, Sequence
from .._affine import Affine, to_native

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
from .._ffi.errors import CugeoRasterError, UnsupportedError
from .._ffi.errors import operation_context, WarpOptionsError
from .._ffi.facade import (
    capabilities,
    check as _check,
    library as _lib,
    symbol as _facade_symbol,
)
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import (
    _DTYPES,
    _Grid,
    _ReprojectOptions,
    _WarpIo,
    _WarpOptions,
)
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
_AFFINE_PLAN_LIFECYCLE = HandleLifecycle("_plan")
_AFFINE_PREPARED_LIFECYCLE = HandleLifecycle("_prepared")

class AffineWarp:
    """Prepared destination-to-source affine warp with frozen pixel semantics."""

    @operation_context("warp.options", invalid=WarpOptionsError)
    def __init__(
        self,
        source_shape: Sequence[int],
        destination_shape: Sequence[int],
        dtype: Any,
        destination_to_source: Affine,
        *,
        resampling: Resampling = Resampling.nearest,
        source_nodata: float | None = None,
        output_fill: float = 0,
        nodata_policy: int = 0,
        invalid_output_policy: int = 0,
    ) -> None:
        import numpy as np

        resampling = admit(resampling, "affine warp")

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
        coefficients = to_native(destination_to_source, "destination_to_source")
        options = _WarpOptions(
            ct.sizeof(_WarpOptions),
            source_width,
            source_height,
            destination_width,
            destination_height,
            source_bands,
            _DTYPES[str(dtype)],
            imagery_id(resampling),
            (ct.c_double * 6)(*coefficients),
            source_nodata is not None,
            0,
            0 if source_nodata is None else source_nodata,
            output_fill,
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
        self.dtype = dtype
        self.destination_to_source = destination_to_source
        self.resampling = resampling
        self.source_nodata = source_nodata
        self.output_fill = output_fill
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_plan_create(
                    ct.byref(options), ct.byref(self._plan), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_plan_close_v1,
                self._plan,
                cleanup_error,
            )
            raise

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_plan_explain, self._plan)

    def tiles(
        self,
        *,
        preferred_shape: tuple[int, int] = (1024, 1024),
        device_budget_bytes: int,
    ) -> dict[str, Any]:
        height, width = preferred_shape
        return _json_call(
            _lib().cugeo_raster_plan_tiles,
            self._plan,
            width,
            height,
            device_budget_bytes,
        )

    def prepare_cuda(self, context: int | None = None, *, stream=None) -> "CudaWarp":
        return CudaWarp(self, context=context)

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
            _lib().cugeo_raster_warp_host_with_receipt_v1, self._plan, io
        )
        validity = unpack_validity(output_bits, status.shape)
        if return_status:
            result = (destination, validity, status)
            return (*result, receipt) if return_receipt else result
        if return_receipt:
            return destination, receipt
        return destination

    def close(self) -> None:
        _AFFINE_PLAN_LIFECYCLE.close(
            self, _lib().cugeo_raster_plan_close_v1, _error, _check
        )

    def __del__(self, _abort: Any = _abort_process) -> None:
        _AFFINE_PLAN_LIFECYCLE.finalize(self, _abort)


class CudaExecution:
    """An asynchronous warp that retains every foreign allocation owner."""

    def __init__(self, handle: ct.c_void_p, owners: tuple[Any, ...]) -> None:
        self._execution = handle
        self._owners = owners

    def query(self) -> bool:
        return _CUDA_EXECUTION_LIFECYCLE.query(
            self,
            _lib().cugeo_raster_execution_query,
            _error,
            _check,
        )

    @property
    def compute_receipt(self) -> ComputeReceipt:
        if not self._execution:
            raise CugeoRasterError("CUDA warp execution is closed")
        return _compute_receipt(_lib().cugeo_raster_execution_receipt_v1, self._execution)

    def wait(self) -> tuple[Any, Any, Any]:
        _CUDA_EXECUTION_LIFECYCLE.wait(
            self, _lib().cugeo_raster_execution_wait, _error, _check
        )
        return self._owners[1], self._owners[3], self._owners[2]

    def close(self) -> None:
        _CUDA_EXECUTION_LIFECYCLE.close(
            self, _lib().cugeo_raster_execution_close_v1, _error, _check
        )

    def __enter__(self) -> "CudaExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _CUDA_EXECUTION_LIFECYCLE.finalize(self, _abort)


from .reproject import CudaReproject, CudaReprojectExecution, Reproject
class CudaWarp:
    """A plan prepared for the CUDA context current on the calling thread."""

    def __init__(self, plan: AffineWarp, *, context: int | None = None) -> None:
        if not capabilities()["cuda"] or not hasattr(_lib(), "cugeo_raster_prepare_cuda"):
            raise UnsupportedError(
                "this cugeo-raster native library was built without CUDA"
            )
        if context is None:
            context = cuda_driver.current_context(cuda_driver.driver)
        self._plan = plan
        self._prepared = ct.c_void_p()
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_prepare_cuda(
                    plan._plan, context, ct.byref(self._prepared), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_prepared_close_v1,
                self._prepared,
                cleanup_error,
            )
            raise

    def enqueue(
        self,
        source: Any,
        destination: Any,
        status: Any,
        *,
        stream: int | Any = None,
        destination_origin: tuple[int, int] = (0, 0),
        source_validity: Any | None = None,
        destination_validity: Any | None = None,
        producer_handoff: bool = False,
    ) -> CudaExecution:
        source_raster, source_interface = _cuda_interface(source, writable=False)
        destination_raster, destination_interface = _cuda_interface(
            destination, writable=True
        )
        if (
            (source_raster.height, source_raster.width, source_raster.bands)
            != self._plan._source_dimensions
            or (destination_raster.bands != self._plan._destination_dimensions[2])
            or source_raster.dtype != _DTYPES[str(self._plan.dtype)]
            or destination_raster.dtype != _DTYPES[str(self._plan.dtype)]
        ):
            raise ValueError("device raster shape or dtype does not match the plan")
        pixel_count = destination_raster.width * destination_raster.height
        status, status_pointer, _, status_interface = _device_byte_buffer_info(
            status, pixel_count, "status"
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
        stream_value, stream = _cuda_stream(stream, "CUDA affine warp")
        interfaces = [
            (source_interface, "source"),
            (destination_interface, "destination"),
            (status_interface, "status"),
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
        execution_owner = _facade_symbol("CudaExecution")(
            ct.c_void_p(),
            (
                source,
                destination,
                status,
                destination_validity,
                source_validity,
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
                library.cugeo_raster_warp_cuda_enqueue(
                    self._prepared,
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
                library.cugeo_raster_execution_close_v1,
                execution_owner._execution,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _AFFINE_PREPARED_LIFECYCLE.close(
            self, _lib().cugeo_raster_prepared_close_v1, _error, _check
        )

    def __del__(self, _abort: Any = _abort_process) -> None:
        _AFFINE_PREPARED_LIFECYCLE.finalize(self, _abort)



for _compatibility_class in (
    AffineWarp,
    CudaExecution,
    CudaWarp,
):
    _compatibility_class.__module__ = "cugeo.raster._core"
del _compatibility_class
