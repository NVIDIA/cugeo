# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File orthorectification plans and their host buffers and cancellation."""

from __future__ import annotations

import ctypes as ct
import operator
import os
from collections.abc import Mapping
from typing import Any

from .._ffi.arrays import (
    _cuda_interface,
    _device_byte_buffer_info,
    _cuda_stream,
    _packed_host_array,
    _raster,
    _require_cuda_array_ready,
    _typed_pointer,
)
from .._ffi.errors import (
    CugeoRasterError,
    OrthorectifyFileError,
    UnsupportedError,
    native_failure,
)
from .._ffi.facade import check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import (
    _DTYPES,
    _Error,
    _OrthorectFileOptionsV1,
    _OrthorectFileOutputV1,
    _OrthorectCudaFileArenaV1,
)
from .io import RasterSource
from .._core import _error, _json_call
from .ortho_cuda import _current_cuda_context
from .ortho_host import Orthorectify, OrthorectifyResult, _host_output_shape


_HOST_BUFFERS_LIFECYCLE = HandleLifecycle("_buffers")
_ORTHORECT_CANCELLATION_LIFECYCLE = HandleLifecycle("_cancellation")
_FILE_EXECUTION_LIFECYCLE = HandleLifecycle(
    "_execution", retained=(("_owners", ()),)
)
_FILE_PLAN_LIFECYCLE = HandleLifecycle("_file_plan")
_FILE_DECODERS = {
    "native-tiff": 1,
    "nvtiff": 2,
    "nvimagecodec": 3,
}
_ORTHORECT_COMPUTE = {"host": 1, "cuda": 2}
_ORTHORECT_BUFFER_POLICIES = {
    "library-reusable": 1,
    "caller-reusable": 2,
}


def _file_source_path(
    value: os.PathLike[str] | str | "RasterSource",
) -> tuple[str, Any]:
    if isinstance(value, RasterSource):
        if not value._source:
            raise ValueError("RasterSource is closed")
        return os.fsdecode(value.path), value
    try:
        path = os.fsdecode(os.fspath(value))
    except TypeError as error:
        raise TypeError("file source must be a path or open RasterSource") from error
    if not path:
        raise ValueError("file path must not be empty")
    return path, value


class OrthorectifyHostBuffers:
    """Reusable native host workspace for caller-reusable file plans."""

    def __init__(self) -> None:
        self._buffers = ct.c_void_p()
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_orthorect_host_buffers_create(
                    ct.byref(self._buffers), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_host_buffers_close_v1,
                self._buffers,
                cleanup_error,
            )
            raise

    @property
    def retained_bytes(self) -> int:
        if not self._buffers:
            return 0
        value = ct.c_size_t()
        error = _error()
        _check(
            _lib().cugeo_raster_orthorect_host_buffers_retained_bytes(
                self._buffers, ct.byref(value), ct.byref(error)
            ),
            error,
        )
        return value.value

    def close(self) -> None:
        _HOST_BUFFERS_LIFECYCLE.close(
            self, _lib().cugeo_raster_orthorect_host_buffers_close_v1, _error, _check
        )

    def __enter__(self) -> "OrthorectifyHostBuffers":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _HOST_BUFFERS_LIFECYCLE.finalize(self, _abort)


class OrthorectifyCancellation:
    """Thread-safe cooperative cancellation token for later file tiles."""

    def __init__(self) -> None:
        self._cancellation = ct.c_void_p()
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_orthorect_cancellation_create(
                    ct.byref(self._cancellation), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_cancellation_close_v1,
                self._cancellation,
                cleanup_error,
            )
            raise

    def cancel(self) -> None:
        if self._cancellation:
            _lib().cugeo_raster_orthorect_cancellation_cancel(self._cancellation)

    def close(self) -> None:
        _ORTHORECT_CANCELLATION_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_orthorect_cancellation_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "OrthorectifyCancellation":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _ORTHORECT_CANCELLATION_LIFECYCLE.finalize(self, _abort)


class OrthorectifyFileExecution:
    """Completed synchronous host-file execution and its machine-readable receipt."""

    def __init__(
        self,
        handle: ct.c_void_p,
        result: OrthorectifyResult,
        owners: tuple[Any, ...],
    ) -> None:
        self._execution = handle
        self.result = result
        self._owners = owners

    @property
    def data(self) -> Any:
        return self.result.data

    @property
    def validity(self) -> Any:
        return self.result.validity

    @property
    def status(self) -> Any:
        return self.result.status

    @property
    def receipt(self) -> dict[str, Any]:
        return self.result.receipt

    def query(self) -> bool:
        return True

    def wait(self) -> OrthorectifyResult:
        return self.result

    def close(self) -> None:
        _FILE_EXECUTION_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_orthorect_file_execution_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "OrthorectifyFileExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _FILE_EXECUTION_LIFECYCLE.finalize(self, _abort)


def _file_execution_failure(
    code: int,
    error: _Error,
    receipt: dict[str, Any],
) -> CugeoRasterError:
    """Preserve the partial receipt and established capability/resource cause."""
    return native_failure(
        code, error, lambda message: OrthorectifyFileError(message, receipt)
    )


class OrthorectifyFilePlan:
    """Bounded, explicitly routed host-file orthorectification convenience."""

    def __init__(
        self,
        plan: Orthorectify,
        image: os.PathLike[str] | str | RasterSource,
        dem: os.PathLike[str] | str | RasterSource,
        *,
        budget_bytes: int,
        backend_policy: Mapping[str, str],
        preferred_shape: tuple[int, int] = (1024, 1024),
        minimum_shape: tuple[int, int] = (64, 64),
        image_index: int = 0,
        dem_image_index: int = 0,
        buffer_policy: str = "library-reusable",
    ) -> None:
        if not isinstance(plan, Orthorectify) or not plan._plan:
            raise TypeError("plan must be an open Orthorectify")
        budget_bytes = operator.index(budget_bytes)
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be positive")
        if not isinstance(backend_policy, Mapping):
            raise TypeError("backend_policy must explicitly name every file backend")
        required = {"dem_decoder", "image_decoder", "geometry", "sampler"}
        if set(backend_policy) != required:
            raise ValueError(
                "backend_policy must contain exactly dem_decoder, image_decoder, "
                "geometry, and sampler"
            )
        try:
            dem_decoder = _FILE_DECODERS[backend_policy["dem_decoder"]]
            image_decoder = _FILE_DECODERS[backend_policy["image_decoder"]]
            geometry_backend = _ORTHORECT_COMPUTE[backend_policy["geometry"]]
            sampler_backend = _ORTHORECT_COMPUTE[backend_policy["sampler"]]
        except KeyError as error:
            raise UnsupportedError(f"unknown file backend {error.args[0]!r}") from error
        try:
            buffers = _ORTHORECT_BUFFER_POLICIES[buffer_policy]
        except KeyError as error:
            raise UnsupportedError(
                f"unknown buffer policy {buffer_policy!r}"
            ) from error
        preferred_height, preferred_width = (
            operator.index(value) for value in preferred_shape
        )
        minimum_height, minimum_width = (
            operator.index(value) for value in minimum_shape
        )
        if (
            min(
                preferred_height,
                preferred_width,
                minimum_height,
                minimum_width,
            )
            <= 0
        ):
            raise ValueError("preferred_shape and minimum_shape must be positive")
        image_index = operator.index(image_index)
        dem_image_index = operator.index(dem_image_index)
        if image_index < 0 or dem_image_index < 0:
            raise ValueError("image indices must be nonnegative")
        image_path, image_owner = _file_source_path(image)
        dem_path, dem_owner = _file_source_path(dem)
        options = _OrthorectFileOptionsV1(
            ct.sizeof(_OrthorectFileOptionsV1),
            0,
            image_index,
            dem_image_index,
            preferred_width,
            preferred_height,
            minimum_width,
            minimum_height,
            budget_bytes,
            dem_decoder,
            image_decoder,
            geometry_backend,
            sampler_backend,
            (
                2
                if geometry_backend == _ORTHORECT_COMPUTE["cuda"]
                and sampler_backend == _ORTHORECT_COMPUTE["cuda"]
                else 1
            ),
            buffers,
            (ct.c_uint64 * 5)(),
        )
        self._file_plan = ct.c_void_p()
        self.plan = plan
        self.image = image_owner
        self.dem = dem_owner
        self.image_path = image_path
        self.dem_path = dem_path
        self.backend_policy = dict(backend_policy)
        self.buffer_policy = buffer_policy
        self.budget_bytes = budget_bytes
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_orthorect_file_plan_open(
                    plan._plan,
                    os.fsencode(image_path),
                    os.fsencode(dem_path),
                    ct.byref(options),
                    ct.byref(self._file_plan),
                    ct.byref(error),
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_file_plan_close_v1,
                self._file_plan,
                cleanup_error,
            )
            raise

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_orthorect_file_plan_explain, self._file_plan)

    def execute_host(
        self,
        destination: Any | None = None,
        *,
        destination_validity: Any | None = None,
        status: Any | None = None,
        cancellation: OrthorectifyCancellation | None = None,
        buffers: OrthorectifyHostBuffers | None = None,
    ) -> OrthorectifyFileExecution:
        import numpy as np

        if not self._file_plan:
            raise CugeoRasterError("orthorectification file plan is closed")
        if (
            self.backend_policy["geometry"] != "host"
            or self.backend_policy["sampler"] != "host"
        ):
            raise UnsupportedError(
                "execute_host requires explicit host geometry and sampler; no fallback was attempted"
            )
        if destination is None:
            destination = np.empty(
                self.plan.destination_shape, dtype=self.plan.dtype
            )
        if not isinstance(destination, np.ndarray):
            raise TypeError("destination must be a NumPy array")
        raster = _raster(destination, writable=True)
        if (
            raster.height,
            raster.width,
            raster.bands,
            raster.dtype,
        ) != (
            *self.plan._destination_dimensions,
            _DTYPES[str(self.plan.dtype)],
        ):
            raise ValueError("file destination shape or dtype does not match the plan")
        pixels = raster.width * raster.height
        if destination_validity is None:
            destination_validity = np.zeros((pixels + 7) // 8, dtype=np.uint8)
        else:
            destination_validity = _packed_host_array(
                destination_validity,
                "uint8",
                (pixels + 7) // 8,
                "destination_validity",
                writable=True,
            )
        if status is None:
            status = np.empty(self.plan._destination_dimensions[:2], dtype=np.uint8)
        status = _packed_host_array(status, "uint8", pixels, "status", writable=True)
        if cancellation is not None and (
            not isinstance(cancellation, OrthorectifyCancellation)
            or not cancellation._cancellation
        ):
            raise TypeError("cancellation must be an open OrthorectifyCancellation")
        if buffers is not None and (
            not isinstance(buffers, OrthorectifyHostBuffers) or not buffers._buffers
        ):
            raise TypeError("buffers must be an open OrthorectifyHostBuffers")
        output = _OrthorectFileOutputV1()
        output.abi_size = ct.sizeof(_OrthorectFileOutputV1)
        output.destination = raster
        output.destination_validity = _typed_pointer(destination_validity, ct.c_uint8)
        output.destination_validity_bytes = destination_validity.nbytes
        output.status = _typed_pointer(status, ct.c_uint8)
        output.status_bytes = status.nbytes
        receipt: dict[str, Any] = {}
        result = OrthorectifyResult(
            destination,
            destination_validity,
            status,
            receipt,
        )
        execution_owner = OrthorectifyFileExecution(
            ct.c_void_p(),
            result,
            (self, destination, destination_validity, status, cancellation, buffers),
        )
        error = _error()
        library = _lib()
        try:
            code = library.cugeo_raster_orthorect_file_execute_host(
                self._file_plan,
                ct.byref(output),
                None if cancellation is None else cancellation._cancellation,
                None if buffers is None else buffers._buffers,
                ct.byref(execution_owner._execution),
                ct.byref(error),
            )
            if execution_owner._execution:
                receipt.update(
                    _json_call(
                        library.cugeo_raster_orthorect_file_execution_receipt,
                        execution_owner._execution,
                    )
                )
            if code != 0:
                raise _file_execution_failure(code, error, receipt)
            return execution_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_file_execution_close_v1,
                execution_owner._execution,
                error,
            )
            raise

    execute = execute_host

    def execute_cuda(
        self,
        destination: Any,
        *,
        stream: int | Any = None,
        arena: Mapping[str, Any],
        context: int | None = None,
        maximum_pixels: int | None = None,
        destination_validity: Any | None = None,
        status: Any | None = None,
        cancellation: OrthorectifyCancellation | None = None,
    ) -> OrthorectifyFileExecution:
        """Synchronously execute the explicit CUDA file route.

        ``destination`` and all five byte buffers in ``arena`` remain
        caller-owned.  The call drains only ``stream`` before returning; the
        returned owner retains every Python allocation until it is closed.
        """
        import numpy as np

        if not self._file_plan:
            raise CugeoRasterError("orthorectification file plan is closed")
        if (
            self.backend_policy["geometry"] != "cuda"
            or self.backend_policy["sampler"] != "cuda"
        ):
            raise UnsupportedError(
                "execute_cuda requires explicit CUDA geometry and sampler; no fallback was attempted"
            )
        raster, destination_interface = _cuda_interface(destination, writable=True)
        if (
            raster.height,
            raster.width,
            raster.bands,
            raster.dtype,
        ) != (
            *self.plan._destination_dimensions,
            _DTYPES[str(self.plan.dtype)],
        ):
            raise ValueError("CUDA file destination shape or dtype does not match the plan")
        stream_value, stream = _cuda_stream(stream, "CUDA file orthorectification")
        _require_cuda_array_ready(
            destination_interface, stream_value, "CUDA orthorectification destination"
        )
        context_value = _current_cuda_context() if context is None else operator.index(context)
        if context_value <= 0:
            raise ValueError("context must be a nonzero CUDA context handle")
        if not isinstance(arena, Mapping):
            raise TypeError("arena must map terrain, scratch, image, status, and validity")
        required = {"terrain", "scratch", "image", "status", "validity"}
        if set(arena) != required:
            raise ValueError(
                "arena must contain exactly terrain, scratch, image, status, and validity"
            )
        arena_values: dict[str, tuple[Any, int, int, dict[str, Any]]] = {}
        for name in sorted(required):
            value = _device_byte_buffer_info(arena[name], 1, f"arena {name}")
            _require_cuda_array_ready(value[3], stream_value, f"arena {name}")
            arena_values[name] = value
        pixels = raster.width * raster.height
        if destination_validity is None:
            destination_validity = np.zeros((pixels + 7) // 8, dtype=np.uint8)
        else:
            destination_validity = _packed_host_array(
                destination_validity,
                "uint8",
                (pixels + 7) // 8,
                "destination_validity",
                writable=True,
            )
        if status is None:
            status = np.empty(self.plan._destination_dimensions[:2], dtype=np.uint8)
        status = _packed_host_array(status, "uint8", pixels, "status", writable=True)
        if cancellation is not None and (
            not isinstance(cancellation, OrthorectifyCancellation)
            or not cancellation._cancellation
        ):
            raise TypeError("cancellation must be an open OrthorectifyCancellation")
        if maximum_pixels is None:
            maximum_pixels = self.plan._destination_dimensions[0] * self.plan._destination_dimensions[1]
        maximum_pixels = operator.index(maximum_pixels)
        if maximum_pixels <= 0:
            raise ValueError("maximum_pixels must be positive")
        native_arena = _OrthorectCudaFileArenaV1()
        native_arena.abi_size = ct.sizeof(_OrthorectCudaFileArenaV1)
        for name in required:
            _, pointer, extent, _ = arena_values[name]
            if name in ("status", "validity"):
                setattr(
                    native_arena,
                    name,
                    ct.cast(ct.c_void_p(pointer), ct.POINTER(ct.c_uint8)),
                )
            else:
                setattr(native_arena, name, pointer)
            setattr(native_arena, f"{name}_extent_bytes", extent)
        output = _OrthorectFileOutputV1()
        output.abi_size = ct.sizeof(_OrthorectFileOutputV1)
        output.destination = raster
        output.destination_validity = _typed_pointer(destination_validity, ct.c_uint8)
        output.destination_validity_bytes = destination_validity.nbytes
        output.status = _typed_pointer(status, ct.c_uint8)
        output.status_bytes = status.nbytes
        receipt: dict[str, Any] = {}
        result = OrthorectifyResult(destination, destination_validity, status, receipt)
        owners = tuple(value[0] for value in arena_values.values())
        execution_owner = OrthorectifyFileExecution(
            ct.c_void_p(),
            result,
            (
                self,
                destination,
                destination_validity,
                status,
                stream,
                *owners,
                cancellation,
            ),
        )
        error = _error()
        library = _lib()
        try:
            code = library.cugeo_raster_orthorect_file_execute_cuda(
                self._file_plan,
                context_value,
                stream_value,
                maximum_pixels,
                ct.byref(native_arena),
                ct.byref(output),
                None if cancellation is None else cancellation._cancellation,
                ct.byref(execution_owner._execution),
                ct.byref(error),
            )
            if execution_owner._execution:
                receipt.update(
                    _json_call(
                        library.cugeo_raster_orthorect_file_execution_receipt,
                        execution_owner._execution,
                    )
                )
            if code != 0:
                raise _file_execution_failure(code, error, receipt)
            return execution_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_file_execution_close_v1,
                execution_owner._execution,
                error,
            )
            raise

    def close(self) -> None:
        _FILE_PLAN_LIFECYCLE.close(
            self, _lib().cugeo_raster_orthorect_file_plan_close_v1, _error, _check
        )

    def __enter__(self) -> "OrthorectifyFilePlan":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _FILE_PLAN_LIFECYCLE.finalize(self, _abort)
