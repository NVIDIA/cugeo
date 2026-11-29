# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin CUDA Array Interface binding for cugeo-raster temporal composition.

The reusable incremental session is the primary API. This module never copies
or allocates device arrays: callers provide state, candidates, and outputs.
"""

from __future__ import annotations

import ctypes as ct
import operator
import os
from typing import Any, NamedTuple, Sequence

from . import _core
from ._ffi import cuda_driver
from ._ffi.arrays import _image_strides, _normalize_shape, _unmasked_cuda_interface
from ._ffi.lifecycle import HandleLifecycle


_abort_process = os.abort
_PREPARED_LIFECYCLE = HandleLifecycle("_prepared")
_SESSION_LIFECYCLE = HandleLifecycle("_session")
_EXECUTION_LIFECYCLE = HandleLifecycle("_execution")


class _CudaTileV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("x", ct.c_size_t),
        ("y", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CudaLayoutV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("state_bytes", ct.c_size_t),
        ("state_alignment", ct.c_size_t),
        ("scratch_bytes", ct.c_size_t),
        ("scratch_alignment", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CudaBeginV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("tile", _CudaTileV1),
        ("state", ct.c_size_t),
        ("state_bytes", ct.c_size_t),
        ("scratch", ct.c_size_t),
        ("scratch_bytes", ct.c_size_t),
        ("stream", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CudaCandidateV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("values", ct.c_size_t),
        ("values_bytes", ct.c_size_t),
        ("value_row_stride_bytes", ct.c_size_t),
        ("value_pixel_stride_bytes", ct.c_size_t),
        ("value_band_stride_bytes", ct.c_size_t),
        ("validity", ct.c_size_t),
        ("validity_bytes", ct.c_size_t),
        ("status", ct.c_size_t),
        ("status_bytes", ct.c_size_t),
        ("key", ct.c_size_t),
        ("key_bytes", ct.c_size_t),
        ("key_row_stride_bytes", ct.c_size_t),
        ("key_pixel_stride_bytes", ct.c_size_t),
        ("qa_class", ct.c_size_t),
        ("qa_class_bytes", ct.c_size_t),
        ("qa_row_stride_bytes", ct.c_size_t),
        ("qa_pixel_stride_bytes", ct.c_size_t),
        ("score", ct.c_size_t),
        ("score_bytes", ct.c_size_t),
        ("score_row_stride_bytes", ct.c_size_t),
        ("score_pixel_stride_bytes", ct.c_size_t),
        ("metric", ct.c_size_t),
        ("metric_bytes", ct.c_size_t),
        ("metric_row_stride_bytes", ct.c_size_t),
        ("metric_pixel_stride_bytes", ct.c_size_t),
        ("scene_id", ct.c_uint64),
        ("timestamp", ct.c_int64),
        ("scene_ordinal", ct.c_uint64),
        ("has_replay_digest", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("replay_digest", ct.c_uint64 * 4),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CudaOutputV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("destination", ct.c_size_t),
        ("destination_bytes", ct.c_size_t),
        ("destination_row_stride_bytes", ct.c_size_t),
        ("destination_pixel_stride_bytes", ct.c_size_t),
        ("destination_band_stride_bytes", ct.c_size_t),
        ("validity", ct.c_size_t),
        ("validity_bytes", ct.c_size_t),
        ("status", ct.c_size_t),
        ("status_bytes", ct.c_size_t),
        ("count", ct.c_size_t),
        ("count_bytes", ct.c_size_t),
        ("scene_id", ct.c_size_t),
        ("scene_id_bytes", ct.c_size_t),
        ("timestamp", ct.c_size_t),
        ("timestamp_bytes", ct.c_size_t),
        ("scene_ordinal", ct.c_size_t),
        ("scene_ordinal_bytes", ct.c_size_t),
        ("selected_key", ct.c_size_t),
        ("selected_key_bytes", ct.c_size_t),
        ("uncertainty", ct.c_size_t),
        ("uncertainty_bytes", ct.c_size_t),
        ("uncertainty_row_stride_bytes", ct.c_size_t),
        ("uncertainty_pixel_stride_bytes", ct.c_size_t),
        ("uncertainty_band_stride_bytes", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _CudaStatusV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("lifecycle", ct.c_uint32),
        ("reserved0", ct.c_uint32),
        ("current_pass", ct.c_size_t),
        ("required_passes", ct.c_size_t),
        ("accumulated_candidates", ct.c_size_t),
        ("completed_passes", ct.c_size_t),
        ("candidate_submissions", ct.c_uint64),
        ("reserved", ct.c_uint64 * 3),
    ]


if ct.sizeof(ct.c_size_t) == 8:
    _EXPECTED_SIZES = {
        _CudaTileV1: 72,
        _CudaLayoutV1: 72,
        _CudaBeginV1: 152,
        _CudaCandidateV1: 304,
        _CudaOutputV1: 232,
        _CudaStatusV1: 80,
    }
    for _descriptor, _expected in _EXPECTED_SIZES.items():
        if ct.sizeof(_descriptor) != _expected:
            raise ImportError(
                f"{_descriptor.__name__} has size {ct.sizeof(_descriptor)}, expected {_expected}"
            )


_SYMBOLS = (
    "cugeo_raster_composite_prepare_cuda",
    "cugeo_raster_composite_prepared_release",
    "cugeo_raster_composite_prepared_close_v1",
    "cugeo_raster_composite_cuda_state_layout",
    "cugeo_raster_composite_cuda_begin",
    "cugeo_raster_composite_cuda_session_accumulate",
    "cugeo_raster_composite_cuda_next_pass",
    "cugeo_raster_composite_cuda_session_finalize",
    "cugeo_raster_composite_cuda_session_status",
    "cugeo_raster_composite_cuda_session_compute_receipt_v2",
    "cugeo_raster_composite_cuda_cancel",
    "cugeo_raster_composite_cuda_session_release",
    "cugeo_raster_composite_cuda_session_close_v1",
    "cugeo_raster_composite_execution_query",
    "cugeo_raster_composite_execution_wait",
    "cugeo_raster_composite_execution_compute_receipt_v2",
    "cugeo_raster_composite_execution_release",
    "cugeo_raster_composite_execution_close_v1",
)


def _native_library() -> Any:
    return _core._lib()


def _library() -> Any:
    library = _native_library()
    missing = [name for name in _SYMBOLS if not hasattr(library, name)]
    if missing:
        raise _core.UnsupportedError(
            "native library does not expose the temporal-composite CUDA ABI"
        )
    if getattr(library, "_cugeo_raster_composite_cuda_v1_bound", False) is True:
        return library
    error_pointer = ct.POINTER(_core._Error)
    library.cugeo_raster_composite_prepare_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        error_pointer,
    ]
    library.cugeo_raster_composite_prepare_cuda.restype = ct.c_uint32
    library.cugeo_raster_composite_prepared_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_composite_prepared_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_composite_prepared_close_v1.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_state_layout.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CudaTileV1),
        ct.POINTER(_CudaLayoutV1),
        error_pointer,
    ]
    library.cugeo_raster_composite_cuda_state_layout.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_begin.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CudaBeginV1),
        ct.POINTER(ct.c_void_p),
        error_pointer,
    ]
    library.cugeo_raster_composite_cuda_begin.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_session_accumulate.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CudaCandidateV1),
        error_pointer,
    ]
    library.cugeo_raster_composite_cuda_session_accumulate.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_next_pass.argtypes = [ct.c_void_p, error_pointer]
    library.cugeo_raster_composite_cuda_next_pass.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_session_finalize.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CudaOutputV1),
        ct.POINTER(ct.c_void_p),
        error_pointer,
    ]
    library.cugeo_raster_composite_cuda_session_finalize.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_session_status.argtypes = [
        ct.c_void_p,
        ct.POINTER(_CudaStatusV1),
        error_pointer,
    ]
    library.cugeo_raster_composite_cuda_session_status.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_session_compute_receipt_v2.argtypes = [
        ct.c_void_p,
        ct.POINTER(_core._CompositeComputeReceiptV2),
        error_pointer,
    ]
    library.cugeo_raster_composite_cuda_session_compute_receipt_v2.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_cancel.argtypes = [ct.c_void_p, error_pointer]
    library.cugeo_raster_composite_cuda_cancel.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_session_release.argtypes = [
        ct.c_void_p,
        error_pointer,
    ]
    library.cugeo_raster_composite_cuda_session_release.restype = ct.c_uint32
    library.cugeo_raster_composite_cuda_session_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_composite_cuda_session_close_v1.restype = ct.c_uint32
    library.cugeo_raster_composite_execution_query.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        error_pointer,
    ]
    library.cugeo_raster_composite_execution_query.restype = ct.c_uint32
    library.cugeo_raster_composite_execution_wait.argtypes = [ct.c_void_p, error_pointer]
    library.cugeo_raster_composite_execution_wait.restype = ct.c_uint32
    library.cugeo_raster_composite_execution_compute_receipt_v2.argtypes = [
        ct.c_void_p,
        ct.POINTER(_core._CompositeComputeReceiptV2),
        error_pointer,
    ]
    library.cugeo_raster_composite_execution_compute_receipt_v2.restype = ct.c_uint32
    library.cugeo_raster_composite_execution_release.argtypes = [
        ct.c_void_p,
        error_pointer,
    ]
    library.cugeo_raster_composite_execution_release.restype = ct.c_uint32
    library.cugeo_raster_composite_execution_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_composite_execution_close_v1.restype = ct.c_uint32
    library._cugeo_raster_composite_cuda_v1_bound = True
    return library


def _check(result: int, error: _core._Error) -> None:
    _core._check_cuda(result, error, "CUDA is unavailable")




def _tile(plan: Any, tile: Sequence[int] | None) -> _CudaTileV1:
    if tile is None:
        height, width, _ = plan._output_dimensions
        values = (0, 0, width, height)
    else:
        if len(tile) != 4:
            raise ValueError("tile must be (x, y, width, height)")
        values = tuple(operator.index(value) for value in tile)
    x, y, width, height = values
    if min(x, y) < 0 or width <= 0 or height <= 0:
        raise ValueError("tile needs a nonnegative origin and positive extent")
    descriptor = _CudaTileV1()
    descriptor.abi_size = ct.sizeof(_CudaTileV1)
    descriptor.x = x
    descriptor.y = y
    descriptor.width = width
    descriptor.height = height
    return descriptor


class _RasterView(NamedTuple):
    owner: Any
    interface: dict[str, Any]
    pointer: int
    extent: int
    row_stride: int
    pixel_stride: int
    band_stride: int
    height: int
    width: int
    bands: int
    dtype: Any


class _ScalarView(NamedTuple):
    owner: Any | None
    interface: dict[str, Any] | None
    pointer: int
    extent: int
    row_stride: int
    pixel_stride: int


def _interface(array: Any, name: str, *, writable: bool) -> tuple[dict[str, Any], int, Any]:
    import numpy as np

    interface = _unmasked_cuda_interface(array, name)
    if not isinstance(interface, dict) or interface.get("version", 0) < 2:
        raise _core.UnsupportedError(
            f"{name} requires CUDA Array Interface version 2 or newer"
        )
    try:
        pointer, read_only = interface["data"]
        dtype = np.dtype(interface["typestr"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{name} has an invalid CUDA Array Interface") from error
    if not pointer:
        raise ValueError(f"{name} device pointer is null")
    if writable and read_only:
        raise ValueError(f"{name} is read-only")
    if not dtype.isnative:
        raise _core.UnsupportedError(f"{name} dtype must be native-endian")
    return interface, int(pointer), dtype


def _raster(array: Any, name: str, *, writable: bool, allowed: set[str]) -> _RasterView:
    interface, pointer, dtype = _interface(array, name, writable=writable)
    if str(dtype) not in allowed:
        raise _core.UnsupportedError(
            f"{name} dtype must be one of {', '.join(sorted(allowed))}"
        )
    shape = tuple(operator.index(value) for value in interface.get("shape", ()))
    height, width, bands = _normalize_shape(shape)
    row_stride, pixel_stride, band_stride = _image_strides(
        shape, interface.get("strides"), dtype.itemsize
    )
    extent = (
        (height - 1) * row_stride
        + (width - 1) * pixel_stride
        + (bands - 1) * band_stride
        + dtype.itemsize
    )
    if extent > ct.c_size_t(-1).value:
        raise OverflowError(f"{name} byte extent exceeds size_t")
    return _RasterView(
        array,
        interface,
        pointer,
        extent,
        row_stride,
        pixel_stride,
        band_stride,
        height,
        width,
        bands,
        dtype,
    )


def _contiguous_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    stride = itemsize
    output = []
    for extent in reversed(shape):
        output.append(stride)
        stride *= extent
    return tuple(reversed(output))


def _linear(
    array: Any | None,
    name: str,
    dtype_name: str,
    elements: int,
    *,
    writable: bool,
    required: bool = False,
    exact: bool = True,
) -> _ScalarView:
    import numpy as np

    if array is None:
        if required:
            raise ValueError(f"{name} is required")
        return _ScalarView(None, None, 0, 0, 0, 0)
    interface, pointer, dtype = _interface(array, name, writable=writable)
    expected = np.dtype(dtype_name)
    if dtype != expected:
        raise ValueError(f"{name} dtype must be {expected}")
    shape = tuple(operator.index(value) for value in interface.get("shape", ()))
    count = 1
    for value in shape:
        if value <= 0:
            raise ValueError(f"{name} dimensions must be positive")
        count *= value
    if (exact and count != elements) or (not exact and count < elements):
        qualifier = "exactly" if exact else "at least"
        raise ValueError(f"{name} must contain {qualifier} {elements} elements")
    strides = interface.get("strides")
    if strides is not None and tuple(strides) != _contiguous_strides(shape, dtype.itemsize):
        raise ValueError(f"{name} must be contiguous")
    return _ScalarView(array, interface, pointer, count * dtype.itemsize, 0, 0)


def _scalar(
    array: Any | None,
    name: str,
    dtype_name: str,
    shape: tuple[int, int],
) -> _ScalarView:
    import numpy as np

    if array is None:
        return _ScalarView(None, None, 0, 0, 0, 0)
    interface, pointer, dtype = _interface(array, name, writable=False)
    expected = np.dtype(dtype_name)
    if dtype != expected:
        raise ValueError(f"{name} dtype must be {expected}")
    actual = tuple(operator.index(value) for value in interface.get("shape", ()))
    pixels = shape[0] * shape[1]
    strides = interface.get("strides")
    if actual == shape:
        if strides is None:
            row_stride = shape[1] * dtype.itemsize
            pixel_stride = dtype.itemsize
        elif len(strides) == 2:
            row_stride, pixel_stride = (operator.index(value) for value in strides)
        else:
            raise ValueError(f"{name} strides do not match rank two")
    elif actual == (pixels,):
        if strides is None:
            pixel_stride = dtype.itemsize
        elif len(strides) == 1:
            (pixel_stride,) = (operator.index(value) for value in strides)
        else:
            raise ValueError(f"{name} strides do not match rank one")
        row_stride = shape[1] * pixel_stride
    else:
        raise ValueError(f"{name} shape must be {shape} or ({pixels},)")
    if min(row_stride, pixel_stride) <= 0:
        raise ValueError(f"{name} requires positive byte strides")
    extent = (shape[0] - 1) * row_stride + (shape[1] - 1) * pixel_stride + dtype.itemsize
    return _ScalarView(array, interface, pointer, extent, row_stride, pixel_stride)


def _u64(value: Any, name: str) -> int:
    value = operator.index(value)
    if value < 0 or value > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{name} is outside uint64")
    return value


def _i64(value: Any, name: str) -> int:
    value = operator.index(value)
    if value < -(1 << 63) or value >= 1 << 63:
        raise ValueError(f"{name} is outside int64")
    return value


def _replay_digest(value: bytes | bytearray | memoryview | Sequence[int] | None) -> tuple[int, ...] | None:
    """Normalize the opaque caller-attested 256-bit replay token.

    A bytes-like value uses native byte order as four consecutive uint64
    words, matching the C descriptor. cugeo-raster compares these words between
    passes; it does not independently hash device memory.
    """

    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) != 32:
            raise ValueError("replay_digest bytes must contain exactly 32 bytes")
        words = (ct.c_uint64 * 4).from_buffer_copy(raw)
        return tuple(int(word) for word in words)
    if len(value) != 4:
        raise ValueError("replay_digest must contain exactly four uint64 words")
    return tuple(_u64(word, "replay digest word") for word in value)


class CompositeCudaOutputs(NamedTuple):
    data: Any
    validity: Any
    status: Any
    count: Any
    scene_id: Any | None
    timestamp: Any | None
    scene_ordinal: Any | None
    selected_key: Any | None
    uncertainty: Any | None


class CompositeCudaPrepared:
    """Immutable composite preparation bound to the current CUDA context."""

    def __init__(self, plan: Any, *, context: int | None = None) -> None:
        if not getattr(plan, "_plan", None):
            raise _core.CugeoRasterError("composite plan is closed")
        if context is None:
            context = cuda_driver.current_context(cuda_driver.driver)
        context = operator.index(context)
        if context <= 0:
            raise ValueError("CUDA context must be non-null")
        self._prepared = ct.c_void_p()
        self.plan = plan
        self.context = context
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            _check(
                library.cugeo_raster_composite_prepare_cuda(
                    plan._plan, context, ct.byref(self._prepared), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_composite_prepared_close_v1,
                self._prepared,
                cleanup_error,
            )
            raise

    def state_layout(self, tile: Sequence[int] | None = None) -> dict[str, int]:
        if not self._prepared:
            raise _core.CugeoRasterError("prepared CUDA composite is closed")
        tile_descriptor = _tile(self.plan, tile)
        layout = _CudaLayoutV1()
        layout.abi_size = ct.sizeof(_CudaLayoutV1)
        error = _core._error()
        _check(
            _library().cugeo_raster_composite_cuda_state_layout(
                self._prepared,
                ct.byref(tile_descriptor),
                ct.byref(layout),
                ct.byref(error),
            ),
            error,
        )
        return {
            "state_bytes": layout.state_bytes,
            "state_alignment": layout.state_alignment,
            "scratch_bytes": layout.scratch_bytes,
            "scratch_alignment": layout.scratch_alignment,
        }

    def begin(
        self,
        state: Any,
        *,
        stream: int | Any = None,
        tile: Sequence[int] | None = None,
        scratch: Any | None = None,
    ) -> "CompositeCudaSession":
        if not self._prepared:
            raise _core.CugeoRasterError("prepared CUDA composite is closed")
        stream_value, stream = _core._cuda_stream(stream)
        tile_descriptor = _tile(self.plan, tile)
        layout = self.state_layout(
            (tile_descriptor.x, tile_descriptor.y, tile_descriptor.width, tile_descriptor.height)
        )
        state_view = _linear(
            state,
            "state",
            "uint8",
            layout["state_bytes"],
            writable=True,
            required=True,
            exact=False,
        )
        if state_view.pointer % layout["state_alignment"]:
            raise ValueError(
                f"state must be aligned to {layout['state_alignment']} bytes"
            )
        _core._require_cuda_array_ready(state_view.interface, stream_value, "state")
        if layout["scratch_bytes"] == 0:
            if scratch is not None:
                raise ValueError("this CUDA composite plan does not use separate scratch")
            scratch_view = _ScalarView(None, None, 0, 0, 0, 0)
        else:
            scratch_view = _linear(
                scratch,
                "scratch",
                "uint8",
                layout["scratch_bytes"],
                writable=True,
                required=True,
                exact=False,
            )
            if scratch_view.pointer % layout["scratch_alignment"]:
                raise ValueError(
                    f"scratch must be aligned to {layout['scratch_alignment']} bytes"
                )
            _core._require_cuda_array_ready(
                scratch_view.interface, stream_value, "scratch"
            )
        descriptor = _CudaBeginV1()
        descriptor.abi_size = ct.sizeof(_CudaBeginV1)
        descriptor.tile = tile_descriptor
        descriptor.state = state_view.pointer
        descriptor.state_bytes = state_view.extent
        descriptor.scratch = scratch_view.pointer
        descriptor.scratch_bytes = scratch_view.extent
        descriptor.stream = stream_value
        session_owner = CompositeCudaSession(
            ct.c_void_p(),
            self,
            tile_descriptor,
            state,
            scratch,
            stream,
            stream_value,
        )
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            result = library.cugeo_raster_composite_cuda_begin(
                self._prepared,
                ct.byref(descriptor),
                ct.byref(session_owner._session),
                ct.byref(error),
            )
            _check(result, error)
            return session_owner
        except BaseException:
            # Native begin now either returns a session owner or proves the
            # exact stream idle; a drain failure terminates in native code.
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_composite_cuda_session_close_v1,
                session_owner._session,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _PREPARED_LIFECYCLE.close(
            self,
            _library().cugeo_raster_composite_prepared_close_v1,
            _core._error,
            _check,
        )

    def __enter__(self) -> "CompositeCudaPrepared":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _PREPARED_LIFECYCLE.finalize(self, _abort)


class CompositeCudaSession:
    """Incremental one-tile CUDA reducer over caller-owned device state."""

    def __init__(
        self,
        handle: ct.c_void_p,
        prepared: CompositeCudaPrepared,
        tile: _CudaTileV1,
        state: Any,
        scratch: Any | None,
        stream_owner: Any,
        stream: int,
    ) -> None:
        self._session = handle
        self.prepared = prepared
        self.plan = prepared.plan
        self.tile = (tile.x, tile.y, tile.width, tile.height)
        self.stream = stream
        self._state = state
        self._scratch = scratch
        self._stream_owner = stream_owner
        self._candidate_owners: dict[int, Any] = {}
        self._next_ordinal = 0
        self._finalized = False

    @property
    def _shape(self) -> tuple[int, int]:
        return (self.tile[3], self.tile[2])

    @property
    def _pixels(self) -> int:
        return self.tile[2] * self.tile[3]

    def _retain(self, *owners: Any) -> None:
        for owner in owners:
            if owner is not None:
                self._candidate_owners.setdefault(id(owner), owner)

    def accumulate(
        self,
        data: Any,
        *,
        validity: Any | None = None,
        status: Any | None = None,
        quality: Any | None = None,
        index: Any | None = None,
        key: Any | None = None,
        qa_class: Any | None = None,
        score: Any | None = None,
        metric: Any | None = None,
        scene_id: int,
        timestamp: Any = 0,
        source_ordinal: int | None = None,
        ordinal: int | None = None,
        replay_digest: bytes | bytearray | memoryview | Sequence[int] | None = None,
    ) -> None:
        """Enqueue one aligned candidate without copying device memory.

        Multipass reducers require a caller-recomputed `replay_digest`. It must
        attest to the exact logical values, validity bits, status bytes, key,
        QA class, score, metric, presence, dtype, dimensions, bands, and
        positive-stride layout after producer completion on every submission.
        This low-level API compares tokens across passes; a stale or forged
        token after device-memory mutation cannot be detected independently.
        Producer work must be ordered before this session stream and the
        described device bytes must remain unchanged until it consumes them.
        """
        if not self._session or self._finalized:
            raise _core.CugeoRasterError("composite CUDA session is closed or finalized")
        values = _raster(
            data,
            "candidate values",
            writable=False,
            allowed={"uint8", "uint16", "float32"},
        )
        expected_dtype = self.plan.dtype
        if (
            (values.height, values.width, values.bands)
            != (self.tile[3], self.tile[2], self.plan._output_dimensions[2])
            or values.dtype != expected_dtype
        ):
            raise ValueError("candidate shape or dtype does not match the composite plan")
        if quality is not None:
            if self.plan.reducer.kind == "best_pixel":
                if score is not None:
                    raise ValueError("quality and score are aliases; supply only one")
                score = quality
            else:
                if key is not None:
                    raise ValueError("quality and key are aliases; supply only one")
                key = quality
        if index is not None:
            if key is not None:
                raise ValueError("index and key are aliases; supply only one")
            key = index
        validity_view = _linear(
            validity,
            "candidate validity",
            "uint8",
            (self._pixels + 7) // 8,
            writable=False,
        )
        status_view = _linear(
            status,
            "candidate status",
            "uint8",
            self._pixels,
            writable=False,
        )
        key_view = _scalar(key, "candidate key", "float64", self._shape)
        qa_view = _scalar(qa_class, "candidate QA class", "uint32", self._shape)
        score_view = _scalar(score, "candidate score", "float64", self._shape)
        metric_view = _scalar(metric, "candidate metric", "float64", self._shape)
        kind = self.plan.reducer.kind
        if kind in {"argmin", "argmax", "maximum_index"} and key is None:
            raise ValueError(f"{kind} requires a scalar key device raster")
        if kind in {"best_pixel", "gap_fill"} and qa_class is None:
            raise ValueError(f"{kind} requires a QA-class device raster")
        if kind == "best_pixel" and (score is None or metric is None):
            raise ValueError("best_pixel requires explicit score and metric device rasters")
        interfaces = (
            (values.interface, "candidate values"),
            (validity_view.interface, "candidate validity"),
            (status_view.interface, "candidate status"),
            (key_view.interface, "candidate key"),
            (qa_view.interface, "candidate QA class"),
            (score_view.interface, "candidate score"),
            (metric_view.interface, "candidate metric"),
        )
        for interface, name in interfaces:
            if interface is not None:
                _core._require_cuda_array_ready(interface, self.stream, name)
        if source_ordinal is not None and ordinal is not None:
            raise ValueError("source_ordinal and ordinal are aliases; supply only one")
        selected_ordinal = ordinal if ordinal is not None else source_ordinal
        if selected_ordinal is None:
            selected_ordinal = self._next_ordinal
        selected_ordinal = _u64(selected_ordinal, "scene ordinal")
        digest = _replay_digest(replay_digest)
        if self.plan.reducer.passes > 1 and digest is None:
            raise ValueError("multipass CUDA candidates require replay_digest")
        descriptor = _CudaCandidateV1()
        descriptor.abi_size = ct.sizeof(_CudaCandidateV1)
        descriptor.values = values.pointer
        descriptor.values_bytes = values.extent
        descriptor.value_row_stride_bytes = values.row_stride
        descriptor.value_pixel_stride_bytes = values.pixel_stride
        descriptor.value_band_stride_bytes = values.band_stride
        descriptor.validity = validity_view.pointer
        descriptor.validity_bytes = validity_view.extent
        descriptor.status = status_view.pointer
        descriptor.status_bytes = status_view.extent
        descriptor.key = key_view.pointer
        descriptor.key_bytes = key_view.extent
        descriptor.key_row_stride_bytes = key_view.row_stride
        descriptor.key_pixel_stride_bytes = key_view.pixel_stride
        descriptor.qa_class = qa_view.pointer
        descriptor.qa_class_bytes = qa_view.extent
        descriptor.qa_row_stride_bytes = qa_view.row_stride
        descriptor.qa_pixel_stride_bytes = qa_view.pixel_stride
        descriptor.score = score_view.pointer
        descriptor.score_bytes = score_view.extent
        descriptor.score_row_stride_bytes = score_view.row_stride
        descriptor.score_pixel_stride_bytes = score_view.pixel_stride
        descriptor.metric = metric_view.pointer
        descriptor.metric_bytes = metric_view.extent
        descriptor.metric_row_stride_bytes = metric_view.row_stride
        descriptor.metric_pixel_stride_bytes = metric_view.pixel_stride
        descriptor.scene_id = _u64(scene_id, "scene ID")
        descriptor.timestamp = _i64(_core._timestamp_value(timestamp), "timestamp")
        descriptor.scene_ordinal = selected_ordinal
        if digest is not None:
            descriptor.has_replay_digest = 1
            descriptor.replay_digest[:] = digest
        # Retain before crossing the C boundary: an enqueue error can occur
        # after status validation was already submitted on the stream.
        self._retain(data, validity, status, key, qa_class, score, metric)
        error = _core._error()
        _check(
            _library().cugeo_raster_composite_cuda_session_accumulate(
                self._session, ct.byref(descriptor), ct.byref(error)
            ),
            error,
        )
        self._next_ordinal += 1

    def next_pass(self) -> None:
        if not self._session or self._finalized:
            raise _core.CugeoRasterError("composite CUDA session is closed or finalized")
        error = _core._error()
        _check(
            _library().cugeo_raster_composite_cuda_next_pass(
                self._session, ct.byref(error)
            ),
            error,
        )
        self._next_ordinal = 0

    def status(self) -> dict[str, int | str]:
        if not self._session:
            raise _core.CugeoRasterError("composite CUDA session is closed")
        value = _CudaStatusV1()
        value.abi_size = ct.sizeof(_CudaStatusV1)
        error = _core._error()
        _check(
            _library().cugeo_raster_composite_cuda_session_status(
                self._session, ct.byref(value), ct.byref(error)
            ),
            error,
        )
        names = {
            1: "accumulating",
            2: "finalized",
            3: "cancelled",
            4: "failed",
            5: "released",
        }
        return {
            "lifecycle": names.get(value.lifecycle, f"unknown-{value.lifecycle}"),
            "current_pass": value.current_pass,
            "required_passes": value.required_passes,
            "accumulated_candidates": value.accumulated_candidates,
            "completed_passes": value.completed_passes,
            "candidate_submissions": value.candidate_submissions,
        }

    def receipt_v2(self) -> dict[str, Any]:
        """Return host-visible dispatch accounting without synchronizing."""
        if not self._session:
            raise _core.CugeoRasterError("composite CUDA session is closed")
        return _core._composite_compute_receipt(
            _library().cugeo_raster_composite_cuda_session_compute_receipt_v2,
            self._session,
        )

    def finalize_into(
        self,
        data: Any,
        validity: Any,
        status: Any,
        count: Any,
        *,
        scene_id: Any | None = None,
        timestamp: Any | None = None,
        scene_ordinal: Any | None = None,
        selected_key: Any | None = None,
        uncertainty: Any | None = None,
    ) -> "CompositeCudaExecution":
        if not self._session or self._finalized:
            raise _core.CugeoRasterError("composite CUDA session is closed or finalized")
        destination = _raster(
            data,
            "composite destination",
            writable=True,
            allowed={"uint8", "uint16", "float32", "float64"},
        )
        if (
            (destination.height, destination.width, destination.bands)
            != (self.tile[3], self.tile[2], self.plan._output_dimensions[2])
            or destination.dtype != self.plan.reducer.result_dtype
        ):
            raise ValueError("destination shape or dtype does not match reducer output")
        validity_view = _linear(
            validity,
            "composite validity",
            "uint8",
            (self._pixels + 7) // 8,
            writable=True,
            required=True,
        )
        status_view = _linear(
            status,
            "composite status",
            "uint8",
            self._pixels,
            writable=True,
            required=True,
        )
        count_view = _linear(
            count,
            "composite count",
            "uint64",
            self._pixels,
            writable=True,
            required=True,
        )
        if scene_id is not None and not (self.plan._products & 0x1):
            raise ValueError("selected scene ID was not requested by the composite plan")
        if timestamp is not None and not (self.plan._products & 0x2):
            raise ValueError("selected timestamp was not requested by the composite plan")
        if scene_ordinal is not None and not (self.plan._products & 0x4):
            raise ValueError("selected scene ordinal was not requested by the composite plan")
        if selected_key is not None and not (self.plan._products & 0x8):
            raise ValueError("selected key was not requested by the composite plan")
        scene_view = _linear(
            scene_id,
            "selected scene ID",
            "uint64",
            self._pixels,
            writable=True,
            required=bool(self.plan._products & 0x1),
        )
        timestamp_view = _linear(
            timestamp,
            "selected timestamp",
            "int64",
            self._pixels,
            writable=True,
            required=bool(self.plan._products & 0x2),
        )
        ordinal_view = _linear(
            scene_ordinal,
            "selected scene ordinal",
            "uint64",
            self._pixels,
            writable=True,
            required=bool(self.plan._products & 0x4),
        )
        key_view = _linear(
            selected_key,
            "selected key",
            "float64",
            self._pixels,
            writable=True,
            required=bool(self.plan._products & 0x8),
        )
        if uncertainty is None:
            if self.plan._products & 0x10:
                raise ValueError("uncertainty is required by the composite plan")
            uncertainty_view = None
        else:
            uncertainty_view = _raster(
                uncertainty,
                "composite uncertainty",
                writable=True,
                allowed={"float64"},
            )
            if not (self.plan._products & 0x10):
                raise ValueError("uncertainty was not requested by the composite plan")
            if (
                (uncertainty_view.height, uncertainty_view.width, uncertainty_view.bands)
                != (self.tile[3], self.tile[2], self.plan._output_dimensions[2])
            ):
                raise ValueError("uncertainty must match the composite tile shape")
        interfaces = [
            (destination.interface, "composite destination"),
            (validity_view.interface, "composite validity"),
            (status_view.interface, "composite status"),
            (count_view.interface, "composite count"),
            (scene_view.interface, "selected scene ID"),
            (timestamp_view.interface, "selected timestamp"),
            (ordinal_view.interface, "selected scene ordinal"),
            (key_view.interface, "selected key"),
            (
                None if uncertainty_view is None else uncertainty_view.interface,
                "composite uncertainty",
            ),
        ]
        for interface, name in interfaces:
            if interface is not None:
                _core._require_cuda_array_ready(interface, self.stream, name)
        descriptor = _CudaOutputV1()
        descriptor.abi_size = ct.sizeof(_CudaOutputV1)
        descriptor.destination = destination.pointer
        descriptor.destination_bytes = destination.extent
        descriptor.destination_row_stride_bytes = destination.row_stride
        descriptor.destination_pixel_stride_bytes = destination.pixel_stride
        descriptor.destination_band_stride_bytes = destination.band_stride
        descriptor.validity = validity_view.pointer
        descriptor.validity_bytes = validity_view.extent
        descriptor.status = status_view.pointer
        descriptor.status_bytes = status_view.extent
        descriptor.count = count_view.pointer
        descriptor.count_bytes = count_view.extent
        descriptor.scene_id = scene_view.pointer
        descriptor.scene_id_bytes = scene_view.extent
        descriptor.timestamp = timestamp_view.pointer
        descriptor.timestamp_bytes = timestamp_view.extent
        descriptor.scene_ordinal = ordinal_view.pointer
        descriptor.scene_ordinal_bytes = ordinal_view.extent
        descriptor.selected_key = key_view.pointer
        descriptor.selected_key_bytes = key_view.extent
        if uncertainty_view is not None:
            descriptor.uncertainty = uncertainty_view.pointer
            descriptor.uncertainty_bytes = uncertainty_view.extent
            descriptor.uncertainty_row_stride_bytes = uncertainty_view.row_stride
            descriptor.uncertainty_pixel_stride_bytes = uncertainty_view.pixel_stride
            descriptor.uncertainty_band_stride_bytes = uncertainty_view.band_stride
        # Finalization can partially submit before reporting an event-record
        # or drain failure, so output owners join the session retention set
        # before the native call. On success they transfer to the execution.
        self._retain(
            data,
            validity,
            status,
            count,
            scene_id,
            timestamp,
            scene_ordinal,
            selected_key,
            uncertainty,
        )
        outputs = CompositeCudaOutputs(
            data,
            validity,
            status,
            count,
            scene_id,
            timestamp,
            scene_ordinal,
            selected_key,
            uncertainty,
        )
        transient = (
            self.prepared,
            self._state,
            self._scratch,
            self._stream_owner,
            *self._candidate_owners.values(),
        )
        execution_owner = CompositeCudaExecution(ct.c_void_p(), outputs, transient)
        error = _core._error()
        cleanup_error = _core._error()
        library = _library()
        try:
            _check(
                library.cugeo_raster_composite_cuda_session_finalize(
                    self._session,
                    ct.byref(descriptor),
                    ct.byref(execution_owner._execution),
                    ct.byref(error),
                ),
                error,
            )
            self._finalized = True
            self._candidate_owners.clear()
            return execution_owner
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_composite_execution_close_v1,
                execution_owner._execution,
                cleanup_error,
            )
            raise

    def cancel(self) -> dict[str, int | str]:
        if not self._session or self._finalized:
            raise _core.CugeoRasterError("composite CUDA session is closed or finalized")
        error = _core._error()
        _check(
            _library().cugeo_raster_composite_cuda_cancel(self._session, ct.byref(error)),
            error,
        )
        self._candidate_owners.clear()
        return self.status()

    def close(self) -> None:
        if self._session:
            _SESSION_LIFECYCLE.close(
                self,
                _library().cugeo_raster_composite_cuda_session_close_v1,
                _core._error,
                _check,
            )
            self._candidate_owners.clear()
            self._state = None
            self._scratch = None
            self._stream_owner = None

    def __enter__(self) -> "CompositeCudaSession":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _SESSION_LIFECYCLE.finalize(self, _abort)


class CompositeCudaExecution:
    """Completion handle retaining every foreign allocation through completion."""

    def __init__(
        self,
        execution: ct.c_void_p,
        outputs: CompositeCudaOutputs,
        transient_owners: tuple[Any, ...],
    ) -> None:
        self._execution = execution
        self.outputs = outputs
        self._transient_owners = transient_owners
        self._complete = False

    def _mark_complete(self) -> None:
        self._complete = True
        self._transient_owners = ()

    def query(self) -> bool:
        if not self._execution:
            raise _core.CugeoRasterError("composite CUDA execution is closed")
        complete = _EXECUTION_LIFECYCLE.query(
            self,
            _library().cugeo_raster_composite_execution_query,
            _core._error,
            _check,
        )
        if complete:
            self._mark_complete()
        return complete

    def wait(self) -> CompositeCudaOutputs:
        if not self._execution:
            raise _core.CugeoRasterError("composite CUDA execution is closed")
        _EXECUTION_LIFECYCLE.wait(
            self,
            _library().cugeo_raster_composite_execution_wait,
            _core._error,
            _check,
        )
        self._mark_complete()
        return self.outputs

    def receipt_v2(self) -> dict[str, Any]:
        """Return dispatch accounting; query or wait first for completion timing."""
        if not self._execution:
            raise _core.CugeoRasterError("composite CUDA execution is closed")
        return _core._composite_compute_receipt(
            _library().cugeo_raster_composite_execution_compute_receipt_v2,
            self._execution,
        )

    def close(self) -> None:
        if self._execution:
            _EXECUTION_LIFECYCLE.close(
                self,
                _library().cugeo_raster_composite_execution_close_v1,
                _core._error,
                _check,
            )
            self._mark_complete()

    def __enter__(self) -> "CompositeCudaExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _EXECUTION_LIFECYCLE.finalize(self, _abort)


def prepare_cuda(plan: Any, *, context: int | None = None) -> CompositeCudaPrepared:
    """Prepare a host-created ``Composite`` plan for its current CUDA context."""

    return CompositeCudaPrepared(plan, context=context)


__all__ = [
    "CompositeCudaExecution",
    "CompositeCudaOutputs",
    "CompositeCudaPrepared",
    "CompositeCudaSession",
    "prepare_cuda",
]
