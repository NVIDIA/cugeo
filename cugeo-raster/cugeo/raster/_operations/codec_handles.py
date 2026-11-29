# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit nvImageCodec and nvTIFF decode handles."""

from __future__ import annotations

from ..windows import Window, _integer_window

import ctypes as ct
from typing import TYPE_CHECKING, Any

from .._ffi.arrays import _cuda_interface, _cuda_stream, _require_cuda_array_ready
from .._ffi.errors import CugeoRasterError, UnsupportedError
from .._ffi.facade import check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import _DTYPES, _Window
from .._core import _error, _json_call

if TYPE_CHECKING:
    from .io import RasterSource


_DECODE_LIFECYCLE = HandleLifecycle("_decode", retained=(("_source", None),))
_NVTIFF_PREPARED_LIFECYCLE = HandleLifecycle(
    "_prepared", retained=(("_source", None), ("_stream_owner", None))
)


class NvImageCodecExecution:
    """GPU-only nvImageCodec decode with explicit backend diagnostics."""

    def __init__(self, handle: ct.c_void_p, destination: Any, source: Any) -> None:
        self._decode = handle
        self.destination = destination
        self._source = source

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_nvimagecodec_decode_explain, self._decode)

    def query(self) -> bool:
        return _DECODE_LIFECYCLE.query(
            self,
            _lib().cugeo_raster_nvimagecodec_decode_query,
            _error,
            _check,
        )

    def wait(self) -> Any:
        _DECODE_LIFECYCLE.wait(
            self,
            _lib().cugeo_raster_nvimagecodec_decode_wait,
            _error,
            _check,
        )
        return self.destination

    def close(self) -> None:
        _DECODE_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_nvimagecodec_decode_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "NvImageCodecExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _DECODE_LIFECYCLE.finalize(self, _abort)


class NvTiffPrepared:
    """Source metadata and caller stream bound to the shared nvTIFF pool.

    Corrupt Deflate tiles may return success with undefined pixels.
    """

    def __init__(
        self,
        handle: ct.c_void_p,
        source: RasterSource,
        stream: int,
        stream_owner: Any,
        image_info: dict[str, Any],
    ) -> None:
        self._prepared = handle
        self._source = source
        self._image_info = image_info
        self._stream_owner = stream_owner
        self.stream = stream

    def record_cost(self) -> Any:
        """Return captured native payload charges without decoder acquisition."""
        from .._ffi.structures import _NvTiffRecordCost
        value = _NvTiffRecordCost()
        value.abi_size = ct.sizeof(value)
        error = _error()
        _check(_lib().cugeo_raster_nvtiff_prepared_record_cost(
            self._prepared, ct.byref(value), ct.byref(error)), error)
        return value

    def decode_into(
        self,
        destination: Any,
        *,
        window: Window | None = None,
        stream: Any = None,
    ) -> "NvTiffExecution":
        """Borrow a decoder slot through completion; one execution per binding."""
        if not self._prepared:
            raise CugeoRasterError("prepared nvTIFF decoder is closed")
        source_owner = self._source
        stream_value, stream_owner = ((self.stream, self._stream_owner) if stream is None
                                      else _cuda_stream(stream, "nvTIFF execution"))
        raster, interface = _cuda_interface(destination, writable=True)
        base = self._image_info
        c_window = None
        if window is not None:
            x, y, width, height = _integer_window(window).flatten()
            if x + width > base["width"] or y + height > base["height"]:
                raise ValueError("decode window is outside the base TIFF image")
            if (raster.width, raster.height) != (width, height):
                raise ValueError(
                    "device destination dimensions must match the decode window"
                )
            c_window = _Window(ct.sizeof(_Window), 0, x, y, width, height)
        elif (raster.width, raster.height) != (base["width"], base["height"]):
            raise ValueError(
                "device destination dimensions must match the base TIFF image"
            )
        expected_dtype = _DTYPES.get(base["dtype"])
        if expected_dtype is None:
            raise UnsupportedError(
                f"nvTIFF destination mapping does not support {base['dtype']} TIFF samples"
            )
        if raster.bands != base["bands"] or raster.dtype != expected_dtype:
            raise ValueError(
                "device destination bands or dtype does not match the TIFF"
            )
        element = {1: 1, 2: 2, 3: 4}[raster.dtype]
        if (
            (raster.bands > 1 and raster.band_stride_bytes != element)
            or raster.pixel_stride_bytes != raster.bands * element
        ):
            raise UnsupportedError("nvTIFF requires a packed interleaved destination")
        _require_cuda_array_ready(interface, stream_value, "destination")
        execution_owner = NvTiffExecution(
            ct.c_void_p(), destination, (self, source_owner, stream_owner)
        )
        error = _error()
        cleanup_error = _error()
        library = _lib()
        try:
            if c_window is None:
                result = library.cugeo_raster_decode_nvtiff_prepared(
                    self._prepared,
                    ct.byref(raster),
                    stream_value,
                    ct.byref(execution_owner._decode),
                    ct.byref(error),
                )
            else:
                result = library.cugeo_raster_decode_nvtiff_prepared_window(
                    self._prepared,
                    ct.byref(c_window),
                    ct.byref(raster),
                    stream_value,
                    ct.byref(execution_owner._decode),
                    ct.byref(error),
                )
            _check(result, error)
            return execution_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_nvtiff_decode_close_v1,
                execution_owner._decode,
                cleanup_error,
            )
            raise

    def close(self) -> None:
        _NVTIFF_PREPARED_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_nvtiff_prepared_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "NvTiffPrepared":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _NVTIFF_PREPARED_LIFECYCLE.finalize(self, _abort)


class NvTiffExecution:
    """Direct GPU nvTIFF decode with explicit lifetime and diagnostics."""

    def __init__(self, handle: ct.c_void_p, destination: Any, source: Any) -> None:
        self._decode = handle
        self.destination = destination
        self._source = source

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_nvtiff_decode_explain, self._decode)

    def query(self) -> bool:
        return _DECODE_LIFECYCLE.query(
            self,
            _lib().cugeo_raster_nvtiff_decode_query,
            _error,
            _check,
        )

    def wait(self) -> Any:
        _DECODE_LIFECYCLE.wait(
            self, _lib().cugeo_raster_nvtiff_decode_wait, _error, _check
        )
        return self.destination

    def close(self) -> None:
        _DECODE_LIFECYCLE.close(
            self, _lib().cugeo_raster_nvtiff_decode_close_v1, _error, _check
        )

    def __enter__(self) -> "NvTiffExecution":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _DECODE_LIFECYCLE.finalize(self, _abort)
