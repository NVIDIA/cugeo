# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin scalar geometry marshalling and execution admission."""

import ctypes as ct
import operator

from ._ffi.errors import ErrorCode, UnsupportedError, WindowError, error_record, native_failure
from ._ffi.library import _lib
from ._ffi.structures import _ReadGeometry, _ReadGeometryRequest
from .windows import _real


def request(window, info, output_shape, *, boundless, fill_value):
    for name, value in window.todict().items():
        _real(value, name, finite=True)
    if not isinstance(boundless, bool):
        raise TypeError("boundless must be a bool")
    if fill_value is not None:
        import numpy as np
        if isinstance(fill_value, bool) or not isinstance(fill_value, (int, float, np.integer, np.floating)):
            raise TypeError("fill_value must be a Python or NumPy integer/floating scalar excluding bool")
        if isinstance(fill_value, np.floating) and fill_value.dtype.itemsize > 8:
            failure = UnsupportedError("missing capability: fill scalar wider than binary64")
            failure.code = ErrorCode.UNSUPPORTED
            raise failure
        fill_value = float(fill_value)
    for value in window.flatten():
        if isinstance(value, int):
            try:
                exact = int(float(value)) == value
            except OverflowError:
                exact = False
            if not exact:
                failure = WindowError("window integer cannot be represented exactly by the scalar geometry ABI")
                failure.code = ErrorCode.INVALID_ARGUMENT
                raise failure
    request = _ReadGeometryRequest()
    request.abi_size = ct.sizeof(request)
    request.window[:] = window.flatten()
    request.image_width, request.image_height = info.width, info.height
    if output_shape is not None:
        shape = tuple(operator.index(value) for value in output_shape)
        if any(value <= 0 or value > ct.c_size_t(-1).value for value in shape):
            raise ValueError("output dimensions must be positive and fit size_t")
        request.output_height, request.output_width = shape
    request.boundless = boundless
    request.has_fill_value = fill_value is not None
    request.fill_value = 0 if fill_value is None else fill_value
    return request


def normalize(window, info, output_shape, *, boundless, fill_value):
    native = request(window, info, output_shape, boundless=boundless, fill_value=fill_value)
    result = _ReadGeometry()
    result.abi_size = ct.sizeof(result)
    error = error_record()
    code = _lib().cugeo_raster_normalize_read_geometry(ct.byref(native), ct.byref(result), ct.byref(error))
    if code:
        raise native_failure(code, error, WindowError if code == ErrorCode.INVALID_ARGUMENT else None)
    return result


def admit(geometry):
    if (geometry.boundless
        or tuple(geometry.requested) != tuple(geometry.effective)
        or any(value != int(value) for value in geometry.requested)):
        failure = UnsupportedError("missing capability: fractional, clipped or boundless scalar pixel execution", context={"origin": "binding"})
        failure.code = ErrorCode.UNSUPPORTED
        raise failure
