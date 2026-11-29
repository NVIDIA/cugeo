# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host coordinate normalization and native affine marshalling."""

import ctypes as ct
import math
from numbers import Real

import numpy as np

from ._affine import to_native
from ._ffi.errors import error_record, native_failure
from ._ffi.library import _lib


def finite_scalar(value, name="coordinate"):
    if hasattr(value, "__cuda_array_interface__") or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real host scalar")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite in binary64") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vector(value):
    if hasattr(value, "__cuda_array_interface__") or isinstance(value, (str, bytes)):
        raise TypeError("coordinates must be real host scalars or 1-D vectors")
    if isinstance(value, Real):
        return np.array([finite_scalar(value)], dtype=np.float64), True
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise TypeError("coordinate arrays must be one-dimensional")
    try:
        values = list(value)
    except TypeError as error:
        raise TypeError("coordinates must be real host scalars or 1-D vectors") from error
    return np.array([finite_scalar(item) for item in values], dtype=np.float64), False


def _transform(transform):
    return (ct.c_double * 6)(*to_native(transform))


def _pointer(array):
    return array.ctypes.data_as(ct.POINTER(ct.c_double))


def _broadcast(first, second, names):
    first, first_scalar = _vector(first)
    second, second_scalar = _vector(second)
    try:
        first, second = (np.ascontiguousarray(v) for v in np.broadcast_arrays(first, second))
    except ValueError as error:
        raise ValueError(f"{names} lengths cannot be broadcast") from error
    return first, second, first_scalar and second_scalar


def _offset(offset):
    offsets = {"center": (0.5, 0.5), "ul": (0, 0), "ur": (1, 0),
               "ll": (0, 1), "lr": (1, 1)}
    if not isinstance(offset, str) or offset not in offsets:
        raise ValueError("unknown pixel offset")
    return offsets[offset]


def xy(transform, row, col, offset):
    increments = _offset(offset)
    rows, columns, scalar = _broadcast(row, col, "row and column")
    xs, ys = np.empty_like(rows), np.empty_like(columns)
    error = error_record()
    coefficients = _transform(transform)
    code = _lib().cugeo_raster_affine_xy(
        coefficients, _pointer(rows), _pointer(columns), rows.size,
        *increments, _pointer(xs), _pointer(ys), ct.byref(error),
    )
    if code:
        raise native_failure(code, error)
    if scalar:
        return float(xs[0]), float(ys[0])
    return xs, ys


def _inverse(transform, xs, ys, floor):
    rows, columns = np.empty_like(xs), np.empty_like(ys)
    error = error_record()
    coefficients = _transform(transform)
    code = _lib().cugeo_raster_affine_rowcol_batch(
        coefficients, _pointer(xs), _pointer(ys), xs.size, floor,
        _pointer(rows), _pointer(columns), ct.byref(error),
    )
    if code:
        raise native_failure(code, error)
    return rows, columns


def _require_callable(op):
    if op is not None and not callable(op):
        raise TypeError("op must be callable")


def index(transform, x, y, op):
    x, y = finite_scalar(x), finite_scalar(y)
    _require_callable(op)
    row, column = ct.c_double(), ct.c_double()
    error = error_record()
    coefficients = _transform(transform)
    code = _lib().cugeo_raster_affine_rowcol(
        coefficients, x, y, int(op is None), ct.byref(row), ct.byref(column), ct.byref(error),
    )
    if code:
        raise native_failure(code, error)
    if op is None:
        return int(row.value), int(column.value)
    return int(op(row.value)), int(op(column.value))


def _as_int64(values):
    if np.any(values < -(2.0**63)) or np.any(values >= 2.0**63):
        raise OverflowError("pixel index is outside signed 64-bit range")
    return values.astype(np.int64)


def rowcol(transform, x, y, op):
    xs, ys, scalar = _broadcast(x, y, "x and y")
    _require_callable(op)
    rows, columns = _inverse(transform, xs, ys, op is None)
    return _rowcol_result(rows, columns, scalar, op)


def _rowcol_result(rows, columns, scalar, op, floor=False):
    if op is None:
        if floor:
            rows, columns = np.floor(rows), np.floor(columns)
        rows, columns = _as_int64(rows), _as_int64(columns)
    else:
        rows = np.asarray([op(float(row)) for row in rows])
        columns = np.asarray([op(float(column)) for column in columns])
    if scalar:
        return rows[0], columns[0]
    return rows, columns


def array_bounds(transform, height, width):
    bounds = (ct.c_double * 4)()
    error = error_record()
    coefficients = _transform(transform)
    code = _lib().cugeo_raster_affine_bounds(
        coefficients, height, width, bounds, ct.byref(error),
    )
    if code:
        raise native_failure(code, error)
    return tuple(bounds)
