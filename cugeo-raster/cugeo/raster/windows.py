# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pixel-corner windows and affine metadata helpers; ranges are row-first."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from numbers import Integral, Real

from ._affine import Affine, require_affine
from ._ffi.errors import ErrorCode, UnsupportedError, WindowError

__all__ = ["Window", "crop", "transform", "bounds"]

_FIELDS = ("col_off", "row_off", "width", "height")


def _real(value, name, *, finite=False):
    if not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    if finite and not isinstance(value, int) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True, slots=True)
class Window:
    """Immutable (column offset, row offset, width, height) in pixel corners.

    Real scalars retain their encoded values. Lengths are nonnegative;
    nonfinite values may be stored but cannot be geometrically evaluated.
    """

    col_off: Real
    row_off: Real
    width: Real
    height: Real

    def __post_init__(self):
        for name in _FIELDS:
            value = _real(getattr(self, name), name)
            if isinstance(value, Integral):
                object.__setattr__(self, name, int(value))
            if name in ("width", "height") and value < 0:
                raise ValueError("window lengths must be nonnegative")

    @classmethod
    def from_slices(cls, rows, cols, height=-1, width=-1, boundless=False):
        def axis(value, size):
            if isinstance(value, (tuple, list)) and len(value) == 2:
                start, stop = value
            elif isinstance(value, slice):
                start, stop = value.start, value.stop
            else:
                raise WindowError("rows and cols must be slices or endpoint pairs")
            _real(size, "dimension", finite=True)
            start = 0 if start is None else _real(start, "start", finite=True)
            if stop is None:
                if size < 0:
                    raise WindowError("a dimension is required for an open stop")
                stop = size
            else:
                stop = _real(stop, "stop", finite=True)
            if not boundless and (start < 0 or stop < 0):
                if size < 0:
                    raise WindowError("a dimension is required for negative endpoints")
                start = start + size if start < 0 else start
                stop = stop + size if stop < 0 else stop
            return start, max(stop - start, 0)

        row, h = axis(rows, height)
        col, w = axis(cols, width)
        return cls(col, row, w, h)

    def flatten(self):
        return tuple(getattr(self, name) for name in _FIELDS)

    def todict(self):
        return dict(zip(_FIELDS, self.flatten()))

    def toranges(self):
        _finite(self)
        return ((self.row_off, self.row_off + self.height),
                (self.col_off, self.col_off + self.width))

    def toslices(self):
        return tuple(slice(math.floor(max(start, 0)), math.ceil(max(stop, 0)))
                     for start, stop in self.toranges())

    def crop(self, height, width):
        return crop(self, height, width)

    def round_offsets(self, **kwds):
        _finite(self)
        return Window(math.floor(self.col_off + 0.1), math.floor(self.row_off + 0.1),
                      self.width, self.height)

    def round_lengths(self, **kwds):
        _finite(self)
        return Window(self.col_off, self.row_off,
                      math.floor(self.width + 0.5), math.floor(self.height + 0.5))


def _as_window(value, *, height=None, width=None, pairs=False, boundless=False):
    if isinstance(value, Window):
        return value
    try:
        fields = tuple(getattr(value, name) for name in _FIELDS)
    except AttributeError:
        pass
    else:
        return Window(*fields)
    if pairs and isinstance(value, (tuple, list)) and len(value) == 2:
        return Window.from_slices(*value, height=-1 if height is None else height,
                                  width=-1 if width is None else width, boundless=boundless)
    raise TypeError("window must have col_off, row_off, width and height fields"
                    + (" or be a row/column pair" if pairs else ""))


def _finite(window):
    for name, value in window.todict().items():
        _real(value, name, finite=True)
    for start, length in ((window.col_off, window.width), (window.row_off, window.height)):
        _real(start + length, "window endpoint", finite=True)
    return window


def _integer_window(value, *, width=None, height=None):
    window = _finite(_as_window(value))
    values = window.flatten()
    if any(value != int(value) for value in values) or window.col_off < 0 or window.row_off < 0 or not window.width or not window.height:
        failure = UnsupportedError("missing capability: this route requires a nonempty in-bounds integer window")
        failure.code = ErrorCode.UNSUPPORTED
        raise failure
    result = Window(*(int(value) for value in values))
    limit = 2 * sys.maxsize + 1
    if any(value > limit for value in result.flatten()) or result.col_off + result.width > limit or result.row_off + result.height > limit:
        raise OverflowError("window extent must fit size_t")
    if ((width is not None and result.col_off + result.width > width) or
        (height is not None and result.row_off + result.height > height)):
        failure = UnsupportedError("missing capability: this route requires an in-bounds integer window")
        failure.code = ErrorCode.UNSUPPORTED
        raise failure
    return result


def crop(window, height, width):
    window = _finite(_as_window(window, height=height, width=width, pairs=True))
    _real(height, "height", finite=True)
    _real(width, "width", finite=True)
    if height < 0 or width < 0:
        raise ValueError("crop dimensions must be nonnegative")
    def axis(start, length, size):
        lo, hi = min(max(start, 0), size), min(max(start + length, 0), size)
        return lo, hi - lo
    col, w = axis(window.col_off, window.width, width)
    row, h = axis(window.row_off, window.height, height)
    return Window(col, row, w, h)


def transform(window, transform):
    window = _finite(_as_window(window, height=0, width=0, pairs=True))
    return require_affine(transform) @ Affine.translation(window.col_off, window.row_off)


def bounds(window, transform, height=0, width=0):
    window = _finite(_as_window(window, height=height, width=width, pairs=True))
    transform = require_affine(transform)
    left, bottom = transform @ (window.col_off, window.row_off + window.height)
    right, top = transform @ (window.col_off + window.width, window.row_off)
    return left, bottom, right, top
