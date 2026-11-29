# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Affine construction and native affine/RPC coordinate conversion."""

import math
from functools import partial
from collections.abc import Mapping

from .rpc import RPC
from ._rpc_transform import RPCTransformer

from . import _coordinates
from ._affine import Affine, from_native, to_native
from ._coordinates import finite_scalar

__all__ = ["Affine", "AffineTransformer", "RPCTransformer", "get_transformer", "array_bounds", "from_bounds", "from_origin", "rowcol", "xy"]


def from_origin(west, north, xsize, ysize):
    """Return an Affine from an upper-left corner and signed pixel sizes."""
    return Affine(finite_scalar(xsize, "xsize"), 0, finite_scalar(west, "west"),
                  0, -finite_scalar(ysize, "ysize"), finite_scalar(north, "north"))


def from_bounds(west, south, east, north, width, height):
    """Return an Affine from finite bounds and nonzero real pixel extents."""
    west = finite_scalar(west, "west")
    south = finite_scalar(south, "south")
    east = finite_scalar(east, "east")
    north = finite_scalar(north, "north")
    width = finite_scalar(width, "width")
    height = finite_scalar(height, "height")
    xscale = (east - west) / width
    yscale = (south - north) / height
    if not math.isfinite(xscale) or not math.isfinite(yscale):
        raise ValueError("pixel scales must be finite")
    return Affine(xscale, 0, west, 0, yscale, north)


def array_bounds(height, width, transform):
    """Return four floats (west, south, east, north) at outer pixel edges.

    Extents are finite nonnegative real values. Reflected axis-aligned edges
    stay in pixel order. Rotated or sheared edges use corner extrema.
    Nonfinite coefficients or results raise CugeoRasterError (3).
    """
    height = finite_scalar(height, "height")
    width = finite_scalar(width, "width")
    if height < 0 or width < 0:
        raise ValueError("height and width must be nonnegative")
    return _coordinates.array_bounds(transform, height, width)


def xy(transform, rows, cols, zs=None, offset="center", **rpc_options):
    """Map finite host rows and columns to unclamped X and Y coordinates.

    Accept scalars or 1-D vectors with scalar/length-one broadcasting. Return
    Python floats for a scalar pair and owned float64 vectors otherwise.
    Offsets are center, ul, ur, ll or lr. Invalid maps or computed coordinates
    raise CugeoRasterError; RPC point failures use code None.
    """
    if isinstance(transform, (RPC, Mapping)):
        with RPCTransformer._bounded(transform, rpc_options) as owner:
            return owner.xy(rows, cols, zs, offset)
    if rpc_options or zs is not None:
        raise TypeError("affine coordinates accept no Z or RPC options")
    return _coordinates.xy(transform, rows, cols, offset)


def rowcol(transform, xs, ys, zs=None, op=None, **rpc_options):
    """Map finite host X and Y coordinates to unclamped rows and columns.

    Shapes follow xy. Default exact floor returns NumPy int64 scalars or
    arrays and raises OverflowError outside that range. A callable receives
    each continuous coordinate separately and determines the result dtype.
    Invalid maps, inverses or computed coordinates raise CugeoRasterError; RPC point failures use code None.
    """
    if isinstance(transform, (RPC, Mapping)):
        with RPCTransformer._bounded(transform, rpc_options) as owner:
            return owner.rowcol(xs, ys, zs, op)
    if rpc_options or zs is not None:
        raise TypeError("affine coordinates accept no Z or RPC options")
    return _coordinates.rowcol(transform, xs, ys, op)


class AffineTransformer:
    """Capture a finite, nonsingular Affine for repeated host coordinate calls.

    Inverse admission is checked by rowcol. Results own their storage. The
    transformer has no native handle and remains usable after context exit.
    """

    def __init__(self, affine_transform):
        transform = from_native(to_native(affine_transform, "affine_transform"))
        xy(transform, (), ())
        self._transform = transform

    def xy(self, rows, cols, *, offset="center"):
        """Return X and Y using the captured affine and the module xy rules."""
        return xy(self._transform, rows, cols, offset=offset)

    def rowcol(self, xs, ys, *, op=None):
        """Return rows and columns using the captured affine and rowcol rules."""
        return rowcol(self._transform, xs, ys, op=op)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None


def get_transformer(transform, **rpc_options):
    """Return a constructor for the selected affine or RPC transform."""
    if isinstance(transform, (RPC, Mapping)):
        return partial(RPCTransformer, transform, **rpc_options)
    if rpc_options:
        raise TypeError("affine coordinates accept no RPC options")
    return partial(AffineTransformer, transform)
