# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Value adapters for the native synchronous raster grid service."""

import ctypes as ct
import operator
import math
from numbers import Real

from ._affine import to_native, from_native
from ._crs import CRS, encode
from ._ffi.errors import error_record, check_result, UnsupportedError, operation_context
from ._ffi.facade import library
from ._ffi.structures import _Grid, _GridOverride


def _count(value, name, *, zero=False):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not boolean")
    value = operator.index(value)
    if value < (0 if zero else 1):
        raise ValueError(f"{name} is outside its allowed range")
    if value >= 1 << (8 * ct.sizeof(ct.c_size_t)):
        raise OverflowError(f"{name} does not fit size_t")
    return value


def _unsupported(message):
    error = UnsupportedError(f"missing capability: {message}")
    error.code = 2
    raise error


def _resolution(value, *, calculator=False):
    if calculator and value is None:
        return None
    if isinstance(value, Real) and not isinstance(value, bool):
        if calculator and value == 0:
            return None
        result = float(value), float(value)
    else:
        if not isinstance(value, (tuple, list)):
            raise TypeError("resolution must be a number or sequence")
        if calculator and not value:
            return None
        if not calculator and len(value) != 2:
            raise ValueError("resolution must contain two numbers")
        if any(not isinstance(v, Real) or isinstance(v, bool) for v in value):
            raise TypeError("resolution components must be numbers")
        result = tuple(float(v) for v in value)
        if calculator and len(result) == 1:
            result = result * 2
    if calculator:
        if any(not math.isfinite(v) or v <= 0 for v in result):
            raise ValueError("resolution must be finite and positive")
        if len(result) > 2:
            _unsupported("resolution sequences longer than two are unsupported")
    return result


def _result(grid):
    return from_native(grid.transform), grid.width, grid.height


def _override(resolution, dst_width=None, dst_height=None):
    if (dst_width is None) != (dst_height is None):
        raise ValueError("both destination dimensions must be supplied")
    res = _resolution(resolution, calculator=True)
    if res is not None and dst_width is not None:
        raise ValueError("resolution and dimensions are mutually exclusive")
    request = _GridOverride()
    request.abi_size = ct.sizeof(_GridOverride)
    if res is not None:
        request.kind = 1
        request.resolution[:] = res
    elif dst_width is not None:
        request.kind = 2
        request.width = _count(dst_width, "dst_width")
        request.height = _count(dst_height, "dst_height")
    return request


@operation_context("warp.options")
def _suggested_output(source_crs, target_crs, transform, width, height,
                      resolution, destination_shape):
    source = _Grid(ct.sizeof(_Grid), 0, width, height,
                   (ct.c_double * 6)(*to_native(transform)))
    request = _override(resolution, *(
        (None, None) if destination_shape is None else destination_shape[-2:][::-1]
    ))
    output = _Grid()
    output.abi_size = ct.sizeof(_Grid)
    error = error_record()
    check_result(library().cugeo_raster_suggested_output(
        ct.byref(source), 1, encode(source_crs), encode(target_crs),
        ct.byref(request), ct.byref(output), ct.byref(error)), error)
    return _result(output)


@operation_context("warp.options")
def _suggested_rpc_output(owner, target_crs, width, height, resolution=None,
                          destination_shape=None):
    request = _override(resolution, *(
        (None, None) if destination_shape is None else destination_shape[-2:][::-1]
    ))
    output = _Grid()
    output.abi_size = ct.sizeof(_Grid)
    error = error_record()
    with owner._lock:
        owner._require_open()
        check_result(owner._library.cugeo_raster_rpc_suggested_output(
            owner._handle, _count(width, "width"), _count(height, "height"),
            encode(target_crs), ct.byref(request), ct.byref(output), ct.byref(error)), error)
    return _result(output)


@operation_context("warp.options")
def aligned_target(transform, width, height, resolution):
    """Return an outward aligned north-up (Affine, width, height) in world units."""
    source = _Grid(ct.sizeof(_Grid), 0, _count(width, "width"),
                   _count(height, "height"), (ct.c_double * 6)(*to_native(transform)))
    xres, yres = _resolution(resolution)
    output = _Grid()
    output.abi_size = ct.sizeof(_Grid)
    error = error_record()
    check_result(library().cugeo_raster_aligned_target(
        ct.byref(source), xres, yres, ct.byref(output), ct.byref(error)), error)
    return _result(output)


@operation_context("warp.options")
def transform_bounds(src_crs, dst_crs, left, bottom, right, top, densify_pts=21):
    """Return sampled (left,bottom,right,top) in target traditional X/Y units.

    Includes endpoints and densify_pts interior samples per edge. The native
    coordinate owner must certify continuity on the complete closed rectangle.
    Failed/nonfinite samples refuse the whole request. Geographic targets need
    at least two interior samples. This call uses host metadata only.
    """
    source, target = encode(CRS.from_user_input(src_crs)), encode(CRS.from_user_input(dst_crs))
    bounds = (ct.c_double * 4)(left, bottom, right, top)
    output = (ct.c_double * 4)()
    error = error_record()
    check_result(library().cugeo_raster_transform_bounds(
        source, target, bounds, _count(densify_pts, "densify_pts", zero=True),
        output, ct.byref(error)), error)
    return tuple(output)


@operation_context("warp.options")
def calculate_default_transform(src_crs, dst_crs, width, height,
                                left=None, bottom=None, right=None, top=None,
                                gcps=None, rpcs=None, resolution=None,
                                dst_width=None, dst_height=None,
                                src_geoloc_array=None, *, context=None, stream=None, **kwargs):
    """Return native (Affine, width, height) from bounds, RPCs or geolocation.

    CRSs use complete definitions and traditional X/Y units. Exactly one source
    form is required. RPCs use WGS84 ground coordinates and shared height/DEM
    options, independently of src_crs. Resolution
    or paired destination dimensions override the completed rounded suggestion,
    preserving its upper-left anchor. None, scalar zero and empty resolution
    sequences mean omission. No image pixels are sampled. Geolocation may upload
    host fields and allocates bounded planning workspace; it downloads reduced
    metadata/query batches and completes before returning.
    """
    bounds = left, bottom, right, top
    has_bounds = any(v is not None for v in bounds)
    forms = (has_bounds, gcps is not None, rpcs is not None,
             src_geoloc_array is not None)
    if sum(forms) != 1:
        raise ValueError("exactly one source georeferencing form is required")
    if has_bounds and any(v is None for v in bounds):
        raise ValueError("all four bounds are required")
    if dst_crs is None:
        raise ValueError("dst_crs is required")
    target_crs = CRS.from_user_input(dst_crs)
    width, height = _count(width, "width"), _count(height, "height")
    request = _override(resolution, dst_width, dst_height)
    if src_geoloc_array is not None:
        from .geolocation import _source_grid
        from ._ffi.errors import close_preserving_primary
        if kwargs:
            _unsupported("nondefault transformer controls are unsupported")
        grid, owned = _source_grid(src_geoloc_array, (height, width), src_crs)
        primary = None
        try:
            return grid.suggested_output(target_crs, resolution=resolution, dst_width=dst_width,
                                         dst_height=dst_height, context=context, stream=stream)
        except BaseException as failure:
            primary = failure
            raise
        finally:
            if owned:
                close_preserving_primary(grid.close, primary)
    if context is not None or stream is not None:
        raise ValueError("context and stream apply only to geolocation geometry")
    if rpcs is not None:
        from ._rpc_transform import RPCTransformer

        if src_crs is not None:
            CRS.from_user_input(src_crs)
        with RPCTransformer._bounded(rpcs, kwargs) as owner:
            return _suggested_rpc_output(owner, target_crs, width, height,
                resolution, None if dst_width is None else (dst_height, dst_width))
    if not has_bounds:
        _unsupported("GCP suggestion is unsupported")
    if kwargs:
        _unsupported("nondefault transformer controls are unsupported")
    target = encode(target_crs)
    if src_crs is None:
        _unsupported("suggestion without a source CRS is unsupported")
    source = encode(CRS.from_user_input(src_crs))
    output = _Grid()
    output.abi_size = ct.sizeof(_Grid)
    error = error_record()
    check_result(library().cugeo_raster_calculate_default_transform(
        width, height, (ct.c_double * 4)(*bounds), source, target,
        ct.byref(request), ct.byref(output), ct.byref(error)), error)
    return _result(output)
