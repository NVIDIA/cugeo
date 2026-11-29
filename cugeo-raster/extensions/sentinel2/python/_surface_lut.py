# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin native normalized atmospheric LUT and floating-point input adapters."""

from __future__ import annotations

import ctypes as ct
import operator
import os
import threading

import numpy as np

from ... import _core
from ._availability import require_extension
from ..._ffi import cuda_driver
from ..._ffi.arrays import _cuda_stream, _require_cuda_array_ready
from ..._ffi.lifecycle import finalize_or_abort, require_creator_process
from ..._ffi.structures import _NativeRasterV1


def _library():
    lib = _core._lib()
    lib.cugeo_raster_atmospheric_lut_create.argtypes = [
        ct.c_uint32,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_char_p),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(_NativeRasterV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_atmospheric_lut_create.restype = ct.c_uint32
    lib.cugeo_raster_atmospheric_lut_release.argtypes = [ct.c_void_p]
    lib.cugeo_raster_atmospheric_lut_release.restype = None
    lib.cugeo_raster_atmospheric_lut_staging_bytes.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_atmospheric_lut_staging_bytes.restype = ct.c_uint32
    lib.cugeo_raster_atmospheric_lut_prepare_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_atmospheric_lut_prepare_cuda.restype = ct.c_uint32
    lib.cugeo_raster_atmospheric_lut_prepared_release.argtypes = [ct.c_void_p]
    lib.cugeo_raster_atmospheric_lut_prepared_release.restype = None
    lib.cugeo_raster_atmospheric_lut_sample_cuda.argtypes = [
        ct.c_void_p,
        ct.POINTER(_NativeRasterV1),
        ct.c_size_t,
        ct.POINTER(_NativeRasterV1),
        ct.c_size_t,
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_atmospheric_lut_sample_cuda.restype = ct.c_uint32
    lib.cugeo_raster_toa_to_surface_native_cuda.argtypes = [
        ct.POINTER(_NativeRasterV1),
        ct.POINTER(_core._Raster),
        ct.c_size_t,
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_toa_to_surface_native_cuda.restype = ct.c_uint32
    lib.cugeo_raster_atmospheric_lut_prepare_device_cuda.argtypes = [
        ct.c_uint32,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_char_p),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(_NativeRasterV1),
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_atmospheric_lut_prepare_device_cuda.restype = ct.c_uint32
    lib.cugeo_raster_atmospheric_lut_prepared_staging_bytes.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_atmospheric_lut_prepared_staging_bytes.restype = ct.c_uint32
    return lib


def _invoke(function, *args):
    error = _core._error()
    _core._check(function(*args, ct.byref(error)), error)


def _floating_raster(array, *, writable, stream=None, device=True, flatten=False):
    if device:
        try:
            interface = array.__cuda_array_interface__
        except AttributeError as exc:
            raise TypeError("Expected a Float32/Float64 CUDA array") from exc
        _require_cuda_array_ready(interface, stream, "atmospheric fields")
    else:
        if not isinstance(array, np.ndarray):
            raise TypeError("Host LUT values must be a NumPy array")
        interface = array.__array_interface__
    shape = tuple(operator.index(v) for v in interface["shape"])
    dtype = np.dtype(interface["typestr"])
    if flatten and len(shape) > 2:
        if min(shape) <= 0:
            raise ValueError("LUT dimensions must be nonempty")
        stride = dtype.itemsize
        packed = []
        for extent in reversed(shape):
            packed.append(stride)
            stride *= extent
        packed = tuple(reversed(packed))
        declared = interface.get("strides") or packed
        if any(n > 1 and a != b for n, a, b in zip(shape, declared, packed)):
            raise _core.UnsupportedError(
                "capability-gap: pack multidimensional device LUT values before preparation"
            )
        shape = (int(np.prod(shape[:-1], dtype=object)), shape[-1])
        interface = {**interface, "shape": shape, "strides": None}

    if (
        interface.get("mask") is not None
        or interface.get("version", 0) < 2
        or not dtype.isnative
        or dtype not in (np.dtype("float32"), np.dtype("float64"))
    ):
        raise _core.UnsupportedError(
            "capability-gap: atmospheric arrays need native Float32/Float64, interface v2+ and no mask"
        )
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Atmospheric arrays need nonempty rank two")
    if writable and interface["data"][1]:
        raise ValueError("Atmospheric output is read-only")
    height, width = shape
    row, pixel = interface.get("strides") or (width * dtype.itemsize, dtype.itemsize)
    if min(row, pixel) <= 0:
        raise ValueError("Atmospheric array strides must be positive")
    extent = (height - 1) * row + (width - 1) * pixel + dtype.itemsize
    return _NativeRasterV1(
        ct.sizeof(_NativeRasterV1),
        0,
        5 if dtype.itemsize == 4 else 6,
        3 if device else 1,
        interface["data"][0],
        extent,
        width,
        height,
        1,
        row,
        pixel,
        dtype.itemsize,
        (ct.c_uint64 * 4)(),
    )


def _native_inversion(arrays, out, stream):
    from .surface_reflectance import _descriptor

    inputs = (_NativeRasterV1 * 4)(
        *(_floating_raster(v, writable=False, stream=stream) for v in arrays)
    )
    output = _descriptor(out, writable=True, stream=stream)
    _invoke(
        _library().cugeo_raster_toa_to_surface_native_cuda,
        inputs,
        ct.byref(output),
        stream,
    )
    return out


class AtmosphericLUT:
    """Explicit normalized coefficient LUT on one to six named nonuniform axes.

    from_host() copies and uploads a bounded Float32/Float64 coefficient table.
    Sampling writes caller-owned fields of that same dtype. Axis names carry
    units; discrete atmosphere/band choices use separate tables. No provider,
    endpoint clipping, extrapolation or atmospheric selection is implicit.
    """

    def __init__(self, *, band, axes, values, provenance, stream=None):
        require_extension()
        from .surface_reflectance import _BANDS

        self._handle = ct.c_void_p()
        self._plan = ct.c_void_p()
        self._creator_pid = os.getpid()
        self._lock = threading.RLock()
        self._library = _library()
        device = hasattr(values, "__cuda_array_interface__")
        if not device and not isinstance(values, np.ndarray):
            raise TypeError("LUT values must be explicit NumPy or CUDA floating arrays")
        if not 1 <= len(axes) <= 6:
            raise ValueError("LUT requires one to six named axes")
        arrays = tuple(np.asarray(v, dtype=np.float64) for v in axes.values())
        if any(a.ndim != 1 for a in arrays):
            raise ValueError("LUT axis nodes must be one-dimensional")
        expected = tuple(a.size for a in arrays) + (3,)
        value_shape = (
            tuple(values.__cuda_array_interface__["shape"]) if device else values.shape
        )
        if value_shape != expected:
            raise ValueError("LUT shape must be (*axis_lengths,3)")
        self.axis_names = tuple(axes)
        self.band = band
        self.provenance = provenance
        self.dtype = (
            np.dtype(values.__cuda_array_interface__["typestr"])
            if device
            else values.dtype
        )
        nodes = np.concatenate(arrays)
        names = (ct.c_char_p * len(arrays))(*(n.encode() for n in self.axis_names))
        lengths = (ct.c_size_t * len(arrays))(*(a.size for a in arrays))
        pointer, stream = _cuda_stream(stream, "atmospheric LUT preparation")
        if device:
            raster = _floating_raster(
                values, writable=False, stream=pointer, flatten=True
            )
            _invoke(
                self._library.cugeo_raster_atmospheric_lut_prepare_device_cuda,
                _BANDS.index(band),
                provenance.encode(),
                len(arrays),
                names,
                lengths,
                nodes.ctypes.data_as(ct.POINTER(ct.c_double)),
                nodes.size,
                ct.byref(raster),
                cuda_driver.current_context(cuda_driver.driver),
                pointer,
                ct.byref(self._handle),
            )
        else:
            values = np.ascontiguousarray(values).reshape(-1, 3)
            raster = _floating_raster(values, writable=False, device=False)
            _invoke(
                self._library.cugeo_raster_atmospheric_lut_create,
                _BANDS.index(band),
                provenance.encode(),
                len(arrays),
                names,
                lengths,
                nodes.ctypes.data_as(ct.POINTER(ct.c_double)),
                nodes.size,
                ct.byref(raster),
                ct.byref(self._plan),
            )
            _invoke(
                self._library.cugeo_raster_atmospheric_lut_prepare_cuda,
                self._plan,
                cuda_driver.current_context(cuda_driver.driver),
                pointer,
                ct.byref(self._handle),
            )
        size = ct.c_size_t()
        _invoke(
            self._library.cugeo_raster_atmospheric_lut_prepared_staging_bytes,
            self._handle,
            ct.byref(size),
        )
        self.staging_bytes = size.value

    @classmethod
    def from_host(cls, *, band, axes, values, provenance, stream=None):
        """Copy/upload explicit host coefficient values; waits only on stream."""
        require_extension()
        if not isinstance(values, np.ndarray):
            raise TypeError("from_host requires NumPy coefficient values")
        return cls(
            band=band, axes=axes, values=values, provenance=provenance, stream=stream
        )

    @classmethod
    def from_device(cls, *, band, axes, values, provenance, stream=None):
        """Own a device copy of a floating LUT; uploads only axis metadata.

        Multidimensional CUDA values must be C-contiguous; a two-dimensional
        [axis_product,3] single-axis LUT may have positive strides.
        """
        require_extension()
        if not hasattr(values, "__cuda_array_interface__"):
            raise TypeError("from_device requires CUDA coefficient values")
        return cls(
            band=band, axes=axes, values=values, provenance=provenance, stream=stream
        )

    def sample(self, coordinates, *, out, stream=None):
        """Multilinearly interpolate into three caller-owned CUDA coefficient fields.

        Float32/Float64 coordinate arrays broadcast to the output shape; keys
        exactly match axis names. Outputs match the LUT value dtype. NaN/Inf or
        out-of-range coordinates write NaN; zero-weight corners are ignored.
        Positive strides and disjoint outputs; no allocation or pixel transfer.
        Waits only on the selected stream in the preparation context.
        """
        require_extension()
        from .surface_reflectance import AtmosphericCoefficients

        with self._lock:
            self._require_open()
            if set(coordinates) != set(self.axis_names):
                raise ValueError("LUT coordinate keys differ from axis names")
            out = tuple(out)
            if len(out) != 3:
                raise ValueError("Expected three coefficient output fields")
            pointer, stream = _cuda_stream(stream, "atmospheric LUT sampling")
            inputs = (_NativeRasterV1 * len(self.axis_names))(
                *(
                    _floating_raster(coordinates[n], writable=False, stream=pointer)
                    for n in self.axis_names
                )
            )
            outputs = (_NativeRasterV1 * 3)(
                *(_floating_raster(v, writable=True, stream=pointer) for v in out)
            )
            _invoke(
                self._library.cugeo_raster_atmospheric_lut_sample_cuda,
                self._handle,
                inputs,
                len(self.axis_names),
                outputs,
                pointer,
            )
            return AtmosphericCoefficients(self.band, *out, self.provenance)

    def _require_open(self):
        require_creator_process(self._creator_pid, "AtmosphericLUT")
        if not self._handle:
            raise ValueError("AtmosphericLUT is closed")

    def close(self):
        with self._lock:
            if self._handle or self._plan:
                require_creator_process(self._creator_pid, "AtmosphericLUT")
                if self._handle:
                    self._library.cugeo_raster_atmospheric_lut_prepared_release(
                        self._handle
                    )
                    self._handle = ct.c_void_p()
                if self._plan:
                    self._library.cugeo_raster_atmospheric_lut_release(self._plan)
                    self._plan = ct.c_void_p()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_handle", _abort)
        finalize_or_abort(self, "_plan", _abort)
