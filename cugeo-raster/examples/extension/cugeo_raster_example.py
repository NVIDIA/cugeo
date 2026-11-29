# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronous CHW NumPy wrapper for the installed host composition example."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
from numpy.lib.array_utils import byte_bounds


class Raster(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("dtype", ct.c_uint32),
                ("data", ct.c_void_p), ("extent_bytes", ct.c_size_t),
                ("width", ct.c_size_t), ("height", ct.c_size_t),
                ("bands", ct.c_size_t), ("row_stride_bytes", ct.c_size_t),
                ("pixel_stride_bytes", ct.c_size_t), ("band_stride_bytes", ct.c_size_t)]


class Error(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("code", ct.c_uint32), ("message", ct.c_char * 512)]


class ExampleError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _view(array, *, writable):
    if not isinstance(array, np.ndarray) or array.ndim != 3 or array.dtype != np.dtype("uint16"):
        raise TypeError("example views must be CHW UInt16 NumPy arrays")
    if writable and not array.flags.writeable:
        raise ValueError("example output is read-only")
    _, end = byte_bounds(array)
    bands, height, width = array.shape
    band_stride, row_stride, pixel_stride = array.strides
    return Raster(ct.sizeof(Raster), 2, array.ctypes.data, end - array.ctypes.data,
                  width, height, bands, row_stride, pixel_stride, band_stride)


def copy_shift_host(source, scratch, destination, status):
    """Write destination/status synchronously; preserve caller ownership.

    source/scratch/destination are nonempty matching CHW UInt16 host views;
    status is contiguous writable UInt8. All storage and records are disjoint.
    Native code owns domain and core descriptor admission. Scratch may change
    before a later error. No allocation of image output, stream or handle occurs.
    """
    if not isinstance(status, np.ndarray) or status.dtype != np.dtype("uint8") or not status.flags.c_contiguous or not status.flags.writeable:
        raise TypeError("status must be writable contiguous UInt8 NumPy storage")
    views = (_view(source, writable=False), _view(scratch, writable=True),
             _view(destination, writable=True))
    library = Path(os.environ["CUGEO_RASTER_EXAMPLE_LIBRARY"])
    if not library.is_absolute() or not library.is_file():
        raise ValueError("an absolute installed example library is required")
    handle = ct.CDLL(str(library))
    function = handle.cugeo_raster_example_copy_shift_host
    function.argtypes = [ct.POINTER(Raster)] * 3 + [ct.c_void_p, ct.c_size_t, ct.POINTER(Error)]
    function.restype = ct.c_uint32
    diagnostic = Error(ct.sizeof(Error))
    code = function(*(ct.byref(view) for view in views), status.ctypes.data, status.nbytes,
                    ct.byref(diagnostic))
    if code:
        raise ExampleError(code, diagnostic.message.decode("utf-8", errors="replace"))
    return destination
