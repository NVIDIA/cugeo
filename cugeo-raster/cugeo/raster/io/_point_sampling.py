# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA point-array presentation over native point sampling."""

import ctypes as ct
import operator
import os
import threading

import numpy as np

from .. import _core
from .._ffi.arrays import _cuda_stream, _require_cuda_array_ready
from .._ffi.lifecycle import HandleLifecycle, require_creator_process
from .._ffi.errors import ResourceLimitError
from .._ffi.retirement import submit_managed
from ._masks import unsupported
from ._presentation import _indexes


class _PointSampleIo(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("coordinates", ct.c_void_p), ("coordinate_extent_bytes", ct.c_size_t),
        ("point_count", ct.c_size_t), ("row_stride_bytes", ct.c_size_t),
        ("axis_stride_bytes", ct.c_size_t), ("coordinate_element_bytes", ct.c_uint32),
        ("reserved0", ct.c_uint32), ("output", ct.c_void_p),
        ("output_extent_bytes", ct.c_size_t), ("stream", ct.c_size_t),
        ("reserved", ct.c_uint64 * 4),
    ]


class _PointSampleReceipt(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
        ("point_count", ct.c_uint64), ("point_batches", ct.c_uint64),
        ("decode_units", ct.c_uint64), ("decoded_bytes", ct.c_uint64),
        ("planning_device_to_host_bytes", ct.c_uint64),
        ("mapping_host_to_device_bytes", ct.c_uint64),
        ("scratch_bytes", ct.c_uint64), ("scratch_allocation_count", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


def _library():
    library = _core._lib()
    library.cugeo_raster_point_sample_enqueue_v1.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.POINTER(_PointSampleIo),
        ct.POINTER(ct.c_uint32), ct.c_size_t, ct.POINTER(ct.c_void_p), ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_point_sample_enqueue_v1.restype = ct.c_uint32
    library.cugeo_raster_point_sample_query_v1.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(_core._Error)]
    library.cugeo_raster_point_sample_query_v1.restype = ct.c_uint32
    library.cugeo_raster_point_sample_wait_v1.argtypes = [ct.c_void_p, ct.POINTER(_core._Error)]
    library.cugeo_raster_point_sample_wait_v1.restype = ct.c_uint32
    library.cugeo_raster_point_sample_get_receipt_v1.argtypes = [ct.c_void_p, ct.POINTER(_PointSampleReceipt), ct.POINTER(_core._Error)]
    library.cugeo_raster_point_sample_get_receipt_v1.restype = ct.c_uint32
    library.cugeo_raster_point_sample_close_v1.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(_core._Error)]
    library.cugeo_raster_point_sample_close_v1.restype = ct.c_uint32
    return library


_LIFECYCLE = HandleLifecycle("_handle", retained=(("_owners", ()),), locks=("_lock",))


class _StreamHandle:
    def __init__(self, pointer):
        self.pointer = pointer

    def __cuda_stream__(self):
        return 0, self.pointer


class _Execution:
    def __init__(self, owners):
        self._handle = ct.c_void_p()
        self._owners = owners
        self._creator_pid = os.getpid()
        self._lock = threading.RLock()

    def query(self):
        require_creator_process(self._creator_pid, "point sample execution")
        with self._lock:
            if not self._handle:
                return True
            complete, error = ct.c_uint32(), _core._error()
            _core._check(_library().cugeo_raster_point_sample_query_v1(
                self._handle, ct.byref(complete), ct.byref(error)), error)
            return bool(complete.value)

    def wait(self):
        require_creator_process(self._creator_pid, "point sample execution")
        with self._lock:
            if self._handle:
                _LIFECYCLE.wait(self, _library().cugeo_raster_point_sample_wait_v1, _core._error, _core._check)

    def receipt(self):
        with self._lock:
            value, error = _PointSampleReceipt(), _core._error()
            value.abi_size = ct.sizeof(value)
            _core._check(_library().cugeo_raster_point_sample_get_receipt_v1(
                self._handle, ct.byref(value), ct.byref(error)), error)
            result = {name: int(getattr(value, name)) for name, _ in value._fields_
                      if name not in ("abi_size", "flags", "reserved")}
            if result["decoded_bytes"] == ct.c_uint64(-1).value:
                result["decoded_bytes"] = None
            return result

    def close(self):
        require_creator_process(self._creator_pid, "point sample execution")
        _LIFECYCLE.close(self, _library().cugeo_raster_point_sample_close_v1, _core._error, _core._check)

    def __del__(self, abort=_core._abort_process):
        _LIFECYCLE.finalize(self, abort)


def _coordinates(xy):
    from .._ffi.arrays import _unmasked_cuda_interface

    interface = _unmasked_cuda_interface(xy, "xy")
    shape = tuple(operator.index(v) for v in interface["shape"])
    if len(shape) != 2 or shape[1] != 2 or shape[0] < 0:
        raise ValueError("xy must have shape (N, 2)")
    dtype = np.dtype(interface["typestr"])
    if dtype not in (np.dtype("float32"), np.dtype("float64")) or not dtype.isnative:
        raise TypeError("xy must contain native float32 or float64")
    if interface.get("version", 0) < 2:
        raise TypeError("xy requires an unmasked CUDA Array Interface version 2 or later")
    strides = interface.get("strides")
    if strides is None:
        strides = (2 * dtype.itemsize, dtype.itemsize)
    if len(strides) != 2:
        raise ValueError("xy strides must match its rank")
    row, axis = (operator.index(v) for v in strides)
    if min(row, axis) <= 0 or row % dtype.itemsize or axis % dtype.itemsize:
        raise ValueError("xy strides must be positive and sample aligned")
    count = shape[0]
    extent = (count - 1) * row + axis + dtype.itemsize if count else 0
    pointer = operator.index(interface["data"][0])
    if max(count, row, axis, extent, pointer, pointer + extent) > ct.c_size_t(-1).value or pointer < 0:
        raise OverflowError("xy span exceeds native address space")
    io = _PointSampleIo()
    io.abi_size = ct.sizeof(io)
    io.coordinates, io.coordinate_extent_bytes, io.point_count = pointer, extent, count
    io.row_stride_bytes, io.axis_stride_bytes = row, axis
    io.coordinate_element_bytes = dtype.itemsize
    return io, interface


def _submit(reader, xy, indexes, masked, stream, *, _retirements=None):
    source = reader._require_open("dataset.sample")
    if type(masked) is not bool:
        raise TypeError("masked must be a Python bool")
    if masked:
        unsupported("masked point samples")
    io, interface = _coordinates(xy)
    reader._coordinate_transform()
    selected, _ = _indexes(indexes, reader.count)
    dtypes = tuple(reader.dtypes[index - 1] for index in selected)
    if len(set(dtypes)) != 1 or dtypes[0] in ("unknown", "unsupported"):
        unsupported("mixed or unsupported point sample dtypes")
    # The native route still admits empty inputs before returning an empty array.
    try:
        import cupy as cp
    except ImportError:
        unsupported("point sample allocation requires CuPy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            unsupported("point sampling requires an accessible CUDA device/driver")
        if io.point_count == 0:
            cp.cuda.runtime.free(0)
        io.stream, chosen = _cuda_stream(stream, "dataset.sample")
        _require_cuda_array_ready(interface, io.stream, "xy")
        allocation_stream = (chosen if isinstance(chosen, cp.cuda.Stream)
                             else cp.cuda.Stream.from_external(_StreamHandle(io.stream)))
        with allocation_stream:
            output = cp.empty((io.point_count, len(selected)), dtype=dtypes[0])
    except cp.cuda.memory.OutOfMemoryError as error:
        raise ResourceLimitError("point sample output allocation failed", code=8) from error
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status in (35, 100, 803, 804):
            unsupported("point sampling requires an accessible CUDA device/driver")
        raise
    io.output, io.output_extent_bytes = output.data.ptr, output.nbytes
    owner = _Execution((xy, output, source, chosen, allocation_stream))
    native_indexes = (ct.c_uint32 * len(selected))(*selected)
    error = _core._error()
    tiff = source._source if reader._format == "tiff" else None
    jpeg2000 = source._source if reader._format == "jpeg2000" else None
    def enqueue():
        _core._check(_library().cugeo_raster_point_sample_enqueue_v1(
            tiff, jpeg2000, ct.byref(io), native_indexes, len(selected),
            ct.byref(owner._handle), ct.byref(error)), error)

    if _retirements is None:
        enqueue()
    else:
        submit_managed(enqueue, owner.close, _retirements, scope=reader._format)
    return output, owner


def sample(reader, xy, indexes, masked, stream):
    output, _ = _submit(reader, xy, indexes, masked, stream,
                        _retirements=reader._read_retirements)
    return output
