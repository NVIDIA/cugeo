# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA vector marshalling and retained RPC completion."""

import ctypes as ct
import operator
import threading

import numpy as np

from ._ffi.arrays import _cuda_stream, _unmasked_cuda_interface
from ._ffi import cuda_driver
from ._ffi.errors import error_record, check_cuda_result
from ._ffi.lifecycle import HandleLifecycle
from ._ffi.retirement import submit_managed

_LIFECYCLE = HandleLifecycle("_handle", retained=(("_owners", ()),), locks=("_lock",))


class _Execution:
    def __init__(self, library, owners):
        self._library = library
        self._owners = owners
        self._handle = ct.c_void_p()
        self._lock = threading.RLock()

    def close(self):
        with self._lock:
            _LIFECYCLE.close(self, self._library.cugeo_raster_rpc_execution_close,
                             error_record, _check)


def _check(code, error):
    check_cuda_result(code, error, "missing capability: native RPC CUDA support")


def _vector(array, dtype, writable):
    interface = _unmasked_cuda_interface(array, "RPC device vector")
    if not isinstance(interface, dict):
        raise TypeError("RPC device coordinates require CUDA Array Interface vectors")
    if interface.get("version", 0) < 2:
        raise TypeError("RPC device arrays require unmasked CUDA Array Interface v2 or later")
    shape = interface.get("shape", ())
    if len(shape) != 1 or np.dtype(interface["typestr"]) != np.dtype(dtype):
        raise TypeError(f"RPC device vector must be one-dimensional {dtype}")
    count = operator.index(shape[0])
    if count < 0:
        raise ValueError("RPC device vector length must be nonnegative")
    stride = interface.get("strides")
    itemsize = np.dtype(dtype).itemsize
    if stride is not None and tuple(stride) != (itemsize,):
        from .errors import UnsupportedError
        raise UnsupportedError("missing capability: strided RPC device vectors", code=2)
    pointer, readonly = interface["data"]
    if writable and readonly:
        raise ValueError("RPC output is read-only")
    pointer = operator.index(pointer)
    if pointer < 0 or pointer + count*itemsize > ct.c_size_t(-1).value:
        raise OverflowError("RPC device span overflows address space")
    return pointer, count, interface


def transform(owner, xs, ys, zs, direction, out, status, stream, budget):
    if direction not in ("forward", "inverse"):
        raise ValueError("unknown RPC direction")
    direction = {"forward": 0, "inverse": 1}[direction]
    budget = operator.index(budget)
    if not 0 < budget <= ct.c_size_t(-1).value:
        raise ValueError("RPC memory budget must be a positive size_t")
    inputs = [_vector(v, "float64", False) for v in (xs, ys, zs)]
    count = inputs[0][1]
    if any(v[1] != count for v in inputs):
        raise ValueError("RPC device vectors must have equal lengths")
    selected, chosen = _cuda_stream(stream, "RPC points")
    allocation_stream = None
    if out is None or status is None:
        import cupy as cp
        class Stream:
            def __cuda_stream__(self):
                return 0, selected
        allocation_stream = cp.cuda.Stream.from_external(Stream())
        with allocation_stream:
            if out is None:
                out = cp.empty(count, dtype="float64"), cp.empty(count, dtype="float64")
            if status is None:
                status = cp.empty(count, dtype="uint8")
    if len(out) != 2:
        raise ValueError("RPC output must contain column and row buffers")
    outputs = [_vector(v, "float64", True) for v in out]
    statuses = _vector(status, "uint8", True)
    if any(v[1] != count for v in (*outputs, statuses)):
        raise ValueError("RPC output lengths differ from inputs")
    interfaces = [(v[2], "RPC input/output") for v in (*inputs, *outputs, statuses)]
    dependencies = cuda_driver.handoff(interfaces, selected)
    execution = _Execution(owner._library, (owner, xs, ys, zs, out, status, chosen, allocation_stream, dependencies))
    pointer = lambda v: ct.cast(v[0], ct.POINTER(ct.c_double))
    error = error_record()
    def enqueue():
        with owner._lock:
            owner._require_open()
            _check(owner._library.cugeo_raster_rpc_transformer_cuda(owner._handle, direction, count,
                *(pointer(v) for v in inputs), *(pointer(v) for v in outputs),
                ct.cast(statuses[0], ct.POINTER(ct.c_uint8)), selected, budget,
                ct.byref(execution._handle), ct.byref(error)), error)
    submit_managed(enqueue, execution.close, scope="rpc")
    return out[0], out[1], status
