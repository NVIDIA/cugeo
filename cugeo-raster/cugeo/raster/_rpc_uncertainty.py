# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed specialist uncertainty arrays and retained native completion."""

import ctypes as ct
from dataclasses import dataclass
import enum
import operator
import threading

import numpy as np

from ._ffi.arrays import _cuda_stream, _unmasked_cuda_interface
from ._ffi import cuda_driver
from ._ffi.errors import error_record, check_cuda_result, check_result
from ._ffi.library import _lib, _abort_process
from ._ffi.lifecycle import HandleLifecycle
from ._ffi.retirement import submit_managed
from ._ffi.structures import _RpcUncertaintyOptions
from .errors import UnsupportedError


class RpcUncertaintyStatus(enum.IntEnum):
    SUCCESS = 0
    UNKNOWN = 1
    INVALID_COVARIANCE = 2
    DEGENERATE = 3
    NUMERICAL_FAILURE = 4
    COORDINATE_FAILURE = 5
    OUTSIDE_FOOTPRINT = 6
    INVALID_POINT = 7


class RpcUncertaintyCause(enum.IntEnum):
    NONE = 0
    COVARIANCE_ARITHMETIC = 1
    LINEARIZATION_ARITHMETIC = 2
    SUMMARY_ARITHMETIC = 3
    COORDINATE = 4
    POINT = 5
    COVARIANCE_INPUT = 6
    UNOBSERVABLE = 7
    MISSING_UNCERTAINTY = 8


_LIFECYCLE = HandleLifecycle("_handle", retained=(("_owners", ()),), locks=("_lock",))


class _Execution:
    def __init__(self, library, owners):
        self._library, self._owners = library, owners
        self._handle = ct.c_void_p()
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._waiting = False

    def close(self):
        with self._condition:
            while self._waiting: self._condition.wait()
            _LIFECYCLE.close(self, self._library.cugeo_raster_rpc_uncertainty_execution_close,
                             error_record, check_result)

    def retire(self):
        with self._condition:
            if not self._handle: return
            handle = ct.c_void_p(self._handle.value)
            self._waiting = True
        try:
            error = error_record()
            check_result(self._library.cugeo_raster_rpc_uncertainty_execution_wait(handle, ct.byref(error)), error)
        finally:
            with self._condition:
                self._waiting = False
                self._condition.notify_all()
        self.close()

    def wait(self):
        with self._lock:
            if self._handle:
                error = error_record()
                check_result(self._library.cugeo_raster_rpc_uncertainty_execution_wait(self._handle, ct.byref(error)), error)

    def query(self):
        with self._lock:
            if not self._handle:
                return True
            complete, error = ct.c_uint32(), error_record()
            check_result(self._library.cugeo_raster_rpc_uncertainty_execution_query(self._handle, ct.byref(complete), ct.byref(error)), error)
            return bool(complete.value)

    def __del__(self, _abort=_abort_process):
        _LIFECYCLE.finalize(self, _abort)


@dataclass(frozen=True)
class RpcUncertaintyResult:
    """Packed values/statuses plus the declared static frame and linearization.

    values is (N,37); statuses is (N,3): derivative, uncertainty, stable cause.
    CUDA arrays are ready for consumers on the selected stream after submission;
    wait/query observe native completion. Caller buffers retain their identity.
    """
    values: object
    statuses: object
    frame_anchor: tuple
    observation_epoch: float
    step_metres: float
    _execution: object = None

    @property
    def pixels(self): return self.values[:, :2]
    @property
    def ground_partials_ecef(self): return self.values[:, 2:8].reshape(-1, 2, 3)
    @property
    def ground_partials_enu(self): return self.values[:, 8:14].reshape(-1, 2, 3)
    @property
    def sensor_partials(self): return self.values[:, 14:26].reshape(-1, 2, 6)
    @property
    def covariance_enu(self): return self.values[:, 26:35].reshape(-1, 3, 3)
    @property
    def le90(self): return self.values[:, 35]
    @property
    def ce90(self): return self.values[:, 36]

    def wait(self):
        if self._execution is not None: self._execution.wait()
        return self

    def query(self):
        return self._execution is None or self._execution.query()


def _array(array, shape, dtype, device, writable=False):
    if device:
        interface = _unmasked_cuda_interface(array, "RPC uncertainty array")
        if not isinstance(interface, dict) or interface.get("version", 0) < 2:
            raise TypeError("RPC uncertainty requires unmasked CUDA Array Interface v2 or later")
        actual_shape = tuple(operator.index(x) for x in interface["shape"])
        actual_dtype = np.dtype(interface["typestr"])
        strides = interface.get("strides")
        pointer, readonly = interface["data"]
        if any(x < 0 for x in actual_shape): raise ValueError("negative RPC uncertainty dimension")
        if actual_shape != shape or actual_dtype != np.dtype(dtype):
            raise ValueError(f"RPC uncertainty array must have shape {shape} and dtype {dtype}")
        expected = []
        stride = actual_dtype.itemsize
        for length in reversed(shape): expected.insert(0, stride); stride *= length
        if all(shape) and strides is not None and tuple(strides) != tuple(expected):
            raise UnsupportedError("missing capability: strided RPC uncertainty arrays", code=2)
        if writable and readonly: raise ValueError("RPC uncertainty output is read-only")
        pointer = operator.index(pointer)
        if pointer < 0 or pointer + stride > ct.c_size_t(-1).value: raise OverflowError("RPC uncertainty span overflows")
        return pointer, interface
    if type(array) is not np.ndarray:
        raise TypeError("RPC uncertainty host arrays must be NumPy ndarrays")
    if array.shape != shape or array.dtype != np.dtype(dtype):
        raise ValueError(f"RPC uncertainty array must have shape {shape} and dtype {dtype}")
    if not array.flags.c_contiguous:
        raise UnsupportedError("missing capability: strided RPC uncertainty arrays", code=2)
    if writable and not array.flags.writeable: raise ValueError("RPC uncertainty output is read-only")
    return array.ctypes.data, None


def uncertainty(owner, points, noise, known, *, frame_anchor, observation_epoch, step_metres,
                out, statuses, stream, memory_budget_bytes, context):
    device = hasattr(points, "__cuda_array_interface__")
    if device:
        interface = _unmasked_cuda_interface(points, "RPC uncertainty points")
        if not isinstance(interface, dict): raise TypeError("invalid CUDA point interface")
        shape = tuple(interface.get("shape", ()))
    elif type(points) is np.ndarray:
        shape = points.shape
    else:
        raise TypeError("RPC uncertainty points must be NumPy or CUDA arrays")
    if len(shape) != 2 or shape[1] != 3: raise ValueError("ECEF points require shape (N,3)")
    count = operator.index(shape[0])
    anchor = tuple(frame_anchor)
    if len(anchor) != 3: raise ValueError("frame_anchor requires longitude, latitude, ellipsoidal height")
    request = _RpcUncertaintyOptions(ct.sizeof(_RpcUncertaintyOptions), 0, (ct.c_double*3)(*anchor), observation_epoch, step_metres)
    selected, chosen, allocation_stream = 0, None, None
    if device:
        selected, chosen = _cuda_stream(stream, "RPC uncertainty")
        import cupy as cp
        class Stream:
            def __cuda_stream__(self): return 0, selected
        allocation_stream = cp.cuda.Stream.from_external(Stream())
        namespace = cp
        if context is not None and operator.index(getattr(context, "ptr", context)) != cuda_driver.current_context(cuda_driver.driver):
            raise ValueError("RPC uncertainty context is not current")
    else:
        if stream is not None or context is not None: raise ValueError("host RPC uncertainty accepts no CUDA stream/context")
        namespace = np
    pointers = [_array(points, (count,3), "float64", device)]
    missing = noise is None
    if missing and known is not None:
        _array(known, (count,), "uint8", device)
        known = None
    def allocate():
        nonlocal noise, known, out, statuses
        if noise is None: noise = namespace.zeros((count,41), dtype="float64")
        if known is None: known = namespace.full(count, 0 if missing else 7, dtype="uint8")
        if out is None: out = namespace.empty((count,37), dtype="float64")
        if statuses is None: statuses = namespace.empty((count,3), dtype="uint32")
    if device:
        with allocation_stream: allocate()
    else: allocate()
    pointers += [_array(noise,(count,41),"float64",device), _array(known,(count,),"uint8",device),
                 _array(out,(count,37),"float64",device,True), _array(statuses,(count,3),"uint32",device,True)]
    library, error = _lib(), error_record()
    if not owner._model: raise ValueError("RPC sensor model is closed")
    double = lambda item: ct.cast(item[0], ct.POINTER(ct.c_double))
    arguments = (owner._model, ct.byref(request), count, double(pointers[0]), double(pointers[1]),
                 ct.cast(pointers[2][0], ct.POINTER(ct.c_uint8)), double(pointers[3]), count*37,
                 ct.cast(pointers[4][0], ct.POINTER(ct.c_uint32)), count*3)
    execution = None
    if device:
        budget = operator.index(memory_budget_bytes)
        if not 0 < budget <= ct.c_size_t(-1).value: raise ValueError("RPC uncertainty budget must be positive size_t")
        dependencies = cuda_driver.handoff([(item[1], "RPC uncertainty input/output") for item in pointers], selected)
        execution = _Execution(library, (owner,points,noise,known,out,statuses,chosen,allocation_stream,dependencies,context))
        def enqueue():
            check_cuda_result(library.cugeo_raster_sensor_model_uncertainty_cuda(*arguments, selected, budget, ct.byref(execution._handle), ct.byref(error)), error,
                              "missing capability: native CUDA RPC uncertainty")
        try: submit_managed(enqueue, execution.retire, scope="rpc")
        except BaseException:
            execution.close()
            raise
    else:
        check_result(library.cugeo_raster_sensor_model_uncertainty_host(*arguments, ct.byref(error)), error)
    return RpcUncertaintyResult(out, statuses, anchor, float(observation_epoch), float(step_metres), execution)
