# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RPC host presentation and native owner marshalling."""

import ctypes as ct
import json
import threading
import os
from ._ffi.lifecycle import require_creator_process

import numpy as np

from . import _coordinates as coordinates
from ._ffi.errors import CugeoRasterError, RPCError, error_record, native_failure, operation_context, close_preserving_primary, RasterIOError
from ._ffi.library import _lib
from .rpc import RPC, _snapshot


def _correction_array(parameters):
    values = tuple(parameters)
    if len(values) != 6:
        raise ValueError("image correction requires six parameters (a0,a1,a2,b0,b1,b2)")
    return (ct.c_double * 6)(*values)


class RPCTransformer:
    """Owned native RPC inverse/forward transform with retained DEM resources.

    Creation decodes and retains immutable DEM nodes without a CUDA context.
    Ground coordinates use WGS84 degrees and ellipsoidal metres. Host calls
    complete synchronously. Closing is idempotent; use after close raises
    ValueError. Per-point failures raise before rounding or user callbacks.
    """

    def __init__(self, rpcs, **rpc_options):
        self._create(rpcs, rpc_options, 0, 1)

    @classmethod
    def _bounded(cls, rpcs, options, policy=0):
        owner = cls.__new__(cls)
        owner._create(rpcs, options, policy, 0)
        return owner

    @operation_context("rpc.transformer", invalid=RPCError, io=RasterIOError)
    def _create(self, rpcs, rpc_options, policy, preparation, correction=None):
        self._lock = threading.RLock()
        self._creator_pid = os.getpid()
        domain = rpcs.to_gdal() if isinstance(rpcs, RPC) else _snapshot(rpcs)
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in domain.items()):
            raise TypeError("GDAL RPC keys and values must be strings")
        options = {str(k).upper(): str(v) for k, v in rpc_options.items()
                   if not (k.lower() == "terrain_coordinate_epoch" and v is None)}
        if any("\0" in k or "\0" in v for k, v in (*domain.items(), *options.items())):
            raise RPCError("RPC metadata/options contain NUL", code=1)
        self._handle = ct.c_void_p()
        self._library = _lib()
        error = error_record()
        code = self._library.cugeo_raster_rpc_transformer_create(
            json.dumps(list(domain.items())).encode(), json.dumps(list(options.items())).encode(), policy, preparation, correction, ct.byref(self._handle), ct.byref(error))
        if code:
            raise native_failure(code, error, RPCError if code == 1 else None)

    @property
    def closed(self):
        return not self._handle.value

    def close(self):
        """Release retained native resources; repeated close succeeds."""
        require_creator_process(self._creator_pid, "RPC transformer")
        with self._lock:
            error = error_record()
            code = self._library.cugeo_raster_rpc_transformer_close(ct.byref(self._handle), ct.byref(error))
            if code:
                raise native_failure(code, error)

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        close_preserving_primary(self.close, exc_value)

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    def _require_open(self):
        require_creator_process(self._creator_pid, "RPC transformer")
        if self.closed:
            raise ValueError("RPC transformer is closed")

    def _batch(self, x, y, z, inverse=False, policy=0):
        self._require_open()
        x, x_scalar = coordinates._vector(x)
        y, y_scalar = coordinates._vector(y)
        z, _ = coordinates._vector(0 if z is None else z)
        try:
            x, y, z = (np.ascontiguousarray(v) for v in np.broadcast_arrays(x, y, z))
        except ValueError as error:
            raise ValueError("RPC coordinate lengths cannot be broadcast") from error
        out_x, out_y = np.empty_like(x), np.empty_like(y)
        status = np.empty(x.size, dtype=np.uint8)
        error = error_record()
        pointer = coordinates._pointer
        with self._lock:
            self._require_open()
            code = self._library.cugeo_raster_rpc_transformer_host(
                self._handle, int(inverse), policy, x.size, pointer(x), pointer(y), pointer(z),
                pointer(out_x), pointer(out_y), status.ctypes.data_as(ct.POINTER(ct.c_uint8)), ct.byref(error))
        if code:
            raise native_failure(code, error)
        failed = np.flatnonzero((status != 0) | ~np.isfinite(out_x) | ~np.isfinite(out_y))
        if failed.size:
            operation = "rpc.xy" if inverse else "rpc.rowcol"
            failures = [{"position": int(i), "cause": (self._library.cugeo_raster_rpc_point_status_name(int(status[i])).decode() if status[i] else "nonfinite"), "status": int(status[i])} for i in failed]
            raise CugeoRasterError(f"{operation} failed at point {int(failed[0])}: {failures[0]['cause']}",
                                   context={"operation": operation, "failures": failures})
        return out_x, out_y, x_scalar and y_scalar

    def xy(self, rows, cols, zs=None, offset="center"):
        """Return lon/lat from host row/column/Z with center or corner offsets."""
        self._require_open()
        dc, dr = coordinates._offset(offset)
        rows, row_scalar = coordinates._vector(rows)
        cols, col_scalar = coordinates._vector(cols)
        x, y, _ = self._batch(cols + dc, rows + dr, zs, inverse=True)
        return (float(x[0]), float(y[0])) if row_scalar and col_scalar else (x, y)

    def rowcol(self, xs, ys, zs=None, op=None):
        """Return row/column with exact default floor or a scalar user callable."""
        coordinates._require_callable(op)
        columns, rows, scalar = self._batch(xs, ys, zs)
        return coordinates._rowcol_result(rows, columns, scalar, op, floor=True)

    def _index(self, x, y, z, op):
        coordinates._require_callable(op)
        columns, rows, _ = self._batch(x, y, z)
        if op is None:
            import math
            return int(math.floor(float(rows[0]))), int(math.floor(float(columns[0])))
        rows, columns = coordinates._rowcol_result(rows, columns, False, op)
        return int(rows[0]), int(columns[0])

    def transform(self, xs, ys, zs, *, direction="forward", out=None, status=None,
                  stream=None, memory_budget_bytes=512*1024*1024):
        """Prepare and enqueue device vectors, returning (columns, rows, status).

        Inputs/outputs are contiguous 1-D CUDA buffers. Allocate omitted output
        with CuPy. Statuses retain native point causes without integer rounding.
        Retained immutable DEM nodes, per-execution pinned staging and device
        storage count against the budget. Preparation allocates; producer events
        and owners remain retained through completion. Device
        inverse requests refuse capability; xy/rowcol are explicit host methods.
        """
        self._require_open()
        from ._rpc_cuda import transform
        return transform(self, xs, ys, zs, direction, out, status, stream, memory_budget_bytes)


class CorrectedRPCTransformer(RPCTransformer):
    """Native specialist geometry with a separate six-parameter correction.

    Parameters are (a0,a1,a2,b0,b1,b2), acting on raw line/sample centers.
    Height, shape, status, stream and ownership rules follow RPCTransformer.
    Forward admits finite singular matrices; host inverse requires a finite
    representable inverse. Stopping residuals use corrected image pixels.
    This executable owner cannot serve as plain RPC metadata or a writer RPC.
    """

    @operation_context("rpc.corrected_transformer", invalid=RPCError, io=RasterIOError)
    def __init__(self, rpcs, correction=(0, 1, 0, 0, 0, 1), **rpc_options):
        self._create(rpcs, rpc_options, 0, 1, _correction_array(correction))
