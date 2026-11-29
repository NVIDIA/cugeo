# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit immutable orthometric mosaic/upload handles for source-only processing."""

import ctypes as ct
import operator
import os
import threading
from contextlib import ExitStack

from cugeo.raster import _core
from cugeo.raster.extensions.sentinel2 import _surface_geometry as geometry
from cugeo.raster._ffi import cuda_driver
from cugeo.raster._ffi.arrays import _cuda_stream
from cugeo.raster._ffi.errors import close_preserving_primary
from cugeo.raster._ffi.lifecycle import finalize_or_abort


def _bind(library):
    pointer = ct.c_void_p
    signatures = {
        "dem_create": [ct.POINTER(geometry._Options), ct.POINTER(pointer)],
        "dem_bytes": [pointer, ct.POINTER(ct.c_size_t)],
        "dem_upload": [pointer, ct.c_size_t, ct.c_size_t, ct.POINTER(pointer)],
        "dem_upload_bytes": [pointer, ct.POINTER(ct.c_size_t)],
        "geometry_plan_create_with_dem": [
            pointer,
            ct.POINTER(geometry._Options),
            pointer,
            ct.POINTER(pointer),
        ],
        "geometry_prepare_with_dem": [
            pointer,
            pointer,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.POINTER(pointer),
        ],
    }
    for name, args in signatures.items():
        function = getattr(library, "cugeo_local_surface_" + name)
        function.argtypes, function.restype = (
            [*args, ct.POINTER(_core._Error)],
            ct.c_uint32,
        )
    for name in ("dem_release", "dem_upload_release"):
        function = getattr(library, "cugeo_local_surface_" + name)
        function.argtypes, function.restype = [pointer], None


class _Owner:
    def _initialize(self, library):
        self._handle = ct.c_void_p()
        self._library = library
        self._pid = os.getpid()
        self._lock = threading.RLock()

    def _guard(self, library=None):
        if os.getpid() != self._pid or not self._handle:
            raise ValueError(
                "immutable DEM owner is closed or belongs to another process"
            )
        if library is not None and library._handle != self._library._handle:
            raise ValueError("immutable DEM belongs to another native library")

    @property
    def nbytes(self):
        with self._lock:
            self._guard()
            value = ct.c_size_t()
            geometry._invoke(
                getattr(self._library, self._prefix + "_bytes"),
                self._handle,
                ct.byref(value),
            )
            return value.value

    def close(self):
        with self._lock:
            if self._handle:
                self._guard()
                getattr(self._library, self._prefix + "_release")(self._handle)
                self._handle = ct.c_void_p()

    def __enter__(self):
        self._guard()
        return self

    def __exit__(self, kind, error, traceback):
        close_preserving_primary(self.close, error)

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_handle", _abort)


class OrthometricDem(_Owner):
    """One native EGM96 mosaic. Caller retains/evicts this handle explicitly.

    Cells/paths and units define the immutable snapshot; every attached plan
    validates its full source version. nbytes counts allocated host node capacity,
    excluding path metadata and construction temporaries. Plans retain leases.
    """

    _prefix = "cugeo_local_surface_dem"

    def __init__(self, dem, *, hgt_cells=None, metres_per_unit=1):
        self._initialize(geometry._library())
        _bind(self._library)
        cells = [] if hgt_cells is None else list(hgt_cells)
        flat = [operator.index(v) for pair in cells for v in pair]
        if len(flat) != 2 * len(cells) or any(not -(2**31) <= v < 2**31 for v in flat):
            raise ValueError("HGT cells must be int32 pairs")
        cell_array = (ct.c_int32 * len(flat))(*flat)
        paths = (
            []
            if hgt_cells is not None
            else ([dem] if isinstance(dem, (str, bytes, os.PathLike)) else list(dem))
        )
        path_array = (ct.c_char_p * len(paths))(*(os.fsencode(p) for p in paths))
        options = geometry._Options(
            abi_size=ct.sizeof(geometry._Options),
            dem_kind=int(hgt_cells is None),
            metres_per_unit=float(metres_per_unit),
            dem_path=os.fsencode(dem) if hgt_cells is not None else None,
            hgt_cells=cell_array,
            hgt_cell_count=len(cells),
            dem_paths=path_array,
            dem_path_count=len(paths),
        )
        geometry._invoke(
            self._library.cugeo_local_surface_dem_create,
            ct.byref(options),
            ct.byref(self._handle),
        )

    def _create_plan(self, library, product, options, output):
        with self._lock:
            self._guard(library)
            geometry._invoke(
                library.cugeo_local_surface_geometry_plan_create_with_dem,
                product,
                ct.byref(options),
                self._handle,
                ct.byref(output),
            )

    def prepare(self, *, stream):
        with self._lock:
            self._guard()
            return OrthometricUpload(self, stream=stream)


class OrthometricUpload(_Owner):
    """Context-bound immutable node allocation with native producer readiness.

    nbytes counts the CUDA allocation extent, excluding driver allocator backing.
    Native prepared executions retain this upload and complete
    before releasing use. Caller keeps the CUDA context live through all leases.
    """

    _prefix = "cugeo_local_surface_dem_upload"

    def __init__(self, dem, *, stream):
        self._initialize(dem._library)
        with dem._lock:
            dem._guard()
            pointer, stream_owner = _cuda_stream(stream, "orthometric upload")
            context = cuda_driver.current_context(cuda_driver.driver)
            geometry._invoke(
                self._library.cugeo_local_surface_dem_upload,
                dem._handle,
                context,
                pointer,
                ct.byref(self._handle),
            )

    def _prepare(self, plan, context, rows, stream, output):
        with self._lock:
            self._guard(plan._library)
            geometry._invoke(
                self._library.cugeo_local_surface_geometry_prepare_with_dem,
                plan._handle,
                self._handle,
                context,
                rows,
                stream,
                ct.byref(output),
            )


class SurfaceResources:
    """Convenience pair of explicit host/device owners; caller chooses lifetime."""

    def __init__(self, dem, *, stream, **options):
        with ExitStack() as owners:
            self.dem = owners.enter_context(OrthometricDem(dem, **options))
            self.upload = owners.enter_context(self.dem.prepare(stream=stream))
            self._owners = owners.pop_all()

    def close(self):
        self._owners.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        close_preserving_primary(self.close, error)
