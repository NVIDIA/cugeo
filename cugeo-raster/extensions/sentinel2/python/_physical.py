# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit native physical preparation and CUDA direct grids."""
from __future__ import annotations

import ctypes as ct
import json

from ..._core import _json_call
from ..._ffi.errors import check_result, error_record, UnsupportedError
from ..._ffi.library import _lib, _abort_process
from ..._ffi.lifecycle import HandleLifecycle
from ..._ffi import arrays, cuda_driver
from ...geolocation import GeolocationGrid
from ..._crs import normalize

class _GridRequest(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("band", ct.c_uint32), ("granule", ct.c_size_t),
                ("width", ct.c_size_t), ("height", ct.c_size_t),
                ("offsets", ct.c_double * 2), ("steps", ct.c_double * 2)]


class _GridFields(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("reserved", ct.c_uint32),
                ("coordinates", ct.c_size_t * 3), ("status", ct.c_size_t),
                ("shape", ct.c_size_t * 2), ("source_shape", ct.c_size_t * 2),
                ("producer_event", ct.c_size_t), ("stream", ct.c_size_t)]


def _library():
    library = _lib()
    error, handle = ct.POINTER(type(error_record())), ct.c_void_p
    library.cugeo_raster_sentinel2_physical_prepare.argtypes = [ct.c_char_p, ct.POINTER(handle), error]
    library.cugeo_raster_sentinel2_physical_prepare.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_inspect.argtypes = [handle, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t), error]
    library.cugeo_raster_sentinel2_physical_inspect.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_grid_prepare_cuda.argtypes = [handle, ct.POINTER(_GridRequest), ct.c_size_t, ct.c_size_t, ct.POINTER(handle), error]
    library.cugeo_raster_sentinel2_physical_grid_prepare_cuda.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_grid_enqueue_cuda.argtypes = [handle, error]
    library.cugeo_raster_sentinel2_physical_grid_enqueue_cuda.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_grid_query.argtypes = [handle, ct.POINTER(ct.c_uint32), error]
    library.cugeo_raster_sentinel2_physical_grid_query.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_grid_wait.argtypes = [handle, error]
    library.cugeo_raster_sentinel2_physical_grid_wait.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_grid_geolocation.argtypes = [handle, ct.POINTER(handle), error]
    library.cugeo_raster_sentinel2_physical_grid_geolocation.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_grid_get_fields.argtypes = [handle, ct.POINTER(_GridFields), error]
    library.cugeo_raster_sentinel2_physical_grid_get_fields.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_close.argtypes = [ct.POINTER(handle), error]
    library.cugeo_raster_sentinel2_physical_close.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_physical_grid_close.argtypes = [ct.POINTER(handle), error]
    library.cugeo_raster_sentinel2_physical_grid_close.restype = ct.c_uint32
    return library


class _PhysicalOwner:
    _lifecycle = HandleLifecycle("_handle", retained=(("_owners", ()),))

    def _require(self):
        if not self._handle:
            from ..._ffi.errors import CugeoRasterError
            failure = CugeoRasterError("physical owner is closed")
            failure.code = 1
            raise failure
        return self._handle

    def close(self):
        self._lifecycle.close(self, self._close_native, error_record, check_result)

    def __enter__(self):
        self._require()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self, _abort=_abort_process):
        self._lifecycle.finalize(self, _abort)


class _Output(_PhysicalOwner):
    def __init__(self, library, stream_owner, context):
        self._handle = ct.c_void_p()
        self._close_native = library.cugeo_raster_sentinel2_physical_grid_close
        self._owners = (stream_owner,)
        self._context = context

    def drain(self):
        if self._handle:
            with cuda_driver.CudaContext(self._context,cuda_driver.driver):
                error=error_record()
                check_result(_library().cugeo_raster_sentinel2_physical_grid_wait(self._require(),ct.byref(error)),error)


class _DeviceField:
    def __init__(self, pointer, shape, dtype, stream, owner):
        self._owner = owner
        self.__cuda_array_interface__ = dict(shape=shape, strides=None, typestr=dtype,
                                            data=(pointer, True), version=3, stream=stream or 1)


class _PhysicalGrid(GeolocationGrid):
    def close(self):
        if getattr(self,"_handle",None):
            self._require()
        if getattr(self,"_physical",None) is not None:
            self._physical.drain()
        super().close()
        self._values = ()
        self._physical = None

    def arrays(self):
        """Return three immutable CuPy coordinate views and a node-status view."""
        import cupy as cp
        self._require()
        return tuple(cp.asarray(field) for field in self._values)

    def query(self):
        self._require()
        complete, error = ct.c_uint32(), error_record()
        check_result(_library().cugeo_raster_sentinel2_physical_grid_query(
            self._physical._require(), ct.byref(complete), ct.byref(error)), error)
        return bool(complete.value)

    def wait(self):
        self._require()
        error = error_record()
        check_result(_library().cugeo_raster_sentinel2_physical_grid_wait(
            self._physical._require(), ct.byref(error)), error)


class PhysicalModel(_PhysicalOwner):
    """Prepare immutable native metadata/calibration/frame and EGM96 terrain.

    Configuration holds product, optional datastrip, extracted calibration
    directory, DEM directory, matched geoid TIFF and memory_budget_bytes.
    Construction loads the optional artifact, fetching/building nothing and
    acquiring no CUDA context. CUDA direct grids remain independently unqualified.
    """
    def __init__(self, configuration):
        self._handle, self._owners = ct.c_void_p(), ()
        self._crs, self._crs_preparation = None, None
        library = _library()
        self._close_native = library.cugeo_raster_sentinel2_physical_close
        configuration = json.dumps(configuration, allow_nan=False).encode("utf-8")
        error = error_record()
        check_result(library.cugeo_raster_sentinel2_physical_prepare(
            configuration, ct.byref(self._handle), ct.byref(error)), error)

    @property
    def info(self):
        result=_json_call(_library().cugeo_raster_sentinel2_physical_inspect, self._require())
        result["external_coordinate_preparation"]=self._crs_preparation
        return result

    def direct_grid(self, band, *, granule=0, shape, offsets, steps, stream=None):
        """Prepare and submit CUDA longitude/latitude/height/status fields.

        Shape is HW. Offsets and signed steps are source pixels with center
        registration. Returned device grids survive model close and are accepted
        by ordinary reproject(src_geoloc_array=...). Generic grid thread/process
        rules apply; native physical retirement may run on another thread.
        Preparation allocates/uploads/waits. Native enqueue makes no explicit
        first-party allocation; opaque driver local memory remains unknown.
        """
        information=self.info
        if not information["device_producer"]:
            raise UnsupportedError("physical CUDA producer is omitted", code=2)
        from ..._grid import _count
        bands = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
        height, width = (_count(v, "node dimension") for v in shape)
        request = _GridRequest(ct.sizeof(_GridRequest), bands.index(band), _count(granule, "granule", zero=True),
                               width, height, (ct.c_double*2)(*offsets), (ct.c_double*2)(*steps))
        selected, stream_owner = arrays._cuda_stream(stream, "physical direct grid")
        context = cuda_driver.current_context(cuda_driver.driver)
        library, error = _library(), error_record()
        output = _Output(library, stream_owner, context)
        check_result(library.cugeo_raster_sentinel2_physical_grid_prepare_cuda(
            self._require(), ct.byref(request), context, selected, ct.byref(output._handle), ct.byref(error)), error)
        try:
            check_result(library.cugeo_raster_sentinel2_physical_grid_enqueue_cuda(output._require(), ct.byref(error)), error)
            fields = _GridFields()
            fields.abi_size = ct.sizeof(fields)
            check_result(library.cugeo_raster_sentinel2_physical_grid_get_fields(
                output._require(), ct.byref(fields), ct.byref(error)), error)
            if self._crs is None:
                self._crs,self._crs_preparation=normalize(information["horizontal_crs"],
                    memory_budget_bytes=information["memory"]["limit_bytes"],
                    retained_input_bytes=information["memory"]["known_retained_bytes"])
            grid = _PhysicalGrid.__new__(_PhysicalGrid)
            grid._initialize("grid", (output,))
            grid._physical = output
            grid._crs = self._crs
            grid._source_shape = tuple(fields.source_shape)
            grid._file_retained_bytes = 0
            grid._values = tuple(_DeviceField(pointer, tuple(fields.shape), "<f8", fields.stream, output)
                                 for pointer in fields.coordinates) + (
                                     _DeviceField(fields.status, tuple(fields.shape), "|u1", fields.stream, output),)
            grid._fields = grid._values[:2]
            check_result(library.cugeo_raster_sentinel2_physical_grid_geolocation(
                output._require(), ct.byref(grid._handle), ct.byref(error)), error)
            return grid
        except BaseException as primary:
            from ..._ffi.errors import close_preserving_primary
            close_preserving_primary(output.close, primary)
            raise
