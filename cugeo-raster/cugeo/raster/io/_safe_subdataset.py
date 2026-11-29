# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rasterio-shaped views over owned native SAFE subdatasets."""

import ctypes as ct
import threading

from .. import _core
from .._affine import from_native
from .._ffi.errors import RasterIOError
from .._ffi.lifecycle import HandleLifecycle
from ._catalog import _copy_string
from .sentinel2 import _copy_subdataset_catalog
from ._metadata import _catalog_tags
from ._presentation import _indexes, _requests, _window
from ._reader import DatasetReader
from ._types import (
    BandInfo, DatasetInfo, DType, Georeference, ImageInfo, MetadataStatus, _metadata_crs,
)
from .sentinel2 import Sentinel2Reader

_LIFECYCLE = HandleLifecycle("_group", locks=("_lifecycle_lock",))


class _GroupIdV1(ct.Structure):
    _fields_ = [(field, ct.c_uint32) for field in
                ("abi_size", "flags", "level", "selector", "epsg", "reserved0")]


class _GroupInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32), ("level", ct.c_uint32),
        ("epsg", ct.c_uint32), ("resolution_metres", ct.c_uint32), ("has_transform", ct.c_uint32),
        ("band_count", ct.c_uint64), ("width", ct.c_uint64), ("height", ct.c_uint64),
        ("transform", ct.c_double * 6), ("rgb_indexes", ct.c_uint32 * 3),
        ("sample_type", ct.c_uint32),
    ]


def _library():
    library = _core._lib()
    if getattr(library, "_cugeo_safe_subdataset_v1_bound", False):
        return library
    error = ct.POINTER(_core._Error)
    handle = ct.c_void_p
    size = ct.c_size_t
    library.cugeo_raster_sentinel2_product_subdataset_count_v1.argtypes = [
        handle, ct.POINTER(size), error,
    ]
    library.cugeo_raster_sentinel2_product_subdataset_count_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_get_subdataset_name_v1.argtypes = [
        handle, size, ct.POINTER(ct.c_char), size, ct.POINTER(size), error,
    ]
    library.cugeo_raster_sentinel2_product_get_subdataset_name_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_get_subdataset_v1.argtypes = [
        handle, size, ct.POINTER(_GroupIdV1), ct.POINTER(ct.c_char), size, ct.POINTER(size), error,
    ]
    library.cugeo_raster_sentinel2_product_get_subdataset_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_subdataset_open_name_v1.argtypes = [
        ct.c_char_p, ct.POINTER(handle), error,
    ]
    library.cugeo_raster_sentinel2_subdataset_open_name_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_subdataset_open_v1.argtypes = [
        ct.POINTER(_GroupIdV1), ct.c_char_p, ct.POINTER(handle), error,
    ]
    library.cugeo_raster_sentinel2_subdataset_open_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1.argtypes = [
        handle, ct.POINTER(ct.c_char), size, ct.POINTER(size), error,
    ]
    library.cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_subdataset_get_info_v1.argtypes = [
        handle, ct.POINTER(_GroupInfoV1), error,
    ]
    library.cugeo_raster_sentinel2_subdataset_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_subdataset_select_bands_v1.argtypes = [
        handle, ct.POINTER(size), size, ct.POINTER(handle), error,
    ]
    library.cugeo_raster_sentinel2_subdataset_select_bands_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_subdataset_close_v1.argtypes = [ct.POINTER(handle), error]
    library.cugeo_raster_sentinel2_subdataset_close_v1.restype = ct.c_uint32
    library._cugeo_safe_subdataset_v1_bound = True
    return library


def subdataset_names(product):
    library, count, error = _library(), ct.c_size_t(), _core._error()
    _core._check(library.cugeo_raster_sentinel2_product_subdataset_count_v1(
        product, ct.byref(count), ct.byref(error),
    ), error)
    query = library.cugeo_raster_sentinel2_product_get_subdataset_name_v1
    return [_copy_string(query, product, index) for index in range(count.value)]


def _subdataset_id(product, index):
    identifier = _GroupIdV1(abi_size=ct.sizeof(_GroupIdV1))
    query = _library().cugeo_raster_sentinel2_product_get_subdataset_v1
    path = _copy_string(query, product, index, ct.byref(identifier))
    return identifier, path


class _StackedDeviceOutput:
    def __init__(self, out, expected, scalar):
        import numpy as np

        try:
            interface = out.__cuda_array_interface__
        except AttributeError as error:
            raise _core.UnsupportedError("SAFE subdatasets require device output", code=2) from error
        if tuple(interface["shape"]) != expected:
            raise ValueError(f"out must have shape {expected}")
        self.owner = out
        shape = (1, 1, *expected) if scalar else (1, *expected)
        strides = interface.get("strides")
        if strides is not None:
            item = np.dtype(interface["typestr"]).itemsize
            image = expected[-2] * expected[-1] * item
            strides = (image, image, *strides) if scalar else (expected[0] * image, *strides)
        self.__cuda_array_interface__ = {**interface, "shape": shape, "strides": strides}


class SafeSubdataset(DatasetReader):
    """One native SAFE raster view opened from a canonical subdataset name."""

    def __init__(self, name):
        if "\x00" in name:
            raise _core.CugeoRasterError("SAFE subdataset names must not contain NUL", code=1)
        library = _library()
        self._open(name, library, library.cugeo_raster_sentinel2_subdataset_open_name_v1,
                   name.encode("utf-8"))

    @classmethod
    def _open_typed(cls, name, identifier, path):
        if "\x00" in path or "\x00" in name:
            raise _core.CugeoRasterError("SAFE subdataset paths and names must not contain NUL", code=1)
        library = _library()
        reader = cls.__new__(cls)
        reader._open(name, library, library.cugeo_raster_sentinel2_subdataset_open_v1,
                     ct.byref(identifier), path.encode("utf-8"))
        return reader

    def _open(self, name, library, opener, *args):
        self._lifecycle_lock = threading.RLock()
        self._group = ct.c_void_p()
        self._format = "safe-subdataset"
        self._product_band = None
        error = _core._error()
        try:
            _core._check(opener(*args, ct.byref(self._group), ct.byref(error)), error)
            self._load_metadata(name)
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_sentinel2_subdataset_close_v1, self._group, _core._error(),
            )
            raise

    def _load_metadata(self, name):
        native, error = _GroupInfoV1(), _core._error()
        native.abi_size = ct.sizeof(native)
        _core._check(_library().cugeo_raster_sentinel2_subdataset_get_info_v1(
            self._group, ct.byref(native), ct.byref(error),
        ), error)
        catalog = _copy_subdataset_catalog(self._group)
        dtype = {1: DType.UINT8, 2: DType.UINT16}[native.sample_type]
        precision = {DType.UINT8: 8, DType.UINT16: 16}[dtype]
        self.level = {1: "L1C", 2: "L2A"}[native.level]
        self.source_metadata = _catalog_tags(catalog, 0, "")
        self.processing_baseline = _copy_string(
            _library().cugeo_raster_sentinel2_subdataset_get_processing_baseline_v1, self._group,
        )
        colors = dict(zip(native.rgb_indexes, ("red", "green", "blue"), strict=True))
        bands = tuple(
            BandInfo(
                index, dtype, precision, None,
                colors.get(index, "undefined"),
                None, None, None, None, MetadataStatus.ABSENT, MetadataStatus.ABSENT,
                description.value, unit.value, description.status, unit.status,
            )
            for index, (description, unit) in enumerate(zip(catalog.descriptions, catalog.units, strict=True), 1)
        )
        self._metadata = DatasetInfo(
            path=name, container="SAFE", byte_order="unknown", file_size_bytes=0,
            images=(ImageInfo(
                index=0, role="image", width=native.width, height=native.height,
                bands=native.band_count, dtype=dtype, ifd_offset=None,
                compression="jpeg2000", tiff_compression=None, photometric=None,
                tiff_photometric=None, planar_configuration=None, tiff_planar_configuration=None,
                orientation=None, predictor=None, tiled=None, host_read_supported=False,
                block_width=None, block_height=None, rows_per_strip=None, chunk_count=None,
                sub_ifd_count=None, overview_count=None, band_info=bands, catalog=catalog,
            ),),
            georeference=Georeference(
                from_native(native.transform) if native.has_transform else None,
                _metadata_crs(native.epsg), "area", None, None, False, None,
            ),
            driver="SENTINEL2",
        )

    def _require_open(self, operation="dataset.metadata"):
        if self.closed:
            if operation == "dataset.read":
                raise RasterIOError("SAFE subdataset is closed", context={"operation": operation, "origin": "binding"})
            raise ValueError("SAFE subdataset is closed")
        return self._group

    def refresh(self):
        return self.metadata

    @property
    def subdatasets(self):
        self._require_open()
        return []

    def tags(self, bidx=0, ns=None):
        if isinstance(ns, str) and ns.upper() == "SUBDATASETS" and bidx == 0:
            self._require_open()
            return {}
        return super().tags(bidx, ns)

    def _select(self, indexes):
        from .sentinel2 import _library as reader_library

        inputs = (ct.c_size_t * len(indexes))(*indexes)
        native, error = ct.c_void_p(), _core._error()
        with self._lifecycle_lock:
            self._require_open("dataset.read")
            _core._check(_library().cugeo_raster_sentinel2_subdataset_select_bands_v1(
                self._group, inputs, len(indexes), ct.byref(native), ct.byref(error),
            ), error)
        try:
            return Sentinel2Reader._adopt(native, len(indexes), self, dtype=self.dtypes[0])
        except BaseException:
            _core._close_raw_handle_or_abort(
                reader_library().cugeo_raster_sentinel2_reader_close_v1, native, _core._error(),
            )
            raise

    def read(
        self, indexes=None, window=None, out=None, *,
        stream=None, context=None, jpeg2000_pool=None, return_receipt=False,
        **options,
    ):
        """Read an exact full-resolution window in requested index order."""
        self._require_open("dataset.read")
        if options:
            raise _core.UnsupportedError("SAFE subdataset read options are unsupported", code=2)
        selected, scalar = _indexes(indexes, self.count)
        from ..windows import Window

        window = Window(0, 0, self.width, self.height) if window is None else (
            _window(window, height=self.height, width=self.width)
        )
        expected = (window.height, window.width)
        if not scalar:
            expected = (len(selected), *expected)
        destination = None if out is None else _StackedDeviceOutput(out, expected, scalar)
        with self._select(selected) as reader:
            array, receipt = reader.read_many(
                (window,), out=destination, stream=stream, context=context,
                session=jpeg2000_pool, return_receipt=True,
            )
        data = (array[0, 0] if scalar else array[0]) if out is None else out
        return (data, receipt) if return_receipt else data

    def read_many(
        self, requests, *, indexes=None, out=None, stream=None, context=None,
        jpeg2000_pool=None, return_receipt=False, **options,
    ):
        """Read uniform raw windows in NCHW order through one native selection."""
        self._require_open("dataset.read")
        if options:
            raise _core.UnsupportedError("SAFE subdataset batch options are unsupported", code=2)
        selected, _ = _indexes(indexes, self.count)
        normalized = _requests(requests)
        if any(request.image != 0 for request in normalized):
            raise ValueError("SAFE subdataset requires image=0")
        with self._select(selected) as reader:
            return reader.read_many(
                tuple(request.window for request in normalized), out=out, stream=stream,
                context=context, session=jpeg2000_pool, return_receipt=return_receipt,
            )

    def sample(self, xy, indexes=None, masked=False, *, stream=None):
        """Raise UnsupportedError (2) for point sampling on a SAFE subdataset."""
        self._require_open("dataset.sample")
        raise _core.UnsupportedError("SAFE subdatasets do not support point sampling", code=2)

    def iter_chips(self, chip_size=256, **options):
        """Raise UnsupportedError (2) for chip iteration on a SAFE subdataset."""
        self._require_open("dataset.read")
        raise _core.UnsupportedError("SAFE subdatasets do not support chip iteration", code=2)

    @property
    def closed(self):
        return not bool(self._group)

    def close(self):
        _LIFECYCLE.close(self, _library().cugeo_raster_sentinel2_subdataset_close_v1,
                         _core._error, _core._check)

    def __del__(self, abort=_core._abort_process):
        if getattr(self, "_group", None):
            _LIFECYCLE.finalize(self, abort)
