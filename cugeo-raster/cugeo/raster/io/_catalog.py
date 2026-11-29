# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy native embedded catalog snapshots without interpreting format text."""

import ctypes as ct
from .. import _core
from ._types import MetadataCatalog, MetadataDomain, MetadataItem, MetadataStatus, MetadataValue


class _MetadataDomainV1(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("flags", ct.c_uint32),
                ("band_index", ct.c_int64), ("kind", ct.c_uint32),
                ("availability", ct.c_uint32), ("listed", ct.c_uint32),
                ("origin", ct.c_uint32), ("item_count", ct.c_uint64),
                ("reserved", ct.c_uint64 * 4)]


def _library():
    library = _core._lib()
    error = ct.POINTER(_core._Error)
    handle = ct.c_void_p
    size = ct.c_size_t
    string = [ct.POINTER(ct.c_char), size, ct.POINTER(size), error]
    library.cugeo_raster_dataset_get_metadata_v1.argtypes = [handle, ct.c_uint64, ct.POINTER(handle), error]
    library.cugeo_raster_dataset_get_metadata_v1.restype = ct.c_uint32
    library.cugeo_raster_jpeg2000_source_get_metadata_v1.argtypes = [handle, ct.POINTER(handle), error]
    library.cugeo_raster_jpeg2000_source_get_metadata_v1.restype = ct.c_uint32
    library.cugeo_raster_metadata_release_v1.argtypes = [handle]
    library.cugeo_raster_metadata_release_v1.restype = None
    library.cugeo_raster_metadata_get_counts_v1.argtypes = [handle, ct.POINTER(size), ct.POINTER(size), ct.POINTER(ct.c_uint32), error]
    library.cugeo_raster_metadata_get_counts_v1.restype = ct.c_uint32
    library.cugeo_raster_metadata_get_domain_v1.argtypes = [handle, size, ct.POINTER(_MetadataDomainV1), error]
    library.cugeo_raster_metadata_get_domain_v1.restype = ct.c_uint32
    library.cugeo_raster_metadata_get_domain_name_v1.argtypes = [handle, size, *string]
    library.cugeo_raster_metadata_get_domain_name_v1.restype = ct.c_uint32
    library.cugeo_raster_metadata_get_item_v1.argtypes = [handle, size, size, ct.c_uint32, *string]
    library.cugeo_raster_metadata_get_item_v1.restype = ct.c_uint32
    library.cugeo_raster_metadata_get_band_text_v1.argtypes = [handle, size, ct.c_uint32, ct.POINTER(ct.c_uint32), *string]
    library.cugeo_raster_metadata_get_band_text_v1.restype = ct.c_uint32
    return library


def _status(code):
    try:
        return (MetadataStatus.ABSENT, MetadataStatus.PRESENT,
                MetadataStatus.UNSUPPORTED, MetadataStatus.UNAVAILABLE)[code]
    except IndexError as error:
        raise _core.CugeoRasterError("unknown native metadata availability") from error


def _copy_string(function, *args):
    required, error = ct.c_size_t(), _core._error()
    _core._check(function(*args, None, 0, ct.byref(required), ct.byref(error)), error)
    if not required.value:
        return None
    buffer = ct.create_string_buffer(required.value)
    _core._check(function(*args, buffer, len(buffer), ct.byref(required), ct.byref(error)), error)
    return buffer.value.decode("utf-8")


def copy_catalog(source, image=None, *, kind="tiff"):
    library, output, error = _library(), ct.c_void_p(), _core._error()
    if kind == "tiff":
        code = library.cugeo_raster_dataset_get_metadata_v1(source, image, ct.byref(output), ct.byref(error))
    elif kind == "jpeg2000":
        code = library.cugeo_raster_jpeg2000_source_get_metadata_v1(source, ct.byref(output), ct.byref(error))
    else:
        raise ValueError("unknown native metadata owner")
    _core._check(code, error)
    return copy_owned_catalog(library, output)


def copy_owned_catalog(library, output):
    """Copy and release an independently owned native metadata catalog."""
    try:
        return _copy(library, output)
    finally:
        library.cugeo_raster_metadata_release_v1(output)


def _copy(library, handle):
    count, bands, discovery, error = ct.c_size_t(), ct.c_size_t(), ct.c_uint32(), _core._error()
    _core._check(library.cugeo_raster_metadata_get_counts_v1(handle, ct.byref(count), ct.byref(bands), ct.byref(discovery), ct.byref(error)), error)
    domains = []
    for index in range(count.value):
        info = _MetadataDomainV1()
        info.abi_size = ct.sizeof(info)
        _core._check(library.cugeo_raster_metadata_get_domain_v1(handle, index, ct.byref(info), ct.byref(error)), error)
        name = _copy_string(library.cugeo_raster_metadata_get_domain_name_v1, handle, index)
        availability = _status(info.availability)
        items = []
        if availability is MetadataStatus.PRESENT:
            for item in range(info.item_count):
                key, value, raw = (_copy_string(library.cugeo_raster_metadata_get_item_v1, handle, index, item, field) for field in range(3))
                items.append(MetadataItem(key, value, raw))
        domains.append(MetadataDomain(int(info.band_index)+1, name, ("key-value", "xml")[info.kind], ("embedded", "encoding", "safe-product", "rpc")[info.origin], availability, bool(info.listed), tuple(items)))
    texts = []
    for field in range(2):
        values = []
        for band in range(bands.value):
            status = ct.c_uint32()
            value = _copy_string(library.cugeo_raster_metadata_get_band_text_v1, handle, band, field, ct.byref(status))
            values.append(MetadataValue(_status(status.value), value))
        texts.append(tuple(values))
    return MetadataCatalog(_status(discovery.value), tuple(domains), *texts)
