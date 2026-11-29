# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ctypes mirrors, code tables and symbol binding of the native dataset descriptors.

``_FlatCudaByteAllocation`` presents one native CUDA allocation as flat bytes.
"""

from __future__ import annotations

import ctypes as ct
from typing import Any

from .. import _core
from .._ffi.structures import (
    _NativeRasterV1,
    _WriterOption, _WriterSessionOptions, _WriterProfileInfo, _WriterBudget,
    _WriteBandMetadataV1, _ReadGeometryRequest,
    _RasterWriteProfileV1,
    _RasterWriteReceiptV1,
)
from ._types import DType, MetadataStatus


class _FlatCudaByteAllocation:
    """Flat CAI view retaining one native CUDA BIP allocation owner."""

    def __init__(self, owner: Any, size: int, *, shape=None, dtype=None, stream=None) -> None:
        self._owner = owner
        self._size = size
        self._shape = (size,) if shape is None else tuple(shape)
        self._typestr = "|u1" if dtype is None else dtype.str
        self._stream = stream

    @property
    def shape(self):
        return self._shape

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        info = self._owner.info
        if info is None:
            raise _core.CugeoRasterError("internal CUDA byte allocation is closed")
        return {
            "version": 3,
            "shape": self._shape,
            "typestr": self._typestr,
            "data": (info.device_pointer, False),
            "strides": None,
            "stream": None if self._stream is None else (1 if self._stream == 0 else self._stream),
        }


class _DatasetInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("container", ct.c_uint32),
        ("byte_order", ct.c_uint32),
        ("file_size_bytes", ct.c_uint64),
        ("image_count", ct.c_uint64),
        ("path_bytes", ct.c_uint64),
        ("geo_key_count", ct.c_uint64),
        ("geo_double_count", ct.c_uint64),
        ("geo_ascii_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _ImageInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("image_index", ct.c_uint64),
        ("role", ct.c_uint32),
        ("sample_type", ct.c_uint32),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("bands", ct.c_uint64),
        ("ifd_offset", ct.c_uint64),
        ("compression", ct.c_uint32),
        ("tiff_compression", ct.c_uint32),
        ("photometric", ct.c_uint32),
        ("tiff_photometric", ct.c_uint32),
        ("planar_configuration", ct.c_uint32),
        ("tiff_planar_configuration", ct.c_uint32),
        ("orientation", ct.c_uint32),
        ("predictor", ct.c_uint32),
        ("properties", ct.c_uint32),
        ("block_layout", ct.c_uint32),
        ("block_width", ct.c_uint64),
        ("block_height", ct.c_uint64),
        ("rows_per_strip", ct.c_uint64),
        ("chunk_count", ct.c_uint64),
        ("sub_ifd_count", ct.c_uint64),
        ("overview_count", ct.c_uint64),
        ("band_metadata_count", ct.c_uint64),
        ("extra_sample_count", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


class _BandInfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("band_index", ct.c_uint64),
        ("sample_type", ct.c_uint32),
        ("bits_per_sample", ct.c_uint32),
        ("tiff_sample_format", ct.c_uint32),
        ("color_interpretation", ct.c_uint32),
        ("tiff_extra_sample", ct.c_uint32),
        ("has_nodata", ct.c_uint32),
        ("scale_status", ct.c_uint32),
        ("offset_status", ct.c_uint32),
        ("nodata", ct.c_double),
        ("scale", ct.c_double),
        ("offset", ct.c_double),
        ("reserved", ct.c_uint64 * 4),
    ]


class _GeoreferenceV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("has_transform", ct.c_uint32),
        ("crs_kind", ct.c_uint32),
        ("pixel_interpretation", ct.c_uint32),
        ("geotiff_raster_type", ct.c_uint32),
        ("has_epsg", ct.c_uint32),
        ("epsg", ct.c_uint32),
        ("has_nodata", ct.c_uint32),
        ("has_rpc", ct.c_uint32),
        ("transform", ct.c_double * 6),
        ("nodata", ct.c_double),
        ("crs_text_bytes", ct.c_uint64),
        ("geo_key_count", ct.c_uint64),
        ("geo_double_count", ct.c_uint64),
        ("rpc_coefficient_count", ct.c_uint64),
        ("reserved", ct.c_uint64 * 4),
    ]


for _record_type, _expected_size in (
    (_DatasetInfoV1, 96),
    (_ImageInfoV1, 192),
    (_BandInfoV1, 104),
    (_GeoreferenceV1, 160),
):
    if ct.sizeof(_record_type) != _expected_size:
        raise ImportError(
            f"{_record_type.__name__} has size {ct.sizeof(_record_type)}, "
            f"expected {_expected_size}"
        )


_SAMPLE_TYPES = {
    0: DType.UNKNOWN,
    1: DType.UINT8,
    2: DType.UINT16,
    3: DType.INT16,
    4: DType.INT32,
    5: DType.FLOAT32,
    6: DType.FLOAT64,
    255: DType.UNSUPPORTED,
}
_CONTAINERS = {1: "classic-tiff", 2: "bigtiff"}
_BYTE_ORDERS = {1: "little", 2: "big"}
_ROLES = {0: "unknown", 1: "base", 2: "overview", 3: "mask", 4: "image"}
_COMPRESSIONS = {
    0: "unknown",
    1: "none",
    2: "lzw",
    3: "jpeg",
    4: "deflate",
    5: "jpeg2000",
    6: "zstd",
    255: "other",
}
_PHOTOMETRICS = {
    0: "unknown",
    1: "white-is-zero",
    2: "black-is-zero",
    3: "rgb",
    4: "palette",
    5: "mask",
    6: "separated",
    7: "ycbcr",
    8: "cielab",
    9: "icclab",
    10: "itulab",
    11: "cfa",
    12: "logl",
    13: "logluv",
    255: "other",
}
_PLANAR = {0: "unknown", 1: "contiguous", 2: "separate", 255: "other"}
_COLORS = {
    0: "unknown",
    1: "gray",
    2: "red",
    3: "green",
    4: "blue",
    5: "alpha",
    6: "palette",
    7: "undefined",
}
_PIXEL_INTERPRETATIONS = {0: None, 1: "area", 2: "point", 255: "unsupported"}
_METADATA_STATUSES = {
    0: MetadataStatus.ABSENT,
    1: MetadataStatus.PRESENT,
    2: MetadataStatus.UNSUPPORTED,
}


def _metadata_status(value: int, name: str) -> MetadataStatus:
    try:
        return _METADATA_STATUSES[value]
    except KeyError as error:
        raise _core.CugeoRasterError(
            f"native {name} metadata status is invalid: {value}"
        ) from error


def _photometric(value: int) -> str:
    return _PHOTOMETRICS.get(value, "other")


def _typed_library() -> ct.CDLL:
    library = _core._lib()
    library.cugeo_raster_raster_write_plan_create_v1.argtypes = [
        ct.POINTER(_RasterWriteProfileV1),
        ct.POINTER(_NativeRasterV1),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_raster_write_plan_create_v1.restype = ct.c_uint32
    library.cugeo_raster_raster_write_plan_execute_v1.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.POINTER(_NativeRasterV1),
        ct.c_uint64,
        ct.c_size_t,
        ct.POINTER(_RasterWriteReceiptV1),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_raster_write_plan_execute_v1.restype = ct.c_uint32
    library.cugeo_raster_raster_write_plan_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_raster_write_plan_close_v1.restype = ct.c_uint32
    library.cugeo_raster_raster_write_plan_release_v1.argtypes = [ct.c_void_p]
    library.cugeo_raster_raster_write_plan_release_v1.restype = None
    library.cugeo_raster_dataset_get_info_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_DatasetInfoV1),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_dataset_get_info_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_get_image_info_v1.argtypes = [
        ct.c_void_p,
        ct.c_uint64,
        ct.POINTER(_ImageInfoV1),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_dataset_get_image_info_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_get_band_info_v1.argtypes = [
        ct.c_void_p,
        ct.c_uint64,
        ct.POINTER(_BandInfoV1),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_dataset_get_band_info_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_get_georeference_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_GeoreferenceV1),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_dataset_get_georeference_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_get_crs_text_v1.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_dataset_get_crs_text_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_get_crs_definition_v1.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_dataset_get_crs_definition_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_get_rpc_coefficients_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_core._Error),
    ]
    library.cugeo_raster_dataset_get_rpc_coefficients_v1.restype = ct.c_uint32
    library.cugeo_raster_writer_normalize_driver.argtypes = [ct.c_char_p, ct.POINTER(ct.c_uint32), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_normalize_driver.restype = ct.c_uint32
    library.cugeo_raster_writer_device_facts.argtypes = [ct.c_uint64, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_int32), ct.POINTER(ct.c_uint64), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_device_facts.restype = ct.c_uint32
    library.cugeo_raster_writer_session_create.argtypes = [ct.c_char_p, ct.POINTER(_RasterWriteProfileV1), ct.POINTER(_WriterOption), ct.c_uint64, ct.POINTER(_WriterSessionOptions), ct.POINTER(ct.c_void_p), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_create.restype = ct.c_uint32
    library.cugeo_raster_writer_session_write.argtypes = [ct.c_void_p, ct.POINTER(_NativeRasterV1), ct.c_uint64, ct.c_size_t, ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_write.restype = ct.c_uint32
    library.cugeo_raster_writer_session_close.argtypes = [ct.c_void_p, ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_close.restype = ct.c_uint32
    library.cugeo_raster_writer_session_abort.argtypes = [ct.c_void_p, ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_abort.restype = ct.c_uint32
    library.cugeo_raster_writer_session_release.argtypes = [ct.c_void_p]
    library.cugeo_raster_writer_session_release.restype = None
    library.cugeo_raster_writer_session_get_receipt.argtypes = [ct.c_void_p, ct.POINTER(_RasterWriteReceiptV1), ct.POINTER(ct.c_uint32), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_get_receipt.restype = ct.c_uint32
    library.cugeo_raster_writer_session_get_budget.argtypes = [ct.c_void_p, ct.POINTER(_WriterBudget), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_get_budget.restype = ct.c_uint32
    library.cugeo_raster_writer_session_get_profile.argtypes = [ct.c_void_p, ct.POINTER(_WriterProfileInfo), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_get_profile.restype = ct.c_uint32
    library.cugeo_raster_writer_session_get_metadata.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_get_metadata.restype = ct.c_uint32
    library.cugeo_raster_writer_session_get_band.argtypes = [ct.c_void_p, ct.c_uint64, ct.POINTER(_WriteBandMetadataV1), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_get_band.restype = ct.c_uint32
    library.cugeo_raster_writer_session_get_overviews.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_get_overviews.restype = ct.c_uint32
    library.cugeo_raster_writer_session_get_rpc.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_get_rpc.restype = ct.c_uint32
    library.cugeo_raster_writer_session_preflight_bands.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_uint64, ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_preflight_bands.restype = ct.c_uint32
    library.cugeo_raster_writer_session_preflight_device.argtypes = [ct.c_void_p, ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_preflight_device.restype = ct.c_uint32
    library.cugeo_raster_writer_session_preflight_window.argtypes = [ct.c_void_p, ct.POINTER(_ReadGeometryRequest), ct.POINTER(_core._Error)]
    library.cugeo_raster_writer_session_preflight_window.restype = ct.c_uint32
    return library
