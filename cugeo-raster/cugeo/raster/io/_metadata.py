# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container detection, and native and JPEG2000 dataset metadata as the facade's public records."""

from __future__ import annotations

from ..rpc import _RpcSnapshot

from .._affine import from_native

import builtins
import ctypes as ct
import dataclasses
import math
import os
from typing import Any

from .. import _core
from .._ffi.errors import operation_context, CRSError, RasterIOError
from ._abi import (
    _BYTE_ORDERS,
    _COLORS,
    _COMPRESSIONS,
    _CONTAINERS,
    _PIXEL_INTERPRETATIONS,
    _PLANAR,
    _ROLES,
    _SAMPLE_TYPES,
    _BandInfoV1,
    _DatasetInfoV1,
    _GeoreferenceV1,
    _ImageInfoV1,
    _metadata_status,
    _photometric,
    _typed_library,
)
from ._catalog import copy_catalog, _copy_string
from ._types import (
    CRS,
    BandInfo,
    DatasetInfo,
    DType,
    Georeference,
    ImageInfo,
    MetadataStatus,
    _capture_crs,
)
from ._values import ColorInterp


def _unsupported_metadata(field):
    error = _core.UnsupportedError(f"native {field} is unsupported or unavailable")
    error.code = 2
    error.context = {"operation": "dataset.metadata", "origin": "binding", "field": field}
    raise error


def _ordinary_dtype(band):
    if not isinstance(band.dtype, DType) or band.dtype in (DType.UNKNOWN, DType.UNSUPPORTED):
        _unsupported_metadata("dtype")
    return band.dtype.value


def _ordinary_nodata(band):
    import numpy as np

    dtype = np.dtype(_ordinary_dtype(band))
    value = band.nodata
    if value is None:
        return None
    if dtype.kind == "f" and not math.isfinite(value):
        return value
    limits = np.finfo(dtype) if dtype.kind == "f" else np.iinfo(dtype)
    return value if float(limits.min) <= value <= float(limits.max) else None


def _ordinary_band_value(band, field, absent):
    status = getattr(band, field + "_status")
    if status is MetadataStatus.ABSENT:
        return absent
    if status is not MetadataStatus.PRESENT:
        _unsupported_metadata(field)
    value = getattr(band, field)
    if value is None:
        _unsupported_metadata(field)
    return value


_ORDINARY_COLORS = {
    "undefined": ColorInterp.undefined,
    "gray": ColorInterp.gray,
    "red": ColorInterp.red,
    "green": ColorInterp.green,
    "blue": ColorInterp.blue,
    "alpha": ColorInterp.alpha,
    "palette": ColorInterp.palette,
}


def _ordinary_color(band):
    value = _ORDINARY_COLORS.get(band.color_interpretation)
    if value is None:
        _unsupported_metadata("color interpretation")
    return value


def _catalog_tags(catalog, bidx, namespace):
    domain = catalog.domain(bidx, namespace)
    if domain is None or domain.status is MetadataStatus.ABSENT:
        return {}
    if domain.status is not MetadataStatus.PRESENT:
        _unsupported_metadata("metadata domain " + namespace)
    if namespace.startswith("xml"):
        return {namespace: domain.items[0].raw} if domain.items else {}
    values = {}
    for item in domain.items:
        if item.key is not None:
            values[item.key] = item.value
        else:
            key, separator, value = item.raw.partition("=")
            if separator:
                values[key] = value
    return values


def _catalog_namespaces(catalog, bidx):
    if catalog.discovery is not MetadataStatus.PRESENT:
        _unsupported_metadata("metadata namespace discovery")
    return [domain.name for domain in catalog.domains
            if domain.bidx == bidx and domain.name and domain.listed]


def _sampling_nodata(info: ImageInfo) -> tuple[float | None, float]:
    """Selected-image nodata in the stored-sample and output-fill domains."""
    from .._ffi.structures import _ReadSampleValues

    nodata = info.band_info[0].nodata
    sample_type = next(code for code, dtype in _SAMPLE_TYPES.items() if dtype is info.dtype)
    value = _ReadSampleValues()
    value.abi_size = ct.sizeof(value)
    error = _core._error()
    _core._check(_core._lib().cugeo_raster_normalize_read_sample_values(
        sample_type, int(nodata is not None), 0.0 if nodata is None else nodata,
        ct.byref(value), ct.byref(error)), error)
    return (value.source_nodata if value.has_source_nodata else None), value.output_fill


def _record(call: Any, record_type: type[ct.Structure], *args: Any) -> Any:
    value = record_type()
    value.abi_size = ct.sizeof(record_type)
    error = _core._error()
    _core._check(call(*args, ct.byref(value), ct.byref(error)), error)
    return value


def _copy_doubles(call: Any, source: ct.c_void_p) -> tuple[float, ...]:
    required = ct.c_size_t()
    error = _core._error()
    _core._check(call(source, None, 0, ct.byref(required), ct.byref(error)), error)
    if required.value == 0:
        return ()
    buffer = (ct.c_double * required.value)()
    _core._check(
        call(source, buffer, required.value, ct.byref(required), ct.byref(error)),
        error,
    )
    return tuple(float(value) for value in buffer[: required.value])


def _bands(
    library: ct.CDLL, source: ct.c_void_p, image: _ImageInfoV1, catalog
) -> tuple[BandInfo, ...]:
    count = int(image.band_metadata_count)
    native = (_BandInfoV1 * count)()
    for value in native:
        value.abi_size = ct.sizeof(_BandInfoV1)
    required = ct.c_size_t()
    error = _core._error()
    _core._check(
        library.cugeo_raster_dataset_get_band_info_v1(
            source,
            image.image_index,
            native,
            count,
            ct.byref(required),
            ct.byref(error),
        ),
        error,
    )
    if required.value != count:
        raise _core.CugeoRasterError(
            "native band metadata count changed during inspection"
        )
    return tuple(_band_info(value, catalog.descriptions[index], catalog.units[index]) for index, value in enumerate(native))


def _band_info(value: _BandInfoV1, description, unit) -> BandInfo:
    scale_status = _metadata_status(int(value.scale_status), "scale")
    offset_status = _metadata_status(int(value.offset_status), "offset")
    return BandInfo(
        index=int(value.band_index) + 1,
        dtype=_SAMPLE_TYPES.get(int(value.sample_type), DType.UNSUPPORTED),
        bits_per_sample=int(value.bits_per_sample),
        tiff_sample_format=int(value.tiff_sample_format),
        color_interpretation=_COLORS.get(int(value.color_interpretation), "unknown"),
        tiff_extra_sample=int(value.tiff_extra_sample),
        nodata=float(value.nodata) if value.has_nodata else None,
        scale=float(value.scale) if scale_status is MetadataStatus.PRESENT else None,
        offset=float(value.offset) if offset_status is MetadataStatus.PRESENT else None,
        scale_status=scale_status,
        offset_status=offset_status,
        description=description.value, unit=unit.value,
        description_status=description.status, unit_status=unit.status,
    )


@operation_context("dataset.metadata", io=RasterIOError)
def _metadata(source: _core.RasterSource) -> DatasetInfo:
    library = _typed_library()
    handle = source._source
    dataset = _record(library.cugeo_raster_dataset_get_info_v1, _DatasetInfoV1, handle)
    georef = _record(
        library.cugeo_raster_dataset_get_georeference_v1, _GeoreferenceV1, handle
    )
    @operation_context("raster.crs", invalid=CRSError)
    def canonical_crs():
        definition = _copy_string(library.cugeo_raster_dataset_get_crs_definition_v1, handle)
        return CRS.from_wkt(definition) if definition is not None else None
    crs = _capture_crs(canonical_crs)
    rpc_coefficients = _copy_doubles(
        library.cugeo_raster_dataset_get_rpc_coefficients_v1, handle
    )
    images: list[ImageInfo] = []
    for index in range(int(dataset.image_count)):
        value = _record(
            library.cugeo_raster_dataset_get_image_info_v1,
            _ImageInfoV1,
            handle,
            index,
        )
        catalog = copy_catalog(handle, index)
        dtype = _SAMPLE_TYPES.get(int(value.sample_type), DType.UNSUPPORTED)
        images.append(
            ImageInfo(
                index=int(value.image_index),
                role=_ROLES.get(int(value.role), "unknown"),
                width=int(value.width),
                height=int(value.height),
                bands=int(value.bands),
                dtype=dtype,
                ifd_offset=int(value.ifd_offset),
                compression=_COMPRESSIONS.get(int(value.compression), "unknown"),
                tiff_compression=int(value.tiff_compression),
                photometric=_photometric(int(value.photometric)),
                tiff_photometric=int(value.tiff_photometric),
                planar_configuration=_PLANAR.get(
                    int(value.planar_configuration), "unknown"
                ),
                tiff_planar_configuration=int(value.tiff_planar_configuration),
                orientation=int(value.orientation),
                predictor=int(value.predictor),
                tiled=bool(value.properties & (1 << 2)),
                host_read_supported=bool(value.properties & (1 << 3)),
                block_width=int(value.block_width),
                block_height=int(value.block_height),
                rows_per_strip=(
                    int(value.rows_per_strip) if value.rows_per_strip else None
                ),
                chunk_count=int(value.chunk_count),
                sub_ifd_count=int(value.sub_ifd_count),
                overview_count=int(value.overview_count),
                band_info=_bands(library, handle, value, catalog),
                catalog=catalog,
            )
        )
    rpc_snapshot = _RpcSnapshot.capture(rpc_coefficients, images[0].catalog)
    reference = Georeference(
        transform=(
            from_native(tuple(georef.transform))
            if georef.has_transform
            else None
        ),
        _crs=crs,
        pixel_interpretation=_PIXEL_INTERPRETATIONS.get(
            int(georef.pixel_interpretation), "unsupported"
        ),
        geotiff_raster_type=(
            int(georef.geotiff_raster_type) if georef.geotiff_raster_type else None
        ),
        nodata=float(georef.nodata) if georef.has_nodata else None,
        has_rpc=bool(georef.has_rpc),
        _rpcs=rpc_snapshot,
    )
    return DatasetInfo(
        path=source.path,
        container=_CONTAINERS.get(int(dataset.container), "unknown"),
        byte_order=_BYTE_ORDERS.get(int(dataset.byte_order), "unknown"),
        file_size_bytes=int(dataset.file_size_bytes),
        images=tuple(images),
        georeference=reference,
        driver={1: "GTiff", 2: "GTiff"}[int(dataset.container)],
    )


def _container_kind(path: os.PathLike[str] | str) -> str:
    """Identify only the two container families owned by the product reader."""
    try:
        with builtins.open(os.fspath(path), "rb") as open_file:
            header = open_file.read(12)
    except OSError as cause:
        failure = RasterIOError(str(cause), context={"operation": "dataset.open", "origin": "binding"})
        failure.errno = cause.errno
        raise failure from cause
    if header[:4] in (b"II*\x00", b"MM\x00*") or header[:4] in (
        b"II+\x00",
        b"MM\x00+",
    ):
        return "tiff"
    if header == b"\x00\x00\x00\x0cjP  \r\n\x87\n":
        return "jpeg2000"
    if header.startswith(b"\xff\x4f"):
        return "jpeg2000"
    raise _core.UnsupportedError(
        "cugeo.raster.open supports TIFF/BigTIFF, JP2, and raw J2K inputs"
    )


def _jpeg2000_metadata(source: Any) -> DatasetInfo:
    info = source.info
    catalog = source.metadata_catalog
    georeference = source.georeference or Georeference(
        transform=None,
        _crs=None,
        pixel_interpretation=None,
        geotiff_raster_type=None,
        nodata=None,
        has_rpc=False,
        _rpcs=None,
    )
    source_bands = getattr(source, "band_metadata", None)
    owned_bands = source_bands
    scales = (
        tuple(band.scale for band in owned_bands)
        if owned_bands is not None else (None,) * info.components
    )
    offsets = (
        tuple(band.offset for band in owned_bands)
        if owned_bands is not None else (None,) * info.components
    )
    bands = tuple(
        BandInfo(
            index=index + 1,
            dtype=info.dtype,
            bits_per_sample=info.precision,
            tiff_sample_format=None,
            color_interpretation=(
                getattr(source_bands[index], "color_interpretation", "undefined")
                if source_bands is not None
                else "undefined"
            ),
            tiff_extra_sample=None,
            description=catalog.descriptions[index].value, unit=catalog.units[index].value,
            description_status=catalog.descriptions[index].status, unit_status=catalog.units[index].status,
            nodata=(owned_bands[index].nodata if owned_bands is not None else None),
            scale=scales[index],
            offset=offsets[index],
            scale_status=(
                MetadataStatus.PRESENT
                if scales[index] is not None
                else MetadataStatus.ABSENT
            ),
            offset_status=(
                MetadataStatus.PRESENT
                if offsets[index] is not None
                else MetadataStatus.ABSENT
            ),
        )
        for index in range(info.components)
    )
    block_height, block_width = source.block_shape
    image = ImageInfo(
        index=0,
        role="base",
        width=info.width,
        height=info.height,
        bands=info.components,
        dtype=info.dtype,
        ifd_offset=None,
        compression="jpeg2000",
        tiff_compression=None,
        photometric=None,
        tiff_photometric=None,
        planar_configuration=None,
        tiff_planar_configuration=None,
        orientation=None,
        predictor=None,
        tiled=None,
        host_read_supported=False,
        block_width=block_width,
        block_height=block_height,
        rows_per_strip=None,
        chunk_count=None,
        sub_ifd_count=None,
        overview_count=max(0, info.resolution_levels - 1),
        band_info=bands,
        catalog=catalog,
    )
    return DatasetInfo(
        path=source.path,
        container=info.container,
        byte_order="not-applicable",
        file_size_bytes=os.path.getsize(source.path),
        images=(image,),
        georeference=georeference,
        driver={"jp2": "nvJPEG2000", "j2k": "nvJPEG2000"}[info.container],
    )
