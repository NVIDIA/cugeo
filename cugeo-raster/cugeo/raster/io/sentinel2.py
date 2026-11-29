# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Sentinel-2 compact SAFE catalog with ordinary band readers."""

from __future__ import annotations

from .._affine import Affine, from_native

import ctypes as ct
import operator
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from .. import _core
from .._ffi.lifecycle import HandleLifecycle
from ._catalog import _copy_string
from ._types import _CrsFailure, _crs_value, _metadata_crs
from ._types import CRS


_LIFECYCLE = HandleLifecycle("_product", locks=("_lifecycle_lock",))
_READER_LIFECYCLE = HandleLifecycle("handle")
_SYMBOLS = (
    "cugeo_raster_sentinel2_product_open_v1",
    "cugeo_raster_sentinel2_product_info_v1",
    "cugeo_raster_sentinel2_product_get_bands_v1",
    "cugeo_raster_sentinel2_product_get_band_path_v1",
    "cugeo_raster_sentinel2_product_get_root_v1",
    "cugeo_raster_sentinel2_product_get_processing_baseline_v1",
    "cugeo_raster_sentinel2_product_get_source_text_v1",
    "cugeo_raster_sentinel2_product_open_band_v1",
    "cugeo_raster_sentinel2_product_asset_count_v1",
    "cugeo_raster_sentinel2_product_get_asset_v1",
    "cugeo_raster_sentinel2_product_open_asset",
    "cugeo_raster_sentinel2_product_open_bands_v1",
    "cugeo_raster_sentinel2_reader_band_v1",
    "cugeo_raster_sentinel2_reader_read_many_v1",
    "cugeo_raster_sentinel2_reader_close_v1",
    "cugeo_raster_sentinel2_product_close_v1",
)


class _InfoV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("level", ct.c_uint32),
        ("has_epsg", ct.c_uint32),
        ("epsg", ct.c_uint32),
        ("baseline_major", ct.c_uint32),
        ("baseline_minor", ct.c_uint32),
        ("band_count", ct.c_uint64),
        ("missing_band_count", ct.c_uint64),
    ]


class _BandDescriptorV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("name", ct.c_char * 4),
        ("band_id", ct.c_uint32),
        ("resolution_metres", ct.c_uint32),
        ("present", ct.c_uint32),
    ]


class _AssetDescriptorV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32), ("kind", ct.c_uint32),
        ("resolution_metres", ct.c_uint32), ("present", ct.c_uint32), ("reserved0", ct.c_uint32),
    ]


class _AssetMetadataV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32), ("flags", ct.c_uint32), ("kind", ct.c_uint32),
        ("resolution_metres", ct.c_uint32), ("epsg", ct.c_uint32), ("has_transform", ct.c_uint32),
        ("width", ct.c_uint64), ("height", ct.c_uint64), ("transform", ct.c_double * 6),
        ("has_nodata", ct.c_uint32), ("has_quantification", ct.c_uint32),
        ("nodata", ct.c_double), ("quantification", ct.c_double),
    ]


class _BandMetadataV1(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("name", ct.c_char * 4),
        ("band_id", ct.c_uint32),
        ("resolution_metres", ct.c_uint32),
        ("epsg", ct.c_uint32),
        ("has_nodata", ct.c_uint32),
        ("has_saturated", ct.c_uint32),
        ("source_offset_state", ct.c_uint32),
        ("has_conversion", ct.c_uint32),
        ("has_epsg", ct.c_uint32),
        ("has_transform", ct.c_uint32),
        ("has_quantification", ct.c_uint32),
        ("pixel_interpretation", ct.c_uint32),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
        ("transform", ct.c_double * 6),
        ("quantification", ct.c_double),
        ("source_offset_value", ct.c_double),
        ("scale", ct.c_double),
        ("offset", ct.c_double),
        ("nodata", ct.c_double),
        ("saturated", ct.c_double),
    ]


assert ct.sizeof(_InfoV1) == 48
assert ct.sizeof(_BandDescriptorV1) == 24
assert ct.sizeof(_BandMetadataV1) == 168


def _library() -> Any:
    library = _core._lib()
    if any(not hasattr(library, name) for name in _SYMBOLS):
        raise _core.UnsupportedError(
            "this cugeo-raster native library has no Sentinel-2 product ABI"
        )
    if getattr(library, "_cugeo_raster_sentinel2_v1_bound", False):
        return library
    error = ct.POINTER(_core._Error)
    handle = ct.c_void_p
    size = ct.c_size_t
    status = ct.c_uint32
    library.cugeo_raster_sentinel2_product_asset_count_v1.argtypes = [handle, ct.POINTER(size), error]
    library.cugeo_raster_sentinel2_product_asset_count_v1.restype = status
    library.cugeo_raster_sentinel2_product_get_asset_v1.argtypes = [
        handle, size, ct.POINTER(_AssetDescriptorV1), ct.POINTER(ct.c_char), size,
        ct.POINTER(size), error,
    ]
    library.cugeo_raster_sentinel2_product_get_asset_v1.restype = status
    library.cugeo_raster_sentinel2_product_open_asset.argtypes = [
        handle, ct.c_uint32, ct.c_uint32, ct.POINTER(_AssetMetadataV1), ct.POINTER(handle), ct.POINTER(handle), error,
    ]
    library.cugeo_raster_sentinel2_product_open_asset.restype = status
    library.cugeo_raster_sentinel2_product_open_v1.argtypes = [
        ct.c_char_p,
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_sentinel2_product_info_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_InfoV1),
        error,
    ]
    library.cugeo_raster_sentinel2_product_get_bands_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_BandDescriptorV1),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_sentinel2_product_get_band_path_v1.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_sentinel2_product_get_root_v1.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_sentinel2_product_get_processing_baseline_v1.argtypes = [
        handle, ct.POINTER(ct.c_char), size, ct.POINTER(size), error,
    ]
    library.cugeo_raster_sentinel2_product_get_processing_baseline_v1.restype = status
    library.cugeo_raster_sentinel2_product_get_source_text_v1.argtypes = [
        ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_size_t,
        ct.POINTER(ct.c_size_t), error,
    ]
    library.cugeo_raster_sentinel2_product_get_source_text_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_open_band_v1.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_uint32,
        ct.POINTER(_BandMetadataV1),
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_sentinel2_product_close_v1.argtypes = [
        ct.POINTER(ct.c_void_p),
        error,
    ]
    library.cugeo_raster_sentinel2_product_open_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_info_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_get_bands_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_get_band_path_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_get_root_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_open_band_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_close_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_product_open_bands_v1.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_char_p), ct.c_size_t,
        ct.c_uint32, ct.POINTER(ct.c_void_p), error,
    ]
    library.cugeo_raster_sentinel2_reader_band_v1.argtypes = [
        ct.c_void_p, ct.c_size_t, ct.POINTER(_BandMetadataV1), error,
    ]
    library.cugeo_raster_sentinel2_reader_read_many_v1.argtypes = [
        ct.c_void_p, ct.POINTER(_core._Window), ct.c_size_t,
        ct.POINTER(_core._Jpeg2000BatchOutputV1), ct.POINTER(_core._Jpeg2000BatchOptionsV1),
        ct.c_void_p, ct.POINTER(_core._Jpeg2000BatchReceiptV1), error,
    ]
    library.cugeo_raster_sentinel2_reader_close_v1.argtypes = [ct.POINTER(ct.c_void_p), error]
    library.cugeo_raster_sentinel2_product_open_bands_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_reader_band_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_reader_read_many_v1.restype = ct.c_uint32
    library.cugeo_raster_sentinel2_reader_close_v1.restype = ct.c_uint32
    library._cugeo_raster_sentinel2_v1_bound = True
    return library


@dataclass(frozen=True, slots=True)
class Sentinel2Band:
    """One spectral JP2 referenced by the product metadata."""

    name: str
    resolution_metres: int
    path: str
    present: bool


class Sentinel2SourceOffsetState(Enum):
    """Native source-offset discriminator; only NUMERIC carries a value."""

    ABSENT = 0
    NUMERIC = 1
    NOT_APPLICABLE = 2


@dataclass(frozen=True, slots=True)
class Sentinel2SourceOffset:
    """Source offset in DN units; value is finite for NUMERIC, otherwise None."""

    state: Sentinel2SourceOffsetState
    value: float | None


@dataclass(frozen=True, slots=True)
class Sentinel2Conversion:
    """Finite ordinary-sample coefficients: reflectance = DN * scale + offset."""

    scale: float
    offset: float


@dataclass(frozen=True, slots=True)
class Sentinel2Radiometry:
    """Copied native SAFE facts with optional conversion for ordinary raw DN samples.

    Source offset, nodata and saturation use stored DN units. Conversion and
    special-code availability are independent; reads leave stored samples unchanged.
    Map CRS, GDAL-order affine and source quantification use None for absence.
    """
    name: str
    level: str
    baseline: str
    resolution_metres: int
    transform: Affine | None
    _crs: CRS | _CrsFailure | None = field(hash=False)
    quantification: float | None
    source_offset: Sentinel2SourceOffset
    conversion: Sentinel2Conversion | None
    nodata: float | None
    saturated: float | None
    pixel_interpretation: str | None = None
    source_metadata: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}), hash=False)
    _tags: Mapping[str, str] | None = field(default=None, hash=False, repr=False)

    @property
    def crs(self) -> CRS | None:
        return _crs_value(self._crs)

    def tags(self) -> dict[str, str]:
        """Copy band tags from the native associated catalog snapshot."""
        if self._tags is None:
            error = _core.UnsupportedError("native SAFE band metadata catalog is unavailable")
            error.code = 2
            raise error
        return dict(self._tags)


def _catalog_crs(info: _InfoV1):
    return _metadata_crs(info.epsg if info.has_epsg else None)


def _band_radiometry(
    metadata: _BandMetadataV1, level: str, baseline: str,
    source_metadata: Mapping[str, str] | None = None,
    tags: Mapping[str, str] | None = None,
) -> Sentinel2Radiometry:
    state = Sentinel2SourceOffsetState(metadata.source_offset_state)
    return Sentinel2Radiometry(
        name=metadata.name.decode("ascii"),
        level=level,
        baseline=baseline,
        resolution_metres=metadata.resolution_metres,
        transform=from_native(metadata.transform) if metadata.has_transform else None,
        _crs=_metadata_crs(metadata.epsg if metadata.has_epsg else None),
        quantification=metadata.quantification if metadata.has_quantification else None,
        source_offset=Sentinel2SourceOffset(
            state, metadata.source_offset_value
            if state is Sentinel2SourceOffsetState.NUMERIC else None,
        ),
        conversion=Sentinel2Conversion(metadata.scale, metadata.offset)
        if metadata.has_conversion else None,
        nodata=metadata.nodata if metadata.has_nodata else None,
        saturated=metadata.saturated if metadata.has_saturated else None,
        pixel_interpretation={0: None, 1: "area", 2: "point"}[metadata.pixel_interpretation],
        source_metadata=MappingProxyType(dict(source_metadata or {})),
        _tags=MappingProxyType(dict(tags)) if tags is not None else None,
    )


def _resolution_value(resolution: int | None) -> int:
    if resolution is None:
        return 0
    value = operator.index(resolution)
    if not 1 <= value <= ct.c_uint32(-1).value:
        raise ValueError("resolution_metres must be a positive uint32 integer")
    return value


class _ReaderHandle:
    def __init__(self, handle: ct.c_void_p) -> None:
        self.handle = handle

    def close(self) -> None:
        _READER_LIFECYCLE.close(self, _library().cugeo_raster_sentinel2_reader_close_v1,
                                _core._error, _core._check)

    def __del__(self, abort: Any = _core._abort_process) -> None:
        _READER_LIFECYCLE.finalize(self, abort)


class Sentinel2Reader:
    """Ordered raw spectral bands on one SAFE grid, retained after catalog close."""

    @classmethod
    def _adopt(
        cls, handle: ct.c_void_p, count: int, product: Sentinel2Product, *, dtype: str = "uint16",
    ) -> Sentinel2Reader:
        reader = cls.__new__(cls)
        reader._lifecycle_lock = threading.RLock()
        bands = []
        for index in range(count):
            info = _BandMetadataV1()
            info.abi_size = ct.sizeof(info)
            error = _core._error()
            _core._check(_library().cugeo_raster_sentinel2_reader_band_v1(
                handle, index, ct.byref(info), ct.byref(error),
            ), error)
            bands.append(_band_radiometry(
                info, product.level, product.processing_baseline, product.source_metadata,
            ))
        reader.width, reader.height = info.width, info.height
        reader.bands = tuple(bands)
        reader._dtype = dtype
        reader._owner = _ReaderHandle(handle)
        reader._active_reads = 0
        return reader

    @contextmanager
    def _retain_owner(self) -> Iterator[_ReaderHandle]:
        with self._lifecycle_lock:
            owner = self._owner
            if owner is None:
                raise ValueError("Sentinel2Reader is closed")
            self._active_reads += 1
        try:
            yield owner
        finally:
            with self._lifecycle_lock:
                self._active_reads -= 1

    def read_many(
        self, windows: Any, *, out: Any = None, stream: Any = None, context: Any = None,
        session: Any = None, return_receipt: bool = False,
    ) -> Any:
        """Read raw native samples into packed CUDA NCHW storage.

        Repeated bands and windows keep their requested order. Batch padding is
        permitted. Keep the destination disjoint from other device work.
        When omitted, output uses one exact-size native allocation. An optional
        session supplies the JPEG2000 pool. Returns one receipt on request.
        """
        import numpy as np
        from .._jpeg2000_pool import Jpeg2000Pool
        from ._chips import _allocate_batch_output, _batch_cuda_context
        from ._presentation import _requested_output_bytes
        from ._reader_cuda import _JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES
        from .jpeg2000 import (
            _batch_c_windows, _batch_output, _batch_receipt, _batch_windows,
        )

        normalized = _batch_windows(windows, self.width, self.height)
        width, height = normalized[0][2:]
        shape = (len(normalized), len(self.bands), height, width)
        dtype = np.dtype(self._dtype)
        _requested_output_bytes(shape, dtype.itemsize)
        if session is not None and not isinstance(session, Jpeg2000Pool):
            raise TypeError("session must be a Jpeg2000Pool")
        if session is not None:
            session._require_creator_process()
        with self._retain_owner() as owner:
            if not _core.capabilities()["nvjpeg2k"]:
                raise _core.UnsupportedError("SAFE device batches require nvjpeg2k", code=2)
            with _batch_cuda_context(out, stream, context) as (cp, context_value, stream):
                if out is None:
                    out = _allocate_batch_output(cp, shape, dtype, context_value)
                output, stream_value, stream_owner = _batch_output(out, shape, stream)
                c_windows = _batch_c_windows(normalized)
                options = _core._Jpeg2000BatchOptionsV1()
                options.abi_size = ct.sizeof(options)
                options.context, options.stream = context_value, stream_value
                options.max_compressed_bytes = _JPEG2000_DEFAULT_MAX_COMPRESSED_BYTES
                receipt = _core._Jpeg2000BatchReceiptV1()
                receipt.abi_size = ct.sizeof(receipt)
                error = _core._error()
                with session.clone() if session is not None else nullcontext() as retained_pool:
                    _core._check(_library().cugeo_raster_sentinel2_reader_read_many_v1(
                        owner.handle, c_windows, len(normalized), ct.byref(output), ct.byref(options),
                        None if retained_pool is None else retained_pool._handle, ct.byref(receipt), ct.byref(error),
                    ), error)
        return (out, _batch_receipt(receipt)) if return_receipt else out

    @property
    def closed(self) -> bool:
        return self._owner is None

    def close(self) -> None:
        """Close to new reads while admitted reads finish. Retry an idle close on error."""
        with self._lifecycle_lock:
            if self._owner is not None and self._active_reads == 0:
                self._owner.close()
            self._owner = None

    def __enter__(self) -> Sentinel2Reader:
        if self.closed:
            raise ValueError("Sentinel2Reader is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class Sentinel2AssetKind(str, Enum):
    """Auxiliary image identities from SAFE product metadata."""

    TCI = "TCI"
    SCL = "SCL"
    CLOUD_PROBABILITY = "CLD"
    SNOW_PROBABILITY = "SNW"
    AOT = "AOT"
    WVP = "WVP"


_ASSET_KIND = {
    1: Sentinel2AssetKind.TCI,
    2: Sentinel2AssetKind.SCL,
    3: Sentinel2AssetKind.CLOUD_PROBABILITY,
    4: Sentinel2AssetKind.SNOW_PROBABILITY,
    5: Sentinel2AssetKind.AOT,
    6: Sentinel2AssetKind.WVP,
}
_ASSET_KIND_CODE = {kind: code for code, kind in _ASSET_KIND.items()}


@dataclass(frozen=True)
class Sentinel2AssetDescriptor:
    """Contained path and presence observed when the product opened."""

    kind: Sentinel2AssetKind
    resolution_metres: int
    path: str
    present: bool


@dataclass(frozen=True)
class Sentinel2AssetMetadata:
    """Stored SAFE grid and optional asset-specific sample semantics."""

    kind: Sentinel2AssetKind
    resolution_metres: int
    transform: Affine | None
    _crs: CRS | _CrsFailure | None = field(repr=False)
    nodata: float | None = None
    units: str | None = None
    quantification: float | None = None
    classes: Mapping[int, str] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def crs(self) -> CRS | None:
        return _crs_value(self._crs)


class Sentinel2Product:
    """Catalog of a standalone PSD15 L1B granule or single-granule L1C/L2A SAFE.

    The catalog is not a raster. Select a band with :meth:`open_band`, which
    returns an ordinary :class:`~cugeo.raster.io.DatasetReader`. Band readers stay
    valid after the catalog is closed.
    """

    def __init__(self, path: os.PathLike[str] | str) -> None:
        from ._jpeg2000_queue import QueueGroup

        self._lifecycle_lock = threading.RLock()
        self._read_queues = QueueGroup()
        library = _library()
        self._product = ct.c_void_p()
        error = _core._error()
        try:
            _core._check(
                library.cugeo_raster_sentinel2_product_open_v1(
                    os.fsencode(os.fspath(path)),
                    ct.byref(self._product),
                    ct.byref(error),
                ),
                error,
            )
            self._load()
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_sentinel2_product_close_v1,
                self._product,
                _core._error(),
            )
            raise

    def _load(self) -> None:
        library = _core._lib()
        required = ct.c_size_t()
        error = _core._error()
        _core._check(
            library.cugeo_raster_sentinel2_product_get_root_v1(
                self._product, None, 0, ct.byref(required), ct.byref(error)
            ),
            error,
        )
        buffer = ct.create_string_buffer(required.value)
        error = _core._error()
        _core._check(
            library.cugeo_raster_sentinel2_product_get_root_v1(
                self._product, buffer, len(buffer), ct.byref(required), ct.byref(error)
            ),
            error,
        )
        self.path = os.fsdecode(buffer.value)
        info = _InfoV1()
        info.abi_size = ct.sizeof(info)
        error = _core._error()
        _core._check(
            library.cugeo_raster_sentinel2_product_info_v1(
                self._product, ct.byref(info), ct.byref(error)
            ),
            error,
        )
        self.level = {1: "L1C", 2: "L2A", 3: "L1B"}[info.level]
        catalog = self.metadata_catalog
        self.source_metadata = MappingProxyType({item.key: item.value for domain in catalog.domains if domain.bidx == 0 and domain.name == "" for item in domain.items})
        self.processing_baseline = _copy_string(
            library.cugeo_raster_sentinel2_product_get_processing_baseline_v1, self._product,
        )
        self._crs = _catalog_crs(info)
        descriptors = (_BandDescriptorV1 * info.band_count)()
        for descriptor in descriptors:
            descriptor.abi_size = ct.sizeof(descriptor)
        required = ct.c_size_t()
        error = _core._error()
        _core._check(
            library.cugeo_raster_sentinel2_product_get_bands_v1(
                self._product,
                descriptors,
                len(descriptors),
                ct.byref(required),
                ct.byref(error),
            ),
            error,
        )
        self.bands = tuple(
            Sentinel2Band(
                name=descriptor.name.decode("ascii"),
                resolution_metres=descriptor.resolution_metres,
                path=self._band_path(index),
                present=bool(descriptor.present),
            )
            for index, descriptor in enumerate(descriptors)
        )

    @property
    def assets(self) -> tuple[Sentinel2AssetDescriptor, ...]:
        """Return referenced auxiliary images, including missing files."""
        from ._catalog import _copy_string

        library, count, error = _library(), ct.c_size_t(), _core._error()
        descriptors = []
        with self._lifecycle_lock:
            if self.closed:
                raise ValueError("Sentinel2Product is closed")
            _core._check(library.cugeo_raster_sentinel2_product_asset_count_v1(
                self._product, ct.byref(count), ct.byref(error),
            ), error)
            for index in range(count.value):
                native = _AssetDescriptorV1()
                native.abi_size = ct.sizeof(native)
                path = _copy_string(
                    library.cugeo_raster_sentinel2_product_get_asset_v1,
                    self._product, index, ct.byref(native),
                )
                descriptors.append(Sentinel2AssetDescriptor(
                    _ASSET_KIND[native.kind], native.resolution_metres, path, bool(native.present),
                ))
        return tuple(descriptors)

    def open_asset(
        self, kind: Sentinel2AssetKind | str, *, resolution_metres: int | None = None,
    ) -> Any:
        """Open raw auxiliary samples on their stored grid, retained after catalog close."""
        from ._catalog import _library as catalog_library, copy_owned_catalog
        from ._metadata import _catalog_tags
        from ._reader import DatasetReader
        from .jpeg2000 import Jpeg2000Source

        try:
            kind = Sentinel2AssetKind(kind)
        except ValueError as error:
            raise _core.UnsupportedError("SAFE asset kind is unsupported", code=2) from error
        library, error = _library(), _core._error()
        metadata, handle, details = _AssetMetadataV1(), ct.c_void_p(), ct.c_void_p()
        metadata.abi_size = ct.sizeof(metadata)
        try:
            with self._lifecycle_lock:
                assets = self.assets
                _core._check(library.cugeo_raster_sentinel2_product_open_asset(
                    self._product, _ASSET_KIND_CODE[kind],
                    _resolution_value(resolution_metres), ct.byref(metadata), ct.byref(handle),
                    ct.byref(details), ct.byref(error),
                ), error)
                catalog = copy_owned_catalog(catalog_library(), details)
                descriptor = next(asset for asset in assets if
                                  asset.kind is kind and asset.resolution_metres == metadata.resolution_metres)
                source = Jpeg2000Source._adopt(handle, os.path.join(self.path, descriptor.path))
                handle = ct.c_void_p()
                try:
                    asset = Sentinel2AssetMetadata(
                        kind, metadata.resolution_metres,
                        from_native(metadata.transform) if metadata.has_transform else None,
                        _metadata_crs(metadata.epsg),
                        nodata=metadata.nodata if metadata.has_nodata else None,
                        units=_catalog_tags(catalog, 0, "").get("UNITS"),
                        quantification=metadata.quantification if metadata.has_quantification else None,
                        classes=MappingProxyType({
                            int(code): label for code, label in
                            _catalog_tags(catalog, 0, "SCENE_CLASSIFICATION").items()
                        }),
                    )
                    reader = DatasetReader._from_sentinel2_asset(source, asset)
                    reader._read_queues = self._read_queues.retain()
                    return reader
                except BaseException as primary:
                    from .._ffi.errors import close_preserving_primary
                    close_preserving_primary(source.close, primary)
                    raise
        except BaseException:
            if handle:
                _core._close_raw_handle_or_abort(
                    _core._lib().cugeo_raster_jpeg2000_source_close_v1, handle, _core._error(),
                )
            raise

    @property
    def crs(self) -> CRS | None:
        return _crs_value(self._crs)

    @property
    def metadata_catalog(self):
        if self.closed:
            raise ValueError("Sentinel2Product is closed")
        return _copy_product_catalog(self._product)

    @property
    def subdatasets(self) -> list[str]:
        """Return independent canonical names for the implemented SAFE groups."""
        from ._safe_subdataset import subdataset_names
        with self._lifecycle_lock:
            if self.closed:
                raise ValueError("Sentinel2Product is closed")
            return subdataset_names(self._product)

    def tags(self, ns: str | None = None) -> dict[str, str]:
        from ._metadata import _catalog_tags
        if ns is not None and ns.upper() == "SUBDATASETS":
            if self.closed:
                raise ValueError("Sentinel2Product is closed")
            raise _core.UnsupportedError("raw SUBDATASETS tags are unavailable", code=2)
        return _catalog_tags(self.metadata_catalog, 0, ns or "")

    def _band_path(self, index: int) -> str:
        library = _core._lib()
        required = ct.c_size_t()
        error = _core._error()
        _core._check(
            library.cugeo_raster_sentinel2_product_get_band_path_v1(
                self._product, index, None, 0, ct.byref(required), ct.byref(error)
            ),
            error,
        )
        buffer = ct.create_string_buffer(required.value)
        error = _core._error()
        _core._check(
            library.cugeo_raster_sentinel2_product_get_band_path_v1(
                self._product,
                index,
                buffer,
                len(buffer),
                ct.byref(required),
                ct.byref(error),
            ),
            error,
        )
        return os.fsdecode(buffer.value)

    @property
    def missing_spectral_assets(self) -> tuple[Sentinel2Band, ...]:
        """Referenced spectral JP2s that are absent from this directory."""
        return tuple(band for band in self.bands if not band.present)

    def open_band(self, name: str, *, resolution_metres: int | None = None) -> Any:
        """Open one referenced spectral band as an ordinary dataset reader.

        ``resolution_metres`` may be ``None`` only when the product references
        the band at a single resolution. Explicit values use the integer-index
        protocol and must be in ``[1, 4294967295]``. Non-index values raise
        ``TypeError``; out-of-range values raise ``ValueError``. The reader's
        ``radiometry`` retains native source state and optional conversion.
        Nodata is independently optional; stored samples are unchanged.
        """
        from ._reader import DatasetReader
        from .jpeg2000 import Jpeg2000Source

        if self.closed:
            raise ValueError("Sentinel2Product is closed")
        if not isinstance(name, str):
            raise TypeError("band name must be a string")
        resolution = _resolution_value(resolution_metres)
        metadata = _BandMetadataV1()
        metadata.abi_size = ct.sizeof(metadata)
        handle = ct.c_void_p()
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_sentinel2_product_open_band_v1(
                self._product,
                name.encode("utf-8"),
                resolution,
                ct.byref(metadata),
                ct.byref(handle),
                ct.byref(error),
            ),
            error,
        )
        band_name = metadata.name.decode("ascii")
        relative = next(
            band.path
            for band in self.bands
            if band.name == band_name
            and band.resolution_metres == metadata.resolution_metres
        )
        source = Jpeg2000Source._adopt(handle, os.path.join(self.path, relative))
        from ._metadata import _catalog_tags

        radiometry = _band_radiometry(
            metadata, self.level, self.processing_baseline, self.source_metadata,
            _catalog_tags(source.metadata_catalog, 1, ""),
        )
        try:
            prepared_metadata = _product_metadata(source, radiometry)
        except BaseException as primary:
            from .._ffi.errors import close_preserving_primary
            close_preserving_primary(source.close, primary)
            raise
        reader = DatasetReader._adopt_source(source, prepared_metadata, radiometry=radiometry)
        reader._read_queues = self._read_queues.retain()
        return reader

    def open_bands(
        self, names: Sequence[str], *, resolution_metres: int | None = None,
    ) -> Sentinel2Reader:
        """Open ordered spectral bands on a single projected grid without CUDA."""
        if isinstance(names, str):
            raise TypeError("names must be a sequence of band names")
        names = tuple(names)
        if any(not isinstance(name, str) for name in names):
            raise TypeError("each band name must be a string")
        if any("\x00" in name for name in names):
            raise ValueError("band names must not contain NUL")
        inputs = (ct.c_char_p * len(names))(*(name.encode("utf-8") for name in names))
        handle, error = ct.c_void_p(), _core._error()
        library = _library()
        with self._lifecycle_lock:
            if self.closed:
                raise ValueError("Sentinel2Product is closed")
            _core._check(library.cugeo_raster_sentinel2_product_open_bands_v1(
                self._product, inputs, len(names), _resolution_value(resolution_metres),
                ct.byref(handle), ct.byref(error),
            ), error)
        try:
            return Sentinel2Reader._adopt(handle, len(names), self)
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_sentinel2_reader_close_v1, handle, _core._error(),
            )
            raise

    @property
    def closed(self) -> bool:
        return not bool(self._product)

    def close(self) -> None:
        group = getattr(self, "_read_queues", None)
        if group is not None:
            group.release()
            self._read_queues = None
        _LIFECYCLE.close(
            self,
            _core._lib().cugeo_raster_sentinel2_product_close_v1,
            _core._error,
            _core._check,
        )

    def __enter__(self) -> "Sentinel2Product":
        if self.closed:
            raise ValueError("Sentinel2Product is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else self.level
        return f"<Sentinel2Product {self.path!r} {state}>"

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        _LIFECYCLE.finalize(self, _abort)


def _copy_product_catalog(product):
    from ._catalog import _library as catalog_library, copy_owned_catalog

    library = catalog_library()
    library.cugeo_raster_sentinel2_product_get_metadata_v1.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(_core._Error)]
    library.cugeo_raster_sentinel2_product_get_metadata_v1.restype = ct.c_uint32
    output, error = ct.c_void_p(), _core._error()
    _core._check(library.cugeo_raster_sentinel2_product_get_metadata_v1(product, ct.byref(output), ct.byref(error)), error)
    return copy_owned_catalog(library, output)


def _product_metadata(source, radiometry):
    import dataclasses
    from ._metadata import _jpeg2000_metadata
    from ._types import MetadataStatus

    metadata = _jpeg2000_metadata(source)
    georeference = dataclasses.replace(
        metadata.georeference, transform=radiometry.transform, _crs=radiometry._crs,
        pixel_interpretation=radiometry.pixel_interpretation, nodata=radiometry.nodata,
    )
    conversion = radiometry.conversion
    scale = conversion.scale if conversion is not None else None
    offset = conversion.offset if conversion is not None else None
    band = dataclasses.replace(
        metadata.images[0].band_info[0], nodata=radiometry.nodata, scale=scale, offset=offset,
        scale_status=MetadataStatus.PRESENT if scale is not None else MetadataStatus.ABSENT,
        offset_status=MetadataStatus.PRESENT if offset is not None else MetadataStatus.ABSENT,
    )
    image = dataclasses.replace(metadata.images[0], band_info=(band,))
    return dataclasses.replace(metadata, georeference=georeference, images=(image,))


def _copy_subdataset_catalog(group):
    from ._catalog import _library as catalog_library, copy_owned_catalog

    library = catalog_library()
    library.cugeo_raster_sentinel2_subdataset_get_metadata_v1.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(_core._Error)]
    library.cugeo_raster_sentinel2_subdataset_get_metadata_v1.restype = ct.c_uint32
    output, error = ct.c_void_p(), _core._error()
    _core._check(library.cugeo_raster_sentinel2_subdataset_get_metadata_v1(group, ct.byref(output), ct.byref(error)), error)
    return copy_owned_catalog(library, output)
