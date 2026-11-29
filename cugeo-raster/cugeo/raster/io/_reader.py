# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordinary Rasterio-familiar dataset reader and ``open``."""

from __future__ import annotations

import contextlib
import math
import operator
import os
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from .. import _core
from .. import _read_geometry
from .. import _coordinates
from ..enums import TransformMethod
from .._ffi.errors import (
    CRSError, RasterIOError, UnsupportedError,
    close_preserving_primary, operation_context,
)
from ..windows import _integer_window, bounds as _window_bounds, transform as _window_transform
from .._resampling import admit, imagery_method
from ._chips import (
    _chip_shape,
    _device_batch_indexes,
    _iter_jpeg2000_chips,
    _iter_tiff_chips,
    _read_many_jpeg2000,
    _submit_tiff_many,
)
from ._metadata import (
    _catalog_namespaces,
    _catalog_tags,
    _container_kind,
    _jpeg2000_metadata,
    _metadata,
    _ordinary_band_value,
    _ordinary_color,
    _ordinary_dtype,
    _ordinary_nodata,
    _unsupported_metadata,
)
from ._presentation import (
    _host_receipt,
    _indexes,
    _infer_output_layout,
    _overview_policy,
    _presented_shape,
    _rasterio_out_shape,
    _require_complete_host_batch,
    _requests,
    _validate_host_output,
    _window,
)
from ._reader_cuda import _read_cuda
from ._types import (
    CRS,
    Affine,
    ChipBatch,
    DatasetInfo,
    DType,
    ImageInfo,
    Layout,
    OverviewPolicy,
    RasterWriteProfile,
    Resampling,
)
from ._writer import DatasetWriter
from ._values import BoundingBox, ColorInterp, Profile


class DatasetReader:
    """Rasterio-familiar read-only facade over one owned format source.

    Allocating reads use NumPy in host-only builds without explicit CUDA
    execution requests. Device allocations use CuPy on the current device and
    selected stream.
    Image axes are HW for scalar band selection and CHW otherwise; strides
    determine physical storage. A caller-owned ``out`` selects residency and
    strides and is returned unchanged. TIFF band subsets/reorderings and host
    resampling use native decode/sampling scratch reported in
    :class:`DatasetReadReceipt`. Device routes do not stage through host memory
    and reject unsupported composition before submission.
    """

    @operation_context("dataset.open", io=RasterIOError)
    def __init__(self, path: os.PathLike[str] | str, *, cache_bytes: int = 0) -> None:
        self._read_queue_lock = threading.RLock()
        self._read_queues = None
        self._read_retirements = []
        self._format = _container_kind(path)
        self._product_band = None
        if self._format == "tiff":
            self._source = _core.RasterSource(path, cache_bytes=cache_bytes)
            try:
                self._metadata = _metadata(self._source)
            except BaseException as primary:
                close_preserving_primary(self._source.close, primary)
                raise
        else:
            if cache_bytes:
                raise ValueError("cache_bytes is currently available only for TIFF")
            from .jpeg2000 import Jpeg2000Source

            self._source = Jpeg2000Source(path)
            try:
                self._metadata = _jpeg2000_metadata(self._source)
            except BaseException as primary:
                close_preserving_primary(self._source.close, primary)
                raise

    @classmethod
    @operation_context("dataset.open", io=RasterIOError)
    def _adopt_source(cls, source: Any, metadata: DatasetInfo, *, radiometry: Any = None) -> "DatasetReader":
        reader = cls.__new__(cls)
        reader._read_queue_lock = threading.RLock()
        reader._read_queues = None
        reader._read_retirements = []
        reader._format = "jpeg2000"
        reader._source = source
        reader._product_band = radiometry
        try:
            reader._metadata = metadata
        except BaseException as primary:
            close_preserving_primary(source.close, primary)
            raise
        return reader

    @classmethod
    def _from_sentinel2_asset(cls, source: Any, asset: Any) -> "DatasetReader":
        reader = cls._adopt_source(source, _jpeg2000_metadata(source))
        reader._product_asset = asset
        reader._apply_asset_grid()
        return reader

    def _apply_asset_grid(self) -> None:
        asset = self.sentinel2_asset
        if asset is not None:
            georeference = replace(
                self._metadata.georeference, transform=asset.transform, _crs=asset._crs,
                pixel_interpretation="area", nodata=asset.nodata,
            )
            self._metadata = replace(self._metadata, georeference=georeference)

    @property
    def sentinel2_asset(self) -> Any:
        """Stored SAFE auxiliary image metadata, when opened through the SAFE catalog."""
        return getattr(self, "_product_asset", None)

    def _require_open(self, operation="dataset.metadata") -> Any:
        if self.closed:
            if operation != "dataset.read":
                raise ValueError("DatasetReader is closed")
            raise RasterIOError("DatasetReader is closed", context={"operation": operation, "origin": "binding"})
        return self._source

    @property
    def closed(self) -> bool:
        return self._source.closed

    @property
    def name(self) -> str:
        return self._metadata.path

    @property
    def mode(self) -> str:
        """Opening mode, ``"r"``, including after close."""
        return "r"

    @property
    @operation_context("dataset.metadata", io=RasterIOError)
    def metadata(self) -> DatasetInfo:
        self._require_open("dataset.metadata")
        return self._metadata

    @operation_context("dataset.metadata", io=RasterIOError)
    def _image_info(self, image: int) -> ImageInfo:
        self._require_open("dataset.metadata")
        try:
            index = operator.index(image)
        except TypeError as error:
            raise TypeError("image must be an integer") from error
        if index < 0:
            raise ValueError("image must be nonnegative")
        try:
            return self._metadata.images[index]
        except IndexError as error:
            raise ValueError("dataset image index is unavailable") from error

    def window_transform(self, window) -> Affine:
        return _window_transform(window, self.transform)

    def window_bounds(self, window):
        return _window_bounds(window, self.transform)

    def _coordinate_transform(self):
        self._require_open()
        transform = self._metadata.georeference.transform
        if transform is None:
            error = UnsupportedError("missing capability: dataset has no stored affine transform")
            error.code = 2
            raise error
        return transform

    @operation_context("dataset.xy")
    def xy(self, row, col, z=None, offset="center", transform_method=TransformMethod.affine, **rpc_options):
        """Map finite real rows/columns to X/Y in the dataset's coordinate units.

        Accept scalars or 1-D host vectors with scalar/length-one broadcasting.
        Scalar pairs return floats; vectors return detached float64 arrays.
        Offsets are center, ul, ur, ll or lr. Coordinates are never clamped.
        Select affine (default) or RPC with transform_method. RPC uses WGS84
        lon/lat, Z in metres and retained native DEM/options when supplied.
        Missing selected georeferencing raises code 2; RPC point failures use
        code None before rounding. Closed readers raise ValueError.
        """
        from ..transform import xy
        return xy(self._selected_transform(transform_method), row, col, z, offset, **rpc_options)

    @operation_context("dataset.index")
    def index(self, x, y, z=None, op=None, transform_method=TransformMethod.affine, **rpc_options):
        """Return unclamped Python (row,column) integers for finite real scalars.

        Apply the checked native inverse, then exact floor with no snapping.
        A supplied callable receives continuous row and column separately;
        each result is int-converted and callable/conversion errors propagate.
        Select affine (default) or RPC with transform_method. RPC point
        failures raise code None before op. Missing selected georeferencing
        raises code 2. Closed readers raise ValueError. No imagery decode or
        CUDA context is required; RPC DEM options prepare native resources.
        """
        x, y = _coordinates.finite_scalar(x), _coordinates.finite_scalar(y)
        if transform_method == TransformMethod.affine and z is None and not rpc_options:
            return _coordinates.index(self._coordinate_transform(), x, y, op)
        selected = self._selected_transform(transform_method)
        if transform_method == TransformMethod.rpcs:
            from ..transform import RPCTransformer
            with RPCTransformer._bounded(selected, rpc_options) as owner:
                return owner._index(x, y, z, op)
        from ..transform import rowcol
        row, col = rowcol(selected, x, y, z, op, **rpc_options)
        return int(row), int(col)

    def _selected_transform(self, method):
        self._require_open()
        if method == TransformMethod.affine:
            return self._coordinate_transform()
        if method != TransformMethod.rpcs:
            raise ValueError("unknown coordinate transform method")
        if not self.metadata.georeference.has_rpc:
            raise UnsupportedError("missing capability: dataset has no RPC metadata", code=2)
        return self.tags(ns="RPC")

    @operation_context("dataset.sample")
    def sample(self, xy, indexes=None, masked=False, *, stream=None):
        """Sample GPU float32/float64 X/Y pairs of shape (N,2) in dataset units.

        Return native-dtype CuPy (N,selected_bands), including scalar indexes.
        Preserve point/band order and repetitions and stored invalid samples.
        Exact-floor inverse coordinates outside half-open coverage or nonfinite
        coordinates receive first-band nodata or zero. Requires a stored affine
        and an admitted native GPU codec; no reprojection or calibration applies.
        masked=True is unsupported (2). Work joins the current/supplied stream;
        bounded planning and SDK calls may block. Retain the borrowed CUDA
        context through reader close; coordinates and output are retained until
        completion. Output survives reader close. Host iterables are rejected.
        """
        from ._point_sampling import sample
        return sample(self, xy, indexes, masked, stream)

    @property
    def driver(self) -> str:
        self._require_open()
        return self._metadata.driver

    @property
    def width(self) -> int:
        return self.metadata.images[0].width

    @property
    def height(self) -> int:
        return self.metadata.images[0].height

    @property
    def count(self) -> int:
        return self.metadata.images[0].bands

    @property
    def dtypes(self) -> tuple[str, ...]:
        return tuple(_ordinary_dtype(band) for band in self._metadata_bands())

    @operation_context("dataset.metadata", io=RasterIOError)
    def _metadata_bands(self):
        image = self.metadata.images[0]
        if len(image.band_info) != image.bands:
            _unsupported_metadata("complete per-band metadata")
        return image.band_info

    @property
    def shape(self) -> tuple[int, int]:
        image = self.metadata.images[0]
        return image.height, image.width

    @property
    def indexes(self) -> tuple[int, ...]:
        return self.metadata.images[0].indexes

    @property
    @operation_context("raster.crs", invalid=CRSError)
    def crs(self) -> CRS | None:
        self._require_open()
        return self._metadata.georeference.crs

    @property
    def transform(self) -> Affine:
        self._require_open()
        value = self._metadata.georeference.transform
        return Affine.identity() if value is None else value

    @property
    def bounds(self) -> BoundingBox:
        transform = self.transform
        return BoundingBox(*_coordinates.array_bounds(transform, self.height, self.width))

    @property
    def res(self) -> tuple[float, float]:
        transform = self.transform
        return math.hypot(transform.a, transform.d), math.hypot(transform.b, transform.e)

    @property
    def nodatavals(self) -> tuple[float | None, ...]:
        return tuple(_ordinary_nodata(band) for band in self._metadata_bands())

    @property
    def nodata(self) -> float | None:
        return self.nodatavals[0]

    @property
    def scales(self) -> tuple[float, ...]:
        """Per-band scale in ``raw * scale + offset``; 1.0 when absent."""
        return tuple(
            _ordinary_band_value(band, "scale", 1.0)
            for band in self._metadata_bands()
        )

    @property
    def offsets(self) -> tuple[float, ...]:
        """Per-band offset in ``raw * scale + offset``; 0.0 when absent."""
        return tuple(
            _ordinary_band_value(band, "offset", 0.0)
            for band in self._metadata_bands()
        )

    @property
    def descriptions(self) -> tuple[str | None, ...]:
        return tuple(_ordinary_band_value(band, "description", None) or None
                     for band in self._metadata_bands())

    @property
    def units(self) -> tuple[str | None, ...]:
        return tuple(_ordinary_band_value(band, "unit", None) or None
                     for band in self._metadata_bands())

    @property
    def colorinterp(self) -> tuple[ColorInterp, ...]:
        return tuple(_ordinary_color(band) for band in self._metadata_bands())

    @property
    def block_shapes(self) -> list[tuple[int, int]]:
        image = self.metadata.images[0]
        if not image.block_width or not image.block_height:
            _unsupported_metadata("block geometry")
        return [(image.block_height, image.block_width) for _ in self._metadata_bands()]

    @property
    def meta(self) -> dict:
        return dict(driver=self.driver, dtype=self.dtypes[0], nodata=self.nodata,
                    width=self.width, height=self.height, count=self.count,
                    crs=self.crs, transform=self.transform)

    @property
    def profile(self) -> Profile:
        value = Profile(self.meta)
        blocks = self.block_shapes
        value.update(blockxsize=blocks[0][1], blockysize=blocks[0][0],
                     tiled=all(width != self.width for _, width in blocks))
        structure = self.tags(ns="IMAGE_STRUCTURE")
        for source, key in (("COMPRESSION", "compress"), ("INTERLEAVE", "interleave"),
                            ("SOURCE_COLOR_SPACE", "photometric")):
            if source in structure:
                value[key] = structure[source].lower()
        return value

    @property
    def radiometry(self) -> Any | None:
        """Native SAFE source state and optional conversion; None for other datasets."""
        self._require_open()
        return self._product_band

    @property
    def rpcs(self):
        """Return an owned RPC value, or None for proven absence; no CUDA."""
        return self.metadata.georeference.rpcs

    @operation_context("dataset.metadata", io=RasterIOError)
    def tags(self, bidx: int = 0, ns: str | None = None) -> dict[str, str]:
        """Return detached embedded tags for dataset zero or a one-based band."""
        self._require_open()
        index = operator.index(bidx)
        if index < 0 or index > self.count:
            raise ValueError("bidx must be 0 or a 1-based band index")
        if ns is not None and not isinstance(ns, str):
            raise TypeError("namespace must be a string or None")
        namespace = ns or ""
        return _catalog_tags(self.metadata.images[0].catalog, index, namespace)

    @operation_context("dataset.metadata", io=RasterIOError)
    def tag_namespaces(self, bidx: int = 0) -> list[str]:
        """Return a detached list of listed native domains in catalog order."""
        self._require_open()
        index = operator.index(bidx)
        if not 0 <= index <= self.count:
            raise ValueError("bidx must be 0 or a 1-based band index")
        return _catalog_namespaces(self.metadata.images[0].catalog, index)

    @operation_context("dataset.metadata", io=RasterIOError)
    def refresh(self) -> DatasetInfo:
        source = self._require_open("dataset.metadata")
        if self._format == "tiff":
            replacement = source.reopen()
            try:
                metadata = _metadata(replacement)
            except BaseException:
                replacement.close()
                raise
            self._source, self._metadata = replacement, metadata
        else:
            self._metadata = _jpeg2000_metadata(source) if self._product_band is None else self._metadata
            self._apply_asset_grid()
        return self._metadata

    def submit(
        self, indexes: int = 1, *, out: Any, stream: int | Any = None,
        out_dtype: Any | None = None,
        decoder_slots: int | str = "auto", jpeg2000_pool: Any | None = None,
        max_compressed_bytes: int = 256 * 1024 * 1024,
    ) -> Any:
        """Submit a full native-resolution JPEG2000 band into caller CUDA output.

        SAFE band readers share one submitting thread and bounded decoder slots
        per context/pool configuration. Tiles from later reads can start before
        earlier bands finish. ``pending.complete()`` returns ``(out, receipt)``.
        ``query()``, ``complete()``, and ``close()`` observe asynchronous errors.
        Busy returns None without submission. Outputs must be disjoint from
        pending reads in the same catalog/context across pool and slot settings.
        They require the exact native shape and an admitted destination dtype.
        Conversion accepts positive destination strides. Identity reads accept
        row padding. Samples retain stored DN without resampling or
        radiometric conversion. Supplied output determines dtype after
        normalizing ``out_dtype``.

        Preparation can read compressed bytes and allocate on the caller thread.
        Producer fences are recorded before return; decode and completion waits
        run on the queue thread. The producer stream must outlive pending close;
        the borrowed context must outlive the catalog, readers, and pending
        owners that retain its queue. Pending reads survive reader and catalog
        closure. Close these owners before context teardown.
        """
        from ._dtype import normalize
        normalize(out_dtype)
        source = self._require_open("dataset.read")
        if self._format != "jpeg2000" or source.info.components != 1:
            raise _core.UnsupportedError("asynchronous band reads require single-component JPEG2000")
        source._require_creator_process()
        if operator.index(indexes) != 1:
            raise ValueError("indexes must be 1 for a single-band read")
        if not _core.capabilities()["nvjpeg2k"]:
            raise _core.UnsupportedError("asynchronous band reads require the nvjpeg2k feature")
        if source.info.tile_x_origin or source.info.tile_y_origin:
            raise _core.UnsupportedError("queued JPEG2000 reads require zero tile origins")
        if decoder_slots != "auto":
            decoder_slots = operator.index(decoder_slots)
            if decoder_slots <= 0:
                raise ValueError("decoder_slots must be positive or 'auto'")
        maximum = operator.index(max_compressed_bytes)
        if maximum <= 0:
            raise ValueError("max_compressed_bytes must be positive")
        from ._masks_cuda import _descriptor
        raster, interface = _descriptor(out, writable=True)
        if tuple(interface["shape"]) != (source.info.height, source.info.width):
            raise ValueError("out must have the full native band shape")
        import numpy as np
        if np.dtype(interface["typestr"]) == np.dtype(source.info.dtype.value):
            from ._reader_cuda import _packed_cuda_output
            _packed_cuda_output(_core._cuda_interface(out, writable=True)[0], source.info.dtype)
        from ._jpeg2000_queue import QueueGroup

        interface = {**interface, "shape": (int(raster.height), int(raster.width)),
                     "strides": (int(raster.row_stride_bytes), int(raster.pixel_stride_bytes)),
                     "data": (int(raster.data), False)}
        with self._read_queue_lock:
            self._require_open()
            group = self._read_queues
            if group is None:
                group = self._read_queues = QueueGroup()
            return group.submit(source, out, stream, decoder_slots, jpeg2000_pool,
                                maximum, (raster, interface))


    @operation_context("dataset.read", io=RasterIOError)
    def read(
        self,
        indexes: int | Sequence[int] | None = None,
        window: _core.Window | Sequence[Sequence[float | None] | slice] | None = None,
        out: Any | None = None,
        *,
        out_shape: Sequence[int] | None = None,
        out_dtype: Any | None = None,
        boundless: bool = False,
        fill_value: float | None = None,
        masked: bool = False,
        resampling: Resampling = Resampling.nearest,
        overview_policy: str | OverviewPolicy = OverviewPolicy.AUTO,
        image: int = 0,
        policy: _core.ReadPolicy | None = None,
        memory_budget_bytes: int | None = None,
        backend: str | _core.ReadBackendPolicy | None = None,
        allow_sub_batches: bool | None = None,
        max_workers: int | None = None,
        cancellation: _core.ReadCancellation | None = None,
        stream: int | Any | None = None,
        context: int | Any | None = None,
        max_compressed_bytes: int | None = None,
        device_scratch_bytes: int | None = None,
        pinned_scratch_bytes: int | None = None,
        decoder_partitions: int | str = "auto",
        discard_levels: int | None = None,
        jpeg2000_pool: Any | None = None,
        return_receipt: bool = False,
    ) -> Any:
        """Read bands into caller-owned NumPy or CUDA Array Interface output.

        ``out_dtype`` accepts NumPy dtype spellings and defaults to source type.
        A supplied ``out`` wins after dtype normalization. Host TIFF converts
        all six native types; device codecs retain their source profiles and
        convert into all six destination types. Metadata and masks remain
        source-derived. Explicit fill converts directly to
        destination with saturation and half ties away from zero.

        ``out_shape`` follows Rasterio's ``(bands, height, width)`` spelling,
        or ``(height, width)`` when ``indexes`` is a scalar.  Host reads support
        nearest and bilinear resampling. JPEG2000 defaults to GDAL-style
        automatic codestream-resolution selection; ``overview_policy="base"``
        forces exact level-zero resampling. Full native or exact selected-
        resolution reads and level-zero full-source affine reads use bounded
        tile-aligned multi-stream plans. Residual reduced-resolution affine
        work uses the selected caller stream. Native nearest finishing supports
        scalar, ordered/repeated bands and positive-stride HW/CHW output of
        any native destination dtype. Bounded explicit fill replaces each band's mask-zero
        samples; explicit boundless windows fill padding only. Composed plain
        arrays retain resources through asynchronous retirement; receipts wait.
        ``jpeg2000_pool`` selects the shared
        direct JPEG2000 executor; omission uses the context default. Scratch
        limits inherit its immutable capacities. Completed receipts observe and close executions before returning. Direct partitioned reads reuse bounded
        source-owned streams, preparations and one host controller.
        Cached preparations retain the selected pool, its resources and any
        admission reservation. The CUDA context remains a caller-owned borrow;
        keep it live through dataset close. Close the dataset and remaining
        pool references before explicitly closing resources, and shut down the
        context default before context reset or destruction. Deferred finalization
        still needs that live context.

        Bilinear sampling rejects nodata in any source band before selection
        and fills every invalid output band with the selected image's nodata,
        converted to the output dtype. Missing or out-of-range declarations
        do not mask samples and use zero fill. See ``docs/pixel-contract.md`` for contributor
        normalization. Host nearest reads convert each selected native sample.
        Raw and exact codec-resolution reads preserve samples.
        """
        from . import _dtype
        normalized_dtype = _dtype.normalize(out_dtype)
        from ._masks import validate_masked
        validate_masked(masked, out)
        if out is not None and out_shape is not None:
            raise ValueError("out and out_shape are mutually exclusive")
        if jpeg2000_pool is not None and self._format != "jpeg2000":
            raise ValueError("jpeg2000_pool applies only to JPEG2000")
        started = time.perf_counter_ns()
        source = self._require_open("dataset.read")
        info = self._image_info(image)
        if info.dtype in (DType.UNKNOWN, DType.UNSUPPORTED):
            from ._masks import unsupported
            unsupported("source sample dtype")
        selected_indexes, scalar_index = _indexes(indexes, info.bands)
        method = admit(resampling, "dataset read")
        selected_overview_policy = _overview_policy(overview_policy)
        window_is_default = window is None
        if not isinstance(boundless, bool):
            raise TypeError("boundless must be a bool")
        boundless = boundless if not window_is_default else False
        selected_window = (
            _core.Window(0, 0, info.width, info.height)
            if window is None
            else _window(window, height=info.height, width=info.width, boundless=boundless)
        )
        requested_size = _rasterio_out_shape(
            out_shape,
            band_count=len(selected_indexes),
            scalar_index=scalar_index,
        )

        geometry = None
        if out is None:
            geometry = _read_geometry.normalize(selected_window, info, requested_size,
                                                boundless=boundless, fill_value=fill_value)
        allocated_output = out is None
        backend_value = getattr(backend, "value", backend)
        device_backend = (
            backend_value == "nvtiff" if self._format == "tiff"
            else backend_value in ("nvjpeg2k", "nvimagecodec")
        )
        device_output = (
            allocated_output and (_core.capabilities()["cuda"] or stream is not None
                                  or context is not None or device_backend)
        ) or hasattr(out, "__cuda_array_interface__")
        if allocated_output and not device_output and backend is not None:
            from .._operations.read_requests import _read_backend_policy
            _read_backend_policy(backend)
        if self._format == "jpeg2000" and not device_output:
            admit(method, "host JPEG2000 read", ())
        if (device_output and fill_value is not None and not boundless
            and not ((self._format == "jpeg2000" and method is Resampling.nearest
                      and getattr(backend, "value", backend) in (None, "nvjpeg2k"))
                     or (self._format == "tiff" and method is Resampling.nearest
                         and getattr(backend, "value", backend) in (None, "nvtiff")))):
            from ._masks import unsupported
            unsupported("device bounded explicit-fill mask composition")
        if device_output:
            if self._format == "tiff":
                admit(method, "TIFF device read", (Resampling.nearest, Resampling.bilinear))
            elif backend_value == "nvimagecodec":
                admit(method, "nvImageCodec JPEG2000 read", (Resampling.nearest,))

        import numpy as np
        if out is None:
            destination_dtype = np.dtype(info.dtype.value) if normalized_dtype is None else normalized_dtype
        elif hasattr(out, "__cuda_array_interface__"):
            destination_dtype = np.dtype(out.__cuda_array_interface__["typestr"])
        else:
            if type(out) is not np.ndarray:
                raise TypeError("host out must be an exact NumPy ndarray")
            destination_dtype = out.dtype
        _dtype.admit(destination_dtype)
        output_size = requested_size
        if out is not None:
            interface = getattr(out, "__cuda_array_interface__", None)
            shape = tuple(interface["shape"] if interface is not None else out.shape)
            expected_rank = 2 if scalar_index else 3
            if len(shape) != expected_rank or (not scalar_index and shape[0] != len(selected_indexes)):
                raise ValueError("out for a scalar band index must be HW" if scalar_index else "out for an index sequence must be CHW with matching bands")
            if any(size <= 0 for size in shape):
                raise ValueError("out dimensions must be positive")
            output_size = shape[-2:]
        if geometry is None:
            geometry = _read_geometry.normalize(selected_window, info, output_size,
                                                boundless=boundless, fill_value=fill_value)
        empty = not geometry.has_source_map
        if empty:
            if boundless and (method is not Resampling.nearest or
                              any(v != int(v) for v in selected_window.flatten())):
                _read_geometry.admit(geometry)
        elif device_output:
            if backend_value == "nvimagecodec":
                _read_geometry.admit(geometry)
                selected_window = _integer_window(selected_window)

        tiff_plan = None
        if allocated_output and device_output and self._format == "tiff" and method is Resampling.nearest:
            from ._tiff_pixels_cuda import prepare_allocating
            tiff_plan = prepare_allocating(source, info, selected_indexes, selected_window, geometry,
                image=image, policy=policy, memory_budget_bytes=memory_budget_bytes,
                backend=backend, allow_sub_batches=allow_sub_batches, max_workers=max_workers,
                cancellation=cancellation, max_compressed_bytes=max_compressed_bytes,
                device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
                discard_levels=discard_levels, pool=jpeg2000_pool,
                decoder_partitions=decoder_partitions, destination_dtype=destination_dtype)
        with contextlib.ExitStack() if tiff_plan is not None else contextlib.nullcontext() as preflight:
            if tiff_plan is not None:
                preflight.callback(tiff_plan.close)
            if allocated_output and not device_output:
                out = np.empty(_presented_shape(
                    height=geometry.output_height, width=geometry.output_width,
                    bands=len(selected_indexes), scalar_index=scalar_index,
                ), dtype=destination_dtype)
            elif allocated_output:
                try:
                    import cupy as cp
                except ImportError as error:
                    failure = _core.UnsupportedError("allocating file reads require CuPy")
                    if tiff_plan is not None:
                        failure.code = 2
                    raise failure from error
                cp.cuda.runtime.getDevice()
                if stream is None:
                    stream = cp.cuda.get_current_stream()
                allocation_stream = cp.cuda.ExternalStream(
                    _core._cuda_stream(stream, "file allocation")[0]
                )
                height, width = geometry.output_height, geometry.output_width
                with allocation_stream:
                    if scalar_index:
                        out = cp.empty((height, width), dtype=destination_dtype)
                    else:
                        out = cp.empty((height, width, len(selected_indexes)), dtype=destination_dtype).transpose(2, 0, 1)
            if empty:
                if not return_receipt:
                    return out
                from dataclasses import replace
                receipt = _host_receipt(
                    info, selected_window, selected_indexes, out, "single-band" if scalar_index else "bip",
                    method, selected_overview_policy, None, route="empty-read",
                    hidden_copy_bytes=0, transient_extra_bytes=0, operation_extra_allocations=1,
                    started=started, memory_accounting="exact-known-cugeo-raster-memory",
                    resampling_executed=False,
                )
                return out, replace(receipt, output_residency="cuda-device" if device_output else "host",
                                    synchronized=not device_output,
                                    caller_output_bytes=0 if allocated_output else receipt.caller_output_bytes,
                                    allocated_output_bytes=receipt.caller_output_bytes if allocated_output else 0,
                                    codec="none", parser="none", decoder_partitions_effective=0,
                                    requested_window=tuple(geometry.requested),
                                    effective_window=tuple(geometry.effective),
                                    coverage_window=tuple(geometry.coverage))
            if out is not None and hasattr(out, "__cuda_array_interface__"):
                with allocation_stream if allocated_output else contextlib.nullcontext():
                    if tiff_plan is not None:
                        preflight.pop_all()
                    return _read_cuda(
                        self,
                        source,
                        info,
                        selected_indexes,
                        scalar_index,
                        selected_window,
                        out,
                        window_is_default=window_is_default,
                        requested_size=requested_size,
                        geometry=geometry,
                        resampling=method,
                        overview_policy=selected_overview_policy,
                        image=image,
                        policy=policy,
                        memory_budget_bytes=memory_budget_bytes,
                        backend=backend,
                        allow_sub_batches=allow_sub_batches,
                        max_workers=max_workers,
                        cancellation=cancellation,
                        stream=stream,
                        context=context,
                        max_compressed_bytes=max_compressed_bytes,
                        device_scratch_bytes=device_scratch_bytes,
                        pinned_scratch_bytes=pinned_scratch_bytes,
                        decoder_partitions=decoder_partitions,
                        discard_levels=discard_levels,
                        jpeg2000_pool=jpeg2000_pool,
                        return_receipt=return_receipt,
                        started=started,
                        allocated_output=allocated_output,
                        tiff_plan=tiff_plan,
                    )
        if stream is not None:
            raise ValueError("stream is valid only with CUDA Array Interface out")
        if (
            any(
                value is not None
                for value in (
                    context,
                    max_compressed_bytes,
                    device_scratch_bytes,
                    pinned_scratch_bytes,
                )
            )
            or discard_levels is not None
            or decoder_partitions != "auto"
        ):
            raise ValueError(
                "context, codec capacity, scratch, decoder_partitions, and "
                "discard_levels require CUDA Array Interface out"
            )

        import numpy as np

        if out is not None and type(out) is not np.ndarray:
            raise TypeError("host out must be an exact NumPy ndarray")
        selected_layout, output_size = _infer_output_layout(
            out, dtype=destination_dtype, band_count=len(selected_indexes), scalar_index=scalar_index,
            requested_size=requested_size,
        )
        output_shape = _presented_shape(
            height=output_size[0], width=output_size[1],
            bands=len(selected_indexes), scalar_index=scalar_index,
        )
        _validate_host_output(out, dtype=destination_dtype, shape=output_shape, layout=selected_layout)
        destination = out

        full_indexes = tuple(range(1, info.bands + 1))
        direct = (
            not boundless and fill_value is None and method is Resampling.nearest
            and destination_dtype.name == info.dtype.value
            and tuple(geometry.requested) == tuple(geometry.effective)
            and all(value == int(value) for value in geometry.requested)
            and output_size == (selected_window.height, selected_window.width)
            and selected_indexes == full_indexes
        )
        sampling_executed = False
        if direct:
            request = _core.ReadRequest(_integer_window(selected_window), image=image, request_id=0)
            batch = source.read_many(
                (request,), out=(destination,), policy=policy,
                memory_budget_bytes=memory_budget_bytes, backend=backend,
                allow_sub_batches=allow_sub_batches, max_workers=max_workers,
                cancellation=cancellation,
            )
            _require_complete_host_batch(batch)
            native, staging, allocations = batch.receipt, 0, 0
            executed_method = method
            decode_window = tuple(int(value) for value in geometry.effective)
        else:
            request = _read_geometry.request(
                selected_window, info, output_size, boundless=boundless, fill_value=fill_value)
            scalar = source._read_window_into(
                image, request, method, selected_indexes, destination, policy=policy,
                memory_budget_bytes=memory_budget_bytes, backend=backend,
                allow_sub_batches=allow_sub_batches, max_workers=max_workers,
                cancellation=cancellation,
            )
            from .._operations.read_requests import _read_receipt
            native = _read_receipt(scalar.decode) if scalar.has_decode else None
            staging = int(scalar.staging_bytes) + int(scalar.selection_bytes)
            allocations = int(bool(scalar.staging_bytes)) + int(bool(scalar.selection_bytes))
            sampling_executed = bool(scalar.sampling_executed)
            roi = scalar.decode_window
            decode_window = (roi.x, roi.y, roi.width, roi.height) if scalar.has_decode else None
            executed_method = imagery_method(int(scalar.executed_interpolation))
        receipt = _host_receipt(
            info, selected_window, selected_indexes, destination, selected_layout,
            executed_method, selected_overview_policy, native,
            route="native-tiff-host-direct" if direct else "native-tiff-host-sampled",
            hidden_copy_bytes=0, transient_extra_bytes=staging,
            operation_extra_allocations=allocations + int(allocated_output), started=started,
            memory_accounting="conservative-known-cugeo-raster-upper-bound",
            resampling_executed=sampling_executed,
        )
        from dataclasses import replace
        receipt = replace(
            receipt, caller_output_bytes=0 if allocated_output else receipt.caller_output_bytes,
            allocated_output_bytes=receipt.caller_output_bytes if allocated_output else 0,
            requested_window=tuple(geometry.requested),
            effective_window=tuple(geometry.effective), coverage_window=tuple(geometry.coverage),
            decode_window=decode_window, destination_to_source=tuple(geometry.destination_to_source),
            sampling_destination_to_source=tuple(geometry.destination_to_source),
            executed_sampling=executed_method.name,
            codec=receipt.codec if decode_window is not None else "none",
            decoder_partitions_effective=1 if decode_window is not None else 0,
        )
        if fill_value is not None and not boundless:
            receipt = replace(receipt, operation_allocation_count=None)
        return (destination, receipt) if return_receipt else destination

    @property
    @operation_context("dataset.metadata", io=RasterIOError)
    def mask_flag_enums(self):
        from ._masks import mask_sources, unsupported
        source = self._require_open()
        if self._format == "jpeg2000":
            from ._jpeg2000_masks import mask_sources as jpeg2000_mask_sources
            return jpeg2000_mask_sources(source)
        if self._format != "tiff":
            unsupported("mask source inspection for this container is not qualified")
        return mask_sources(source, 0, self.count)

    @operation_context("dataset.read", io=RasterIOError)
    def read_masks(self, indexes=None, out=None, out_shape=None, window=None,
                   boundless=False, resampling=Resampling.nearest, *,
                   overview_policy=OverviewPolicy.AUTO, image=0, policy=None,
                   memory_budget_bytes=None, backend=None, allow_sub_batches=None,
                   max_workers=None, cancellation=None, stream=None, context=None,
                   return_receipt=False, discard_levels=None, max_compressed_bytes=None,
                   device_scratch_bytes=None, pinned_scratch_bytes=None,
                   decoder_partitions="auto", jpeg2000_pool=None):
        """Read nearest uint8 band validity with scalar HW or sequence CHW axes.

        Caller output selects residency and is returned unchanged; allocation
        uses current-device CuPy. JPEG2000 controls use its native codec owner.
        Unsupported source/codec/geometry profiles have no host fallback.
        """
        from ._masks import read_masks
        return read_masks(self, indexes, out, out_shape, window, boundless, resampling,
                          overview_policy=overview_policy, image=image, policy=policy,
                          memory_budget_bytes=memory_budget_bytes, backend=backend,
                          allow_sub_batches=allow_sub_batches, max_workers=max_workers,
                          cancellation=cancellation, stream=stream, context=context,
                          return_receipt=return_receipt, dataset=False,
                          discard_levels=discard_levels, max_compressed_bytes=max_compressed_bytes,
                          device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
                          decoder_partitions=decoder_partitions, jpeg2000_pool=jpeg2000_pool)

    @operation_context("dataset.read", io=RasterIOError)
    def dataset_mask(self, out=None, out_shape=None, window=None, boundless=False,
                     resampling=Resampling.nearest, *, overview_policy=OverviewPolicy.AUTO,
                     image=0, policy=None, memory_budget_bytes=None, backend=None,
                     allow_sub_batches=None, max_workers=None, cancellation=None,
                     stream=None, context=None, return_receipt=False,
                     discard_levels=None, max_compressed_bytes=None,
                     device_scratch_bytes=None, pinned_scratch_bytes=None,
                     decoder_partitions="auto", jpeg2000_pool=None):
        """Read one HW dataset mask, combining resolved masks after sampling."""
        from ._masks import read_masks
        return read_masks(self, None, out, out_shape, window, boundless, resampling,
                          overview_policy=overview_policy, image=image, policy=policy,
                          memory_budget_bytes=memory_budget_bytes, backend=backend,
                          allow_sub_batches=allow_sub_batches, max_workers=max_workers,
                          cancellation=cancellation, stream=stream, context=context,
                          return_receipt=return_receipt, dataset=True,
                          discard_levels=discard_levels, max_compressed_bytes=max_compressed_bytes,
                          device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
                          decoder_partitions=decoder_partitions, jpeg2000_pool=jpeg2000_pool)

    def iter_chips(
        self,
        chip_size: int | Sequence[int] = 256,
        *,
        indexes: int | Sequence[int] | None = None,
        out_dtype: Any | None = None,
        batch_size: int = 128,
        decode_tiles: int = 128,
        memory_budget_bytes: int | None = None,
        jpeg2000_pool: Any | None = None,
        stream: int | Any | None = None,
    ) -> Iterator[ChipBatch]:
        """Yield tile-aware GPU chips from JPEG2000 or supported Deflate TIFF.

        Each delivery contains 1..``batch_size`` chips (default 128), in
        NCHW presentation over stride-derived physical packing. JPEG2000
        ``indexes`` preserves the order and repetitions of one-based bands.
        Deflate TIFF uses its single supported band.
        JPEG2000 fills deliveries when admission permits; resource pressure
        and the final delivery can produce shorter batches. Physical groups
        can span deliveries to reuse codec tiles. Admission can split groups;
        up to two admitted submissions are prefetched. Each submission allocates
        output with cudaMalloc and releases it with cudaFree after its last
        reference. Both calls may block the host or synchronize the device.
        Edge chips overlap inward when needed so the source is covered without
        padding. Each returned ``ChipBatch``
        retains its complete output backing, even for a smaller view;
        retaining one never aliases later pixels. Views share a submission receipt,
        whose request count and decode statistics describe the submitted windows.
        TIFF decodes up to ``decode_tiles`` unique tiles per wave and yields
        at most ``batch_size`` chips per view. Both codecs validate a positive
        uint64/size_t budget before allocation and default to 1 GiB.
        For JPEG2000, the budget covers complete iterator-held output
        backings across prefetched work and suspended deliveries. The chosen
        decoder pool has its own resource limits. Caller-only retained
        outputs are outside the iterator budget. Groups can shrink on output
        pressure or native code-8 resource refusal. An unschedulable minimum
        raises code 8.

        JPEG2000 uses the current CuPy stream unless ``stream`` overrides it.
        Use :meth:`read_many` directly when the application needs custom
        windows or caller-reused output. Decoder-lane limits and explicit
        native/arena capacities require a matching explicit ``jpeg2000_pool``.
        """
        from ._dtype import normalize, admit
        out_dtype = normalize(out_dtype)
        if out_dtype is not None:
            admit(out_dtype)
        with operation_context("dataset.read", io=RasterIOError):
            if jpeg2000_pool is not None and self._format != "jpeg2000":
                raise ValueError("jpeg2000_pool applies only to JPEG2000")
            source = self._require_open("dataset.read")
            selected = _device_batch_indexes(self, indexes)
            try:
                target = operator.index(batch_size)
            except TypeError as error:
                raise TypeError("batch_size must be an integer") from error
            if target <= 0:
                raise ValueError("batch_size must be positive")
            shape = _chip_shape(chip_size)
            if self._format == "tiff":
                yield from _iter_tiff_chips(
                    self, shape, target, decode_tiles,
                    (1 << 30) if memory_budget_bytes is None else memory_budget_bytes,
                    selected, stream=stream, out_dtype=out_dtype,
                )
                return
            yield from _iter_jpeg2000_chips(
                self, source, shape, target, selected, memory_budget_bytes,
                pool=jpeg2000_pool, stream=stream, out_dtype=out_dtype,
            )

    def submit_many(
        self,
        requests: Sequence[_core.ReadRequest | _core.Window],
        *,
        out: Any | None = None,
        out_dtype: Any | None = None,
        indexes: int | Sequence[int] | None = None,
        stream: int | Any | None = None,
        context: int | Any | None = None,
        backend: str | None = None,
        max_workers: int | None = None,
        max_compressed_bytes: int | None = None,
        device_scratch_bytes: int | None = None,
        pinned_scratch_bytes: int | None = None,
        jpeg2000_pool: Any | None = None,
    ) -> Any:
        """Submit a JPEG2000 or supported Deflate TIFF device batch.

        Up to two batches may be pending with disjoint output allocations.
        ``pending.complete()`` returns ``(out, receipt)``. Close the pending
        owner on early exit to drain work and release its resources.
        ``jpeg2000_pool`` selects the direct JPEG2000 shared executor; omission
        uses the current context default. Busy returns None without submission.
        """
        return self.read_many(
            requests, out=out, out_dtype=out_dtype, indexes=indexes, stream=stream,
            context=context, max_compressed_bytes=max_compressed_bytes,
            device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
            backend=backend, max_workers=max_workers, jpeg2000_pool=jpeg2000_pool, _submit=True,
        )

    @operation_context("dataset.read", io=RasterIOError)
    def read_many(
        self,
        requests: Sequence[_core.ReadRequest | _core.Window]
        | _core.ReadBatchPlan,
        *,
        out: Any | None = None,
        out_dtype: Any | None = None,
        indexes: int | Sequence[int] | None = None,
        policy: _core.ReadPolicy | None = None,
        memory_budget_bytes: int | None = None,
        backend: str | _core.ReadBackendPolicy | None = None,
        allow_sub_batches: bool | None = None,
        max_workers: int | None = None,
        cancellation: _core.ReadCancellation | None = None,
        stream: int | Any | None = None,
        context: int | Any | None = None,
        max_compressed_bytes: int | None = None,
        device_scratch_bytes: int | None = None,
        pinned_scratch_bytes: int | None = None,
        jpeg2000_pool: Any | None = None,
        return_receipt: bool = False,
        _submit: bool = False,
    ) -> Any:
        """Read collections or supported NCHW device batches into caller storage.

        Allocating TIFF collections return a completed ReadBatch and receipt
        for either return_receipt value. Device batch arrays add their receipt
        when return_receipt is True. Supplied outputs retain identity/residency.
        ``memory_budget_bytes`` applies to native host TIFF batches. Set
        ``device_scratch_bytes`` for CUDA TIFF and select a ``jpeg2000_pool`` with
        the required arena capacity for JPEG2000.
        """
        from ._dtype import normalize, admit, check_plan_conflict
        out_dtype = normalize(out_dtype)
        check_plan_conflict(requests, out_dtype)
        if out is None and out_dtype is not None:
            admit(out_dtype)
        layout = None
        if jpeg2000_pool is not None and self._format != "jpeg2000":
            raise ValueError("jpeg2000_pool applies only to JPEG2000")
        source = self._require_open("dataset.read")
        if self._format == "tiff" and (
            _submit or backend == "nvcomp" or (out is not None and hasattr(out, "__cuda_array_interface__"))
        ):
            if isinstance(requests, _core.ReadBatchPlan):
                raise TypeError("TIFF device read_many accepts a sequence of windows")
            if any(value is not None for value in (policy, allow_sub_batches, cancellation, max_compressed_bytes)):
                raise ValueError("host/JPEG2000 batch options do not apply to TIFF device batches")
            if backend not in (None, "nvcomp"):
                raise ValueError("TIFF device batches require backend='nvcomp'")
            if memory_budget_bytes is not None:
                raise ValueError(
                    "memory_budget_bytes applies only to host TIFF read_many. "
                    "Set device_scratch_bytes for CUDA TIFF batches."
                )
            pending = _submit_tiff_many(
                self, requests, out=out, out_dtype=out_dtype, indexes=indexes, stream=stream, context=context,
                device_scratch_bytes=device_scratch_bytes, pinned_scratch_bytes=pinned_scratch_bytes,
                host_threads=1 if max_workers is None else max_workers,
            )
            if _submit:
                return pending
            primary = None
            try:
                output, receipt = pending.complete()
                return (output, receipt) if return_receipt else output
            except BaseException as error:
                primary = error
                raise
            finally:
                close_preserving_primary(pending.close, primary)
        if self._format == "jpeg2000":
            if memory_budget_bytes is not None:
                raise ValueError(
                    "memory_budget_bytes applies only to host TIFF read_many. "
                    "Set arena_capacity_bytes when creating the JPEG2000 pool "
                    "and pass it as jpeg2000_pool."
                )
            if device_scratch_bytes is not None or pinned_scratch_bytes is not None:
                raise ValueError(
                    "device_scratch_bytes and pinned_scratch_bytes apply to CUDA TIFF batches. "
                    "Configure scratch capacity on the JPEG2000 pool resources."
                )
            return _read_many_jpeg2000(
                self, source, requests, out=out, out_dtype=out_dtype, indexes=indexes,
                policy=policy, backend=backend,
                allow_sub_batches=allow_sub_batches, max_workers=max_workers,
                cancellation=cancellation, stream=stream, context=context,
                max_compressed_bytes=max_compressed_bytes,
                pool=jpeg2000_pool, return_receipt=return_receipt, submit=_submit,
            )

        if out is None:
            if isinstance(requests, _core.ReadBatchPlan):
                raise _core.UnsupportedError("a native host read plan requires explicit host output")
            if any(value is not None for value in (policy, memory_budget_bytes, allow_sub_batches, max_workers, cancellation)):
                raise ValueError("host read policy requires explicit host output")
            return self._read_collection(_requests(requests), indexes=indexes, stream=stream,
                                         context=context, backend=backend, out_dtype=out_dtype)
        if any(value is not None for value in (stream, context, max_compressed_bytes)) or return_receipt:
            raise ValueError("device batch options do not apply to TIFF batches with host output")
        if device_scratch_bytes is not None or pinned_scratch_bytes is not None:
            raise ValueError("device_scratch_bytes and pinned_scratch_bytes require a CUDA TIFF batch")
        if isinstance(requests, _core.ReadBatchPlan):
            normalized = requests.requests
            facade_plan = getattr(requests, "_cugeo_raster_facade_owner", None) is self
        else:
            normalized = _requests(requests)
        for request in normalized:
            selected, _ = _indexes(indexes, self._image_info(request.image).bands)
            if selected != tuple(range(1, self._image_info(request.image).bands + 1)):
                raise _core.UnsupportedError(
                    "read_many currently requires every band once in source order"
                )
        if not isinstance(out, Sequence) or len(out) != len(normalized):
            raise ValueError("out must contain one image per request")
        for output, request in zip(out, normalized):
            info = self._image_info(request.image)
            selected, scalar = _indexes(indexes, info.bands)
            _infer_output_layout(output, dtype=output.dtype, band_count=len(selected), scalar_index=scalar,
                                 requested_size=(request.window.height, request.window.width))
        return source.read_many(
            requests if isinstance(requests, _core.ReadBatchPlan) else normalized,
            out=out,
            out_dtype=out_dtype,
            policy=policy,
            memory_budget_bytes=memory_budget_bytes,
            backend=backend,
            allow_sub_batches=allow_sub_batches,
            max_workers=max_workers,
            cancellation=cancellation,
        )

    def _read_collection(self, requests: Any, *, indexes: Any, stream: Any,
                         context: Any, backend: Any, out_dtype: Any) -> Any:
        from dataclasses import fields
        from ._reader_cuda import _current_read_stream
        if stream is None:
            stream = _current_read_stream()
        outputs, receipts, results = [], [], []
        for request in requests:
            output, receipt = self.read(indexes=indexes, window=request.window, image=request.image,
                                        stream=stream, context=context, backend=backend, out_dtype=out_dtype, return_receipt=True)
            outputs.append(output)
            receipts.append(receipt)
            results.append(_core.ReadResult(request.request_id, _core.ReadStatus.COMPLETED,
                           _core.IoBackend.NVTIFF, _core.IoStrategy.UNKNOWN, None,
                           receipt.output_bytes, receipt.storage_read_bytes, receipt.decoded_bytes,
                           receipt.output_bytes, receipt.hidden_copy_bytes))
        def total(name: str) -> int | None:
            values = [getattr(receipt, name) for receipt in receipts]
            return None if any(value is None for value in values) else sum(values)
        facts = dict.fromkeys((field.name for field in fields(_core.ReadBatchReceipt)), None)
        facts.update(plan_id=0, completion=_core.ReadBatchCompletion.COMPLETE,
                     actual_backend=_core.IoBackend.NVTIFF, actual_io_strategy=_core.IoStrategy.UNKNOWN,
                     worker_count=1, request_count=len(outputs), completed_requests=len(outputs),
                     completed_prefix=len(outputs), cancelled_requests=0, failed_requests=0,
                     requested_bytes=total("output_bytes"), stored_bytes=total("storage_read_bytes"),
                     decoded_bytes=total("decoded_bytes"), output_bytes=total("output_bytes"),
                     conversion_bytes=total("hidden_copy_bytes"), subbatch_count=len(outputs),
                     device_bytes=total("allocated_output_bytes"),
                     host_to_device_transfer_bytes=total("host_to_device_bytes"),
                     device_to_host_transfer_bytes=total("device_to_host_bytes"),
                     execution_requested_byte_accounting_is_exact=False,
                     execution_allocator_bytes_are_exact=False, execution_allocator_bytes_are_measured=False)
        return _core.ReadBatch(tuple(outputs), tuple(results), _core.ReadBatchReceipt(**facts))

    def plan_reads(
        self,
        requests: Sequence[_core.ReadRequest | _core.Window],
        *,
        out: Sequence[Any] | None = None,
        out_dtype: Any | None = None,
        indexes: int | Sequence[int] | None = None,
        policy: _core.ReadPolicy | None = None,
        memory_budget_bytes: int | None = None,
        backend: str | _core.ReadBackendPolicy | None = None,
        allow_sub_batches: bool | None = None,
        max_workers: int | None = None,
    ) -> _core.ReadBatchPlan:
        """Create a reusable native plan with the facade's BSQ allocation default."""
        from ._dtype import normalize
        out_dtype = normalize(out_dtype)
        source = self._require_open("dataset.read")
        if self._format != "tiff":
            raise _core.UnsupportedError("JPEG2000 read planning is not implemented")
        normalized = _requests(requests)
        for request in normalized:
            selected, _ = _indexes(indexes, self._image_info(request.image).bands)
            if selected != tuple(range(1, self._image_info(request.image).bands + 1)):
                raise _core.UnsupportedError(
                    "plan_reads currently requires every band once in source order"
                )
        plan = source.plan_reads(
            normalized,
            out=out,
            out_dtype=out_dtype,
            policy=policy,
            memory_budget_bytes=memory_budget_bytes,
            backend=backend,
            allow_sub_batches=allow_sub_batches,
            max_workers=max_workers,
        )
        plan._cugeo_raster_facade_owner = self
        return plan

    @operation_context("dataset.close", io=RasterIOError)
    def close(self) -> None:
        retirements = getattr(self, "_read_retirements", ())
        for job in retirements:
            job.join()
        if retirements:
            retirements.clear()
        if self._format == "jpeg2000":
            self._source._require_creator_process()
            with self._read_queue_lock:
                group = self._read_queues
                if group is not None:
                    group.retire(self._source)
                    group.release()
                    self._read_queues = None
                self._source.close()
            return
        if getattr(self, "_tiff_mask_failed_routes", ()):
            from ._tiff_pixels_cuda import close_failed
            close_failed(self)
        session = getattr(self, "_tiff_batch_session", None)
        if session is not None:
            session[1].close()
            self._tiff_batch_session = None
        self._source.close()

    def __enter__(self) -> "DatasetReader":
        self._require_open()
        return self

    def __exit__(self, kind, exception, traceback) -> None:
        close_preserving_primary(self.close, exception)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            if getattr(self, "_read_queues", None) is not None:
                _core._abort_process()


def _is_sentinel2_product(path: os.PathLike[str] | str) -> bool:
    if os.path.isdir(path):
        return True
    name = os.path.basename(os.fspath(path))
    return name in ("MTD_MSIL1C.xml", "MTD_MSIL2A.xml") or (
        name.startswith("S2") and "_MTD_L1B_GR_" in name and name.endswith(".xml")
    )


def open(
    path: os.PathLike[str] | str,
    mode: str = "r",
    *,
    cache_bytes: int = 0,
    profile: RasterWriteProfile | Mapping | None = None,
    **creation,
) -> Any:
    """Open a reader, a native staged dataset writer, or a SAFE catalog.

    A directory, L1B granule XML, or ``MTD_MSIL1C.xml``/``MTD_MSIL2A.xml`` opens a
    :class:`Sentinel2Product` catalog; select bands with ``open_band``.
    A canonical name from a catalog's ``subdatasets`` opens that group.
    """
    if not isinstance(mode, str):
        raise TypeError("mode must be a string")
    if mode == "r":
        if profile is not None or creation:
            raise ValueError("creation profiles are valid only for mode='w'")
        name = os.fspath(path)
        if isinstance(name, str) and name.partition(":")[0].upper() in {
            "SENTINEL2_L1B", "SENTINEL2_L1C", "SENTINEL2_L1C_TILE", "SENTINEL2_L2A",
        } and ":" in name:
            if cache_bytes:
                raise ValueError("cache_bytes is not available for SAFE subdatasets")
            from ._safe_subdataset import SafeSubdataset
            return SafeSubdataset(name)
        if _is_sentinel2_product(path):
            if cache_bytes:
                raise ValueError("cache_bytes is not available for SAFE products")
            from .sentinel2 import Sentinel2Product

            return Sentinel2Product(path)
        return DatasetReader(path, cache_bytes=cache_bytes)
    if mode == "w":
        if cache_bytes:
            raise ValueError("cache_bytes is valid only for mode='r'")
        return DatasetWriter(path, profile=profile, **creation)
    if mode in ("r+", "w+", "a", "a+"):
        failure = _core.UnsupportedError("dataset mode is unavailable")
        failure.code = 2
        raise failure
    raise ValueError("unknown dataset mode")


for _public in (DatasetReader, open):
    _public.__module__ = "cugeo.raster.io"
del _public
