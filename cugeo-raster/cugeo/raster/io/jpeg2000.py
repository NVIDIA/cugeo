# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit JP2/J2K inspection and owned direct nvJPEG2000 decode."""

from __future__ import annotations

from .._affine import from_native

import ctypes as ct
import enum
import functools
import operator
import os
import threading
from dataclasses import dataclass
from typing import Any

from .. import _core
from ..windows import _integer_window
from .._ffi import cuda_driver
from .._ffi.arrays import _unmasked_cuda_interface
from .._ffi.errors import Jpeg2000RejectedError, native_failure
from .._ffi.lifecycle import HandleLifecycle, require_creator_process
from ._jpeg2000_partition import _Jpeg2000PartitionedReads
from ._jpeg2000_prepared import (
    Jpeg2000AffineExecution,
    Jpeg2000AffinePrepared,
    Jpeg2000Execution,
    Jpeg2000Prepared,
    _Jpeg2000PreparedReads,
)
from ._types import CRS, DType, Georeference
from ..rpc import _RpcSnapshot


_JPEG2000_SOURCE_LIFECYCLE = HandleLifecycle("_source", locks=("_lifecycle_lock",))


def _batch_windows(
    windows: Any,
    source_width: int,
    source_height: int,
) -> tuple[tuple[int, int, int, int], ...]:
    normalized = tuple(_integer_window(item).flatten() for item in windows)
    if not normalized:
        raise ValueError("windows must be nonempty")
    if any(
        x > source_width or y > source_height
        or width > source_width - x or height > source_height - y
        for x, y, width, height in normalized
    ):
        raise ValueError("JPEG2000 batch window is outside the source image")
    width, height = normalized[0][2:]
    if any(item[2:] != (width, height) for item in normalized):
        raise ValueError("JPEG2000 batch windows must have one uniform shape")
    return normalized


def _batch_c_windows(windows: tuple[tuple[int, int, int, int], ...]) -> Any:
    return (_core._Window * len(windows))(*(
        _core._Window(ct.sizeof(_core._Window), 0, *window) for window in windows
    ))


def _batch_output(
    destination: Any,
    expected_shape: tuple[int, int, int, int],
    stream: Any,
) -> tuple[_core._Jpeg2000BatchOutputV1, int, Any]:
    import numpy as np
    from ._dtype import admit

    request_count, bands, height, width = expected_shape
    interface = _unmasked_cuda_interface(destination, "out")
    if interface.get("version", 0) < 2:
        raise _core.UnsupportedError("CUDA Array Interface version 2 or newer is required")
    shape = tuple(operator.index(value) for value in interface["shape"])
    if shape != expected_shape:
        raise ValueError(f"out must have NCHW shape {expected_shape}")
    dtype = np.dtype(interface["typestr"])
    admit(dtype)
    pointer, read_only = interface["data"]
    if not pointer or read_only:
        raise ValueError("out must be a writable CUDA allocation")
    item = dtype.itemsize
    contiguous = (bands * height * width * item, height * width * item, width * item, item)
    strides = interface.get("strides")
    strides = contiguous if strides is None else tuple(operator.index(v) for v in strides)
    if len(strides) != 4 or min(strides) <= 0 or any(v % item for v in strides):
        raise ValueError("out must have four positive sample-aligned byte strides")
    batch_stride, band_stride, row_stride, pixel_stride = strides
    plane = (height - 1) * row_stride + width * item
    if pixel_stride == bands * item and band_stride == item and row_stride >= width * bands * item:
        layout = "bip" if bands > 1 else "bsq"
    elif pixel_stride == item and row_stride >= width * item and (bands == 1 or band_stride >= plane):
        layout = "bsq"
    else:
        raise _core.UnsupportedError("JPEG2000 batches require packed pixels in BIP or BSQ storage", code=2)
    image_span = (bands - 1) * band_stride + (height - 1) * row_stride + (width - 1) * pixel_stride + item
    if batch_stride < image_span:
        raise _core.UnsupportedError("JPEG2000 batches require a complete image span per request", code=2)
    extent = (request_count - 1) * batch_stride + image_span
    if extent > ct.c_size_t(-1).value:
        raise OverflowError("JPEG2000 batch output extent exceeds size_t")
    stream_value, stream = _core._cuda_stream(stream, "JPEG2000 batch read")
    _core._require_cuda_array_ready(interface, stream_value, "out")
    output = _core._Jpeg2000BatchOutputV1()
    output.abi_size = ct.sizeof(output)
    output.dtype = {"uint8": 1, "uint16": 2, "int16": 3, "int32": 4, "float32": 5, "float64": 6}[dtype.name]
    output.layout = {"bip": 1, "bsq": 2}[layout]
    output.data = pointer
    output.request_count = request_count
    output.width = width
    output.height = height
    output.bands = bands
    output.batch_stride_bytes = batch_stride
    output.row_stride_bytes = row_stride
    output.pixel_stride_bytes = pixel_stride
    output.band_stride_bytes = band_stride
    output.extent_bytes = extent
    return output, stream_value, stream


@dataclass(frozen=True, slots=True)
class Jpeg2000Info:
    width: int
    height: int
    components: int
    precision: int
    dtype: DType
    codec: str
    container: str
    metadata_authority: str
    resolution_levels: int = 1
    tile_width: int = 0
    tile_height: int = 0
    tile_x_origin: int = 0
    tile_y_origin: int = 0
    tiles_x: int = 0
    tiles_y: int = 0

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.height, self.width, self.components


@dataclass(frozen=True, slots=True)
class Jpeg2000BandMetadata:
    """Frozen native per-component color and optional numeric metadata."""

    color_interpretation: str
    extra_sample: int | None
    nodata: float | None
    scale: float | None
    offset: float | None


@dataclass(frozen=True, slots=True)
class Jpeg2000BatchReceipt:
    """Observable facts for one completed device window batch."""

    route: str
    request_count: int
    decode_count: int
    reused_request_count: int | None
    decoder_lanes: int
    wave_count: int
    blocking_wait_count: int
    arena_bytes: int | None
    requested_bytes: int
    decoded_bytes: int | None
    output_bytes: int
    device_to_device_bytes: int | None
    host_to_device_bytes: int | None
    retained_compressed_bytes: int | None
    storage_read_bytes: int | None
    device_scratch_high_water_bytes: int | None
    pinned_scratch_high_water_bytes: int | None
    duration_ns: int
    decoder_reused: bool | None = None
    lanes_reused: bool | None = None
    device_allocation_calls: int | None = None
    pinned_allocation_calls: int | None = None
    native_capacity_bytes: int | None = None
    native_retained_bytes: int | None = None
    native_peak_bytes: int | None = None
    mapping_bytes: int | None = None
    conversion_bytes: int | None = None
    fallback: bool = False
    accounting_scope: str = "pool-cumulative-through-observation"
    effective_pinned_capacity_bytes: int | None = None
    iterator_budget_bytes: int | None = None
    iterator_output_capacity_bytes: int | None = None
    iterator_output_retained_bytes: int | None = None
    iterator_output_peak_bytes: int | None = None


class _Jpeg2000BandInfoV1(ct.Structure):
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


class Jpeg2000RejectionReason(enum.IntEnum):
    """Stable first-rejection values returned by the direct JPEG2000 ABI."""

    NONE = 0
    BACKEND_UNAVAILABLE = 1
    RESOLUTION_UNSUPPORTED = 10
    WINDOW_OUT_OF_BOUNDS = 11
    DESTINATION_MISMATCH = 12
    LAYOUT_UNSUPPORTED = 13
    COMPRESSED_FILE_TOO_LARGE = 14
    SCRATCH_BOUND_UNAVAILABLE = 15
    BACKEND_REJECTED = 16

    @property
    def label(self) -> str:
        return {
            self.NONE: "none",
            self.BACKEND_UNAVAILABLE: "backend-unavailable",
            self.RESOLUTION_UNSUPPORTED: "resolution-unsupported",
            self.WINDOW_OUT_OF_BOUNDS: "window-out-of-bounds",
            self.DESTINATION_MISMATCH: "destination-mismatch",
            self.LAYOUT_UNSUPPORTED: "layout-unsupported",
            self.COMPRESSED_FILE_TOO_LARGE: "compressed-file-too-large",
            self.SCRATCH_BOUND_UNAVAILABLE: "scratch-bound-unavailable",
            self.BACKEND_REJECTED: "backend-rejected",
        }[self]


@dataclass(frozen=True, slots=True)
class Jpeg2000RejectionReceipt:
    """Typed eligibility result preserved when native preparation/enqueue fails."""

    phase: str
    first_rejection: Jpeg2000RejectionReason


def _cuda_library() -> Any:
    return cuda_driver.runtime_library(_core._lib())


_current_cuda_context = functools.partial(
    cuda_driver.current_context,
    _cuda_library,
    "no CUDA context is current; allocate CUDA out before calling read()",
    report_status=True,
)
_CudaContext = functools.partial(cuda_driver.CudaContext, library=_cuda_library)
_ManagedCudaStream = functools.partial(
    cuda_driver.ManagedCudaStream, library=_cuda_library
)
_synchronize_stream = functools.partial(
    cuda_driver.synchronize_stream, library=_cuda_library
)


def _check_with_rejection(
    status: int,
    error: Any,
    native_receipt: Any,
    phase: str,
) -> None:
    if status == 0:
        return
    try:
        reason = Jpeg2000RejectionReason(native_receipt.first_rejection)
    except ValueError as exc:
        raise _core.CugeoRasterError(
            "native JPEG2000 receipt contains an unknown rejection value", code=status
        ) from exc
    try:
        _core._check(status, error)
    except _core.CugeoRasterError as exc:
        if reason is not Jpeg2000RejectionReason.NONE:
            failure = native_failure(status, error, lambda message: Jpeg2000RejectedError(
                message, Jpeg2000RejectionReceipt(phase, reason)
            ))
            raise failure from exc
        raise


_BATCH_OPTIONAL_FIELDS = (
    ("reused_request_count",),
    ("decoded_bytes",),
    ("arena_bytes", "mapping_bytes"),
    ("device_to_device_bytes", "host_to_device_bytes", "storage_read_bytes", "conversion_bytes"),
    ("retained_compressed_bytes",),
    ("decoder_reused", "lanes_reused"),
    ("device_scratch_high_water_bytes", "pinned_scratch_high_water_bytes"),
    ("device_allocation_calls", "pinned_allocation_calls"),
    ("native_capacity_bytes", "native_retained_bytes", "native_peak_bytes"),
)


def _batch_receipt(native: Any, facts: dict[str, Any] | None = None) -> Jpeg2000BatchReceipt:
    try:
        route = {1: "tile-reuse", 2: "independent-roi", 3: "mixed"}[native.route]
    except KeyError as exc:
        raise _core.CugeoRasterError("native JPEG2000 batch route is unknown") from exc
    known = int(native.known_flags)
    if (native.schema_version != 1 or native.flags or any(native.reserved)
            or known >> len(_BATCH_OPTIONAL_FIELDS)):
        raise _core.CugeoRasterError("invalid native JPEG2000 batch receipt header")
    required = (
        "request_count", "decode_count", "decoder_lanes", "wave_count",
        "blocking_wait_count", "duration_ns", "requested_bytes", "output_bytes",
    )
    optional = {
        field: getattr(native, field) if known & (1 << bit) else None
        for bit, fields in enumerate(_BATCH_OPTIONAL_FIELDS)
        for field in fields
    }
    for field in ("decoder_reused", "lanes_reused"):
        if optional[field] is not None:
            optional[field] = bool(optional[field])
    return Jpeg2000BatchReceipt(
        route=route, **{field: int(getattr(native, field)) for field in required},
        **optional, fallback=bool(native.fallback), **(facts or {}),
    )


class PendingBatch:
    """A submitted JPEG2000 batch retaining its destination and stream.

    ``complete()`` waits, releases the native lease, and returns ``(out, receipt)``.
    Explicit close and context-manager exit also drain pending work.
    """

    def __init__(self, handle: ct.c_void_p, output: Any, source: Any, context: int, stream: Any) -> None:
        self._pending = handle
        self._output = output
        self._source = source
        self._context = context
        self._stream_owner = stream
        self._context_owner = None
        self._batch_resources = None
        self._receipt_facts: dict[str, Any] = {}
        self._creator_pid = os.getpid()
        self._result = None
        self._lock = threading.RLock()

    def query(self) -> bool:
        """Observe gather readiness without returning the retained bank or state."""
        from .._jpeg2000_pool import _library
        self._require_creator_process()
        with self._lock:
            if self._result is not None:
                return True
            if not self._pending:
                raise ValueError("PendingBatch is closed")
            complete, error = ct.c_int(), _core._error()
            with _CudaContext(self._context):
                _core._check(_library().cugeo_raster_jpeg2000_batch_query_v1(
                    self._pending, ct.byref(complete), ct.byref(error)), error)
            return bool(complete.value)

    def complete(self) -> tuple[Any, Jpeg2000BatchReceipt]:
        self._require_creator_process()
        with self._lock:
            if self._result is not None:
                return self._result
            if not self._pending:
                raise ValueError("PendingBatch is closed")
            native = _core._Jpeg2000BatchReceiptV1()
            native.abi_size = ct.sizeof(native)
            error = _core._error()
            with _CudaContext(self._context):
                _core._check(_core._lib().cugeo_raster_jpeg2000_batch_complete_v1(
                    self._pending, ct.byref(native), ct.byref(error),
                ), error)
            result = self._output, _batch_receipt(native, self._receipt_facts)
            self.close()
            self._result = result
            return result

    @property
    def closed(self) -> bool:
        return not self._pending

    def _require_creator_process(self) -> None:
        require_creator_process(self._creator_pid, "JPEG2000 pending batch")

    def close(self) -> None:
        self._require_creator_process()
        with self._lock:
            if self._pending:
                error = _core._error()
                with _CudaContext(self._context):
                    _core._check(_core._lib().cugeo_raster_jpeg2000_batch_close_v1(
                        ct.byref(self._pending), ct.byref(error),
                    ), error)
            self._output = None
            self._source = None
            self._stream_owner = None
            self._context_owner = None
            self._batch_resources = None

    def __enter__(self) -> PendingBatch:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        if getattr(self, "_pending", None):
            try:
                self.close()
            except BaseException:
                _abort()


class Jpeg2000Source(_Jpeg2000PartitionedReads, _Jpeg2000PreparedReads):
    """One JP2 container or raw J2K codestream owned by the native parser."""

    def _file_input(self):
        from .._file_warp import _source_input
        return _source_input(self)

    def _file_facts(self):
        from .._file_warp import _source_facts
        return _source_facts(self)

    def __init__(self, path: os.PathLike[str] | str) -> None:
        self.path = os.fspath(path)
        self._source = ct.c_void_p()
        self._lifecycle_lock = threading.RLock()
        self._partition_lock = threading.RLock()
        self._partition_workers = None
        self._failed_read_routes = []
        self._creator_pid = os.getpid()
        library = _core._lib()
        if not hasattr(library, "cugeo_raster_jpeg2000_source_open_v1"):
            raise _core.UnsupportedError(
                "this cugeo-raster native library has no JPEG2000 source ABI"
            )
        error = _core._error()
        try:
            _core._check(
                library.cugeo_raster_jpeg2000_source_open_v1(
                    os.fsencode(self.path),
                    ct.byref(self._source),
                    ct.byref(error),
                ),
                error,
            )
        except BaseException:
            _core._close_raw_handle_or_abort(
                library.cugeo_raster_jpeg2000_source_close_v1,
                self._source,
                _core._error(),
            )
            raise
        self._load_metadata_or_close()

    @classmethod
    def _adopt(cls, handle: ct.c_void_p, path: str) -> "Jpeg2000Source":
        """Take ownership after validating the native creator process."""
        native = _core._Jpeg2000InfoV1()
        native.abi_size = ct.sizeof(native)
        error = _core._error()
        _core._check(_core._lib().cugeo_raster_jpeg2000_source_info_v1(
            handle, ct.byref(native), ct.byref(error)), error)
        source = cls.__new__(cls)
        source.path = path
        source._source = handle
        source._lifecycle_lock = threading.RLock()
        source._partition_lock = threading.RLock()
        source._partition_workers = None
        source._failed_read_routes = []
        source._creator_pid = os.getpid()
        source._load_metadata_or_close()
        return source

    def _load_metadata_or_close(self) -> None:
        try:
            self.info = self._read_info()
            self.band_metadata = self._read_band_metadata()
            self.georeference = self._read_georeference()
        except BaseException:
            _core._close_raw_handle_or_abort(
                _core._lib().cugeo_raster_jpeg2000_source_close_v1,
                self._source,
                _core._error(),
            )
            raise

    @property
    def metadata_catalog(self):
        from ._catalog import copy_catalog
        self._require_creator_process()
        if self.closed:
            raise ValueError("JPEG2000 source is closed")
        return copy_catalog(self._source, kind="jpeg2000")

    @property
    def block_shape(self) -> tuple[int, int]:
        """Frozen ordinary metadata block (height, width); physical info is unchanged."""
        self._require_creator_process()
        if self.closed:
            raise ValueError("JPEG2000 source is closed")
        height, width = ct.c_uint64(), ct.c_uint64()
        error = _core._error()
        _core._check(_core._lib().cugeo_raster_jpeg2000_source_get_block_shape(
            self._source, ct.byref(height), ct.byref(width), ct.byref(error)), error)
        return height.value, width.value

    def _read_info(self) -> Jpeg2000Info:
        native = _core._Jpeg2000InfoV1()
        native.abi_size = ct.sizeof(native)
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_jpeg2000_source_info_v1(
                self._source, ct.byref(native), ct.byref(error)
            ),
            error,
        )
        try:
            dtype = {1: DType.UINT8, 2: DType.UINT16}[native.dtype]
            container = {1: "jp2", 2: "j2k"}[native.container]
            authority = {0: "none", 1: "geojp2", 2: "gmljp2"}[
                native.metadata_authority
            ]
            codec = {1: "jpeg2000"}[native.codec]
        except KeyError as exc:
            raise _core.CugeoRasterError(
                "native JPEG2000 metadata contains an unknown enum value"
            ) from exc
        return Jpeg2000Info(
            width=native.width,
            height=native.height,
            components=native.components,
            precision=native.precision,
            dtype=dtype,
            codec=codec,
            container=container,
            metadata_authority=authority,
            resolution_levels=native.resolution_levels,
            tile_width=native.tile_width,
            tile_height=native.tile_height,
            tile_x_origin=native.tile_x_origin,
            tile_y_origin=native.tile_y_origin,
            tiles_x=native.tiles_x,
            tiles_y=native.tiles_y,
        )

    def _read_band_metadata(self) -> tuple[Jpeg2000BandMetadata, ...] | None:
        function = getattr(
            _core._lib(), "cugeo_raster_jpeg2000_source_get_band_info_v1", None
        )
        if function is None:
            return None
        required = ct.c_size_t()
        error = _core._error()
        _core._check(
            function(self._source, None, 0, ct.byref(required), ct.byref(error)),
            error,
        )
        if required.value == 0:
            return None
        native = (_Jpeg2000BandInfoV1 * required.value)()
        for value in native:
            value.abi_size = ct.sizeof(_Jpeg2000BandInfoV1)
        error = _core._error()
        _core._check(
            function(
                self._source,
                ct.cast(native, ct.c_void_p),
                len(native),
                ct.byref(required),
                ct.byref(error),
            ),
            error,
        )
        colors = {
            1: "gray",
            2: "red",
            3: "green",
            4: "blue",
            5: "alpha",
            7: "undefined",
        }
        extras = []
        for index in range(required.value):
            status, value = ct.c_uint32(), ct.c_uint32()
            error = _core._error()
            _core._check(
                _core._lib().cugeo_raster_jpeg2000_source_get_band_extra_sample(
                    self._source, index, ct.byref(status), ct.byref(value), ct.byref(error)),
                error,
            )
            if status.value not in (0, 1):
                error = _core.UnsupportedError("native ExtraSamples availability is unsupported")
                error.code = 2
                raise error
            extras.append(value.value if status.value == 1 else None)
        return tuple(
            Jpeg2000BandMetadata(
                color_interpretation=colors.get(int(value.color_interpretation), "unknown"),
                extra_sample=extras[index],
                nodata=float(value.nodata) if value.has_nodata else None,
                scale=float(value.scale) if value.scale_status == 1 else None,
                offset=float(value.offset) if value.offset_status == 1 else None,
            )
            for index, value in enumerate(native)
        )

    def _read_georeference(self) -> Georeference | None:
        native = _core._Jpeg2000GeoreferenceV1()
        native.abi_size = ct.sizeof(native)
        error = _core._error()
        _core._check(
            _core._lib().cugeo_raster_jpeg2000_source_georeference_v1(
                self._source, ct.byref(native), ct.byref(error)
            ),
            error,
        )
        transform = from_native(native.transform) if native.has_transform else None
        crs = None
        if native.crs_kind:
            if native.has_epsg and native.crs_kind in (1, 2):
                from ._types import _metadata_crs
                crs = _metadata_crs(native.epsg)
            else:
                from ._types import _CrsFailure
                crs = _CrsFailure(_core.UnsupportedError, "missing capability: native JPEG2000 metadata has no complete CRS definition", 2)
        pixel_interpretation = {
            0: None,
            1: "area",
            2: "point",
            255: "unsupported",
        }.get(native.pixel_interpretation, "unsupported")
        rpc_coefficients = None
        rpc_function = getattr(
            _core._lib(), "cugeo_raster_jpeg2000_source_get_rpc_coefficients_v1", None
        )
        if rpc_function is not None:
            required = ct.c_size_t()
            error = _core._error()
            _core._check(
                rpc_function(
                    self._source, None, 0, ct.byref(required), ct.byref(error)
                ),
                error,
            )
            values = (ct.c_double * required.value)()
            error = _core._error()
            _core._check(
                rpc_function(
                    self._source,
                    values,
                    len(values),
                    ct.byref(required),
                    ct.byref(error),
                ),
                error,
            )
            rpc_coefficients = tuple(float(value) for value in values)
        snapshot = _RpcSnapshot.capture(rpc_coefficients, self.metadata_catalog)
        if self.info.metadata_authority == "none" and snapshot is None:
            return None
        return Georeference(
            transform=transform,
            _crs=crs,
            pixel_interpretation=pixel_interpretation,
            geotiff_raster_type=(
                native.geotiff_raster_type if native.geotiff_raster_type else None
            ),
            nodata=native.nodata if native.has_nodata else None,
            has_rpc=bool(native.has_rpc),
            _rpcs=snapshot,
        )

    def read_device_into_nvimagecodec(
        self,
        destination: Any,
        *,
        stream: int | Any = None,
        window: _core.Window | None = None,
        indexes: Any = None,
    ) -> _core.NvImageCodecExecution:
        """Decode selected one-based components into a caller-owned BIP or BSQ CUDA array."""
        if self.closed:
            raise ValueError("Jpeg2000Source is closed")
        raster, interface = _core._cuda_interface(destination, writable=True)
        c_window = None
        expected_width = self.info.width
        expected_height = self.info.height
        if window is not None:
            x, y, width, height = _integer_window(window).flatten()
            if x + width > self.info.width or y + height > self.info.height:
                raise ValueError("window is outside the JPEG2000 image")
            c_window = _core._Window(ct.sizeof(_core._Window), 0, x, y, width, height)
            expected_width, expected_height = width, height
        if (raster.width, raster.height) != (expected_width, expected_height):
            raise ValueError(
                "device destination dimensions must match the JPEG2000 read window"
            )
        expected_dtype = {DType.UINT8: 1, DType.UINT16: 2}[self.info.dtype]
        selected = None
        if indexes is not None:
            from ._presentation import _indexes
            bands, _ = _indexes(indexes, self.info.components)
            selected = (ct.c_uint32 * len(bands))(*bands)
        output_bands = self.info.components if selected is None else len(selected)
        if raster.bands != output_bands or raster.dtype != expected_dtype:
            raise ValueError(
                "device destination components or dtype do not match JPEG2000 metadata"
            )
        stream_value, stream = _core._cuda_stream(stream, "JPEG2000 decode")
        _core._require_cuda_array_ready(interface, stream_value, "destination")
        execution = _core.NvImageCodecExecution(
            ct.c_void_p(), destination, (self, stream)
        )
        error = _core._error()
        cleanup_error = _core._error()
        try:
            _core._check(
                _core._lib().cugeo_raster_jpeg2000_source_read_device_v1(
                    self._source,
                    None if c_window is None else ct.byref(c_window),
                    ct.byref(raster),
                    stream_value,
                    selected,
                    0 if selected is None else len(selected),
                    ct.byref(execution._decode),
                    ct.byref(error),
                ),
                error,
            )
            return execution
        except BaseException:
            _core._close_raw_handle_or_abort(
                _core._lib().cugeo_raster_nvimagecodec_decode_close_v1,
                execution._decode,
                cleanup_error,
            )
            raise


    def read_device_into(
        self,
        destination: Any,
        *,
        context: int | Any,
        stream: int | Any = None,
        max_compressed_bytes: int,
        discard_levels: int = 0,
        window: _core.Window | None = None,
        backend: str = "nvjpeg2k",
        device_scratch_bytes: int | None = None,
        pinned_scratch_bytes: int | None = None,
        device_resource: Any = None,
        pinned_resource: Any = None,
        pool: Any = None,
        wait_for_slot: bool = False,
        indexes: Any = None,
    ) -> "Jpeg2000Execution | None":
        """Submit through the shared Pool; None means shared admission pressure.

        wait_for_slot waits only for admission. Retain and close a returned
        execution to observe GPU completion and release its Slot.
        """
        prepared = self._prepare_device(
            context=context, stream=stream, max_compressed_bytes=max_compressed_bytes,
            backend=backend, device_scratch_bytes=device_scratch_bytes,
            pinned_scratch_bytes=pinned_scratch_bytes, device_resource=device_resource,
            pinned_resource=pinned_resource, pool=pool, wait_for_pool=wait_for_slot,
            indexes=indexes,
        )
        if prepared is None:
            return None
        try:
            execution = prepared.read_device_into(
                destination, discard_levels=discard_levels, window=window,
                stream=stream, wait_for_slot=wait_for_slot,
            )
        finally:
            prepared.close()
        return execution

    def read_many_device_into(
        self,
        destination: Any,
        windows: Any,
        *,
        context: int | Any,
        stream: int | Any = None,
        max_compressed_bytes: int,
        device_resource: Any = None,
        pinned_resource: Any = None,
        pool: Any = None,
        indexes: Any = None,
        _submit: bool = False,
    ) -> Jpeg2000BatchReceipt | PendingBatch | None:
        """Read NCHW windows in supported BIP/BSQ storage on the consumer stream.

        Omitted pool resolves the native context default. An explicit pool uses
        the same executor and retains its immutable resources and lane ceiling.
        Separate resource arguments validate the default's actual pair.
        Shared bank or slot pressure returns None before asynchronous work.
        Synchronous reads wait outside lifecycle locks and revalidate after wake.
        Drain held pending work to make progress. Source close preserves retained
        pendings.
        Context, output and operation stream remain live through completion.
        Indexes are one-based and keep a band axis for a single selection.
        """
        self._require_creator_process()
        from .._jpeg2000_pool import Jpeg2000Pool, _library as pool_library
        if pool is not None:
            if not isinstance(pool, Jpeg2000Pool):
                raise TypeError("pool must be a Jpeg2000Pool")
            pool._require_creator_process()
            if device_resource is not None or pinned_resource is not None:
                raise ValueError("pool and separate batch resources cannot be combined")
            pool_library()
        pool_owners = () if pool is None else (pool._owners or ())
        from .._memory_resource import MemoryResource
        if (device_resource is None) != (pinned_resource is None):
            raise ValueError("device_resource and pinned_resource must be supplied together")
        supplied = (device_resource, pinned_resource) if device_resource is not None else None
        resources = supplied if pool is None else None
        if resources:
            if any(not isinstance(r, MemoryResource) for r in resources):
                raise TypeError("batch resources must be MemoryResource owners")
            for resource in resources:
                resource._require_creator_process()
        if self.closed:
            raise ValueError("Jpeg2000Source is closed")
        library = _core._lib()
        if not hasattr(library, "cugeo_raster_jpeg2000_source_read_many_device_v1"):
            raise _core.UnsupportedError(
                "this cugeo-raster native library has no JPEG2000 batch ABI"
            )
        normalized = _batch_windows(windows, self.info.width, self.info.height)
        width, height = normalized[0][2:]
        selected = None
        if indexes is not None:
            from ._presentation import _indexes
            values, _ = _indexes(indexes, self.info.components)
            selected = (ct.c_uint32 * len(values))(*values)
        output_bands = self.info.components if selected is None else len(selected)
        output, stream_value, stream = _batch_output(
            destination, (len(normalized), output_bands, height, width), stream,
        )
        context_value = operator.index(getattr(context, "ptr", context))
        if context_value <= 0:
            raise ValueError("context must be a non-null CUDA context handle")
        maximum = operator.index(max_compressed_bytes)
        if maximum <= 0:
            raise ValueError("max_compressed_bytes must be positive")
        c_windows = _batch_c_windows(normalized)
        options = _core._Jpeg2000BatchOptionsV1()
        options.abi_size = ct.sizeof(options)
        options.context = context_value
        options.stream = stream_value
        options.max_compressed_bytes = maximum
        if selected is not None:
            options.band_indexes = selected
            options.band_index_count = len(selected)
        from ._nvtiff_convert import _locked

        while True:
            pair = supplied if pool is None else None
            if pool is not None:
                pool._require_creator_process()
            availability = ct.c_void_p()
            with _locked(self, *(pair or ()), *((pool,) if pool is not None else ())):
                if self.closed:
                    raise ValueError("Jpeg2000Source is closed")
                facts: dict[str, Any] = {}
                if pair:
                    if any(not r._handle for r in pair):
                        raise ValueError("JPEG2000 batch resource is closed")
                    facts.update(accounting_scope="shared-resource-cumulative-through-observation")
                handles = (None, None) if pair is None else tuple(r._handle for r in pair)
                handle = ct.c_void_p()
                error = _core._error()
                if pool is None:
                    status = library.cugeo_raster_jpeg2000_source_submit_many_device_v1(
                        self._source, c_windows, len(c_windows), ct.byref(output),
                        ct.byref(options), *handles, ct.byref(handle), ct.byref(availability),
                        ct.byref(error),
                    )
                else:
                    pool._require_open()
                    facts.update(accounting_scope="shared-resource-cumulative-through-observation")
                    status = library.cugeo_raster_jpeg2000_pool_submit_many_device_v1(
                        pool._handle, self._source, c_windows, len(c_windows), ct.byref(output),
                        ct.byref(options), ct.byref(handle), ct.byref(availability), ct.byref(error),
                    )
                _core._check(status, error)
                if handle:
                    pending = PendingBatch(handle, destination, self, context_value, stream)
                    pending._batch_resources = pool_owners if pool is not None else pair
                    pending._context_owner = context
                    pending._receipt_facts = facts
                    try:
                        if pool is not None:
                            facts["effective_pinned_capacity_bytes"] = pool.info().pinned_resource.hard_capacity_bytes
                        elif pair:
                            facts["effective_pinned_capacity_bytes"] = pair[1].info().hard_capacity_bytes
                    except BaseException:
                        _core._close_raw_handle_or_abort(
                            library.cugeo_raster_jpeg2000_batch_close_v1,
                            handle, _core._error(),
                        )
                        raise
            if handle:
                return pending if _submit else pending.complete()[1]
            try:
                if _submit:
                    return None
                error = _core._error()
                _core._check(library.cugeo_raster_jpeg2000_batch_availability_wait_v1(
                    availability, ct.byref(error)), error)
            finally:
                _core._close_raw_handle_or_abort(
                    library.cugeo_raster_jpeg2000_batch_availability_close_v1,
                    availability, _core._error(),
                )

    def submit_many_device_into(self, destination: Any, windows: Any, **options: Any) -> PendingBatch | None:
        """Submit device windows; retain the output and stream through completion."""
        return self.read_many_device_into(destination, windows, _submit=True, **options)

    @property
    def decoder_lanes(self) -> int:
        """Default maximum number of concurrently decoded native tiles."""
        return 8


    @property
    def closed(self) -> bool:
        return not bool(self._source)

    def _require_creator_process(self) -> None:
        require_creator_process(self._creator_pid, "JPEG2000 source")

    def close(self) -> None:
        self._require_creator_process()
        with self._partition_lock:
            self._close_partition_workers()
            _JPEG2000_SOURCE_LIFECYCLE.close(
                self,
                _core._lib().cugeo_raster_jpeg2000_source_close_v1,
                _core._error,
                _core._check,
            )

    def __enter__(self) -> "Jpeg2000Source":
        if self.closed:
            raise ValueError("Jpeg2000Source is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _core._abort_process) -> None:
        if getattr(self, "_failed_read_routes", ()):
            try:
                self.close()
            except BaseException:
                _abort()
        _JPEG2000_SOURCE_LIFECYCLE.finalize(self, _abort)


__all__ = [
    "Jpeg2000AffineExecution",
    "Jpeg2000AffinePrepared",
    "Jpeg2000BandMetadata",
    "Jpeg2000BatchReceipt",
    "PendingBatch",
    "Jpeg2000Execution",
    "Jpeg2000Info",
    "Jpeg2000Prepared",
    "Jpeg2000RejectedError",
    "Jpeg2000RejectionReason",
    "Jpeg2000RejectionReceipt",
    "Jpeg2000Source",
]
