# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronous mutations and close-time publication through one native owner."""
from __future__ import annotations
import ctypes as ct
import enum
import operator
import os
import threading
import weakref
from inspect import getattr_static
from collections.abc import Mapping
from dataclasses import fields
from functools import wraps
from typing import Any
from .. import _core, _read_geometry
from .._affine import from_native, to_native
from .._ffi.errors import (native_failure, operation_context, UnsupportedOperation,
                           DriverCapabilityError, RasterIOError)
from .._ffi.lifecycle import require_creator_process
from .._ffi.structures import _NativeRasterV1, _RasterWriteReceiptV1, _WriterBudget, _WriterOption, _WriterProfileInfo, _WriterSessionOptions, _WriterValue, _WriteBandMetadataV1
from .._ffi.structures import _NATIVE_SAMPLE_TYPES
from ..windows import _as_window
from ._abi import _COMPRESSIONS, _typed_library
from ._types import CRS, DatasetWriteBudget, DatasetWriteReceipt, DType, RasterWriteProfile, Resampling
from ._values import ColorInterp, Profile
_SAMPLE_NAMES = {value: key for key, value in _NATIVE_SAMPLE_TYPES.items()}
_DRIVERS = {1: 'GTiff', 2: 'COG', 3: 'nvJPEG2000'}
_COLORS = {1: ColorInterp.gray, 2: ColorInterp.red, 3: ColorInterp.green, 4: ColorInterp.blue, 5: ColorInterp.alpha, 7: ColorInterp.undefined}
_INTEGER_KEYS = {'width', 'height', 'count', 'blockxsize', 'blockysize', 'rows_per_strip'}
_SEQUENCE_KEYS = {'colorinterp', 'extra_samples', 'scales', 'offsets', 'overview_factors', 'block_shape', 'descriptions', 'units'}
_INTEGER_SEQUENCES = {'extra_samples', 'overview_factors', 'block_shape'}
_TEXT_KEYS = {'driver', 'compress', 'compression', 'interleave', 'photometric', 'bigtiff', 'pixel_interpretation'}

def _unsupported(message):
    failure = _core.UnsupportedError(message, context={"origin": "binding"})
    failure.code = 2
    raise failure

def _check(code, error, invalid=ValueError):
    if code:
        raise native_failure(code, error, invalid if code == 1 else None)

def _text(value):
    if not isinstance(value, str):
        raise TypeError('creation text must be a string')
    if '\x00' in value:
        raise ValueError('creation text contains NUL')
    return value.encode('utf-8')

def _primitive(value, key):
    import numpy as np
    if value is None:
        return _WriterValue()
    if key == 'dtype':
        value = np.dtype(value.value if isinstance(value, DType) else value).name
    elif key == 'crs':
        value = CRS.from_user_input(value).to_wkt(version='WKT2_2019')
    elif key == 'overview_resampling':
        from .._resampling import normalize
        value = normalize(value).name
    elif key in _TEXT_KEYS or key == 'colorinterp':
        if isinstance(value, enum.Enum):
            value = value.name
        if not isinstance(value, str):
            raise TypeError(f'{key} requires text or its public enum')
    if key in {'descriptions', 'units'} and not isinstance(value, str):
        raise TypeError(f'{key} requires text or None')
    if key in {'nodata', 'scales', 'offsets', 'transform'}:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f'{key} requires numeric values, not booleans or text')
        return _WriterValue(kind=3, number=float(value))
    if key in _INTEGER_KEYS or key in _INTEGER_SEQUENCES:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f'{key} requires integers, not booleans')
        value = operator.index(value)
        if not -(1 << 63) <= value < 1 << 63:
            raise OverflowError(f'{key} integer exceeds the native creation representation')
    if key == 'tiled':
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError('tiled must be a Boolean')
        return _WriterValue(1, 0, int(value), 0.0, None)
    if isinstance(value, str):
        return _WriterValue(4, 0, 0, 0.0, _text(value))
    if isinstance(value, (bool, np.bool_)):
        return _WriterValue(1, 0, int(value), 0.0, None)
    try:
        integer = operator.index(value)
    except TypeError:
        if not isinstance(value, (float, np.floating)):
            raise TypeError(f'{key} requires a primitive scalar')
        return _WriterValue(3, 0, 0, float(value), None)
    if not -(1 << 63) <= integer < 1 << 63:
        raise OverflowError(f'{key} integer exceeds the native creation representation')
    return _WriterValue(2, 0, integer, 0.0, None)

def _canonical_write_driver(value):
    driver = ct.c_uint32()
    error = _core._error()
    _check(_typed_library().cugeo_raster_writer_normalize_driver(_text(value), ct.byref(driver), ct.byref(error)), error)
    return _DRIVERS[driver.value]

def _creation_items(profile, creation):
    if isinstance(profile, RasterWriteProfile):
        if creation:
            failure = ValueError('typed profile and creation keywords are mutually exclusive')
            failure.code = 1
            raise failure
        return [(field.name, getattr(profile, field.name)) for field in fields(profile) if getattr(profile, field.name) is not None]
    if profile is not None and (not isinstance(profile, Mapping)):
        raise TypeError('profile must be a Profile, mapping, or RasterWriteProfile')
    return list(profile.items() if profile is not None else ()) + list(creation.items())

def _marshal_creation(items):
    rows = (_WriterOption * len(items))()
    owners = []
    for row, (key, value) in zip(rows, items):
        if not isinstance(key, str):
            raise TypeError('creation keys must be strings')
        name = key.lower() if key.isascii() else key
        if name == 'rpcs':
            from ..rpc import _creation_values
            values = (None,) if value is None else _creation_values(value)
        elif name == 'metadata':
            values = []
            if not isinstance(value, Mapping):
                raise TypeError('metadata requires a scope/domain mapping')
            for scope, domains in value.items():
                if isinstance(scope, bool):
                    raise TypeError('metadata scope requires dataset 0 or a one-based band')
                scope = operator.index(scope)
                if not 0 <= scope < 1 << 63:
                    raise ValueError('metadata scope requires dataset 0 or a one-based band')
                if not isinstance(domains, Mapping):
                    raise TypeError('metadata scope requires a domain mapping')
                for domain, entries in domains.items():
                    _text(domain)
                    if isinstance(entries, str):
                        entries = ((None, entries),)
                    elif isinstance(entries, Mapping):
                        entries = entries.items()
                    else:
                        raise TypeError('metadata domain requires a string mapping or raw XML text')
                    for item_key, item_value in entries:
                        if item_key is not None:
                            _text(item_key)
                        _text(item_value)
                        values.extend((None if scope == 0 else scope - 1, domain, item_key, item_value))
        elif name == 'transform' and value is not None:
            values = to_native(value)
        elif name in _SEQUENCE_KEYS:
            if isinstance(value, (str, bytes)):
                raise TypeError(f'{key} must be a sequence')
            values = tuple(value)
        else:
            values = (value,)
        native = (_WriterValue * len(values))(*(_primitive(value, name) for value in values))
        encoded = _text(key)
        owners.extend((encoded, native))
        row.key, row.values, row.value_count = (encoded, native, len(native))
    return (rows, owners)

def _whole_backing_bytes(source, device, native=None):
    from .._ffi.arrays import _backing_bytes
    if device:
        base, backing, ordinal, available = ct.c_uint64(), ct.c_uint64(), ct.c_int32(), ct.c_uint64()
        error = _core._error()
        _check(_typed_library().cugeo_raster_writer_device_facts(native.data, ct.byref(base), ct.byref(backing), ct.byref(ordinal), ct.byref(available), ct.byref(error)), error)
        return backing.value
    result = _backing_bytes(source, False)
    if result is None:
        _unsupported('missing capability: whole source backing capacity is unavailable')
    return int(result)

def _native_write_source(source, *, _byte_plane=False):
    import numpy as np
    from .._ffi.arrays import _validate_forward_extent
    if _byte_plane and isinstance(source, (bool, np.bool_)):
        _unsupported('scalar mask fills are unavailable; supply an HW array')
    if not isinstance(source, np.ndarray):
        raise TypeError('host writer input must be a NumPy array')
    if np.ma.isMaskedArray(source):
        _unsupported('masked array writing is unavailable')
    if not source.dtype.isnative:
        _unsupported('non-native-endian source conversion is unavailable')
    sample_type = (1 if source.dtype.name in {'bool', 'uint8'} else None) if _byte_plane else _NATIVE_SAMPLE_TYPES.get(source.dtype.name)
    if sample_type is None:
        _unsupported('source sample type is unavailable')
    if _byte_plane and source.ndim == 3:
        _unsupported('CHW mask presentation is unavailable; supply an HW plane')
    if _byte_plane and source.ndim != 2:
        raise TypeError('mask input must have HW shape')
    if source.ndim not in (2, 3) or any((size <= 0 for size in source.shape)):
        raise ValueError('source must have nonempty HW or CHW shape')
    if any((stride <= 0 for stride in source.strides)):
        raise ValueError('source strides must be positive')
    if source.ndim == 2:
        height, width = source.shape
        bands = 1
        row, pixel = source.strides
        band = source.dtype.itemsize
    else:
        bands, height, width = source.shape
        band, row, pixel = source.strides
    extent = (height - 1) * row + (width - 1) * pixel + (bands - 1) * band + source.dtype.itemsize
    _validate_forward_extent(source, extent)
    return _NativeRasterV1(ct.sizeof(_NativeRasterV1), 0, sample_type, 1, int(source.ctypes.data), extent, width, height, bands, row, pixel, band, (ct.c_uint64 * 4)())

def _native_device_write_source(source, *, _byte_plane=False):
    try:
        if _byte_plane:
            from .._ffi.arrays import _cuda_byte_plane
            raster, interface = _cuda_byte_plane(source, writable=False)
        else:
            return _core._cuda_interface(source, writable=False, _native_source=True)
    except _core.UnsupportedError as failure:
        failure.code = 2
        raise
    return (_NativeRasterV1(ct.sizeof(_NativeRasterV1), 0, 1, 3, int(raster.data), int(raster.extent_bytes), int(raster.width), int(raster.height), int(raster.bands), int(raster.row_stride_bytes), int(raster.pixel_stride_bytes), int(raster.band_stride_bytes), (ct.c_uint64 * 4)()), interface)

def _budget(value):
    return DatasetWriteBudget(resource_capacity_bytes=int(value.resource_capacity_bytes), resource_record_capacity=int(value.resource_record_capacity), admission_control_known_bytes=int(value.admission_control_known_bytes), admission_peak_bytes=int(value.admission_peak_bytes), codec_workspace_reservation_peak_bytes=int(value.codec_workspace_reservation_peak_bytes), codec_stack_record_peak_bytes=int(value.codec_stack_record_peak_bytes), backend_resource_control_peak_bytes=int(value.backend_resource_control_peak_bytes), backend_device_capacity_bytes=int(value.backend_device_capacity_bytes), backend_device_peak_bytes=int(value.backend_device_peak_bytes), borrowed_host_backing_peak_bytes=int(value.borrowed_host_backing_peak_bytes), borrowed_device_backing_peak_bytes=int(value.borrowed_device_backing_peak_bytes), sample_disk_bytes=int(value.sample_disk_bytes), sample_allocated_bytes=int(value.sample_allocated_bytes), mask_disk_bytes=int(value.mask_disk_bytes), mask_allocated_bytes=int(value.mask_allocated_bytes), mask_resource_control_peak_bytes=int(value.mask_resource_control_peak_bytes), mask_device_capacity_bytes=int(value.mask_device_capacity_bytes), mask_pinned_capacity_bytes=int(value.mask_pinned_capacity_bytes), output_disk_bytes=int(value.output_disk_bytes) if value.output_disk_available else None, output_allocated_bytes=int(value.output_allocated_bytes) if value.output_disk_available else None, encoded_spool_bytes=int(value.encoded_spool_bytes) if value.encoded_spool_available else None, encoded_spool_allocated_bytes=int(value.encoded_spool_allocated_bytes) if value.encoded_spool_available else None)

def _receipt(path, value, budget):
    return DatasetWriteReceipt(path=path, driver=_DRIVERS[int(value.driver)], backend={1: 'portable-host', 2: 'nvtiff', 3: 'nvjpeg2000'}[int(value.backend)], container={0: 'auto', 1: 'classic-tiff', 2: 'bigtiff'}[int(value.tiff_variant)], compression='jpeg2000-lossless' if int(value.driver) == 3 else _COMPRESSIONS[int(value.compression)], block_layout={1: 'strips', 2: 'tiles'}[int(value.block_layout)], **{name: int(getattr(value, name)) for name in ('logical_bytes', 'encoded_payload_bytes', 'metadata_bytes', 'file_bytes', 'chunk_count', 'mask_payload_bytes', 'mask_chunk_count', 'mask_device_to_host_bytes', 'mask_completion_host_waits', 'mask_resource_host_waits', 'peak_host_staging_bytes', 'layout_conversion_bytes', 'host_to_device_bytes', 'device_to_host_bytes', 'device_to_device_bytes', 'overview_count', 'codec_setup_ns', 'codec_encode_ns', 'codec_finalize_ns', 'encoded_write_ns', 'codec_cleanup_ns', 'staging_parse_ns', 'container_assembly_ns', 'file_sync_ns', 'verification_ns', 'publication_ns')}, overview_resampling={0: None, 1: 'nearest'}[int(value.overview_resampling)], reopened=bool(value.reopened), atomically_published=bool(value.atomically_published), budget=budget)


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        require_creator_process(self._creator_pid, 'writer')
        with self._lock:
            return method(self, *args, **kwargs)

    return call


class DatasetWriter:
    """Native staged writer. Mutations complete before returning; close publishes.

    Destruction aborts. Use explicit close or successful context exit to observe
    finalization errors. Input arrays are not retained after completed mutation.
    Calls on one writer are serialized and require its creating process.
    """

    @operation_context("dataset.open", unsupported=DriverCapabilityError, io=RasterIOError)
    def __init__(self, path: os.PathLike[str] | str, *, profile: RasterWriteProfile | Mapping | None=None, **creation):
        path = os.fspath(path)
        self._path = path.decode('utf-8') if isinstance(path, bytes) else path
        _text(self._path)
        self._creator_pid = os.getpid()
        self._lock = threading.RLock()
        self._handle = ct.c_void_p()
        self._library = _typed_library()
        self._receipt = None
        native, owners = _marshal_creation(_creation_items(profile, creation))
        options = _WriterSessionOptions()
        options.abi_size = ct.sizeof(options)
        error = _core._error()
        _check(self._library.cugeo_raster_writer_session_create(self._path.encode('utf-8'), None, native, len(native), ct.byref(options), ct.byref(self._handle), ct.byref(error)), error)
        if not self._handle:
            raise _core.CugeoRasterError('native writer creation returned no handle')
        try:
            self._finalizer = weakref.finalize(self, self._library.cugeo_raster_writer_session_release, self._handle)
        except BaseException:
            self._library.cugeo_raster_writer_session_release(self._handle)
            self._handle = ct.c_void_p()
            raise
        _ = owners

    @_serialized
    def _info(self):
        value = _WriterProfileInfo()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _check(self._library.cugeo_raster_writer_session_get_profile(self._handle, ct.byref(value), ct.byref(error)), error)
        return value

    @property
    def closed(self):
        return not bool(self._info().is_open)

    @property
    def name(self):
        return self._path

    @property
    def mode(self):
        return 'w'

    @property
    @_serialized
    def profile(self):
        info = self._info()
        result = Profile(driver=_DRIVERS[int(info.driver)], dtype=_SAMPLE_NAMES[int(info.sample_type)], width=int(info.width), height=int(info.height), count=int(info.band_count), crs=CRS.from_epsg(int(info.epsg)) if info.epsg else None, transform=from_native(info.transform) if info.transform_present else from_native((0, 1, 0, 0, 0, 1)), nodata=float(info.nodata) if info.nodata_status else None, tiled=info.block_layout == 2, blockxsize=int(info.block_width), blockysize=int(info.block_height), interleave='pixel', bigtiff={0: 'auto', 1: 'no', 2: 'yes'}[int(info.tiff_variant)])
        compression = _COMPRESSIONS[int(info.compression)]
        if compression != 'none':
            result['compress'] = 'jpeg2000' if int(info.driver) == 3 else compression
        colors = []
        extras = []
        scales = []
        offsets = []
        for index in range(int(info.band_count)):
            band = _WriteBandMetadataV1()
            band.abi_size = ct.sizeof(band)
            error = _core._error()
            _check(self._library.cugeo_raster_writer_session_get_band(self._handle, index, ct.byref(band), ct.byref(error)), error)
            colors.append(_COLORS[int(band.color_interpretation)])
            extras.append(int(band.extra_sample) if band.extra_sample_status else None)
            scales.append(float(band.scale) if band.scale_status else None)
            offsets.append(float(band.offset) if band.offset_status else None)
        result.update(colorinterp=tuple(colors), extra_samples=tuple(extras), scales=tuple(scales), offsets=tuple(offsets))
        if info.transform_present:
            result['pixel_interpretation'] = {1: 'area', 2: 'point'}[int(info.pixel_interpretation)]
        if info.overview_factor_count:
            values = (ct.c_uint64 * int(info.overview_factor_count))()
            required = ct.c_size_t()
            error = _core._error()
            _check(self._library.cugeo_raster_writer_session_get_overviews(self._handle, values, len(values), ct.byref(required), ct.byref(error)), error)
            result.update(overview_factors=tuple(values), overview_resampling=Resampling.nearest)
        if info.rpc_coefficient_count:
            values = (ct.c_double * int(info.rpc_coefficient_count))()
            required = ct.c_size_t()
            error = _core._error()
            _check(self._library.cugeo_raster_writer_session_get_rpc(self._handle, values, len(values), ct.byref(required), ct.byref(error)), error)
            from ..rpc import RPC
            result['rpcs'] = RPC._from_native(values)
        catalog = self._metadata()
        result.update(descriptions=tuple(value.value for value in catalog.descriptions),
                      units=tuple(value.value for value in catalog.units))
        metadata = {}
        for domain in catalog.domains:
            if domain.name == "RPC":
                continue
            metadata.setdefault(domain.bidx, {})[domain.name] = (domain.items[0].value if domain.kind == 'xml' and domain.items else {item.key: item.value for item in domain.items})
        if metadata:
            result['metadata'] = metadata
        return result

    def tags(self, bidx=0, ns=None):
        from ._metadata import _catalog_tags
        return _catalog_tags(self._metadata(), operator.index(bidx), ns or '')

    def tag_namespaces(self, bidx=0):
        from ._metadata import _catalog_namespaces
        return _catalog_namespaces(self._metadata(), operator.index(bidx))

    @_serialized
    def _metadata(self):
        from ._catalog import _library, _copy
        output, error = ct.c_void_p(), _core._error()
        _check(self._library.cugeo_raster_writer_session_get_metadata(self._handle, ct.byref(output), ct.byref(error)), error)
        try:
            return _copy(_library(), output)
        finally:
            self._library.cugeo_raster_metadata_release_v1(output)

    @property
    def width(self):
        return int(self._info().width)

    @property
    def height(self):
        return int(self._info().height)

    @property
    def count(self):
        return int(self._info().band_count)

    @property
    def indexes(self):
        return tuple(range(1, self.count + 1))

    @property
    def shape(self):
        return (self.height, self.width)

    @property
    def dtypes(self):
        return (_SAMPLE_NAMES[int(self._info().sample_type)],) * self.count

    @property
    def driver(self):
        return _DRIVERS[int(self._info().driver)]

    @property
    def meta(self):
        profile = self.profile
        return {key: profile[key] for key in ('driver', 'dtype', 'nodata', 'width', 'height', 'count', 'crs', 'transform')}

    @property
    @_serialized
    def receipt(self):
        if self._receipt is None:
            value = _RasterWriteReceiptV1()
            value.abi_size = ct.sizeof(value)
            present = ct.c_uint32()
            error = _core._error()
            _check(self._library.cugeo_raster_writer_session_get_receipt(self._handle, ct.byref(value), ct.byref(present), ct.byref(error)), error)
            if present.value:
                self._receipt = _receipt(self._path, value, _budget(value.budget))
        return self._receipt

    @property
    @_serialized
    def budget(self):
        value = _WriterBudget()
        value.abi_size = ct.sizeof(value)
        error = _core._error()
        _check(self._library.cugeo_raster_writer_session_get_budget(self._handle, ct.byref(value), ct.byref(error)), error)
        return _budget(value)

    def _preflight_device_source(self, source):
        absent = object()
        if getattr_static(source, '__cuda_array_interface__', absent) is absent:
            return False
        error = _core._error()
        _check(self._library.cugeo_raster_writer_session_preflight_device(self._handle, ct.byref(error)), error)
        return True

    @operation_context("dataset.write", io=RasterIOError)
    @_serialized
    def write(self, source, indexes=None, window=None, *, stream=None, masked=False):
        """Complete one full positive-stride host or CUDA mutation without publication."""
        info = self._info()
        if not info.is_open:
            failure = ValueError('writer is not open')
            failure.code = 1
            raise failure
        if not isinstance(masked, bool):
            raise TypeError('masked must be a Boolean')
        if masked:
            _unsupported('masked pixel writes are unavailable')
        import numpy as np
        scalar = False
        selected = None
        if indexes is not None:
            if isinstance(indexes, (bool, np.bool_)):
                raise TypeError('indexes must be integers')
            try:
                values = (operator.index(indexes),)
                scalar = True
            except TypeError:
                if isinstance(indexes, (str, bytes)):
                    raise TypeError('indexes must be integers')
                values = tuple(indexes)
                if any((isinstance(value, (bool, np.bool_)) for value in values)):
                    raise TypeError('band indexes must be integers, not booleans')
                values = tuple((operator.index(value) for value in values))
            if any((value < 0 or value > ct.c_uint64(-1).value for value in values)):
                failure = IndexError('writer band index is out of range')
                failure.code = 1
                raise failure
            selected = (ct.c_uint64 * len(values))(*values)
        device = self._preflight_device_source(source)
        interface = None
        if device:
            native, interface = _native_device_write_source(source)
            rank = len(interface['shape'])
        else:
            native = _native_write_source(source)
            rank = source.ndim
        if rank != (2 if scalar else 3):
            raise ValueError('source rank differs from band selection')
        if selected is not None:
            error = _core._error()
            _check(self._library.cugeo_raster_writer_session_preflight_bands(self._handle, selected, len(selected), ct.byref(error)), error, IndexError if len(selected) else ValueError)
        if window is not None:
            selected_window = _as_window(window, height=int(info.height), width=int(info.width), pairs=True)
            request = _read_geometry.request(selected_window, info, None, boundless=False, fill_value=None)
            error = _core._error()
            _check(self._library.cugeo_raster_writer_session_preflight_window(self._handle, ct.byref(request), ct.byref(error)), error)
        if interface is not None:
            stream_value, stream = _core._cuda_stream(stream, 'dataset writing')
        else:
            if stream is not None:
                _unsupported('host writing does not accept a CUDA stream')
            stream_value = 0
        backing = _whole_backing_bytes(source, interface is not None, native)
        error = _core._error()
        from .._ffi.cuda_driver import handoff
        fences = handoff(((interface, 'CUDA source'),), stream_value) if interface is not None else ()
        try:
            _check(self._library.cugeo_raster_writer_session_write(self._handle, ct.byref(native), backing, stream_value, ct.byref(error)), error)
        finally:
            for fence in fences:
                fence.close()
        return None

    @operation_context("dataset.close", io=RasterIOError)
    @_serialized
    def close(self):
        """Publish once; failed repeats raise the retained native failure."""
        error = _core._error()
        _check(self._library.cugeo_raster_writer_session_close(self._handle, ct.byref(error)), error)
        return None

    @operation_context("dataset.abort")
    @_serialized
    def abort(self):
        """Discard unpublished work; preserve an already published receipt."""
        error = _core._error()
        _check(self._library.cugeo_raster_writer_session_abort(self._handle, ct.byref(error)), error)
        return None

    def __enter__(self):
        if self.closed:
            raise ValueError('writer is not open')
        return self

    def __exit__(self, kind, exception, traceback):
        if exception is None:
            self.close()
        else:
            try:
                self.abort()
            except BaseException as cleanup:
                exception.cleanup_error = cleanup
        return False

    @operation_context("dataset.read")
    def read(self, *args, **kwargs):
        raise UnsupportedOperation('writer reads are unavailable', code=2, context={'operation': 'dataset.read', 'origin': 'binding'})

    @operation_context("dataset.read")
    def read_masks(self, *args, **kwargs):
        raise UnsupportedOperation('writer reads are unavailable', code=2, context={'operation': 'dataset.read', 'origin': 'binding'})

    @operation_context("dataset.read")
    def dataset_mask(self, *args, **kwargs):
        raise UnsupportedOperation('writer reads are unavailable', code=2, context={'operation': 'dataset.read', 'origin': 'binding'})

    @_serialized
    def write_mask(self, mask, window=None, *, stream=None):
        """Complete a dataset HW bool/uint8 validity mutation; close publishes.

        Nonzero values are valid. First partial mutation leaves untouched pixels
        invalid; later calls replace only their region. Host positive strides
        and tight CUDA HW are admitted. None selects the current CuPy stream;
        explicit streams override it. Declared producers join through events.
        Input can be released after return.
        """
        info = self._info()
        if not info.is_open:
            failure = ValueError('writer is not open')
            failure.code = 1
            raise failure
        interface = getattr(mask, '__cuda_array_interface__', None)
        if interface is None:
            native = _native_write_source(mask, _byte_plane=True)
            if stream is not None:
                _unsupported('host mask mutation does not accept a CUDA stream')
            stream_value = 0
        else:
            if len(interface.get('shape', ())) == 3:
                _unsupported('CHW mask presentation is unavailable; supply an HW plane')
            native, interface = _native_device_write_source(mask, _byte_plane=True)
            stream_value, stream = _core._cuda_stream(stream, 'mask mutation')
        request = None
        if window is not None:
            selected = _as_window(window, height=int(info.height), width=int(info.width), pairs=True)
            request = _read_geometry.request(selected, info, None, boundless=False, fill_value=None)
        backing = _whole_backing_bytes(mask, interface is not None, native)
        error = _core._error()
        from .._ffi.cuda_driver import handoff
        fences = handoff(((interface, 'CUDA mask source'),), stream_value) if interface is not None else ()
        try:
            _check(self._library.cugeo_raster_writer_session_write_mask(
                self._handle, ct.byref(native), backing,
                None if request is None else ct.byref(request), stream_value, ct.byref(error)), error)
        finally:
            for fence in fences:
                fence.close()
        return None

    def update_tags(self, *args, **kwargs):
        _unsupported('metadata mutation is unavailable')

    def set_band_description(self, *args, **kwargs):
        _unsupported('metadata mutation is unavailable')

    def set_band_unit(self, *args, **kwargs):
        _unsupported('metadata mutation is unavailable')

    @property
    def nodata(self):
        return self.profile['nodata']

    @nodata.setter
    def nodata(self, value):
        _unsupported('creation metadata is immutable')

    @property
    def crs(self):
        return self.profile['crs']

    @crs.setter
    def crs(self, value):
        _unsupported('creation metadata is immutable')

    @property
    def transform(self):
        return self.profile['transform']

    @transform.setter
    def transform(self, value):
        _unsupported('creation metadata is immutable')

    @property
    def scales(self):
        return tuple((1.0 if value is None else value for value in self.profile['scales']))

    @scales.setter
    def scales(self, value):
        _unsupported('creation metadata is immutable')

    @property
    def offsets(self):
        return tuple((0.0 if value is None else value for value in self.profile['offsets']))

    @offsets.setter
    def offsets(self, value):
        _unsupported('creation metadata is immutable')

    @property
    def colorinterp(self):
        return self.profile['colorinterp']

    @colorinterp.setter
    def colorinterp(self, value):
        _unsupported('creation metadata is immutable')

    @property
    def descriptions(self):
        return tuple(value.value for value in self._metadata().descriptions)

    @descriptions.setter
    def descriptions(self, value):
        _unsupported('creation metadata is immutable')

    @property
    def units(self):
        return tuple(value.value for value in self._metadata().units)

    @units.setter
    def units(self, value):
        _unsupported('creation metadata is immutable')


DatasetWriter.__module__ = "cugeo.raster.io"
