# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local registered-lattice warp; blocking calls use one explicit CUDA stream.

Device lattices build cells and an ordered bounding hierarchy on the GPU;
host lattices use host preparation. Device imagery, destination queries,
inverse maps and result planes stay resident. Results own
their CuPy storage independently of the session. No installed API is changed.
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import threading
import time

import cupy as cp
import numpy as np
from cupyx.profiler import time_range


class WarpError(RuntimeError):
    """Private native code: invalid=2, runtime=3, resource=4, busy=6, unsupported=7."""
    def __init__(self, code, detail):
        self.code = code
        super().__init__(f'local warp code {code}: {detail}')


def _invalid(detail):
    raise WarpError(2, detail)


def _shape(shape):
    if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        _invalid('shape requires two positive integers')
    if shape[0] * shape[1] > (2**63 - 1) // 8:
        _invalid('shape extent overflows')
    return tuple(shape)


def _epsg(crs):
    if not isinstance(crs, str) or not crs.startswith('EPSG:') or not crs[5:].isascii() or not crs[5:].isdigit():
        _invalid('CRS requires an EPSG:<integer> string')
    code = int(crs[5:])
    if not 0 < code < 2**32:
        _invalid('EPSG code out of range')
    return code


@dataclass(frozen=True)
class RegisteredGeolocationGrid:
    """One source's 2D Float64 longitude/latitude lattice in literal EPSG:4326.

    NumPy or CuPy C-contiguous arrays are borrowed until prepare_grid returns.
    Offset and signed nonzero step are in source pixels. Pixel center means
    half a lattice step; registration, outer bands and multiplicity follow the
    raster pixel contract. X nodata marks holes; unmarked nonfinite nodes remain
    unresolved. No terrain height or sensor metadata is required.
    """
    longitude: object
    latitude: object
    source_shape: tuple[int, int]
    offset: tuple[float, float]
    step: tuple[float, float]
    crs: str = 'EPSG:4326'
    convention: str = 'pixel_center'
    x_nodata: float | None = None

    def __post_init__(self):
        _shape(self.source_shape)
        if _epsg(self.crs) != 4326:
            raise WarpError(7, 'only EPSG:4326 grid charts are supported')
        if self.convention not in ('pixel_center', 'pixel_corner'):
            _invalid('unknown grid convention')
        if len(self.offset) != 2 or len(self.step) != 2 or not np.isfinite((*self.offset, *self.step)).all() or 0 in self.step:
            _invalid('grid registration requires finite offsets and finite nonzero steps')
        for a in (self.longitude, self.latitude):
            if not isinstance(a, (np.ndarray, cp.ndarray)) or a.dtype != np.dtype('float64') or not a.flags.c_contiguous:
                raise WarpError(7, 'grid requires contiguous Float64 NumPy/CuPy arrays')
            if a.ndim != 2 or min(a.shape) < 2:
                _invalid('grid requires at least two nodes per axis')
        if self.longitude.shape != self.latitude.shape:
            _invalid('longitude/latitude shape mismatch')
        if self.x_nodata is not None and not np.isscalar(self.x_nodata):
            _invalid('grid nodata must be a scalar')


@dataclass(frozen=True)
class Destination:
    """Explicit output shape, EPSG CRS and GDAL-order pixel-corner affine."""
    width: int
    height: int
    transform: tuple[float, float, float, float, float, float]
    crs: str

    def __post_init__(self):
        _shape((self.height, self.width))
        _epsg(self.crs)
        if len(self.transform) != 6 or not np.isfinite(self.transform).all():
            _invalid('destination affine requires six finite coefficients')


@dataclass(frozen=True)
class WarpPlane:
    """Owned/caller-owned packed Float32 pixels, UInt8 status and LSB validity.

    Status 0 valid, 1 outside coverage, 2 source nodata, 3 coordinate failure
    (including ambiguous/unresolved inverse). Tail validity bits are preserved.
    """
    pixels: cp.ndarray
    status: cp.ndarray
    validity: cp.ndarray

    @classmethod
    def empty(cls, destination):
        shape = (destination.height, destination.width)
        return cls(cp.empty(shape, cp.float32), cp.empty(shape, cp.uint8),
                   cp.zeros(((shape[0] * shape[1] + 7) // 8,), cp.uint8))


@dataclass(frozen=True)
class WarpResult:
    planes: dict[str, WarpPlane]
    receipt: dict

    def __getitem__(self, resampling):
        return self.planes[resampling]


class _Buffer(ct.Structure):
    _fields_ = [('pointer', ct.c_size_t), ('bytes', ct.c_size_t)]


class _Grid(ct.Structure):
    _fields_ = [(k, ct.c_size_t) for k in ('size', 'width', 'height', 'source_width', 'source_height')]+[
        ('longitude', ct.c_void_p), ('latitude', ct.c_void_p),
        ('longitude_bytes', ct.c_size_t), ('latitude_bytes', ct.c_size_t),
        ('offset', ct.c_double*2), ('step', ct.c_double*2)]+[
        (k, ct.c_uint32) for k in ('epsg', 'center', 'has_nodata', 'device')]+[('x_nodata', ct.c_double)]


class _Plane(ct.Structure):
    _fields_ = [(k, _Buffer) for k in ('pixels', 'status', 'validity')]


class _GridReceipt(ct.Structure):
    _fields_ = [('size', ct.c_size_t)]+[(k, ct.c_uint64) for k in (
        'device_bytes', 'temporary_device_bytes', 'host_cell_bytes', 'host_axis_bytes',
        'h2d_bytes', 'stream_synchronizations', 'indexed')]


class _Request(ct.Structure):
    _fields_ = [(k, ct.c_size_t) for k in ('size', 'source_width', 'source_height', 'width', 'height')]+[
        ('source', _Buffer), ('jp2', ct.c_char_p), ('jp2_bytes', ct.c_size_t), ('transform', ct.c_double*6)]+[
        (k, ct.c_uint32) for k in ('epsg', 'modes', 'has_nodata', 'reserved')]+[
        ('nodata', ct.c_double), ('fill', ct.c_double), ('producer_event', ct.c_size_t), ('output', _Plane*2)]


class _Receipt(ct.Structure):
    _fields_ = [('size', ct.c_size_t), ('preparation_seconds', ct.c_double),
                ('processing_seconds', ct.c_double), ('device_seconds', ct.c_double*4),
                ('decode_seconds', ct.c_double), ('inverse_counts', ct.c_uint64*7)]+[
                    (k, ct.c_uint64) for k in ('map_reused', 'projection_points', 'inverse_points',
                                               'workspace_bytes', 'retained_map_bytes')]


class PreparedGrid:
    """Immutable native cell snapshot owned by its live WarpSession."""
    def __init__(self, session, handle, source_shape, receipt):
        self.session, self.handle, self.source_shape, self.receipt = session, handle, source_shape, receipt

    def close(self):
        if not self.handle.value:
            return
        with self.session._guard():
            if self.handle.value:
                try:
                    self.session._call('grid_close', ct.byref(self.handle))
                finally:
                    if not self.handle.value:
                        self.session._grids.remove(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class WarpSession:
    """Reusable blocking owner bound to the current primary context and stream.

    Pass a nondefault CuPy stream explicitly. Inputs and caller outputs must be
    ready on it; producer_event orders work from another stream. Preparation
    snapshots device lattices on the GPU and host lattices through host Cells.
    Calls retain every input
    through completion and drain only this stream, including partial failure.
    Failed output contents are unspecified. Calls/close are serial and must run
    on the creating host thread with its context current. Use a context manager.
    """
    def __init__(self, *, library, inverse_library, helper_library, stream):
        if not isinstance(stream, cp.cuda.Stream) or stream.ptr <= 2:
            _invalid('an explicit nondefault CuPy stream is required')
        self.stream = stream
        self.context = cp.cuda.driver.ctxGetCurrent()
        self.thread = threading.get_ident()
        self._lock = threading.Lock()
        self._grids = []
        self.handle = ct.c_void_p()
        self.library = ct.CDLL(str(Path(library).resolve()))
        specs = {
            'open': [ct.c_size_t, ct.c_size_t, ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_void_p)],
            'grid': [ct.c_void_p, ct.POINTER(_Grid), ct.POINTER(ct.c_void_p), ct.POINTER(_GridReceipt)],
            'run': [ct.c_void_p, ct.c_void_p, ct.POINTER(_Request), ct.POINTER(_Receipt)],
            'grid_close': [ct.POINTER(ct.c_void_p)], 'close': [ct.POINTER(ct.c_void_p)],
        }
        self._entries = {}
        for key, spec in specs.items():
            entry = getattr(self.library, 'cugeo_local_warp_'+key)
            entry.argtypes = spec+[ct.c_void_p, ct.c_size_t]
            entry.restype = ct.c_int
            self._entries[key] = entry
        inverse = str(Path(inverse_library).resolve()).encode()
        helper = str(Path(helper_library).resolve()).encode()
        self._call('open', self.context, stream.ptr, inverse, len(inverse), helper, len(helper), ct.byref(self.handle))

    def _call(self, name, *args):
        error = ct.create_string_buffer(2048)
        code = self._entries[name](*args, error, len(error))
        if code:
            raise WarpError(code, error.value.decode(errors='replace'))

    def _guard(self):
        session = self
        class Guard:
            def __enter__(self):
                if threading.get_ident() != session.thread or cp.cuda.driver.ctxGetCurrent() != session.context:
                    _invalid('session host thread or CUDA context drift')
                if not session.handle.value:
                    _invalid('session is closed')
                if not session._lock.acquire(blocking=False):
                    raise WarpError(6, 'session is busy')
            def __exit__(self, *args):
                session._lock.release()
        return Guard()

    def prepare_grid(self, grid, *, producer_event=None, device=True):
        """Snapshot the lattice, using GPU preparation for two device planes.

        device=False explicitly stages device planes through the host reference.
        Exact axis clipping uses O(width+height) host spans; device preparation
        downloads no coordinate arrays. All borrowed inputs live through return.
        """
        with self._guard(), self.stream, time_range('registered grid preparation'):
            if not isinstance(grid, RegisteredGeolocationGrid):
                _invalid('prepare_grid requires RegisteredGeolocationGrid')
            if type(device) is not bool:
                _invalid('device preparation selector requires bool')
            tick = time.monotonic()
            self._event(producer_event)
            if producer_event is not None:
                self.stream.wait_event(producer_event)
            arrays = []
            use_device = device and all(isinstance(a, cp.ndarray) for a in (grid.longitude, grid.latitude))
            d2h = 0
            for a in (grid.longitude, grid.latitude):
                if isinstance(a, cp.ndarray):
                    if a.device.id != self.stream.device_id:
                        _invalid('grid device mismatch')
                    if not use_device:
                        a = a.get(stream=self.stream)
                        d2h += a.nbytes
                arrays.append(a)
            x, y = arrays
            sh, sw = grid.source_shape
            gh, gw = x.shape
            d = _Grid(ct.sizeof(_Grid), gw, gh, sw, sh, x.data.ptr if use_device else x.ctypes.data, y.data.ptr if use_device else y.ctypes.data,
                      x.nbytes, y.nbytes, (ct.c_double*2)(*grid.offset), (ct.c_double*2)(*grid.step),
                      4326, int(grid.convention == 'pixel_center'), int(grid.x_nodata is not None), int(use_device),
                      0 if grid.x_nodata is None else grid.x_nodata)
            handle = ct.c_void_p()
            receipt = _GridReceipt()
            receipt.size = ct.sizeof(_GridReceipt)
            self._call('grid', self.handle, ct.byref(d), ct.byref(handle), ct.byref(receipt))
            counts = {name: getattr(receipt, name) for name, _ in receipt._fields_ if name != 'size'}
            result = PreparedGrid(self, handle, grid.source_shape, dict(seconds=time.monotonic()-tick,
                grid_d2h_bytes=d2h, preparation='device' if use_device else 'host', **counts))
            self._grids.append(result)
            return result

    def warp_geolocation(self, image, grid, *, destination, resampling=('nearest', 'bilinear'), source_nodata=None, fill=0., out=None, producer_event=None, source_mask=None):
        """Warp C1 JP2 UInt16 or packed 2D Float32 CuPy to packed Float32 planes.

        The JP2 route uses native parse/decode and exact device cast. Source
        masks, other dtypes and strided planes are unsupported. Negative finite
        values are preserved. Nearest is exact; bilinear uses the raster pixel
        contract's nonzero contributors and clipped edge rule. No implicit
        radiometric conversion. All arrays are retained through blocking return.
        """
        temporary = not isinstance(grid, PreparedGrid)
        prepared = self.prepare_grid(grid, producer_event=producer_event) if temporary else grid
        try:
            with self._guard(), self.stream:
                if prepared.session is not self or not prepared.handle.value:
                    _invalid('prepared grid must belong to this live session')
                if not isinstance(destination, Destination):
                    _invalid('explicit Destination required')
                if source_mask is not None:
                    raise WarpError(7, 'source masks are unsupported')
                self._event(producer_event)
                modes = (resampling,) if isinstance(resampling, str) else tuple(resampling)
                if not modes or len(set(modes)) != len(modes) or any(m not in ('nearest', 'bilinear') for m in modes):
                    raise WarpError(7, 'resampling requires nearest and/or bilinear')
                if source_nodata is not None and (not np.isscalar(source_nodata) or np.isinf(source_nodata)):
                    _invalid('source nodata requires finite scalar or NaN')
                if not np.isscalar(fill) or np.isinf(fill) or (np.isfinite(fill) and abs(fill) > np.finfo(np.float32).max):
                    _invalid('fill requires Float32 finite scalar or NaN')
                sh, sw = prepared.source_shape
                d = _Request()
                d.size = ct.sizeof(_Request)
                d.source_width, d.source_height, d.width, d.height = sw, sh, destination.width, destination.height
                d.transform = (ct.c_double*6)(*destination.transform)
                d.epsg, d.modes = _epsg(destination.crs), sum(1 << ('nearest', 'bilinear').index(m) for m in modes)
                d.has_nodata, d.nodata, d.fill = int(source_nodata is not None), 0 if source_nodata is None else source_nodata, fill
                d.producer_event = 0 if producer_event is None else producer_event.ptr
                if isinstance(image, (str, Path)):
                    path = str(Path(image).resolve()).encode()
                    d.jp2, d.jp2_bytes = path, len(path)
                else:
                    self._array(image, (sh, sw), np.float32)
                    d.source = self._buffer(image)
                planes = {} if out is None else dict(out)
                if out is not None and set(planes) != set(modes):
                    _invalid('out must supply exactly the requested resampling planes')
                shape = (destination.height, destination.width)
                for mode in modes:
                    p = planes.setdefault(mode, WarpPlane.empty(destination)) if out is None else planes[mode]
                    if not isinstance(p, WarpPlane):
                        _invalid('out entries require WarpPlane')
                    for a, dims, dtype in ((p.pixels, shape, np.float32), (p.status, shape, np.uint8), (p.validity, ((shape[0]*shape[1]+7)//8,), np.uint8)):
                        self._array(a, dims, dtype)
                    d.output[('nearest', 'bilinear').index(mode)] = _Plane(*(self._buffer(a) for a in (p.pixels, p.status, p.validity)))
                receipt = _Receipt()
                receipt.size = ct.sizeof(_Receipt)
                tick = time.monotonic()
                self._call('run', self.handle, prepared.handle, ct.byref(d), ct.byref(receipt))
                return WarpResult(planes, dict(seconds=time.monotonic()-tick, preparation_seconds=receipt.preparation_seconds,
                    processing_seconds=receipt.processing_seconds, device_stage_seconds=list(receipt.device_seconds),
                    decode_device_seconds=receipt.decode_seconds, inverse_status_counts=list(receipt.inverse_counts),
                    map_reused=bool(receipt.map_reused),
                    projection_points=receipt.projection_points,
                    inverse_points=receipt.inverse_points, workspace_bytes=receipt.workspace_bytes,
                    retained_map_bytes=receipt.retained_map_bytes,
                    context=self.context, stream=self.stream.ptr, receipt_d2h_bytes=56,
                    image_d2h_bytes=0, query_d2h_bytes=0, map_d2h_bytes=0, blocking=True,
                    grid_preparation=prepared.receipt, codec_foreign_allocations='unknown'))
        finally:
            if temporary:
                prepared.close()

    def _array(self, a, shape, dtype):
        if not isinstance(a, cp.ndarray) or a.dtype != np.dtype(dtype) or not a.flags.c_contiguous:
            raise WarpError(7, 'device array dtype or layout is unsupported')
        if a.shape != shape:
            _invalid('device array shape mismatch')
        if a.device.id != self.stream.device_id:
            _invalid('device array context mismatch')

    @staticmethod
    def _event(event):
        if event is not None and not isinstance(event, cp.cuda.Event):
            _invalid('producer_event requires a live recorded CuPy event')

    @staticmethod
    def _buffer(a):
        return _Buffer(a.data.ptr, a.nbytes)

    def close(self):
        if self.handle.value:
            for grid in self._grids[:]:
                grid.close()
            with self._guard():
                self._call('close', ct.byref(self.handle))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def warp_geolocation(image, grid, *, destination, stream, library, inverse_library, helper_library, **options):
    """Blocking one-call convenience; results remain owned after session close."""
    with WarpSession(library=library, inverse_library=inverse_library, helper_library=helper_library, stream=stream) as session:
        return session.warp_geolocation(image, grid, destination=destination, **options)
