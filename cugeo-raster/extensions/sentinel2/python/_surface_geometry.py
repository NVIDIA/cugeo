# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native SAFE solar/viewing and EGM96 geometry preparation bindings."""

from __future__ import annotations

from ..._affine import to_native

import ctypes as ct
import math
import operator
import os
import threading
from dataclasses import dataclass
from typing import Any

from ... import _core
from ._availability import require_extension
from ..._ffi import cuda_driver
from ..._ffi.arrays import _cuda_stream, _require_cuda_array_ready
from ..._ffi.errors import ErrorCode
from ..._ffi.lifecycle import _close_resources, finalize_or_abort, require_creator_process


class _Options(ct.Structure):
    _fields_ = [
        (n, ct.c_uint32)
        for n in (
            "abi_size",
            "flags",
            "epsg",
            "interpolation",
            "dem_kind",
            "height_datum",
        )
    ] + [
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("transform", ct.c_double * 6),
        ("metres_per_unit", ct.c_double),
        ("dem_path", ct.c_char_p),
        ("hgt_cells", ct.POINTER(ct.c_int32)),
        ("hgt_cell_count", ct.c_size_t),
        ("dem_paths", ct.POINTER(ct.c_char_p)),
        ("dem_path_count", ct.c_size_t),
        ("mean_solar_zenith", ct.c_double),
        ("mean_solar_azimuth", ct.c_double),
        ("viewing_strategy", ct.c_uint32),
        ("viewing_detector_id", ct.c_uint32),
    ]


class _Info(ct.Structure):
    _fields_ = [
        (n, ct.c_uint32)
        for n in (
            "abi_size",
            "flags",
            "epsg",
            "interpolation",
            "height_datum",
            "reserved",
        )
    ] + [
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("staging_bytes", ct.c_size_t),
        ("resource_count", ct.c_size_t),
        ("irradiance_factor", ct.c_double),
        ("metres_per_unit", ct.c_double),
        ("viewing_zenith", ct.c_double * 13),
        ("viewing_azimuth", ct.c_double * 13),
        ("viewing_strategy", ct.c_uint32),
        ("viewing_detector_id", ct.c_uint32),
    ]


class _Coordinate(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("data", ct.c_void_p),
    ] + [
        (n, ct.c_size_t)
        for n in ("extent_bytes", "width", "height", "row_stride", "pixel_stride")
    ]


def _library():
    lib = _core._lib()
    lib.cugeo_raster_surface_geometry_compose_cuda.argtypes = [
        ct.POINTER(_core._Raster), ct.POINTER(_core._Raster), ct.c_uint32,
        ct.POINTER(_core._NativeRasterV1), ct.c_int32, ct.c_uint32, ct.c_size_t,
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_compose_cuda.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_plan_create.argtypes = [
        *[ct.c_void_p, ct.POINTER(_Options), ct.POINTER(ct.c_void_p)],
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_plan_create.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_plan_info.argtypes = [
        *[ct.c_void_p, ct.POINTER(_Info)],
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_plan_info.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_resource_path.argtypes = [
        *[ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)],
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_resource_path.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_workspace_bytes.argtypes = [
        *[ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_size_t)],
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_workspace_bytes.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_illumination_workspace_bytes.argtypes = (
        lib.cugeo_raster_surface_geometry_workspace_bytes.argtypes
    )
    lib.cugeo_raster_surface_geometry_illumination_workspace_bytes.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_sample_illumination_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_Coordinate),
        ct.POINTER(ct.c_double),
        ct.POINTER(_core._Raster),
        ct.POINTER(_core._Raster),
        ct.c_size_t,
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_sample_illumination_cuda.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_prepare_cuda.argtypes = [
        *[ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_void_p)],
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_prepare_cuda.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_execute_cuda.argtypes = [
        *[
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            ct.POINTER(_Coordinate),
            ct.POINTER(ct.c_double),
            ct.c_uint32,
            ct.POINTER(_core._Raster),
            ct.POINTER(_core._Raster),
            ct.c_uint32,
            ct.c_size_t,
        ],
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_surface_geometry_execute_cuda.restype = ct.c_uint32
    lib.cugeo_raster_surface_geometry_plan_release.argtypes = [ct.c_void_p]
    lib.cugeo_raster_surface_geometry_plan_release.restype = None
    lib.cugeo_raster_surface_geometry_prepared_release.argtypes = [ct.c_void_p]
    lib.cugeo_raster_surface_geometry_prepared_release.restype = None
    return lib


def _invoke(function, *args):
    error = _core._error()
    _core._check(function(*args, ct.byref(error)), error)


def _viewing_options(viewing, detector):
    if viewing == "mean" and detector is None:
        return 0, 0
    if viewing == "nodal" and detector is not None and not isinstance(detector, bool):
        try:
            detector = operator.index(detector)
        except TypeError as error:
            raise ValueError("Viewing detector must be an integer 1..12") from error
        if 1 <= detector <= 12:
            return 1, detector
    raise ValueError("Viewing requires mean without detector or nodal with detector 1..12")


def _size(value, name):
    value = operator.index(value)
    if not 0 < value <= ct.c_size_t(-1).value:
        raise ValueError(f"{name} must be a positive size_t")
    return value


@dataclass(frozen=True)
class SurfaceGeometryFields:
    """Caller-owned Float32 CUDA fields, angles in degrees and EGM96 heights.

    ``illumination`` is U*cos(solar zenith) for radiometric calibration. Terrain
    incidence/sky-view fields are obtained with ``terrain_illumination`` using
    elevation, solar zenith and grid solar azimuth, including its pixel halo.
    """

    solar_zenith: Any
    relative_azimuth: Any
    grid_solar_azimuth: Any
    elevation_m: Any
    elevation_km: Any
    illumination: Any

    def _arrays(self):
        return (
            self.solar_zenith,
            self.relative_azimuth,
            self.grid_solar_azimuth,
            self.elevation_m,
            self.elevation_km,
            self.illumination,
        )


class SurfaceGeometryPlan:
    """Native spatial solar and EGM96 DEM preparation for a selected L1C tile.

    ``product`` is an open Sentinel2Product. Destination shape is (height,width)
    with a north-up square-pixel WGS84 UTM corner affine. ``dem`` is a native
    GeoTIFF, or an HGT directory with explicit (west,south) ``hgt_cells``.
    Declare GeoTIFF height units via ``metres_per_unit`` and datum ``egm96``.
    ``viewing="mean"`` uses per-band means without a detector. ``viewing="nodal"``
    requires physical ``detector`` 1..12 and samples only its registered grids.
    Zenith uses bilinear degrees; azimuth uses weighted unit vectors with
    length <=1e-12 undefined. Missing pairs have no coverage; malformed selected
    grids fail. Unused nodal metadata does not affect mean mode.
    Bilinear is the default; ``cubic_bspline`` matches ndimage order=3 without
    prefilter. Missing metadata fails; void/missing terrain samples remain NaN.
    """

    def __init__(
        self,
        product,
        *,
        shape,
        transform,
        epsg,
        dem,
        hgt_cells=None,
        metres_per_unit=1.0,
        height_datum="egm96",
        interpolation="bilinear",
        mean_solar_angles=None,
        _dem_resource=None,
        viewing="mean",
        detector=None,
    ):
        require_extension()
        self._handle = ct.c_void_p()
        self._lock = threading.RLock()
        strategy, detector_id = _viewing_options(viewing, detector)
        self._library = _library()
        self._creator_pid = os.getpid()
        if product.closed:
            raise ValueError("Sentinel2Product is closed")
        if height_datum != "egm96":
            raise ValueError("Surface radiometry requires EGM96 orthometric heights")
        mode = {"bilinear": 0, "cubic_bspline": 1}[interpolation]
        height, width = (_size(v, "shape") for v in shape)
        epsg = operator.index(epsg)
        if not 0 < epsg < 2**32:
            raise ValueError("EPSG must fit uint32")
        if mean_solar_angles is not None:
            mean_solar_angles = tuple(float(v) for v in mean_solar_angles)
            if len(mean_solar_angles) != 2 or any(
                not math.isfinite(v) for v in mean_solar_angles
            ):
                raise ValueError(
                    "Explicit mean solar angles require two finite degree values"
                )
        cells = [] if hgt_cells is None else list(hgt_cells)
        flat = [operator.index(v) for pair in cells for v in pair]
        if len(flat) != len(cells) * 2 or any(not -(2**31) <= v < 2**31 for v in flat):
            raise ValueError("HGT cells must be int32 (west,south) pairs")
        cells_array = (ct.c_int32 * len(flat))(*flat)
        dem_paths = (
            []
            if hgt_cells is not None
            else ([dem] if isinstance(dem, (str, bytes, os.PathLike)) else list(dem))
        )
        dem_array = (ct.c_char_p * len(dem_paths))(
            *(os.fsencode(path) for path in dem_paths)
        )
        options = _Options(
            ct.sizeof(_Options),
            0,
            epsg,
            mode,
            int(hgt_cells is None),
            0,
            width,
            height,
            (ct.c_double * 6)(*to_native(transform)),
            float(metres_per_unit),
            os.fsencode(dem) if hgt_cells is not None else None,
            cells_array,
            len(cells),
            dem_array,
            len(dem_paths),
            *(
                mean_solar_angles
                if mean_solar_angles is not None
                else (float("nan"), float("nan"))
            ),
            strategy, detector_id,
        )
        if _dem_resource is None:
            _invoke(
                self._library.cugeo_raster_surface_geometry_plan_create,
                product._product,
                ct.byref(options),
                ct.byref(self._handle),
            )
        else:
            _dem_resource._create_plan(
                self._library, product._product, options, self._handle
            )
        try:
            info = _Info()
            info.abi_size = ct.sizeof(info)
            _invoke(
                self._library.cugeo_raster_surface_geometry_plan_info,
                self._handle,
                ct.byref(info),
            )
            self.shape = (info.height, info.width)
            self.viewing_zenith = tuple(info.viewing_zenith)
            self.viewing_azimuth = tuple(info.viewing_azimuth)
            self.viewing = "nodal" if info.viewing_strategy else "mean"
            self.detector = info.viewing_detector_id or None
            self.irradiance_factor = info.irradiance_factor
            self.metres_per_unit = info.metres_per_unit
            self.staging_bytes = info.staging_bytes
            paths = []
            for index in range(info.resource_count):
                size = ct.c_size_t()
                function = self._library.cugeo_raster_surface_geometry_resource_path
                _invoke(function, self._handle, index, None, 0, ct.byref(size))
                buffer = ct.create_string_buffer(size.value)
                _invoke(
                    function, self._handle, index, buffer, len(buffer), ct.byref(size)
                )
                paths.append(os.fsdecode(buffer.value))
            self.resources = tuple(paths)
            self.interpolation = interpolation
            self.mean_solar_angles = mean_solar_angles
        except BaseException:
            self.close()
            raise

    @staticmethod
    def workspace_bytes(shape):
        """Return exact caller-owned scratch capacity, aligned to eight bytes."""
        require_extension()
        height, width = (_size(v, "shape") for v in shape)
        result = ct.c_size_t()
        _invoke(
            _library().cugeo_raster_surface_geometry_workspace_bytes,
            width,
            height,
            ct.byref(result),
        )
        return result.value

    @staticmethod
    def illumination_workspace_bytes(shape):
        """Return registered illumination scratch bytes, aligned to eight bytes."""
        require_extension()
        height, width = (_size(v, "shape") for v in shape)
        result = ct.c_size_t()
        _invoke(
            _library().cugeo_raster_surface_geometry_illumination_workspace_bytes,
            width,
            height,
            ct.byref(result),
        )
        return result.value

    def prepare(self, *, maximum_rows, stream=None, _dem_upload=None):
        """Upload resources and bind the current context; waits for staging stream."""
        require_extension()
        with self._lock:
            self._require_open()
            return SurfaceGeometryPrepared(
                self, maximum_rows=maximum_rows, stream=stream, _dem_upload=_dem_upload
            )

    def _require_open(self):
        require_creator_process(self._creator_pid, "SurfaceGeometryPlan")
        if not self._handle:
            raise ValueError("SurfaceGeometryPlan is closed")

    def close(self):
        with self._lock:
            if self._handle:
                self._require_open()
                self._library.cugeo_raster_surface_geometry_plan_release(self._handle)
                self._handle = ct.c_void_p()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_handle", _abort)


def _registration(offset, step, convention):
    if (
        convention not in ("pixel_corner", "pixel_center")
        or len(offset) != 2
        or len(step) != 2
    ):
        raise ValueError("Source registration requires X/Y offset, step and convention")
    return (ct.c_double * 4)(
        *(
            float(o) + (0.5 * float(s) if convention == "pixel_center" else 0)
            for o, s in zip(offset, step)
        ),
        *step,
    )


class SurfaceGeometryPrepared:
    """Uploaded native geometry resources. Calls serialize access to owned scratch
    in coordinate stages. Distinct prepared objects can execute independently.
    """

    def __init__(self, plan, *, maximum_rows, stream=None, _dem_upload=None):
        require_extension()
        self._handle = ct.c_void_p()
        self._lock = threading.RLock()
        self._creator_pid = os.getpid()
        self._library = plan._library
        stream, stream_owner = _cuda_stream(stream, "surface geometry")
        context = cuda_driver.current_context(cuda_driver.driver)
        if _dem_upload is None:
            _invoke(
                self._library.cugeo_raster_surface_geometry_prepare_cuda,
                plan._handle,
                context,
                _size(maximum_rows, "maximum_rows"),
                stream,
                ct.byref(self._handle),
            )
        else:
            _dem_upload._prepare(
                plan, context, _size(maximum_rows, "maximum_rows"), stream, self._handle
            )

    def execute(
        self,
        *,
        out: SurfaceGeometryFields,
        workspace,
        band="B04",
        origin=(0, 0),
        stream=None,
    ):
        """Fill a destination window; all arrays remain on the device. Waits for stream."""
        require_extension()
        return self._execute(None, None, out, workspace, band, origin, stream)

    def sample_solar(
        self,
        longitude,
        latitude,
        *,
        out: SurfaceGeometryFields,
        workspace,
        band="B04",
        stream=None,
    ):
        """Sample WGS84 Float64 degree coordinates; elevation fields are NaN."""
        require_extension()
        return self._execute(
            (longitude, latitude), None, out, workspace, band, (0, 0), stream
        )

    def sample_registered_solar(
        self,
        longitude,
        latitude,
        *,
        offset,
        step,
        convention,
        out,
        workspace,
        band="B04",
        origin=(0, 0),
        stream=None,
    ):
        """Sample a registered WGS84 lattice at source pixel centers.

        Offset/step are (X,Y) source pixels. pixel_center registration places
        node zero at offset+step/2; pixel_corner places it at offset.
        Invalid contributing nodes write NaN. No host pixel calculations occur.
        """
        require_extension()
        registration = _registration(offset, step, convention)
        return self._execute(
            (longitude, latitude), registration, out, workspace, band, origin, stream
        )

    def sample_registered_illumination(
        self,
        longitude,
        latitude,
        *,
        offset,
        step,
        convention,
        out,
        workspace,
        origin=(0, 0),
        stream=None,
    ):
        """Write only U*cos(SZA); registration matches sample_registered_solar.

        Caller-owned positive-stride Float32 output and packed aligned UInt8
        scratch remain live through return. Uses illumination_workspace_bytes;
        no convergence, viewing, azimuth or terrain evaluation. Waits on stream.
        """
        require_extension()
        return self._execute(
            (longitude, latitude),
            _registration(offset, step, convention),
            out,
            workspace,
            None,
            origin,
            stream,
            illumination_only=True,
        )

    def viewing(self, *, out, workspace, band, origin=(0, 0), stream=None):
        """Write (viewing zenith, relative azimuth) Float32 fields on caller stream.

        Nodal mode samples only the selected detector; paired viewing gaps remain
        NaN. Mean mode broadcasts the mean zenith and preserves relative arithmetic.
        """
        return self._execute(None, None, out, workspace, band, origin, stream, viewing_only=True)

    def relative_azimuth(self, *, out, workspace, band, origin=(0, 0), stream=None):
        """Write band-specific relative azimuth while sharing solar/terrain fields."""
        require_extension()
        return self._execute(
            None, None, out, workspace, band, origin, stream, relative_only=True
        )

    def _execute(
        self,
        coordinates,
        registration,
        out,
        workspace,
        band,
        origin,
        stream,
        relative_only=False,
        illumination_only=False,
        viewing_only=False,
    ):
        from .surface_reflectance import _BANDS, _descriptor, _descriptors

        with self._lock:
            self._require_open()
            stream, stream_owner = _cuda_stream(stream, "surface geometry")
            outputs = _descriptors(
                out if viewing_only else ((out,) if relative_only or illumination_only else out._arrays()),
                2 if viewing_only else (1 if relative_only or illumination_only else 6),
                writable=True,
                stream=stream,
            )
            scratch = _descriptor(workspace, writable=True, stream=stream, dtype=1)
            x, y = (operator.index(v) for v in origin)
            if min(x, y) < 0 or max(x, y) > ct.c_size_t(-1).value:
                raise ValueError("Invalid geometry window origin")
            descriptors = (
                None
                if coordinates is None
                else (_Coordinate * 2)(*[_coordinate(v, stream) for v in coordinates])
            )
            if illumination_only:
                _invoke(
                    self._library.cugeo_raster_surface_geometry_sample_illumination_cuda,
                    self._handle,
                    x,
                    y,
                    descriptors,
                    registration,
                    outputs,
                    ct.byref(scratch),
                    stream,
                )
                return out
            _invoke(
                self._library.cugeo_raster_surface_geometry_execute_cuda,
                self._handle,
                x,
                y,
                descriptors,
                registration,
                3 if viewing_only else int(relative_only),
                outputs,
                ct.byref(scratch),
                _BANDS.index(band),
                stream,
            )
            return out

    def _require_open(self):
        require_creator_process(self._creator_pid, "SurfaceGeometryPrepared")
        if not self._handle:
            raise ValueError("SurfaceGeometryPrepared is closed")

    def close(self):
        with self._lock:
            if self._handle:
                self._require_open()
                self._library.cugeo_raster_surface_geometry_prepared_release(
                    self._handle
                )
                self._handle = ct.c_void_p()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_handle", _abort)


def _coordinate(array, stream):
    import numpy as np

    try:
        interface = array.__cuda_array_interface__
    except AttributeError as exc:
        raise TypeError("Solar coordinates need CUDA arrays") from exc
    shape = interface["shape"]
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Solar coordinates need rank-two nonempty CUDA arrays")
    dtype = np.dtype(interface["typestr"])
    if (
        dtype != np.dtype("float64")
        or not dtype.isnative
        or interface.get("mask") is not None
        or interface.get("version", 0) < 2
    ):
        raise _core.UnsupportedError(
            "capability-gap: solar coordinates need native Float64, interface v2+ and no masks"
        )
    _require_cuda_array_ready(interface, stream, "solar coordinates")
    height, width = shape
    row, pixel = interface.get("strides") or (width * 8, 8)
    if min(row, pixel) <= 0:
        raise ValueError("Solar coordinate strides must be positive")
    extent = (height - 1) * row + (width - 1) * pixel + 8
    return _Coordinate(
        ct.sizeof(_Coordinate),
        0,
        interface["data"][0],
        extent,
        width,
        height,
        row,
        pixel,
    )


def source_illumination_workspace_bytes(shape):
    """Packed nodal Float64 scratch for an acquisition-derived illumination lattice."""
    require_extension()
    height, width = (_size(v, "lattice shape") for v in shape)
    lib = _library()
    lib.cugeo_raster_source_illumination_workspace_bytes.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_source_illumination_workspace_bytes.restype = ct.c_uint32
    result = ct.c_size_t()
    _invoke(
        lib.cugeo_raster_source_illumination_workspace_bytes,
        width,
        height,
        ct.byref(result),
    )
    return result.value


def source_illumination(
    longitude,
    latitude,
    height,
    sun_vectors,
    *,
    offset,
    step,
    convention,
    out,
    workspace,
    origin=(0, 0),
    stream=None,
):
    """Sample acquisition-derived U*cos(SZA) at registered source pixel centres.

    Geometry is Float64 CUDA WGS84 longitude/latitude degrees and ellipsoidal
    height metres. sun_vectors contains three Float64 CUDA ITRS metre fields
    broadcastable to the physical lattice (usually one vector per row).
    Output is caller-owned Float32; scratch is packed aligned UInt8. Invalid
    contributing nodes/coverage yield NaN. Waits only on the selected stream.
    """
    require_extension()
    from .surface_reflectance import _descriptor

    pointer, stream = _cuda_stream(stream, "source illumination")
    if (
        len(sun_vectors) != 3
        or len(origin) != 2
        or any(
            operator.index(v) < 0 or operator.index(v) > ct.c_size_t(-1).value
            for v in origin
        )
    ):
        raise ValueError("Expected three Sun components and nonnegative X/Y origin")
    coordinates = (_Coordinate * 6)(
        *(_coordinate(v, pointer) for v in (longitude, latitude, height, *sun_vectors))
    )
    registration = _registration(offset, step, convention)
    output = _descriptor(out, writable=True, stream=pointer)
    scratch = _descriptor(workspace, writable=True, stream=pointer, dtype=1)
    lib = _library()
    lib.cugeo_raster_source_illumination_cuda.argtypes = [
        ct.POINTER(_Coordinate),
        ct.POINTER(_core._Raster),
        ct.POINTER(_core._Raster),
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_source_illumination_cuda.restype = ct.c_uint32
    _invoke(
        lib.cugeo_raster_source_illumination_cuda,
        coordinates,
        ct.byref(output),
        ct.byref(scratch),
        registration,
        operator.index(origin[0]),
        operator.index(origin[1]),
        pointer,
    )
    return out


class SurfaceFieldSampler:
    """Native UTM common-grid coefficient maps sampled onto registered raw pixels.

    Creation prepares bounded coordinate resources in the current context.
    sample() writes three caller-owned Float32 source fields and waits only on
    the selected stream. No coefficient pixels are uploaded or retained.
    """

    def __init__(self, *, shape, transform, epsg, maximum_rows):
        require_extension()
        self._handle = ct.c_void_p()
        self._lock = threading.RLock()
        self._creator_pid = os.getpid()
        self._library = _library()
        self._library.cugeo_raster_surface_field_sampler_create.argtypes = [
            ct.POINTER(ct.c_double),
            ct.c_uint32,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.POINTER(_core._Error),
        ]
        self._library.cugeo_raster_surface_field_sampler_create.restype = ct.c_uint32
        self._library.cugeo_raster_surface_field_sampler_release.argtypes = [
            ct.c_void_p
        ]
        self._library.cugeo_raster_surface_field_sampler_release.restype = None
        if len(shape) != 2:
            raise ValueError("Expected common-grid shape (height, width)")
        height, width = (_size(v, "common grid shape") for v in shape)
        _invoke(
            self._library.cugeo_raster_surface_field_sampler_create,
            (ct.c_double * 6)(*to_native(transform)),
            operator.index(epsg),
            width,
            height,
            _size(maximum_rows, "maximum_rows"),
            cuda_driver.current_context(cuda_driver.driver),
            ct.byref(self._handle),
        )

    @staticmethod
    def workspace_bytes(shape):
        require_extension()
        height, width = (_size(v, "source window") for v in shape)
        lib = _library()
        lib.cugeo_raster_surface_field_sampler_workspace_bytes.argtypes = [
            ct.c_size_t,
            ct.c_size_t,
            ct.POINTER(ct.c_size_t),
            ct.POINTER(_core._Error),
        ]
        lib.cugeo_raster_surface_field_sampler_workspace_bytes.restype = ct.c_uint32
        result = ct.c_size_t()
        _invoke(
            lib.cugeo_raster_surface_field_sampler_workspace_bytes,
            width,
            height,
            ct.byref(result),
        )
        return result.value

    def sample(
        self,
        longitude,
        latitude,
        fields,
        *,
        offset,
        step,
        convention,
        out,
        workspace,
        origin=(0, 0),
        stream=None,
    ):
        """Sample path/transmission/albedo maps onto source centres. No extrapolation.

        Coordinate fields are Float64 WGS84 degrees. offset/step are X/Y source
        pixels with pixel_corner or pixel_center registration. All three input
        fields match the common grid; outputs match the requested source window.
        Invalid contributing nodes/fields and outside coverage write NaN.
        """
        require_extension()
        from .surface_reflectance import _descriptor, _descriptors

        with self._lock:
            self._require_open()
            pointer, stream = _cuda_stream(stream, "source fields")
            x, y = (operator.index(v) for v in origin)
            if min(x, y) < 0 or max(x, y) > ct.c_size_t(-1).value:
                raise ValueError("Invalid source window origin")
            registration = _registration(offset, step, convention)
            coordinates = (_Coordinate * 2)(
                _coordinate(longitude, pointer), _coordinate(latitude, pointer)
            )
            inputs = _descriptors(fields, 3, writable=False, stream=pointer)
            outputs = _descriptors(out, 3, writable=True, stream=pointer)
            scratch = _descriptor(workspace, writable=True, stream=pointer, dtype=1)
            lib = self._library
            lib.cugeo_raster_surface_field_sampler_sample_cuda.argtypes = [
                ct.c_void_p,
                ct.POINTER(_Coordinate),
                ct.POINTER(ct.c_double),
                ct.c_size_t,
                ct.c_size_t,
                ct.POINTER(_core._Raster),
                ct.POINTER(_core._Raster),
                ct.POINTER(_core._Raster),
                ct.c_size_t,
                ct.POINTER(_core._Error),
            ]
            lib.cugeo_raster_surface_field_sampler_sample_cuda.restype = ct.c_uint32
            _invoke(
                lib.cugeo_raster_surface_field_sampler_sample_cuda,
                self._handle,
                coordinates,
                registration,
                x,
                y,
                inputs,
                outputs,
                ct.byref(scratch),
                pointer,
            )
            return out

    def _require_open(self):
        require_creator_process(self._creator_pid, "SurfaceFieldSampler")
        if not self._handle:
            raise ValueError("SurfaceFieldSampler is closed")

    def close(self):
        with self._lock:
            if self._handle:
                self._require_open()
                self._library.cugeo_raster_surface_field_sampler_release(self._handle)
                self._handle = ct.c_void_p()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_handle", _abort)


class _SurfaceGeometryComposition:
    """Scoped borrowed composition enqueues; one supplied-stream drain on close.

    Retains inputs/outputs/selection and the resolved stream owner until safe
    completion, also when an iterator or enqueue fails. Reused input storage
    may be overwritten only by subsequent work on the same stream. Use on the
    creating thread/process/context. Failed close retains owners for retry;
    failed finalization aborts before uncertain last-use owners are reclaimed.
    """

    def __init__(self, stream):
        self._pending = False
        self._retained = []
        self._closed = False
        self._stream, self._stream_owner = _cuda_stream(stream, "surface geometry composition")
        self._context = cuda_driver.current_context(cuda_driver.driver)
        cuda_driver.require_uncaptured(self._stream, _library)
        self._creator_pid = os.getpid()
        self._thread = threading.get_ident()

    def _require_open(self):
        require_creator_process(self._creator_pid, "Surface geometry composition")
        if self._closed or threading.get_ident() != self._thread:
            raise ValueError("Geometry composition is closed or belongs to another thread")

    def compose(self, candidates, *, out, selection=None, product_index, reuse=False):
        from .surface_reflectance import _descriptors

        self._require_open()
        if cuda_driver.current_context(cuda_driver.driver) != self._context:
            raise ValueError("Geometry composition belongs to another CUDA context")
        count = len(candidates)
        if (bool(reuse), count) not in ((False, 1), (False, 7), (True, 2)):
            raise ValueError("Composition needs one/seven fields or two selected fields")
        index = operator.index(product_index)
        if not 0 <= index < 2**31 or (count != 1 and selection is None):
            raise ValueError("Composition requires nonnegative Int32 product index and selection")
        inputs = _descriptors(candidates, count, writable=False, stream=self._stream)
        outputs = _descriptors(out, count, writable=True, stream=self._stream)
        selected = None
        if selection is not None:
            from ..._ffi.arrays import _cuda_interface
            selected, interface = _cuda_interface(selection, writable=True, _native_source=True)
            if selected.sample_type != 4 or selected.bands != 1 or len(interface["shape"]) != 2:
                raise ValueError("Geometry selection requires an HW Int32 field")
            _require_cuda_array_ready(interface, self._stream, "geometry selection")
        lib = _library()
        self._retained.append((tuple(candidates), tuple(out), selection))
        self._pending = True
        _invoke(lib.cugeo_raster_surface_geometry_compose_cuda, inputs, outputs, count,
                None if selected is None else ct.byref(selected), index, int(reuse), self._stream)
        return out

    def close(self):
        if not self._closed:
            self._require_open()
            if self._pending:
                try:
                    cuda_driver.synchronize_stream(self._context, self._stream, _library)
                except _core.CugeoRasterError as error:
                    if error.code is None:
                        error.code = ErrorCode.CUDA_ERROR
                    raise
                self._pending = False
            self._retained.clear()
            self._stream_owner = None
            self._closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, kind, error, traceback):
        _close_resources((self,), error)

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_pending", _abort)


def compose_surface_geometry(candidates, *, out, selection=None, product_index, reuse=False, stream=None):
    """Compose first-complete CUDA tuples, or copy two fields by proven selection.

    One illumination or seven geometry fields use first-complete mode. Reuse
    copies two fields where Int32 selection equals product_index. Index zero
    initializes output NaNs; complete selection initializes to -1. Disjoint
    caller buffers stay live until this blocking supplied-stream call returns.
    """
    with _SurfaceGeometryComposition(stream) as composition:
        return composition.compose(candidates, out=out, selection=selection,
                                   product_index=product_index, reuse=reuse)
