# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA homogeneous Lambertian inversion with explicit atmospheric coefficients."""

from __future__ import annotations

import ctypes as ct
import sys
from dataclasses import dataclass
from numbers import Integral
from typing import Any

from ... import _core
from ._availability import require_extension
from ..._ffi.arrays import (
    _cuda_interface,
    _cuda_stream,
    _require_cuda_array_ready,
)

__all__ = [
    "compose_surface_geometry",
    "AtmosphericCoefficients",
    "AtmosphericLUT",
    "BandCalibration",
    "RadiativeTerms",
    "Sen2CorLUT",
    "SurfaceFieldSampler",
    "SurfaceGeometryFields",
    "SurfaceGeometryPlan",
    "SurfaceGeometryPrepared",
    "VisibilityResult",
    "correct_surface",
    "correction_workspace_bytes",
    "encode_l2a",
    "l1b_to_reflectance",
    "quality_validity",
    "read_sen2cor_lut",
    "retrieve_visibility",
    "source_illumination",
    "source_illumination_workspace_bytes",
    "terrain_coefficients",
    "terrain_illumination",
    "toa_to_surface",
    "visibility_workspace_bytes",
]

_BANDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)
_SURFACE_BANDS = frozenset(b for b in _BANDS if b != "B10")


@dataclass(frozen=True)
class AtmosphericCoefficients:
    """Dimensionless path, transmission and spherical albedo for one band.

    Fields are borrowed Float32 or Float64 CUDA arrays of rank two, each axis matching
    the TOA grid or length one. Their gas absorption and Earth–Sun normalization
    must match the input TOA reflectance. Provenance identifies the external
    coefficient provider, atmospheric state and geometry. B10 is cirrus-only.
    """

    band: str
    path_reflectance: Any
    transmission: Any
    spherical_albedo: Any
    provenance: str

    def __post_init__(self) -> None:
        if self.band not in _SURFACE_BANDS:
            raise ValueError("Expected a Sentinel-2 surface band; B10 is cirrus-only")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("Atmospheric coefficient provenance is required")


def toa_to_surface(
    toa: Any, coefficients: AtmosphericCoefficients, *, out: Any, stream: Any = None
) -> Any:
    """Write physical surface reflectance into caller-owned Float32 CUDA storage.

    Invert ``toa = p + t * surface / (1 - s * surface)``. All arrays have rank
    two and positive strides. Coefficients broadcast by singleton axes; output
    matches TOA and must not overlap an input. Invalid values, p < 0, t <= 0,
    s outside [0, 1), and nonfinite/nonpositive denominators produce NaN.
    Finite negative and >1 estimates remain unclipped. Encode numeric nodata
    and masked pixels as NaN before calling; CUDA Array Interface masks fail.

    Requires a selected CUDA stream and arrays advertising either
    that producer stream or readiness (None). Waits for that stream before
    returning ``out``; no pixel transfers or device allocations occur. No
    atmosphere retrieval, terrain, adjacency or BRDF correction is performed.
    """
    require_extension()
    if not isinstance(coefficients, AtmosphericCoefficients):
        raise TypeError("coefficients must be AtmosphericCoefficients")
    stream_pointer, stream = _cuda_stream(stream, "surface reflectance")
    arrays = (
        toa,
        coefficients.path_reflectance,
        coefficients.transmission,
        coefficients.spherical_albedo,
        out,
    )
    import numpy as np

    interfaces = []
    for array in arrays[:4]:
        try:
            interfaces.append(array.__cuda_array_interface__)
        except AttributeError as exc:
            raise TypeError(
                "device raster must expose __cuda_array_interface__"
            ) from exc
    if any(
        np.dtype(interface["typestr"]) == np.dtype("float64")
        for interface in interfaces
    ):
        from ._surface_lut import _native_inversion

        return _native_inversion(arrays[:4], out, stream_pointer)
    descriptors = [
        _descriptor(array, writable=index == 4, stream=stream_pointer)
        for index, array in enumerate(arrays)
    ]
    library = _core._lib()
    library.cugeo_raster_toa_to_surface_cuda.argtypes = [
        ct.POINTER(_core._Raster)
    ] * 5 + [ct.c_size_t, ct.POINTER(_core._Error)]
    library.cugeo_raster_toa_to_surface_cuda.restype = ct.c_uint32
    error = _core._Error()
    error.abi_size = ct.sizeof(error)
    _core._check(
        library.cugeo_raster_toa_to_surface_cuda(
            *(ct.byref(d) for d in descriptors), stream_pointer, ct.byref(error)
        ),
        error,
    )
    return out


def _library():
    library = _core._lib()
    raster = ct.POINTER(_core._Raster)
    error = ct.POINTER(_core._Error)
    library.cugeo_raster_sen2cor_lut_decode.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(ct.c_float),
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_sen2cor_lut_decode.restype = ct.c_uint32
    library.cugeo_raster_sen2cor_lut_upload.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_uint32,
        ct.c_uint32,
        raster,
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_sen2cor_lut_upload.restype = ct.c_uint32
    library.cugeo_raster_sen2cor_lut_sample_cuda.argtypes = [
        raster,
        raster,
        raster,
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_sen2cor_lut_sample_cuda.restype = ct.c_uint32
    library.cugeo_raster_radiative_terms_normalize_cuda.argtypes = [
        raster,
        raster,
        ct.c_double,
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_radiative_terms_normalize_cuda.restype = ct.c_uint32
    library.cugeo_raster_encode_l2a_cuda.argtypes = [
        raster,
        raster,
        ct.c_double,
        ct.c_double,
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_encode_l2a_cuda.restype = ct.c_uint32
    library.cugeo_raster_ddv_workspace_bytes.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        ct.c_double,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_ddv_workspace_bytes.restype = ct.c_uint32
    library.cugeo_raster_ddv_retrieve_cuda.argtypes = [
        raster,
        raster,
        raster,
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_uint64),
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_ddv_retrieve_cuda.restype = ct.c_uint32
    library.cugeo_raster_l1b_to_reflectance_cuda.argtypes = [
        raster,
        raster,
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_l1b_to_reflectance_cuda.restype = ct.c_uint32
    library.cugeo_raster_quality_validity_cuda.argtypes = [
        raster,
        raster,
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_quality_validity_cuda.restype = ct.c_uint32
    library.cugeo_raster_terrain_illumination_cuda.argtypes = [
        raster,
        raster,
        ct.POINTER(ct.c_double),
        ct.c_uint32,
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_terrain_illumination_cuda.restype = ct.c_uint32
    library.cugeo_raster_surface_correction_workspace_bytes.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        error,
    ]
    library.cugeo_raster_surface_correction_workspace_bytes.restype = ct.c_uint32
    library.cugeo_raster_surface_correction_cuda.argtypes = [
        raster,
        raster,
        ct.POINTER(ct.c_double),
        ct.c_uint32,
        ct.c_uint32,
        ct.c_size_t,
        error,
    ]
    library.cugeo_raster_surface_correction_cuda.restype = ct.c_uint32
    return library


def _invoke(function, *arguments):
    error = _core._Error()
    error.abi_size = ct.sizeof(error)
    _core._check(function(*arguments, ct.byref(error)), error)


def _descriptor(array, *, writable, stream, dtype=3):
    descriptor, interface = _cuda_interface(array, writable=writable)
    if len(interface["shape"]) != 2:
        raise ValueError("Surface reflectance arrays must have rank two")
    if descriptor.dtype != dtype:
        raise _core.UnsupportedError("capability-gap: surface-reflectance array dtype")
    _require_cuda_array_ready(interface, stream, "surface-reflectance array")
    return descriptor


def _descriptors(arrays, count, *, writable, stream):
    arrays = tuple(arrays)
    if len(arrays) != count:
        raise ValueError(f"Expected {count} radiometric fields")
    return (_core._Raster * count)(
        *[_descriptor(array, writable=writable, stream=stream) for array in arrays]
    )


def _source(path, band):
    from pathlib import Path

    index = _BANDS.index(band)
    path = Path(path)
    with path.open("rb") as file:
        raw = file.read(319489)
    return path, raw, index


def read_sen2cor_lut(path, *, band: str, resolution: int):
    """Decode an external XDR LUT into a host NumPy [7168,6] Float32 lattice.

    The native reader validates exact length, coordinate columns, endianness
    and finite data across every band. Values are VIS/SZA/height/view/azimuth
    ordered, with six SI radiative terms in the last axis; no download occurs.
    File reading and this small host allocation are explicit setup operations.
    """
    require_extension()
    import numpy as np

    _, raw, index = _source(path, band)
    values = np.empty((7168, 6), dtype=np.float32)
    source = (ct.c_uint8 * len(raw)).from_buffer_copy(raw)
    _invoke(
        _library().cugeo_raster_sen2cor_lut_decode,
        source,
        len(raw),
        index,
        resolution,
        values.ctypes.data_as(ct.POINTER(ct.c_float)),
        values.size,
    )
    return values


@dataclass(frozen=True)
class RadiativeTerms:
    """Six caller-owned Float32 CUDA fields in SI at Earth–Sun distance 1 AU.

    Radiance is W m^-2 sr^-1 um^-1 and flux W m^-2 um^-1. Diffuse/beam flux
    includes upward total transmission. Direct/diffuse transmittance and
    spherical albedo are dimensionless. All fields share a rank-two grid.
    """

    band: str
    path_radiance: Any
    diffuse_flux: Any
    beam_flux: Any
    direct_transmittance: Any
    diffuse_transmittance: Any
    spherical_albedo: Any
    provenance: str

    def coefficients(
        self, solar_irradiance: float, solar_zenith_deg: Any, *, out, stream=None
    ):
        """Write path/transmission/albedo into three disjoint Float32 arrays.

        Irradiance is finite positive W m^-2 um^-1 at 1 AU. Solar zenith is
        degrees, broadcastable to the output grid. Its invalid values outside
        [0,70] yield NaN path/transmission. No additional Earth–Sun factor is
        applied. Waits for the selected stream; allocates/transfers no pixels.
        """
        require_extension()
        out = tuple(out)
        if len(out) != 3:
            raise ValueError("Expected three coefficient outputs")
        result = AtmosphericCoefficients(self.band, *out, self.provenance)
        pointer, stream = _cuda_stream(stream, "radiative normalization")
        arrays = (
            self.path_radiance,
            self.diffuse_flux,
            self.beam_flux,
            self.spherical_albedo,
            solar_zenith_deg,
        )
        inputs = _descriptors(arrays, 5, writable=False, stream=pointer)
        outputs = _descriptors(out, 3, writable=True, stream=pointer)
        _invoke(
            _library().cugeo_raster_radiative_terms_normalize_cuda,
            inputs,
            outputs,
            solar_irradiance,
            pointer,
        )
        return result


class Sen2CorLUT:
    """One external band table uploaded into caller-owned CUDA storage.

    ``out`` must be packed Float32 with ``table_shape``. Construction parses
    bytes on the host and copies 172032 bytes to CUDA, waiting for ``stream``.
    Capture on that stream raises ``CugeoRasterError`` with code 6 before copying.
    Other streams may be captured concurrently; the calling thread's capture
    interaction mode is restored before return. A failed mode exchange aborts
    if the original or restored mode is unestablished, including before copying.
    Uncertain stream completion after a copy attempt aborts the process.
    It allocates no device memory. Keep that array unmodified while using the
    LUT. Spacecraft, profile, ozone, water vapour and aerosol selection remain
    caller inputs; filenames do not select algorithms or validate spacecraft.
    """

    table_shape = (7168, 6)

    def __init__(
        self, path, *, band: str, resolution: int, spacecraft: str, out, stream=None
    ):
        require_extension()
        if spacecraft not in ("S2A", "S2B", "S2C"):
            raise ValueError("spacecraft must be S2A, S2B or S2C")
        path, raw, _ = _source(path, band)
        self._initialize_bytes(
            raw,
            band=band,
            resolution=resolution,
            spacecraft=spacecraft,
            source_name=path.name,
            source_sha256=None,
            out=out,
            stream=stream,
        )

    @staticmethod
    def _provenance(source_name, source_sha256, spacecraft, resolution):
        return f"ESA-IODD-2.10:{spacecraft}:{resolution}m:{source_name}:sha256={source_sha256}"

    def _initialize_bytes(
        self,
        raw,
        *,
        band,
        resolution,
        spacecraft,
        source_name,
        source_sha256,
        out,
        stream,
    ):
        """Upload immutable bytes with the registration's verified digest.

        The registering caller retains the exact bytes used to compute the
        supplied digest. None computes it after successful native preparation.
        Native validation, storage and blocking completion match construction.
        """
        import hashlib

        if not isinstance(raw, bytes):
            raise TypeError("LUT source must be immutable bytes")
        if spacecraft not in ("S2A", "S2B", "S2C"):
            raise ValueError("spacecraft must be S2A, S2B or S2C")
        index = _BANDS.index(band)
        pointer, stream = _cuda_stream(stream, "LUT upload")
        destination = _descriptor(out, writable=True, stream=pointer)
        source = (ct.c_uint8 * len(raw)).from_buffer_copy(raw)
        _invoke(
            _library().cugeo_raster_sen2cor_lut_upload,
            source,
            len(raw),
            index,
            resolution,
            ct.byref(destination),
            pointer,
        )
        self.band = band
        self.resolution = resolution
        self.spacecraft = spacecraft
        digest = (
            hashlib.sha256(raw).hexdigest() if source_sha256 is None else source_sha256
        )
        self.provenance = self._provenance(source_name, digest, spacecraft, resolution)
        self.table = out

    def sample(
        self,
        *,
        visibility_km,
        solar_zenith_deg,
        elevation_km,
        view_zenith_deg,
        relative_azimuth_deg,
        out,
        stream=None,
    ):
        """Write six radiative fields using GPU multilinear interpolation.

        Coordinates broadcast to the six outputs' common grid. Domains are
        VIS [5,120] km, solar zenith [0,70] degrees, elevation >=0 km above sea
        level, view zenith [0,10] degrees, relative azimuth [0,180] degrees
        (180 is backscatter). Heights above 3.5 km use 3.5. Invalid coordinates
        produce six NaNs. Outputs must be disjoint from all inputs/table and
        each other. Waits for the caller stream; no allocation or pixel copy.
        """
        require_extension()
        out = tuple(out)
        if len(out) != 6:
            raise ValueError("Expected six radiative output fields")
        pointer, stream = _cuda_stream(stream, "LUT sampling")
        table = _descriptor(self.table, writable=False, stream=pointer)
        coordinates = (
            visibility_km,
            solar_zenith_deg,
            elevation_km,
            view_zenith_deg,
            relative_azimuth_deg,
        )
        inputs = _descriptors(coordinates, 5, writable=False, stream=pointer)
        outputs = _descriptors(out, 6, writable=True, stream=pointer)
        _invoke(
            _library().cugeo_raster_sen2cor_lut_sample_cuda,
            ct.byref(table),
            inputs,
            outputs,
            pointer,
        )
        return RadiativeTerms(self.band, *out, self.provenance)


def encode_l2a(
    surface, *, out, stream=None, quantification: float = 10000, offset: float = -1000
):
    """Encode Float32 reflectance into caller-owned UInt16 CUDA counts.

    Round ties to even after ``surface*quantification-offset``; clamp finite
    values to [1,65535] and encode nonfinite input as nodata zero. Quantification
    is finite positive and offset finite. Grids match and cannot overlap.
    Waits only for the caller's selected stream. No device allocation/transfer
    occurs. Quantize after resampling; no SAFE product is created.
    """
    require_extension()
    pointer, stream = _cuda_stream(stream, "L2A encoding")
    source = _descriptor(surface, writable=False, stream=pointer)
    destination = _descriptor(out, writable=True, stream=pointer, dtype=2)
    _invoke(
        _library().cugeo_raster_encode_l2a_cuda,
        ct.byref(source),
        ct.byref(destination),
        quantification,
        offset,
        pointer,
    )
    return out


@dataclass(frozen=True)
class VisibilityResult:
    """Caller-owned VIS km and UInt8 support with applied-state diagnostics."""

    field: Any
    support: Any
    provenance: dict


def _positive_grid_shape(shape):
    try:
        height, width = shape
    except (TypeError, ValueError) as error:
        raise ValueError("Expected (height, width) dimensions") from error
    if any(
        isinstance(n, bool)
        or not isinstance(n, Integral)
        or not 0 < int(n) <= sys.maxsize
        for n in (height, width)
    ):
        raise ValueError("Expected positive addressable integer dimensions")
    return int(height), int(width)


def visibility_workspace_bytes(shape, pixel_size_m: float) -> int:
    """Exact packed UInt8 scratch bytes for positive integer (height, width)."""
    require_extension()
    height, width = _positive_grid_shape(shape)
    size = ct.c_size_t()
    _invoke(
        _library().cugeo_raster_ddv_workspace_bytes,
        width,
        height,
        pixel_size_m,
        ct.byref(size),
    )
    return size.value


def retrieve_visibility(
    red_toa,
    nir_toa,
    swir_toa,
    *,
    red_lut: Sen2CorLUT,
    swir_lut: Sen2CorLUT,
    solar_zenith_deg,
    elevation_km,
    view_zenith_deg,
    relative_azimuth_deg,
    red_irradiance: float,
    swir_irradiance: float,
    initial_km: float,
    pixel_size_m: float,
    out,
    support,
    workspace,
    stream=None,
) -> VisibilityResult:
    """Retrieve bounded DDV VIS with an explicit initial/fallback atmosphere.

    Images are co-registered B04/B8A/B12 Float32 TOA. Four Float32 geometry
    arrays use the LUT coordinate units and broadcast to their grid. Use
    matching-spacecraft B04/B12 20/60 m tables from one atmospheric profile.
    Irradiances are W m^-2 um^-1 at 1 AU. Initial/fallback VIS is [5,120] km.
    Output VIS is Float32 and support UInt8 (0 invalid,1 bounded DDV,2 mean,
    3 fallback). Scratch is 8-byte-aligned packed UInt8 [1,N], with N given
    by visibility_workspace_bytes. All writable ranges must be disjoint.

    Eleven bisections are followed by separable reflect-boundary Gaussian
    smoothing (sigma=1000/pixel_size/6, truncate=3). At least 1% bounded support
    is required. No CAMS fallback or automatic aerosol/WV/ozone selection.
    Uploads Gaussian weights and downloads 192 diagnostic bytes, retaining
    all imagery on device. Waits for caller stream; allocates no device memory.
    """
    require_extension()
    if (
        red_lut.band != "B04"
        or swir_lut.band != "B12"
        or red_lut.resolution not in (20, 60)
        or swir_lut.resolution not in (20, 60)
        or red_lut.spacecraft != swir_lut.spacecraft
    ):
        raise ValueError("DDV requires B04 and B12 LUTs")
    out_arrays = (out, support, workspace)
    pointer, stream = _cuda_stream(stream, "DDV retrieval")
    tables = _descriptors(
        (red_lut.table, swir_lut.table), 2, writable=False, stream=pointer
    )
    source = _descriptors(
        (
            red_toa,
            nir_toa,
            swir_toa,
            solar_zenith_deg,
            elevation_km,
            view_zenith_deg,
            relative_azimuth_deg,
        ),
        7,
        writable=False,
        stream=pointer,
    )
    descriptors = (_core._Raster * 3)(
        *[
            _descriptor(a, writable=True, stream=pointer, dtype=3 if i == 0 else 1)
            for i, a in enumerate(out_arrays)
        ]
    )
    parameters = (ct.c_double * 4)(
        red_irradiance, swir_irradiance, initial_km, pixel_size_m
    )
    counts = (ct.c_uint64 * 4)()
    stats = (ct.c_double * 5)()
    _invoke(
        _library().cugeo_raster_ddv_retrieve_cuda,
        tables,
        source,
        descriptors,
        parameters,
        counts,
        stats,
        pointer,
    )
    valid, ddv, bounded, used_ddv = counts
    used = bool(used_ddv)
    return VisibilityResult(
        out,
        support,
        {
            "method": "ddv" if used else "default_fallback",
            "used_ddv": used,
            "initial_visibility_km": initial_km,
            "fallback_visibility_km": initial_km,
            "fallback_reason": None
            if used
            else ("no_valid_pixels" if valid == 0 else "insufficient_bounded_ddv"),
            "ddv_pixels": ddv,
            "bounded_solutions": bounded,
            "valid_pixels": valid,
            "bounded_fraction": bounded / valid if valid else 0.0,
            "upper_threshold": stats[0],
            "mean_retrieved_vis_km": stats[1] if bounded else None,
            "applied": {
                "count": valid,
                "min": stats[3] if valid else None,
                "mean": stats[2] if valid else None,
                "max": stats[4] if valid else None,
            },
            "smoothing_sigma_m": 1000 / 6,
            "smoothing_truncate": 3,
            "retrieval_lut": red_lut.provenance,
            "reference_inputs": "none",
            "geometry_policy": "caller-supplied correction-grid angles",
            "device_to_host_diagnostic_bytes": 192,
        },
    )


@dataclass(frozen=True)
class BandCalibration:
    """Explicit L1B physical gain, DN offset, spectral irradiance and special codes.

    Irradiance uses W m^-2 um^-1; provenance identifies metadata and irradiance
    convention. Illumination U*cos(solar zenith) is supplied separately on the
    source grid. This record supplies no atmospheric or geometric defaults.
    """

    band: str
    physical_gain: float
    l1b_offset: float
    solar_irradiance: float
    nodata: int
    saturated: int
    provenance: str

    def __post_init__(self):
        if self.band not in _SURFACE_BANDS and self.band != "B10":
            raise ValueError("Expected a Sentinel-2 spectral band")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("Calibration provenance is required")


def l1b_to_reflectance(
    pixels, calibration: BandCalibration, illumination, *, validity, out, stream=None
):
    """Calibrate UInt16 L1B counts into caller-owned Float32 physical TOA.

    Illumination is Float32 U*cos(solar zenith). UInt8 validity explicitly
    applies the caller's quality-mask policy; zero invalidates. Both broadcast
    to the DN grid. Special codes and invalid illumination produce NaN.
    Negative and >1 values remain unclipped. Waits for the selected stream;
    no allocation or pixel copy. Apply calibration before resampling.
    """
    require_extension()
    if not isinstance(calibration, BandCalibration):
        raise TypeError("calibration must be BandCalibration")
    pointer, stream = _cuda_stream(stream, "L1B calibration")
    source = (_core._Raster * 3)(
        *[
            _descriptor(a, writable=False, stream=pointer, dtype=dtype)
            for a, dtype in ((pixels, 2), (illumination, 3), (validity, 1))
        ]
    )
    destination = _descriptor(out, writable=True, stream=pointer)
    parameters = (ct.c_double * 5)(
        calibration.physical_gain,
        calibration.l1b_offset,
        calibration.solar_irradiance,
        calibration.nodata,
        calibration.saturated,
    )
    _invoke(
        _library().cugeo_raster_l1b_to_reflectance_cuda,
        source,
        ct.byref(destination),
        parameters,
        pointer,
    )
    return out


def quality_validity(planes, *, out, stream=None):
    """Write UInt8 validity from nine matching UInt8 quality planes on CUDA.

    Components 1..8 must be clear; component 9's cloud flag is retained. Inputs
    may be strided views of a BIP allocation. Output is disjoint. No pixel
    transfer/allocation; waits for the caller's selected stream.
    """
    require_extension()
    planes = tuple(planes)
    if len(planes) != 9:
        raise ValueError("Expected all nine quality planes")
    pointer, stream = _cuda_stream(stream, "quality validity")
    source = (_core._Raster * 9)(
        *[_descriptor(p, writable=False, stream=pointer, dtype=1) for p in planes]
    )
    destination = _descriptor(out, writable=True, stream=pointer, dtype=1)
    _invoke(
        _library().cugeo_raster_quality_validity_cuda,
        source,
        ct.byref(destination),
        pointer,
    )
    return out


def terrain_illumination(
    elevation_m,
    solar_zenith_deg,
    solar_grid_azimuth_deg,
    *,
    pixel_spacing_m,
    out,
    gradient="central",
    stream=None,
):
    """Write Float32 terrain illumination cosine and sky factor on CUDA.

    Elevation metres matches outputs; angles are degrees and broadcast. Grid
    azimuth is supplied after any CRS convergence correction. Positive spacing
    is (column,row) metres. Central differences use one-sided edges and need
    both extents >=2. Horn gradients use nearest edges and support singletons.
    Nonfinite contributors/angles produce NaN. Two disjoint caller-owned
    outputs, positive strides, no allocation/copy; waits for the selected stream.
    """
    require_extension()
    choices = {"central": 0, "horn": 1}
    if gradient not in choices:
        raise ValueError("Expected central or horn terrain gradient")
    spacing = tuple(pixel_spacing_m)
    if len(spacing) != 2:
        raise ValueError("Expected column and row spacing in metres")
    pointer, stream = _cuda_stream(stream, "terrain illumination")
    source = _descriptors(
        (elevation_m, solar_zenith_deg, solar_grid_azimuth_deg),
        3,
        writable=False,
        stream=pointer,
    )
    out = tuple(out)
    destination = _descriptors(out, 2, writable=True, stream=pointer)
    _invoke(
        _library().cugeo_raster_terrain_illumination_cuda,
        source,
        destination,
        (ct.c_double * 2)(*spacing),
        choices[gradient],
        pointer,
    )
    return out


def correction_workspace_bytes(shape):
    """Exact caller-owned correction scratch bytes; host-only, no allocation.

    Shape is positive integer (height,width). CUDA scratch is packed UInt8 [1,bytes]
    aligned to eight bytes and disjoint from every input/output.
    """
    require_extension()
    height, width = _positive_grid_shape(shape)
    output = ct.c_size_t()
    _invoke(
        _library().cugeo_raster_surface_correction_workspace_bytes,
        width,
        height,
        ct.byref(output),
    )
    return output.value


def correct_surface(
    toa,
    terms: RadiativeTerms,
    solar_zenith_deg,
    cosine,
    sky_factor,
    *,
    solar_irradiance,
    pixel_size_m,
    correction,
    workspace,
    out,
    stream=None,
):
    """Apply the terrain/adjacency correction to one Float32 TOA band.

    Three terrain iterations use finite normalized 500 m box means with
    constant boundaries. Adjacency uses a 2000 m mean. Widths round ties to
    even with minimum one pixel; processing a crop truncates support.
    ``correction`` is terrain, adjacency, sequential (adjacency then spherical
    albedo), or weak-brdf (unclassified diagnostic, exponent 1/3 for B8A and
    .75 otherwise, clipped [.22,1]). Terms are SI at 1 AU; irradiance is
    positive W m^-2 um^-1. Solar zenith is degrees, pixel size positive metres.
    Geometry and terms broadcast; TOA matches output. Nonfinite results are
    NaN; finite negatives remain. Positive strides and disjoint output/scratch
    are required. No device allocation or pixel copy; waits for the selected stream.
    """
    require_extension()
    if not isinstance(terms, RadiativeTerms):
        raise TypeError("terms must be RadiativeTerms")
    modes = {"terrain": 0, "adjacency": 1, "sequential": 2, "weak-brdf": 3}
    if correction not in modes:
        raise ValueError("Unknown surface-correction ordering")
    pointer, stream = _cuda_stream(stream, "surface correction")
    source = _descriptors(
        (
            toa,
            terms.path_radiance,
            terms.diffuse_flux,
            terms.beam_flux,
            terms.direct_transmittance,
            terms.diffuse_transmittance,
            terms.spherical_albedo,
            solar_zenith_deg,
            cosine,
            sky_factor,
        ),
        10,
        writable=False,
        stream=pointer,
    )
    destination = (_core._Raster * 2)(
        _descriptor(out, writable=True, stream=pointer),
        _descriptor(workspace, writable=True, stream=pointer, dtype=1),
    )
    _invoke(
        _library().cugeo_raster_surface_correction_cuda,
        source,
        destination,
        (ct.c_double * 2)(solar_irradiance, pixel_size_m),
        _BANDS.index(terms.band),
        modes[correction],
        pointer,
    )
    return out


from ._surface_geometry import (
    compose_surface_geometry,
    SurfaceFieldSampler,
    SurfaceGeometryFields,
    SurfaceGeometryPlan,
    SurfaceGeometryPrepared,
    source_illumination,
    source_illumination_workspace_bytes,
)


def terrain_coefficients(
    toa,
    terms,
    solar_zenith_deg,
    cosine,
    sky_factor,
    *,
    solar_irradiance,
    pixel_size_m,
    workspace,
    out,
    stream=None,
):
    """Prepare terrain-adjusted coefficient maps on provisional common-grid TOA.

    Three terrain iterations use the same 500 m finite means as terrain-only
    correction. No adjacency or BRDF is folded into the coefficients. All three
    Float32 outputs match TOA; scratch uses correction_workspace_bytes().
    No allocation or pixel copy; waits only on the selected stream.
    """
    require_extension()
    if not isinstance(terms, RadiativeTerms):
        raise TypeError("terms must be RadiativeTerms")
    pointer, stream = _cuda_stream(stream, "terrain coefficients")
    source = _descriptors(
        (
            toa,
            terms.path_radiance,
            terms.diffuse_flux,
            terms.beam_flux,
            terms.direct_transmittance,
            terms.diffuse_transmittance,
            terms.spherical_albedo,
            solar_zenith_deg,
            cosine,
            sky_factor,
        ),
        10,
        writable=False,
        stream=pointer,
    )
    destinations = tuple(out)
    if len(destinations) != 3:
        raise ValueError("Expected three coefficient output fields")
    destination = (_core._Raster * 4)(
        *(_descriptor(v, writable=True, stream=pointer) for v in destinations),
        _descriptor(workspace, writable=True, stream=pointer, dtype=1),
    )
    lib = _library()
    lib.cugeo_raster_terrain_coefficients_cuda.argtypes = [
        ct.POINTER(_core._Raster),
        ct.POINTER(_core._Raster),
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(_core._Error),
    ]
    lib.cugeo_raster_terrain_coefficients_cuda.restype = ct.c_uint32
    _invoke(
        lib.cugeo_raster_terrain_coefficients_cuda,
        source,
        destination,
        (ct.c_double * 2)(solar_irradiance, pixel_size_m),
        pointer,
    )
    return AtmosphericCoefficients(
        terms.band, *destinations, terms.provenance + ":terrain"
    )


from ._surface_lut import AtmosphericLUT
