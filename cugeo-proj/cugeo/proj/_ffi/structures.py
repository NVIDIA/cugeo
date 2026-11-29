# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
import enum

from ..errors import UnsupportedError


class _PreparationInfo(ct.Structure):
    _fields_ = [("abi_size", ct.c_uint32), ("admitted", ct.c_uint32),
                ("retained_bytes", ct.c_size_t), ("peak_bytes", ct.c_size_t),
                ("metadata_axis_count", ct.c_size_t),
                ("borrowed_input_bytes", ct.c_size_t), ("external_retained_bytes", ct.c_size_t)]


class RowStatus(enum.IntEnum):
    OK = 0
    NULL_INPUT = 1
    INVALID_INPUT = 2
    OUT_OF_DOMAIN = 3
    NUMERICAL_FAILURE = 4


class RowFailure(enum.IntEnum):
    """The cause of a failed row. Successful and null rows have ``NONE``."""

    NONE = 0
    INVALID_INPUT = 1
    OUTSIDE_OPERATION_DOMAIN = 2
    OUTSIDE_GRID = 3
    GRID_NODATA = 4
    NUMERICAL = 5
    OUTSIDE_IMPLEMENTATION_LIMITS = 6


class _Error(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("code", ct.c_uint32),
        ("message", ct.c_char * 512),
    ]


class _PlanOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("source_epsg", ct.c_uint32),
        ("target_epsg", ct.c_uint32),
        ("dimensions", ct.c_uint32),
        ("always_xy", ct.c_uint32),
        ("allow_ballpark", ct.c_uint32),
        ("allow_network", ct.c_uint32),
        ("reserved", ct.c_uint32),
    ]


class _CrsPlanOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("source_crs", ct.c_char_p),
        ("target_crs", ct.c_char_p),
        ("dimensions", ct.c_uint32),
        ("always_xy", ct.c_uint32),
        ("allow_ballpark", ct.c_uint32),
        ("allow_network", ct.c_uint32),
        ("allow_identity", ct.c_uint32),
    ]


class _Buffer(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("data", ct.c_void_p),
        ("extent_bytes", ct.c_size_t),
        ("offset_bytes", ct.c_size_t),
        ("stride_bytes", ct.c_size_t),
        ("count", ct.c_size_t),
    ]


class _Bitmap(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("data", ct.POINTER(ct.c_uint8)),
        ("extent_bytes", ct.c_size_t),
        ("bit_offset", ct.c_size_t),
        ("count", ct.c_size_t),
    ]


class _Status(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("data", ct.POINTER(ct.c_uint8)),
        ("extent_bytes", ct.c_size_t),
        ("offset_bytes", ct.c_size_t),
        ("stride_bytes", ct.c_size_t),
        ("count", ct.c_size_t),
    ]


class _Io(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("x", _Buffer),
        ("y", _Buffer),
        ("out_x", _Buffer),
        ("out_y", _Buffer),
        ("input_validity", ct.POINTER(_Bitmap)),
        ("output_validity", ct.POINTER(_Bitmap)),
        ("status", _Status),
        ("failure_causes", ct.POINTER(_Status)),
    ]

class _HelmertProfileOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("profile", ct.c_uint32),
        ("direction", ct.c_uint32),
        ("epoch_mode", ct.c_uint32),
        ("coordinate_epoch_year", ct.c_double),
        ("reserved", ct.c_uint32 * 4),
    ]


class _HelmertCrsOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("source_epsg", ct.c_uint32),
        ("target_epsg", ct.c_uint32),
        ("direction", ct.c_uint32),
        ("epoch_mode", ct.c_uint32),
        ("coordinate_epoch_year", ct.c_double),
        ("always_xy", ct.c_uint32),
        ("allow_ballpark", ct.c_uint32),
        ("allow_network", ct.c_uint32),
        ("reserved", ct.c_uint32),
    ]


class _HelmertPlan(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32)
        for name in (
            "argument_layout_version",
            "method_code",
            "direction",
            "convention",
            "epoch_mode",
            "dimensions",
            "coordinate_angular_unit",
            "coordinate_linear_unit",
            "translation_unit",
            "rotation_unit",
            "scale_unit",
            "epoch_unit",
        )
    ] + [
        (name, ct.c_double)
        for name in (
            "source_semi_major_metres",
            "source_eccentricity_squared",
            "target_semi_major_metres",
            "target_eccentricity_squared",
            "tx_metres",
            "ty_metres",
            "tz_metres",
            "rx_arcseconds",
            "ry_arcseconds",
            "rz_arcseconds",
            "scale_difference_ppm",
            "dtx_metres_per_year",
            "dty_metres_per_year",
            "dtz_metres_per_year",
            "drx_arcseconds_per_year",
            "dry_arcseconds_per_year",
            "drz_arcseconds_per_year",
            "dscale_ppm_per_year",
            "reference_epoch_year",
            "coordinate_epoch_year",
            "maximum_absolute_epoch_delta_years",
            "longitude_min_degrees",
            "longitude_max_degrees",
            "latitude_min_degrees",
            "latitude_max_degrees",
            "height_min_metres",
            "height_max_metres",
            "epoch_min_year",
            "epoch_max_year",
        )
    ]


class _HelmertIo(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("longitude", _Buffer),
        ("latitude", _Buffer),
        ("height", _Buffer),
        ("epoch", _Buffer),
        ("out_longitude", _Buffer),
        ("out_latitude", _Buffer),
        ("out_height", _Buffer),
        ("out_epoch", _Buffer),
        ("input_validity", _Bitmap),
        ("output_validity", _Bitmap),
        ("status", _Status),
        ("has_input_validity", ct.c_uint32),
        ("has_output_validity", ct.c_uint32),
    ]


class _FramePlanOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("profile", ct.c_uint32),
        ("direction", ct.c_uint32),
        ("dimensions", ct.c_uint32),
        ("always_xy", ct.c_uint32),
        ("allow_ballpark", ct.c_uint32),
        ("allow_network", ct.c_uint32),
        ("reserved", ct.c_uint32),
    ]


class _GeocentricPlanOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("profile", ct.c_uint32),
        ("direction", ct.c_uint32),
        ("dimensions", ct.c_uint32),
        ("always_xy", ct.c_uint32),
        ("allow_ballpark", ct.c_uint32),
        ("allow_network", ct.c_uint32),
        ("reserved", ct.c_uint32),
    ]


class _GeocentricPlan(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32)
        for name in (
            "argument_layout_version",
            "profile",
            "direction",
            "dimensions",
            "source_epsg",
            "target_epsg",
            "method_code",
            "always_xy",
        )
    ] + [
        (name, ct.c_double)
        for name in (
            "semi_major_metres",
            "eccentricity_squared",
            "height_min_metres",
            "height_max_metres",
            "ecef_component_xy_max_metres",
            "ecef_component_z_max_metres",
            "ecef_radius_min_metres",
            "ecef_radius_max_metres",
        )
    ]


class _GeocentricIo(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("x", _Buffer),
        ("y", _Buffer),
        ("z", _Buffer),
        ("out_x", _Buffer),
        ("out_y", _Buffer),
        ("out_z", _Buffer),
        ("input_validity", ct.POINTER(_Bitmap)),
        ("output_validity", ct.POINTER(_Bitmap)),
        ("status", _Status),
    ]


class _Io3d(ct.Structure):
    _fields_ = [
        *_GeocentricIo._fields_,
        ("failure_causes", ct.POINTER(_Status)),
    ]


# cugeo_proj_device_allocate_fn, cugeo_proj_device_deallocate_fn and
# cugeo_proj_device_release_fn.
_DeviceAllocate = ct.CFUNCTYPE(
    ct.c_uint32, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ct.POINTER(ct.c_void_p),
)
_DeviceDeallocate = ct.CFUNCTYPE(
    None, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t
)
_DeviceRelease = ct.CFUNCTYPE(None, ct.c_void_p)


class _DeviceResourceOptions(ct.Structure):
    _fields_ = [
        ("abi_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("owner", ct.c_void_p),
        ("allocate", _DeviceAllocate),
        ("deallocate", _DeviceDeallocate),
        ("release", _DeviceRelease),
        ("cuda_context", ct.c_size_t),
        ("stream", ct.c_size_t),
    ]
