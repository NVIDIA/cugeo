# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host terrain and orthorectification lifecycles."""

from __future__ import annotations

from .._affine import Affine, to_native
from .._crs import CRS, encode

import ctypes as ct
import operator
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple, Sequence

from .._ffi.arrays import (
    _normalize_shape,
    _packed_host_array,
    _raster,
    _shape,
    _typed_pointer,
    _validity_bits,
)
from .._resampling import Resampling, admit, imagery_id
from .._ffi.errors import CugeoRasterError, UnsupportedError
from .._ffi.facade import capabilities, check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import (
    _DTYPES,
    _OrthorectIoV1,
    _OrthorectOptionsV1,
    _TERRAIN_DTYPES,
    _TerrainIoV1,
    _TerrainOptionsV1,
    _VERTICAL_REFERENCE,
)
from .._core import (
    RpcModel,
    _error,
    _geometry_result,
    _geometry_result_dict,
    _json_call,
    _orthorect_result,
    _orthorect_result_dict,
    _orthorect_tile,
)

if TYPE_CHECKING:
    from .ortho_cuda import CudaOrthorectify
    from .ortho_file import OrthorectifyFilePlan


_TERRAIN_LIFECYCLE = HandleLifecycle("_plan")
_HOST_GEOMETRY_LIFECYCLE = HandleLifecycle(
    "_geometry", retained=(("_terrain_owners", ()),)
)
_ORTHORECT_PLAN_LIFECYCLE = HandleLifecycle("_plan")


class OrthorectifyResult(NamedTuple):
    data: Any
    validity: Any
    status: Any
    receipt: dict[str, Any]


class Terrain:
    """Immutable qualified raster-DEM model; arrays remain caller-owned."""

    def __init__(
        self,
        *,
        shape: Sequence[int],
        transform: Affine,
        crs: Any,
        dtype: Any,
        resampling: Resampling = Resampling.bilinear,
        scale: float = 1.0,
        offset: float = 0.0,
        nodata: float | None = None,
        units: str = "metre",
        vertical_reference: str = "wgs84_ellipsoid",
    ) -> None:
        import numpy as np

        resampling = admit(resampling, "terrain")

        if len(shape) != 2:
            raise ValueError("terrain shape must be (height, width)")
        height, width = (operator.index(value) for value in shape)
        dtype = np.dtype(dtype)
        if str(dtype) not in _TERRAIN_DTYPES or not dtype.isnative:
            raise UnsupportedError(
                "terrain dtype must be native int16, int32, float32, or float64"
            )
        if units != "metre":
            raise UnsupportedError("W1 terrain units must be 'metre'")
        if vertical_reference not in _VERTICAL_REFERENCE:
            raise UnsupportedError(
                "terrain vertical_reference must be 'wgs84_ellipsoid' or 'orthometric'"
            )
        transform_value = transform
        transform = to_native(transform, "terrain transform")
        crs = CRS.from_user_input(crs)
        definition = encode(crs)
        descriptor = _TerrainOptionsV1(
            ct.sizeof(_TerrainOptionsV1),
            0,
            width,
            height,
            (ct.c_double * 6)(*transform),
            definition,
            imagery_id(resampling),
            _TERRAIN_DTYPES[str(dtype)],
            nodata is not None,
            1,
            _VERTICAL_REFERENCE[vertical_reference],
            0,
            0,
            float(scale),
            float(offset),
            0.0 if nodata is None else float(nodata),
            (ct.c_uint64 * 4)(),
        )
        self._plan = ct.c_void_p()
        self.shape = (height, width)
        self.transform = transform_value
        self.crs = crs
        self.dtype = dtype
        self.resampling = resampling
        self.scale = float(scale)
        self.offset = float(offset)
        self.nodata = nodata
        self.vertical_reference = vertical_reference
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_terrain_plan_create_raster(
                    ct.byref(descriptor), ct.byref(self._plan), ct.byref(error)
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_terrain_plan_close_v1,
                self._plan,
                cleanup_error,
            )
            raise

    @classmethod
    def raster(
        cls, *, grid: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> "Terrain":
        """Create a raster terrain; ``grid`` may provide grid fields."""
        if grid is not None:
            if not isinstance(grid, Mapping):
                raise TypeError("grid must be a mapping")
            normalized = dict(grid)
            if "shape" not in normalized and {"height", "width"} <= normalized.keys():
                normalized["shape"] = (normalized["height"], normalized["width"])
            if "crs" not in normalized and "epsg" in normalized:
                normalized["crs"] = normalized["epsg"]
            for name in ("shape", "transform", "crs"):
                if name not in kwargs and name in normalized:
                    kwargs[name] = normalized[name]
        return cls(**kwargs)

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_terrain_plan_explain, self._plan)

    def close(self) -> None:
        _TERRAIN_LIFECYCLE.close(
            self, _lib().cugeo_raster_terrain_plan_close_v1, _error, _check
        )

    def __enter__(self) -> "Terrain":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _TERRAIN_LIFECYCLE.finalize(self, _abort)


def _terrain_host_io(
    terrain: Terrain,
    array: Any,
    *,
    origin: tuple[int, int] = (0, 0),
    validity: Any | None = None,
) -> tuple[_TerrainIoV1, tuple[Any, ...]]:
    import numpy as np

    if not isinstance(array, np.ndarray) or array.ndim != 2:
        raise TypeError("terrain raster must be a two-dimensional NumPy array")
    if array.dtype != terrain.dtype or not array.dtype.isnative:
        raise ValueError("terrain raster dtype does not match the terrain plan")
    if any(stride <= 0 for stride in array.strides):
        raise ValueError("negative and zero terrain strides are not supported")
    origin_x, origin_y = (operator.index(value) for value in origin)
    if origin_x < 0 or origin_y < 0:
        raise ValueError("terrain origin must be nonnegative")
    height, width = (int(value) for value in array.shape)
    extent = (
        (height - 1) * array.strides[0]
        + (width - 1) * array.strides[1]
        + array.dtype.itemsize
    )
    validity_bits = _validity_bits(validity, (height, width))
    descriptor = _TerrainIoV1()
    descriptor.abi_size = ct.sizeof(_TerrainIoV1)
    descriptor.data = int(array.ctypes.data)
    descriptor.extent_bytes = extent
    descriptor.origin_x = origin_x
    descriptor.origin_y = origin_y
    descriptor.width = width
    descriptor.height = height
    descriptor.row_stride_bytes = array.strides[0]
    descriptor.pixel_stride_bytes = array.strides[1]
    descriptor.dtype = _TERRAIN_DTYPES[str(array.dtype)]
    descriptor.validity = _typed_pointer(validity_bits, ct.c_uint8)
    descriptor.validity_bytes = 0 if validity_bits is None else validity_bits.nbytes
    return descriptor, (array, validity_bits)


def _host_output_shape(shape: tuple[int, int, int]) -> tuple[int, ...]:
    return shape[:2] if shape[2] == 1 else (shape[2], shape[0], shape[1])


def _orthorect_host_io(
    source: Any | None,
    destination: Any,
    status: Any,
    destination_validity: Any | None,
    *,
    source_origin: tuple[int, int] | None,
    source_validity: Any | None,
) -> tuple[_OrthorectIoV1, tuple[Any, ...]]:
    import numpy as np

    destination_raster = _raster(destination, writable=True)
    pixels = destination_raster.width * destination_raster.height
    if not isinstance(status, np.ndarray) or status.dtype != np.dtype(np.uint8):
        raise TypeError("orthorectification status must be a NumPy uint8 array")
    if (
        status.size != pixels
        or not status.flags.c_contiguous
        or not status.flags.writeable
    ):
        raise ValueError(
            "orthorectification status must be writable, contiguous, and tile-sized"
        )
    destination_bits = _packed_host_array(
        destination_validity,
        "uint8",
        (pixels + 7) // 8,
        "destination_validity",
        writable=True,
    )
    descriptor = _OrthorectIoV1()
    descriptor.abi_size = ct.sizeof(_OrthorectIoV1)
    descriptor.destination = destination_raster
    descriptor.destination_validity = _typed_pointer(destination_bits, ct.c_uint8)
    descriptor.destination_validity_bytes = (
        0 if destination_bits is None else destination_bits.nbytes
    )
    descriptor.status = _typed_pointer(status, ct.c_uint8)
    descriptor.status_bytes = status.nbytes
    source_bits = None
    if source is not None:
        if source_origin is None:
            raise ValueError("source_origin is required with a source ROI")
        descriptor.has_source = 1
        descriptor.source = _raster(source, writable=False)
        descriptor.source_origin_x = operator.index(source_origin[0])
        descriptor.source_origin_y = operator.index(source_origin[1])
        source_bits = _validity_bits(
            source_validity,
            (descriptor.source.height, descriptor.source.width),
        )
        descriptor.source_validity = _typed_pointer(source_bits, ct.c_uint8)
        descriptor.source_validity_bytes = (
            0 if source_bits is None else source_bits.nbytes
        )
    elif source_origin is not None or source_validity is not None:
        raise ValueError("source_origin and source_validity require a source ROI")
    return descriptor, (source, destination, status, destination_bits, source_bits)


class OrthorectifyGeometry:
    """Completed host geometry retaining its caller-visible scratch owner."""

    def __init__(
        self,
        handle: ct.c_void_p,
        plan: "Orthorectify",
        scratch: Any,
        terrain_owners: tuple[Any, ...],
        receipt: dict[str, Any],
    ) -> None:
        self._geometry = handle
        self._plan = plan
        self.scratch = scratch
        self._terrain_owners = terrain_owners
        self.receipt = receipt

    @property
    def source_window(self) -> tuple[int, int, int, int] | None:
        return self.receipt["source_window"]

    @property
    def tile(self) -> tuple[int, int, int, int]:
        return self.receipt["tile"]

    def sample(
        self,
        source: Any | None,
        destination: Any | None = None,
        *,
        source_origin: tuple[int, int] | None = None,
        source_validity: Any | None = None,
        destination_validity: Any | None = None,
        status: Any | None = None,
    ) -> OrthorectifyResult:
        import numpy as np

        if not self._geometry:
            raise CugeoRasterError("orthorectification geometry is closed")
        _, _, width, height = self.tile
        shape = (height, width, self._plan._destination_dimensions[2])
        if destination is None:
            destination = np.empty((shape[2], *shape[:2]) if len(self._plan.destination_shape) == 3 else shape[:2], dtype=self._plan.dtype)
        if _shape(destination) != shape or destination.dtype != self._plan.dtype:
            raise ValueError(
                "destination shape or dtype does not match the geometry tile"
            )
        if self.source_window is not None and source_origin is None:
            source_origin = self.source_window[:2]
        if status is None:
            status = np.empty((height, width), dtype=np.uint8)
        if destination_validity is None:
            destination_validity = np.zeros((width * height + 7) // 8, dtype=np.uint8)
        io, owners = _orthorect_host_io(
            source,
            destination,
            status,
            destination_validity,
            source_origin=source_origin,
            source_validity=source_validity,
        )
        result = _orthorect_result()
        error = _error()
        _check(
            _lib().cugeo_raster_orthorect_sample_host(
                self._plan._plan,
                self._geometry,
                ct.byref(io),
                ct.byref(result),
                ct.byref(error),
            ),
            error,
        )
        validity = (
            np.unpackbits(
                destination_validity,
                bitorder="little",
                count=width * height,
            )
            .reshape((height, width))
            .astype(bool)
        )
        self._sample_owners = owners
        return OrthorectifyResult(
            destination,
            validity,
            status,
            _orthorect_result_dict(result),
        )

    def close(self) -> None:
        _HOST_GEOMETRY_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_orthorect_geometry_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "OrthorectifyGeometry":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _HOST_GEOMETRY_LIFECYCLE.finalize(self, _abort)


class Orthorectify:
    """Reusable RPC00B + raster-DEM orthorectification plan."""

    def __init__(
        self,
        sensor: RpcModel,
        terrain: Terrain,
        *,
        source_shape: Sequence[int],
        destination_shape: Sequence[int],
        dtype: Any,
        destination_transform: Affine,
        destination_crs: Any,
        resampling: Resampling = Resampling.bilinear,
        source_nodata: float | None = None,
        output_fill: float = 0.0,
        terrain_vertical_crs: Any | None = None,
        terrain_grid_directory: os.PathLike[str] | str | None = None,
        terrain_coordinate_epoch: float | None = None,
    ) -> None:
        """Plan orthorectification.

        Orthometric terrain requires a complete compound ``terrain_vertical_crs``
        (for example "EPSG:6318+5703", NAD83(2011) plus NAVD88 height), a PROJ grid directory, and usually a decimal-year
        ``terrain_coordinate_epoch``. Heights are then converted together with
        their terrain X/Y to WGS84(G2139) through cugeo-proj before RPC evaluation.
        """
        import numpy as np

        resampling = admit(resampling, "orthorectification")

        if not capabilities().get("orthorect_host", False):
            raise UnsupportedError(
                "this cugeo-raster native library was built without orthorectification"
            )
        if not isinstance(sensor, RpcModel) or not sensor._model:
            raise TypeError("sensor must be an open RpcModel")
        if not isinstance(terrain, Terrain) or not terrain._plan:
            raise TypeError("terrain must be an open Terrain")
        source_shape = tuple(source_shape)
        destination_shape = tuple(destination_shape)
        if len(destination_shape) == 2 and len(source_shape) == 3:
            destination_shape = (source_shape[0], *destination_shape)
        self.source_shape = source_shape
        self.destination_shape = destination_shape
        source_height, source_width, source_bands = _normalize_shape(source_shape)
        destination_height, destination_width, destination_bands = _normalize_shape(
            destination_shape
        )
        if source_bands != destination_bands:
            raise ValueError("source and destination band counts differ")
        dtype = np.dtype(dtype)
        if str(dtype) not in _DTYPES or not dtype.isnative:
            raise UnsupportedError(
                "imagery dtype must be native uint8, uint16, or float32"
            )
        transform = to_native(destination_transform, "destination transform")
        destination_crs = CRS.from_user_input(destination_crs)
        destination_definition = encode(destination_crs)
        terrain_definition = None if terrain_vertical_crs is None else encode(CRS.from_user_input(terrain_vertical_crs))
        descriptor = _OrthorectOptionsV1(
            ct.sizeof(_OrthorectOptionsV1),
            0,
            source_width,
            source_height,
            source_bands,
            _DTYPES[str(dtype)],
            imagery_id(resampling),
            destination_width,
            destination_height,
            (ct.c_double * 6)(*transform),
            destination_definition,
            source_nodata is not None,
            0.0 if source_nodata is None else float(source_nodata),
            float(output_fill),
            None if terrain_grid_directory is None else os.fsencode(terrain_grid_directory),
            0.0 if terrain_coordinate_epoch is None else float(terrain_coordinate_epoch),
            terrain_definition,
            terrain_coordinate_epoch is not None,
            (ct.c_uint64 * 1)(),
        )
        self._plan = ct.c_void_p()
        self.sensor = sensor
        self.terrain = terrain
        self._source_dimensions = (source_height, source_width, source_bands)
        self._destination_dimensions = (
            destination_height,
            destination_width,
            destination_bands,
        )
        self.dtype = dtype
        self.destination_transform = destination_transform
        self.destination_crs = destination_crs
        self.resampling = resampling
        self.source_nodata = source_nodata
        self.output_fill = float(output_fill)
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_orthorect_plan_create(
                    sensor._model,
                    terrain._plan,
                    ct.byref(descriptor),
                    ct.byref(self._plan),
                    ct.byref(error),
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_plan_close_v1,
                self._plan,
                cleanup_error,
            )
            raise

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_orthorect_plan_explain, self._plan)

    def scratch_layout(self, tile: Sequence[int] | None = None) -> dict[str, int]:
        if tile is None:
            tile = (0, 0, self._destination_dimensions[1], self._destination_dimensions[0])
        descriptor = _orthorect_tile(tile)
        byte_count = ct.c_size_t()
        alignment = ct.c_size_t()
        error = _error()
        _check(
            _lib().cugeo_raster_orthorect_plan_scratch_bytes(
                self._plan,
                ct.byref(descriptor),
                ct.byref(byte_count),
                ct.byref(alignment),
                ct.byref(error),
            ),
            error,
        )
        return {"bytes": byte_count.value, "alignment": alignment.value}

    def plan_geometry(
        self,
        dem: Any,
        *,
        tile: Sequence[int] | None = None,
        terrain_origin: tuple[int, int] = (0, 0),
        terrain_validity: Any | None = None,
        scratch: Any | None = None,
    ) -> OrthorectifyGeometry:
        import numpy as np

        if tile is None:
            tile = (0, 0, self._destination_dimensions[1], self._destination_dimensions[0])
        tile_descriptor = _orthorect_tile(tile)
        layout = self.scratch_layout(tile)
        if scratch is None:
            allocation = np.empty(
                layout["bytes"] + layout["alignment"] - 1, dtype=np.uint8
            )
            offset = (-int(allocation.ctypes.data)) % layout["alignment"]
            scratch = allocation[offset : offset + layout["bytes"]]
            scratch_owner = allocation
        else:
            if (
                not isinstance(scratch, np.ndarray)
                or scratch.dtype != np.dtype(np.uint8)
                or scratch.ndim != 1
                or not scratch.flags.c_contiguous
                or not scratch.flags.writeable
                or scratch.nbytes < layout["bytes"]
            ):
                raise ValueError(
                    "scratch must be a writable contiguous NumPy uint8 array"
                )
            if int(scratch.ctypes.data) % layout["alignment"]:
                raise ValueError(f"scratch must be {layout['alignment']}-byte aligned")
            scratch_owner = scratch
        terrain_io, terrain_owners = _terrain_host_io(
            self.terrain,
            dem,
            origin=terrain_origin,
            validity=terrain_validity,
        )
        receipt: dict[str, Any] = {}
        geometry_owner = OrthorectifyGeometry(
            ct.c_void_p(),
            self,
            (scratch_owner, scratch),
            terrain_owners,
            receipt,
        )
        result = _geometry_result()
        error = _error()
        cleanup_error = _error()
        library = _lib()
        try:
            _check(
                library.cugeo_raster_orthorect_geometry_host(
                    self._plan,
                    ct.byref(terrain_io),
                    ct.byref(tile_descriptor),
                    int(scratch.ctypes.data),
                    scratch.nbytes,
                    ct.byref(geometry_owner._geometry),
                    ct.byref(result),
                    ct.byref(error),
                ),
                error,
            )
            receipt.update(_geometry_result_dict(result))
            return geometry_owner
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_orthorect_geometry_close_v1,
                geometry_owner._geometry,
                cleanup_error,
            )
            raise

    geometry = plan_geometry

    def warp(
        self,
        source: Any,
        dem: Any,
        *,
        source_validity: Any | None = None,
        terrain_validity: Any | None = None,
        return_status: bool = False,
        return_provenance: bool = False,
    ) -> Any:
        import numpy as np

        if not isinstance(source, np.ndarray):
            raise TypeError("source must be a NumPy array")
        if _shape(source) != self._source_dimensions or source.dtype != self.dtype:
            raise ValueError("source shape or dtype does not match the plan")
        destination = np.empty(
            self.destination_shape, dtype=self.dtype
        )
        status = np.empty(self._destination_dimensions[:2], dtype=np.uint8)
        validity_bits = np.zeros((status.size + 7) // 8, dtype=np.uint8)
        terrain_io, terrain_owners = _terrain_host_io(
            self.terrain,
            dem,
            validity=terrain_validity,
        )
        io, owners = _orthorect_host_io(
            source,
            destination,
            status,
            validity_bits,
            source_origin=(0, 0),
            source_validity=source_validity,
        )
        result = _orthorect_result()
        error = _error()
        _check(
            _lib().cugeo_raster_orthorect_host(
                self._plan,
                ct.byref(terrain_io),
                ct.byref(io),
                ct.byref(result),
                ct.byref(error),
            ),
            error,
        )
        validity = (
            np.unpackbits(validity_bits, bitorder="little", count=status.size)
            .reshape(status.shape)
            .astype(bool)
        )
        receipt = _orthorect_result_dict(result)
        self._last_host_owners = (terrain_owners, owners)
        if return_status or return_provenance:
            return OrthorectifyResult(
                destination,
                validity if return_status else None,
                status if return_status else None,
                receipt if return_provenance else {},
            )
        return destination

    def prepare_cuda(
        self,
        *,
        context: int | None = None,
        maximum_pixels: int | None = None,
    ) -> "CudaOrthorectify":
        from .ortho_cuda import CudaOrthorectify

        return CudaOrthorectify(self, context=context, maximum_pixels=maximum_pixels)

    def file_plan(
        self,
        image_path: os.PathLike[str] | str,
        dem_path: os.PathLike[str] | str,
        **options: Any,
    ) -> "OrthorectifyFilePlan":
        from .ortho_file import OrthorectifyFilePlan

        return OrthorectifyFilePlan(self, image_path, dem_path, **options)

    def close(self) -> None:
        _ORTHORECT_PLAN_LIFECYCLE.close(
            self, _lib().cugeo_raster_orthorect_plan_close_v1, _error, _check
        )

    def __enter__(self) -> "Orthorectify":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _ORTHORECT_PLAN_LIFECYCLE.finalize(self, _abort)
