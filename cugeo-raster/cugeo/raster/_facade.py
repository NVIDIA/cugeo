# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small synchronous conveniences over cugeo-raster's public native plans."""

from __future__ import annotations

import operator
import os
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from . import _core
from ._ffi.errors import operation_context, UnsupportedError
from ._resampling import Resampling, admit
from .io import Affine, CRS, DatasetReader, MetadataStatus


OrthorectificationPlan = _core.Orthorectify
TemporalComposite = _core.Composite


_IMAGERY_DTYPES = ("uint8", "uint16", "float32")
_TERRAIN_DTYPES = ("int16", "int32", "float32", "float64")


@dataclass(frozen=True, slots=True)
class OrthorectificationReceipt:
    route: str
    output_residency: str
    fallback: bool
    synchronized: bool
    wait_count: int
    storage_read_bytes: int | None
    decoded_bytes: int | None
    output_bytes: int
    caller_output_bytes: int
    hidden_copy_bytes: int
    host_to_device_bytes: int | None
    device_to_host_bytes: int | None
    device_to_device_bytes: int | None
    transient_host_bytes: int | None
    retained_host_bytes: int | None
    device_arena_capacity_bytes: int | None
    device_arena_high_water_bytes: int | None
    caller_device_allocation_calls: int | None
    foreign_device_capacity_bytes: int | None
    foreign_device_workspace_upper_bound_bytes: int | None
    operation_allocation_count: int | None
    total_time_ns: int
    native_details: dict[str, Any]


@dataclass(frozen=True, slots=True)
class OrthorectificationResult:
    data: Any
    validity: Any | None
    status: Any | None
    receipt: OrthorectificationReceipt | None


def _host_array_shape(
    array: Any,
    name: str,
    *,
    dtypes: tuple[str, ...] = _IMAGERY_DTYPES,
    dimensions: tuple[int, ...] = (2, 3),
    writable: bool = False,
) -> tuple[int, ...]:
    import numpy as np

    # The one-shot facade promises to borrow caller arrays directly.  An
    # isinstance check would admit ndarray subclasses whose semantics are lost
    # by the reusable plans' internal np.asarray calls.
    if type(array) is not np.ndarray:
        raise TypeError(f"{name} must be an exact NumPy ndarray")
    shape = tuple(int(value) for value in array.shape)
    if array.ndim not in dimensions or any(value <= 0 for value in shape):
        raise ValueError(f"{name} must have positive (bands, rows, columns) or (rows, columns) shape")
    if str(array.dtype) not in dtypes or not array.dtype.isnative:
        supported = ", ".join(dtypes)
        raise _core.UnsupportedError(f"{name} dtype must be native {supported}")
    if any(stride <= 0 for stride in array.strides):
        raise ValueError(f"{name} must have positive strides")
    if writable and not array.flags.writeable:
        raise ValueError(f"{name} must be writable")
    return shape


def _host_validity(
    validity: Any | None,
    name: str,
    expected_shape: tuple[int, int],
    *,
    allow_packed: bool = False,
) -> None:
    import numpy as np

    if validity is None:
        return
    if type(validity) is not np.ndarray:
        raise TypeError(f"{name} must be an exact NumPy ndarray")
    if validity.dtype == np.dtype(np.bool_):
        if validity.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
        if any(stride <= 0 for stride in validity.strides):
            raise ValueError(f"{name} must have positive strides")
        return
    pixels = expected_shape[0] * expected_shape[1]
    if allow_packed and (
        validity.dtype == np.dtype(np.uint8)
        and validity.ndim == 1
        and validity.flags.c_contiguous
        and validity.size == (pixels + 7) // 8
    ):
        return
    suffix = " or an exact packed uint8 bitmap" if allow_packed else ""
    raise TypeError(f"{name} must be a NumPy bool raster{suffix}")


def _destination_shape(
    source_shape: tuple[int, ...],
    requested: Sequence[int] | None,
    out_shape: tuple[int, ...] | None,
) -> tuple[int, ...]:
    if requested is None:
        shape = source_shape if out_shape is None else out_shape
    else:
        try:
            shape = tuple(operator.index(value) for value in requested)
        except TypeError as error:
            raise TypeError("destination_shape must be an ordered integer sequence") from error
        if len(shape) == 2 and len(source_shape) == 3:
            shape = (source_shape[0], *shape)
        if len(shape) not in (2, 3) or any(value <= 0 for value in shape):
            raise ValueError(
                "destination_shape must be positive (bands, rows, columns) or (rows, columns)"
            )
        if out_shape is not None:
            if out_shape != shape:
                raise ValueError("out shape does not match destination_shape")
    return shape



@operation_context("warp.options")
def warp_affine(
    source: Any,
    destination_to_source: Affine,
    *,
    destination_shape: Sequence[int] | None = None,
    out: Any | None = None,
    resampling: Resampling = Resampling.nearest,
    source_nodata: float | None = None,
    output_fill: float = 0,
    source_validity: Any | None = None,
    stream: int | Any | None = None,
    return_status: bool = False,
    return_receipt: bool = False,
) -> Any:
    """Sample a corner-coordinate pixel Affine into HW/CHW output.

    Omitted output allocates source-dtype NumPy for host imagery or CuPy for CUDA
    imagery. destination_shape defaults to source shape; HW sizes retain CHW
    bands. NumPy completes before return; CUDA queues on the current/explicit
    stream. Return the exact supplied output or an immutable WarpResult with
    transform=None when a result flag is selected.
    Source validity is same-residency HW bool. Native AnyBand/Fill sampling,
    positive strides and caller non-overlap obligations apply. Receipt requests
    complete; graph capture is unsupported for ordinary calls.
    """
    from ._ordinary_compute import imagery, execute
    from ._affine import require_affine

    method = admit(resampling, "ordinary affine warp")
    require_affine(destination_to_source, "destination_to_source")
    shape, dtype, device = imagery(source, "source")
    allocated_output = out is None
    if out is None:
        target_shape = _destination_shape(shape, destination_shape, None)
        if not device:
            import numpy as np

            out = np.empty(target_shape, dtype=dtype)
    else:
        target_shape, target_dtype, target_device = imagery(out, "out", writable=True)
        if target_device != device:
            raise _core.UnsupportedError(
                "missing capability: mixed host/device imagery is unsupported"
            )
        if target_dtype != dtype:
            raise UnsupportedError("out dtype conversion is unavailable", context={"origin": "binding"})
        if destination_shape is not None:
            _destination_shape(target_shape, destination_shape, target_shape)
    if not device:
        _host_validity(source_validity, "source_validity", shape[-2:])
    plan = _core.AffineWarp(
        shape,
        target_shape,
        dtype,
        destination_to_source,
        resampling=method,
        source_nodata=source_nodata,
        output_fill=output_fill,
    )
    return execute(
        plan,
        source,
        out,
        transform=None,
        device=device,
        stream=stream,
        return_status=return_status,
        return_receipt=return_receipt,
        source_validity=source_validity,
        affine=True,
        allocated_output=allocated_output,
    )


def _dataset_argument(
    value: os.PathLike[str] | str | DatasetReader,
    name: str,
    stack: ExitStack,
) -> DatasetReader:
    if isinstance(value, DatasetReader):
        if value.closed:
            raise ValueError(f"{name} dataset is closed")
        return value
    if isinstance(value, (str, os.PathLike)):
        return stack.enter_context(DatasetReader(value))
    raise TypeError(f"{name} must be a path or open DatasetReader")


def _file_receipt(
    details: dict[str, Any],
    *,
    route: str,
    residency: str,
    output_bytes: int,
    caller_output_bytes: int,
    device_capacity: int | None,
    foreign_workspace_upper_bound: int | None,
    started: int,
) -> OrthorectificationReceipt:
    windows = [
        window
        for tile in details.get("tiles", ())
        for window in (tile.get("dem_read"), tile.get("image_read"))
        if window is not None
    ]
    storage_bytes = sum(int(value["storage_read_bytes"]) for value in windows)
    decoded_bytes = sum(int(value["decoded_bytes"]) for value in windows)
    transient_host = max(
        (int(value.get("temporary_bytes", 0)) for value in windows), default=0
    )
    return OrthorectificationReceipt(
        route=route,
        output_residency=residency,
        fallback=False,
        synchronized=True,
        wait_count=int(details.get("wait_count", 0)),
        storage_read_bytes=storage_bytes,
        decoded_bytes=decoded_bytes,
        output_bytes=output_bytes,
        caller_output_bytes=caller_output_bytes,
        hidden_copy_bytes=0,
        host_to_device_bytes=int(details.get("host_to_device_bytes", 0)),
        device_to_host_bytes=int(details.get("device_to_host_bytes", 0)),
        device_to_device_bytes=int(details.get("device_to_device_bytes", 0)),
        transient_host_bytes=transient_host,
        # The native host peak includes caller output and transient payloads,
        # so it is not a retained-capacity measurement for the whole facade.
        retained_host_bytes=None,
        device_arena_capacity_bytes=device_capacity,
        # The caller-owned capacity is exact. Neither CuPy nor the native
        # executor exposes a measured allocation high-water boundary here.
        device_arena_high_water_bytes=None,
        caller_device_allocation_calls=5 if residency == "cuda-device" else 0,
        foreign_device_capacity_bytes=(0 if residency == "host" else None),
        foreign_device_workspace_upper_bound_bytes=foreign_workspace_upper_bound,
        # Native allocation_growths covers only reusable staging buffers; the
        # facade also allocates result/status objects and optional copies.
        operation_allocation_count=None,
        total_time_ns=time.perf_counter_ns() - started,
        native_details=details,
    )


def _bounded_device_payload_capacities(
    terrain_bytes: int,
    image_bytes: int,
    available_bytes: int,
    terrain_itemsize: int,
    image_itemsize: int,
) -> tuple[int, int]:
    """Split a hard device-payload budget without full-raster allocation."""
    minimum_terrain = min(terrain_bytes, terrain_itemsize * 4)
    minimum_image = min(image_bytes, image_itemsize * 4)
    minimum = minimum_terrain + minimum_image
    if available_bytes < minimum:
        raise ValueError(
            "memory_budget_bytes cannot provide minimum terrain and image device arenas"
        )
    if terrain_bytes + image_bytes <= available_bytes:
        return terrain_bytes, image_bytes
    terrain_extra = terrain_bytes - minimum_terrain
    image_extra = image_bytes - minimum_image
    distributable = available_bytes - minimum
    total_extra = terrain_extra + image_extra
    terrain_capacity = minimum_terrain
    if total_extra:
        terrain_capacity += distributable * terrain_extra // total_extra
    terrain_capacity = min(terrain_bytes, terrain_capacity)
    image_capacity = min(image_bytes, available_bytes - terrain_capacity)
    if image_capacity < minimum_image:
        image_capacity = minimum_image
        terrain_capacity = available_bytes - image_capacity
    return terrain_capacity, image_capacity


def _addressed_output_tile_bytes(
    output_raster: Any, tile_shape: tuple[int, int], itemsize: int
) -> int:
    """Return the byte span addressed by a tile in a strided output raster."""
    height, width = tile_shape
    return (
        (height - 1) * int(output_raster.row_stride_bytes)
        + (width - 1) * int(output_raster.pixel_stride_bytes)
        + (int(output_raster.bands) - 1) * int(output_raster.band_stride_bytes)
        + itemsize
    )


def _terrain_vertical_crs(reference):
    """Retain the complete declared orthometric source, or ellipsoidal choice."""
    if isinstance(reference, str) and reference == "wgs84_ellipsoid":
        return None
    crs = CRS.from_user_input(reference)
    if crs.type_name != "Compound CRS":
        error = _core.UnsupportedError("terrain_vertical_reference requires a complete compound CRS")
        error.code = 2
        raise error
    return crs


@operation_context("orthorectify")
def orthorectify(
    image: os.PathLike[str] | str | DatasetReader,
    dem: os.PathLike[str] | str | DatasetReader,
    *,
    out: Any,
    destination_transform: Affine,
    destination_crs: Any,
    terrain_vertical_reference: Any,
    terrain_grid_directory: os.PathLike[str] | str | None = None,
    terrain_coordinate_epoch: float | None = None,
    resampling: Resampling = Resampling.bilinear,
    terrain_resampling: Resampling = Resampling.bilinear,
    terrain_units: str = "metre",
    output_fill: float = 0,
    preferred_shape: tuple[int, int] = (1024, 1024),
    minimum_shape: tuple[int, int] = (64, 64),
    memory_budget_bytes: int | None = None,
    stream: int | Any | None = None,
    context: int | None = None,
    return_status: bool = False,
    return_receipt: bool = False,
) -> Any:
    """Orthorectify a TIFF RPC image and raster DEM into caller-owned output.

    NumPy selects the native host pipeline. A CUDA Array Interface output
    selects the explicit native-TIFF host-ROI -> H2D -> CUDA geometry/sampler
    route on the current CuPy stream or an explicit ``stream``. Calls are
    synchronous, never fall back, and return ``out`` unchanged.

    Nothing about DEM heights is inferred from the file. Declare
    ``terrain_vertical_reference="wgs84_ellipsoid"`` for WGS84 ellipsoidal
    heights, or the DEM's full compound CRS, such as ``"EPSG:6318+5703"``
    (NAD83(2011) + NAVD88 height), for orthometric heights. The compound
    CRS's horizontal part replaces the DEM file's CRS for terrain lookup.
    Orthometric terrain requires degree angular units and the Greenwich prime
    meridian.
    Orthometric heights also need ``terrain_grid_directory``, the only
    directory searched for PROJ grids such as ``us_noaa_g2018u0.tif``, and
    usually ``terrain_coordinate_epoch`` as a decimal year. Each sampled
    point's X/Y/height is converted together to WGS84(G2139) through cugeo-proj
    before RPC evaluation; pixels outside the vertical model's grid receive
    a coordinate-failure status.
    """
    resampling = admit(resampling, "file orthorectification")
    terrain_resampling = admit(terrain_resampling, "file orthorectification terrain")
    vertical_crs = _terrain_vertical_crs(terrain_vertical_reference)
    if vertical_crs is None and (
        terrain_grid_directory is not None or terrain_coordinate_epoch is not None
    ):
        raise ValueError(
            "terrain_grid_directory and terrain_coordinate_epoch apply only to "
            "an orthometric compound terrain_vertical_reference"
        )
    if vertical_crs is not None and terrain_grid_directory is None:
        raise ValueError(
            "an orthometric terrain_vertical_reference requires terrain_grid_directory"
        )

    import numpy as np

    started = time.perf_counter_ns()
    with ExitStack() as stack:
        image_dataset = _dataset_argument(image, "image", stack)
        dem_dataset = _dataset_argument(dem, "dem", stack)
        image_metadata = image_dataset.metadata
        if image_metadata.container not in ("classic-tiff", "bigtiff"):
            raise _core.UnsupportedError("RPC imagery must use TIFF/BigTIFF")
        dem_metadata = dem_dataset.metadata
        if dem_metadata.container not in ("classic-tiff", "bigtiff"):
            raise _core.UnsupportedError("DEM input must use TIFF/BigTIFF")
        image_info = image_metadata.images[0]
        dem_info = dem_metadata.images[0]
        if image_info.compression != "none" or dem_info.compression != "none":
            raise _core.UnsupportedError(
                "file orthorectification currently requires uncompressed TIFF inputs; no fallback was attempted"
            )
        rpc_coefficients = image_metadata.georeference.rpcs
        if rpc_coefficients is None:
            raise _core.UnsupportedError("image does not contain a GeoTIFF RPC00B model")
        if dem_info.bands != 1:
            raise _core.UnsupportedError("DEM must contain exactly one band")
        dem_georeference = dem_dataset.metadata.georeference
        if dem_georeference.transform is None or dem_dataset.crs is None:
            error = _core.UnsupportedError("DEM transform and CRS are required")
            error.code = 2
            error.context = {"operation": "orthorectify", "field": "DEM georeference"}
            raise error
        dem_crs = dem_dataset.crs
        dem_band = dem_info.band_info[0]
        if dem_band.scale_status is MetadataStatus.UNSUPPORTED:
            raise _core.UnsupportedError("DEM scale metadata is unsupported")
        if dem_band.offset_status is MetadataStatus.UNSUPPORTED:
            raise _core.UnsupportedError("DEM offset metadata is unsupported")
        scale = 1.0 if dem_band.scale is None else dem_band.scale
        offset = 0.0 if dem_band.offset is None else dem_band.offset
        is_host = type(out) is np.ndarray
        if is_host:
            output_shape = _host_array_shape(out, "out", writable=True)
            output_dtype = out.dtype
            caller_output_bytes = int(out.nbytes)
            output_raster = None
        else:
            output_raster, output_interface = _core._cuda_interface(out, writable=True)
            output_shape = tuple(int(value) for value in output_interface["shape"])
            output_dtype = np.dtype(output_interface["typestr"])
            caller_output_bytes = int(output_raster.extent_bytes)
        if (len(output_shape) == 2 and image_info.bands != 1) or (len(output_shape) == 3 and output_shape[0] != image_info.bands):
            raise ValueError("out must use HW or CHW with the source band count")
        if output_dtype != np.dtype(image_info.dtype.value) or not output_dtype.isnative:
            raise UnsupportedError("out dtype conversion is unavailable", context={"origin": "binding"})
        destination_shape = (*output_shape[-2:], image_info.bands)
        preferred = (
            min(operator.index(preferred_shape[0]), destination_shape[0]),
            min(operator.index(preferred_shape[1]), destination_shape[1]),
        )
        minimum = (
            min(operator.index(minimum_shape[0]), preferred[0]),
            min(operator.index(minimum_shape[1]), preferred[1]),
        )
        if min(*preferred, *minimum) <= 0:
            raise ValueError("preferred_shape and minimum_shape must be positive")
        if memory_budget_bytes is None:
            memory_budget_bytes = 512 * 1024 * 1024
        memory_budget_bytes = operator.index(memory_budget_bytes)
        rpc = stack.enter_context(
            _core.RpcModel.from_geotiff(rpc_coefficients)
        )
        terrain = stack.enter_context(
            _core.Terrain.raster(
                shape=(dem_info.height, dem_info.width),
                transform=dem_georeference.transform,
                crs=dem_crs if vertical_crs is None else vertical_crs,
                dtype=np.dtype(dem_info.dtype.value),
                resampling=terrain_resampling,
                scale=scale,
                offset=offset,
                nodata=dem_band.nodata,
                units=terrain_units,
                vertical_reference=(
                    "wgs84_ellipsoid" if vertical_crs is None else "orthometric"
                ),
            )
        )
        plan = stack.enter_context(
            _core.Orthorectify(
                rpc,
                terrain,
                source_shape=(image_info.bands, image_info.height, image_info.width),
                destination_shape=(image_info.bands, *output_shape[-2:]) if len(output_shape) == 3 else output_shape,
                dtype=np.dtype(image_info.dtype.value),
                destination_transform=destination_transform,
                destination_crs=destination_crs,
                resampling=resampling,
                source_nodata=image_dataset.nodata,
                output_fill=output_fill,
                terrain_vertical_crs=vertical_crs,
                terrain_grid_directory=terrain_grid_directory,
                terrain_coordinate_epoch=terrain_coordinate_epoch,
            )
        )
        backend_policy = {
            "dem_decoder": "native-tiff",
            "image_decoder": "native-tiff",
            "geometry": "host" if is_host else "cuda",
            "sampler": "host" if is_host else "cuda",
        }
        file_plan = stack.enter_context(
            plan.file_plan(
                image_dataset.name,
                dem_dataset.name,
                budget_bytes=memory_budget_bytes,
                backend_policy=backend_policy,
                preferred_shape=preferred,
                minimum_shape=minimum,
            )
        )
        if is_host:
            execution = file_plan.execute_host(out)
            device_capacity = None
            foreign_workspace_upper_bound = 0
            route = "native-tiff-host-orthorectify"
        else:
            stream_value, stream = _core._cuda_stream(stream, "CUDA orthorectification")
            _core._require_cuda_array_ready(
                output_interface, stream_value, "CUDA orthorectification destination"
            )
            if image_info.dtype.value != "uint16" or image_info.bands != 1:
                raise _core.UnsupportedError(
                    "native staged CUDA orthorectification is qualified only for UInt16 C1 imagery"
                )
            try:
                import cupy as cp
            except ImportError as error:
                raise _core.UnsupportedError(
                    "the ordinary CUDA orthorectification convenience requires CuPy for bounded scratch allocation"
                ) from error
            maximum_pixels = preferred[0] * preferred[1]
            with plan.prepare_cuda(
                context=context, maximum_pixels=maximum_pixels
            ) as prepared:
                context = prepared.context
                scratch_layout = prepared.scratch_layout(
                    (0, 0, preferred[1], preferred[0])
                )
            scratch_allocation_bytes = (
                scratch_layout["bytes"] + scratch_layout["alignment"] - 1
            )
            full_terrain_bytes = (
                dem_info.width
                * dem_info.height
                * np.dtype(dem_info.dtype.value).itemsize
            )
            full_image_bytes = (
                image_info.width * image_info.height * output_dtype.itemsize
            )
            status_bytes = maximum_pixels
            validity_bytes = (maximum_pixels + 7) // 8
            output_active_bytes = _addressed_output_tile_bytes(
                output_raster, preferred, output_dtype.itemsize
            )
            foreign_workspace_upper_bound = int(
                scratch_layout["coordinate_workspace_upper_bound"]
            )
            fixed_device_bytes = (
                scratch_allocation_bytes
                + status_bytes
                + validity_bytes
                + output_active_bytes
                + foreign_workspace_upper_bound
            )
            available_payload_bytes = memory_budget_bytes - fixed_device_bytes
            terrain_bytes, image_bytes = _bounded_device_payload_capacities(
                full_terrain_bytes,
                full_image_bytes,
                available_payload_bytes,
                np.dtype(dem_info.dtype.value).itemsize,
                output_dtype.itemsize,
            )
            stack.enter_context(cp.cuda.ExternalStream(stream_value))
            scratch_raw = cp.empty(scratch_allocation_bytes, dtype=cp.uint8)
            scratch_offset = (-int(scratch_raw.data.ptr)) % scratch_layout["alignment"]
            scratch = scratch_raw[
                scratch_offset : scratch_offset + scratch_layout["bytes"]
            ]
            arena = {
                "terrain": cp.empty(terrain_bytes, dtype=cp.uint8),
                "scratch": scratch,
                "image": cp.empty(image_bytes, dtype=cp.uint8),
                "status": cp.zeros(status_bytes, dtype=cp.uint8),
                "validity": cp.zeros(validity_bytes, dtype=cp.uint8),
            }
            device_capacity = (
                sum(int(value.nbytes) for value in arena.values())
                + int(scratch_raw.nbytes)
                - int(scratch.nbytes)
            )
            execution = file_plan.execute_cuda(
                out,
                stream=stream,
                context=context,
                maximum_pixels=maximum_pixels,
                arena=arena,
            )
            execution._owners += (scratch_raw,)
            route = "native-tiff-host-staged-cuda-orthorectify"
        try:
            details = dict(execution.receipt)
            packed_validity = execution.validity.copy()
            status = execution.status.copy()
        finally:
            execution.close()
        validity = np.unpackbits(
            packed_validity, bitorder="little", count=destination_shape[0] * destination_shape[1]
        ).reshape(destination_shape[:2]).astype(bool)
        if vertical_crs is not None:
            details = {**details, "vertical_datum": plan.explain()["vertical_datum"]}
        receipt = _file_receipt(
            details,
            route=route,
            residency="host" if is_host else "cuda-device",
            output_bytes=int(np.prod(destination_shape)) * output_dtype.itemsize,
            caller_output_bytes=caller_output_bytes,
            device_capacity=device_capacity,
            foreign_workspace_upper_bound=foreign_workspace_upper_bound,
            started=started,
        )
        if return_status or return_receipt:
            return OrthorectificationResult(
                out,
                validity if return_status else None,
                status if return_status else None,
                receipt if return_receipt else None,
            )
        return out
