# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-CRS reprojection with native grids and same-residency output allocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import _core
from ._affine import Affine, require_affine
from ._resampling import Resampling, admit
from ._ordinary_compute import execute, imagery
from ._ffi.errors import UnsupportedError, operation_context


@dataclass(frozen=True, slots=True)
class WarpResult:
    """Borrowed output/grid and optional HW contribution fields/completed receipt."""

    data: Any
    transform: Affine | None
    validity: Any | None
    status: Any | None
    receipt: _core.ComputeReceipt | None


@operation_context("warp.options")
def reproject(
    source,
    destination=None,
    src_transform=None,
    gcps=None,
    rpcs=None,
    src_crs=None,
    src_nodata=None,
    dst_transform=None,
    dst_crs=None,
    dst_nodata=None,
    dst_resolution=None,
    src_alpha=0,
    dst_alpha=0,
    masked=False,
    resampling=Resampling.nearest,
    num_threads=1,
    init_dest_nodata=True,
    warp_mem_limit=0,
    src_geoloc_array=None,
    *,
    stream=None,
    return_status=False,
    return_receipt=False,
    **kwargs,
):
    """Reproject into supplied HW/CHW output or allocate CHW on source residency.

    Source/destination require identical native UInt8/UInt16/Float32 types and
    band counts and positive strides. Select src_transform, rpcs metadata or
    registered/pair geolocation;
    RPC ground is WGS84 with user height zero and shared RPC height/DEM options.
    Native TIFF paths/readers/Band references use bounded native decode windows;
    native JPEG2000 readers/Bands require CUDA output and nvJPEG2000, with
    bounded device decode windows. JPEG2000 file execution is unqualified.
    omitted file output allocates CuPy, supplied NumPy output selects host work.
    File controls are memory_budget_bytes, preferred_shape and minimum_shape.
    CRSs use the shared
    CRS.from_user_input protocol and retain their full WKT2 definitions. Caller buffers must obey the array non-overlap contract.
    NumPy completes synchronously without CUDA; CUDA queues on the selected
    current/explicit stream and retains every owner through completion. Registered
    geolocation completes before return to observe native resource reports.
    Omitted transforms use native suggestion and supplied output dimensions,
    or dst_resolution when output is omitted. A supplied transform requires
    supplied output and ignores dst_resolution. Receipt requests wait. Graph
    capture is unsupported. Invalid output is initialized to dst_nodata (default src_nodata
    or zero), or left untouched with init_dest_nodata=False; unwritten allocated
    samples then have unspecified values. A source pixel is nodata
    only when all bands match. Native errors retain their codes; unsupported
    methods have code 2. Errors after submission may leave partial output.
    """
    from . import _file_warp
    with _file_warp.source_reference(source, kwargs, destination,
            need_transform=all(value is None for value in (src_transform, gcps, rpcs, src_geoloc_array)),
            need_nodata=src_nodata is None) as reference:
        method = admit(resampling, "ordinary reprojection")
        georeferencing = (src_transform, gcps, rpcs, src_geoloc_array)
        if sum(value is not None for value in georeferencing) > 1:
            raise ValueError("source georeferencing forms are mutually exclusive")
        if reference is not None:
            file_controls = reference.file_controls
            need_transform = all(value is None for value in georeferencing)
            need_crs = src_crs is None and src_geoloc_array is None and rpcs is None
            affine, inferred_crs, nodata = reference.defaults(transform=need_transform, crs=need_crs, nodata=src_nodata is None,
                destination=destination)
            if need_transform:
                src_transform = affine
            if src_crs is None and src_geoloc_array is None:
                src_crs = 4326 if rpcs is not None else inferred_crs
            if src_nodata is None:
                src_nodata = nodata
        else:
            file_controls = None
        if gcps is not None:
            raise UnsupportedError(
                "missing capability: GCP sources are unsupported"
            )
        if dst_crs is None or (src_geoloc_array is None and
                ((src_transform is None and rpcs is None) or src_crs is None)):
            raise ValueError(
                "source georeferencing and source/destination CRSs are required"
            )
        if destination is None and dst_transform is not None:
            raise ValueError("destination is required when dst_transform is supplied")
        if (
            masked
            or src_alpha != 0
            or dst_alpha != 0
            or num_threads != 1
            or warp_mem_limit != 0
            or (kwargs and rpcs is None)
        ):
            raise UnsupportedError(
                "missing capability: masks, alpha and nondefault warp controls are unsupported"
            )
        if not isinstance(init_dest_nodata, bool):
            raise TypeError("init_dest_nodata must be boolean")
        if rpcs is None and src_geoloc_array is None:
            require_affine(src_transform, "src_transform")
        if reference is None:
            source_shape, dtype, device = imagery(source, "source")
        else:
            source_shape, dtype = reference.shape, reference.dtype
            device = destination is None or hasattr(destination, "__cuda_array_interface__")
        bands = source_shape[0] if len(source_shape) == 3 else 1
        allocated_output = destination is None
        destination_shape = None
        if destination is not None:
            destination_shape, output_dtype, output_device = imagery(
                destination, "destination", writable=True
            )
            if device != output_device:
                raise UnsupportedError(
                    "missing capability: mixed host/device imagery is unsupported"
                )
            if dtype != output_dtype:
                raise UnsupportedError("missing capability: dtype conversion is unsupported")
            if bands != (destination_shape[0] if len(destination_shape) == 3 else 1):
                raise ValueError("source and destination band counts differ")
        from ._crs import CRS

        target_crs = (CRS.from_user_input(dst_crs) if reference is None
            else reference.normalize_crs(dst_crs, destination))
        if reference is not None and src_crs is not None:
            src_crs = reference.normalize_crs(src_crs, destination)
        if src_geoloc_array is not None:
            from .geolocation import _source_grid
            from ._operations.geolocation import _Plan
            from ._ffi.errors import close_preserving_primary

            grid_budget = {}
            if reference is not None:
                from ._file_warp import _retained_output_charge
                grid_budget = dict(host_memory_budget_bytes=file_controls[0],
                    retained_input_bytes=reference.retained_source_bytes + _retained_output_charge(destination))
            grid, owned = _source_grid(src_geoloc_array, source_shape, src_crs, **grid_budget)
            primary = None
            planning_facts = None
            try:
                if not device:
                    raise UnsupportedError("missing capability: geolocation imagery execution requires CUDA residency")
                if dst_transform is None:
                    planning_budget = {}
                    if reference is not None:
                        from ._ffi import arrays
                        from ._file_warp import _retained_output_charge
                        output_backing = 0 if destination is None else arrays._backing_bytes(destination, True)
                        planning_budget = dict(memory_budget_bytes=file_controls[0],
                            _retained_input_bytes=reference.retained_source_bytes + (
                                _retained_output_charge(destination) if output_backing is None else 0),
                            _retained_output_bytes=output_backing)
                    (transform, width, height), planning_facts = grid.suggested_output(target_crs, stream=stream, return_receipt=True,
                        resolution=dst_resolution,
                        dst_width=None if destination_shape is None else destination_shape[-1],
                        dst_height=None if destination_shape is None else destination_shape[-2], **planning_budget)
                    if allocated_output:
                        destination_shape = (bands, height, width)
                else:
                    transform = require_affine(dst_transform, "dst_transform")
                fill = ((0 if src_nodata is None else src_nodata) if dst_nodata is None else dst_nodata)
                host_budget = {}
                if reference is not None:
                    from ._file_warp import _retained_output_charge
                    host_budget = dict(host_memory_budget_bytes=file_controls[0],
                        retained_input_bytes=reference.retained_source_bytes + _retained_output_charge(destination))
                plan = _Plan(grid, destination_shape, dtype, transform, target_crs,
                    resampling=method, source_nodata=src_nodata, output_fill=fill,
                    nodata_policy=1, invalid_output_policy=0 if init_dest_nodata else 1, **host_budget)
                plan.geometry_planning = planning_facts
                if owned and grid._crs_preparation is not None:
                    plan.coordinate_preparation += (grid._crs_preparation,)
            except BaseException as failure:
                primary = failure
                raise
            finally:
                if owned:
                    close_preserving_primary(grid.close, primary)
            if reference is not None:
                from ._file_warp import execute as execute_file
                return execute_file(plan, reference, destination, transform=transform,
                    device=device, stream=stream, return_status=return_status,
                    return_receipt=return_receipt, allocated_output=allocated_output,
                    file_controls=file_controls)
            return execute(plan, source, destination, transform=transform, device=device,
                stream=stream, return_status=return_status, return_receipt=return_receipt,
                allocated_output=allocated_output)
        source_crs = (CRS.from_user_input(src_crs) if reference is None
            else reference.normalize_crs(src_crs, destination))
        rpc = None
        if rpcs is not None:
            from .transform import RPCTransformer
            rpc = RPCTransformer._bounded(rpcs, kwargs)
        try:
            return _reproject(
                source, destination, source_shape, destination_shape, dtype, device,
                bands, allocated_output, src_transform, source_crs, target_crs,
                src_nodata, dst_transform, dst_nodata, dst_resolution, method,
                init_dest_nodata, stream, return_status, return_receipt, rpc, reference, file_controls,
            )
        finally:
            if rpc is not None:
                rpc.close()


def _reproject(
    source, destination, source_shape, destination_shape, dtype, device,
    bands, allocated_output, src_transform, source_crs, target_crs,
    src_nodata, dst_transform, dst_nodata, dst_resolution, method,
    init_dest_nodata, stream, return_status, return_receipt, rpc, reference, file_controls,
):
    if dst_transform is None and rpc is not None:
        from ._grid import _suggested_rpc_output
        transform, width, height = _suggested_rpc_output(
            rpc, target_crs, source_shape[-1], source_shape[-2],
            dst_resolution, destination_shape,
        )
        if allocated_output:
            destination_shape = (bands, height, width)
    elif dst_transform is None:
        from ._grid import _suggested_output

        transform, width, height = _suggested_output(
            source_crs, target_crs, src_transform,
            source_shape[-1], source_shape[-2], dst_resolution, destination_shape,
        )
        if allocated_output:
            destination_shape = (bands, height, width)
    else:
        transform = require_affine(dst_transform, "dst_transform")
    fill = (
        (0 if src_nodata is None else src_nodata) if dst_nodata is None else dst_nodata
    )
    from ._file_warp import _retained_output_charge as _file_retained_output
    plan = _core.Reproject(
        source_shape,
        destination_shape,
        dtype,
        Affine.identity() if rpc is not None else src_transform,
        transform,
        source_crs=source_crs,
        destination_crs=target_crs,
        resampling=method,
        source_nodata=src_nodata,
        output_fill=fill,
        nodata_policy=1,
        invalid_output_policy=0 if init_dest_nodata else 1,
        _rpc=rpc,
        host_memory_budget_bytes=None if reference is None else file_controls[0],
        retained_input_bytes=0 if reference is None else (reference.retained_source_bytes
            +_file_retained_output(destination)),
    )
    if reference is not None:
        from ._file_warp import execute as execute_file
        return execute_file(plan, reference, destination, transform=transform,
            device=device, stream=stream, return_status=return_status,
            return_receipt=return_receipt, allocated_output=allocated_output,
            file_controls=file_controls)
    return execute(
        plan,
        source,
        destination,
        transform=transform,
        device=device,
        stream=stream,
        return_status=return_status,
        return_receipt=return_receipt,
        allocated_output=allocated_output,
    )


from ._grid import aligned_target, transform_bounds, calculate_default_transform

__all__ = ["WarpResult", "reproject", "aligned_target", "transform_bounds", "calculate_default_transform"]
