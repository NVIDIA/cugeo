# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, synchronous output-grid proposal for RPC imagery."""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from . import _core
from ._ffi.errors import CRSError, ResourceLimitError, operation_context
from ._crs import horizontal
from cugeo.proj import Transformer
from cugeo.proj import errors
from .io import Affine, CRS, DatasetReader, open as open_dataset


@dataclass(frozen=True, slots=True)
class RpcGridProposal:
    crs: CRS
    transform: Affine
    shape: tuple[int, int]
    resolution: tuple[float, float]
    height_range: tuple[float, float]
    explanation: str


@contextmanager
def _projection_errors():
    try:
        yield
    except errors.CugeoProjError as cause:
        if isinstance(cause, (errors.InvalidArgumentError, errors.InvalidCrsError)):
            code = 1
        elif isinstance(cause, (errors.UnsupportedError, errors.MissingResourceError,
                                errors.ProjVersionRequiredError)):
            code = 2
        elif isinstance(cause, errors.OutOfMemoryError):
            code = 8
        elif isinstance(cause, errors.BufferError):
            code = 3
        elif isinstance(cause, errors.ProjError):
            code = 4
        elif isinstance(cause, errors.InternalError):
            code = 255
        else:
            raise
        kind = {1: CRSError, 2: _core.UnsupportedError, 8: ResourceLimitError}.get(code, _core.CugeoRasterError)
        failure = kind(f"cugeo-proj cannot project RPC boundary samples: {cause}")
        failure.code = code
        failure.context = {"operation": "raster.crs"}
        raise failure from cause


def _project(points: list[tuple[float, float]], crs: CRS) -> list[tuple[float, float]]:
    import numpy as np

    with _projection_errors():
        source = CRS.from_epsg(4326)
        if crs == source:
            return points
        coordinates = np.asarray(points, dtype=np.float64)
        with Transformer.from_crs(source, crs, always_xy=True) as transform:
            x, y, status = transform.transform(
                coordinates[:, 0].copy(), coordinates[:, 1].copy(), return_status=True,
            )
    if np.any(status != 0) or not (np.isfinite(x).all() and np.isfinite(y).all()):
        failure = _core.UnsupportedError("cugeo-proj could not transform every RPC boundary sample")
        failure.code = 2
        raise failure
    return list(zip(x.tolist(), y.tolist()))


@operation_context("rpc.grid")
def plan_rpc_grid(
    image: os.PathLike[str] | str | DatasetReader | _core.RpcModel,
    *,
    source_shape: tuple[int, int] | None = None,
    destination_crs: Any | None = None,
    resolution: float | tuple[float, float] | None = None,
    height: float = 0.0,
    height_range: tuple[float, float] | None = None,
    boundary_samples_per_edge: int = 9,
) -> RpcGridProposal:
    """Propose a north-up grid from fixed-height RPC boundary samples.

    ``source_shape`` is required for an already-open RpcModel. Heights are
    WGS84 ellipsoidal metres. The proposal is a planning envelope, not a
    terrain-aware proof that every output pixel is valid.
    """
    owned_dataset = None
    owned_model = None
    native = None
    try:
        if isinstance(image, _core.RpcModel):
            model = image
        else:
            dataset = image if isinstance(image, DatasetReader) else open_dataset(image)
            if dataset is not image:
                owned_dataset = dataset
            metadata = dataset.metadata
            rpc_coefficients = metadata.georeference.rpcs
            if rpc_coefficients is None:
                raise _core.UnsupportedError("image does not contain GeoTIFF RPC00B metadata")
            info = metadata.images[0]
            source_shape = (info.height, info.width)
            model = _core.RpcModel.from_geotiff(rpc_coefficients)
            owned_model = model
        if source_shape is None or len(source_shape) != 2:
            raise ValueError("source_shape must be (height, width)")
        rows, cols = (int(value) for value in source_shape)
        if min(rows, cols) <= 0 or not 2 <= boundary_samples_per_edge <= 65:
            raise ValueError("source shape must be positive and boundary_samples_per_edge must be 2..65")
        from .rpc import RPC
        from ._rpc_transform import RPCTransformer
        native = RPCTransformer._bounded(RPC._from_native(model.geotiff_values), {}, 1)
        def inverse(sample, line, height):
            try:
                x, y, _ = native._batch([sample], [line], [height], inverse=True, policy=1)
            except _core.CugeoRasterError as error:
                if error.code is not None:
                    raise
                raise ValueError(f"inverse RPC did not converge at sample={sample:g}, line={line:g}, height={height:g}") from error
            return float(x[0]), float(y[0])
        values = model.geotiff_values
        lat0, lon0 = values[4], values[5]
        if destination_crs is None:
            if not -80 <= lat0 <= 84:
                raise ValueError("automatic UTM requires RPC center latitude between 80 S and 84 N; supply destination_crs")
            zone = min(60, max(1, int(math.floor((lon0 + 180) / 6)) + 1))
            with _projection_errors():
                crs = CRS.from_epsg((32600 if lat0 >= 0 else 32700) + zone)
            crs_rule = f"UTM zone {zone} selected from RPC center"
        else:
            crs = horizontal(destination_crs)
            crs_rule = "caller-specified CRS"
        if height_range is not None and len(height_range) != 2:
            raise ValueError("height_range must contain (minimum, maximum)")
        heights = (float(height),) if height_range is None else tuple(map(float, height_range))
        if not heights or any(not math.isfinite(value) for value in heights) or min(heights) > max(heights):
            raise ValueError("planning heights must be finite and ordered")
        if len(heights) == 2:
            heights = (heights[0], (heights[0] + heights[1]) / 2, heights[1])
        perimeter = []
        for index in range(boundary_samples_per_edge):
            t = index / (boundary_samples_per_edge - 1)
            perimeter.extend(((cols * t, 0), (cols * t, rows),
                              (0, rows * t), (cols, rows * t)))
        geographic = [
            inverse(sample, line, h)
            for h in heights for sample, line in perimeter
        ]
        projected = _project(geographic, crs)
        if resolution is None:
            center = (cols / 2, rows / 2)
            probe = [(center[0], center[1]), (center[0] + 1, center[1]),
                     (center[0], center[1] + 1)]
            probe_geo = [inverse(s, l, heights[len(heights)//2]) for s, l in probe]
            probe_xy = _project(probe_geo, crs)
            xres = math.dist(probe_xy[0], probe_xy[1])
            yres = math.dist(probe_xy[0], probe_xy[2])
            resolution_rule = "estimated from two center-pixel RPC steps"
        else:
            xres, yres = ((float(resolution),) * 2 if isinstance(resolution, (int, float))
                          else tuple(map(float, resolution)))
            resolution_rule = "caller-specified"
        if not all(math.isfinite(value) and value > 0 for value in (xres, yres)):
            raise ValueError("grid resolution must be finite and positive")
        west = math.floor(min(x for x, _ in projected) / xres) * xres
        east = math.ceil(max(x for x, _ in projected) / xres) * xres
        south = math.floor(min(y for _, y in projected) / yres) * yres
        north = math.ceil(max(y for _, y in projected) / yres) * yres
        width = max(1, int(round((east - west) / xres)))
        height_pixels = max(1, int(round((north - south) / yres)))
        explanation = (f"{crs_rule}; {len(perimeter)} boundary samples at each of "
                       f"{len(heights)} planning heights; {resolution_rule}; bounds snapped outward")
        return RpcGridProposal(crs, Affine(xres, 0, west, 0, -yres, north),
                               (height_pixels, width), (xres, yres),
                               (min(heights), max(heights)), explanation)
    finally:
        if native is not None:
            native.close()
        if owned_model is not None:
            owned_model.close()
        if owned_dataset is not None:
            owned_dataset.close()
