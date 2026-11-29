# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent GDAL pixels and input-model statuses for allocation fixtures."""

import numpy as np
import pyproj
import rasterio
from affine import Affine
from osgeo import gdal, osr
from rasterio.warp import reproject, calculate_default_transform
from rasterio.transform import array_bounds

from python_tests.warp_nodata_oracle import expected


def number(value):
    return float("nan") if value == "nan" else value


def crs(definition):
    result = osr.SpatialReference()
    result.SetFromUserInput(definition)
    result.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return result


def reference(case):
    bands, height, width = case["source_shape"]
    dtype = np.dtype(case.get("dtype", "uint16"))
    values = ((np.arange(bands * height * width) % 200) + 1).astype(dtype).reshape(bands, height, width)
    nodata, fill = number(case.get("nodata")), number(case.get("fill", 65535))
    if case.get("pattern") == "nodata":
        values[:, 1, 1] = nodata
        values[0, 0, 0] = nodata
    elif case.get("pattern") == "collision":
        values[:] = fill
    transform = Affine.from_gdal(*case["source_transform"])
    source, target = crs(case["source_crs"]), crs(case["target_crs"])
    source_wkt, target_wkt = (c.ExportToWkt(["FORMAT=WKT2_2019"]) for c in (source, target))
    dimensions = case["dimensions"]
    destination = None if dimensions is None else np.empty((bands, dimensions[1], dimensions[0]), dtype)
    reference_options = {}
    coordinate_operation = case.get("coordinate_operation")
    if coordinate_operation:
        # GDAL's legacy Web Mercator transport loses projected axes. Supply the
        # independently pinned operation through its public transformer option.
        reference_options["COORDINATE_OPERATION"] = coordinate_operation
        grid, dw, dh = calculate_default_transform(source_wkt, target_wkt, width, height,
            *array_bounds(height, width, transform), resolution=case["resolution"], **reference_options)
        destination = np.empty((bands, dh, dw), dtype)
        reference_options["dst_transform"] = grid
    approximate, grid = reproject(values, destination=destination, src_transform=transform,
        src_crs=source_wkt, dst_crs=target_wkt, dst_resolution=case["resolution"],
        src_nodata=nodata, dst_nodata=fill,
        resampling=rasterio.enums.Resampling[case["method"]], **reference_options)
    dh, dw = approximate.shape[-2:]
    gtype = {"uint8": gdal.GDT_Byte, "uint16": gdal.GDT_UInt16, "float32": gdal.GDT_Float32}[dtype.name]
    src = gdal.GetDriverByName("MEM").Create("", width, height, bands, gtype)
    dst = gdal.GetDriverByName("MEM").Create("", dw, dh, bands, gtype)
    for dataset, affine, definition in ((src, transform, source_wkt), (dst, grid, target_wkt)):
        dataset.SetGeoTransform(affine.to_gdal())
        dataset.SetProjection(definition)
    src.WriteArray(values)
    for band in range(1, bands + 1):
        dst.GetRasterBand(band).SetNoDataValue(fill)
        dst.GetRasterBand(band).Fill(fill)
    options = dict(errorThreshold=0, resampleAlg=case["method"], dstNodata=fill,
                   warpOptions=["UNIFIED_SRC_NODATA=YES"])
    if nodata is not None:
        options["srcNodata"] = nodata
    if coordinate_operation:
        options["coordinateOperation"] = coordinate_operation
    gdal.Warp(dst, src, **options)
    pixels = dst.ReadAsArray().reshape(bands, dh, dw)
    inverse = gdal.InvGeoTransform(transform.to_gdal())
    operation = osr.CoordinateTransformation(target, source)
    xy_operation = pyproj.Transformer.from_crs(source_wkt, target_wkt, always_xy=True)
    xy_operation.transform(transform.c, transform.f)
    pipeline = xy_operation.definition
    model = np.full_like(pixels, fill)
    status = np.ones((dh, dw), np.uint8)
    boundary = np.zeros((dh, dw), bool)
    ties = np.zeros_like(pixels, bool)
    for start in range(0, dh, 32):
        stop = min(start + 32, dh)
        col, row = np.meshgrid(np.arange(dw) + .5, np.arange(start, stop) + .5)
        x, y = grid.c + grid.a * col + grid.b * row, grid.f + grid.d * col + grid.e * row
        if not source.IsSame(target):
            if coordinate_operation:
                transformed = pyproj.Transformer.from_crs(target_wkt, source_wkt, always_xy=True).transform(x, y)
                if source.IsGeographic():
                    analytic = np.rad2deg(x / 6378137), np.rad2deg(2 * np.arctan(np.exp(y / 6378137)) - np.pi / 2)
                    tolerance = 1e-10
                else:
                    analytic = 6378137 * np.deg2rad(x), 6378137 * np.log(np.tan(np.pi / 4 + np.deg2rad(y) / 2))
                    tolerance = 1e-6
                for observed, correct in zip(transformed, analytic):
                    np.testing.assert_allclose(observed, correct, atol=tolerance, rtol=1e-12)
                x, y = transformed
            else:
                transformed = np.asarray(operation.TransformPoints(np.column_stack((x.ravel(), y.ravel()))))
                x, y = transformed[:, 0].reshape(x.shape), transformed[:, 1].reshape(y.shape)
        sx, sy = inverse[0] + inverse[1] * x + inverse[2] * y, inverse[3] + inverse[4] * x + inverse[5] * y
        if not np.isfinite(sx).all() or not np.isfinite(sy).all():
            raise RuntimeError("failed required independent pixel coordinate: " + case["name"])
        boundary[start:stop] = (np.floor(sx) != np.floor(sx + 1e-10)) | (np.floor(sy) != np.floor(sy + 1e-10))
        if case["method"] == "nearest":
            inside = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
            ix, iy = np.floor(sx).astype(np.int64).clip(0, width - 1), np.floor(sy).astype(np.int64).clip(0, height - 1)
            samples = values[:, iy, ix]
            invalid = np.zeros(inside.shape, bool) if nodata is None else np.all(np.isnan(samples) if np.isnan(nodata) else samples == nodata, axis=0)
            valid = inside & ~invalid
            model[:, start:stop, :] = np.where(valid[None], samples, fill)
            status[start:stop] = np.where(~inside, 1, np.where(invalid, 2, 0))
        else:
            coordinates = np.stack((sx, sy), axis=-1)
            args = (np.ones((height, width), bool), nodata, case["method"],
                    (0, 1, 0, 0, 0, 1), sx.shape)
            block, _, states = expected(values.transpose(1, 2, 0), *args,
                output_fill=fill, nodata_policy="all_bands", coordinates=coordinates)
            model[:, start:stop] = block.transpose(2, 0, 1)
            status[start:stop] = states
            if np.issubdtype(dtype, np.integer):
                floating, _, _ = expected(values.transpose(1, 2, 0).astype(np.float64), *args,
                    output_fill=fill, nodata_policy="all_bands", coordinates=coordinates)
                ties[:, start:stop] = (floating - np.floor(floating) == .5).transpose(2, 0, 1)
    valid = status == 0
    collision = valid[None] & (model == fill) if np.issubdtype(dtype, np.integer) else np.zeros_like(ties)
    different = ~np.isclose(model, pixels, atol=1e-5 if dtype == np.float32 else 0,
                           rtol=1e-6 if dtype == np.float32 else 0, equal_nan=True)
    qualified = boundary[None] | collision | (valid[None] & ties)
    if np.any(different & ~qualified):
        raise AssertionError(f"unclassified GDAL pixel difference: {case['name']}: {np.argwhere(different & ~qualified)[:5]}")
    adjusted = different & ~boundary[None]
    if np.any(np.abs(model.astype(float) - pixels)[adjusted] > 1):
        raise AssertionError("GDAL tie/collision adjustment exceeds one unit: " + case["name"])
    arrays = dict(source=values, pixels=model, status=status, validity=valid, gdal_pixels=pixels)
    record = dict(case, dtype=dtype.name, fill=case.get("fill", 65535),
        expected_transform=grid.to_gdal(), expected_shape=model.shape,
        bounds=array_bounds(height, width, transform), selected_reference_pipeline=pipeline,
        source_wkt=source_wkt, target_wkt=target_wkt,
        approximate_mapper_pixel_differences=int(np.count_nonzero(~np.isclose(approximate, pixels, equal_nan=True, atol=0, rtol=0))),
        boundary_exception_samples=int(np.count_nonzero(different & boundary[None])),
        tie_collision_exception_samples=int(np.count_nonzero(adjusted)),
        atol=1e-10 if target.IsGeographic() else 1e-6 / target.GetLinearUnits())
    return record, arrays
