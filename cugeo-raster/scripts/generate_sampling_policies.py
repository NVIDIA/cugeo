#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check merge-tier native policy pixels with pinned GDAL and input models."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

from python_tests.warp_nodata_oracle import expected

OUTPUT = Path(__file__).resolve().parents[1] / "tests/data/sampling_policies.json"

# docs/warp-contract.md: Float32 bilinear qualification, finite values only.
FLOAT_ATOL = 1e-5
FLOAT_RTOL = 1e-6


def affine_inputs():
    base = np.array([[[0, 20, 40], [0, 0, 0], [10, 10, 10]],
                     [[48, 60, 72], [80, 0, 100], [112, 120, 132]],
                     [[140, 152, 160], [172, 180, 192], [200, 212, 220]]])
    for dtype in (np.uint8, np.uint16, np.float32):
        for scenario in ("zero", "omitted", "masked", "nan", "nan_omitted", "collision", "single_row", "single_band"):
            if scenario in ("nan", "nan_omitted") and dtype != np.float32:
                continue
            source = base.astype(dtype)
            nodata = None if scenario in ("omitted", "nan_omitted", "collision") else 0
            mask = np.ones((3, 3), dtype=bool)
            if scenario == "masked":
                mask[2, 0] = False
            if scenario in ("nan", "nan_omitted"):
                source[source == 0] = np.nan
                nodata = np.nan if scenario == "nan" else None
            if scenario == "collision":
                source[:] = 10
            if scenario == "single_row":
                source, mask = source[:1], mask[:1]
            if scenario == "single_band":
                source = source[..., :1]
            for method, transform, shape in (
                ("nearest", [0, 1, 0, 0, 0, 1], (3, 3)),
                ("bilinear", [-0.5, 0.75, 0, -0.5, 0, 0.75], (5, 5)),
                ("bilinear", [0, 1, 0, 0, 0, 1], (3, 3)),
            ):
                for policy in ("any_band", "all_bands"):
                    yield dict(name=f"{np.dtype(dtype).name}-{scenario}-{method}-{shape[0]}-{policy}",
                               source=source, mask=mask, nodata=nodata,
                               method=method, transform=transform, shape=shape, policy=policy,
                               fill=10 if scenario == "collision" else 253)

    for dtype in (np.uint8, np.uint16, np.float32):
        for bands in (3, 4):
            source = np.zeros((3, 3, bands), dtype=dtype)
            for band in range(bands):
                source.reshape(-1, bands)[band, band] = 5 + band
            source[2, 2] = np.arange(1, bands + 1)
            for method, transform, shape in (
                ("nearest", [0, 1, 0, 0, 0, 1], (3, 3)),
                ("bilinear", [-0.5, 0.75, 0, -0.5, 0, 0.75], (5, 5)),
            ):
                for policy in ("any_band", "all_bands"):
                    yield dict(name=f"{np.dtype(dtype).name}-{bands}-bands-single-valid-{method}-{policy}",
                               source=source, mask=np.ones((3, 3), dtype=bool), nodata=0,
                               method=method, transform=transform, shape=shape, policy=policy, fill=253)

    for bands in (3, 4):
        source = base.astype(np.uint16)
        if bands == 4:
            source = np.concatenate((source, source[..., :1] + 1), axis=2)
        for method, transform, shape in (
            ("nearest", [-1, 1, 0, 0, 0, 1], (3, 3)),
            ("bilinear", [0.25, 1, 0, 0.25, 0, 1], (4, 4)),
        ):
            for policy in ("any_band", "all_bands"):
                yield dict(name=f"uint16-{bands}-bands-zero-fill-{method}-{policy}",
                           source=source, mask=np.ones((3, 3), dtype=bool), nodata=None,
                           method=method, transform=transform, shape=shape, policy=policy, fill=0)


def inputs():
    for case in affine_inputs():
        yield case
        if ((case["method"] == "nearest" or case["source"].dtype == np.float32)
                and not (np.isnan(case["source"]).any()
                         and case["method"] == "bilinear" and case["shape"] == (3, 3))):
            case = dict(case, reproject=True, name=case["name"] + "-crs")
            c, a, b, f, d, e = case["transform"]
            sx = 180 / (math.pi * 6378137 * 0.9996)
            sy = sx / (1 - 6.6943799901413165e-3)
            case["source_grid"] = [499995, 10, 0, 5, 0, 10]
            case["destination_grid"] = [3 + (10*c - 5)*sx, 10*a*sx, 10*b*sx,
                                         (10*f + 5)*sy, 10*d*sy, 10*e*sy]
            yield case

    for dtype in (np.uint8, np.uint16, np.float32):
        for policy in ("any_band", "all_bands"):
            yield dict(name=f"{np.dtype(dtype).name}-coordinate-failure-{policy}",
                       source=np.arange(27, dtype=dtype).reshape(3, 3, 3),
                       mask=np.ones((3, 3), dtype=bool), nodata=0,
                       method="nearest", transform=[0, 1, 0, 0, 0, 1], shape=(3, 3),
                       policy=policy, fill=253, reproject=True, source_epsg=3857,
                       source_grid=[0, 1, 0, 0, 0, 1], destination_grid=[0, 1, 0, 95, 0, 1],
                       coordinate_failure=True)


def coordinate_model(case):
    if not case.get("reproject"):
        return None
    source, destination = osr.SpatialReference(), osr.SpatialReference()
    source.ImportFromEPSG(32631)
    destination.ImportFromEPSG(4326)
    source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    destination.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    operation = osr.CoordinateTransformation(destination, source)
    c, a, b, f, d, e = case["destination_grid"]
    return np.array([[[ (point[0] - 499995)/10, (point[1] - 5)/10 ]
                      for col in range(case["shape"][1])
                      for point in [operation.TransformPoint(c+a*(col+0.5)+b*(row+0.5),
                                                              f+d*(col+0.5)+e*(row+0.5))]]
                     for row in range(case["shape"][0])])


def reference(case):
    source, mask, nodata = (case[key] for key in ("source", "mask", "nodata"))
    height, width, bands = source.shape
    dtype = {"uint8": gdal.GDT_Byte, "uint16": gdal.GDT_UInt16,
             "float32": gdal.GDT_Float32}[source.dtype.name]
    src = gdal.GetDriverByName("MEM").Create("", width, height, bands + 1, dtype)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32631)
    src.SetProjection(crs.ExportToWkt())
    src.SetGeoTransform(case.get("source_grid", (0, 1, 0, height, 0, -1)))
    for band in range(bands):
        src.GetRasterBand(band + 1).WriteArray(source[..., band])
    # The any-band contract is a union mask. All-bands uses GDAL's native nodata.
    alpha = mask.copy()
    if case["policy"] == "any_band" and nodata is not None:
        alpha &= ~np.any(np.isnan(source) if np.isnan(nodata) else source == nodata, axis=2)
    alpha_max = 65535 if source.dtype == np.uint16 else 255
    src.GetRasterBand(bands + 1).WriteArray(alpha.astype(source.dtype) * alpha_max)
    src.GetRasterBand(bands + 1).SetColorInterpretation(gdal.GCI_AlphaBand)
    dh, dw = case["shape"]
    dst = gdal.GetDriverByName("MEM").Create("", dw, dh, bands + 1, dtype)
    c, a, b, f, d, e = case["transform"]
    dst.SetGeoTransform(case.get("destination_grid", (c, a, b, height - f, -d, -e)))
    if case.get("reproject"):
        crs.ImportFromEPSG(4326)
    dst.SetProjection(crs.ExportToWkt())
    for band in range(bands):
        dst.GetRasterBand(band + 1).Fill(case["fill"])
        dst.GetRasterBand(band + 1).SetNoDataValue(case["fill"])
    dst.GetRasterBand(bands + 1).SetColorInterpretation(gdal.GCI_AlphaBand)
    kwargs = dict(resampleAlg=case["method"], dstNodata=case["fill"],
                  srcAlpha=True, dstAlpha=True, errorThreshold=0,
                  warpOptions=["UNIFIED_SRC_NODATA=YES"])
    if case["policy"] == "all_bands" and nodata is not None:
        kwargs["srcNodata"] = nodata
    gdal.Warp(dst, src, **kwargs)
    pixels = dst.ReadAsArray()
    return pixels[:-1].transpose(1, 2, 0), pixels[-1] != 0


def serial(array):
    return [None if not np.isfinite(value) else float(value) for value in np.ravel(array)]


def generate():
    gdal.UseExceptions()
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("sampling policy oracle requires GDAL 3.8.4")
    records = []
    for case in inputs():
        if case.get("coordinate_failure"):
            # Latitude outside [-90,90] cannot be transformed to Mercator.
            source, destination = osr.SpatialReference(), osr.SpatialReference()
            source.ImportFromEPSG(4326)
            destination.ImportFromEPSG(3857)
            source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            destination.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            gdal.PushErrorHandler("CPLQuietErrorHandler")
            try:
                try:
                    osr.CoordinateTransformation(source, destination).TransformPoint(0.5, 95.5)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("coordinate failure oracle accepted invalid latitude")
            finally:
                gdal.PopErrorHandler()
            records.append(dict(name=case["name"], dtype=case["source"].dtype.name,
                                source=serial(case["source"]), source_shape=[3, 3, 3],
                                mask=case["mask"].ravel().tolist(), nodata=0,
                                method="nearest", transform=case["transform"], shape=[3, 3],
                                policy=case["policy"], fill=253, reproject=True, source_epsg=3857,
                                source_grid=case["source_grid"], destination_grid=case["destination_grid"],
                                values=[253.0] * case["source"].size,
                                validity=[False] * case["mask"].size, status=[3] * case["mask"].size,
                                gdal_values=None, gdal_adjustment_indices=[]))
            continue
        args = [case[key] for key in ("source", "mask", "nodata", "method", "transform", "shape")]
        values, validity, status = expected(*args, output_fill=case["fill"], nodata_policy=case["policy"], coordinates=coordinate_model(case))
        gdal_values, gdal_valid = reference(case)
        np.testing.assert_array_equal(validity, gdal_valid, err_msg=case["name"])
        # Identify rounding ties and destination collisions from inputs, before comparing GDAL.
        floating, _, _ = expected(case["source"].astype(np.float64), *args[1:],
                                  output_fill=case["fill"], nodata_policy=case["policy"], coordinates=coordinate_model(case))
        collision = validity[..., None] & (values == case["fill"])
        tie = validity[..., None] & (floating - np.floor(floating) == 0.5)
        different = ~np.isclose(values, gdal_values, atol=FLOAT_ATOL, rtol=FLOAT_RTOL, equal_nan=True)
        qualified = collision | tie if np.issubdtype(values.dtype, np.integer) else np.zeros_like(collision)
        if np.any(different & ~qualified):
            raise AssertionError(f"unqualified GDAL pixel difference: {case['name']}\n{values}\n{gdal_values}")
        if np.any(np.abs(values.astype(float) - gdal_values)[different] > 1):
            raise AssertionError(f"GDAL adjustment exceeds one unit: {case['name']}")
        records.append(dict(reproject=case.get("reproject", False),
                            source_grid=case.get("source_grid"), destination_grid=case.get("destination_grid"),
                            name=case["name"], dtype=case["source"].dtype.name,
                            source_shape=list(case["source"].shape), source=serial(case["source"]),
                            mask=case["mask"].ravel().tolist(),
                            nodata="nan" if case["nodata"] is not None and np.isnan(case["nodata"]) else case["nodata"],
                            method=case["method"], transform=case["transform"], shape=list(case["shape"]),
                            policy=case["policy"], fill=case["fill"], values=serial(values),
                            validity=validity.ravel().tolist(), status=status.ravel().tolist(),
                            gdal_values=serial(gdal_values),
                            gdal_adjustment_indices=np.flatnonzero(different).tolist()))
    if not records:
        raise RuntimeError("empty sampling policy oracle")
    return dict(gdal_release="3.8.4", cases=records)


_CASE_FIELDS = {
    "name", "dtype", "source_shape", "source", "mask", "nodata", "method",
    "transform", "shape", "policy", "fill", "reproject", "source_grid",
    "destination_grid", "values", "validity", "status", "gdal_values",
    "gdal_adjustment_indices",
}


def _require(condition, path):
    if not condition:
        raise AssertionError(f"sampling policy fixture: invalid or differing {path}")


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _vector(value, length, predicate, path):
    _require(type(value) is list and len(value) == length, path)
    for index, item in enumerate(value):
        _require(predicate(item), f"{path}[{index}]")


def _validate(packet):
    _require(type(packet) is dict and packet.keys() == {"gdal_release", "cases"}, "packet fields")
    _require(packet["gdal_release"] == "3.8.4", "gdal_release")
    cases = packet["cases"]
    _require(type(cases) is list and bool(cases), "nonempty cases")
    names = set()
    for index, case in enumerate(cases):
        path = f"cases[{index}]"
        _require(type(case) is dict and _CASE_FIELDS <= case.keys()
                 and case.keys() <= _CASE_FIELDS | {"source_epsg"}, path + " fields")
        name = case["name"]
        _require(type(name) is str and bool(name) and name not in names, path + ".name")
        names.add(name)
        _require(case["dtype"] in ("uint8", "uint16", "float32"), path + ".dtype")
        _require(case["method"] in ("nearest", "bilinear"), path + ".method")
        _require(case["policy"] in ("any_band", "all_bands"), path + ".policy")
        _require(type(case["reproject"]) is bool, path + ".reproject")
        positive = lambda n: type(n) is int and n > 0
        _vector(case["source_shape"], 3, positive, path + ".source_shape")
        _vector(case["shape"], 2, positive, path + ".shape")
        height, width, bands = case["source_shape"]
        pixels = math.prod(case["shape"])
        samples = pixels * bands
        floating = case["dtype"] == "float32"
        def sample(value):
            return ((value is None and floating) or
                    (type(value) is float and math.isfinite(value) and
                     (floating or (value.is_integer() and 0 <= value <=
                                   (255 if case["dtype"] == "uint8" else 65535)))))
        _vector(case["source"], height * width * bands, sample, path + ".source")
        _vector(case["mask"], height * width, lambda v: type(v) is bool, path + ".mask")
        _vector(case["values"], samples, sample, path + ".values")
        _vector(case["validity"], pixels, lambda v: type(v) is bool, path + ".validity")
        _vector(case["status"], pixels, lambda v: type(v) is int and 0 <= v <= 3, path + ".status")
        _require(case["validity"] == [s == 0 for s in case["status"]], path + ".validity/status")
        if case["gdal_values"] is None:
            _require(case["reproject"] and all(s == 3 for s in case["status"]), path + ".gdal_values")
        else:
            _vector(case["gdal_values"], samples, sample, path + ".gdal_values")
        indices = case["gdal_adjustment_indices"]
        _require(type(indices) is list, path + ".gdal_adjustment_indices")
        _vector(indices, len(indices), lambda v: type(v) is int and 0 <= v < samples,
                path + ".gdal_adjustment_indices")
        _vector(case["transform"], 6, _number, path + ".transform")
        for field in ("source_grid", "destination_grid"):
            if case["reproject"]:
                _vector(case[field], 6, _number, path + "." + field)
            else:
                _require(case[field] is None, path + "." + field)
        if "source_epsg" in case:
            _require(positive(case["source_epsg"]), path + ".source_epsg")
        _require(_number(case["fill"]), path + ".fill")
        _require(case["nodata"] is None or _number(case["nodata"]) or
                 (floating and case["nodata"] == "nan"), path + ".nodata")


def _exact(actual, reference, path):
    _require(type(actual) is type(reference), path + " type")
    if type(reference) is list:
        _require(len(actual) == len(reference), path + " length")
        for index, (a, b) in enumerate(zip(actual, reference)):
            _exact(a, b, f"{path}[{index}]")
    else:
        _require(actual == reference, path)


def check_fixture(actual, reference):
    """Compare the complete pinned schema; only valid Float32 bilinear output
    uses the warp contract's tolerance. Nearest/degenerate copies, invalid fill,
    integers, input samples, grids, NaN markers and all metadata stay exact.
    Fail on an unknown/missing field or empty corpus with a bounded diagnostic.
    """
    _validate(actual)
    _validate(reference)
    _require(len(actual["cases"]) == len(reference["cases"]), "cases length")
    for index, (case, pinned) in enumerate(zip(actual["cases"], reference["cases"])):
        path = f"cases[{index}]"
        _require(case.keys() == pinned.keys(), path + " fields")
        for field in sorted(pinned.keys() - {"values", "gdal_values"}):
            _exact(case[field], pinned[field], path + "." + field)
        computed = (pinned["dtype"] == "float32" and pinned["method"] == "bilinear"
                    and min(pinned["source_shape"][:2]) > 1)
        for field in ("values", "gdal_values"):
            if pinned[field] is None or case[field] is None:
                _exact(case[field], pinned[field], path + "." + field)
                continue
            for sample, (a, b) in enumerate(zip(case[field], pinned[field])):
                location = f"{path}.{field}[{sample}]"
                valid = pinned["status"][sample // pinned["source_shape"][2]] == 0
                if computed and valid and a is not None and b is not None:
                    _require(abs(a - b) <= FLOAT_ATOL + FLOAT_RTOL * abs(b), location)
                else:
                    _exact(a, b, location)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "check"))
    args = parser.parse_args()
    packet = generate()
    if args.mode == "generate":
        text = '{"gdal_release": "3.8.4", "cases": [\n' + ",\n".join(
            json.dumps(case, allow_nan=False) for case in packet["cases"]) + "\n]}\n"
        OUTPUT.write_text(text)
    else:
        check_fixture(packet, json.loads(OUTPUT.read_text()))
    print(f"sampling policies {args.mode}: GDAL 3.8.4 and independent input models")


if __name__ == "__main__":
    main()
