# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand source_fields regression against GDAL 3.8.4 and binary64 tents.

Run in the reference uv environment under cugeo-geometry/tools/gpu_run
--exclusive. Missing reference/CUDA dependencies exit 77; drift, an empty
comparison and numerical disagreement fail. No scene data or native build is
needed. --negative value corrupts one expected value; --negative empty removes
the finite comparison population.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def fixtures():
    y, x = np.indices((8, 8))
    field = ((x * x + 3 * y * y + 1) / 256).astype(np.float32)
    delta = 2**-26
    axis = (0.0, 1.25, 3 - delta, 3.0, 3 + delta, 7.0)
    yield "finite", field, [(x, y) for y in axis for x in axis]
    missing = field.copy()
    missing[1, 4] = np.nan
    points = [
        (3 - delta, 1.25),
        (3 + delta, 1.25),
        (4.25, 1.25),
        (4.0, 1.0),
        (1.0, 1.0),
        (0.0, 0.0),
        (7.0, 7.0),
    ]
    yield "nan_column_neighbor", missing, points
    yield "nan_row_neighbor", missing.T.copy(), [(y, x) for x, y in points]


def tent_model(field, points):
    """Evaluate the cardinal bilinear basis in binary64, ignoring zero support."""
    result = []
    for x, y in points:
        total = 0.0
        for row, column in np.ndindex(field.shape):
            weight = max(0.0, 1.0 - abs(x - column)) * max(
                0.0, 1.0 - abs(y - row)
            )
            if weight > 0:
                total += weight * float(field[row, column])
        result.append(total)
    return np.asarray(result, dtype=np.float32).reshape(1, -1)


def gdal_samples(gdal, field, points):
    dataset = gdal.GetDriverByName("MEM").Create(
        "", field.shape[1], field.shape[0], 1, gdal.GDT_Float32
    )
    dataset.GetRasterBand(1).WriteArray(field)
    dataset.SetGeoTransform((-0.5, 1, 0, 0.5, 0, -1))
    dataset.SetProjection("EPSG:4326")
    result = []
    for x, y in points:
        warped = gdal.Warp(
            "",
            dataset,
            format="MEM",
            outputBounds=(x - 0.5, -y - 0.5, x + 0.5, -y + 0.5),
            width=1,
            height=1,
            resampleAlg="bilinear",
            errorThreshold=0,
            warpOptions=["XSCALE=1", "YSCALE=1"],
        )
        result.append(warped.ReadAsArray()[0, 0])
    return np.asarray(result, dtype=np.float32).reshape(1, -1)


def compare(actual, expected, label):
    if actual.dtype != np.float32 or actual.shape != expected.shape:
        raise AssertionError(f"{label}: Float32 source output shape/dtype differs")
    finite = np.isfinite(actual) & np.isfinite(expected)
    if not finite.any():
        raise AssertionError(f"{label}: empty finite comparison")
    np.testing.assert_array_equal(
        np.isfinite(actual), np.isfinite(expected), err_msg=f"{label}: finite mask"
    )
    np.testing.assert_array_equal(actual, expected, err_msg=label)
    return int(finite.sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative", choices=("value", "empty"))
    args = parser.parse_args(argv)
    try:
        import cupy as cp
        from osgeo import gdal
    except ImportError as error:
        print(f"SKIP reference dependency unavailable: {error}", file=sys.stderr)
        return 77
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("The source-field oracle requires pinned GDAL 3.8.4")
    try:
        device = cp.cuda.runtime.getDevice()
        stream = cp.cuda.Stream(non_blocking=True)
    except cp.cuda.runtime.CUDARuntimeError as error:
        print(f"SKIP CUDA unavailable: {error}", file=sys.stderr)
        return 77
    from reference_geometry import source_fields

    gdal.UseExceptions()
    report = []
    for name, field, points in fixtures():
        expected = tent_model(field, points)
        gdal_expected = gdal_samples(gdal, field, points)
        compare(gdal_expected, expected, f"{name}/GDAL/model")
        if args.negative == "value":
            expected.flat[np.flatnonzero(np.isfinite(expected))[0]] += 1
        elif args.negative == "empty":
            expected.fill(np.nan)
        longitude, latitude = np.asarray(points, dtype=np.float64).T
        # Identity CRS and dyadic affine isolate interpolation from projection.
        nodes = np.stack(
            (np.tile(longitude, (2, 1)), np.tile(-latitude, (2, 1)))
        )
        configuration = {
            "source_shape": (1, len(points)),
            "destination": {
                "transform": (-0.5, 1, 0, 0.5, 0, -1),
                "crs": "EPSG:4326",
            },
        }
        for convention, offset in (
            ("pixel_corner", (0.5, 0.5)),
            ("pixel_center", (0.0, 0.0)),
        ):
            registration = {"offset": offset, "step": (1, 1), "convention": convention}
            with stream:
                (actual,) = source_fields(
                    configuration, nodes, registration, (cp.asarray(field),)
                )
                actual = actual.get(stream=stream)
            label = f"{name}/{convention}"
            compared = compare(actual, expected, f"{label}/model")
            compare(actual, gdal_expected, f"{label}/GDAL")
            report.append(
                {"case": label, "queries": len(points), "finite_compared": compared}
            )
    if not report:
        raise AssertionError("No source-field cases ran")
    properties = cp.cuda.runtime.getDeviceProperties(device)
    print(
        json.dumps(
            {
                "passed": True,
                "gdal": gdal.VersionInfo("RELEASE_NAME"),
                "cupy": cp.__version__,
                "numpy": np.__version__,
                "gpu": properties["name"].decode(),
                "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
                "cuda_driver": cp.cuda.runtime.driverGetVersion(),
                "cases": report,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
