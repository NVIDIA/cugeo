# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native sampled-azimuth checks against analytic and PROJ/GDAL models.

Run in the external reference environment under exclusive GPU admission. Optional
scene checks use original input descriptions; no retained geometry is an oracle.
"""

from __future__ import annotations

from affine import Affine

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def compare(actual, expected, *, negative=False, rtol=0, atol=5e-5):
    actual, expected = np.asarray(actual), np.asarray(expected).copy()
    valid = np.isfinite(expected)
    if not valid.any():
        raise AssertionError("Empty comparison population")
    if negative:
        expected.flat[np.flatnonzero(valid)[0]] += np.float32(1)
    np.testing.assert_array_equal(np.isfinite(actual), valid)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
    return int(valid.sum())


def synthetic(negative):
    from cugeo.raster.io.sentinel2 import Sentinel2Product
    from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceGeometryPlan
    from geometry import fields
    from python_tests.surface_geometry_fixtures import dem_file, safe_geometry
    from reference_geometry import convergence, transform

    reports = []
    stream = cp.cuda.Stream(non_blocking=True)
    with tempfile.TemporaryDirectory() as directory:
        safe, _, _ = safe_geometry(directory)
        dem, _, _ = dem_file(directory)
        tile = safe / "GRANULE/G/MTD_TL.xml"
        original = tile.read_text()
        for base in (
            np.float32(161),
            np.float32(0),
            np.float32(180),
            np.nextafter(np.float32(360), np.float32(0)),
        ):
            step = np.float32(0.5)
            # An affine field has an analytic interpolant on either side of a midpoint.
            direction = -1 if base > 359 else 1
            nodes = base + direction * step * np.arange(4, dtype=np.float32)
            root = ET.fromstring(original)
            for element in root.iter():
                if element.tag.rsplit("}", 1)[-1] == "Azimuth":
                    for row in element.iter("VALUES"):
                        row.text = " ".join(str(float(v)) for v in nodes)
                if element.tag.rsplit("}", 1)[-1] == "AZIMUTH_ANGLE":
                    element.text = "100.123456789"
            tile.write_text(ET.tostring(root, encoding="unicode"))
            for row_index in (0, 2, 2.25):
                shape = (1, 15)
                affine = (299985, 10, 0, 4700045 - 40 * row_index, 0, -10)
                with Sentinel2Product(safe) as product:
                    plan = SurfaceGeometryPlan(
                        product, shape=shape, transform=Affine.from_gdal(*affine), epsg=32619, dem=dem
                    )
                with (
                    plan,
                    stream,
                    plan.prepare(maximum_rows=15, stream=stream) as prepared,
                ):
                    output = fields(shape)
                    scratch = cp.empty((1, plan.workspace_bytes(shape)), cp.uint8)
                    prepared.execute(out=output, workspace=scratch, stream=stream)
                    x = cp.asarray((299990 + 10 * np.arange(15))[None], cp.float64)
                    y = cp.full(shape, 4700040 - 40 * row_index, cp.float64)
                    lon, lat = transform(x, y, 32619, 4326)
                    gamma = convergence(lon, lat, 32619).get()
                    u = (np.arange(15)[None] - 1) / 4
                    a = (float(base) + direction * float(step) * u).astype(np.float32)
                    a[(u < 0) | (u > 3) | (row_index > 2)] = np.nan
                    grid = ((a.astype(np.float64) - gamma) % 360).astype(np.float32)
                    relative = (
                        180
                        - np.abs(
                            (a.astype(np.float64) - 100.123456789 + 180) % 360 - 180
                        )
                    ).astype(np.float32)
                    if np.isfinite(a).any():
                        count = compare(
                            output.grid_solar_azimuth.get(), grid, negative=negative
                        )
                        compare(output.relative_azimuth.get(), relative)
                        strided = cp.empty((1, 30), cp.float32)[:, ::2]
                        prepared.relative_azimuth(
                            out=strided, workspace=scratch, band="B04", stream=stream
                        )
                        compare(strided.get(), relative)
                    else:
                        np.testing.assert_array_equal(
                            np.isfinite(output.grid_solar_azimuth.get()), False
                        )
                        np.testing.assert_array_equal(
                            np.isfinite(output.relative_azimuth.get()), False
                        )
                        count = 0
                    reports.append(
                        {
                            "base": float(base),
                            "solar_row": row_index,
                            "finite_pixels": count,
                            "total_pixels": a.size,
                        }
                    )
        root = ET.fromstring(original)
        for element in root.iter("Azimuth"):
            for row in element.iter("VALUES"):
                row.text = "nan nan nan nan"
        tile.write_text(ET.tostring(root, encoding="unicode"))
        with Sentinel2Product(safe) as product:
            plan = SurfaceGeometryPlan(
                product,
                shape=(1, 1),
                transform=Affine.from_gdal(*(299995, 10, 0, 4700045, 0, -10)),
                epsg=32619,
                dem=dem,
            )
        with plan, stream, plan.prepare(maximum_rows=1, stream=stream) as prepared:
            out = fields((1, 1))
            prepared.execute(
                out=out,
                workspace=cp.empty((1, plan.workspace_bytes((1, 1))), cp.uint8),
                stream=stream,
            )
            assert np.isnan(out.grid_solar_azimuth.get()).all()
            assert np.isnan(out.relative_azimuth.get()).all()
            assert np.isfinite(out.solar_zenith.get()).all()
        reports.append({"invalid_azimuth_nodes": True})
    return reports


def physical(configuration, site, negative):
    from geometry import NativeGeometry
    from reference_geometry import destination

    reports = []
    for perturbation in (-0.01, 0.0, 0.01):
        c = copy.deepcopy(configuration)
        d = c["destination"]
        t = d["transform"]
        t[0] += (site[1] - 2) * t[1] + perturbation
        t[3] += (site[0] - 2) * t[5]
        d["width"] = d["height"] = 5
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, NativeGeometry(c, stream=stream) as geometry:
            expected = destination(c)
            actual = geometry.for_band(c["calibration"]["band"])
            compare(
                actual.grid_solar_azimuth[2, 2].get(),
                expected["grid_solar_azimuth"][2, 2].get(),
                negative=negative,
            )
            compare(
                actual.relative_azimuth[2, 2].get(),
                expected["relative_azimuth_deg"][2, 2].get(),
            )
            count = compare(
                actual.grid_solar_azimuth.get(),
                expected["grid_solar_azimuth"].get(),
            )
            compare(
                actual.relative_azimuth.get(),
                expected["relative_azimuth_deg"].get(),
            )
            reports.append(
                {
                    "easting_perturbation_m": perturbation,
                    "finite_pixels": count,
                    "grid_azimuth_at_site": float(
                        actual.grid_solar_azimuth[2, 2].get()
                    ),
                    "expected_at_site": float(
                        expected["grid_solar_azimuth"][2, 2].get()
                    ),
                    "cosine_at_site": float(
                        geometry.terrain(c["calibration"]["band"])[0][2, 2].get()
                    ),
                    "reference_cosine_at_site": float(expected["cosine"][2, 2].get()),
                }
            )
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--site", type=int, nargs=2, metavar=("ROW", "COLUMN"))
    p.add_argument("--report", type=Path, required=True)
    p.add_argument(
        "--negative",
        action="store_true",
        help="Corrupt one independent expected sample",
    )
    p.add_argument("--physical-only", action="store_true")
    a = p.parse_args()
    if bool(a.input) != bool(a.site) or (a.physical_only and not a.input):
        p.error("Scene checks require --input and --site together")
    if a.report.exists():
        p.error("Report must be fresh")
    try:
        global cp
        import cupy as cp
        from osgeo import gdal, osr
    except ImportError as error:
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            print("SKIP CUDA device unavailable", file=sys.stderr)
            return 77
    except cp.cuda.runtime.CUDARuntimeError as error:
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[3] / "cugeo-geometry/tools/gpu_run"),
            "--held",
            "--exclusive",
        ],
        check=True,
    )
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("GDAL 3.8.4 required")
    if (osr.GetPROJVersionMajor(), osr.GetPROJVersionMinor()) != (9, 4):
        raise RuntimeError("PROJ 9.4 required")
    gdal.UseExceptions()
    report = {
        "passed": False,
        "gdal": gdal.VersionInfo("RELEASE_NAME"),
        "proj": [
            osr.GetPROJVersionMajor(),
            osr.GetPROJVersionMinor(),
            osr.GetPROJVersionMicro(),
        ],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_sha256": hashlib.sha256(
            Path(os.environ["CUGEO_RASTER_LIBRARY"]).read_bytes()
        ).hexdigest(),
    }
    try:
        if not a.physical_only:
            report["synthetic"] = synthetic(a.negative)
        if a.input:
            report["input_sha256"] = hashlib.sha256(a.input.read_bytes()).hexdigest()
            report["physical"] = physical(
                json.loads(a.input.read_text()), a.site, a.negative
            )
        report["passed"] = True
    finally:
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
