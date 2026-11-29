#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate merge-tier host utility fixtures with GDAL 3.8.4/Rasterio 1.4.3."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import rasterio
from affine import Affine
from osgeo import gdal, osr
from rasterio.warp import aligned_target, transform_bounds


def generate():
    if (gdal.VersionInfo("RELEASE_NAME"), rasterio.__version__, rasterio.__gdal_version__) != (
        "3.8.4", "1.4.3", "3.8.4"
    ):
        raise RuntimeError("requires GDAL 3.8.4 and Rasterio 1.4.3 built against GDAL 3.8.4")
    alignment = []
    for name, transform, width, height, res in [
        ("negative-ties", Affine(10, 0, -15, 0, -10, 25), 3, 2, 10),
        ("anisotropic", Affine(7, 0, -15, 0, -9, 25), 3, 2, [4, 6]),
        ("exact", Affine(10, 0, -20, 0, -10, 30), 3, 2, 10),
        ("decimal", Affine(.1, 0, -.3, 0, -.1, .3), 3, 2, .1),
        ("below-tie", Affine(10, 0, math.nextafter(-20, -math.inf), 0, -10, 30), 3, 2, 10),
        ("above-tie", Affine(10, 0, math.nextafter(-20, math.inf), 0, -10, 30), 3, 2, 10),
    ]:
        result, w, h = aligned_target(transform, width, height, res)
        alignment.append(dict(name=name, transform=transform.to_gdal(), width=width,
                              height=height, resolution=res, expected=result.to_gdal(),
                              expected_width=w, expected_height=h))
    crs = {}
    for code in (4326, 3857, 32631, 32633):
        value = osr.SpatialReference()
        value.ImportFromEPSG(code)
        value.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        crs[code] = value
    envelopes = []
    for source, target, name, bounds, densities in [
        (4326, 32631, "nonlinear", [-2, 35, 9, 65], [0, 1, 21, 4097]),
        (4326, 32631, "point", [3, 50, 3, 50], [0, 1, 21]),
        (4326, 32631, "vertical", [3, 35, 3, 65], [0, 1, 21]),
        (4326, 32631, "horizontal", [-3, 35, 9, 35], [0, 1, 21]),
        (32633, 4326, "inverse-point", [500000, 0, 500000, 0], [2, 21]),
        (32633, 4326, "inverse-line", [500000, 0, 500000, 10000], [2, 21]),
        (32631, 32631, "identity", [-30, -20, 40, 50], [0, 21]),
        (4326, 4326, "geographic-identity", [-2, 35, 9, 65], [2, 21]),
        (4326, 3857, "mercator", [-10, 30, 12, 60], [0, 21]),
        (3857, 4326, "mercator-inverse", [-1000000, 2000000, 500000, 4000000], [2, 21]),
    ]:
        operation = osr.CoordinateTransformation(crs[source], crs[target])
        for density in densities:
            expected = operation.TransformBounds(*bounds, density)
            other = transform_bounds(crs[source].ExportToWkt(), crs[target].ExportToWkt(),
                                     *bounds, densify_pts=density)
            atol = 1e-10 if crs[target].IsGeographic() else 1e-6
            if not all(math.isfinite(a) and abs(a-b) <= atol+1e-12*abs(b)
                       for a, b in zip(expected, other)):
                raise RuntimeError((name, density, expected, other))
            envelopes.append(dict(name=name, source=source, target=target, bounds=bounds,
                                  densify_pts=density, expected=expected, atol=atol))
    return dict(reference=dict(gdal="3.8.4", rasterio="1.4.3", proj=rasterio.__proj_version__,
                               rasterio_source_sha256="201f05dbc7c4739dacb2c78a1cf4e09c0b7265b0a4d16ccbd1753ce4f2af350a"),
                crs={str(k): v.ExportToWkt(["FORMAT=WKT2_2019"]) for k, v in crs.items()},
                alignment=alignment, envelopes=envelopes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "tests/data/grid_utilities.json"
    text = json.dumps(generate(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("grid utility fixtures differ from pinned independent references")
    else:
        path.write_text(text)
    print(f"{path.name}: {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
