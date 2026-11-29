#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate independent point-sampling fixtures with GDAL 3.8.4/Rasterio 1.4.4.

The output directory is disposable qualification evidence, not product data.
Every generation checks independent analytic floor and row-edge values.
Run with the pinned reference interpreter. No product code is imported.
"""

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np


def _check_oracle(root, manifest):
    case = next(c for c in manifest["cases"] if c["name"] == "boundaries")
    expected = np.load(root / "boundaries-float64-expected.npy", allow_pickle=False)
    points = np.load(root / "boundaries-float64-xy.npy", allow_pickle=False)
    below = np.flatnonzero(points[:, 0] == np.nextafter(1., 0.))[0]
    np.testing.assert_equal(int(expected[below, 1]), 193)
    if not case["sha256"]:
        raise AssertionError("missing independent fixture identity")
    for name in ("boundaries", "rotated_boundaries"):
        rows = np.load(root / (name + "-float64-expected.npy"), allow_pickle=False)
        np.testing.assert_equal(int(rows[11, 1]), 0)
        np.testing.assert_equal(int(rows[12, 1]), 0)
        np.testing.assert_equal(int(rows[13, 1]), 159 * 192 + 1)
        np.testing.assert_equal(int(rows[14, 1]), 0)


def _generate(root):
    import rasterio
    from osgeo import gdal, osr
    from affine import Affine

    if (rasterio.__version__, gdal.VersionInfo("RELEASE_NAME")) != ("1.4.4", "3.8.4"):
        raise RuntimeError("requires Rasterio 1.4.4 and native GDAL 3.8.4 bindings")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    width, height = 192, 160
    cases = [
        ("strips", 3, "uint16", [2, .5, 0, 4, -1, 400], ["COMPRESS=NONE", "BLOCKYSIZE=8"], False, 1234),
        ("boundaries", 3, "uint16", [1, 0, 0, 0, 1, 0], ["COMPRESS=NONE", "BLOCKYSIZE=8"], False, 0),
        ("rotated_boundaries", 3, "uint16", [0, -2, 0, 4, 0, 0], ["COMPRESS=NONE", "BLOCKYSIZE=8"], False, None),
        ("tiles", 1, "uint16", [-2, .5, 512, 4, 3, -10], ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=16", "COMPRESS=DEFLATE", "PREDICTOR=2"], False, None),
        ("general_affine", 3, "uint16", [2, .25, 0, .5, -3, 400], ["COMPRESS=NONE", "BLOCKYSIZE=8"], False, None),
        ("jp2_byte", 3, "uint8", [1, 0, 16, 0, -1, 400], [], True, None),
        ("jp2_short", 3, "uint16", [0, -2, 400, 4, 0, 9], [], True, None),
    ]
    for name, declaration in (("above_range", 70000), ("below_range", -1), ("nan", float("nan"))):
        cases.append((name, 3, "uint16", [1, 0, 0, 0, 1, 0],
            ["COMPRESS=NONE", "BLOCKYSIZE=8"], False, declaration))
    manifest = {"reference": {"rasterio": rasterio.__version__, "linked_gdal": rasterio.__gdal_version__,
        "gdal": gdal.VersionInfo("RELEASE_NAME"), "numpy": np.__version__,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, "cases": []}
    for name, bands, dtype, transform, options, jpeg, nodata in cases:
        path = root / (name + (".jp2" if jpeg else ".tif"))
        raw = (np.arange(width * height, dtype=np.uint32).reshape(height, width) + 1)
        pixels = np.stack([(raw + band * 17313).astype(dtype) for band in range(bands)])
        if nodata is not None and np.isfinite(nodata) and 0 <= nodata <= np.iinfo(dtype).max:
            pixels[0, 3, 7] = nodata
        sample_type = gdal.GDT_Byte if dtype == "uint8" else gdal.GDT_UInt16
        memory = gdal.GetDriverByName("MEM").Create("", width, height, bands, sample_type)
        memory.SetGeoTransform(Affine(*transform).to_gdal())
        if jpeg:
            crs = osr.SpatialReference()
            crs.ImportFromEPSG(32631)
            memory.SetProjection(crs.ExportToWkt())
        for band in range(bands):
            memory.GetRasterBand(band + 1).WriteRaster(0, 0, width, height,
                pixels[band].tobytes(), buf_type=sample_type)
            if nodata is not None:
                memory.GetRasterBand(band + 1).SetNoDataValue(nodata)
        driver = gdal.GetDriverByName("JP2OpenJPEG" if jpeg else "GTiff")
        if driver is None:
            raise RuntimeError("missing independent fixture driver")
        output = driver.CreateCopy(str(path), memory, options=(
            ["REVERSIBLE=YES", "QUALITY=100", "YCC=NO", "GMLJP2=NO", "GeoJP2=YES",
             "BLOCKXSIZE=32", "BLOCKYSIZE=32", "RESOLUTIONS=3"] if jpeg else options))
        if output is None:
            raise RuntimeError(f"cannot create {path}")
        if not jpeg:
            output.CreateMaskBand(gdal.GMF_PER_DATASET)
            mask = np.full((height, width), 255, dtype="uint8")
            mask[2, 3] = 0
            output.GetRasterBand(1).GetMaskBand().WriteRaster(0, 0, width, height,
                mask.tobytes(), buf_type=gdal.GDT_Byte)
        output = memory = None
        rng = np.random.default_rng(573)
        columns = np.r_[.5, 7.5, 3.5, 191.5, -.5, 192., 1., np.nextafter(1., 0.),
            np.nextafter(1., 2.), 0., np.nextafter(0., -1.), .5, .5, .5, .5,
            rng.integers(0, width, 4498) + .5]
        rows = np.r_[.5, 3.5, 2.5, 159.5, .5, 1., 1., 1., 1., 0., .5,
            -.5, 160., np.nextafter(160., 0.), np.nextafter(0., -1.),
            rng.integers(0, height, 4498) + .5]
        if transform[2] != 0 or transform[5] != 0:
            # Zero-translation power-of-two maps preserve row nextafter inputs.
            rows[13:15] = 159.5, -.5
        if name == "general_affine":
            # Inexact inverses test interiors separately from exact floor boundaries.
            columns[:15] = [.5, 7.5, 3.5, 191.5, -.5, 192.5, 1.5, 2.5, 3.5, .5, -.5, .5, .5, .5, .5]
            rows[:15] = [.5, 3.5, 2.5, 159.5, .5, 1.5, 1.5, 1.5, 1.5, .5, .5, -.5, 160.5, 159.5, -.5]
        columns[40:60] = columns[10]
        rows[40:60] = rows[10]
        a, b, c, d, e, f = transform
        xy = np.column_stack((a * columns + b * rows + c, d * columns + e * rows + f))
        # Nonfinite cases have an analytic fill oracle, separate from reference casts.
        xy = np.concatenate((xy, [[np.nan, 1], [1, np.inf], [-np.inf, 1], [1e300, -1e300]]))
        selection = [bands, 1, bands] if bands > 1 else [1, 1]
        item = {"name": name, "path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bands": bands, "dtype": dtype, "indexes": selection,
            "nodata_declaration": "NaN" if nodata is not None and np.isnan(nodata) else nodata, "inputs": []}
        if Path(str(path) + ".aux.xml").exists():
            raise RuntimeError(f"fixture must be self-contained: {path}")
        reopened = gdal.Open(str(path))
        if reopened is None or reopened.GetGeoTransform(can_return_null=True) is None:
            raise RuntimeError(f"sampling fixture has no stored affine: {path}")
        reopened = None
        with warnings.catch_warnings(), rasterio.Env(GDAL_PAM_ENABLED="NO"):
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            with rasterio.open(path) as dataset:
                np.testing.assert_array_equal(dataset.read(), pixels)
                item["effective_nodata"] = dataset.nodatavals[0]
                fill = dataset.nodatavals[0] if dataset.nodatavals[0] is not None else 0
                for coordinate_type in ("float32", "float64"):
                    with np.errstate(over="ignore"):
                        points = xy.astype(coordinate_type)
                    finite = np.isfinite(points).all(axis=1)
                    expected = np.full((len(points), len(selection)), fill, dtype=dtype)
                    expected[finite] = np.asarray(list(dataset.sample(points[finite], indexes=selection)))
                    expected_all = np.full((len(points), bands), fill, dtype=dtype)
                    expected_all[finite] = np.asarray(list(dataset.sample(points[finite])))
                    prefix = name + "-" + coordinate_type
                    np.save(root / (prefix + "-xy.npy"), points, allow_pickle=False)
                    np.save(root / (prefix + "-expected.npy"), expected, allow_pickle=False)
                    np.save(root / (prefix + "-all.npy"), expected_all, allow_pickle=False)
                    with warnings.catch_warnings(record=True) as observed:
                        warnings.simplefilter("always")
                        try:
                            list(dataset.sample(points[~finite], indexes=selection))
                            cast = {"result": "returned"}
                        except Exception as error:
                            cast = {"error": type(error).__name__}
                    cast["warnings"] = [type(w.message).__name__ for w in observed]
                    item["inputs"].append({"prefix": prefix, "nonfinite_reference": cast})
        manifest["cases"].append(item)
    _check_oracle(root, manifest)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(root):
    from osgeo import gdal

    previous = gdal.GetConfigOption("GDAL_PAM_ENABLED")
    try:
        gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
        return _generate(root)
    finally:
        gdal.SetConfigOption("GDAL_PAM_ENABLED", previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
