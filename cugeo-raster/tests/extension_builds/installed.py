# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier consumers of an installed extension selection, outside the checkout."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import cugeo.raster as raster
from cugeo.raster.io import sentinel2
from cugeo.raster.extensions import sentinel2 as physical
from cugeo.raster.extensions.sentinel2 import surface_reflectance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected", choices=("true", "false"), required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--test-support", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected = args.selected == "true"
    for module in (raster, sentinel2, physical, surface_reflectance):
        assert Path(module.__file__).resolve().is_relative_to(args.prefix.resolve()), module.__file__
    assert "cupy" not in sys.modules
    assert not any("libcuda.so" in line for line in Path("/proc/self/maps").read_text().splitlines())
    caps = raster.diagnostics.capabilities()
    assert type(caps["extensions"]["sentinel2"]) is bool
    assert caps["extensions"]["sentinel2"] == selected
    names = {"Sentinel2Band", "Sentinel2Reader", "Sentinel2Product", "Sentinel2Radiometry", "Sentinel2SourceOffset", "Sentinel2SourceOffsetState", "Sentinel2Conversion",
             "Sentinel2AssetDescriptor", "Sentinel2AssetKind", "Sentinel2AssetMetadata"}
    assert set(physical.__all__) == {"PhysicalModel"}
    assert all(not hasattr(owner, "PhysicalModel") for owner in (raster, raster.io, sentinel2))
    assert all(getattr(raster.io, name) is getattr(sentinel2, name) for name in names)
    assert all(getattr(raster, name) is getattr(sentinel2, name) for name in names if name not in {"Sentinel2Reader", "Sentinel2AssetDescriptor", "Sentinel2AssetKind", "Sentinel2AssetMetadata"})
    for name in ("cugeo.raster.extensions.sentinel2._catalog", "cugeo.raster.extensions.sentinel2._safe_subdataset", "cugeo.raster.surface_reflectance", "cugeo.raster.extensions.sentinel2.catalog"):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:
            assert error.name == name
        else:
            raise AssertionError(f"unexpected removed module: {name}")
    assert "cupy" not in sys.modules
    from osgeo import gdal
    assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
    gdal.UseExceptions()
    fixture = args.fixtures / "sentinel2_bgr_10m_1001x1001.tif"
    expected = gdal.Open(str(fixture)).ReadAsArray(10, 20, 3, 2)
    assert expected.size > 0
    with raster.open(fixture) as reader:
        output = np.empty(expected.shape, dtype=expected.dtype)
        actual = reader.read(out=output, window=raster.windows.Window(10, 20, 3, 2))
        assert actual is output
        np.testing.assert_array_equal(actual, expected)
    warped = raster.warp_affine(output, raster.Affine.identity(), return_status=True)
    np.testing.assert_array_equal(warped.data, expected)
    np.testing.assert_array_equal(warped.status, 0)
    np.testing.assert_array_equal(warped.validity, True)
    with raster.open(args.fixtures / "jpeg2000/geojp2_u8_c1.jp2") as reader:
        assert reader.width > 0 and reader.height > 0 and reader.count > 0
    product_path = args.fixtures / "sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE"
    with raster.open(product_path) as product:
        assert isinstance(product, sentinel2.Sentinel2Product)
        reader = product.open_band("B02", resolution_metres=10)
    with reader:
        assert (reader.width, reader.height) == (12, 6)
        assert reader.radiometry.conversion == sentinel2.Sentinel2Conversion(0.0001, -0.1)
        reader.refresh()
        assert reader.crs.to_epsg() == 32619
    if selected:
        assert surface_reflectance.correction_workspace_bytes((2, 3)) == 192
    else:
        for operation in (lambda: surface_reflectance.correction_workspace_bytes((2, 3)),
                          lambda: surface_reflectance.RadiativeTerms("B02", *([None] * 6), "native").coefficients(1.0, None, out=(), stream=0),
                          lambda: surface_reflectance.read_sen2cor_lut("absent-resource", band="B02", resolution=10)):
            try:
                operation()
            except raster.UnsupportedError as error:
                assert error.code == 2
            else:
                raise AssertionError("omitted extension returned success")
    sys.path.insert(0, str(args.test_support))
    modules = ["python_tests.test_dataset_properties", "python_tests.test_jpeg2000_mask_sources",
               "python_tests.test_migration_compatibility", "python_tests.test_ordinary_warp",
               "python_tests.test_sentinel2_physical"]
    modules += ["python_tests.test_sentinel2_safe", "python_tests.test_sentinel2_l1b", "python_tests.test_sentinel2_safe_qualifier"]
    suite = unittest.TestLoader().loadTestsFromNames(modules)
    assert suite.countTestCases() > 0

    class Results(unittest.TextTestResult):
        successful = []

        def addSuccess(self, test):
            self.successful.append(test.id())
            super().addSuccess(test)

    result = unittest.TextTestRunner(verbosity=2, resultclass=Results).run(suite)
    assert result.wasSuccessful()
    for name in modules:
        assert any(test.startswith(name + ".") for test in result.successful), f"no executed consumer for {name}"
    args.output.write_text(json.dumps({"selected": selected, "present": caps["extensions"],
        "python": sys.executable, "module_origins": {m.__name__: m.__file__ for m in (raster, sentinel2, surface_reflectance)},
        "independent_gdal": gdal.VersionInfo("RELEASE_NAME"), "core_pixel_comparisons": int(expected.size),
        "tests_run": result.testsRun, "successful": result.successful,
        "skipped": [(str(test), reason) for test, reason in result.skipped]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
