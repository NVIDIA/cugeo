# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand installed core JP2/SAFE pixels and processing omission."""

import json
import os
from pathlib import Path

import numpy as np
from osgeo import gdal
import cugeo.raster as raster
from cugeo.raster.io.sentinel2 import Sentinel2Product

ROOT = Path(__file__).resolve().parents[2]
assert Path(raster.__file__).resolve().is_relative_to(Path(os.environ["CUGEO_RASTER_EXTENSION_PREFIX"]))
selected = os.environ["CUGEO_RASTER_EXTENSION_SELECTED"] == "true"
assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
assert raster.diagnostics.capabilities()["extensions"]["sentinel2"] == selected
product_path = ROOT / "tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE"
if not selected:
    from cugeo.raster.extensions.sentinel2.surface_reflectance import correction_workspace_bytes
    try:
        correction_workspace_bytes((2, 3))
    except raster.UnsupportedError as error:
        assert error.code == 2
    else:
        raise AssertionError("omitted processing returned success")
import cupy as cp

gdal.UseExceptions()
population = 0
paths = [ROOT / "tests/data/jpeg2000/geojp2_u8_c1.jp2"]
for path in paths:
    expected = gdal.Open(str(path)).ReadAsArray()
    if expected.ndim == 3:
        expected = expected[0]
    assert expected.size > 0
    with cp.cuda.Stream(non_blocking=True) as stream, raster.open(path) as reader:
        backing = cp.full((expected.shape[0], expected.shape[1] + 2), 93, dtype=expected.dtype)
        output = backing[:, 1:-1]
        assert reader.read(1, out=output, stream=stream, overview_policy="base") is output
        reader.close()
        np.testing.assert_array_equal(output.get(stream=stream), expected)
        np.testing.assert_array_equal(backing[:, (0, -1)].get(stream=stream), 93)
        population += expected.size
with Sentinel2Product(product_path) as product:
    reader = product.open_band("B02", resolution_metres=10)
path = Path(reader.name)
expected = gdal.Open(str(path)).ReadAsArray()
with reader, cp.cuda.Stream(non_blocking=True) as stream:
    output = cp.empty(expected.shape, dtype=expected.dtype)
    reader.read(1, out=output, stream=stream)
    np.testing.assert_array_equal(output.get(stream=stream), expected)
    population += expected.size
populations = {"standalone_and_spectral": int(population), "groups": 0, "auxiliary": 0}
with Sentinel2Product(ROOT / "tests/data/sentinel2_safe/SUBDATASETS/L2A.SAFE") as product:
    groups = product.subdatasets
    assets = tuple(asset for asset in product.assets if asset.present)
    assert groups and assets
    for asset in assets:
        with product.open_asset(asset.kind, resolution_metres=asset.resolution_metres) as reader:
            expected = gdal.Open(reader.name).ReadAsArray()
            assert expected.size > 0
            with cp.cuda.Stream(non_blocking=True) as stream:
                output = cp.empty(expected.shape, dtype=expected.dtype)
                reader.read(1 if expected.ndim == 2 else None, out=output, stream=stream)
                np.testing.assert_array_equal(output.get(stream=stream), expected)
            populations["auxiliary"] += int(expected.size)
for name in groups:
    expected = gdal.Open(name).ReadAsArray()
    assert expected.size > 0
    with raster.open(name) as reader, cp.cuda.Stream(non_blocking=True) as stream:
        output = cp.empty(expected.shape, dtype=expected.dtype)
        reader.read(out=output, stream=stream)
        np.testing.assert_array_equal(output.get(stream=stream), expected)
        populations["groups"] += int(expected.size)
assert all(count > 0 for count in populations.values())
population = sum(populations.values())
assert population > 0
print(json.dumps({"selected": selected, "pixel_comparisons": int(population), "populations": populations, "gdal": gdal.VersionInfo("RELEASE_NAME"),
                  "device": cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"].decode(),
                  "driver": cp.cuda.runtime.driverGetVersion(), "runtime": cp.cuda.runtime.runtimeGetVersion()}))
