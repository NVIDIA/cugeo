# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU composition seam controls with real native host plans.

Only device preparation/arrays/stream use host controls. Expected composition
comes from a scalar first-covered-product model. Native sampling, upload
readiness and CUDA release require the independent GPU controls.
"""

import ctypes as ct
import gc
import hashlib
import os
import weakref
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from cugeo.raster.extensions.sentinel2 import _surface_geometry as native_geometry
from cugeo.raster.errors import CugeoRasterError
from python_tests.surface_geometry_fixtures import safe_geometry
from resource_identity import FileIdentities
from surface_resources import OrthometricDem

pytestmark = pytest.mark.skipif(
    os.environ.get("CUGEO_TEST_PRIVATE_SURFACE_LIBRARY") != "1",
    reason="requires private CUGEO_RASTER_LIBRARY and CPU control opt-in",
)


@pytest.fixture
def composition(tmp_path, monkeypatch):
    import geometry

    products, identities = [], {}
    for index in range(3):
        location = tmp_path / str(index)
        location.mkdir()
        product, _, _ = safe_geometry(location)
        tile = product / "GRANULE/G/MTD_TL.xml"
        tree = ET.parse(tile)
        for element in tree.iter():
            name = element.tag.rsplit("}", 1)[-1]
            if name == "ULX":
                element.text = str(300000 + index * 70)
            if name in ("COL_STEP", "ROW_STEP"):
                element.text = str(40 + index * 10)
            if name == "Mean_Viewing_Incidence_Angle":
                band = int(element.attrib["bandId"])
                element.find("ZENITH_ANGLE").text = str(index + band / 8)
                element.find("AZIMUTH_ANGLE").text = str(100 + index + band)
        tree.write(tile)
        products.append(str(product))
        for path in (product / "MTD_MSIL1C.xml", tile):
            identities[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    terrain = tmp_path / "N42W071.hgt"
    terrain.write_bytes(b"\x00\x64" * (1201 * 1201))
    identities[str(terrain)] = hashlib.sha256(terrain.read_bytes()).hexdigest()
    configuration = {
        "l1c": products[0],
        "l1c_neighbors": products[1:],
        "destination": {
            "height": 3,
            "width": 5,
            "transform": (300045, 10, 0, 4700035, 0, -10),
            "crs": "EPSG:32619",
        },
        "geometry": {"resource_sha256": identities, "hgt_cells": [[-71, 42]]},
        "hashes": {"hgt": identities[str(terrain)]},
        "paths": {"dem": str(tmp_path), "hgt": str(terrain)},
    }
    preparations = []

    class Stream(nullcontext):
        def synchronize(self):
            pass

    class Prepared(nullcontext):
        def __init__(self, index):
            super().__init__(self)
            self.index = index

        def close(self):
            pass

        def execute(self, *, out, band, **_):
            for channel, array in enumerate(out._arrays()):
                array.fill(10 * self.index + channel)
                array[:, 3 + 2 * self.index :] = np.nan
            self.relative_azimuth(out=out.relative_azimuth, band=band)

        def relative_azimuth(self, *, out, band, **_):
            out.fill(10 * self.index + 1 + geometry.BANDS.index(band) / 4)
            out[:, 3 + 2 * self.index :] = np.nan

    def prepare(plan, *, maximum_rows, stream, _dem_upload=None):
        index = next(
            i
            for i, product in enumerate(products)
            if any(path.startswith(product + "/") for path in plan.resources)
        )
        preparations.append((plan, _dem_upload))
        return Prepared(index)

    monkeypatch.setattr(geometry, "cp", np)
    monkeypatch.setattr(geometry.SurfaceGeometryPlan, "prepare", prepare)
    return geometry, configuration, preparations, Stream()


def test_adjacent_explicit_owners_preserve_plans_bands_and_independent_results(
    composition,
):
    geometry, configuration, preparations, stream = composition
    inputs = FileIdentities()

    class Resources:
        pass

    class Dem(OrthometricDem):
        def _create_plan(self, library, product, options, output):
            super()._create_plan(library, product, options, output)
            dem_plans.append(output.value)

    dem_plans = []
    surface = Resources()
    surface.dem = Dem(configuration["paths"]["dem"], hgt_cells=[(-71, 42)])
    dem = surface.dem
    surface.upload = SimpleNamespace(nbytes=64)
    references = weakref.ref(inputs), weakref.ref(surface)
    try:
        with (
            geometry.NativeGeometry(
                configuration,
                stream=stream,
                input_resources=inputs,
                surface_resources=surface,
            ) as first,
            geometry.NativeGeometry(
                configuration,
                stream=stream,
                input_resources=inputs,
                surface_resources=surface,
            ) as second,
        ):
            tiles = (first, *first._neighbors, second, *second._neighbors)
            assert len({tile.plan._handle.value for tile in tiles}) == len(tiles)
            assert set(dem_plans) == {tile.plan._handle.value for tile in tiles}
            for tile, (plan, upload) in zip(tiles, preparations, strict=True):
                assert tile._input_resources is inputs
                assert tile._surface_resources is surface
                assert upload is surface.upload
                assert tile.plan is plan
            for index, tile in enumerate(tiles):
                product = index % 3
                np.testing.assert_array_equal(
                    tile.plan.viewing_zenith, product + np.arange(13) / 8
                )
                path_root = [configuration["l1c"], *configuration["l1c_neighbors"]][
                    product
                ]
                assert set(tile.plan.resources) == {
                    path
                    for path in configuration["geometry"]["resource_sha256"]
                    if path.endswith(".hgt") or path.startswith(path_root + "/")
                }
                for other in tiles[index + 1 :]:
                    assert not np.shares_memory(tile.scratch, other.scratch)
            del inputs, surface
            for band in ("B04", "B8A", "B12"):
                result = first.for_band(band)
                expected = np.empty((6, *first.shape), np.float32)
                viewing = np.empty(first.shape, np.float32)
                for y, x in np.ndindex(first.shape):
                    product = next(i for i in range(3) if x + 1 < 3 + 2 * i)
                    expected[:, y, x] = [10 * product + channel for channel in range(6)]
                    expected[1, y, x] += geometry.BANDS.index(band) / 4
                    viewing[y, x] = product + geometry.BANDS.index(band) / 8
                np.testing.assert_array_equal(np.stack(result._arrays()), expected)
                np.testing.assert_array_equal(
                    first.coordinates(band)["view_zenith_deg"], viewing
                )
                separate = second.for_band(band)
                for a, b in zip(result._arrays(), separate._arrays(), strict=True):
                    assert not np.shares_memory(a, b)
                retained = result.relative_azimuth.copy()
                separate.relative_azimuth.fill(-123)
                np.testing.assert_array_equal(result.relative_azimuth, retained)
            assert all(reference() is not None for reference in references)
            dem.close()
            for tile in tiles:
                info = native_geometry._Info(abi_size=ct.sizeof(native_geometry._Info))
                native_geometry._invoke(
                    tile.plan._library.cugeo_raster_surface_geometry_plan_info,
                    tile.plan._handle,
                    ct.byref(info),
                )
                np.testing.assert_array_equal(
                    info.viewing_zenith, tile.plan.viewing_zenith
                )
                assert info.staging_bytes > 0
            returned = first.for_band("B04")
            saved = np.stack(returned._arrays())
        np.testing.assert_array_equal(np.stack(returned._arrays()), saved)
        for tile in tiles:
            assert not tile.plan._handle
    finally:
        dem.close()


def test_standalone_composition_creates_one_shared_identity_owner(composition):
    geometry, configuration, preparations, stream = composition
    with geometry.NativeGeometry(configuration, stream=stream) as owner:
        assert all(
            tile._input_resources is owner._input_resources for tile in owner._neighbors
        )
        assert all(
            tile._surface_resources is None for tile in (owner, *owner._neighbors)
        )
        assert all(upload is None for _, upload in preparations)
        refs = [
            weakref.ref(tile._input_resources) for tile in (owner, *owner._neighbors)
        ]
    del owner
    gc.collect()
    assert all(reference() is None for reference in refs)


@pytest.mark.parametrize("product", [0, 1, 2])
def test_each_product_registration_is_validated_by_its_native_plan(
    composition, product
):
    geometry, configuration, preparations, stream = composition
    root = [configuration["l1c"], *configuration["l1c_neighbors"]][product]
    tile = next(
        path
        for path in configuration["geometry"]["resource_sha256"]
        if path.startswith(root + "/") and path.endswith("MTD_TL.xml")
    )
    tree = ET.parse(tile)
    for element in tree.iter():
        if element.tag.rsplit("}", 1)[-1] == "COL_STEP":
            element.text = "0"
    tree.write(tile)
    with open(tile, "rb") as source:
        configuration["geometry"]["resource_sha256"][tile] = hashlib.file_digest(
            source, "sha256"
        ).hexdigest()
    with pytest.raises(CugeoRasterError) as failure:
        geometry.NativeGeometry(configuration, stream=stream)
    assert failure.value.code == 1
    assert all(not plan._handle for plan, _ in preparations)
