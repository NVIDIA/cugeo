# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native preparation against GDAL georeferencing, ndimage and runtime PROJ."""

from __future__ import annotations

from affine import Affine

import ctypes as ct
import math
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from cugeo.raster import CugeoRasterError, UnsupportedError
from cugeo.raster.io.sentinel2 import Sentinel2Product
from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceGeometryFields, SurfaceGeometryPlan
from cugeo.raster._ffi.errors import ErrorCode
from cugeo.raster.errors import ResourceLimitError
from python_tests.surface_geometry_fixtures import dem_file, safe_geometry, nodal_viewing, angular_hat, utm_lonlat


class Factors(ct.Structure):
    _fields_ = [
        (name, ct.c_double)
        for name in (
            "meridional_scale",
            "parallel_scale",
            "areal_scale",
            "angular_distortion",
            "meridian_parallel_angle",
            "meridian_convergence",
            "tissot_semimajor",
            "tissot_semiminor",
            "dx_dlam",
            "dx_dphi",
            "dy_dlam",
            "dy_dphi",
        )
    ]


class ProjCoordinate(ct.Structure):
    _fields_ = [("values", ct.c_double * 4)]


def convergence(longitude, latitude, zone, south=False):
    """Independent linked PROJ factors, rather than a convergence approximation."""
    lib = ct.CDLL("libproj.so")
    lib.proj_create.argtypes = [ct.c_void_p, ct.c_char_p]
    lib.proj_create.restype = ct.c_void_p
    lib.proj_factors.argtypes = [ct.c_void_p, ProjCoordinate]
    lib.proj_factors.restype = Factors
    lib.proj_destroy.argtypes = [ct.c_void_p]
    p = lib.proj_create(
        None,
        f"+proj=utm +zone={zone} {'+south' if south else ''} +ellps=WGS84".encode(),
    )
    if not p:
        raise RuntimeError("PROJ oracle could not create UTM")
    try:
        return (
            np.array(
                [
                    lib.proj_factors(
                        p,
                        ProjCoordinate(
                            (ct.c_double * 4)(np.deg2rad(x), np.deg2rad(y), 0, 0)
                        ),
                    ).meridian_convergence
                    for x, y in zip(longitude.flat, latitude.flat)
                ]
            ).reshape(longitude.shape)
            * 180
            / np.pi
        )
    finally:
        lib.proj_destroy(p)


class ViewingPolicyTests(unittest.TestCase):
    """Host admission for the explicit public viewing policy; no native loading."""

    def test_explicit_physical_detector_and_mean_default(self):
        from cugeo.raster.extensions.sentinel2._surface_geometry import _viewing_options

        self.assertEqual(_viewing_options("mean", None), (0, 0))
        for detector in range(1, 13):
            self.assertEqual(_viewing_options("nodal", np.int64(detector)), (1, detector))

    def test_invalid_policy_is_not_detector_or_mean_fallback(self):
        for policy, detector in (("mean", 8), ("nodal", None), ("nodal", True),
                                 ("nodal", 0), ("nodal", 13), ("nodal", "8"),
                                 ("nodal", 8.5), ("unknown", 8)):
            with self.subTest(policy=policy, detector=detector), self.assertRaises(ValueError):
                SurfaceGeometryPlan(None, shape=(1, 1), transform=Affine.identity(),
                                    epsg=32619, dem="unused.tif", viewing=policy, detector=detector)


@unittest.skipUnless(
    os.environ.get("CUGEO_RASTER_RUN_SURFACE_REFLECTANCE") == "1",
    "requires CUDA and native geometry build",
)
class SurfaceGeometryCudaTests(unittest.TestCase):
    def setUp(self):
        import cupy as cp

        self.cp = cp
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.safe, self.z, self.a = safe_geometry(self.temp.name)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.shape = (9, 13)
        self.affine = (299995, 10, 0, 4700045, 0, -10)

    def fields(self, shape=None, *, strided=False):
        cp = self.cp
        shape = shape or self.shape
        with self.stream:
            arrays = [
                cp.empty((shape[0], shape[1] * 2), cp.float32)[:, ::2]
                if strided
                else cp.empty(shape, cp.float32)
                for _ in range(6)
            ]
        return SurfaceGeometryFields(*arrays)

    def execute(self, *, point=False, mode="bilinear", void=False):
        path, dem, affine = dem_file(self.temp.name, point=point, void=void)
        with Sentinel2Product(self.safe) as product:
            plan = SurfaceGeometryPlan(
                product,
                shape=self.shape,
                transform=Affine.from_gdal(*self.affine),
                epsg=32619,
                dem=path,
                interpolation=mode,
            )
        self.addCleanup(plan.close)
        with self.stream:
            scratch = self.cp.empty(
                (1, plan.workspace_bytes(self.shape)), self.cp.uint8
            )
            prepared = plan.prepare(
                maximum_rows=np.prod(self.shape).item(), stream=self.stream
            )
            output = self.fields(strided=True)
            prepared.execute(out=output, workspace=scratch, stream=self.stream)
        self.addCleanup(prepared.close)
        return plan, prepared, scratch, output, dem, affine

    def test_native_complete_tuples_and_proven_selection_reuse(self):
        """On demand: independent field invalidity, precedence and Int32 strides."""
        from cugeo.raster.extensions.sentinel2.surface_reflectance import compose_surface_geometry

        cp, shape = self.cp, (3, 9)
        for channel in range(7):
            for order in ((0, 1, 2), (0, 2, 1)):
                with self.subTest(channel=channel, order=order), self.stream:
                    host = np.array([[np.full(shape, 10*p+k, np.float32) for k in range(7)]
                                     for p in order])
                    host[0, channel, :, 1:7] = np.nan
                    host[1, (channel+1) % 7, :, 4:7] = np.nan
                    host[:, channel, :, 8] = np.nan
                    expected = np.full((7, *shape), np.nan, np.float32)
                    selection = np.full(shape, -1, np.int32)
                    for at in np.ndindex(shape):
                        for index, fields in enumerate(host):
                            row = fields[(slice(None), *at)]
                            if all(np.isfinite(v) for v in row):
                                expected[(slice(None), *at)] = row
                                selection[at] = index
                                break
                    output = tuple(cp.empty((3, 18), cp.float32)[:, ::2] for _ in range(7))
                    selected = cp.empty((3, 18), cp.int32)[:, ::2]
                    for index, fields in enumerate(host):
                        compose_surface_geometry(tuple(cp.asarray(v) for v in fields), out=output,
                                                 selection=selected, product_index=index, stream=self.stream)
                    np.testing.assert_array_equal(selected.get(), selection)
                    for actual, wanted in zip(output, expected, strict=True):
                        np.testing.assert_array_equal(actual.get(), wanted)
                    pair = tuple(cp.empty(shape, cp.float32) for _ in range(2))
                    wanted = np.full((2, *shape), np.nan, np.float32)
                    for index, product in enumerate(order):
                        values = (100+product, 200+product)
                        compose_surface_geometry(tuple(cp.full((1, 1), v, cp.float32) for v in values),
                                                 out=pair, selection=selected, product_index=index,
                                                 reuse=True, stream=self.stream)
                        wanted[:, selection == index] = np.array(values)[:, None]
                    for actual, value in zip(pair, wanted, strict=True):
                        np.testing.assert_array_equal(actual.get(), value)

    def test_mean_default_ignores_unused_malformed_detector_grids(self):
        """On demand: explicit mean and default preserve the mean model exactly."""
        dem, _, _ = dem_file(self.temp.name)
        shape = (2, 3)
        results = []
        for policy in ({}, {"viewing": "mean"}):
            with Sentinel2Product(self.safe) as product, SurfaceGeometryPlan(
                product, shape=shape, transform=Affine.from_gdal(300000, 10, 0, 4700040, 0, -10),
                epsg=32619, dem=dem, **policy,
            ) as plan, self.stream, plan.prepare(maximum_rows=6, stream=self.stream) as prepared:
                output = SurfaceGeometryFields(*(self.cp.empty(shape, self.cp.float32) for _ in range(6)))
                scratch = self.cp.empty((1, plan.workspace_bytes(shape)), self.cp.uint8)
                prepared.execute(out=output, workspace=scratch, band="B04", stream=self.stream)
                results.append(tuple(a.get() for a in output._arrays()))
            nodal_viewing(self.safe, [(3, 8, [[91, 91], [91, 91]], [[1, 2], [3, 4]],
                                      (40, 40), (40, 40))])
        for default, explicit in zip(*results, strict=True):
            np.testing.assert_array_equal(default, explicit)
        with Sentinel2Product(self.safe) as product, self.assertRaises(CugeoRasterError) as failure:
            SurfaceGeometryPlan(product, shape=shape, transform=Affine.from_gdal(300000, 10, 0, 4700040, 0, -10),
                                epsg=32619, dem=dem, viewing="nodal", detector=8)
        self.assertEqual(failure.exception.code, ErrorCode.INVALID_ARGUMENT)

    def test_detector_nodal_independent_components_and_periodic_azimuth(self):
        """On demand: selected detector, all band IDs, component grids and strict holes."""
        import math

        shape = (4, 13)
        affine = Affine.from_gdal(299995, 10, 0, 4700045, 0, -10)
        zenith = np.array([[2, np.nan, 4], [4, 5, 6]], np.float32)
        azimuth = np.array([[359, 1, 3], [358, 2, 4], [357, 3, 5]], np.float32)
        entries = []
        for band in range(12):
            for detector in (7, 8):
                z = zenith + band * .5 if detector == 8 else np.full_like(zenith, 12 + band * .5)
                a = (azimuth + band * .5) % 360 if detector == 8 else np.full_like(azimuth, 130 + band * .5)
                step = {0: 80, 8: 20}.get(band, 40)
                entries.append((band, detector, z, a, (step, 30), (60, 20)))
        nodal_viewing(self.safe, list(reversed(entries)))
        dem, _, _ = dem_file(self.temp.name)
        with Sentinel2Product(self.safe) as product:
            plan = SurfaceGeometryPlan(product, shape=shape, transform=affine, epsg=32619,
                                       dem=dem, viewing="nodal", detector=8)
        with self.stream:
            prepared = plan.prepare(maximum_rows=int(np.prod(shape)), stream=self.stream)
            scratch = self.cp.empty((1, plan.workspace_bytes(shape)), self.cp.uint8)
        plan.close()
        retained = []
        with prepared, self.stream:
            for band in range(13):
                expected = np.full((2, *shape), np.nan, np.float32)
                for row, col in np.ndindex(shape):
                    if band == 12:
                        continue
                    z = angular_hat(zenith + band * .5, col * 10 / {0: 80, 8: 20}.get(band, 40), row / 3)
                    a = angular_hat((azimuth + band * .5) % 360, col / 6, row / 2, periodic=True)
                    if math.isfinite(z) and math.isfinite(a):
                        expected[0, row, col] = z
                        solar = angular_hat(self.a, col / 4, row / 4)
                        expected[1, row, col] = 180 - abs(math.remainder(solar - a, 360))
                output = tuple(self.cp.empty((shape[0], shape[1]*2), self.cp.float32)[:, ::2]
                               for _ in range(2))
                name = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")[band]
                prepared.viewing(out=output, workspace=scratch, band=name, stream=self.stream)
                for actual, wanted in zip(output, expected, strict=True):
                    np.testing.assert_array_equal(np.isfinite(actual.get()), np.isfinite(wanted))
                    np.testing.assert_allclose(actual.get(), wanted, rtol=0, atol=5e-5)
                full = self.fields(shape)
                prepared.execute(out=full, workspace=scratch, band=name, stream=self.stream)
                np.testing.assert_allclose(full.relative_azimuth.get(), expected[1], rtol=0, atol=5e-5)
                prepared.relative_azimuth(out=full.relative_azimuth, workspace=scratch, band=name, stream=self.stream)
                np.testing.assert_allclose(full.relative_azimuth.get(), expected[1], rtol=0, atol=5e-5)
                # Nonzero windows preserve registration and both output strides.
                prepared.viewing(out=tuple(a[1:, 2:] for a in output), workspace=scratch,
                                 origin=(2, 1), band=name, stream=self.stream)
                for actual, wanted in zip(output, expected, strict=True):
                    np.testing.assert_allclose(actual.get(), wanted, rtol=0, atol=5e-5)
                retained.extend((a, a.get()) for a in output)
        prepared.close()
        for array, expected in retained:
            np.testing.assert_array_equal(array.get(), expected)

    def test_detector_nodal_cancelling_vectors_and_source_illumination(self):
        """On demand: undefined viewing cannot invalidate solar-only calibration."""
        nodal_viewing(self.safe, [(3, 8, [[2, 2], [2, 2]], [[0, 180], [0, 180]],
                                  (40, 40), (40, 40))])
        dem, _, _ = dem_file(self.temp.name)
        with Sentinel2Product(self.safe) as product:
            plan = SurfaceGeometryPlan(product, shape=(1, 3),
                transform=Affine.from_gdal(299990, 20, 0, 4700050, 0, -20), epsg=32619,
                dem=dem, viewing="nodal", detector=8)
        with plan, self.stream, plan.prepare(maximum_rows=3, stream=self.stream) as prepared:
            out = tuple(self.cp.empty((1, 3), self.cp.float32) for _ in range(2))
            scratch = self.cp.empty((1, plan.workspace_bytes((1, 3))), self.cp.uint8)
            prepared.viewing(out=out, workspace=scratch, band="B04", stream=self.stream)
            np.testing.assert_array_equal(np.isfinite(out[0].get()), [[True, False, True]])
            np.testing.assert_array_equal(np.isfinite(out[1].get()), [[True, False, True]])
            lon, lat = (self.cp.asarray(a) for a in utm_lonlat(
                np.array([[300000.25, 300020.25, 300040.25]]), np.full((1, 3), 4700039.75)))
            illumination = self.cp.empty((1, 3), self.cp.float32)
            prepared.sample_registered_illumination(lon, lat, offset=(.5, .5), step=(1, 1),
                convention="pixel_corner", out=illumination, workspace=scratch, stream=self.stream)
            np.testing.assert_allclose(illumination.get(),
                                      1.03*np.cos(np.deg2rad([[20.09375, 25.09375, 30.09375]])), rtol=0, atol=2e-7)

    def test_sampled_azimuth_cells_before_consumers(self):
        """On demand: analytic solar cells, edges and both angular consumers."""
        from osgeo import osr

        tile = self.safe / "GRANULE/G/MTD_TL.xml"
        original = tile.read_text()
        shape = (1, 28)
        affine = (299992.5, 5, 0, 4700042.5, 0, -5)
        dem, _, _ = dem_file(self.temp.name)
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for crs in (source, target):
            crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        x = 299995 + 5 * np.arange(shape[1], dtype=np.float64)
        lonlat = np.asarray(
            osr.CoordinateTransformation(source, target).TransformPoints(
                np.column_stack((x, np.full(x.shape, 4700040)))
            )
        )[:, :2]
        gamma = convergence(lonlat[:, 0], lonlat[:, 1], 19)[None]
        u = (np.arange(shape[1])[None] - 1) / 8
        for base in (161, 0, 180, np.nextafter(np.float32(360), np.float32(0))):
            with self.subTest(base=base):
                direction = -1 if base > 359 else 1
                nodes = np.float32(base) + direction * np.float32(0.5) * np.arange(4)
                root = ET.fromstring(original)
                for element in root.iter():
                    if element.tag.rsplit("}", 1)[-1] == "Azimuth":
                        for row in element.iter("VALUES"):
                            row.text = " ".join(str(float(value)) for value in nodes)
                    if element.tag.rsplit("}", 1)[-1] == "AZIMUTH_ANGLE":
                        element.text = "100.123456789"
                tile.write_text(ET.tostring(root, encoding="unicode"))
                sampled = (float(base) + direction * 0.5 * u).astype(np.float32)
                sampled[(u < 0) | (u > 3)] = np.nan
                grid = ((sampled.astype(np.float64) - gamma) % 360).astype(np.float32)
                relative = (
                    180 - np.abs((sampled.astype(np.float64) - 100.123456789 + 180) % 360 - 180)
                ).astype(np.float32)
                with Sentinel2Product(self.safe) as product:
                    plan = SurfaceGeometryPlan(
                        product, shape=shape, transform=Affine.from_gdal(*affine),
                        epsg=32619, dem=dem,
                    )
                with (
                    plan, self.stream,
                    plan.prepare(maximum_rows=int(np.prod(shape)), stream=self.stream) as prepared,
                ):
                    output = self.fields(shape, strided=True)
                    scratch = self.cp.empty((1, plan.workspace_bytes(shape)), self.cp.uint8)
                    prepared.execute(out=output, workspace=scratch, stream=self.stream)
                    for actual, expected in (
                        (output.grid_solar_azimuth.get(), grid),
                        (output.relative_azimuth.get(), relative),
                    ):
                        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-5)
                    prepared.relative_azimuth(
                        out=output.relative_azimuth, workspace=scratch,
                        band="B04", stream=self.stream,
                    )
                    actual = output.relative_azimuth.get()
                    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(relative))
                    np.testing.assert_allclose(actual, relative, rtol=0, atol=5e-5)

    def test_float32_solar_nodes_against_ndimage(self):
        """On demand: rounded solar fields feed azimuth and illumination consumers."""
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        cp = self.cp
        rng = np.random.default_rng(1703)
        zenith = rng.uniform(15, 65, (3, 4)).astype(np.float32)
        azimuth = rng.uniform(75, 270, (3, 4)).astype(np.float32)
        tile = self.safe / "GRANULE/G/MTD_TL.xml"
        document = ET.parse(tile)
        for element in document.iter():
            name = element.tag.rsplit("}", 1)[-1]
            if name in ("Zenith", "Azimuth"):
                values = zenith if name == "Zenith" else azimuth
                for row, data in zip(element.iter("VALUES"), values):
                    row.text = " ".join(str(float(v)) for v in data)
        document.write(tile)
        path, _, _ = dem_file(self.temp.name)
        shape = (7, 9)
        affine = (299993.5, 13, 0, 4700046.5, 0, -13)
        y, x = np.indices(shape, dtype=np.float64)
        coordinates = np.array([y * 13 / 40, x * 13 / 40])
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for crs in (source, target):
            crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ll = np.asarray(
            osr.CoordinateTransformation(source, target).TransformPoints(
                np.column_stack(((300000 + x * 13).ravel(), (4700040 - y * 13).ravel()))
            )
        )
        gamma = convergence(ll[:, 0].reshape(shape), ll[:, 1].reshape(shape), 19)
        with (
            Sentinel2Product(self.safe) as product,
            self.stream,
            SurfaceGeometryPlan(
                product, shape=shape, transform=Affine.from_gdal(*affine), epsg=32619, dem=path
            ) as plan,
            plan.prepare(maximum_rows=int(np.prod(shape)), stream=self.stream) as prepared,
        ):
            z, a = (
                map_coordinates(
                    cp.asarray(data), cp.asarray(coordinates), order=1,
                    prefilter=False, mode="constant", cval=cp.nan,
                ).get(stream=self.stream)
                for data in (zenith, azimuth)
            )
            output = self.fields(shape, strided=True)
            scratch = cp.empty((1, plan.workspace_bytes(shape)), cp.uint8)
            prepared.execute(out=output, workspace=scratch, stream=self.stream)
            np.testing.assert_allclose(output.solar_zenith.get(), z, rtol=0, atol=4e-6)
            relative = (180 - np.abs((a.astype(np.float64) - 103 + 180) % 360 - 180)).astype(np.float32)
            grid = ((a.astype(np.float64) - gamma) % 360).astype(np.float32)
            np.testing.assert_allclose(output.relative_azimuth.get(), relative, rtol=0, atol=5e-5)
            np.testing.assert_allclose(output.grid_solar_azimuth.get(), grid, rtol=0, atol=2e-5)
            np.testing.assert_allclose(
                output.illumination.get(),
                1.03 * np.cos(np.deg2rad(z.astype(np.float64))), rtol=0, atol=7e-8,
            )
            prepared.relative_azimuth(
                out=output.relative_azimuth, workspace=scratch, band="B04", stream=self.stream,
            )
            np.testing.assert_allclose(output.relative_azimuth.get(), relative, rtol=0, atol=5e-5)

    def test_float32_terrain_illumination_against_ndimage(self):
        """On demand: central/Horn Float32 fields, edges and invalid contributors."""
        from cupyx.scipy.ndimage import convolve
        from cugeo.raster.extensions.sentinel2.surface_reflectance import terrain_illumination

        cp = self.cp
        rng = np.random.default_rng(1707)
        shape = (9, 13)
        elevation = rng.uniform(1000, 1100, shape).astype(np.float32)
        sun = rng.uniform(0, 70, shape).astype(np.float32)
        azimuth = rng.uniform(0, 360, shape).astype(np.float32)
        for gradient, overflow in (
            (gradient, overflow)
            for gradient in ("central", "horn")
            for overflow in (False, True)
        ):
            for invalid in (False, True):
                with self.subTest(gradient=gradient, invalid=invalid, overflow=overflow), self.stream:
                    heights = elevation.copy()
                    angles = sun.copy()
                    bearings = azimuth.copy()
                    if overflow:
                        heights.fill(0)
                        heights[:, shape[1] // 2 :] = 1e21
                        angles.fill(30)
                        bearings.fill(90)
                    if invalid:
                        heights[4, 5] = np.nan
                        angles[0, :4] = (-1, 71, np.nan, np.inf)
                        bearings[1, 0] = np.nan
                    inputs = tuple(cp.asarray(v) for v in (heights, angles, bearings))
                    h, z, a = inputs
                    if gradient == "central":
                        dy, dx = cp.gradient(h, 20, 20)
                    else:
                        dx = convolve(h, cp.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], cp.float32), mode="nearest") / 160
                        dy = convolve(h, cp.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], cp.float32), mode="nearest") / 160
                    norm = cp.sqrt(1 + dx * dx + dy * dy)
                    radians = cp.deg2rad(z)
                    bearing = cp.deg2rad(a)
                    dot = (cp.cos(radians) - cp.sin(radians) * (dx * cp.sin(bearing) - dy * cp.cos(bearing))) / norm
                    valid = cp.isfinite(z) & (z >= 0) & (z <= 70) & cp.isfinite(a) & cp.isfinite(dot)
                    expected = (cp.where(valid, cp.maximum(0, dot), cp.nan), cp.where(valid, (1 + 1 / norm) / 2, cp.nan))
                    if overflow:
                        overflowed = cp.isinf(norm) & valid
                        self.assertTrue(bool(cp.any(overflowed)))
                        np.testing.assert_array_equal(expected[0][overflowed].get(), 0)
                        np.testing.assert_array_equal(expected[1][overflowed].get(), 0.5)
                    out = tuple(cp.empty((shape[0], shape[1] * 2), cp.float32)[:, ::2] for _ in range(2))
                    terrain_illumination(*inputs, pixel_spacing_m=(20, 20), gradient=gradient, out=out, stream=self.stream)
                    for actual, reference in zip(out, expected):
                        np.testing.assert_array_equal(np.isnan(actual.get()), np.isnan(reference.get()))
                        np.testing.assert_allclose(actual.get(), reference.get(), rtol=3e-6, atol=2e-7, equal_nan=True)

    def test_source_coefficients_gdal_reference_and_windows(self):
        from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceFieldSampler
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        cp = self.cp
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for crs in (source, target):
            crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        forward = osr.CoordinateTransformation(source, target)
        inverse = osr.CoordinateTransformation(target, source)
        yy, xx = np.mgrid[:3, :4]
        ll = np.asarray(
            forward.TransformPoints(
                np.column_stack(
                    ((300000 + xx * 40).ravel(), (4700040 - yy * 40).ravel())
                )
            )
        )[:, :2].reshape(3, 4, 2)
        y, x = np.mgrid[:11, :15]
        host = [
            (0.01 + x * 0.0003 + y * 0.0002).astype(np.float32),
            (0.7 + x * 0.001 + y * 0.0005).astype(np.float32),
            (0.1 + y * 0.002 + x * 0.0001).astype(np.float32),
        ]
        host[2][5, 5] = np.nan
        shape = (5, 7)
        with (
            self.stream,
            SurfaceFieldSampler(
                shape=(11, 15), transform=Affine.from_gdal(*self.affine), epsg=32619, maximum_rows=35
            ) as sampler,
        ):
            lon = cp.asarray(ll[:, :, 0])
            lat = cp.asarray(ll[:, :, 1])
            fields = tuple(cp.asarray(v) for v in host)
            out = tuple(cp.empty((5, 14), cp.float32)[:, ::2] for _ in range(3))
            scratch = cp.empty((1, sampler.workspace_bytes(shape)), cp.uint8)
            args = {
                "offset": (-0.65, -0.85),
                "step": (4, 4),
                "convention": "pixel_corner",
                "workspace": scratch,
                "stream": self.stream,
            }
            sampler.sample(lon, lat, fields, out=out, **args)
            y, x = cp.indices(shape, dtype=cp.float64)
            positions = cp.asarray([(y + 1.35) / 4, (x + 1.15) / 4])
            dense = tuple(
                map_coordinates(
                    v, positions, order=1, prefilter=False, mode="constant", cval=cp.nan
                ).get()
                for v in (lon, lat)
            )
            xy = np.asarray(
                inverse.TransformPoints(
                    np.column_stack((dense[0].ravel(), dense[1].ravel()))
                )
            )[:, :2].reshape(*shape, 2)
            indices = cp.asarray(
                [
                    (xy[:, :, 1] - self.affine[3]) / self.affine[5] - 0.5,
                    (xy[:, :, 0] - self.affine[0]) / self.affine[1] - 0.5,
                ]
            )
            for actual, data in zip(out, fields):
                expected = map_coordinates(
                    data,
                    indices,
                    order=1,
                    prefilter=False,
                    mode="constant",
                    cval=cp.nan,
                ).get()
                np.testing.assert_allclose(
                    actual.get(), expected, rtol=0, atol=2e-7, equal_nan=True
                )
            window = tuple(cp.empty((2, 3), cp.float32) for _ in range(3))
            sampler.sample(lon, lat, fields, out=window, origin=(2, 1), **args)
            for whole, part in zip(out, window):
                np.testing.assert_array_equal(whole.get()[1:3, 2:5], part.get())
            with self.assertRaises(UnsupportedError):
                sampler.sample(lon.astype(cp.float32), lat, fields, out=out, **args)
            for change, error, code in (
                ({"workspace": cp.empty((1, 8), cp.uint8)}, CugeoRasterError, 3),
                ({"stream": -1}, ValueError, None),
            ):
                with self.assertRaises(error) as failure:
                    sampler.sample(lon, lat, fields, **(dict(args, out=out) | change))
                if code is not None:
                    self.assertEqual(failure.exception.code, code)

    def test_source_coefficients_reject_projection_outside_utm_domain(self):
        from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceFieldSampler
        from osgeo import osr

        cp = self.cp
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(4326)
        target.ImportFromEPSG(32619)
        for crs in (source, target):
            crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        projected = np.asarray(
            osr.CoordinateTransformation(source, target).TransformPoints(
                [(-69, 0), (21, 0)]
            )
        )[:, :2]
        self.assertTrue(np.isfinite(projected[0]).all())
        self.assertFalse(np.isfinite(projected[1]).any())
        for shape in ((3, 3), (1, 1)):
            with (
                self.subTest(shape=shape),
                self.stream,
                SurfaceFieldSampler(
                    shape=shape,
                    transform=Affine.from_gdal(*(500000 - shape[1] * 5, 10, 0, shape[0] * 5, 0, -10)),
                    epsg=32619,
                    maximum_rows=2,
                ) as sampler,
            ):
                fields = tuple(cp.full(shape, v, cp.float32) for v in (0.1, 0.7, 0.2))
                output = tuple(cp.empty((1, 2), cp.float32) for _ in fields)
                scratch = cp.empty((1, sampler.workspace_bytes((1, 2))), cp.uint8)
                sampler.sample(
                    cp.asarray([[-69.0, 21.0]], dtype=cp.float64),
                    cp.asarray([[0.0, 0.0]], dtype=cp.float64),
                    fields,
                    offset=(0.5, 0.5),
                    step=(1, 1),
                    convention="pixel_corner",
                    out=output,
                    workspace=scratch,
                    stream=self.stream,
                )
                for actual, value in zip(output, (0.1, 0.7, 0.2)):
                    np.testing.assert_allclose(
                        actual.get(), [[value, np.nan]], rtol=3e-6, equal_nan=True
                    )

    def test_acquisition_solar_illumination_gdal_reference(self):
        from cugeo.raster.extensions.sentinel2.surface_reflectance import (
            source_illumination,
            source_illumination_workspace_bytes,
        )
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        cp = self.cp
        y, x = np.mgrid[:3, :4]
        longitude = -105 + x * 0.01 + y * 0.002
        latitude = 40 + y * 0.01
        height = 1500 + x * 20 + y * 10
        src, dst = osr.SpatialReference(), osr.SpatialReference()
        src.ImportFromEPSG(4979)
        dst.ImportFromEPSG(4978)
        for reference in (src, dst):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        operation = osr.CoordinateTransformation(src, dst)
        points = np.column_stack((longitude.ravel(), latitude.ravel(), height.ravel()))
        observer = np.asarray(operation.TransformPoints(points))
        points[:, 2] += 1
        normal = np.asarray(operation.TransformPoints(points)) - observer
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        sun = (
            np.array([[-0.5, -0.8, 0.4], [-0.51, -0.79, 0.41], [-0.52, -0.78, 0.42]])
            * 149597870700.0
        )
        ray = np.repeat(sun, 4, axis=0) - observer
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        factors = (
            np.einsum("ij,ij->i", ray, normal).reshape(3, 4)
            * (149597870700.0**2 / np.sum(sun * sun, axis=1))[:, None]
        )
        with self.stream:
            coordinates = [
                cp.asarray(v, dtype=cp.float64) for v in (longitude, latitude, height)
            ]
            vectors = cp.asarray(sun)
            output = cp.empty((7, 18), cp.float32)[:, ::2]
            scratch = cp.empty(
                (1, source_illumination_workspace_bytes((3, 4))), cp.uint8
            )
            args = {
                "offset": (0.5, 0.5),
                "step": (2, 2),
                "convention": "pixel_corner",
                "workspace": scratch,
                "stream": self.stream,
            }
            source_illumination(
                *coordinates,
                tuple(vectors[:, i : i + 1] for i in range(3)),
                out=output,
                **args,
            )
            yy, xx = cp.indices((7, 9), dtype=cp.float64)
            expected = map_coordinates(
                cp.asarray(factors),
                cp.asarray([yy / 2, xx / 2]),
                order=1,
                prefilter=False,
                mode="constant",
                cval=cp.nan,
            ).get()
            np.testing.assert_allclose(
                output.get(), expected, rtol=0, atol=1e-7, equal_nan=True
            )
            window = cp.empty((3, 4), cp.float32)
            source_illumination(
                *coordinates,
                tuple(vectors[:, i : i + 1] for i in range(3)),
                out=window,
                origin=(1, 1),
                **args,
            )
            np.testing.assert_array_equal(window.get(), output.get()[1:4, 1:5])
            with self.assertRaises(UnsupportedError):
                source_illumination(
                    coordinates[0].astype(cp.float32),
                    *coordinates[1:],
                    tuple(vectors[:, i : i + 1] for i in range(3)),
                    out=output,
                    **args,
                )
            for change, error, code in (
                ({"workspace": cp.empty((1, 8), cp.uint8)}, CugeoRasterError, 3),
                ({"offset": (0, float("nan"))}, CugeoRasterError, 1),
                ({"stream": -1}, ValueError, None),
            ):
                with self.assertRaises(error) as failure:
                    source_illumination(
                        *coordinates,
                        tuple(vectors[:, i : i + 1] for i in range(3)),
                        out=output,
                        **(args | change),
                    )
                if code is not None:
                    self.assertEqual(failure.exception.code, code)
            coordinates[2][0, 0] = cp.nan
            source_illumination(
                *coordinates,
                tuple(vectors[:, i : i + 1] for i in range(3)),
                out=output,
                **args,
            )
            actual = output.get()
            self.assertTrue(np.isnan(actual[:2, :2]).all())
            self.assertTrue(np.isfinite(actual[2, 2]))

    def test_nan_solar_nodes_do_not_use_mean_fallback(self):
        tile = self.safe / "GRANULE/G/MTD_TL.xml"
        text = tile.read_text()
        self.assertIn("<VALUES>20.0 30.0", text)
        tile.write_text(text.replace("<VALUES>20.0 30.0", "<VALUES>NaN 30.0", 1))
        plan, prepared, _, output, _, _ = self.execute()
        expected = np.zeros(self.shape, dtype=bool)
        expected[:4, :4] = True
        np.testing.assert_array_equal(np.isnan(output.solar_zenith.get()), expected)
        np.testing.assert_array_equal(np.isnan(output.illumination.get()), expected)

        from osgeo import osr

        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for reference in (source, target):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        row, col = np.mgrid[: self.shape[0], : self.shape[1]]
        points = np.asarray(
            osr.CoordinateTransformation(source, target).TransformPoints(
                np.column_stack(
                    ((300001 + col * 9).ravel(), (4700039 - row * 9).ravel())
                )
            )
        ).reshape(*self.shape, 3)
        cp = self.cp
        with self.stream:
            lon, lat = (cp.asarray(points[:, :, i]) for i in (0, 1))
            scratch = cp.empty(
                (1, plan.illumination_workspace_bytes(self.shape)), cp.uint8
            )
            illumination = cp.empty(self.shape, cp.float32)
            prepared.sample_registered_illumination(
                lon,
                lat,
                offset=(0.5, 0.5),
                step=(1, 1),
                convention="pixel_corner",
                out=illumination,
                workspace=scratch,
                stream=self.stream,
            )
        # Interior points require the void solar node only in the upper-left footprint.
        np.testing.assert_array_equal(
            np.isnan(illumination.get()), (row < 5) & (col < 5)
        )

    def test_failed_creation_clears_owned_handle(self):
        from cugeo.raster import _core
        from cugeo.raster.extensions.sentinel2._surface_geometry import _library, _Options

        options = _Options()
        options.abi_size = ct.sizeof(options)
        options.height_datum = 2
        output = ct.c_void_p(1)
        error = _core._error()
        code = _library().cugeo_raster_surface_geometry_plan_create(
            None, ct.byref(options), ct.byref(output), ct.byref(error)
        )
        self.assertNotEqual(code, 0)
        self.assertIsNone(output.value)
        output = ct.c_void_p(1)
        code = _library().cugeo_raster_surface_geometry_prepare_cuda(
            None, 0, 1, self.stream.ptr, ct.byref(output), ct.byref(error)
        )
        self.assertNotEqual(code, 0)
        self.assertIsNone(output.value)

    def test_solar_dem_registration_and_cubic_reference(self):
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        cp = self.cp
        y, x = np.mgrid[:9, :13]
        with self.stream:
            expected_z = map_coordinates(
                cp.asarray(self.z),
                cp.asarray([y / 4, x / 4]),
                order=1,
                prefilter=False,
                mode="constant",
                cval=np.nan,
            ).get()
            expected_a = map_coordinates(
                cp.asarray(self.a),
                cp.asarray([y / 4, x / 4]),
                order=1,
                prefilter=False,
                mode="constant",
                cval=np.nan,
            ).get()
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for s in (source, target):
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ll = np.asarray(
            osr.CoordinateTransformation(source, target).TransformPoints(
                np.column_stack(((300000 + x * 10).ravel(), (4700040 - y * 10).ravel()))
            )
        )
        gamma = convergence(
            ll[:, 0].reshape(self.shape), ll[:, 1].reshape(self.shape), 19
        )
        for point in (False, True):
            for mode, order in (("bilinear", 1), ("cubic_bspline", 3)):
                with self.subTest(point=point, mode=mode):
                    plan, prepared, scratch, output, dem, affine = self.execute(
                        point=point, mode=mode
                    )
                    actual = [v.get() for v in output._arrays()]
                    np.testing.assert_allclose(actual[0], expected_z, atol=4e-6, rtol=0)
                    # Direct interpolation across 350 -> 10 intentionally traverses 180.
                    np.testing.assert_allclose(
                        actual[1],
                        180 - np.abs((expected_a - 103 + 180) % 360 - 180),
                        atol=2e-5,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        actual[2], (expected_a - gamma) % 360, atol=2e-5, rtol=0
                    )
                    dx = (300000 + x * 10 - affine[0]) / affine[1] - 0.5
                    dy = (4700040 - y * 10 - affine[3]) / affine[5] - 0.5
                    with self.stream:
                        expected = map_coordinates(
                            cp.asarray(dem),
                            cp.asarray([dy, dx]),
                            order=order,
                            prefilter=False,
                            mode="constant",
                            cval=np.nan,
                        ).get()
                    np.testing.assert_allclose(actual[3], expected, atol=4e-5, rtol=0)
                    np.testing.assert_allclose(
                        actual[4], expected / 1000, atol=4e-8, rtol=0
                    )
                    np.testing.assert_allclose(
                        actual[5],
                        1.03 * np.cos(np.deg2rad(expected_z.astype(np.float64))),
                        atol=7e-8,
                        rtol=0,
                    )
                    self.assertEqual(plan.viewing_zenith[3], 0.75)
                    references = (
                        (expected_z, 4e-6),
                        (180 - np.abs((expected_a - 103 + 180) % 360 - 180), 2e-5),
                        ((expected_a - gamma) % 360, 2e-5),
                        (expected, 4e-5),
                        (expected / 1000, 4e-8),
                        (1.03 * np.cos(np.deg2rad(expected_z.astype(np.float64))), 7e-8),
                    )
                    for selected in (cp.cuda.Stream.null, cp.cuda.ExternalStream(1), cp.cuda.Stream.ptds):
                        for explicit in (False, True):
                            with self.subTest(stream=selected.ptr, explicit=explicit), selected:
                                fields = SurfaceGeometryFields(*(cp.empty(self.shape, cp.float32) for _ in range(6)))
                                prepared.execute(out=fields, workspace=scratch,
                                    stream=selected if explicit else None)
                                for field, (reference, tolerance) in zip(fields._arrays(), references):
                                    np.testing.assert_allclose(field.get(stream=selected), reference,
                                        atol=tolerance, rtol=0, equal_nan=True)
                    window = self.fields((4, 5))
                    with self.stream:
                        prepared.execute(
                            origin=(3, 2),
                            out=window,
                            workspace=scratch,
                            stream=self.stream,
                        )
                    for whole, part in zip(actual, window._arrays()):
                        np.testing.assert_array_equal(whole[2:6, 3:8], part.get())

    def test_workspace_capacity_invalid_band_and_source_solar(self):
        from osgeo import osr

        _, prepared, scratch, output, _, _ = self.execute()
        cp = self.cp
        with self.stream:
            short = cp.empty((1, 8), cp.uint8)
            for kwargs, error, code in (
                ({"workspace": short}, CugeoRasterError, 3),
                ({"band": "BXX"}, ValueError, None),
            ):
                with self.assertRaises(error) as failure:
                    prepared.execute(
                        out=output,
                        stream=self.stream,
                        **({"workspace": scratch} | kwargs),
                    )
                if code is not None:
                    self.assertEqual(failure.exception.code, code)
            with self.assertRaises(ValueError):
                prepared.execute(out=output, workspace=scratch, stream=-1)
        src, dst = osr.SpatialReference(), osr.SpatialReference()
        src.ImportFromEPSG(32619)
        dst.ImportFromEPSG(4326)
        for s in (src, dst):
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ll = osr.CoordinateTransformation(src, dst).TransformPoints(
            [(300020, 4700020), (300060, 4700000), (299990, 4700040)]
        )
        with self.stream:
            longitude = cp.empty((1, 6), cp.float64)[:, ::2]
            latitude = cp.empty((1, 6), cp.float64)[:, ::2]
            longitude[:] = cp.asarray([[v[0] for v in ll]], dtype=cp.float64)
            latitude[:] = cp.asarray([[v[1] for v in ll]], dtype=cp.float64)
            source = self.fields((1, 3))
            prepared.sample_solar(
                longitude, latitude, out=source, workspace=scratch, stream=self.stream
            )
        np.testing.assert_allclose(
            source.solar_zenith.get()[0, :2], [27.5, 40], atol=4e-6, rtol=0
        )
        self.assertTrue(np.isnan(source.solar_zenith.get()[0, 2]))
        self.assertTrue(np.isnan(source.elevation_m.get()).all())

    def test_registered_source_lattice_and_relative_only(self):
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        _, prepared, scratch, whole, _, _ = self.execute()
        cp = self.cp
        src, dst = osr.SpatialReference(), osr.SpatialReference()
        src.ImportFromEPSG(32619)
        dst.ImportFromEPSG(4326)
        for reference in (src, dst):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        transform = osr.CoordinateTransformation(src, dst)
        y, x = np.mgrid[:3, :4]
        ll = np.asarray(
            transform.TransformPoints(
                np.column_stack(((300000 + x * 40).ravel(), (4700040 - y * 40).ravel()))
            )
        )
        with self.stream:
            lon = cp.asarray(ll[:, 0].reshape(3, 4))
            lat = cp.asarray(ll[:, 1].reshape(3, 4))
            output = self.fields((5, 7))
            prepared.sample_registered_solar(
                lon,
                lat,
                offset=(-1, -1),
                step=(2, 2),
                convention="pixel_center",
                out=output,
                workspace=scratch,
                stream=self.stream,
            )
            yy, xx = cp.indices((5, 7), dtype=cp.float64)
            longitude = map_coordinates(
                lon,
                cp.asarray([yy / 2 + 0.25, xx / 2 + 0.25]),
                order=1,
                prefilter=False,
                mode="constant",
                cval=np.nan,
            )
            latitude = map_coordinates(
                lat,
                cp.asarray([yy / 2 + 0.25, xx / 2 + 0.25]),
                order=1,
                prefilter=False,
                mode="constant",
                cval=np.nan,
            )
            dense = self.fields((5, 7))
            prepared.sample_solar(
                longitude, latitude, out=dense, workspace=scratch, stream=self.stream
            )
            relative = cp.empty(self.shape, cp.float32)
            prepared.relative_azimuth(
                out=relative, workspace=scratch, band="B12", stream=self.stream
            )
            alternate = self.fields()
            prepared.execute(
                out=alternate, workspace=scratch, band="B12", stream=self.stream
            )
        for a, b in zip(output._arrays(), dense._arrays()):
            np.testing.assert_allclose(
                a.get(), b.get(), rtol=0, atol=4e-6, equal_nan=True
            )
        np.testing.assert_array_equal(relative.get(), alternate.relative_azimuth.get())
        np.testing.assert_array_equal(
            whole.elevation_m.get(), alternate.elevation_m.get()
        )

    def test_registered_illumination_windows_strides_and_oracle(self):
        """On demand: nodal/solar bilinear reference and window transparency."""
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        plan, prepared, _, _, _, _ = self.execute()
        cp = self.cp
        utm, geographic = osr.SpatialReference(), osr.SpatialReference()
        utm.ImportFromEPSG(32619)
        geographic.ImportFromEPSG(4326)
        for reference in (utm, geographic):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        to_ll = osr.CoordinateTransformation(utm, geographic)
        to_xy = osr.CoordinateTransformation(geographic, utm)
        yy, xx = np.mgrid[:3, :4]
        nodes = np.asarray(
            to_ll.TransformPoints(
                np.column_stack(
                    ((300001 + xx * 39).ravel(), (4700039 - yy * 39).ravel())
                )
            )
        ).reshape(3, 4, 3)
        shape = (7, 9)
        with self.stream:
            scratch = cp.empty((1, plan.illumination_workspace_bytes(shape)), cp.uint8)
            for reverse in (False, True):
                for convention in ("pixel_corner", "pixel_center"):
                    for missing in (False, True):
                        with self.subTest(
                            reverse=reverse, convention=convention, missing=missing
                        ):
                            values = (
                                nodes[::-1, ::-1].copy() if reverse else nodes.copy()
                            )
                            if missing:
                                values[1, 1, :2] = np.nan
                            lon = cp.empty((3, 8), cp.float64)[:, ::2]
                            lat = cp.empty((3, 8), cp.float64)[:, ::2]
                            lon[:] = cp.asarray(values[:, :, 0])
                            lat[:] = cp.asarray(values[:, :, 1])
                            step = (-2, -2) if reverse else (2, 2)
                            first = (6.5, 4.5) if reverse else (0.5, 0.5)
                            offset = tuple(
                                v - (d / 2 if convention == "pixel_center" else 0)
                                for v, d in zip(first, step)
                            )
                            kwargs = {
                                "offset": offset,
                                "step": step,
                                "convention": convention,
                                "workspace": scratch,
                                "stream": self.stream,
                            }
                            output = cp.empty((shape[0], shape[1] * 2), cp.float32)[
                                :, ::2
                            ]
                            prepared.sample_registered_illumination(
                                lon, lat, out=output, **kwargs
                            )
                            row, col = cp.indices(shape, dtype=cp.float64)
                            q = cp.asarray(
                                [
                                    (row + 0.5 - first[1]) / step[1],
                                    (col + 0.5 - first[0]) / step[0],
                                ]
                            )
                            ll = [
                                map_coordinates(
                                    v,
                                    q,
                                    order=1,
                                    prefilter=False,
                                    mode="constant",
                                    cval=np.nan,
                                ).get()
                                for v in (lon, lat)
                            ]
                            valid = np.isfinite(ll[0]) & np.isfinite(ll[1])
                            points = np.full((*shape, 3), np.nan)
                            points[valid] = to_xy.TransformPoints(
                                np.column_stack((ll[0][valid], ll[1][valid]))
                            )
                            qsolar = cp.asarray(
                                [
                                    (4700040 - points[:, :, 1]) / 40,
                                    (points[:, :, 0] - 300000) / 40,
                                ]
                            )
                            z = map_coordinates(
                                cp.asarray(self.z),
                                qsolar,
                                order=1,
                                prefilter=False,
                                mode="constant",
                                cval=np.nan,
                            )
                            expected = (
                                1.03 * cp.cos(cp.deg2rad(z.astype(cp.float64)))
                            ).get()
                            np.testing.assert_allclose(
                                output.get(),
                                expected,
                                rtol=0,
                                atol=8e-8,
                                equal_nan=True,
                            )
                            full = self.fields(shape)
                            prepared.sample_registered_solar(
                                lon,
                                lat,
                                out=full,
                                **(
                                    kwargs
                                    | {
                                        "workspace": cp.empty(
                                            (1, plan.workspace_bytes(shape)), cp.uint8
                                        )
                                    }
                                ),
                            )
                            np.testing.assert_array_equal(
                                output.get(), full.illumination.get()
                            )
                            tiled = cp.empty_like(output)
                            for y in range(0, shape[0], 3):
                                for x in range(0, shape[1], 4):
                                    prepared.sample_registered_illumination(
                                        lon,
                                        lat,
                                        origin=(x, y),
                                        out=tiled[y : y + 3, x : x + 4],
                                        **kwargs,
                                    )
                            np.testing.assert_array_equal(output.get(), tiled.get())
            for changes, code in (
                ({"workspace": scratch[:, :8]}, ErrorCode.BUFFER_ERROR),
                ({"step": (0, 2)}, ErrorCode.INVALID_ARGUMENT),
                ({"offset": (float("nan"), 0)}, ErrorCode.INVALID_ARGUMENT),
                ({"origin": (ct.c_size_t(-1).value, 0)}, ErrorCode.INVALID_ARGUMENT),
            ):
                with (
                    self.subTest(changes=tuple(changes)),
                    self.assertRaises(CugeoRasterError) as failure,
                ):
                    prepared.sample_registered_illumination(
                        lon, lat, **(dict(out=output, **kwargs) | changes)
                    )
                self.assertEqual(failure.exception.code, code)
            with self.assertRaises(ResourceLimitError) as failure:
                prepared.sample_registered_illumination(
                    lon, lat, **(kwargs | {"out": cp.empty((1, 118), cp.float32)})
                )
            self.assertEqual(failure.exception.code, ErrorCode.RESOURCE_LIMIT)
            with self.assertRaises(ValueError):
                prepared.sample_registered_illumination(
                    lon, lat, **(dict(out=output, **kwargs) | {"stream": -1})
                )

    def test_illumination_outside_convergence_domain(self):
        """On demand: valid polar solar sampling requires no convergence call."""
        from osgeo import osr

        cp = self.cp
        geographic, utm = osr.SpatialReference(), osr.SpatialReference()
        geographic.ImportFromEPSG(4326)
        utm.ImportFromEPSG(32619)
        for reference in (geographic, utm):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        x, y, _ = osr.CoordinateTransformation(geographic, utm).TransformPoint(-69, 85)
        tile = self.safe / "GRANULE/G/MTD_TL.xml"
        text = (
            tile.read_text()
            .replace("300000", str(x - 20))
            .replace("4700040", str(y + 20))
        )
        tile.write_text(text)
        path, _, _ = dem_file(self.temp.name)
        with (
            Sentinel2Product(self.safe) as product,
            SurfaceGeometryPlan(
                product,
                shape=(1, 1),
                transform=Affine.from_gdal(*self.affine),
                epsg=32619,
                dem=path,
                mean_solar_angles=(30, 100),
            ) as plan,
            self.stream,
            plan.prepare(maximum_rows=1, stream=self.stream) as prepared,
        ):
            lon, lat = cp.asarray([[-69.0]]), cp.asarray([[85.0]])
            out = cp.empty((1, 1), cp.float32)
            scratch = cp.empty((1, plan.illumination_workspace_bytes((1, 1))), cp.uint8)
            prepared.sample_registered_illumination(
                lon,
                lat,
                offset=(0.5, 0.5),
                step=(1, 1),
                convention="pixel_corner",
                out=out,
                workspace=scratch,
                stream=self.stream,
            )
            np.testing.assert_allclose(
                out.get(), [[1.03 * np.cos(np.deg2rad(30))]], atol=5e-8, rtol=0
            )

    def test_hgt_seams_voids_and_missing_coverage(self):
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import gdal, osr

        cp = self.cp
        folder = Path(self.temp.name) / "hgt"
        folder.mkdir()
        row, col = np.mgrid[:1201, :1201]
        left = (100 + col + 2 * row).astype(">i2")
        right = (1300 + col + 2 * row).astype(">i2")
        left[600, 1200] = -32768
        left.tofile(folder / "N42W072.hgt")
        right.tofile(folder / "N42W071.hgt")
        self.assertEqual(
            gdal.Open(str(folder / "N42W072.hgt")).GetGeoTransform()[0], -72 - 1 / 2400
        )
        mosaic = np.concatenate((left, right[:, 1:]), axis=1).astype(np.float64)
        mosaic[mosaic == -32768] = np.nan
        ll, utm = osr.SpatialReference(), osr.SpatialReference()
        ll.ImportFromEPSG(4326)
        utm.ImportFromEPSG(32619)
        for reference in (ll, utm):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        center = osr.CoordinateTransformation(ll, utm).TransformPoint(-71, 42.5)
        inverse = osr.CoordinateTransformation(utm, ll)
        affine = (center[0] - 650, 100, 0, center[1] + 450, 0, -100)
        yy, xx = np.mgrid[:9, :13]
        points = np.asarray(
            inverse.TransformPoints(
                np.column_stack(
                    (
                        (affine[0] + (xx + 0.5) * 100).ravel(),
                        (affine[3] - (yy + 0.5) * 100).ravel(),
                    )
                )
            )
        )
        coordinates = np.asarray(
            [(43 - points[:, 1]) * 1200, (points[:, 0] + 72) * 1200]
        ).reshape(2, 9, 13)
        for mode, order in (("bilinear", 1), ("cubic_bspline", 3)):
            with (
                self.subTest(mode=mode),
                Sentinel2Product(self.safe) as product,
                self.stream,
            ):
                with SurfaceGeometryPlan(
                    product,
                    shape=self.shape,
                    transform=Affine.from_gdal(*affine),
                    epsg=32619,
                    dem=folder,
                    hgt_cells=[(-72, 42), (-71, 42)],
                    interpolation=mode,
                ) as plan:
                    output = self.fields()
                    scratch = cp.empty((1, plan.workspace_bytes(self.shape)), cp.uint8)
                    with plan.prepare(maximum_rows=117, stream=self.stream) as prepared:
                        prepared.execute(
                            out=output, workspace=scratch, stream=self.stream
                        )
                    expected = map_coordinates(
                        cp.asarray(mosaic),
                        cp.asarray(coordinates),
                        order=order,
                        prefilter=False,
                        mode="constant",
                        cval=np.nan,
                    ).get()
                    np.testing.assert_allclose(
                        output.elevation_m.get(),
                        expected,
                        atol=3e-4,
                        rtol=0,
                        equal_nan=True,
                    )
                    self.assertTrue(np.isfinite(expected).any())
                    self.assertTrue(np.isnan(expected).any())
                with self.assertRaises(CugeoRasterError) as failure:
                    SurfaceGeometryPlan(
                        product,
                        shape=self.shape,
                        transform=Affine.from_gdal(*affine),
                        epsg=32619,
                        dem=folder,
                        hgt_cells=[(-73, 42)],
                    )
                self.assertEqual(failure.exception.code, 1)

    def test_duplicate_hgt_cells_are_invalid(self):
        folder = Path(self.temp.name) / "duplicate-hgt"
        for subdirectory, filename, size in (
            ("first", "N42W072.hgt", 1201),
            ("second", "n42w072.hgt", 3601),
        ):
            directory = folder / subdirectory
            directory.mkdir(parents=True)
            with (directory / filename).open("wb") as output:
                output.truncate(size * size * 2)
        with Sentinel2Product(self.safe) as product:
            with self.assertRaises(CugeoRasterError) as failure:
                SurfaceGeometryPlan(
                    product,
                    shape=self.shape,
                    transform=Affine.from_gdal(*self.affine),
                    epsg=32619,
                    dem=folder,
                    hgt_cells=[(-72, 42)],
                )
            self.assertEqual(failure.exception.code, 1)

    def test_geotiff_mosaic_units_and_cubic_outer_edges(self):
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import gdal

        cp = self.cp
        original, values, affine = dem_file(self.temp.name, point=True)
        source = gdal.Open(str(original))
        paths = []
        for name, xoff in (("left", 0), ("right", 9)):
            path = Path(self.temp.name) / (name + ".tif")
            tile = gdal.Translate(str(path), source, srcWin=[xoff, 0, 10, 13])
            if name == "right":
                band = tile.GetRasterBand(1)
                band.WriteArray(band.ReadAsArray() + 500)
            tile = None
            paths.append(path)
        earlier = gdal.Open(str(paths[0])).ReadAsArray()
        later = gdal.Open(str(paths[1])).ReadAsArray()
        values = np.concatenate((earlier, later[:, 1:]), axis=1)
        shape = values.shape
        y, x = np.mgrid[: shape[0], : shape[1]]
        for mode, order in (("bilinear", 1), ("cubic_bspline", 3)):
            with (
                self.subTest(mode=mode),
                Sentinel2Product(self.safe) as product,
                self.stream,
            ):
                with SurfaceGeometryPlan(
                    product,
                    shape=shape,
                    transform=Affine.from_gdal(*affine),
                    epsg=32619,
                    dem=paths,
                    metres_per_unit=0.3048,
                    interpolation=mode,
                ) as plan:
                    self.assertEqual(plan.metres_per_unit, 0.3048)
                    self.assertEqual(
                        set(map(Path, plan.resources)),
                        {
                            self.safe / "MTD_MSIL1C.xml",
                            self.safe / "GRANULE/G/MTD_TL.xml",
                            *paths,
                        },
                    )
                    scratch = cp.empty((1, plan.workspace_bytes(shape)), cp.uint8)
                    output = self.fields(shape)
                    with plan.prepare(
                        maximum_rows=int(np.prod(shape)), stream=self.stream
                    ) as prepared:
                        prepared.execute(
                            out=output, workspace=scratch, stream=self.stream
                        )
                    expected = map_coordinates(
                        cp.asarray(values * 0.3048),
                        cp.asarray([y, x]),
                        order=order,
                        prefilter=False,
                        mode="constant",
                        cval=cp.nan,
                    ).get()
                    np.testing.assert_allclose(
                        output.elevation_m.get(), expected, atol=2e-5, rtol=0
                    )
                shifted = (affine[0] - 5, *affine[1:])
                with (
                    SurfaceGeometryPlan(
                        product,
                        shape=shape,
                        transform=Affine.from_gdal(*shifted),
                        epsg=32619,
                        dem=paths,
                        interpolation=mode,
                    ) as plan,
                    plan.prepare(
                        maximum_rows=int(np.prod(shape)), stream=self.stream
                    ) as prepared,
                ):
                    prepared.execute(out=output, workspace=scratch, stream=self.stream)
                    self.assertTrue(np.isnan(output.elevation_m.get()[:, 0]).all())

    def test_geotiff_nodata_mask_and_contributing_footprints(self):
        """On-demand GDAL mask oracle with strict nonzero terrain contributors."""
        from osgeo import gdal

        for dtype, nodata in (
            ("Int16", -32768),
            ("Float32", -9999.1),
            ("Float32", -3.4e38),
            ("Float64", -9999.1),
        ):
            path, values, affine = dem_file(
                self.temp.name, void=True, dtype=dtype, nodata=nodata
            )
            self.assertTrue(np.isnan(values[4, 5]))
            tiles = []
            for name, xoff in (("void-left", 0), ("void-right", 9)):
                tile = Path(self.temp.name) / (name + ".tif")
                gdal.Translate(str(tile), str(path), srcWin=[xoff, 0, 10, 13])
                tiles.append(tile)
            for mosaic in (False, True):
                for fraction in (0, 0.25):
                    with self.subTest(
                        dtype=dtype, nodata=nodata, mosaic=mosaic, fraction=fraction
                    ):
                        shape = (8, 12)
                        transform = (
                            affine[0] + fraction * 10,
                            10,
                            0,
                            affine[3] - fraction * 10,
                            0,
                            -10,
                        )
                        expected = np.zeros(shape, np.float64)
                        valid = np.ones(shape, bool)
                        for dy, wy in ((0, 1 - fraction), (1, fraction)):
                            for dx, wx in ((0, 1 - fraction), (1, fraction)):
                                if wx * wy:
                                    sample = values[
                                        dy : dy + shape[0], dx : dx + shape[1]
                                    ]
                                    valid &= np.isfinite(sample)
                                    expected += np.nan_to_num(sample) * wx * wy
                        expected[~valid] = np.nan
                        self.assertTrue(valid.any() and (~valid).any())
                        with (
                            Sentinel2Product(self.safe) as product,
                            self.stream,
                            SurfaceGeometryPlan(
                                product,
                                shape=shape,
                                transform=Affine.from_gdal(*transform),
                                epsg=32619,
                                dem=tiles if mosaic else path,
                            ) as plan,
                            plan.prepare(
                                maximum_rows=int(np.prod(shape)), stream=self.stream
                            ) as prepared,
                        ):
                            fields = self.fields(shape)
                            scratch = self.cp.empty(
                                (1, plan.workspace_bytes(shape)), self.cp.uint8
                            )
                            prepared.execute(
                                out=fields, workspace=scratch, stream=self.stream
                            )
                            actual = fields.elevation_m.get()
                            np.testing.assert_array_equal(np.isfinite(actual), valid)
                            np.testing.assert_allclose(
                                actual, expected, atol=4e-5, rtol=0, equal_nan=True
                            )

    def test_geotiff_scale_offset_and_native_types(self):
        """On-demand GDAL band metadata oracle; explicit feet convert after offset."""
        for dtype in ("Byte", "UInt16", "Int16", "Int32", "Float32", "Float64"):
            with self.subTest(dtype=dtype):
                path, values, affine = dem_file(
                    self.temp.name, dtype=dtype, nodata=-9999, scale=0.1, offset=12
                )
                shape = (8, 12)
                with (
                    Sentinel2Product(self.safe) as product,
                    self.stream,
                    SurfaceGeometryPlan(
                        product,
                        shape=shape,
                        transform=Affine.from_gdal(*affine),
                        epsg=32619,
                        dem=path,
                        metres_per_unit=0.3048,
                    ) as plan,
                    plan.prepare(
                        maximum_rows=int(np.prod(shape)), stream=self.stream
                    ) as prepared,
                ):
                    fields = self.fields(shape)
                    scratch = self.cp.empty(
                        (1, plan.workspace_bytes(shape)), self.cp.uint8
                    )
                    prepared.execute(out=fields, workspace=scratch, stream=self.stream)
                    np.testing.assert_allclose(
                        fields.elevation_m.get(),
                        values[:8, :12] * 0.3048,
                        atol=2e-6,
                        rtol=0,
                    )

    def test_hgt_inventory_ignores_undeclared_resources(self):
        """On-demand declared HGT resources alone determine admission."""
        folder = Path(self.temp.name) / "declared-hgt"
        folder.mkdir()
        declared = folder / "N42W072.hgt"
        with declared.open("wb") as output:
            output.truncate(1201 * 1201 * 2)
        (folder / "N40W106.SRTMGL1.hgt").write_bytes(b"bad")
        (folder / "invalid.hgt").write_bytes(b"bad")
        for subdirectory in ("a", "b"):
            directory = folder / subdirectory
            directory.mkdir()
            (directory / "N40W105.hgt").write_bytes(b"bad")
        with Sentinel2Product(self.safe) as product:
            options = {
                "shape": self.shape,
                "transform": Affine.from_gdal(*self.affine),
                "epsg": 32619,
                "dem": folder,
                "hgt_cells": [(-72, 42)],
            }
            with SurfaceGeometryPlan(product, **options) as plan:
                self.assertIn(str(declared), plan.resources)
                self.assertFalse(any("N40" in name for name in plan.resources))
            for filename in ("N42W072.hgt", "N42W072.SRTMGL1.hgt"):
                (folder / filename).write_bytes(b"bad")
                with (
                    self.subTest(filename=filename),
                    self.assertRaises(CugeoRasterError) as failure,
                ):
                    SurfaceGeometryPlan(product, **options)
                self.assertEqual(failure.exception.code, 1)
                (folder / filename).unlink()
            with self.assertRaises(CugeoRasterError) as failure:
                SurfaceGeometryPlan(product, **options)
            self.assertEqual(failure.exception.code, 1)

    def test_explicit_mean_solar_and_height_datum(self):
        from osgeo import gdal, osr

        cp = self.cp
        path, _, _ = dem_file(self.temp.name)
        with Sentinel2Product(self.safe) as product, self.stream:
            with (
                SurfaceGeometryPlan(
                    product,
                    shape=self.shape,
                    transform=Affine.from_gdal(*self.affine),
                    epsg=32619,
                    dem=path,
                    mean_solar_angles=(31, 290),
                ) as plan,
                plan.prepare(maximum_rows=117, stream=self.stream) as prepared,
            ):
                output = self.fields()
                scratch = cp.empty((1, plan.workspace_bytes(self.shape)), cp.uint8)
                prepared.execute(out=output, workspace=scratch, stream=self.stream)
                np.testing.assert_allclose(output.solar_zenith.get(), 31, rtol=0, atol=4e-6)
                np.testing.assert_allclose(output.relative_azimuth.get(), 7, rtol=0, atol=5e-5)
            with self.assertRaises(ValueError):
                SurfaceGeometryPlan(
                    product,
                    shape=self.shape,
                    transform=Affine.from_gdal(*self.affine),
                    epsg=32619,
                    dem=path,
                    height_datum="ellipsoid",
                )
            compound = osr.SpatialReference()
            compound.SetFromUserInput("EPSG:32619+5703")
            image = gdal.Open(str(path), gdal.GA_Update)
            image.SetProjection(compound.ExportToWkt())
            image = None
            with self.assertRaises(CugeoRasterError) as failure:
                SurfaceGeometryPlan(
                    product,
                    shape=self.shape,
                    transform=Affine.from_gdal(*self.affine),
                    epsg=32619,
                    dem=path,
                )
            self.assertEqual(failure.exception.code, 2)

    def test_terrain_windows_include_destination_halo(self):
        from cugeo.raster.extensions.sentinel2.surface_reflectance import terrain_illumination

        cp = self.cp
        path, _, _ = dem_file(self.temp.name)
        shape = (11, 15)
        affine = (299985, 10, 0, 4700055, 0, -10)
        with (
            Sentinel2Product(self.safe) as product,
            self.stream,
            SurfaceGeometryPlan(
                product, shape=shape, transform=Affine.from_gdal(*affine), epsg=32619, dem=path
            ) as plan,
            plan.prepare(maximum_rows=165, stream=self.stream) as prepared,
        ):
            scratch = cp.empty((1, plan.workspace_bytes(shape)), cp.uint8)
            whole = self.fields(shape)
            window = self.fields((6, 7))
            prepared.execute(out=whole, workspace=scratch, stream=self.stream)
            prepared.execute(
                origin=(3, 2), out=window, workspace=scratch, stream=self.stream
            )
            for mode in ("central", "horn"):
                with self.subTest(gradient=mode):

                    def illuminate(fields, shape, gradient=mode):
                        return terrain_illumination(
                            fields.elevation_m,
                            fields.solar_zenith,
                            fields.grid_solar_azimuth,
                            pixel_spacing_m=(10, 10),
                            gradient=gradient,
                            out=tuple(cp.empty(shape, cp.float32) for _ in range(2)),
                            stream=self.stream.ptr,
                        )

                    a, b = illuminate(whole, shape), illuminate(window, (6, 7))
                    for full, part in zip(a, b):
                        expected = full[3:7, 4:9].get()
                        self.assertTrue(np.isfinite(expected).any())
                        np.testing.assert_array_equal(expected, part[1:-1, 1:-1].get())

    def test_destination_in_another_utm_zone(self):
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        cp = self.cp
        path, _, _ = dem_file(self.temp.name)
        native, destination, wgs = (
            osr.SpatialReference(),
            osr.SpatialReference(),
            osr.SpatialReference(),
        )
        native.ImportFromEPSG(32619)
        destination.ImportFromEPSG(32618)
        wgs.ImportFromEPSG(4326)
        for reference in (native, destination, wgs):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        center = osr.CoordinateTransformation(native, destination).TransformPoint(
            300040, 4700000
        )
        affine = (center[0] - 5, 10, 0, center[1] + 5, 0, -10)
        shape = (4, 5)
        yy, xx = np.mgrid[:4, :5]
        points = np.column_stack(
            (
                (affine[0] + (xx + 0.5) * 10).ravel(),
                (affine[3] - (yy + 0.5) * 10).ravel(),
            )
        )
        scene = np.asarray(
            osr.CoordinateTransformation(destination, native).TransformPoints(points)
        )
        ll = np.asarray(
            osr.CoordinateTransformation(destination, wgs).TransformPoints(points)
        )
        with (
            Sentinel2Product(self.safe) as product,
            self.stream,
            SurfaceGeometryPlan(
                product, shape=shape, transform=Affine.from_gdal(*affine), epsg=32618, dem=path
            ) as plan,
            plan.prepare(maximum_rows=20, stream=self.stream) as prepared,
        ):
            output = self.fields(shape)
            scratch = cp.empty((1, plan.workspace_bytes(shape)), cp.uint8)
            prepared.execute(out=output, workspace=scratch, stream=self.stream)
            coords = cp.asarray(
                [(4700040 - scene[:, 1]) / 40, (scene[:, 0] - 300000) / 40]
            ).reshape(2, *shape)
            z = map_coordinates(
                cp.asarray(self.z),
                coords,
                order=1,
                prefilter=False,
                mode="constant",
                cval=cp.nan,
            ).get()
            azimuth = map_coordinates(
                cp.asarray(self.a),
                coords,
                order=1,
                prefilter=False,
                mode="constant",
                cval=cp.nan,
            ).get()
            gamma = convergence(ll[:, 0].reshape(shape), ll[:, 1].reshape(shape), 18)
            np.testing.assert_allclose(output.solar_zenith.get(), z, atol=4e-6, rtol=0)
            np.testing.assert_allclose(
                output.grid_solar_azimuth.get(),
                (azimuth - gamma) % 360,
                atol=2e-5,
                rtol=0,
            )
            self.assertTrue(np.isfinite(output.elevation_m.get()).all())

    def test_solar_only_illumination_is_independent_of_convergence_domain(self):
        from osgeo import osr

        cp = self.cp
        tile = self.safe / "GRANULE/G/MTD_TL.xml"
        tile.write_text(
            tile.read_text().replace("300000", "500000").replace("4700040", "9440000")
        )
        path, _, _ = dem_file(self.temp.name)
        native, wgs = osr.SpatialReference(), osr.SpatialReference()
        native.ImportFromEPSG(32619)
        wgs.ImportFromEPSG(4326)
        for reference in (native, wgs):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        lon, lat, _ = osr.CoordinateTransformation(native, wgs).TransformPoint(
            500020, 9439980
        )
        self.assertGreater(lat, 84)
        with (
            Sentinel2Product(self.safe) as product,
            self.stream,
            SurfaceGeometryPlan(
                product,
                shape=(1, 1),
                transform=Affine.from_gdal(*(500015, 10, 0, 9439985, 0, -10)),
                epsg=32619,
                dem=path,
            ) as plan,
            plan.prepare(maximum_rows=1, stream=self.stream) as prepared,
        ):
            output = self.fields((1, 1))
            scratch = cp.empty((1, plan.workspace_bytes((1, 1))), cp.uint8)
            prepared.sample_solar(
                cp.asarray([[lon]], cp.float64),
                cp.asarray([[lat]], cp.float64),
                out=output,
                workspace=scratch,
                stream=self.stream,
            )
            np.testing.assert_allclose(
                output.solar_zenith.get(), 27.5, atol=4e-6, rtol=0
            )
            self.assertTrue(np.isfinite(output.illumination.get()).all())
            self.assertTrue(np.isnan(output.grid_solar_azimuth.get()).all())

    def test_malformed_geometry_fails_without_mean_fallback(self):
        path, _, _ = dem_file(self.temp.name)
        tile = self.safe / "GRANULE/G/MTD_TL.xml"
        tile.write_text(
            tile.read_text().replace(
                "<COL_STEP>40</COL_STEP>", "<COL_STEP>0</COL_STEP>", 1
            )
        )
        with (
            Sentinel2Product(self.safe) as product,
            self.assertRaises(CugeoRasterError) as failure,
        ):
            SurfaceGeometryPlan(
                product,
                shape=self.shape,
                transform=Affine.from_gdal(*self.affine),
                epsg=32619,
                dem=path,
            )
        self.assertEqual(failure.exception.code, 1)
