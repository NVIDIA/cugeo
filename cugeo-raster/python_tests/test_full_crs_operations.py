# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier complete-definition transport against GDAL 3.8.4 and runtime PROJ."""

import gc
from contextlib import closing
import tempfile
import unittest
import weakref
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

import cugeo.raster as raster
from cugeo.proj import errors as proj_errors
from python_tests.test_rpc import identity_rpc_values

FOOT_TMERC = "+proj=tmerc +lat_0=10.25 +lon_0=93.25 +k=0.9999428 +x_0=304800 +y_0=304800 +datum=WGS84 +units=ft +type=crs"


def reference_crs(definition):
    value = osr.SpatialReference()
    value.SetFromUserInput(definition)
    value.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return value


def full_crs_cases():
    """Independent full-WKT requests, grids and all-band GDAL pixels."""
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise AssertionError("GDAL 3.8.4 is required")
    geographic = (93.2, .01, 0., 10.3, 0., -.01)
    projected = (985000., 3000., 0., 1015000., 0., -3000.)
    pairs = [("EPSG:4326", FOOT_TMERC, geographic, projected),
             ("EPSG:4326", "EPSG:32631", (2.95, .01, 0., .05, 0., -.01),
              (495000., 1100., 0., 5500., 0., -1100.)),
             ("OGC:CRS84", "EPSG:3857", (2.95, .01, 0., .05, 0., -.01),
              (328500., 1100., 0., 5500., 0., -1100.))]
    for source, target, source_grid, target_grid in pairs:
        for source, target, source_grid, target_grid in (
            (source, target, source_grid, target_grid),
            (target, source, target_grid, source_grid),
        ):
            source = reference_crs(source).ExportToWkt(["FORMAT=WKT2_2019"])
            target = reference_crs(target).ExportToWkt(["FORMAT=WKT2_2019"])
            for method, dtype, gdal_dtype in ((raster.enums.Resampling.nearest, np.uint16, gdal.GDT_UInt16),
                                              (raster.enums.Resampling.bilinear, np.float32, gdal.GDT_Float32)):
                values = np.arange(1, 145, dtype=dtype).reshape(3, 6, 8)
                src = gdal.GetDriverByName("MEM").Create("", 8, 6, 3, gdal_dtype)
                dst = gdal.GetDriverByName("MEM").Create("", 8, 6, 3, gdal_dtype)
                src.SetProjection(source)
                src.SetGeoTransform(source_grid)
                src.WriteArray(values)
                dst.SetProjection(target)
                dst.SetGeoTransform(target_grid)
                for band in range(1, 4):
                    dst.GetRasterBand(band).SetNoDataValue(0)
                    dst.GetRasterBand(band).Fill(0)
                gdal.ReprojectImage(src, dst, source, target,
                                    gdal.GRA_NearestNeighbour if method == raster.enums.Resampling.nearest else gdal.GRA_Bilinear,
                                    0, 0)
                expected = dst.ReadAsArray()
                assert np.any(expected != 0)
                yield source, target, raster.Affine.from_gdal(*source_grid), raster.Affine.from_gdal(*target_grid), values, expected, method


def check_pixels(actual, expected, status, validity):
    # warp-contract: exact nearest; finite Float32 bilinear uses this bound.
    if actual.dtype == np.uint16:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-6)
    valid = np.any(expected != 0, axis=0)
    np.testing.assert_array_equal(validity, valid)
    np.testing.assert_array_equal(status, np.where(valid, 0, 1))


def full_crs_ortho_plan():
    from python_tests.test_orthorect import identity_rpc_values

    source, target, src_grid, dst_grid, values, expected, method = next(full_crs_cases())
    coefficients = identity_rpc_values()
    coefficients[4:6] = [10.3, 93.2]
    coefficients[9:11] = [.01, .01]
    coefficients[14] = -1
    rpc = raster.lowlevel.RpcModel.from_geotiff(coefficients)
    terrain = raster.lowlevel.Terrain.raster(shape=(6, 8), transform=src_grid,
        crs=source, dtype=np.int16, resampling=method)
    plan = raster.lowlevel.Orthorectify(rpc, terrain, source_shape=values.shape,
        destination_shape=expected.shape, dtype=values.dtype,
        destination_transform=dst_grid, destination_crs=target, resampling=method)
    return rpc, terrain, plan, values, expected


def full_crs_vertical_plan(directory, *, projected_destination=False):
    from python_tests.test_orthorect import identity_rpc_values

    grid = gdal.GetDriverByName("GTiff").Create(str(Path(directory)/"us_noaa_g2018u0.tif"), 13, 13, 1, gdal.GDT_Float32)
    grid.SetProjection(reference_crs("EPSG:4326").ExportToWkt())
    grid.SetGeoTransform((-82.125, .25, 0, 28.125, 0, -.25))
    grid.SetMetadataItem("AREA_OR_POINT", "Point")
    grid.SetMetadataItem("TYPE", "VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL")
    grid.GetRasterBand(1).WriteArray(np.full((13, 13), -28, np.float32))
    grid = None
    compound = reference_crs("EPSG:6318+5703")
    horizontal = reference_crs("EPSG:6318")
    source_wkt = compound.ExportToWkt(["FORMAT=WKT2_2019"])
    target_wkt = horizontal.ExportToWkt(["FORMAT=WKT2_2019"])
    transform = raster.Affine(.01, 0, -80.04, 0, -.01, 26.03)
    terrain_transform = transform
    terrain_shape = (6, 8)
    to_geographic = None
    if projected_destination:
        destination = reference_crs("EPSG:6346")
        x, y, _ = osr.CoordinateTransformation(horizontal, destination).TransformPoint(-80.035, 26.025)
        transform = raster.Affine(900, 0, x, 0, -900, y)
        terrain_transform = raster.Affine(.01, 0, -80.06, 0, -.01, 26.05)
        terrain_shape = (8, 16)
        target_wkt = destination.ExportToWkt(["FORMAT=WKT2_2019"])
        to_geographic = osr.CoordinateTransformation(destination, horizontal)
    values = np.arange(1, 1153, dtype=np.uint16).reshape(3, 6, 64)
    expected = np.empty((3, 6, 8), dtype=values.dtype)
    paths = osr.GetPROJSearchPaths()
    try:
        osr.SetPROJSearchPaths([str(directory), *paths])
        options = osr.CoordinateTransformationOptions()
        west, north = terrain_transform @ (0, 0)
        east, south = terrain_transform @ terrain_shape[::-1]
        options.SetAreaOfInterest(west, south, east, north)
        options.SetBallparkAllowed(False)
        operation = osr.CreateCoordinateTransformation(compound, reference_crs("EPSG:9754"), options)
        for row in range(6):
            for column in range(8):
                lon, lat = transform @ (column+.5, row+.5)
                if to_geographic is not None:
                    lon, lat, _ = to_geographic.TransformPoint(lon, lat)
                x, y, z, _ = operation.TransformPoint(lon, lat, 100, 2010)
                sample = int(np.floor(10 + (x+80)/.01 + z/10))
                line = int(np.floor(3 + (y-26)/.01))
                assert 0 <= sample < 64 and 0 <= line < 6
                expected[:, row, column] = values[:, line, sample]
    finally:
        osr.SetPROJSearchPaths(paths)
    coefficients = identity_rpc_values()
    coefficients[2:7] = [2.5, 9.5, 26, -80, 0]
    coefficients[9:12] = [.01, .01, 10]
    coefficients[55] = 1
    rpc = raster.lowlevel.RpcModel.from_geotiff(coefficients)
    terrain = raster.lowlevel.Terrain.raster(shape=terrain_shape, transform=terrain_transform,
        crs=source_wkt, dtype=np.int16, resampling=raster.enums.Resampling.nearest,
        vertical_reference="orthometric")
    plan = raster.lowlevel.Orthorectify(rpc, terrain, source_shape=values.shape,
        destination_shape=expected.shape, dtype=values.dtype,
        destination_transform=transform, destination_crs=target_wkt,
        resampling=raster.enums.Resampling.nearest, terrain_vertical_crs=source_wkt,
        terrain_grid_directory=directory, terrain_coordinate_epoch=2010)
    explanation = plan.explain()["vertical_datum"]
    assert explanation["source_crs"] == raster.CRS.from_wkt(source_wkt).to_wkt("WKT2_2019")
    assert explanation["epoch"] == 2010
    assert explanation["grid_directory"] == str(directory)
    return rpc, terrain, plan, values, expected


class FullCrsOperations(unittest.TestCase):
    def test_ordinary_and_reusable_both_directions(self):
        compared = 0
        for source, target, src_grid, dst_grid, values, expected, method in full_crs_cases():
            with self.subTest(source=source, target=target, method=method):
                backing = np.full((3, 6, 18), 241, dtype=values.dtype)
                out = backing[:, :, 1:17:2]
                result = raster.warp.reproject(values, out, src_crs=source, dst_crs=target,
                    src_transform=src_grid, dst_transform=dst_grid,
                    resampling=method, return_status=True)
                self.assertIs(result.data, out)
                check_pixels(out, expected, result.status, result.validity)
                np.testing.assert_array_equal(backing[:, :, ::2], 241)
                with closing(raster.lowlevel.Reproject(values.shape, out.shape, values.dtype, src_grid, dst_grid,
                        source_crs=source, destination_crs=target, resampling=method)) as plan:
                    explanation = plan.explain()
                    self.assertEqual(explanation["source_crs"], raster.CRS.from_wkt(source).to_wkt("WKT2_2019"))
                    self.assertEqual(explanation["destination_crs"], raster.CRS.from_wkt(target).to_wkt("WKT2_2019"))
                    output, valid, status = plan.warp(values, return_status=True)
                    check_pixels(output, expected, status, valid)
                compared += expected.size
        self.assertGreater(compared, 0)

    def test_canonical_mapping_foreign_and_declared_axes(self):
        values = np.arange(1, 13, dtype=np.uint16).reshape(3, 4)
        grid = raster.Affine(.01, 0, 93.2, 0, -.01, 10.3)
        wkt = reference_crs("EPSG:4326").ExportToWkt(["FORMAT=WKT2_2019"])
        class Foreign:
            calls = 0
            def to_wkt(self):
                self.calls += 1
                return wkt
        foreign = Foreign()
        foreign_ref = weakref.ref(foreign)
        with closing(raster.lowlevel.Reproject(values.shape, values.shape, values.dtype, grid, grid,
                source_crs=foreign, destination_crs={"init": "epsg:4326"})) as plan:
            self.assertEqual(foreign.calls, 1)
            del foreign
            gc.collect()
            self.assertIsNone(foreign_ref())
            output, valid, status = plan.warp(values, return_status=True)
            np.testing.assert_array_equal(output, values)
            np.testing.assert_array_equal(valid, True)
            np.testing.assert_array_equal(status, 0)
        crs84 = raster.CRS.from_user_input("OGC:CRS84")
        self.assertNotEqual(crs84, raster.CRS.from_epsg(4326))
        output = np.empty_like(values)
        raster.warp.reproject(values, output, src_transform=grid, dst_transform=grid,
                              src_crs=crs84, dst_crs=raster.CRS.from_epsg(4326))
        np.testing.assert_array_equal(output, values)

    def test_metadata_and_rpc_values_outlive_their_sources(self):
        values = np.arange(1, 13, dtype=np.uint16).reshape(3, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.tif"
            ds = gdal.GetDriverByName("GTiff").Create(str(path), 4, 3, 1, gdal.GDT_UInt16)
            ds.SetProjection(reference_crs("EPSG:4326").ExportToWkt())
            ds.SetGeoTransform((9.95, .001, 0., 20.05, 0., -.001))
            ds.GetRasterBand(1).WriteArray(values)
            ds = None
            with raster.open(path) as reader:
                crs, transform = reader.crs, reader.transform
            output = np.empty_like(values)
            raster.warp.reproject(values, output, src_crs=crs, dst_crs=crs,
                                  src_transform=transform, dst_transform=transform)
            np.testing.assert_array_equal(output, values)
        with raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
            proposal = raster.plan_rpc_grid(model, source_shape=(100, 100),
                destination_crs=reference_crs("EPSG:32632").ExportToWkt(["FORMAT=WKT2_2019"]),
                resolution=100)
        self.assertIsInstance(proposal.crs, raster.CRS)
        output = np.empty_like(values)
        raster.warp.reproject(values, output, src_crs=proposal.crs, dst_crs=proposal.crs,
            src_transform=proposal.transform, dst_transform=proposal.transform)
        np.testing.assert_array_equal(output, values)

    def test_non_epsg_rpc_envelope_matches_independent_projection(self):
        coefficients = identity_rpc_values()
        coefficients[4:6] = [10.25, 93.25]
        target = reference_crs(FOOT_TMERC)
        with raster.lowlevel.RpcModel.from_geotiff(coefficients) as model:
            proposal = raster.plan_rpc_grid(model, source_shape=(100, 100),
                destination_crs=target.ExportToWkt(["FORMAT=WKT2_2019"]), resolution=100)
        transform = osr.CoordinateTransformation(reference_crs("EPSG:4326"), target)
        # This affine RPC's inverse follows directly from its normalization and
        # single numerator coefficient, independently of the product Newton solve.
        boundary = []
        for t in np.linspace(0, 100, 9):
            for sample, line in ((t, 0), (t, 100), (0, t), (100, t)):
                lon = 93.25 + (sample - .5 - 50) * .1 / 100
                lat = 10.25 + (line - .5 - 40) * .2 / 200
                boundary.append(transform.TransformPoint(lon, lat)[:2])
        west, south = np.floor(np.min(boundary, axis=0) / 100) * 100
        east, north = np.ceil(np.max(boundary, axis=0) / 100) * 100
        self.assertEqual(proposal.transform, raster.Affine(100, 0, west, 0, -100, north))
        self.assertEqual(proposal.shape, (round((north - south) / 100), round((east - west) / 100)))
        self.assertEqual(proposal.crs, raster.CRS.from_wkt(target.ExportToWkt(["FORMAT=WKT2_2019"])))

    def test_rpc_geographic_datum_route_matches_independent_reference(self):
        target = reference_crs("EPSG:6318")
        wkt = target.ExportToWkt(["FORMAT=WKT2_2019"])
        with raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
            proposal = raster.plan_rpc_grid(model, source_shape=(100, 100),
                destination_crs=wkt, resolution=.001)
        operation = osr.CoordinateTransformation(reference_crs("EPSG:4326"), target)
        boundary = []
        for t in np.linspace(0, 100, 9):
            for sample, line in ((t, 0), (t, 100), (0, t), (100, t)):
                lon = 10 + (sample - .5 - 50) * .1 / 100
                lat = 20 + (line - .5 - 40) * .2 / 200
                boundary.append(operation.TransformPoint(lon, lat)[:2])
        west, south = np.floor(np.min(boundary, axis=0) / .001) * .001
        east, north = np.ceil(np.max(boundary, axis=0) / .001) * .001
        self.assertEqual(proposal.transform, raster.Affine(.001, 0, west, 0, -.001, north))
        self.assertEqual(proposal.shape, (round((north-south)/.001), round((east-west)/.001)))
        self.assertEqual(proposal.crs, raster.CRS.from_wkt(wkt))

    def test_complete_meaning_is_not_downgraded(self):
        values = np.ones((2, 3), np.uint16)
        for definition in (FOOT_TMERC.replace("+units=ft", "+units=us-ft"),
                           FOOT_TMERC.replace("+lon_0=93.25", "+lon_0=93.5"),
                           FOOT_TMERC.replace("+datum=WGS84", "+datum=NAD83"),
                           "EPSG:6318", "EPSG:4979", "EPSG:4978", "EPSG:5703", "EPSG:4326+5703"):
            with self.subTest(definition=definition):
                raster.CRS.from_user_input(definition)
                output = np.full_like(values, 241)
                with self.assertRaises(raster.UnsupportedError):
                    raster.warp.reproject(values, output, src_crs=definition, dst_crs=4326,
                        src_transform=raster.Affine.identity(), dst_transform=raster.Affine.identity())
                np.testing.assert_array_equal(output, 241)
        for definition in ("EPSG:4979", "EPSG:4326+5703", "EPSG:4978"):
            with self.assertRaises(raster.UnsupportedError):
                raster.lowlevel.Reproject(values.shape, values.shape, values.dtype,
                    raster.Affine.identity(), raster.Affine.identity(),
                    source_crs=definition, destination_crs=definition)
        epoch = 'COORDINATEMETADATA[' + raster.CRS.from_epsg(4326).to_wkt("WKT2_2019") + ',EPOCH[2020.0]]'
        with self.assertRaises(proj_errors.UnsupportedError):
            raster.warp.reproject(values, np.empty_like(values), src_crs=epoch, dst_crs=4326,
                src_transform=raster.Affine.identity(), dst_transform=raster.Affine.identity())
        with self.assertRaises(proj_errors.InvalidCrsError):
            raster.warp.reproject(values, np.empty_like(values), src_crs='GEOGCRS["broken"]', dst_crs=4326,
                src_transform=raster.Affine.identity(), dst_transform=raster.Affine.identity())
        with self.assertRaises(ValueError):
            raster.warp.reproject(values, np.empty_like(values), src_crs="EPSG:4326\0EPSG:4979", dst_crs=4326,
                src_transform=raster.Affine.identity(), dst_transform=raster.Affine.identity())
