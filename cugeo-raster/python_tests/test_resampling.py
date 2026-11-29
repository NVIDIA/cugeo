# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public resampling admission and analytic pixel checks.

Interface definitions: Rasterio 1.4.4 rasterio/enums.py. Pixel expectations
use analytic source models and the separately pinned GDAL 3.8.4 edge corpus.
"""

import enum
import importlib.util
import inspect
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack

import numpy as np

import cugeo.raster as raster
from cugeo.raster import cuda, lowlevel
from cugeo.raster.io.jpeg2000 import Jpeg2000Source


R = raster.enums.Resampling
IDENTITY = raster.Affine.identity()
NAMES = (
    "nearest", "bilinear", "cubic", "cubic_spline", "lanczos", "average",
    "mode", "gauss", "max", "min", "med", "q1", "q3", "sum", "rms",
)


class Foreign(enum.IntEnum):
    # Names deliberately disagree; external enums are interpreted by value.
    bilinear = 0
    nearest = 1


class IndexScalar:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


def affine(**kwargs):
    return lowlevel.AffineWarp((2, 2), (2, 2), np.uint16, IDENTITY, **kwargs)


def reproject(**kwargs):
    return lowlevel.Reproject(
        (2, 2), (2, 2), np.uint16, IDENTITY,
        raster.Affine.from_gdal(0, 111319.49079327357, 0, 0, 0, 111325.1428663851),
        source_crs=4326, destination_crs=3857, **kwargs,
    )


def terrain(**kwargs):
    return lowlevel.Terrain.raster(
        shape=(2, 2), transform=IDENTITY, crs=4326, dtype=np.float32, **kwargs,
    )


def cog(**kwargs):
    profile = raster.RasterWriteProfile(
        driver="COG", width=4, height=4, count=1, dtype="uint16",
        block_shape=(16, 16), overview_factors=(2,), colorinterp=("gray",), **kwargs,
    )
    with tempfile.TemporaryDirectory() as directory:
        writer = raster.open(pathlib.Path(directory) / "admission.tif", "w", profile=profile)
        writer.abort()
    return profile


class TestResampling(unittest.TestCase):
    def test_enum_definition_and_export_identity(self):
        self.assertIs(R, raster.enums.Resampling)
        for namespace in (raster, raster.io):
            self.assertFalse(hasattr(namespace, "Resampling"))
            self.assertNotIn("Resampling", namespace.__all__)
        self.assertTrue(issubclass(R, enum.IntEnum))
        self.assertEqual(tuple(R.__members__), NAMES)
        self.assertEqual(tuple(map(int, R)), tuple(range(len(NAMES))))
        for member in R:
            self.assertIs(R(int(member)), member)

    def test_pickle_canonical_identity_in_fresh_interpreters(self):
        for first in ("cugeo.raster.enums", "cugeo.raster.io"):
            for name in ("Resampling", *NAMES):
                with self.subTest(first=first, name=name):
                    script = """
import importlib
import pickle
import sys

importlib.import_module(sys.argv[1])
from cugeo.raster.enums import Resampling
value = Resampling if sys.argv[2] == "Resampling" else Resampling.__members__[sys.argv[2]]
assert pickle.loads(pickle.dumps(value)) is value
assert Resampling.__module__ == "cugeo.raster.enums"
"""
                    subprocess.run([sys.executable, "-c", script, first, name], check=True)

    def test_integer_scalar_inputs_and_native_mapping_pixels(self):
        source = np.array([[0, 40], [80, 120]], dtype=np.uint16)
        # Center (1,1) selects 120 with nearest, or averages all four to 60.
        transform = raster.Affine.from_gdal(0.5, 1, 0, 0.5, 0, 1)
        values = (
            R.nearest, R.bilinear, 0, 1, Foreign.bilinear, Foreign.nearest,
            IndexScalar(0), IndexScalar(1),
            *(dtype(index) for dtype in (
                np.int8, np.int16, np.int32, np.int64,
                np.uint8, np.uint16, np.uint32, np.uint64,
            ) for index in (0, 1)),
        )
        for value in values:
            with self.subTest(value=repr(value)):
                expected = 120 if int(value.__index__()) == 0 else 60
                plan = lowlevel.AffineWarp(
                    source.shape, (1, 1), source.dtype, transform, resampling=value,
                )
                try:
                    self.assertIs(plan.resampling, R(value.__index__()))
                    # docs/api-contract.md: affine plan explanation method text.
                    self.assertEqual(plan.explain()["interpolation"], R(value.__index__()).name)
                    self.assertFalse(hasattr(plan, "interpolation"))
                    pixels, valid, status = plan.warp(source, return_status=True)
                    np.testing.assert_array_equal(pixels, [[expected]])
                    np.testing.assert_array_equal(valid, [[True]])
                    np.testing.assert_array_equal(status, [[0]])
                finally:
                    plan.close()
                out = np.full((1, 1), 999, np.uint16)
                self.assertIs(raster.warp_affine(source, transform, out=out, resampling=value), out)
                np.testing.assert_array_equal(out, [[expected]])

    def test_invalid_inputs_are_distinct_from_unavailable_methods(self):
        invalid = (
            True, False, np.bool_(True), "nearest", "bilinear", b"nearest",
            0.0, 1.0, np.float32(1), None, [], {}, (0,),
            np.array(0), np.array([0]), np.array([[1]]), object(),
        )
        factories = (affine, reproject, terrain,
                     lambda **kw: cuda.SampleMinimumSpec(2, 2, (IDENTITY,) * 4, **kw))
        for value in invalid:
            for factory in factories:
                with self.subTest(value=repr(value), factory=factory):
                    with self.assertRaises(TypeError):
                        factory(resampling=value)
            if value is not None:
                with self.assertRaises(TypeError):
                    cog(overview_resampling=value)
        for value in (-1, 15, 2**100, np.int64(-2)):
            for factory in factories:
                with self.subTest(value=value, factory=factory):
                    with self.assertRaises(ValueError):
                        factory(resampling=value)
            with self.assertRaises(ValueError):
                cog(overview_resampling=value)

    def test_mapping_overview_text_is_invalid_before_output(self):
        creation = dict(driver="COG", width=4, height=4, count=1, dtype="uint16",
                        block_shape=(16, 16), overview_factors=(2,))
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "output.tif"
            path.write_bytes(b"preserve destination")
            for value in ("nearest", "NEAREST", "bilinear", "foo", ""):
                for copied in (False, True):
                    with self.subTest(value=value, copied=copied):
                        mapping = dict(creation, overview_resampling=value)
                        options = {"profile": mapping} if copied else mapping
                        with self.assertRaises(TypeError):
                            raster.open(path, "w", **options)
                        self.assertEqual(path.read_bytes(), b"preserve destination")

    def test_foreign_index_arrays_are_rejected_without_output_mutation(self):
        def array_protocol(self, *args, **kwargs):
            raise AssertionError("array pixels and protocol descriptors must not be accessed")

        source = np.array([[0, 40], [80, 120]], np.uint16)
        for protocol in (
            "__array__", "__array_interface__", "__array_struct__",
            "__cuda_array_interface__", "__dlpack__",
        ):
            attribute = property(array_protocol) if protocol in (
                "__array_interface__", "__array_struct__", "__cuda_array_interface__"
            ) else array_protocol
            array_type = type("ForeignIndexArray", (IndexScalar,), {protocol: attribute})
            for index in (0, 1, 15):
                value = array_type(index)
                with self.subTest(protocol=protocol, index=index):
                    out = np.full_like(source, 999)
                    try:
                        with self.assertRaises(TypeError):
                            raster.warp_affine(source, IDENTITY, out=out, resampling=value)
                    finally:
                        np.testing.assert_array_equal(out, 999)
                    for factory in (affine, reproject, terrain):
                        with self.assertRaises(TypeError):
                            factory(resampling=value)
                    with self.assertRaises(TypeError):
                        cog(overview_resampling=value)

    def test_unavailable_methods_on_identity_paths_before_work(self):
        source = np.array([[11, 12], [13, 14]], np.uint16)
        out = np.full_like(source, 999)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "input.tif"
            with raster.open(path, "w", profile=raster.RasterWriteProfile(
                driver="GTiff", width=2, height=2, count=1, dtype=source.dtype, colorinterp=("gray",),
            )) as writer:
                writer.write(source, indexes=1)
            with raster.open(path) as reader, Jpeg2000Source(
                "tests/data/jpeg2000/geojp2_u8_c1.jp2"
            ) as jp2:
                for method in tuple(R)[2:]:
                    calls = (
                        lambda: affine(resampling=method),
                        lambda: reproject(resampling=method),
                        lambda: terrain(resampling=method),
                        lambda: raster.OrthorectificationPlan(
                            None, None, source_shape=(2, 2), destination_shape=(2, 2),
                            dtype=np.uint16, destination_transform=IDENTITY,
                            destination_crs=4326, resampling=method,
                        ),
                        lambda: cuda.SampleMinimumSpec(2, 2, (IDENTITY,) * 4, resampling=method),
                        lambda: reader.read(1, out=out, resampling=method),
                        lambda: reader.read(out=out, indexes=1, resampling=method),
                        lambda: raster.warp_affine(source, IDENTITY, out=out, resampling=method),
                    lambda: raster.warp.reproject(
                            source, out, src_transform=IDENTITY, src_crs=4326,
                            dst_transform=IDENTITY, dst_crs=4326, resampling=method,
                        ),
                        lambda: raster.orthorectify(
                            path, path, out=out, destination_transform=IDENTITY,
                            destination_crs=4326, terrain_vertical_reference="wgs84_ellipsoid",
                            resampling=method,
                        ),
                        lambda: raster.orthorectify(
                            path, path, out=out, destination_transform=IDENTITY,
                            destination_crs=4326, terrain_vertical_reference="wgs84_ellipsoid",
                            terrain_resampling=method,
                        ),
                        lambda: jp2.prepare_affine_device(
                            destination_shape=(1, 1), destination_to_source=IDENTITY,
                            context=1, stream=123, max_compressed_bytes=4096,
                            resampling=method,
                        ),
                    )
                    for call in calls:
                        with self.subTest(method=method, call=call):
                            with self.assertRaises(raster.UnsupportedError) as caught:
                                call()
                            self.assertEqual(caught.exception.code, 2)
                            self.assertIn(method.name, str(caught.exception))
                            np.testing.assert_array_equal(out, 999)

    def test_overview_admission_and_canonical_property(self):
        for value in (R.nearest, 0, np.uint64(0), Foreign.bilinear, IndexScalar(0)):
            self.assertIs(cog(overview_resampling=value).overview_resampling, R.nearest)
        for method in tuple(R)[1:]:
            with self.subTest(method=method):
                with self.assertRaises(raster.UnsupportedError) as caught:
                    cog(overview_resampling=method)
                self.assertEqual(caught.exception.code, 2)
        with self.assertRaises(ValueError):
            cog()
        plain = raster.RasterWriteProfile(driver="GTiff", width=2, height=2, count=1, dtype="uint8", colorinterp=("gray",))
        self.assertIsNone(plain.overview_resampling)

    def test_ordinary_reads_normalize_before_direct_decode_or_sampling(self):
        source = np.array([[0, 40], [80, 120]], np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "input.tif"
            with raster.open(path, "w", profile=raster.RasterWriteProfile(
                driver="GTiff", width=2, height=2, count=1, dtype="uint16", colorinterp=("gray",),
            )) as writer:
                writer.write(source, indexes=1)
            with raster.open(path) as reader:
                for value in (R.nearest, R.bilinear, 0, 1, np.int16(0), np.uint64(1),
                              Foreign.bilinear, Foreign.nearest, IndexScalar(0), IndexScalar(1)):
                    method = R(value.__index__())
                    with self.subTest(value=repr(value)):
                        pixels, receipt = reader.read(
                            1, out=np.empty_like(source), resampling=value, return_receipt=True,
                        )
                        np.testing.assert_array_equal(pixels, source)
                        self.assertEqual(receipt.resampling, method.name)
                        out = np.full((3, 3), 999, np.uint16)
                        reader.read(out=out, indexes=1, resampling=value)
                        expected = ([[0, 40, 40], [80, 120, 120], [80, 120, 120]]
                                    if method is R.nearest else
                                    [[0, 20, 40], [40, 60, 80], [80, 100, 120]])
                        np.testing.assert_array_equal(out, expected)
                for value in (True, np.bool_(False), "nearest", b"nearest", 0.0,
                              None, [], np.array(0), np.array([1])):
                    out = np.full_like(source, 999)
                    with self.subTest(value=repr(value)), self.assertRaises(TypeError):
                        reader.read(1, out=out, resampling=value)
                    np.testing.assert_array_equal(out, 999)
                for value in (-1, 15, 2**100):
                    with self.assertRaises(ValueError):
                        reader.read(1, resampling=value)

    def test_route_method_admission_precedes_cuda_buffer_access(self):
        # CUDA Array Interface is a caller-supplied boundary. No descriptor or
        # device allocation is needed when method admission rejects the call.
        class DeviceOutput:
            __cuda_array_interface__ = None

        output = DeviceOutput()
        for path, backend, admitted in (
            ("tests/data/sentinel2_bgr_10m_1001x1001.tif", None, (R.nearest, R.bilinear)),
            ("tests/data/jpeg2000/geojp2_u8_c1.jp2", "nvimagecodec", (R.nearest,)),
            ("tests/data/jpeg2000/geojp2_u8_c1.jp2", "nvjpeg2k", (R.nearest, R.bilinear)),
        ):
            with raster.open(path) as reader:
                for method in R:
                    if method in admitted:
                        continue
                    for out in (output, None):
                        with self.subTest(path=path, backend=backend, method=method, allocated=out is None):
                            with self.assertRaises(raster.UnsupportedError) as caught:
                                reader.read(out=out, backend=backend, resampling=method)
                            self.assertEqual(caught.exception.code, 2)
                            self.assertIn(method.name, str(caught.exception))
                if backend is not None:
                    info = reader.metadata.images[0]
                    host_output = np.empty(info.shape, dtype=info.dtype.value)
                    for method in R:
                        with self.assertRaises(raster.UnsupportedError) as caught:
                            reader.read(out=host_output, resampling=method)
                        self.assertEqual(caught.exception.code, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "output.tif"
            path.write_bytes(b"preserve destination")
            with self.assertRaises(raster.UnsupportedError) as caught:
                with raster.open(path, "w", profile=cog(overview_resampling=R.nearest)) as writer:
                    writer.write(output, indexes=1)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(path.read_bytes(), b"preserve destination")

    def test_native_plan_properties_defaults_and_identity_pixels(self):
        if not raster.diagnostics.capabilities()["orthorect_host"]:
            self.skipTest("orthorect host feature required for RPC and terrain plan execution")
        from python_tests.test_orthorect import identity_rpc_values

        for value in (R.nearest, R.bilinear, 0, 1, np.int32(0), np.uint64(1),
                      Foreign.bilinear, Foreign.nearest, IndexScalar(0), IndexScalar(1)):
            with self.subTest(value=repr(value)), ExitStack() as stack:
                method = R(value.__index__())
                dem = terrain(resampling=value)
                stack.callback(dem.close)
                self.assertIs(dem.resampling, method)
                # docs/api-contract.md: terrain and nested orthorectification fields.
                self.assertEqual(dem.explain()["interpolation"], method.name)
                rpc = lowlevel.RpcModel.from_geotiff(identity_rpc_values())
                stack.callback(rpc.close)
                plan = raster.OrthorectificationPlan(
                    rpc, dem, source_shape=(2, 2), destination_shape=(2, 2),
                    dtype=np.uint16, destination_transform=IDENTITY,
                    destination_crs=4326, resampling=value,
                )
                stack.callback(plan.close)
                self.assertIs(plan.resampling, method)
                explanation = plan.explain()
                self.assertEqual(explanation["image"]["interpolation"], method.name)
                self.assertEqual(explanation["terrain"]["interpolation"], method.name)
                self.assertFalse(hasattr(plan, "interpolation"))
                source = np.full((2, 2), 42, np.uint16)
                # A constant image and zero-height identity RPC have the same
                # answer under both methods, including strict terrain sampling.
                result = plan.warp(source, np.zeros((2, 2), np.float32), return_status=True)
                np.testing.assert_array_equal(result.data, source)
                np.testing.assert_array_equal(result.status, 0)
                rp = reproject(resampling=value)
                stack.callback(rp.close)
                self.assertIs(rp.resampling, method)
                np.testing.assert_array_equal(rp.warp(source), source)
                self.assertIs(cuda.SampleMinimumSpec(2, 2, (IDENTITY,) * 4, resampling=value).resampling, method)

    def test_reproject_native_method_pixels_match_gdal(self):
        try:
            from osgeo import gdal, osr
        except ImportError:
            self.skipTest("GDAL 3.8.4 is required for the reprojection pixel oracle")
        release = gdal.VersionInfo("RELEASE_NAME")
        if release != "3.8.4":
            self.skipTest(f"reprojection pixel oracle requires GDAL 3.8.4, found {release}")
        gdal.UseExceptions()
        osr.UseExceptions()

        source = np.tile(20 + 40 * np.arange(6, dtype=np.uint16), (4, 1))
        source_transform = (0, 1, 0, 2, 0, -1)
        metres_per_degree = 6378137.0 * math.pi / 180
        destination_transform = (
            0.75 * metres_per_degree, metres_per_degree, 0,
            0.5 * metres_per_degree, 0, -0.5 * metres_per_degree,
        )
        shape = (2, 4)
        geographic, mercator = osr.SpatialReference(), osr.SpatialReference()
        geographic.ImportFromEPSG(4326)
        mercator.ImportFromEPSG(3857)
        for crs in (geographic, mercator):
            crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        inverse = osr.CoordinateTransformation(mercator, geographic)
        source_x = 1.25 + np.arange(shape[1])
        # Web Mercator X is linear in longitude. Check the inverse geometry
        # against GDAL within 1e-12 source pixels for this small equatorial grid.
        for row in range(shape[0]):
            y = destination_transform[3] + (row + 0.5) * destination_transform[5]
            latitude = math.degrees(2 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2)
            for column, x in enumerate(source_x):
                projected_x = destination_transform[0] + (column + 0.5) * metres_per_degree
                lon, lat, _ = inverse.TransformPoint(projected_x, y)
                np.testing.assert_allclose(
                    (lon, 2 - lat), (x, 2 - latitude), rtol=0, atol=1e-12,
                )
                self.assertGreater(2 - lat, 1.5)
                self.assertLess(2 - lat, 2.5)

        nearest = np.broadcast_to(20 + 40 * np.floor(source_x), shape).astype(np.uint16)
        bilinear = np.broadcast_to(20 + 40 * (source_x - 0.5), shape).astype(np.uint16)
        self.assertTrue(np.all(nearest != bilinear))
        oracle_source = gdal.GetDriverByName("MEM").Create("", 6, 4, 1, gdal.GDT_UInt16)
        oracle_source.SetGeoTransform(source_transform)
        oracle_source.SetProjection(geographic.ExportToWkt())
        oracle_source.GetRasterBand(1).WriteArray(source)
        # Quarter-pixel X positions, repeated rows and a 40-DN slope keep all
        # contributors interior and integer results away from rounding ties.
        for method, algorithm, expected in (
            (R.nearest, gdal.GRA_NearestNeighbour, nearest),
            (R.bilinear, gdal.GRA_Bilinear, bilinear),
        ):
            with self.subTest(method=method):
                oracle = gdal.GetDriverByName("MEM").Create(
                    "", shape[1], shape[0], 1, gdal.GDT_UInt16,
                )
                oracle.SetGeoTransform(destination_transform)
                oracle.SetProjection(mercator.ExportToWkt())
                self.assertEqual(gdal.ReprojectImage(oracle_source, oracle, None, None, algorithm), 0)
                np.testing.assert_array_equal(oracle.ReadAsArray(), expected)
                plan = lowlevel.Reproject(
                    source.shape, shape, source.dtype,
                    raster.Affine.from_gdal(*source_transform),
                    raster.Affine.from_gdal(*destination_transform),
                    source_crs=4326, destination_crs=3857, resampling=method,
                )
                try:
                    values, validity, status = plan.warp(source, return_status=True)
                    np.testing.assert_array_equal(values, expected)
                    oracle_validity = oracle.GetRasterBand(1).GetMaskBand().ReadAsArray().astype(bool)
                    np.testing.assert_array_equal(validity, oracle_validity)
                    np.testing.assert_array_equal(status, np.zeros(shape, np.uint8))
                finally:
                    plan.close()

    def test_defaults_and_removed_keywords(self):
        for factory in (affine,):
            plan = factory()
            try:
                self.assertIs(plan.resampling, R.nearest)
            finally:
                plan.close()
        self.assertIs(cuda.SampleMinimumSpec(2, 2, (IDENTITY,) * 4).resampling, R.nearest)
        for function, default in (
            (raster.warp_affine, R.nearest), (raster.warp.reproject, R.nearest),
            (lowlevel.AffineWarp, R.nearest), (lowlevel.Reproject, R.nearest),
            (lowlevel.Terrain, R.bilinear), (raster.OrthorectificationPlan, R.bilinear),
            (raster.orthorectify, R.bilinear), (raster.io.DatasetReader.read, R.nearest),
            (Jpeg2000Source.prepare_affine_device, R.nearest),
        ):
            signature = inspect.signature(function)
            self.assertIs(signature.parameters["resampling"].default, default)
            self.assertNotIn("interpolation", signature.parameters)
            self.assertNotIn("terrain_interpolation", signature.parameters)
        self.assertIs(inspect.signature(raster.orthorectify).parameters["terrain_resampling"].default, R.bilinear)
        with self.assertRaises(TypeError):
            affine(interpolation="nearest")

    def test_optional_rasterio_enum_inputs(self):
        if importlib.util.find_spec("rasterio") is None:
            self.skipTest("test-only Rasterio 1.4.4 is unavailable")
        import rasterio
        if rasterio.__version__ != "1.4.4":
            self.skipTest(f"interface oracle requires Rasterio 1.4.4, found {rasterio.__version__}")
        print(f"Interface oracle: Rasterio {rasterio.__version__}, GDAL {rasterio.__gdal_version__}; no pixel oracle")
        self.assertEqual(tuple((m.name, int(m)) for m in R),
                         tuple((m.name, int(m)) for m in rasterio.enums.Resampling))
        for method in rasterio.enums.Resampling:
            if int(method) < 2:
                plan = affine(resampling=method)
                try:
                    self.assertIs(plan.resampling, R(int(method)))
                finally:
                    plan.close()
            else:
                with self.assertRaises(raster.UnsupportedError) as caught:
                    affine(resampling=method)
                self.assertEqual(caught.exception.code, 2)
