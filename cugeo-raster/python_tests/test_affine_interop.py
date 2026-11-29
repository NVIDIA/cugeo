# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier Affine contract checks using analytic coordinates and native TIFF."""

from contextlib import closing
import dataclasses
import math
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import affine
import numpy as np
import cugeo.raster as raster


class AffineInteropTests(unittest.TestCase):
    def test_upstream_identity_and_mathematical_values(self):
        self.assertIs(raster.Affine, affine.Affine)
        self.assertIs(raster.io.Affine, affine.Affine)
        self.assertEqual(affine.__version__, "3.0.1")
        self.assertEqual(raster.Affine.__module__, "affine")
        transform = raster.Affine(2, 3, 5, -1, 4, 7)
        self.assertEqual(transform.to_gdal(), (5, 2, 3, 7, -1, 4))
        self.assertEqual(transform @ (11, 13), (66, 48))
        self.assertEqual(transform @ (11, 13, 1), (66, 48, 1))
        with self.assertWarns(PendingDeprecationWarning):
            self.assertEqual(transform * (11, 13), (66, 48))
        with self.assertRaises(ValueError):
            raster.Affine(2, 3, 5, -1, 4, 7, 1, 0, 1)
        self.assertEqual(tuple(transform), (2, 3, 5, -1, 4, 7, 0, 0, 1))
        self.assertEqual(raster.Affine(*tuple(transform)), transform)
        restored = pickle.loads(pickle.dumps(transform))
        self.assertIs(type(restored), affine.Affine)
        self.assertEqual(hash(restored), hash(transform))
        with self.assertRaises(AttributeError):
            transform.a = 9
        inverse_point = (~transform) @ (66, 48)
        for actual, expected in zip(inverse_point, (11, 13)):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12))
        shift = raster.Affine.translation(10, 20)
        scale = raster.Affine.scale(2, -3)
        self.assertEqual((shift @ scale) @ (4, 5), (18, 5))
        self.assertEqual((scale @ shift) @ (4, 5), (28, -75))

    def test_non_affine_public_arguments_are_type_errors(self):
        transform = raster.Affine(2, 3, 5, -1, 4, 7)
        values = [transform.to_gdal(), tuple(transform), list(transform),
                  iter(transform), np.eye(3), SimpleNamespace(a=1, b=0, c=0, d=0, e=1, f=0)]
        source = np.arange(6, dtype=np.uint16).reshape(2, 3)
        for value in values:
            with self.subTest(type=type(value)):
                with self.assertRaises(TypeError):
                    raster.warp_affine(source, value)
                with self.assertRaises(TypeError):
                    raster.lowlevel.AffineWarp(source.shape, source.shape, source.dtype, value)
                with self.assertRaises(TypeError):
                    raster.RasterWriteProfile(
                        "GTiff", 3, 2, 1, "uint16", transform=value,
                        crs=raster.CRS.from_epsg(32631), pixel_interpretation="area",
                        colorinterp=("gray",))
                with self.assertRaises(TypeError):
                    raster.cuda.SampleMinimumSpec(3, 2, (value,) * 4)

    def test_writer_metadata_plan_producer_consumer_chain(self):
        transform = raster.Affine(2, 3, 5, -1, 4, 7)
        source = np.arange(6, dtype=np.uint16).reshape(2, 3)
        profile = raster.RasterWriteProfile(
            "GTiff", 3, 2, 1, "uint16", transform=transform,
            crs=raster.CRS.from_epsg(32631), pixel_interpretation="area",
            colorinterp=("gray",))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.tif"
            with raster.open(path, "w", profile=profile) as writer:
                writer.write(source, indexes=1)
            with raster.open(path) as dataset:
                self.assertIs(type(dataset.transform), affine.Affine)
                self.assertEqual(dataset.transform.to_gdal(), (5, 2, 3, 7, -1, 4))
                profile = dataclasses.replace(profile, transform=dataset.transform)
                with raster.open(Path(directory) / 'copy.tif', "w", profile=profile) as writer:
                    writer.write(source, indexes=1)
                result = raster.warp_affine(source, (~dataset.transform) @ transform)
                np.testing.assert_array_equal(result, source)
                with closing(raster.lowlevel.AffineWarp((2, 3), (2, 3), "uint16", dataset.transform)) as plan:
                    self.assertIs(plan.destination_to_source, dataset.transform)
                    self.assertEqual(plan.explain()["destination_to_source"], [5, 2, 3, 7, -1, 4])

    def test_numerical_admission_stays_with_the_native_owner(self):
        accepted = [raster.Affine.scale(1, 1e-15), raster.Affine.scale(-1, 1),
                    raster.Affine.rotation(30) @ raster.Affine.shear(5),
                    raster.Affine.scale(1e-310)]
        for transform in accepted:
            with closing(raster.lowlevel.AffineWarp((2, 3), (2, 3), "uint16", transform)):
                pass
        tiny = raster.Affine.scale(1e-310)
        with self.assertRaises(affine.TransformNotInvertibleError):
            ~tiny
        for transform in [raster.Affine.scale(0, 1), raster.Affine(1, 1, 0, 1, 1 + 2**-52, 0),
                          raster.Affine.scale(float("nan")), raster.Affine.scale(float("inf"))]:
            with self.subTest(transform=transform):
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    raster.lowlevel.AffineWarp((2, 3), (2, 3), "uint16", transform)
                self.assertEqual(caught.exception.code, 1)
        singular = raster.Affine.scale(0, 1)
        spec = raster.cuda.SampleMinimumSpec(3, 2, (singular,) * 4)
        self.assertEqual(spec.transforms, (singular,) * 4)
        with closing(raster.TemporalComposite(
            {"height": 2, "width": 3, "transform": singular},
            bands=1, dtype="uint16", reducer=raster.Reducer.first_valid(),
        )) as plan:
            self.assertIs(plan.transform, singular)
        with self.assertRaises(ValueError):
            raster.cuda.SampleMinimumSpec(3, 2, (raster.Affine.scale(float("nan")),) * 4)

    def test_real_jpeg2000_metadata_and_partition_values(self):
        fixture = Path(__file__).resolve().parents[1] / "tests/data/jpeg2000/geojp2_u8_c1.jp2"
        with raster.io.jpeg2000.Jpeg2000Source(fixture) as source:
            self.assertIs(type(source.georeference.transform), affine.Affine)
            options = dict(max_compressed_bytes=1 << 24,
                           device_scratch_bytes=None, pinned_scratch_bytes=None)
            plan = source.affine_partition_plan(
                (source.info.height // 2, source.info.width // 2),
                raster.Affine.scale(2), 1, **options)
            self.assertEqual(plan[0][1].to_gdal(), (0, 2, 0, 0, 0, 2))
            self.assertEqual(plan[0][1] @ (3, 4), (6, 8))
            for value in [(0, 2, 0, 0, 0, 2), tuple(raster.Affine.scale(2))]:
                with self.assertRaises(TypeError):
                    source.affine_partition_plan((2, 3), value, 1, **options)
            for value in [raster.Affine.translation(1, 0), raster.Affine.rotation(30),
                          raster.Affine.scale(-1, 1)]:
                with self.assertRaises(raster.UnsupportedError):
                    source.affine_partition_plan((2, 3), value, 1, **options)

    def test_orthorectification_finite_destination_and_terrain_inverse(self):
        if not raster.diagnostics.capabilities()["orthorect_host"]:
            self.skipTest("requires the isolated orthorect host feature build")
        from python_tests.test_orthorect import host_plan
        sensor, terrain, identity_plan = host_plan()
        self.addCleanup(sensor.close)
        self.addCleanup(terrain.close)
        self.addCleanup(identity_plan.close)
        singular = raster.Affine.scale(0, 1)
        with raster.lowlevel.Orthorectify(
            sensor, terrain, source_shape=(2, 3), destination_shape=(2, 3),
            dtype="uint8", destination_transform=singular, destination_crs=4326,
        ) as plan:
            self.assertIs(plan.destination_transform, singular)
        for value in [singular, raster.Affine.scale(1e-310)]:
            with self.assertRaises(raster.CugeoRasterError) as caught:
                raster.lowlevel.Terrain.raster(
                    shape=(2, 3), transform=value, crs=4326, dtype="int16")
            self.assertEqual(caught.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
