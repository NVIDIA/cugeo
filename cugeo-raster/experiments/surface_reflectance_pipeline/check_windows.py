# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand pipeline window, native-capacity and allocation reference checks."""

from __future__ import annotations

from affine import Affine

import argparse
import importlib
import sys
import tempfile
import unittest

import numpy as np
from cugeo.raster import CugeoRasterError
from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceGeometryPlan
from python_tests.surface_geometry_fixtures import dem_file, safe_geometry


class PipelineGeometryChecks(unittest.TestCase):
    def setUp(self):
        import cupy as cp

        self.cp = cp
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.safe, self.z, self.a = safe_geometry(self.temp.name)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.shape = (9, 13)
        self.affine = (299995, 10, 0, 4700045, 0, -10)

    def test_pipeline_adjacent_geometry_resource_receipt(self):
        """On demand: every supplied product contributes its native staging budget."""
        import hashlib
        from pathlib import Path

        from check import check_geometry_receipt

        root = Path(self.temp.name)
        folder = root / "neighbor"
        folder.mkdir()
        neighbor, _, _ = safe_geometry(folder)
        dem = root / "N42W072.hgt"
        np.full((1201, 1201), 100, dtype=">i2").tofile(dem)
        resources = [
            path
            for product in (self.safe, neighbor)
            for path in (product / "MTD_MSIL1C.xml", product / "GRANULE/G/MTD_TL.xml")
        ] + [dem]
        configuration = {
            "l1c": str(self.safe),
            "l1c_neighbors": [str(neighbor)],
            "paths": {"dem": str(root), "hgt": str(dem)},
            "hashes": {"hgt": hashlib.sha256(dem.read_bytes()).hexdigest()},
            "calibration": {"band": "B04"},
            "destination": {
                "height": 3,
                "width": 5,
                "transform": (300040, 10, 0, 4700020, 0, -10),
                "crs": "EPSG:32619",
            },
            "geometry": {
                "hgt_cells": [(-72, 42)],
                "resource_sha256": {
                    str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in resources
                },
            },
        }
        with self.stream, NativeGeometry(configuration, stream=self.stream) as geometry:
            check_geometry_receipt(geometry.receipt, configuration)
            for change in (
                {"staging_bytes": geometry.receipt["staging_bytes"] + 1},
                {"resources": {}},
                {"viewing_policy": "per-band detector nodes"},
                {"viewing_detector": 8},
            ):
                with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                    check_geometry_receipt(geometry.receipt | change, configuration)

    def test_pipeline_source_coefficients_windows_reference(self):
        """On demand: bounded source windows preserve the GDAL/ndimage model."""
        import hashlib
        from types import SimpleNamespace

        from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceFieldSampler
        from cupyx.scipy.ndimage import map_coordinates
        from osgeo import osr

        cp = self.cp
        path, _, _ = dem_file(self.temp.name)
        resources = [
            self.safe / "MTD_MSIL1C.xml",
            self.safe / "GRANULE/G/MTD_TL.xml",
            path,
        ]
        configuration = {
            "destination": {
                "height": 11,
                "width": 15,
                "transform": self.affine,
                "crs": "EPSG:32619",
            },
            "geometry": {
                "hgt_cells": None,
                "resource_sha256": {
                    str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in resources
                },
            },
            "l1c": str(self.safe),
            "paths": {"dem": str(path)},
            "hashes": {"dem": hashlib.sha256(path.read_bytes()).hexdigest()},
        }
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for crs in (source, target):
            crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        forward = osr.CoordinateTransformation(source, target)
        inverse = osr.CoordinateTransformation(target, source)
        yy, xx = np.mgrid[:3, :4]
        lattice = np.asarray(
            forward.TransformPoints(
                np.column_stack(
                    ((300000 + xx * 40).ravel(), (4700040 - yy * 40).ravel())
                )
            )
        )[:, :2].reshape(3, 4, 2)
        shape, window_shape = (5, 7), (2, 3)
        y, x = np.mgrid[:11, :15]
        values = [
            (0.01 + x * 0.0003 + y * 0.0002).astype(np.float32),
            (0.7 + x * 0.001 + y * 0.0005).astype(np.float32),
            (0.1 + y * 0.002 + x * 0.0001).astype(np.float32),
        ]
        values[2][5, 5] = np.nan
        with (
            self.stream,
            NativeGeometry(
                configuration, stream=self.stream, source_window_shape=window_shape
            ) as geometry,
        ):
            registered = SimpleNamespace(
                source_shape=shape,
                longitude=cp.asarray(lattice[:, :, 0]),
                latitude=cp.asarray(lattice[:, :, 1]),
                offset=(-0.65, -0.85),
                step=(4, 4),
                convention="pixel_corner",
            )
            fields = tuple(cp.asarray(value) for value in values)
            output = geometry.source_coefficients(registered, fields)
            y, x = cp.indices(shape, dtype=cp.float64)
            positions = cp.asarray([(y + 1.35) / 4, (x + 1.15) / 4])
            dense = [
                map_coordinates(
                    v, positions, order=1, prefilter=False, mode="constant", cval=cp.nan
                ).get()
                for v in (registered.longitude, registered.latitude)
            ]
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
            expected = [
                map_coordinates(
                    v, indices, order=1, prefilter=False, mode="constant", cval=cp.nan
                ).get()
                for v in fields
            ]
            for actual, oracle in zip(output, expected):
                np.testing.assert_allclose(
                    actual.get(), oracle, rtol=0, atol=2e-7, equal_nan=True
                )
            args = {
                "offset": registered.offset,
                "step": registered.step,
                "convention": registered.convention,
                "stream": self.stream,
            }
            with SurfaceFieldSampler(
                shape=(11, 15),
                transform=Affine.from_gdal(*self.affine),
                epsg=32619,
                maximum_rows=int(np.prod(shape)),
            ) as whole:
                strided = tuple(
                    cp.empty((shape[0], shape[1] * 2), cp.float32)[:, ::2]
                    for _ in fields
                )
                whole.sample(
                    registered.longitude,
                    registered.latitude,
                    fields,
                    out=strided,
                    workspace=cp.empty((1, whole.workspace_bytes(shape)), cp.uint8),
                    **args,
                )
                for actual, oracle in zip(strided, expected):
                    np.testing.assert_allclose(
                        actual.get(), oracle, rtol=0, atol=2e-7, equal_nan=True
                    )
            # SurfaceFieldSampler's declared capacity bounds each submitted window.
            with self.assertRaises(CugeoRasterError) as failure:
                geometry._field_sampler.sample(
                    registered.longitude,
                    registered.latitude,
                    fields,
                    out=output,
                    workspace=geometry.scratch,
                    **args,
                )
            self.assertEqual(failure.exception.code, 8)
            self.assertGreater(np.prod(shape), np.prod(window_shape))

    def test_pipeline_default_source_coefficient_capacity(self):
        """On demand: the default accepts a 256x1024-window query and fills edges."""
        import hashlib
        from types import SimpleNamespace

        from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceFieldSampler
        from osgeo import osr

        cp = self.cp
        path, _, _ = dem_file(self.temp.name)
        resources = [
            self.safe / "MTD_MSIL1C.xml",
            self.safe / "GRANULE/G/MTD_TL.xml",
            path,
        ]
        configuration = {
            "destination": {
                "height": 3,
                "width": 4,
                "transform": self.affine,
                "crs": "EPSG:32619",
            },
            "geometry": {
                "hgt_cells": None,
                "resource_sha256": {
                    str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in resources
                },
            },
            "l1c": str(self.safe),
            "paths": {"dem": str(path)},
            "hashes": {"dem": hashlib.sha256(path.read_bytes()).hexdigest()},
        }
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for crs in (source, target):
            crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        lon, lat, _ = osr.CoordinateTransformation(source, target).TransformPoint(
            self.affine[0] + 1.5 * self.affine[1],
            self.affine[3] + 1.5 * self.affine[5],
        )
        y, x = np.mgrid[:3, :4]
        values = [
            (0.1 + 0.001 * x + 0.002 * y).astype(np.float32),
            (0.7 - 0.001 * x + 0.003 * y).astype(np.float32),
            np.full((3, 4), 0.2, np.float32),
        ]
        values[2][1, 1] = np.nan
        expected = (0.103, 0.702, np.nan)
        with (
            self.stream,
            NativeGeometry(configuration, stream=self.stream) as geometry,
        ):
            registered = SimpleNamespace(
                source_shape=(1031, 2053),
                longitude=cp.full((2, 2), lon, cp.float64),
                latitude=cp.full((2, 2), lat, cp.float64),
                offset=(0.5, 0.5),
                step=(4000, 4000),
                convention="pixel_corner",
            )
            fields = tuple(cp.asarray(value) for value in values)
            output = geometry.source_coefficients(registered, fields)
            for actual, oracle in zip(output, expected):
                np.testing.assert_allclose(actual.get(), oracle, rtol=0, atol=2e-7)
            args = {
                "offset": registered.offset,
                "step": registered.step,
                "convention": registered.convention,
                "stream": self.stream,
            }
            query_shape = (256, 1024)
            strided = tuple(
                cp.empty((query_shape[0], 2 * query_shape[1]), cp.float32)[:, ::2]
                for _ in fields
            )
            work = cp.empty(
                (1, SurfaceFieldSampler.workspace_bytes(query_shape)), cp.uint8
            )
            geometry._field_sampler.sample(
                registered.longitude,
                registered.latitude,
                fields,
                out=strided,
                origin=(512, 256),
                workspace=work,
                **args,
            )
            for actual, oracle in zip(strided, expected):
                np.testing.assert_allclose(actual.get(), oracle, rtol=0, atol=2e-7)
            ample = cp.empty(
                (1, SurfaceFieldSampler.workspace_bytes(registered.source_shape)),
                cp.uint8,
            )
            with self.assertRaises(CugeoRasterError) as failure:
                geometry._field_sampler.sample(
                    registered.longitude,
                    registered.latitude,
                    fields,
                    out=output,
                    workspace=ample,
                    **args,
                )
            self.assertEqual(failure.exception.code, 8)

    def test_pipeline_illumination_allocation_is_bounded(self):
        """On demand: real pipeline allocations follow its documented window budget."""
        import hashlib
        from types import SimpleNamespace

        from osgeo import osr

        path, _, _ = dem_file(self.temp.name)
        resources = [
            self.safe / "MTD_MSIL1C.xml",
            self.safe / "GRANULE/G/MTD_TL.xml",
            path,
        ]
        c = {
            "destination": {
                "height": 3,
                "width": 4,
                "transform": self.affine,
                "crs": "EPSG:32619",
            },
            "geometry": {
                "hgt_cells": None,
                "resource_sha256": {
                    str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in resources
                },
            },
            "l1c": str(self.safe),
            "paths": {"dem": str(path)},
            "hashes": {"dem": hashlib.sha256(path.read_bytes()).hexdigest()},
        }
        cp = self.cp
        source, target = osr.SpatialReference(), osr.SpatialReference()
        source.ImportFromEPSG(32619)
        target.ImportFromEPSG(4326)
        for reference in (source, target):
            reference.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        lon, lat, _ = osr.CoordinateTransformation(source, target).TransformPoint(
            300040, 4700000
        )
        with self.stream:
            registered = SimpleNamespace(
                source_shape=(10001, 1025),
                longitude=cp.full((2, 2), lon, cp.float64),
                latitude=cp.full((2, 2), lat, cp.float64),
                offset=(0.5, 0.5),
                step=(20000, 20000),
                convention="pixel_corner",
            )
            allocations = []
            pool = cp.cuda.MemoryPool()

            def allocate(size):
                allocations.append(size)
                return pool.malloc(size)

            with (
                cp.cuda.using_allocator(allocate),
                NativeGeometry(
                    c, stream=self.stream, source_window_shape=(128, 256)
                ) as geometry,
            ):
                scratch_bytes = geometry.scratch.nbytes
                output = geometry.source_illumination(registered, "B04")
                # README: only the retained illumination plane scales with source extent.
                large = [size for size in allocations if size >= output.nbytes]
                self.assertEqual(large, [output.nbytes])
                self.assertEqual(
                    scratch_bytes,
                    SurfaceGeometryPlan.illumination_workspace_bytes((128, 256)),
                )
                self.assertLess(scratch_bytes, output.nbytes)
                self.assertEqual(geometry.receipt["prepared_maximum_rows"], 128 * 256)
                self.assertEqual(geometry.receipt["scratch_bytes"], scratch_bytes)
                info = geometry.receipt["source_illumination"]["B04"]
                self.assertEqual(info["output_bytes"], output.nbytes)
                self.assertEqual(
                    info["windows"],
                    len(range(0, 10001, 128)) * len(range(0, 1025, 256)),
                )
                self.assertEqual(info["maximum_window_pixels"], 128 * 256)
                self.assertEqual(output.shape, registered.source_shape)
                np.testing.assert_allclose(
                    output.get(), 1.03 * np.cos(np.deg2rad(35)), rtol=0, atol=8e-8
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="Check method names; omit to run all")
    args = parser.parse_args()
    loader = unittest.TestLoader()
    suite = (
        loader.loadTestsFromNames(args.cases, PipelineGeometryChecks)
        if args.cases
        else loader.loadTestsFromTestCase(PipelineGeometryChecks)
    )
    if loader.errors or not suite.countTestCases():
        parser.error("No runnable checks or an unknown check selection")
    try:
        import cupy as cp
        from geometry import NativeGeometry as geometry_type

        importlib.import_module("osgeo.gdal")
        importlib.import_module("cupyx.scipy.ndimage")
    except ImportError as error:
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise unittest.SkipTest("CUDA device unavailable")
    except (cp.cuda.runtime.CUDARuntimeError, unittest.SkipTest) as error:
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    global NativeGeometry
    NativeGeometry = geometry_type
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun:
        return 1
    return 77 if result.skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
