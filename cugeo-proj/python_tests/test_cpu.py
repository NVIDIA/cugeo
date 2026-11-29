# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import types
import unittest
from unittest import mock

import numpy as np
import pyproj

import cugeo.proj
from cugeo.proj._ffi.buffers import _device_bitmap


class TestCpu(unittest.TestCase):
    def test_empty_numpy_batches_return_empty_outputs(self):
        empty = np.empty(0, dtype=np.float64)
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        result = transformer.transform(empty, empty, return_status=True)
        self.assertEqual([value.shape for value in result], [(0,), (0,), (0,)])
        transformer.close()

        for source, dimensions in ((4979, 3), (4326, 2)):
            transformer = cugeo.proj.GeocentricTransformer.from_crs(source, 4978)
            inputs = (empty, empty, empty) if dimensions == 3 else (empty, empty)
            result = transformer.transform(*inputs, return_status=True)
            self.assertEqual(
                [value.shape for value in result],
                [(0,), (0,), (0,), (0,)],
            )
            transformer.close()

    def test_packed_device_bitmap_rejects_noncontiguous_storage(self):
        memory = types.SimpleNamespace(ptr=0x1000, size=4)
        data = types.SimpleNamespace(mem=memory, ptr=0x1000)
        packed = types.SimpleNamespace(
            data=data,
            dtype=types.SimpleNamespace(itemsize=1),
            ndim=1,
            size=2,
            strides=(2,),
        )
        with self.assertRaisesRegex(ValueError, "must be contiguous"):
            _device_bitmap(packed, 16)

    def test_transform_device_waits_and_closes_internal_execution(self):
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        closed = False

        class Execution:
            def wait(self):
                return (
                    np.array([1.0]),
                    np.array([2.0]),
                    np.array([cugeo.proj.RowStatus.OK], dtype=np.uint8),
                )

            def close(self):
                nonlocal closed
                closed = True

        with mock.patch.object(
            transformer, "enqueue_device", return_value=Execution()
        ) as enqueue:
            result = transformer.transform_device(
                np.array([3.0]), np.array([4.0])
            )

        self.assertEqual(len(result), 2)
        self.assertTrue(closed)
        enqueue.assert_called_once()
        transformer.close()

    def test_transformer_context_manager_closes_resources(self):
        with cugeo.proj.Transformer.from_crs(4326, 32631) as transformer:
            self.assertIsNotNone(transformer._backend)
        self.assertIsNone(transformer._backend)

    def test_numpy_uses_host_backend_regardless_of_cuda_extra(self):
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        with (
            mock.patch.dict("sys.modules", {"cupy": object()}),
            mock.patch.object(
                transformer,
                "transform_device",
                side_effect=AssertionError("device backend selected"),
            ),
        ):
            result = transformer.transform(
                np.array([3], dtype=np.int16),
                np.array([0], dtype=np.float32),
                validity=[True],
                return_status=True,
            )

        self.assertTrue(all(isinstance(value, np.ndarray) for value in result))
        expected = pyproj.Transformer.from_crs(4326, 32631, always_xy=True).transform(3.0,0.0,errcheck=True)
        self.assertLessEqual(float(np.hypot(result[0][0]-expected[0],result[1][0]-expected[1])),1e-6)
        self.assertEqual(result[1][0], 0.0)
        self.assertEqual(result[2].tolist(), [cugeo.proj.RowStatus.OK])
        transformer.close()

    def test_geocentric_numpy_uses_host_backend_when_cupy_is_importable(self):
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4326, 4978)
        with (
            mock.patch.dict("sys.modules", {"cupy": object()}),
            mock.patch.object(
                transformer,
                "transform_device",
                side_effect=AssertionError("device backend selected"),
            ),
        ):
            x, y, z, status = transformer.transform(
                np.array([0.0]),
                np.array([0.0]),
                return_status=True,
            )

        self.assertEqual(x.tolist(), [6378137.0])
        self.assertEqual(y.tolist(), [0.0])
        self.assertEqual(z.tolist(), [0.0])
        self.assertEqual(status.tolist(), [cugeo.proj.RowStatus.OK])
        transformer.close()

    def test_mixed_host_and_device_inputs_are_rejected(self):
        class DeviceArray:
            __cuda_array_interface__ = {}

        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        with self.assertRaisesRegex(TypeError, "all be host arrays or all be CuPy"):
            transformer.transform(np.array([3.0]), DeviceArray())
        transformer.close()

    def test_transform_and_explain(self):
        transformer = cugeo.proj.Transformer.from_crs("EPSG:4326", "EPSG:32631")
        x, y, status = transformer.transform(
            np.array([3.0, np.nan]), np.array([0.0, 0.0]), return_status=True
        )
        expected = pyproj.Transformer.from_crs(4326, 32631, always_xy=True).transform(3.0,0.0,errcheck=True)
        self.assertLessEqual(float(np.hypot(x[0]-expected[0],y[0]-expected[1])),1e-6)
        self.assertEqual(y[0], 0.0)
        self.assertTrue(np.isnan(x[1]) and np.isnan(y[1]))
        self.assertEqual(
            status.tolist(), [cugeo.proj.RowStatus.OK, cugeo.proj.RowStatus.INVALID_INPUT]
        )
        report = transformer.explain()
        self.assertEqual(report["source_crs"], "EPSG:4326")
        self.assertEqual(report["zone"], 31)
        self.assertFalse(report["network_enabled"])

    def test_positive_stride_and_null(self):
        base = np.array([3.0, 99.0, 4.0, 99.0, 5.0, 99.0])
        values = base[::2]
        out_x, out_y, status = cugeo.proj.Transformer.from_crs(4326, 32631).transform(
            values,
            np.array([0.0, 1.0, 2.0]),
            validity=[True, False, True],
            return_status=True,
        )
        self.assertEqual(status.tolist(), [0, 1, 0])
        self.assertTrue(np.isnan(out_x[1]) and np.isnan(out_y[1]))

    def test_real_numeric_inputs_are_widened_to_float64(self):
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        out_x, out_y, status = transformer.transform(
            np.array([3, 4], dtype=np.int16),
            np.array([0.0, 1.0], dtype=np.float32),
            return_status=True,
        )
        expected_x, expected_y = transformer.transform(
            np.array([3.0, 4.0], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
        )
        self.assertEqual(out_x.dtype, np.float64)
        self.assertEqual(out_y.dtype, np.float64)
        np.testing.assert_array_equal(status, cugeo.proj.RowStatus.OK)
        np.testing.assert_array_equal(out_x, expected_x)
        np.testing.assert_array_equal(out_y, expected_y)
        transformer.close()

    def test_complex_inputs_are_rejected_instead_of_discarding_imaginary_parts(self):
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        with self.assertRaisesRegex(TypeError, "real numeric"):
            transformer.transform(np.array([3.0 + 1.0j]), np.array([0.0]))
        transformer.close()

    def test_projected_to_projected_crs_string_composition(self):
        transformer = cugeo.proj.Transformer.from_crs("epsg:32631", "EPSG:3857")
        x, y, status = transformer.transform(
            np.array([500000.0]), np.array([0.0]), return_status=True
        )
        self.assertAlmostEqual(x[0], 6378137.0 * np.deg2rad(3.0), places=6)
        self.assertEqual(y[0], 0.0)
        self.assertEqual(status.tolist(), [cugeo.proj.RowStatus.OK])
        report = transformer.explain()
        self.assertEqual(report["direction"], "composition")
        self.assertEqual(len(report["stage_graph"]), 4)

    def test_wave2_oblique_laea_and_international_foot_lcc(self):
        oblique_laea = (
            "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 "
            "+datum=WGS84 +units=m +type=crs"
        )
        foot_lcc = (
            "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 "
            "+x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs"
        )
        foot = cugeo.proj.Transformer.from_crs("EPSG:4326", foot_lcc)
        x, y, status = foot.transform(
            np.array([-90.0]), np.array([35.0]), return_status=True
        )
        self.assertAlmostEqual(x[0], 1_000_000.0, delta=1.0e-8)
        self.assertAlmostEqual(y[0], 2_000_000.0, delta=1.0e-8)
        self.assertEqual(status.tolist(), [cugeo.proj.RowStatus.OK])
        self.assertEqual(foot.explain()["implementation_limits"]["parameters"]["x_unit_to_metre"], 0.3048)

        laea = cugeo.proj.Transformer.from_crs("EPSG:4326", oblique_laea)
        x, y, status = laea.transform(
            np.array([10.0, -170.0]),
            np.array([35.0, -35.0]),
            return_status=True,
        )
        expected = pyproj.Transformer.from_crs(
            "EPSG:4326", oblique_laea, always_xy=True
        ).transform(10.0, 35.0, errcheck=True)
        self.assertLessEqual(
            float(np.hypot(x[0] - expected[0], y[0] - expected[1])), 1e-6
        )
        self.assertLessEqual(float(np.hypot(x[0], y[0])), 1.0e-6)
        self.assertEqual(
            status.tolist(),
            [cugeo.proj.RowStatus.OK, cugeo.proj.RowStatus.OUT_OF_DOMAIN],
        )
        self.assertTrue(np.isnan(x[1]) and np.isnan(y[1]))

        composed = cugeo.proj.Transformer.from_crs(foot_lcc, oblique_laea)
        x, y, status = composed.transform(
            np.array([1_000_000.0]),
            np.array([2_000_000.0]),
            return_status=True,
        )
        self.assertEqual(status.tolist(), [cugeo.proj.RowStatus.OK])
        self.assertEqual(composed.explain()["direction"], "composition")

    def test_krovak_inverse_accepts_points_inside_the_country(self):
        longitude = np.array([14.42, 16.6, 18.2])
        latitude = np.array([50.08, 49.2, 49.8])
        for projected in ("EPSG:5513", "EPSG:5514"):
            with self.subTest(projected=projected):
                forward = cugeo.proj.Transformer.from_crs("EPSG:4156", projected)
                x, y, status = forward.transform(longitude, latitude, return_status=True)
                np.testing.assert_array_equal(status, 0)
                inverse = cugeo.proj.Transformer.from_crs(projected, "EPSG:4156")
                lon, lat, status = inverse.transform(x, y, return_status=True)
                np.testing.assert_array_equal(status, 0)
                np.testing.assert_allclose(lon, longitude, rtol=0, atol=1e-9)
                np.testing.assert_allclose(lat, latitude, rtol=0, atol=1e-9)

    def test_points_proj_places_outside_the_projection_domain_are_out_of_domain(self):
        radius = "+R=6371007.180918474 +units=m +type=crs"
        for target, point in (
            (f"+proj=ortho +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 {radius}", (170.7, -87.15)),
            (f"+proj=gnom +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 {radius}", (174.9, -71.0)),
        ):
            with self.subTest(target=target):
                transformer = cugeo.proj.Transformer.from_crs(
                    "+proj=longlat +R=6371007.180918474 +type=crs", target
                )
                x, y, status = transformer.transform(
                    np.array([point[0], 10.0]), np.array([point[1], 10.0]), return_status=True
                )
                np.testing.assert_array_equal(status, [3, 0])
                self.assertTrue(np.isnan(x[0]) and np.isnan(y[0]))

    def test_registry_is_machine_readable(self):
        data = cugeo.proj.capabilities()
        self.assertEqual(data["schema_version"], 4)
        self.assertEqual(len(data["target_families"]), 24)
        tmerc = next(item for item in data["operations"] if item["family"] == "tmerc")
        utm = next(item for item in tmerc["profiles"] if item["id"] == "wgs84-utm")
        self.assertEqual(utm["source"], "EPSG:4326")
        self.assertIn(utm["status"], {"implemented", "qualified"})

    def test_unsupported_is_explicit(self):
        with self.assertRaises(cugeo.proj.UnsupportedError):
            cugeo.proj.Transformer.from_crs(4326, 4978)


if __name__ == "__main__":
    unittest.main()
