# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import unittest

import numpy as np
import pyproj

import cugeo.proj
from cugeo.proj import _core


class TestGeocentricAbi(unittest.TestCase):
    def test_additive_layouts_are_size_tagged_and_three_dimensional(self):
        self.assertEqual(_core._GeocentricPlanOptions.abi_size.offset, 0)
        self.assertEqual(_core._GeocentricPlan.argument_layout_version.offset, 0)
        self.assertEqual(_core._Io3d.abi_size.offset, 0)
        self.assertEqual(ct.sizeof(_core._GeocentricPlanOptions), 32)
        self.assertEqual(ct.sizeof(_core._GeocentricPlan), 96)

    def test_exact_catalog_and_explain_fail_closed(self):
        with self.assertRaises(cugeo.proj.UnsupportedError):
            cugeo.proj.GeocentricTransformer.from_crs(4326, 4979)
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4979, 4978)
        explain = transformer.explain()
        self.assertEqual(explain["schema"], "cugeo.proj.geocentric-plan.v1")
        self.assertEqual(explain["source_crs"], "EPSG:4979")
        self.assertEqual(explain["target_crs"], "EPSG:4978")
        self.assertEqual(explain["method"], "EPSG:9602")
        self.assertEqual(explain["direction"], "forward")
        self.assertEqual(
            explain["proj_selection"]["raw_stages"][0]["method_code"], "9602"
        )
        transformer.close()

        promotion = cugeo.proj.GeocentricTransformer.from_crs(4326, 4978)
        promoted_explain = promotion.explain()
        self.assertEqual(promoted_explain["source_crs"], "EPSG:4326")
        self.assertEqual(promoted_explain["target_crs"], "EPSG:4978")
        self.assertEqual(promoted_explain["dimensions"], 2)
        self.assertEqual(
            promoted_explain["height_policy"], "explicit-ellipsoidal-height-zero"
        )
        self.assertEqual(
            promoted_explain["proj_selection"]["raw_stages"][0]["method_code"],
            "9602",
        )
        promotion.close()

        projected = cugeo.proj.GeocentricTransformer.from_crs(3857, 4978)
        projected_explain = projected.explain()
        self.assertEqual(projected_explain["source_crs"], "EPSG:3857")
        self.assertEqual(projected_explain["dimensions"], 2)
        self.assertEqual(projected_explain["method"], "INVERSE(EPSG):1024 + EPSG:9602")
        self.assertEqual(
            [
                stage["method_code"]
                for stage in projected_explain["proj_selection"]["raw_stages"]
            ],
            ["1024", "9602"],
        )
        projected.close()

        utm = cugeo.proj.GeocentricTransformer.from_crs(32631, 4978)
        utm_explain = utm.explain()
        self.assertEqual(utm_explain["source_crs"], "EPSG:32631")
        self.assertEqual(utm_explain["dimensions"], 2)
        self.assertEqual(utm_explain["method"], "INVERSE(EPSG):9807 + EPSG:9602")
        self.assertEqual(
            [
                stage["method_code"]
                for stage in utm_explain["proj_selection"]["raw_stages"]
            ],
            ["9807", "9602"],
        )
        utm.close()

    def test_height_zero_promotion_is_a_two_input_host_profile(self):
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4326, 4978)
        longitude = np.asarray([0.0, 90.0, 2.2945], dtype=np.float64)
        latitude = np.asarray([0.0, 0.0, 48.8584], dtype=np.float64)
        actual = transformer.transform(longitude, latitude)
        oracle = pyproj.Transformer.from_crs(4326, 4978, always_xy=True)
        expected = oracle.transform(longitude, latitude, np.zeros(3))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-9)
        with self.assertRaisesRegex(ValueError, "does not accept a z array"):
            transformer.transform(longitude, latitude, np.zeros(3))
        transformer.close()

    def test_web_mercator_height_zero_is_a_two_input_host_profile(self):
        transformer = cugeo.proj.GeocentricTransformer.from_crs(3857, 4978)
        easting = np.asarray(
            [0.0, 10_018_754.171394622, 20_037_508.342789244],
            dtype=np.float64,
        )
        northing = np.asarray([0.0, 0.0, 20_037_508.342789248], dtype=np.float64)
        actual = transformer.transform(easting, northing)
        oracle = pyproj.Transformer.from_crs(3857, 4978, always_xy=True)
        expected = oracle.transform(easting, northing, np.zeros(3))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-9)

        outside = np.nextafter(20_037_508.342789244, np.inf)
        _, _, _, status = transformer.transform(
            np.asarray([outside, np.nan]),
            np.asarray([0.0, 0.0]),
            return_status=True,
        )
        np.testing.assert_array_equal(
            status,
            [cugeo.proj.RowStatus.OUT_OF_DOMAIN, cugeo.proj.RowStatus.INVALID_INPUT],
        )
        with self.assertRaisesRegex(ValueError, "does not accept a z array"):
            transformer.transform(easting, northing, np.zeros(3))
        transformer.close()

    def test_utm31n_height_zero_uses_reference_computational_checks(self):
        transformer = cugeo.proj.GeocentricTransformer.from_crs(32631, 4978)
        easting = np.asarray(
            [
                166_021.44308054057,
                500_000.000000001,
                833_978.5569194613,
                448_252.0013753649,
            ],
            dtype=np.float64,
        )
        northing = np.asarray([0.0, 0.0, 0.0, 5_411_954.909947274], dtype=np.float64)
        actual = transformer.transform(easting, northing)
        oracle = pyproj.Transformer.from_crs(32631, 4978, always_xy=True)
        expected = oracle.transform(easting, northing, np.zeros(easting.size))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-9)

        x = np.asarray([100000.,900000.,500000.,np.nextafter(100000.,-np.inf),199980.,1e300,np.nan])
        y = np.asarray([0.,0.,9400000.,0.,3100020.,0.,0.])
        output = transformer.transform(x,y,return_status=True)
        np.testing.assert_array_equal(output[3], [0,0,0,0,0,3,2])
        expected = oracle.transform(x[:5],y[:5],np.zeros(5),errcheck=True)
        error = np.sqrt(sum((output[i][:5]-expected[i])**2 for i in range(3)))
        self.assertTrue(np.isfinite(error).all())
        self.assertLessEqual(float(np.max(error)),1e-6)
        self.assertTrue(all(np.isnan(v[5:]).all() for v in output[:3]))
        with self.assertRaisesRegex(ValueError, "does not accept a z array"):
            transformer.transform(easting, northing, np.zeros(easting.size))
        transformer.close()

    def test_host_path_preserves_status_precedence_and_analytic_anchors(self):
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4979, 4978)
        longitude = np.asarray([0.0, 90.0, np.nan, 0.0], dtype=np.float64)
        latitude = np.asarray([0.0, 0.0, 0.0, 91.0], dtype=np.float64)
        height = np.zeros(4, dtype=np.float64)
        validity = np.asarray([True, True, False, True])
        x, y, z, status = transformer.transform(
            longitude,
            latitude,
            height,
            validity=validity,
            return_status=True,
        )
        np.testing.assert_array_equal(
            status,
            [
                cugeo.proj.RowStatus.OK,
                cugeo.proj.RowStatus.OK,
                cugeo.proj.RowStatus.NULL_INPUT,
                cugeo.proj.RowStatus.OUT_OF_DOMAIN,
            ],
        )
        np.testing.assert_allclose(
            [[x[0], y[0], z[0]], [x[1], y[1], z[1]]],
            [[6_378_137.0, 0.0, 0.0], [0.0, 6_378_137.0, 0.0]],
            rtol=0.0,
            atol=1.0e-9,
        )
        self.assertTrue(np.all(np.isnan([x[2], y[2], z[2], x[3], y[3], z[3]])))
        transformer.close()

    def test_host_numeric_inputs_are_widened_to_float64(self):
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4979, 4978)
        output = transformer.transform(
            np.asarray([0, 90], dtype=np.int16),
            np.asarray([0.0, 0.0], dtype=np.float32),
            np.asarray([0, 0], dtype=np.int32),
        )
        self.assertTrue(all(value.dtype == np.float64 for value in output))
        np.testing.assert_allclose(
            output,
            [[6_378_137.0, 0.0], [0.0, 6_378_137.0], [0.0, 0.0]],
            rtol=0.0,
            atol=1.0e-9,
        )
        transformer.close()

    def test_nd_arrow_device_is_explicitly_rejected(self):
        transformer = object.__new__(cugeo.proj.GeocentricTransformer)
        with self.assertRaisesRegex(cugeo.proj.UnsupportedError, "three-dimensional"):
            transformer.transform_arrow_device(None)


class TestCudaGeocentric(unittest.TestCase):
    def setUp(self):
        try:
            import cupy as cp
        except ImportError as error:
            self.skipTest(str(error))
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"CUDA device is unavailable: {error}")
        self.cp = cp
        self.oracle = pyproj.Transformer.from_crs(4979, 4978, always_xy=True)

    def test_forward_and_inverse_agree_with_independent_proj(self):
        cp = self.cp
        longitude = np.asarray(
            [0.0, 90.0, 2.2945, -179.05402375716628], dtype=np.float64
        )
        latitude = np.asarray([0.0, 0.0, 48.8584, 51.23916842037738], dtype=np.float64)
        height = np.asarray([0.0, 0.0, 33.0, -199_993.41270646226])
        expected_ecef = self.oracle.transform(longitude, latitude, height)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            device_input = tuple(
                cp.asarray(value) for value in (longitude, latitude, height)
            )
        forward = cugeo.proj.GeocentricTransformer.from_crs(4979, 4978)
        execution = forward.transform_device(*device_input, stream=stream)
        output = execution.wait()
        execution.close()
        actual_ecef = tuple(cp.asnumpy(value) for value in output[:3])
        np.testing.assert_array_equal(cp.asnumpy(output[3]), cugeo.proj.RowStatus.OK)
        error = np.sqrt(
            sum((actual_ecef[index] - expected_ecef[index]) ** 2 for index in range(3))
        )
        self.assertLessEqual(float(np.max(error)), 1.0e-6)

        inverse = cugeo.proj.GeocentricTransformer.from_crs(4978, 4979)
        with stream:
            device_ecef = tuple(cp.asarray(value) for value in expected_ecef)
        execution = inverse.transform_device(*device_ecef, stream=stream)
        geographic = execution.wait()
        execution.close()
        np.testing.assert_array_equal(cp.asnumpy(geographic[3]), cugeo.proj.RowStatus.OK)
        reconstructed = self.oracle.transform(
            *(cp.asnumpy(value) for value in geographic[:3])
        )
        reference_inverse = pyproj.Transformer.from_crs(4978, 4979, always_xy=True)
        reference_ecef = self.oracle.transform(*reference_inverse.transform(*expected_ecef))
        inverse_error = np.sqrt(
            sum(
                (reconstructed[index] - reference_ecef[index]) ** 2 for index in range(3)
            )
        )
        self.assertLessEqual(float(np.max(inverse_error)), 1.0e-6)
        prepared = inverse.prepared_explain()
        self.assertEqual(prepared["schema"], "cugeo.proj.prepared-explain.v1")
        self.assertEqual(prepared["artifact_id"], "cuda-c-geocentric-fp64-v1")
        self.assertEqual(
            prepared["semantic_fingerprint"], inverse.explain()["semantic_fingerprint"]
        )
        forward.close()
        inverse.close()

    def test_device_numeric_inputs_are_widened_to_float64(self):
        cp = self.cp
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4979, 4978)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            inputs = (
                cp.asarray([0, 90], dtype=cp.int16),
                cp.asarray([0.0, 0.0], dtype=cp.float32),
                cp.asarray([0, 0], dtype=cp.int32),
            )
        execution = transformer.transform_device(*inputs, stream=stream)
        output = execution.wait()
        execution.close()
        self.assertTrue(all(value.dtype == cp.float64 for value in output[:3]))
        np.testing.assert_allclose(
            [cp.asnumpy(value) for value in output[:3]],
            [[6_378_137.0, 0.0], [0.0, 6_378_137.0], [0.0, 0.0]],
            rtol=0.0,
            atol=1.0e-6,
        )
        np.testing.assert_array_equal(cp.asnumpy(output[3]), cugeo.proj.RowStatus.OK)
        transformer.close()

    def test_inverse_accepts_exact_endpoints_and_rejects_adjacent_outside(self):
        cp = self.cp
        radius_min = 6_156_752.314245179
        radius_max = 6_578_137.0
        x = np.asarray(
            [
                radius_max,
                -radius_max,
                0.0,
                0.0,
                np.nextafter(radius_max, np.inf),
                0.0,
            ],
            dtype=np.float64,
        )
        y = np.zeros(x.size, dtype=np.float64)
        z = np.asarray(
            [
                0.0,
                0.0,
                radius_min,
                -radius_min,
                0.0,
                np.nextafter(radius_min, -np.inf),
            ],
            dtype=np.float64,
        )
        reference = pyproj.Transformer.from_crs(4978, 4979, always_xy=True)
        expected_height = reference.transform(x[:4], y[:4], z[:4])[2]
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            device = tuple(cp.asarray(value) for value in (x, y, z))
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4978, 4979)
        execution = transformer.transform_device(*device, stream=stream)
        try:
            result = execution.wait()
            status = cp.asnumpy(result[3])
            coordinates = tuple(cp.asnumpy(value) for value in result[:3])
        finally:
            execution.close()
            transformer.close()
        np.testing.assert_array_equal(
            status,
            [
                cugeo.proj.RowStatus.OK,
                cugeo.proj.RowStatus.OK,
                cugeo.proj.RowStatus.OK,
                cugeo.proj.RowStatus.OK,
                cugeo.proj.RowStatus.OUT_OF_DOMAIN,
                cugeo.proj.RowStatus.OUT_OF_DOMAIN,
            ],
        )
        np.testing.assert_allclose(
            coordinates[2][:4],
            expected_height,
            rtol=0.0,
            atol=0.0,
        )
        for values in coordinates:
            self.assertTrue(np.isnan(values[4:]).all())

    def test_height_zero_promotion_uses_two_device_inputs(self):
        cp = self.cp
        longitude = np.asarray([0.0, 90.0, 2.2945], dtype=np.float64)
        latitude = np.asarray([0.0, 0.0, 48.8584], dtype=np.float64)
        oracle = pyproj.Transformer.from_crs(4326, 4978, always_xy=True)
        expected = oracle.transform(longitude, latitude, np.zeros(3))
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            device_longitude = cp.asarray(longitude)
            device_latitude = cp.asarray(latitude)
        transformer = cugeo.proj.GeocentricTransformer.from_crs(4326, 4978)
        execution = transformer.transform_device(
            device_longitude, device_latitude, stream=stream
        )
        output = execution.wait()
        execution.close()
        actual = tuple(cp.asnumpy(value) for value in output[:3])
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-6)
        np.testing.assert_array_equal(cp.asnumpy(output[3]), cugeo.proj.RowStatus.OK)
        transformer.close()

    def test_web_mercator_height_zero_uses_staged_device_execution(self):
        cp = self.cp
        easting = np.asarray(
            [0.0, 10_018_754.171394622, 20_037_508.342789244],
            dtype=np.float64,
        )
        northing = np.asarray([0.0, 0.0, 20_037_508.342789248], dtype=np.float64)
        oracle = pyproj.Transformer.from_crs(3857, 4978, always_xy=True)
        expected = oracle.transform(easting, northing, np.zeros(3))
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            device_easting = cp.asarray(easting)
            device_northing = cp.asarray(northing)
        transformer = cugeo.proj.GeocentricTransformer.from_crs(3857, 4978)
        execution = transformer.transform_device(
            device_easting, device_northing, stream=stream
        )
        output = execution.wait()
        execution.close()
        actual = tuple(cp.asnumpy(value) for value in output[:3])
        error = np.sqrt(sum((actual[i] - expected[i]) ** 2 for i in range(3)))
        self.assertLessEqual(float(np.max(error)), 1.0e-6)
        np.testing.assert_array_equal(cp.asnumpy(output[3]), cugeo.proj.RowStatus.OK)
        prepared = transformer.prepared_explain()
        self.assertEqual(
            [stage["method"] for stage in prepared["stage_sequence"]],
            ["INVERSE(EPSG):1024", "EPSG:9602"],
        )
        projection = cugeo.proj.Transformer.from_crs(3857, 4326)
        self.assertEqual(prepared["stage_sequence"][0]["argument_layout_version"],
                         projection.prepared_explain()["argument_layout_version"])
        projection.close()
        self.assertEqual(
            prepared["workspace_scratch"],
            {"kind": "two-fp64-ordinates-plus-status", "bytes_per_row": 17},
        )
        transformer.close()

    def test_utm31n_height_zero_uses_staged_device_execution(self):
        cp = self.cp
        easting = np.asarray(
            [166_021.44308054057, 500_000.000000001, 833_978.5569194613,
             199980., 99999., 500000., 1e300, np.nan],
            dtype=np.float64,
        )
        northing = np.asarray([0., 0., 0., 3100020., -5e-6, 1e16, 0., 0.])
        oracle = pyproj.Transformer.from_crs(32631, 4978, always_xy=True)
        expected = oracle.transform(easting[:6], northing[:6], np.zeros(6), errcheck=True)
        self.assertTrue(np.isfinite(expected).all())
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            device_easting = cp.asarray(easting)
            device_northing = cp.asarray(northing)
        transformer = cugeo.proj.GeocentricTransformer.from_crs(32631, 4978)
        execution = transformer.transform_device(
            device_easting, device_northing, stream=stream
        )
        output = execution.wait()
        execution.close()
        actual = tuple(cp.asnumpy(value) for value in output[:3])
        error = np.sqrt(sum((actual[i][:6] - expected[i]) ** 2 for i in range(3)))
        self.assertLessEqual(float(np.max(error)), 1.0e-6)
        np.testing.assert_array_equal(cp.asnumpy(output[3]), [0, 0, 0, 0, 0, 0, 3, 2])
        self.assertTrue(all(np.isnan(v[6:]).all() for v in actual))
        prepared = transformer.prepared_explain()
        self.assertEqual(
            [stage["method"] for stage in prepared["stage_sequence"]],
            ["INVERSE(EPSG):9807", "EPSG:9602"],
        )
        projection = cugeo.proj.Transformer.from_crs(32631, 4326)
        self.assertEqual(prepared["stage_sequence"][0]["argument_layout_version"],
                         projection.prepared_explain()["argument_layout_version"])
        projection.close()
        self.assertEqual(
            prepared["cuda_artifacts"],
            ["cuda-c-poder-engsager6-v2", "cuda-c-geocentric-fp64-v1"],
        )
        self.assertEqual(
            prepared["workspace_scratch"],
            {"kind": "two-fp64-ordinates-plus-status", "bytes_per_row": 17},
        )
        transformer.close()


if __name__ == "__main__":
    unittest.main()
