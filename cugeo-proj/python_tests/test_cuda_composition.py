# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import cugeo.proj


class TestCudaComposition(unittest.TestCase):
    def setUp(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy is unavailable")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"CUDA device is unavailable: {error}")
        self.cp = cp

    def test_validity_without_the_memory_pool_uses_word_padded_output(self):
        cp = self.cp
        x = np.array([3.0, 4.0, 5.0, 3.0, 3.0])
        y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        validity = np.array([True, True, False, True, True])
        with cugeo.proj.Transformer.from_crs(4326, 32631) as transformer:
            expected = transformer.transform(x, y, validity=validity, return_status=True)
            with cp.cuda.using_allocator(None):
                actual = transformer.transform_device(
                    x, y, validity=validity, return_status=True
                )
        for left, right in zip(expected[:2], actual[:2]):
            np.testing.assert_allclose(left, cp.asnumpy(right), rtol=0.0, atol=1e-6)
        np.testing.assert_array_equal(expected[2], cp.asnumpy(actual[2]))

    def test_projected_to_projected_device_parity_and_lifetime(self):
        transformer = cugeo.proj.Transformer.from_crs("EPSG:32631", "EPSG:3857")
        execution = None
        try:
            try:
                prepared = transformer.prepared_explain()
            except RuntimeError as error:
                self.skipTest(f"CUDA backend is unavailable: {error}")
            self.assertEqual(prepared["artifact_id"], "cuda-c-composed-fp64-v1")
            self.assertEqual(len(prepared["stage_sequence"]), 2)

            host_x = np.array([500000.0, 611280.650891, 100000.0, 500000.0])
            host_y = np.array([0.0, 110547.1057, 0.0, 0.0])
            validity = np.array([True, True, True, False])
            expected_x, expected_y, expected_status = transformer.transform(
                host_x, host_y, validity=validity, return_status=True
            )

            stream = self.cp.cuda.Stream(non_blocking=True)
            with stream:
                device_x = self.cp.asarray(host_x)
                device_y = self.cp.asarray(host_y)
                device_validity = self.cp.asarray(validity)
            execution = transformer.enqueue_device(
                device_x, device_y, validity=device_validity, stream=stream
            )
            with self.assertRaisesRegex(RuntimeError, "execution is outstanding"):
                transformer.close()
            device_x, device_y, device_status = execution.wait()
            np.testing.assert_array_equal(
                self.cp.asnumpy(device_status), expected_status
            )
            np.testing.assert_allclose(
                self.cp.asnumpy(device_x),
                expected_x,
                rtol=0.0,
                atol=1e-6,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                self.cp.asnumpy(device_y),
                expected_y,
                rtol=0.0,
                atol=1e-6,
                equal_nan=True,
            )
            execution.close()
            execution = None
        finally:
            if execution is not None:
                execution.close()
            transformer.close()

    def test_device_numeric_inputs_are_widened_on_the_selected_stream(self):
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        execution = None
        try:
            try:
                transformer.prepared_explain()
            except RuntimeError as error:
                self.skipTest(f"CUDA backend is unavailable: {error}")
            stream = self.cp.cuda.Stream(non_blocking=True)
            with stream:
                longitude = self.cp.asarray([3, 4], dtype=self.cp.int16)
                latitude = self.cp.asarray([0.0, 1.0], dtype=self.cp.float32)
            expected = transformer.transform(
                np.asarray([3.0, 4.0]), np.asarray([0.0, 1.0])
            )
            execution = transformer.enqueue_device(
                longitude, latitude, stream=stream
            )
            out_x, out_y, status = execution.wait()
            self.assertEqual(out_x.dtype, self.cp.float64)
            self.assertEqual(out_y.dtype, self.cp.float64)
            np.testing.assert_array_equal(
                self.cp.asnumpy(status), cugeo.proj.RowStatus.OK
            )
            np.testing.assert_allclose(
                self.cp.asnumpy(out_x), expected[0], rtol=0.0, atol=1.0e-6
            )
            np.testing.assert_allclose(
                self.cp.asnumpy(out_y), expected[1], rtol=0.0, atol=1.0e-6
            )
            execution.close()
            execution = None
        finally:
            if execution is not None:
                execution.close()
            transformer.close()

    def test_numpy_inputs_use_host_and_return_numpy(self):
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        try:
            try:
                transformer.prepared_explain()
            except RuntimeError as error:
                self.skipTest(f"CUDA backend is unavailable: {error}")
            result = transformer.transform(
                np.array([3, 4], dtype=np.int16),
                np.array([0.0, 1.0], dtype=np.float32),
                return_status=True,
            )
            self.assertTrue(all(isinstance(value, np.ndarray) for value in result))
            self.assertEqual(result[0].dtype, np.float64)
            self.assertEqual(result[1].dtype, np.float64)
            self.assertEqual(result[2].dtype, np.uint8)
            np.testing.assert_array_equal(result[2], cugeo.proj.RowStatus.OK)
        finally:
            transformer.close()

    def test_transform_device_accepts_numpy_and_returns_cupy(self):
        transformer = cugeo.proj.Transformer.from_crs(4326, 32631)
        try:
            try:
                transformer.prepared_explain()
            except RuntimeError as error:
                self.skipTest(f"CUDA backend is unavailable: {error}")
            stream = self.cp.cuda.Stream(non_blocking=True)
            out_x, out_y, status = transformer.transform_device(
                np.array([3, 4], dtype=np.int16),
                np.array([0.0, 1.0], dtype=np.float32),
                return_status=True,
                stream=stream,
            )
            self.assertTrue(
                all(
                    isinstance(value, self.cp.ndarray)
                    for value in (out_x, out_y, status)
                )
            )
            self.assertEqual(out_x.dtype, self.cp.float64)
            self.assertEqual(out_y.dtype, self.cp.float64)
            np.testing.assert_array_equal(
                self.cp.asnumpy(status), cugeo.proj.RowStatus.OK
            )
            transformer.close()
        finally:
            transformer.close()


if __name__ == "__main__":
    unittest.main()
