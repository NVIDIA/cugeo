# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import pathlib
import unittest
from unittest import mock

import numpy as np

import cugeo.proj
from cugeo.proj import _core
from cugeo.proj._ffi.library import _lib


class TestHelmertAbi(unittest.TestCase):
    _CUDA_SOURCE = (
        pathlib.Path(__file__).resolve().parents[1]
        / "kernels/cuda/operations/helmert.cu"
    )

    def test_additive_layouts_are_size_tagged_without_changing_v1_io(self):
        self.assertEqual(_core._HelmertIo.abi_size.offset, 0)
        self.assertEqual(_core._Io3d.abi_size.offset, 0)
        self.assertEqual(_core._Io.abi_size.offset, 0)
        self.assertGreater(ct.sizeof(_core._HelmertIo), ct.sizeof(_core._Io))
        self.assertEqual(ct.sizeof(_core._HelmertPlan), 280)
        self.assertEqual(ct.sizeof(_core._HelmertIo), 528)
        self.assertEqual(_core._HelmertIo.input_validity.offset, 392)
        self.assertEqual(_core._HelmertIo.has_output_validity.offset, 524)

    def test_additive_opaque_lifecycle_symbols_are_exported(self):
        library = _lib()
        for symbol in (
            "cugeo_proj_helmert_prepare_cuda_v1",
            "cugeo_proj_helmert_prepared_release_v1",
            "cugeo_proj_helmert_workspace_create_v1",
            "cugeo_proj_helmert_workspace_release_v1",
            "cugeo_proj_helmert_enqueue_prepared_v1",
            "cugeo_proj_helmert_execution_query_v1",
            "cugeo_proj_helmert_execution_wait_v1",
            "cugeo_proj_helmert_execution_release_v1",
        ):
            self.assertTrue(hasattr(library, symbol), symbol)

    def test_preparation_preloads_both_selectable_kernels(self):
        source = self._CUDA_SOURCE.read_text()
        preload = source[source.index("cugeo_proj_error_code preload_helmert") :]
        preload = preload[: preload.index("cugeo_proj_error_code public_enqueue")]
        self.assertIn("helmert_transform_kernel_v1<false>", preload)
        self.assertIn("helmert_transform_kernel_v1<true>", preload)

    def test_prepared_enqueue_rejects_capture_before_submission(self):
        source = self._CUDA_SOURCE.read_text()
        enqueue = source[source.index("cugeo_proj_helmert_enqueue_prepared_v1_impl") :]
        capture_rejection = enqueue.index(
            "prepared Helmert enqueue does not support stream capture"
        )
        submission = enqueue.index("cugeo_proj_helmert_enqueue_with_event_v1_impl")
        self.assertLess(capture_rejection, submission)

    def test_failed_release_keeps_workspace_and_event_retryable(self):
        source = self._CUDA_SOURCE.read_text()
        release = source[
            source.index("cugeo_proj_helmert_execution_release_v1_impl") :
        ]
        release = release[: release.index("cugeo_proj_helmert_workspace_release_v1_impl")]
        self.assertLess(
            release.index("if (result != CUGEO_PROJ_SUCCESS) return result"),
            release.index("busy.store(false"),
        )
        workspace_release = source[
            source.index("cugeo_proj_helmert_workspace_release_v1_impl") :
        ]
        workspace_release = workspace_release[
            : workspace_release.index("cugeo_proj_helmert_enqueue_prepared_v1_impl")
        ]
        self.assertLess(
            workspace_release.index("if (release != CUGEO_PROJ_SUCCESS) return release"),
            workspace_release.index("cudaEventDestroy"),
        )

    def test_exact_crs_catalog_rejects_unregistered_pair(self):
        with self.assertRaises(cugeo.proj.UnsupportedError):
            cugeo.proj.HelmertTransformer.from_crs(4326, 4979)

    def test_nd_arrow_device_is_explicitly_rejected(self):
        helmert = object.__new__(cugeo.proj.HelmertTransformer)
        frame = object.__new__(cugeo.proj.FrameTransformer)
        with self.assertRaisesRegex(cugeo.proj.UnsupportedError, "3D/4D"):
            helmert.transform_arrow_device(None)
        with self.assertRaisesRegex(cugeo.proj.UnsupportedError, "three-dimensional"):
            frame.transform_arrow_device(None)


class TestCudaHelmert(unittest.TestCase):
    def setUp(self):
        try:
            import cupy as cp
            from pyproj import Transformer
        except ImportError as error:
            self.skipTest(str(error))
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"CUDA device is unavailable: {error}")
        self.cp = cp
        self.ProjTransformer = Transformer

    def assert_pipeline(self, transformer, pipeline, rows, epochs=None):
        cp = self.cp
        lon = cp.asarray([row[0] for row in rows], dtype=cp.float64)
        lat = cp.asarray([row[1] for row in rows], dtype=cp.float64)
        height = cp.asarray([row[2] for row in rows], dtype=cp.float64)
        kwargs = {}
        if epochs is not None:
            kwargs["epoch"] = cp.asarray(epochs, dtype=cp.float64)
        execution = transformer.transform_device(lon, lat, height, **kwargs)
        result = execution.wait()
        execution.close()
        oracle = self.ProjTransformer.from_pipeline(pipeline)
        expected = [
            oracle.transform(*row, tt=epochs[index])
            if epochs is not None
            else oracle.transform(*row)
            for index, row in enumerate(rows)
        ]
        got = [cp.asnumpy(value) for value in result[: 4 if epochs is not None else 3]]
        status = cp.asnumpy(result[-1])
        np.testing.assert_array_equal(status, 0)
        for index in range(len(rows)):
            np.testing.assert_allclose(
                [got[0][index], got[1][index]], expected[index][:2], rtol=0, atol=1e-11
            )
            self.assertLessEqual(abs(got[2][index] - expected[index][2]), 1e-6)
            if epochs is not None:
                self.assertEqual(got[3][index], epochs[index])

    def test_static_position_vector_and_coordinate_frame(self):
        qatar = cugeo.proj.HelmertTransformer.from_crs(4614, 4979)
        self.assertEqual(qatar.explain()["method"], "EPSG:9606")
        selection = qatar.explain()["proj_selection"]
        self.assertEqual(selection["schema"], "cugeo.proj.proj-selection.v1")
        self.assertEqual(selection["raw_stages"][0]["operation_code"], "1840")
        self.assertTrue(selection["proj_version"])
        self.assertTrue(selection["proj_database_version"])
        self.assert_pipeline(
            qatar,
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m +xy_out=rad +z_out=m +step +proj=cart +ellps=intl +step +proj=helmert +x=-119.4248 +y=-303.65872 +z=-11.00061 +rx=1.164298 +ry=0.174458 +rz=1.096259 +s=3.657065 +convention=position_vector +step +inv +proj=cart +ellps=WGS84 +step +proj=unitconvert +xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            [(51.2, 25.3, 10.0), (50.7, 24.6, -100.0)],
        )
        gda = cugeo.proj.HelmertTransformer.from_crs(4283, 7843)
        self.assertEqual(gda.explain()["method"], "EPSG:9607")
        self.assert_pipeline(
            gda,
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m +xy_out=rad +z_out=m +step +proj=cart +ellps=GRS80 +step +proj=helmert +x=0.06155 +y=-0.01087 +z=-0.04019 +rx=-0.0394924 +ry=-0.0327221 +rz=-0.0328979 +s=-0.009994 +convention=coordinate_frame +step +inv +proj=cart +ellps=GRS80 +step +proj=unitconvert +xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            [(151.0, -33.0, 50.0)],
        )

    def test_dynamic_coordinate_frame_per_row(self):
        transformer = cugeo.proj.HelmertTransformer.from_crs(
            7912, 6319, per_row_epoch=True
        )
        self.assertEqual(transformer.explain()["method"], "EPSG:1057")
        self.assert_pipeline(
            transformer,
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m +xy_out=rad +z_out=m +step +proj=cart +ellps=GRS80 +step +proj=helmert +x=1.0053 +y=-1.90921 +z=-0.54157 +rx=0.02678138 +ry=-0.00042027 +rz=0.01093206 +s=0.00036891 +dx=0.00079 +dy=-0.0006 +dz=-0.00144 +drx=0.00006667 +dry=-0.00075744 +drz=-0.00005133 +ds=-0.00007201 +t_epoch=2010 +convention=coordinate_frame +step +inv +proj=cart +ellps=GRS80 +step +proj=unitconvert +xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            [(-120.0, 40.0, 500.0), (-170.0, 60.0, -20.0)],
            [2010.0, 2025.0],
        )

    def test_dynamic_per_row_epoch(self):
        transformer = cugeo.proj.HelmertTransformer.from_crs(
            7911, 7912, per_row_epoch=True
        )
        self.assert_pipeline(
            transformer,
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m +xy_out=rad +z_out=m +step +proj=cart +ellps=GRS80 +step +proj=helmert +x=-0.0016 +y=-0.0019 +z=-0.0024 +rx=0 +ry=0 +rz=0 +s=0.00002 +dx=0 +dy=0 +dz=0.0001 +drx=0 +dry=0 +drz=0 +ds=-0.00003 +t_epoch=2010 +convention=position_vector +step +inv +proj=cart +ellps=GRS80 +step +proj=unitconvert +xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            [(10.0, 45.0, 100.0), (-70.0, 20.0, -5.0)],
            [2025.0, 1990.0],
        )

    def test_device_numeric_inputs_and_epoch_are_widened_to_float64(self):
        cp = self.cp
        transformer = cugeo.proj.HelmertTransformer.from_crs(
            7911, 7912, per_row_epoch=True
        )
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            inputs = (
                cp.asarray([10], dtype=cp.int16),
                cp.asarray([45.0], dtype=cp.float32),
                cp.asarray([100], dtype=cp.int32),
            )
            epoch = cp.asarray([2025], dtype=cp.int16)
        execution = transformer.transform_device(*inputs, epoch=epoch, stream=stream)
        output = execution.wait()
        execution.close()
        self.assertTrue(all(value.dtype == cp.float64 for value in output[:4]))
        np.testing.assert_array_equal(cp.asnumpy(output[3]), [2025.0])
        np.testing.assert_array_equal(cp.asnumpy(output[4]), cugeo.proj.RowStatus.OK)

    def test_qatar_projected_frame_forward_and_inverse(self):
        forward = cugeo.proj.FrameTransformer.from_crs(2932, 32639)
        self.assertEqual(
            [
                stage["operation"]
                for stage in forward.explain()["selected_operation_stages"]
            ],
            ["EPSG:19919", "DERIVED_FROM(EPSG):1840", "EPSG:16039"],
        )
        self.assertEqual(
            [
                stage["operation_code"]
                for stage in forward.explain()["proj_selection"]["raw_stages"]
            ],
            ["19919", "1840", "16039"],
        )
        values = [
            self.cp.asarray([200000.0], dtype=self.cp.float64),
            self.cp.asarray([400000.0], dtype=self.cp.float64),
            self.cp.asarray([10.0], dtype=self.cp.float64),
        ]
        execution = forward.transform_device(*values)
        projected = execution.wait()
        execution.close()
        np.testing.assert_allclose(
            [float(self.cp.asnumpy(value)[0]) for value in projected[:3]],
            [521723.02817329025, 2804103.4195977417, -18.55039695650339],
            rtol=0,
            atol=1e-6,
        )
        inverse = cugeo.proj.FrameTransformer.from_crs(32639, 2932)
        execution = inverse.transform_device(*projected[:3])
        restored = execution.wait()
        execution.close()
        np.testing.assert_allclose(
            [float(self.cp.asnumpy(value)[0]) for value in restored[:3]],
            [200000.0001494811, 399999.9998828672, 10.000153416767716],
            rtol=0,
            atol=1e-6,
        )
        forward.close()
        inverse.close()

    def test_frame_device_numeric_inputs_are_widened_to_float64(self):
        cp = self.cp
        transformer = cugeo.proj.FrameTransformer.from_crs(2932, 32639)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            inputs = (
                cp.asarray([200000], dtype=cp.int32),
                cp.asarray([400000], dtype=cp.int32),
                cp.asarray([10.0], dtype=cp.float32),
            )
        with cp.cuda.using_allocator():
            execution = transformer.transform_device(
                *inputs, validity=[True], stream=stream
            )
        output = execution.wait()
        execution.close()
        self.assertTrue(all(value.dtype == cp.float64 for value in output[:3]))
        np.testing.assert_allclose(
            [float(cp.asnumpy(value)[0]) for value in output[:3]],
            [521723.02817329025, 2804103.4195977417, -18.55039695650339],
            rtol=0.0,
            atol=1.0e-6,
        )
        np.testing.assert_array_equal(cp.asnumpy(output[3]), cugeo.proj.RowStatus.OK)
        transformer.close()

    def test_frame_validity_byte_and_word_boundaries(self):
        """Output validity's logical bits follow the asynchronous CUDA contract."""
        cp = self.cp
        from runtime_proj import PJ_COORD, PJ_FWD, runtime_proj

        transformer = cugeo.proj.FrameTransformer.from_crs(2932, 32639)
        reference = runtime_proj()
        context = reference.proj_context_create()
        definition = transformer.explain()["proj_selection"]["operation_definition"]
        oracle = reference.proj_create(context, definition.encode())
        self.assertTrue(oracle)
        stream = cp.cuda.Stream(non_blocking=True)
        library = _lib()
        native_enqueue = library.cugeo_proj_frame_enqueue_3d
        bitmaps = []

        def observe(*args):
            io = ct.cast(args[2], ct.POINTER(_core._Io3d)).contents
            bitmaps.append(io.output_validity.contents)
            return native_enqueue(*args)

        try:
            for count in (0, 1, 7, 8, 9, 31, 32, 33):
                rows = [np.full(count, v) for v in (200000., 400000., 10.)]
                valid = np.arange(count) % 3 != 1
                if count > 2:
                    rows[0][2] = np.nan
                expected_status = np.where(
                    valid, cugeo.proj.RowStatus.OK, cugeo.proj.RowStatus.NULL_INPUT
                ).astype(np.uint8)
                if count > 2:
                    expected_status[2] = cugeo.proj.RowStatus.INVALID_INPUT
                good = expected_status == cugeo.proj.RowStatus.OK
                expected = np.asarray([
                    reference.proj_trans(oracle, PJ_FWD, PJ_COORD((ct.c_double * 4)(*row, 0))).v[:3]
                    for row in zip(*(v[good] for v in rows))
                ]).reshape(-1, 3).T
                for packed in (False, True):
                    with self.subTest(count=count, packed=packed):
                        with stream:
                            inputs = tuple(cp.asarray(v) for v in rows)
                            mask = cp.asarray(np.packbits(valid, bitorder="little") if packed else valid)
                        pool = cp.cuda.MemoryPool()
                        with cp.cuda.using_allocator(pool.malloc), mock.patch.object(
                            library, "cugeo_proj_frame_enqueue_3d", observe
                        ):
                            execution = transformer.transform_device(
                                *inputs, validity=mask, stream=stream
                            )
                        try:
                            result = execution.wait()
                            np.testing.assert_array_equal(cp.asnumpy(result[-1]), expected_status)
                            actual = np.asarray([cp.asnumpy(value) for value in result[:3]])
                            horizontal = np.hypot(
                                actual[0, good] - expected[0], actual[1, good] - expected[1]
                            )
                            self.assertTrue((horizontal <= 1e-6).all())
                            np.testing.assert_allclose(actual[2, good], expected[2], rtol=0, atol=1e-6)
                            self.assertTrue(np.isnan(actual[:, ~good]).all())
                            logical = np.empty((count + 7) // 8, dtype=np.uint8)
                            if logical.size:
                                cp.cuda.runtime.memcpy(
                                    logical.ctypes.data,
                                    ct.cast(bitmaps[-1].data, ct.c_void_p).value,
                                    logical.size, cp.cuda.runtime.memcpyDeviceToHost,
                                )
                            np.testing.assert_array_equal(
                                np.unpackbits(logical, bitorder="little")[:count], valid
                            )
                        finally:
                            execution.close()
        finally:
            reference.proj_destroy(oracle)
            reference.proj_context_destroy(context)
            transformer.close()


if __name__ == "__main__":
    unittest.main()
