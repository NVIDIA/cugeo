# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier exception contracts; private canonical TIFFs and native boundaries."""

import ctypes as ct
import errno
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

import cugeo.raster as raster
from cugeo.raster import errors, _core
from cugeo.raster._ffi.errors import (
    ErrorCode, check_result, error_record, native_failure, operation_context,
)
from cugeo.raster._ffi.lifecycle import HandleLifecycle
from cugeo.raster._operations.ortho_file import _file_execution_failure
from cugeo.raster.io import _abi
from python_tests.test_io_facade import _classic_rgb_tiff


class TestErrorPresentation(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "source"
        self.path.write_bytes(_classic_rgb_tiff())

    def test_single_public_definitions_and_selected_ancestry(self):
        from cugeo.raster._ffi import errors as owner
        bases = {
            "CugeoRasterError": (RuntimeError,),
            "RasterioError": (errors.CugeoRasterError,),
            "RasterIOError": (errors.RasterioError, OSError),
            "CRSError": (errors.CugeoRasterError, ValueError),
            "RPCError": (errors.CugeoRasterError, ValueError),
            "WindowError": (errors.CugeoRasterError,),
            "WindowEvaluationError": (errors.CugeoRasterError, ValueError),
            "DatasetIOShapeError": (errors.RasterioError,),
            "UnsupportedOperation": (errors.UnsupportedError, errors.RasterioError),
            "WarpOptionsError": (errors.RasterioError,),
            "WarpOperationError": (errors.RasterioError,),
            "UnsupportedError": (errors.CugeoRasterError,),
            "DriverCapabilityError": (errors.UnsupportedError, errors.RasterioError, ValueError),
            "ResourceLimitError": (errors.CugeoRasterError,),
            "NotGeoreferencedWarning": (UserWarning,),
            "NodataShadowWarning": (UserWarning,),
        }
        for name, expected in bases.items():
            with self.subTest(name=name):
                self.assertIs(getattr(errors, name), getattr(owner, name))
                self.assertEqual(getattr(errors, name).__bases__, expected)
        self.assertIs(errors.RasterioIOError, errors.RasterIOError)
        self.assertIs(raster.CugeoRasterError, errors.CugeoRasterError)
        self.assertIs(raster.UnsupportedError, errors.UnsupportedError)
        self.assertFalse(hasattr(raster, "WindowError"))
        for args in ((), ("message",), ("message", {"detail": 1})):
            self.assertEqual(errors.CugeoRasterError(*args).args, RuntimeError(*args).args)

    def test_both_io_handlers_catch_public_missing_corrupt_and_closed_reads(self):
        corrupt = self.path.with_name("corrupt")
        corrupt.write_bytes(b"II*\0\x08\0\0\0\xff")
        for handler in (errors.RasterIOError, errors.RasterioIOError):
            for path, code in ((self.path.with_name("absent"), None), (corrupt, 4)):
                with self.subTest(path=path, handler=handler), self.assertRaises(handler) as caught:
                    raster.open(path)
                failure = caught.exception
                self.assertEqual(failure.code, code)
                self.assertEqual(failure.context["operation"], "dataset.open")
                if code is None:
                    self.assertEqual(failure.errno, errno.ENOENT)
                    self.assertIsInstance(failure.__cause__, FileNotFoundError)
            dataset = raster.open(self.path)
            dataset.close()
            with self.assertRaises(handler) as caught:
                dataset.read(out=np.empty((3, 2, 2), dtype="uint8"))
            self.assertIsNone(caught.exception.code)
            self.assertEqual(caught.exception.context["operation"], "dataset.read")

    def test_mask_reads_preserve_native_resource_and_closed_errors(self):
        dataset = raster.open(self.path)
        for method, shape in ((dataset.read_masks, (3, 2, 2)),
                              (dataset.dataset_mask, (2, 2))):
            out = np.full(shape, 71, dtype="uint8")
            with self.subTest(method=method.__name__), self.assertRaises(errors.ResourceLimitError) as caught:
                method(out=out, memory_budget_bytes=1)
            self.assertEqual(caught.exception.code, 8)
            self.assertEqual(caught.exception.context["operation"], "dataset.read")
            np.testing.assert_array_equal(out, 71)
        dataset.close()
        for method in (dataset.read_masks, dataset.dataset_mask):
            with self.subTest(method=method.__name__), self.assertRaises(errors.RasterIOError) as caught:
                method()
            self.assertIsNone(caught.exception.code)
            self.assertEqual(caught.exception.context["operation"], "dataset.read")
        with self.assertRaises(ValueError):
            _ = dataset.mask_flag_enums

    def test_mask_discovery_metadata_ceiling_is_resource(self):
        with Path(str(self.path) + ".aux.xml").open("wb") as metadata:
            metadata.truncate(64 * 1024 * 1024 + 1)
        with raster.open(self.path) as dataset:
            with self.assertRaises(errors.ResourceLimitError) as caught:
                _ = dataset.mask_flag_enums
            self.assertEqual(caught.exception.code, 8)
            self.assertEqual(caught.exception.context["operation"], "dataset.metadata")

    def test_mask_discovery_io_errors_use_ordinary_io_presentation(self):
        Path(str(self.path) + ".msk").write_bytes(b"II*\0\x08\0\0\0\xff")
        with raster.open(self.path) as dataset:
            out = np.full((3, 2, 2), 71, dtype="uint8")
            for operation, call in (
                ("dataset.metadata", lambda: dataset.mask_flag_enums),
                ("dataset.read", lambda: dataset.read_masks(out=out)),
                ("dataset.read", lambda: dataset.dataset_mask(out=out[0])),
            ):
                with self.subTest(operation=operation), self.assertRaises(errors.RasterIOError) as caught:
                    call()
                self.assertEqual(caught.exception.code, 4)
                self.assertEqual(caught.exception.context["operation"], operation)
                np.testing.assert_array_equal(out, 71)

    def test_invalid_preflights_and_unsupported_dtypes_preserve_output(self):
        with raster.open(self.path) as dataset:
            output = np.full((3, 2, 2), 71, dtype="uint8")
            cases = [
                (dict(indexes=0, out=output), IndexError),
                (dict(indexes=[], out=output), ValueError),
                (dict(out=output, out_shape=(3, 2, 2)), ValueError),
                (dict(out=output[:, :, ::-1]), ValueError),
                (dict(out=output[0]), ValueError),
                (dict(out=np.empty(output.shape, dtype="bool")), TypeError),
                (dict(out=np.empty(output.shape, dtype="object")), TypeError),
            ]
            for kwargs, kind in cases:
                with self.subTest(kwargs=kwargs), self.assertRaises(kind):
                    dataset.read(**kwargs)
                np.testing.assert_array_equal(output, np.full_like(output, 71))
            for dtype in ("float16", "int8", "uint32", "complex64"):
                converted = np.full((3, 2, 2), 19, dtype=dtype)
                with self.subTest(dtype=dtype), self.assertRaises(errors.UnsupportedError) as caught:
                    dataset.read(out=converted)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(caught.exception.context, {"operation": "dataset.read", "origin": "binding"})
                np.testing.assert_array_equal(converted, np.full_like(converted, 19))
        for mode in ("unknown", ""):
            with self.assertRaises(ValueError):
                raster.open(self.path, mode=mode)
        with self.assertRaises(TypeError):
            raster.open(self.path, mode=3)

    def test_converted_outputs_preserve_identity_and_source_order(self):
        with raster.open(self.path) as dataset:
            for dtype in ("float32", "float64", "int16"):
                out = np.full((3, 2, 2), 19, dtype=dtype)
                expected = np.arange(1, 13, dtype=dtype).reshape(2, 2, 3).transpose(2, 0, 1)
                with self.subTest(dtype=dtype):
                    self.assertIs(dataset.read(out=out), out)
                    np.testing.assert_array_equal(out, expected, strict=True)

    def test_writer_wrong_mode_and_driver_capability(self):
        target = self.path.with_name("output")
        with raster.open(target, "w", driver="GTiff", width=2, height=2,
                         count=1, dtype="uint8") as writer:
            for call in (writer.read, writer.read_masks, writer.dataset_mask):
                with self.assertRaises(errors.UnsupportedOperation) as caught:
                    call()
                self.assertIsInstance(caught.exception, errors.UnsupportedError)
                self.assertIsInstance(caught.exception, errors.RasterioError)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(caught.exception.context["operation"], "dataset.read")
        with self.assertRaises(errors.DriverCapabilityError) as caught:
            raster.open(target, "w", driver="unavailable", width=2, height=2,
                        count=1, dtype="uint8")
        self.assertIsInstance(caught.exception, ValueError)
        self.assertEqual(caught.exception.code, 2)

    def test_real_native_short_metadata_storage_and_budget_refusal(self):
        with raster.open(self.path) as dataset:
            values = (_abi._BandInfoV1 * 1)()
            values[0].abi_size = ct.sizeof(_abi._BandInfoV1)
            required = ct.c_size_t()
            error = error_record()
            result = _abi._typed_library().cugeo_raster_dataset_get_band_info_v1(
                dataset._source._source, 0, values, 1, ct.byref(required), ct.byref(error))
            self.assertEqual(result, 3)
            self.assertEqual(error.code, 3)
            self.assertEqual(required.value, 3)
            failure = native_failure(result, error)
            self.assertIs(type(failure), errors.CugeoRasterError)
            self.assertNotIsInstance(failure, errors.ResourceLimitError)
            self.assertNotIsInstance(failure, errors.DatasetIOShapeError)
            from cugeo.raster.io import _reader
            with mock.patch.object(_reader, "_metadata", side_effect=failure):
                with self.assertRaises(errors.CugeoRasterError) as caught:
                    raster.open(self.path)
            self.assertIs(type(caught.exception), errors.CugeoRasterError)
            self.assertEqual(caught.exception.code, 3)
            output = np.full((3, 2, 2), 93, dtype="uint8")
            descriptor = _core._raster(output, writable=True)
            descriptor.extent_bytes = output.nbytes - 1
            window = _core._Window(ct.sizeof(_core._Window), 0, 0, 0, 2, 2)
            error = error_record()
            result = _core._lib().cugeo_raster_raster_source_read_host(
                dataset._source._source, 0, ct.byref(window), ct.byref(descriptor), ct.byref(error))
            self.assertEqual(result, 3)
            failure = native_failure(result, error)
            self.assertIs(type(failure), errors.CugeoRasterError)
            self.assertEqual(failure.code, 3)
            np.testing.assert_array_equal(output, np.full_like(output, 93))
            with self.assertRaises(errors.ResourceLimitError) as caught:
                dataset.read(out=output, memory_budget_bytes=1)
            self.assertEqual(caught.exception.code, 8)
            self.assertEqual(caught.exception.context["operation"], "dataset.read")
            np.testing.assert_array_equal(output, np.full_like(output, 93))

    def test_native_record_capacity_overflow_is_resource_and_busy_stays_pending(self):
        from cugeo.raster._memory_resource import MemoryAdmission
        with self.assertRaises(errors.ResourceLimitError) as caught:
            MemoryAdmission(1024, ct.c_size_t(-1).value)
        self.assertEqual(caught.exception.code, 8)
        with MemoryAdmission(8, 1) as gate:
            lease = gate.try_admit(8)
            self.assertIsNotNone(lease)
            self.assertIsNone(gate.try_admit(1))
            lease.close()
            self.assertEqual(gate.info().current_bytes, 0)

    def test_public_reads_do_not_infer_destination_failure_from_planning_code(self):
        with raster.open(self.path) as dataset:
            output = np.full((3, 2, 2), 93, dtype="uint8")
            for code, record_code, kind in (
                (3, 3, errors.CugeoRasterError),
                (8, 8, errors.ResourceLimitError),
                (491, 491, errors.CugeoRasterError),
                (8, 3, errors.CugeoRasterError),
            ):
                def refused(*args):
                    args[-1]._obj.code = record_code
                    return code
                for read in (lambda: dataset.read(out=output),
                             lambda: dataset.read_many((raster.windows.Window(0, 0, 2, 2),), out=(output,))):
                    with self.subTest(code=code, record_code=record_code), mock.patch.object(
                            _core._lib(), "cugeo_raster_dataset_plan_reads_v1", side_effect=refused):
                        with self.assertRaises(kind) as caught:
                            read()
                    self.assertIs(type(caught.exception), kind)
                    self.assertEqual(caught.exception.code, code)
                    self.assertEqual(caught.exception.context["operation"], "dataset.read")
                    np.testing.assert_array_equal(output, np.full_like(output, 93))

    def test_public_reads_classify_real_native_short_destination(self):
        with raster.open(self.path) as dataset:
            output = np.full((3, 2, 2), 93, dtype="uint8")
            library = _core._lib()
            batch_read = library.cugeo_raster_dataset_read_many_v1
            sampled_read = library.cugeo_raster_dataset_read_window_host
            def short_batch(*args):
                args[2][0].destination.extent_bytes -= 1
                return batch_read(*args)
            def short_sampled(*args):
                args[6]._obj.extent_bytes -= 1
                return sampled_read(*args)
            cases = (
                ("cugeo_raster_dataset_read_many_v1", short_batch, lambda: dataset.read(out=output)),
                ("cugeo_raster_dataset_read_many_v1", short_batch, lambda: dataset.read(out=output)),
                ("cugeo_raster_dataset_read_many_v1", short_batch,
                 lambda: dataset.read_many((raster.windows.Window(0, 0, 2, 2),), out=(output,))),
                ("cugeo_raster_dataset_read_window_host", short_sampled,
                 lambda: dataset.read(out=output, resampling=raster.enums.Resampling.bilinear)),
            )
            for symbol, fault, read in cases:
                with self.subTest(symbol=symbol), mock.patch.object(library, symbol, side_effect=fault):
                    with self.assertRaises(errors.DatasetIOShapeError) as caught:
                        read()
                self.assertEqual(caught.exception.code, 3)
                self.assertEqual(caught.exception.context["operation"], "dataset.read")
                np.testing.assert_array_equal(output, np.full_like(output, 93))

    def test_public_reader_preserves_classified_provider_error_identity_and_payload(self):
        failure = errors.RasterIOError("provider read", code=4)
        failure.__cause__ = cause = OSError(errno.EIO, "provider read")
        failure.receipt = receipt = {"partial": 1}
        failure.cleanup_error = cleanup = errors.CugeoRasterError("cleanup", code=6)
        with raster.open(self.path) as dataset:
            output = np.full((3, 2, 2), 93, dtype="uint8")
            with mock.patch.object(dataset._source, "read_many", side_effect=failure):
                with self.assertRaises(errors.RasterIOError) as caught:
                    dataset.read(out=output)
        self.assertIs(caught.exception, failure)
        self.assertIs(failure.__cause__, cause)
        self.assertIs(failure.receipt, receipt)
        self.assertIs(failure.cleanup_error, cleanup)
        self.assertEqual(failure.code, 4)
        self.assertEqual(failure.context["operation"], "dataset.read")
        np.testing.assert_array_equal(output, np.full_like(output, 93))

    def test_codes_unknown_integers_and_inconsistent_records_fail_closed(self):
        selected = {1: errors.CugeoRasterError, 2: errors.UnsupportedError,
                    3: errors.CugeoRasterError, 4: errors.CugeoRasterError,
                    5: errors.CugeoRasterError, 6: errors.CugeoRasterError,
                    7: errors.CugeoRasterError, 8: errors.ResourceLimitError,
                    255: errors.CugeoRasterError, 491: errors.CugeoRasterError}
        for code, kind in selected.items():
            with self.subTest(code=code):
                record = error_record()
                record.code = code
                record.message = b"diagnostic unrelated to classification"
                with self.assertRaises(kind) as caught:
                    check_result(code, record)
                self.assertIs(type(caught.exception), kind)
                self.assertEqual(caught.exception.code, code)
        for size, record_code in ((0, 8), (ct.sizeof(error_record()), 2)):
            record = error_record()
            record.abi_size, record.code = size, record_code
            failure = native_failure(8, record)
            self.assertIs(type(failure), errors.CugeoRasterError)
            self.assertEqual(failure.code, 8)
            payload = {"partial": 1}
            failure = native_failure(8, record, lambda message: _core.OrthorectifyFileError(message, payload))
            self.assertIs(failure.receipt, payload)
            self.assertEqual(failure.code, 8)

    def test_semantic_rpc_warp_and_crs_boundaries(self):
        rpc = [0.0] * 92
        with self.assertRaises(errors.RPCError) as caught:
            raster.lowlevel.RpcModel(rpc)
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(caught.exception.context["operation"], "rpc.model")
        with self.assertRaises(errors.WarpOptionsError) as caught:
            raster.lowlevel.AffineWarp((2, 2), (2, 2), "uint8", raster.Affine(0, 0, 0, 0, 0, 0))
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(caught.exception.context["operation"], "warp.options")
        from cugeo.proj import CRS
        self.assertIs(raster.CRS, CRS)
        with self.assertRaises(ValueError) as caught:
            CRS.from_user_input("invalid CRS input")
        self.assertNotIsInstance(caught.exception, errors.CRSError)
        record = error_record()
        record.code = 1
        with self.assertRaises(errors.CRSError) as caught:
            with operation_context("raster.crs", invalid=errors.CRSError):
                check_result(1, record)
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(caught.exception.context["operation"], "raster.crs")
        cause = KeyError("shared diagnostic")
        original = errors.CugeoRasterError("invalid", code=1)
        original.__cause__ = cause
        with self.assertRaises(errors.CRSError) as caught:
            with operation_context("raster.crs", invalid=errors.CRSError):
                raise original
        self.assertIs(caught.exception.__cause__, cause)
        io = errors.RasterIOError("storage", code=4)
        io.errno = errno.EACCES
        with self.assertRaises(errors.WarpOperationError) as caught:
            with operation_context("warp.execute", io=errors.WarpOperationError):
                raise io
        self.assertEqual(caught.exception.code, 4)
        self.assertEqual(caught.exception.errno, errno.EACCES)

    def test_owned_diagnostics_and_specialized_partial_receipts(self):
        context = {"operation": "dataset.read", "bands": [1, 3]}
        failure = errors.CugeoRasterError("diagnostic", context=context)
        context["bands"].clear()
        self.assertEqual(failure.context["bands"], [1, 3])
        receipt = {"completed": 1}
        batch = _core.ReadBatch((object(),), (object(),), receipt)
        for code, kind in ((2, errors.UnsupportedError), (8, errors.ResourceLimitError),
                           (491, errors.CugeoRasterError)):
            record = error_record()
            record.code = code
            file_failure = _file_execution_failure(code, record, receipt)
            if code in (2, 8):
                self.assertIsInstance(file_failure, _core.OrthorectifyFileError)
            else:
                self.assertIs(type(file_failure), errors.CugeoRasterError)
            self.assertIsInstance(file_failure, kind)
            self.assertIs(file_failure.receipt, receipt)
            batch_failure = native_failure(code, record, lambda message: _core.ReadBatchError(message, batch))
            self.assertIsInstance(batch_failure, kind)
            self.assertIs(batch_failure.results, batch.results)
            self.assertIs(batch_failure.receipt, receipt)
            self.assertEqual(batch_failure.code, code)
            from cugeo.raster.io.jpeg2000 import Jpeg2000RejectedError
            from cugeo.raster.io.nvtiff import DeviceReadSubmissionError
            for build, field, payload in (
                (lambda message: Jpeg2000RejectedError(message, receipt), "receipt", receipt),
                (lambda message: DeviceReadSubmissionError(message, batch.results), "results", batch.results),
            ):
                typed = native_failure(code, record, build)
                self.assertIsInstance(typed, kind)
                self.assertIs(getattr(typed, field), payload)
                self.assertEqual(typed.code, code)

    def test_body_close_and_construction_precedence(self):
        primary = errors.RPCError("body", code=1)
        primary.receipt = {"partial": 1}
        cause = KeyError("original cause")
        primary.__cause__ = cause
        cleanup = errors.CugeoRasterError("cleanup", code=6)
        for body_fails in (False, True):
            for close_fails in (False, True):
                dataset = raster.open(self.path)
                close = dataset.close
                def finish():
                    close()
                    if close_fails:
                        raise cleanup
                try:
                    with mock.patch.object(dataset, "close", side_effect=finish):
                        with dataset:
                            if body_fails:
                                raise primary
                except BaseException as failure:
                    self.assertIs(failure, primary if body_fails else cleanup)
                    if body_fails:
                        self.assertIs(failure.__cause__, cause)
                        self.assertEqual(failure.code, 1)
                        self.assertEqual(failure.receipt, {"partial": 1})
                        if close_fails:
                            self.assertIs(failure.cleanup_error, cleanup)
                else:
                    self.assertFalse(body_fails or close_fails)
        from cugeo.raster.io import _reader
        original_close = _core.RasterSource.close
        for close_fails in (False, True):
            primary = errors.RPCError("construction", code=1)
            primary.receipt = {"partial": 1}
            primary.__cause__ = cause
            def finish(source):
                original_close(source)
                if close_fails:
                    raise cleanup
            with mock.patch.object(_reader, "_metadata", side_effect=primary), mock.patch.object(
                    _core.RasterSource, "close", finish):
                with self.assertRaises(errors.RPCError) as caught:
                    raster.open(self.path)
            self.assertIs(caught.exception, primary)
            self.assertEqual(primary.code, 1)
            self.assertEqual(primary.receipt, {"partial": 1})
            self.assertIs(primary.__cause__, cause)
            if close_fails:
                self.assertIs(primary.cleanup_error, cleanup)
            else:
                self.assertFalse(hasattr(primary, "cleanup_error"))

    def test_public_warp_execution_and_cleanup_preserve_primary_payload(self):
        source = np.arange(4, dtype="uint8").reshape(2, 2)
        original_warp = _core.AffineWarp.warp_into
        original_close = _core.AffineWarp.close
        for body_fails in (False, True):
            for close_fails in (False, True):
                primary = errors.CugeoRasterError("execution", code=4)
                primary.receipt = {"completed": 1}
                cause = KeyError("execution cause")
                primary.__cause__ = cause
                cleanup = errors.CugeoRasterError("cleanup", code=6)
                def execute(plan, *args, **kwargs):
                    if body_fails:
                        raise primary
                    return original_warp(plan, *args, **kwargs)
                def finish(plan):
                    original_close(plan)
                    if close_fails:
                        raise cleanup
                with mock.patch.object(_core.AffineWarp, "warp_into", execute), mock.patch.object(
                        _core.AffineWarp, "close", finish):
                    try:
                        result = raster.warp_affine(source, raster.Affine.identity(), out=np.empty_like(source))
                    except errors.WarpOperationError as failure:
                        self.assertTrue(body_fails or close_fails)
                        self.assertEqual(failure.context["operation"], "warp.execute")
                        self.assertEqual(failure.code, 4 if body_fails else 6)
                        if body_fails:
                            self.assertIs(failure.receipt, primary.receipt)
                            self.assertIs(failure.__cause__, cause)
                            if close_fails:
                                self.assertIs(failure.cleanup_error, cleanup)
                    else:
                        self.assertFalse(body_fails or close_fails)
                        np.testing.assert_array_equal(result, source)

    def test_successful_public_compute_inside_except_propagates_close_failure(self):
        from cugeo.raster.warp import reproject
        source = np.arange(4, dtype="uint8").reshape(2, 2)
        destination = np.empty_like(source)
        operations = (
            (_core.AffineWarp, lambda: raster.warp_affine(
                source, raster.Affine.identity(), out=destination)),
            (_core.Reproject, lambda: reproject(
                source, destination, src_transform=raster.Affine.identity(),
                dst_transform=raster.Affine.identity(), src_crs="EPSG:4326", dst_crs="EPSG:4326")),
        )
        for plan_type, operation in operations:
            original_close = plan_type.close
            cleanup = errors.CugeoRasterError("close", code=6)
            def finish(plan):
                original_close(plan)
                raise cleanup
            outer = LookupError("already handled")
            with self.subTest(plan=plan_type.__name__):
                with mock.patch.object(plan_type, "close", finish):
                    try:
                        raise outer
                    except LookupError:
                        with self.assertRaises(errors.WarpOperationError) as caught:
                            operation()
                self.assertEqual(caught.exception.code, 6)
                self.assertFalse(hasattr(outer, "cleanup_error"))

    def test_deferred_dataset_crs_failure_retains_original_cause(self):
        from cugeo.proj.errors import InvalidArgumentError
        with raster.open(self.path, "w", driver="GTiff", width=2, height=2,
                         count=1, dtype="uint8", crs="EPSG:4326",
                         transform=raster.Affine.identity()) as writer:
            writer.write(np.zeros((1, 2, 2), dtype="uint8"))
        cause = InvalidArgumentError("shared CRS argument")
        native_cause = KeyError("native CRS cause")
        native_failure = errors.CRSError("raster CRS", code=1)
        native_failure.__cause__ = native_cause
        for failure, expected_cause in ((cause, cause), (native_failure, native_cause)):
            with mock.patch.object(raster.CRS, "from_wkt", side_effect=failure):
                dataset = raster.open(self.path)
            with dataset:
                for _ in range(2):
                    with self.assertRaises(errors.CRSError) as caught:
                        dataset.crs
                    self.assertIs(caught.exception.__cause__, expected_cause)
                    self.assertEqual(caught.exception.code, 1)
                    self.assertEqual(caught.exception.context["operation"], "raster.crs")

    def test_retryable_native_close_retains_handle_and_backing(self):
        class Owner:
            handle = ct.c_void_p(123)
            backing = object()
        owner = Owner()
        backing = owner.backing
        lifecycle = HandleLifecycle("handle", retained=(("backing", None),))
        def refused(pointer, error):
            error._obj.code = 6
            return 6
        with self.assertRaises(errors.CugeoRasterError) as caught:
            lifecycle.close(owner, refused, error_record, check_result)
        self.assertEqual(caught.exception.code, 6)
        self.assertEqual(owner.handle.value, 123)
        self.assertIs(owner.backing, backing)
        def completed(pointer, error):
            pointer._obj.value = None
            return 0
        lifecycle.close(owner, completed, error_record, check_result)
        self.assertFalse(owner.handle)
        self.assertIsNone(owner.backing)

    @unittest.skipUnless(os.environ.get("CUGEO_RASTER_ERROR_REFERENCE_PYTHON"),
                         "independent Rasterio 1.4.4 reference interpreter not selected")
    def test_independent_rasterio_reference(self):
        reference = os.environ["CUGEO_RASTER_ERROR_REFERENCE_PYTHON"]
        script = '''
import json, sys, numpy as np, rasterio
from rasterio.errors import RasterioIOError, UnsupportedOperation
assert rasterio.__version__ == "1.4.4"
path = sys.argv[1]
results = {}
def probe(name, handler, call):
    try: call()
    except handler: results[name] = handler.__name__
    else: raise AssertionError(name)
probe("missing", RasterioIOError, lambda: rasterio.open(path + "-missing"))
probe("corrupt", RasterioIOError, lambda: rasterio.open(sys.argv[2]))
with rasterio.open(path) as dataset:
    probe("index", IndexError, lambda: dataset.read(0))
    probe("empty", ValueError, lambda: dataset.read([]))
    probe("conflict", ValueError, lambda: dataset.read(out=np.empty((3,2,2), dtype="uint8"), out_shape=(3,2,2)))
    for dtype in ("float32", "float64", "int16", "complex64"):
        converted = dataset.read(out_dtype=dtype)
        assert converted.dtype == np.dtype(dtype)
    for dtype in ("bool", "object", "float16"):
        probe("sample_type_" + dtype, TypeError,
              lambda: dataset.read(out=np.empty((3,2,2), dtype=dtype)))
probe("closed", RasterioIOError, lambda: dataset.read())
probe("dtype", TypeError, lambda: rasterio.open(path + "-write", "w", driver="GTiff", width=2, height=2, count=1, dtype="invalid dtype"))
with rasterio.open(path + "-write", "w", driver="GTiff", width=2, height=2, count=1, dtype="uint8") as writer:
    probe("mode", UnsupportedOperation, lambda: writer.read())
print(json.dumps({"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__, "results": results}))
'''
        corrupt = self.path.with_name("corrupt")
        corrupt.write_bytes(b"II*\0\x08\0\0\0\xff")
        result = subprocess.run([reference, "-c", script, str(self.path), str(corrupt)],
                                capture_output=True, text=True, check=True)
        evidence = json.loads(result.stdout)
        self.assertEqual(evidence["rasterio"], "1.4.4")
        self.assertTrue(evidence["gdal"])
        self.assertEqual(set(evidence["results"]), {"missing", "corrupt", "index", "empty", "conflict", "closed", "dtype", "mode",
                                                  "sample_type_bool", "sample_type_object", "sample_type_float16"})
        print("Rasterio reference:", json.dumps(evidence, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
