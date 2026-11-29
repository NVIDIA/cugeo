# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

from affine import Affine

import ctypes as ct
from contextlib import ExitStack
import dataclasses
import gc
import json
from pathlib import Path
import types
import unittest
import weakref
from unittest import mock

import numpy as np

import cugeo.raster
from cugeo.raster import _core
from cugeo.raster.io import DType, jpeg2000


class SubmissionOutputTests(unittest.TestCase):
    def test_batch_null_windows_nonzero_count_rejects_before_backend(self):
        from cugeo.raster._jpeg2000_pool import _library
        library = _library()
        for owner in ("source", "pool"):
            for action in ("read", "submit"):
                symbol = f"cugeo_raster_jpeg2000_{owner}_{action}_many_device_v1"
                native = getattr(library, symbol)
                for count in (1, ct.c_size_t(-1).value):
                    with self.subTest(entry=symbol, count=count):
                        args, retained = [], []
                        for kind in native.argtypes:
                            if issubclass(kind, ct._Pointer):
                                value = kind._type_()
                                if hasattr(value, "abi_size"):
                                    value.abi_size = ct.sizeof(value)
                                retained.append(value)
                                args.append(ct.byref(value))
                            elif kind is ct.c_void_p:
                                args.append(None)
                            else:
                                args.append(0)
                        windows = 2 if owner == "pool" else 1
                        args[windows], args[windows + 1] = None, count
                        error = _core._error()
                        args[-1] = ct.byref(error)
                        pending, available = ct.c_void_p(1), ct.c_void_p(1)
                        receipt = _core._Jpeg2000BatchReceiptV1()
                        receipt.abi_size, receipt.schema_version = ct.sizeof(receipt), 123
                        if action == "submit":
                            args[-3:-1] = [ct.byref(pending), ct.byref(available)]
                        else:
                            args[-2] = ct.byref(receipt)
                        self.assertEqual(native(*args), 1)
                        if action == "submit":
                            self.assertIsNone(pending.value)
                            self.assertIsNone(available.value)
                        else:
                            self.assertEqual(receipt.schema_version, 0)

    def test_native_required_submission_outputs_clear_valid_slots_on_errors(self):
        from cugeo.raster._jpeg2000_pool import _library
        library = _library()
        signatures = (
            ("source_submit_many_device", 7, 8),
            ("pool_submit_many_device", 6, 7),
            ("prepared_enqueue", 4, 5),
            ("affine_prepared_enqueue", 3, 4),
        )
        for suffix, output_index, available_index in signatures:
            native = getattr(library, f"cugeo_raster_jpeg2000_{suffix}_v1")
            for missing in (output_index, available_index, None):
                with self.subTest(entry=suffix, missing=missing):
                    args = []
                    retained = []
                    for kind in native.argtypes:
                        if issubclass(kind, ct._Pointer):
                            value = kind._type_()
                            retained.append(value)
                            args.append(ct.byref(value))
                        elif kind is ct.c_void_p:
                            args.append(None)
                        else:
                            args.append(0)
                    output, available = ct.c_void_p(1), ct.c_void_p(1)
                    args[output_index] = None if missing == output_index else ct.byref(output)
                    args[available_index] = None if missing == available_index else ct.byref(available)
                    error = _core._Error()
                    error.abi_size = ct.sizeof(error)
                    args[-1] = ct.byref(error)
                    self.assertEqual(native(*args), 1)
                    if missing != output_index:
                        self.assertIsNone(output.value)
                    if missing != available_index:
                        self.assertIsNone(available.value)


class _CudaArray:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (0x4000, False),
            "strides": None,
            "version": 3,
            "stream": None,
        }


class _FakeLibrary:
    def __init__(
        self, *, prepare_rejection=0, enqueue_rejection=0,
        prepare_status=1, enqueue_status=1,
    ):
        self.calls = []
        self.batch_known_flags = 0x1ff
        self.prepare_rejection = prepare_rejection
        self.enqueue_rejection = enqueue_rejection
        self.prepare_status = prepare_status
        self.enqueue_status = enqueue_status

    @staticmethod
    def _fail(error, status):
        error._obj.code = status
        error._obj.message = b"opaque native failure"
        return status

    def cugeo_raster_jpeg2000_source_open_v1(self, _path, output, _error):
        output._obj.value = 0x1000
        self.calls.append("open")
        return 0

    def cugeo_raster_jpeg2000_source_info_v1(self, _source, output, _error):
        value = output._obj
        value.container = 1
        value.metadata_authority = 1
        value.dtype = 1
        value.precision = 8
        value.width = 32
        value.height = 24
        value.components = 1
        value.codec = 1
        value.resolution_levels = 5
        self.calls.append("info")
        return 0

    def cugeo_raster_jpeg2000_source_georeference_v1(self, _source, output, _error):
        value = output._obj
        value.has_transform = 1
        value.transform[:] = (590590.0, 10.0, 0.0, 5790520.0, 0.0, -10.0)
        value.crs_kind = 2
        value.has_epsg = 1
        value.epsg = 32631
        value.pixel_interpretation = 1
        value.geotiff_raster_type = 1
        value.has_nodata = 1
        value.nodata = -9999.0
        value.has_rpc = 1
        self.calls.append("georeference")
        return 0

    def cugeo_raster_jpeg2000_source_get_band_info_v1(
        self, _source, buffer, _capacity, required, _error
    ):
        required._obj.value = 1
        if buffer is not None:
            value = _core.ct.cast(
                buffer, _core.ct.POINTER(jpeg2000._Jpeg2000BandInfoV1)
            )[0]
            value.band_index = 0
            value.sample_type = 1
            value.bits_per_sample = 8
            value.color_interpretation = 1
            value.has_nodata = 1
            value.nodata = -9999.0
            value.scale_status = 1
            value.scale = 0.25
            value.offset_status = 1
            value.offset = 4.0
        self.calls.append("band_metadata")
        return 0

    def cugeo_raster_jpeg2000_source_get_band_extra_sample(
        self, _source, _index, status, value, _error
    ):
        status._obj.value = 0
        value._obj.value = 0
        return 0

    def cugeo_raster_jpeg2000_source_get_rpc_coefficients_v1(
        self, _source, buffer, _capacity, required, _error
    ):
        required._obj.value = 92
        if buffer is not None:
            for index in range(92):
                buffer[index] = float(index)
        self.calls.append("rpc_metadata")
        return 0

    def cugeo_raster_jpeg2000_source_read_device_v1(self, *_arguments):
        _arguments[-2]._obj.value = 0x2000
        self.calls.append("nvimagecodec_read")
        return 0

    def cugeo_raster_jpeg2000_source_read_many_device_v1(
        self, _source, _windows, count, _output, options, _device, _pinned, receipt, _error
    ):
        native = receipt._obj
        native.schema_version = 1
        native.known_flags = self.batch_known_flags
        native.route = 1
        native.decoder_lanes = min(8, int(count)) if not options._obj.decoder_lanes else options._obj.decoder_lanes
        native.wave_count = 1
        native.blocking_wait_count = 1
        native.request_count = count
        native.decode_count = 1
        native.reused_request_count = count - 1
        native.arena_bytes = 4096
        native.output_bytes = count * 64
        native.requested_bytes = native.output_bytes
        native.decoded_bytes = 64
        native.device_to_device_bytes = native.output_bytes
        native.host_to_device_bytes = count * 16
        native.retained_compressed_bytes = 1024
        native.storage_read_bytes = 1024
        native.duration_ns = 12345
        self.calls.append("batch_read")
        return 0

    def cugeo_raster_jpeg2000_source_submit_many_device_v1(self, _source, _windows, count, _output, options, _device, _pinned, pending, _availability, _error):
        pending._obj.value = 0x9000
        self.batch_count = count
        self.batch_options = options._obj
        self.batch_span = (_output._obj.batch_stride_bytes, _output._obj.extent_bytes)
        self.calls.append("batch_submit")
        return 0

    def cugeo_raster_jpeg2000_batch_complete_v1(self, _pending, receipt, error):
        status = self.cugeo_raster_jpeg2000_source_read_many_device_v1(None, None, self.batch_count, None, types.SimpleNamespace(_obj=self.batch_options), None, None, receipt, error)
        self.calls.append("batch_complete")
        return status

    def cugeo_raster_jpeg2000_batch_close_v1(self, pending, _error):
        pending._obj.value = None
        self.calls.append("batch_close")
        return 0

    def cugeo_raster_jpeg2000_prepare_device_v1(
        self, _source, options, device_resource, pinned_resource, output, receipt, error
    ):
        self._fill_prepare_receipt(receipt._obj, options._obj)
        self.calls.append("prepare")
        if self.prepare_rejection:
            receipt._obj.first_rejection = self.prepare_rejection
            return self._fail(error, self.prepare_status)
        output._obj.value = 0x2000
        return 0

    def cugeo_raster_jpeg2000_prepared_receipt_v1(self, _prepared, receipt, _error):
        self._fill_prepare_receipt(receipt._obj)
        self.calls.append("prepared_receipt")
        return 0

    def cugeo_raster_jpeg2000_prepared_enqueue_v1(
        self, _prepared, _stream, selection, _raster, output, _availability, receipt, error
    ):
        self._fill_execution_receipt(receipt._obj, selection._obj)
        self.calls.append("enqueue")
        if self.enqueue_rejection:
            receipt._obj.first_rejection = self.enqueue_rejection
            return self._fail(error, self.enqueue_status)
        output._obj.value = 0x3000
        return 0

    def cugeo_raster_jpeg2000_prepared_close_v1(self, prepared, _error):
        prepared._obj.value = None
        self.calls.append("prepared_close")
        return 0

    def cugeo_raster_jpeg2000_affine_prepare_device_v1(
        self, _source, options, output, receipt, _error
    ):
        native = receipt._obj
        native.decode_required = 1
        native.discard_levels = options._obj.discard_levels
        native.sampling.interpolation = options._obj.warp.interpolation
        self.affine_destination_shape = (
            options._obj.warp.destination_height, options._obj.warp.destination_width
        )
        native.destination_window.height, native.destination_window.width = self.affine_destination_shape
        native.allocator_calls_may_block_host = 1
        native.allocator_calls_may_synchronize_device = 1
        self._fill_prepare_receipt(native.decoder, options._obj.decoder)
        native.scratch.abi_size = _core.ct.sizeof(native.scratch)
        native.scratch.dtype = 1
        native.scratch.width = 10
        native.scratch.height = 8
        native.scratch.bands = 1
        native.scratch.row_stride_bytes = 10
        native.scratch.pixel_stride_bytes = 1
        native.scratch.band_stride_bytes = 1
        native.scratch.extent_bytes = 80
        output._obj.value = 0x5000
        self.calls.append("affine_prepare")
        return 0

    def cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(
        self, _prepared, _stream, _io, output, _availability, receipt, _error
    ):
        self._fill_affine_execution_receipt(receipt._obj)
        output._obj.value = 0x6000
        self.calls.append("affine_enqueue")
        return 0

    def cugeo_raster_jpeg2000_affine_execution_query_v1(
        self, _execution, complete, receipt, _error
    ):
        complete._obj.value = 1
        self._fill_affine_execution_receipt(receipt._obj)
        self.calls.append("affine_query")
        return 0

    def cugeo_raster_jpeg2000_affine_execution_wait_v1(
        self, _execution, receipt, _error
    ):
        self._fill_affine_execution_receipt(receipt._obj, wait_count=1)
        self.calls.append("affine_wait")
        return 0

    def cugeo_raster_jpeg2000_affine_execution_get_receipt_v1(
        self, _execution, receipt, _error
    ):
        self._fill_affine_execution_receipt(receipt._obj, wait_count=1)
        self.calls.append("affine_receipt")
        return 0

    def cugeo_raster_jpeg2000_affine_prepared_close_v1(self, prepared, _error):
        prepared._obj.value = None
        self.calls.append("affine_prepared_close")
        return 0

    def cugeo_raster_jpeg2000_affine_execution_close_v1(self, execution, _error):
        execution._obj.value = None
        self.calls.append("affine_execution_close")
        return 0

    def cugeo_raster_jpeg2000_execution_query_v1(self, _execution, complete, _error):
        complete._obj.value = 1
        self.calls.append("query")
        return 0

    def cugeo_raster_jpeg2000_execution_wait_v1(self, _execution, _error):
        self.calls.append("execution_wait")
        return 0

    def cugeo_raster_jpeg2000_execution_get_receipt_v1(
        self, _execution, receipt, _error
    ):
        self._fill_execution_receipt(receipt._obj)
        self.calls.append("execution_receipt")
        return 0

    def cugeo_raster_jpeg2000_execution_close_v1(self, execution, _error):
        execution._obj.value = None
        self.calls.append("execution_close")
        return 0

    @staticmethod
    def _fill_prepare_receipt(receipt, options=None):
        receipt.schema_version = 1
        receipt.parser = 1
        receipt.container = 1
        receipt.metadata_authority = 1
        receipt.codec = 1
        receipt.backend_policy = 2
        receipt.first_rejection = 0
        receipt.fallback = 0
        receipt.source_components = 1
        receipt.source_precision = 8
        receipt.source_dtype = 1
        receipt.resolution_levels = 3
        receipt.requested_device_scratch_kind = 0
        receipt.requested_pinned_scratch_kind = 0
        receipt.context = 0x2000
        receipt.stream = 0x3000
        receipt.source_x_origin = 3
        receipt.source_y_origin = 5
        receipt.source_x_limit = 35
        receipt.source_y_limit = 29
        receipt.source_width = 32
        receipt.source_height = 24
        receipt.storage_read_bytes = 1024
        receipt.source_file_bytes = 1024
        receipt.retained_compressed_bytes = 1024
        receipt.compressed_host_allocation_calls = 1
        receipt.cugeo_raster_retained_host_bytes = 1024
        receipt.preparation_duration_ns = 1234
        receipt.known_flags = 1 << 2
        if options is not None:
            receipt.context = options.context
            receipt.stream = options.stream
            receipt.requested_device_scratch_kind = options.device_scratch_kind
            receipt.requested_pinned_scratch_kind = options.pinned_scratch_kind
            receipt.requested_device_scratch_capacity_bytes = (
                options.device_scratch_capacity_bytes
            )
            receipt.requested_pinned_scratch_capacity_bytes = (
                options.pinned_scratch_capacity_bytes
            )
            receipt.known_flags |= options.device_scratch_kind
            receipt.known_flags |= options.pinned_scratch_kind << 1

    @staticmethod
    def _fill_execution_receipt(receipt, selection=None):
        discard = selection.discard_levels if selection is not None else 0
        receipt.backend_policy = 2
        receipt.first_rejection = 0
        receipt.fallback = 0
        receipt.device_completion = 1
        receipt.discard_levels = discard
        receipt.resolution_x_origin = 2
        receipt.resolution_y_origin = 3
        receipt.resolution_x_limit = 34 if discard == 0 else 18
        receipt.resolution_y_limit = 27 if discard == 0 else 15
        receipt.resolution_width = 32 if discard == 0 else 16
        receipt.resolution_height = 24 if discard == 0 else 12
        receipt.source_window_width = receipt.resolution_width
        receipt.source_window_height = receipt.resolution_height
        receipt.logical_output_bytes = (
            receipt.resolution_width * receipt.resolution_height
        )
        receipt.addressed_output_bytes = receipt.logical_output_bytes
        receipt.caller_output_capacity_bytes = receipt.logical_output_bytes
        receipt.cugeo_raster_output_allocation_calls = 0
        receipt.device_scratch_high_water_bytes = 0
        receipt.device_scratch_allocation_calls = 2
        receipt.pinned_scratch_high_water_bytes = 0
        receipt.pinned_scratch_allocation_calls = 3
        receipt.foreign_device_high_water_bytes = 0
        receipt.foreign_pinned_high_water_bytes = 0
        receipt.conversion_bytes = 0
        receipt.host_submission_ns = 5678
        receipt.known_flags = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7)

    def _fill_affine_execution_receipt(self, receipt, *, wait_count=0):
        receipt.sampling.interpolation = 1
        receipt.completion = 1
        receipt.fallback = 0
        receipt.decode_required = 1
        receipt.discard_levels = 0
        receipt.allocator_calls_may_block_host = 1
        receipt.allocator_calls_may_synchronize_device = 1
        self._fill_execution_receipt(receipt.decoder)
        receipt.destination_window.height, receipt.destination_window.width = self.affine_destination_shape
        receipt.decoder.source_window_x = 3
        receipt.decoder.source_window_y = 4
        receipt.decoder.source_window_width = 10
        receipt.decoder.source_window_height = 8
        receipt.decoder.logical_output_bytes = 80
        compute = receipt.compute
        compute.abi_size = _core.ct.sizeof(compute)
        compute.source_layout = 7
        compute.destination_layout = 7
        compute.route = 1
        compute.backend = 2
        compute.timing_boundary = 2
        compute.logical_bytes = 30
        compute.output_bytes = 30
        compute.submission_time_ns = 22
        compute.total_time_ns = 22
        receipt.decode_scratch_capacity_bytes = 80
        receipt.destination_capacity_bytes = 30
        receipt.status_capacity_bytes = 30
        receipt.destination_validity_capacity_bytes = 0
        receipt.decoded_pixel_host_round_trip_bytes = 0
        receipt.public_wait_count = wait_count

    def cugeo_raster_jpeg2000_source_close_v1(self, source, _error):
        source._obj.value = None
        self.calls.append("source_close")
        return 0

    def cugeo_raster_nvimagecodec_decode_wait(self, _decode, _error):
        self.calls.append("wait")
        return 0

    def cugeo_raster_nvimagecodec_decode_close_v1(self, decode, _error):
        decode._obj.value = None
        self.calls.append("decode_close")
        return 0


class TestJpeg2000(unittest.TestCase):
    def setUp(self):
        from cugeo.raster.cuda import Jpeg2000Pool
        import threading
        from cugeo.raster.io._types import MetadataCatalog, MetadataStatus
        catalog = mock.patch.object(jpeg2000.Jpeg2000Source, "metadata_catalog",
                                    new_callable=mock.PropertyMock,
                                    return_value=MetadataCatalog(MetadataStatus.PRESENT, (), (), ()))
        catalog.start()
        self.addCleanup(catalog.stop)

        def pool_reference():
            pool = mock.Mock(spec=Jpeg2000Pool)
            pool._handle = ct.c_void_p(0x7000)
            pool._owners = ()
            pool._lifecycle_lock = threading.RLock()
            pool.clone.side_effect = pool_reference
            return pool

        capabilities = mock.patch.object(_core, "capabilities", return_value={"cuda": True, "nvjpeg2k": True})
        capabilities.start()
        self.addCleanup(capabilities.stop)
        for method in ("lookup_default", "_lookup_default_wait"):
            patch = mock.patch.object(Jpeg2000Pool, method, side_effect=pool_reference)
            patch.start()
            self.addCleanup(patch.stop)

    def test_supplied_scratch_pair_rejects_missing_or_closed_owner(self):
        from cugeo.raster._memory_resource import MemoryResource

        library = _FakeLibrary()
        with mock.patch.object(_core, "_lib", return_value=library):
            source = jpeg2000.Jpeg2000Source("fixture.jp2")
            try:
                closed = MemoryResource(ct.c_void_p())
                for resources in ((closed, None), (closed, closed)):
                    with self.subTest(resources=resources), self.assertRaises(ValueError):
                        source.prepare_device(context=0x2000, stream=0x3000,
                            max_compressed_bytes=4096,
                            device_resource=resources[0], pinned_resource=resources[1])
                self.assertNotIn("prepare", library.calls)
            finally:
                source.close()

    def test_library_without_cuda_reports_unsupported(self):
        with mock.patch.object(_core, "_lib", return_value=types.SimpleNamespace()):
            with self.assertRaisesRegex(_core.UnsupportedError, "without CUDA device reads"):
                jpeg2000._current_cuda_context()

    def test_failed_context_lookup_reports_the_cuda_status(self):
        library = types.SimpleNamespace(
            cuCtxGetCurrent=lambda _current: 201,
            cuCtxSetCurrent=None,
            cudaStreamCreateWithFlags=None,
            cudaStreamDestroy=None,
            cudaStreamSynchronize=None,
        )
        with mock.patch.object(_core, "_lib", return_value=library):
            with self.assertRaisesRegex(
                _core.CugeoRasterError, r"^cuCtxGetCurrent failed with CUDA status 201$"
            ):
                jpeg2000._current_cuda_context()

    def test_batch_read_is_one_familiar_stacked_device_call(self):
        library = _FakeLibrary()
        with mock.patch.object(_core, "_lib", return_value=library), mock.patch.object(jpeg2000, "_CudaContext"):
            with jpeg2000.Jpeg2000Source("fixture.jp2") as source:
                output = _CudaArray((2, 1, 4, 4), np.uint8)
                receipt = source.read_many_device_into(
                    output,
                    (_WindowValue(0, 0, 4, 4), _WindowValue(4, 0, 4, 4)),

                    context=0x2000,
                    stream=0x3000,
                    max_compressed_bytes=2048,
                )
                self.assertEqual(receipt.route, "tile-reuse")
                self.assertEqual(receipt.request_count, 2)
                self.assertEqual(receipt.decode_count, 1)
                self.assertEqual(receipt.reused_request_count, 1)
                self.assertEqual(receipt.blocking_wait_count, 1)
                self.assertFalse(receipt.fallback)
                self.assertIn("batch_read", library.calls)

    def test_batch_rejects_short_request_stride_and_unready_output(self):
        library = _FakeLibrary()
        windows = (_WindowValue(0, 0, 4, 4), _WindowValue(4, 0, 4, 4))
        base = _CudaArray((2, 1, 4, 4), np.uint16).__cuda_array_interface__
        with (
            mock.patch.object(_core, "_lib", return_value=library),
            mock.patch.object(jpeg2000, "_CudaContext"),
        ):
            with jpeg2000.Jpeg2000Source("fixture.jp2") as source:
                cases = (
                    (dict(strides=(30, 32, 8, 2)), _core.UnsupportedError),
                    (dict(stream=0x5000), ValueError),
                )
                for method in (source.read_many_device_into, source.submit_many_device_into):
                    for changes, error in cases:
                        with self.subTest(method=method.__name__, changes=changes):
                            output = types.SimpleNamespace(
                                __cuda_array_interface__=dict(base, **changes)
                            )
                            with self.assertRaises(error):
                                method(
                                    output, windows, context=0x2000, stream=0x3000,
                                    max_compressed_bytes=2048,
                                )
                self.assertNotIn("batch_read", library.calls)
                self.assertNotIn("batch_submit", library.calls)

    def test_batch_preserves_inter_request_padding_in_native_descriptor(self):
        library = _FakeLibrary()
        windows = (_WindowValue(0, 0, 4, 4), _WindowValue(4, 0, 4, 4))
        interface = _CudaArray((2, 1, 4, 4), np.uint16).__cuda_array_interface__
        output = types.SimpleNamespace(
            __cuda_array_interface__=dict(interface, strides=(48, 32, 8, 2)),
        )
        with (
            mock.patch.object(_core, "_lib", return_value=library),
            mock.patch.object(jpeg2000, "_CudaContext"),
            jpeg2000.Jpeg2000Source("fixture.jp2") as source,
        ):
            options = dict(context=0x2000, stream=0x3000, max_compressed_bytes=2048)
            receipt = source.read_many_device_into(output, windows, **options)
            self.assertEqual(receipt.request_count, 2)
            self.assertEqual(library.batch_span, (48, 80))
            with source.submit_many_device_into(output, windows, **options) as pending:
                self.assertEqual(library.batch_span, (48, 80))
                self.assertIs(pending.complete()[0], output)

    def test_batch_rejects_large_window_coordinates_before_uint64_conversion(self):
        library = _FakeLibrary()
        with mock.patch.object(_core, "_lib", return_value=library):
            with jpeg2000.Jpeg2000Source("fixture.jp2") as source:
                with self.assertRaises(OverflowError):
                    source.submit_many_device_into(
                        _CudaArray((1, 1, 4, 4), np.uint8), (_WindowValue(1 << 64, 0, 4, 4),),
                         context=0x2000, stream=0x3000, max_compressed_bytes=2048,
                    )
                self.assertNotIn("batch_submit", library.calls)

    def test_batch_receipt_distinguishes_absent_facts_from_known_zero(self):
        library = _FakeLibrary()
        groups = (
            ("reused_request_count",),
            ("decoded_bytes",),
            ("arena_bytes", "mapping_bytes"),
            ("device_to_device_bytes", "host_to_device_bytes", "storage_read_bytes", "conversion_bytes"),
            ("retained_compressed_bytes",),
            ("decoder_reused", "lanes_reused"),
            ("device_scratch_high_water_bytes", "pinned_scratch_high_water_bytes"),
            ("device_allocation_calls", "pinned_allocation_calls"),
            ("native_capacity_bytes", "native_retained_bytes", "native_peak_bytes"),
        )
        fields = {field for group in groups for field in group}
        output = _CudaArray((2, 1, 4, 4), np.uint8)
        windows = (_WindowValue(0, 0, 4, 4), _WindowValue(4, 0, 4, 4))
        options = dict(context=0x2000, stream=0x3000, max_compressed_bytes=2048)
        with (
            mock.patch.object(_core, "_lib", return_value=library),
            mock.patch.object(jpeg2000, "_CudaContext"),
            jpeg2000.Jpeg2000Source("fixture.jp2") as source,
        ):
            for bit, expected in enumerate(groups):
                with self.subTest(bit=bit):
                    library.batch_known_flags = 1 << bit
                    receipt = source.read_many_device_into(output, windows, **options)
                    self.assertEqual(
                        {field for field in fields if getattr(receipt, field) is not None},
                        set(expected),
                    )
                    self.assertIsNone(receipt.iterator_budget_bytes)
                    self.assertEqual(receipt.requested_bytes, receipt.output_bytes)
                    if "native_capacity_bytes" in expected:
                        self.assertEqual(receipt.native_capacity_bytes, 0)
            library.batch_known_flags = 1 << len(groups)
            with self.assertRaises(_core.CugeoRasterError):
                source.read_many_device_into(output, windows, **options)

    def test_pending_batch_retains_output_until_complete_and_close_is_idempotent(self):
        library = _FakeLibrary()
        with mock.patch.object(_core, "_lib", return_value=library), mock.patch.object(jpeg2000, "_CudaContext"):
            with jpeg2000.Jpeg2000Source("fixture.jp2") as source:
                output = _CudaArray((2, 1, 4, 4), np.uint8)
                pending = source.submit_many_device_into(output, (_WindowValue(0, 0, 4, 4), _WindowValue(4, 0, 4, 4)),  context=0x2000, stream=0x3000, max_compressed_bytes=2048)
                self.assertIs(pending._output, output)
                self.assertNotIn("batch_complete", library.calls)
                result, receipt = pending.complete()
                self.assertIs(result, output)
                self.assertEqual(receipt.request_count, 2)
                self.assertTrue(pending.closed)
                self.assertIs(pending.complete()[0], output)
                pending.close()
                self.assertEqual(library.calls.count("batch_close"), 1)

    def test_partition_planner_preserves_tile_geometry_across_pool_budgets(self):
        source = object.__new__(jpeg2000.Jpeg2000Source)
        source._source = _core.ct.c_void_p(1)
        self.addCleanup(setattr, source, "_source", _core.ct.c_void_p())
        source.path = "sentinel.jp2"
        source.info = jpeg2000.Jpeg2000Info(
            width=10_980,
            height=10_980,
            components=1,
            precision=15,
            dtype=DType.UINT16,
            codec="jpeg2000",
            container="jp2",
            metadata_authority="gmljp2",
            resolution_levels=5,
            tile_width=1_024,
            tile_height=1_024,
            tiles_x=11,
            tiles_y=11,
        )
        with mock.patch.object(jpeg2000.os.path, "getsize", return_value=96_062_271):
            windows = source.partition_plan(
                "auto",
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=256 << 20,
                pinned_scratch_bytes=16 << 20,
            )
            self.assertEqual(len(windows), 8)
            self.assertEqual(windows[0], (0, 0, 3072, 6144))
            self.assertEqual(windows[-1], (9216, 6144, 1764, 4836))
            self.assertEqual(
                sum(width * height for _, _, width, height in windows),
                10_980 * 10_980,
            )
            reduced = source.partition_plan(
                "auto",
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=256 << 20,
                pinned_scratch_bytes=16 << 20,
                discard_levels=1,
            )
            self.assertEqual(len(reduced), 8)
            self.assertEqual(reduced[0], (0, 0, 1536, 3072))
            self.assertEqual(reduced[-1], (4608, 3072, 882, 2418))
            self.assertEqual(
                sum(width * height for _, _, width, height in reduced),
                5_490 * 5_490,
            )
            source.info = dataclasses.replace(
                source.info,
                width=130,
                height=98,
                tile_width=31,
                tile_height=29,
                tiles_x=5,
                tiles_y=4,
            )
            irregular = source.partition_plan(
                2,
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=32 << 20,
                pinned_scratch_bytes=1 << 20,
                discard_levels=1,
            )
            self.assertEqual(irregular, ((0, 0, 47, 49), (47, 0, 18, 49)))
            source.info = dataclasses.replace(
                source.info,
                width=10_980,
                height=10_980,
                tile_width=1_024,
                tile_height=1_024,
                tiles_x=11,
                tiles_y=11,
            )
            downshifted = source.partition_plan(
                "auto",
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=64 << 20,
                pinned_scratch_bytes=16 << 20,
            )
            self.assertEqual(downshifted, windows)
            tuned = source.partition_plan(
                32,
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=512 << 20,
                pinned_scratch_bytes=16 << 20,
            )
            self.assertEqual(len(tuned), 32)
            explicit = source.partition_plan(
                8,
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=64 << 20,
                pinned_scratch_bytes=16 << 20,
            )
            self.assertEqual(explicit, windows)

    def test_affine_partition_planner_covers_destination_and_translates_coordinates(self):
        source = object.__new__(jpeg2000.Jpeg2000Source)
        source._source = _core.ct.c_void_p(1)
        self.addCleanup(setattr, source, "_source", _core.ct.c_void_p())
        source.path = "sentinel.jp2"
        source.info = jpeg2000.Jpeg2000Info(
            width=10_980,
            height=10_980,
            components=1,
            precision=15,
            dtype=DType.UINT16,
            codec="jpeg2000",
            container="jp2",
            metadata_authority="gmljp2",
            resolution_levels=5,
            tile_width=1_024,
            tile_height=1_024,
            tiles_x=11,
            tiles_y=11,
        )
        transform = (0.0, 2.0, 0.0, 0.0, 0.0, 2.0)
        with mock.patch.object(jpeg2000.os.path, "getsize", return_value=96_062_271):
            plan = source.affine_partition_plan(
                (5_490, 5_490),
                Affine.from_gdal(*transform),
                "auto",
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=256 << 20,
                pinned_scratch_bytes=16 << 20,
            )
            self.assertEqual(len(plan), 8)
            self.assertEqual(plan[0][0], (0, 0, 1536, 3072))
            self.assertEqual(plan[-1][0], (4608, 3072, 882, 2418))
            self.assertEqual(
                sum(width * height for (_, _, width, height), _ in plan),
                5_490 * 5_490,
            )
            for (x, y, width, height), lane_transform in plan:
                self.assertGreater(width, 0)
                self.assertGreater(height, 0)
                for local_x, local_y in ((0, 0), (width, height)):
                    global_source = (
                        transform[0] + transform[1] * (x + local_x),
                        transform[3] + transform[5] * (y + local_y),
                    )
                    self.assertIsInstance(lane_transform, Affine)
                    lane_source = lane_transform @ (local_x, local_y)
                    self.assertEqual(lane_source, global_source)

            tiny = source.affine_partition_plan(
                (1, 1),
                Affine.from_gdal(*(0.0, 10_980.0, 0.0, 0.0, 0.0, 10_980.0)),
                "auto",
                max_compressed_bytes=256 << 20,
                device_scratch_bytes=256 << 20,
                pinned_scratch_bytes=16 << 20,
            )
            self.assertEqual(len(tiny), 1)
            with self.assertRaisesRegex(ValueError, "destination grid"):
                source.affine_partition_plan(
                    (1, 1),
                    Affine.from_gdal(*(0.0, 10_980.0, 0.0, 0.0, 0.0, 10_980.0)),
                    8,
                    max_compressed_bytes=256 << 20,
                    device_scratch_bytes=256 << 20,
                    pinned_scratch_bytes=16 << 20,
                )

    def test_partitioned_affine_execution_aggregates_and_cleans_up_failures(self):
        plan = (
            ((0, 0, 4, 4), Affine.identity()),
            ((4, 0, 4, 4), Affine.translation(4, 0)),
        )

        class Context:
            def __init__(self, _context):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

        class Stream:
            created = []

            def __init__(self, _context):
                self.ptr = 0x3000 + len(self.created)
                self.closed = False
                self.created.append(self)

            def close(self):
                self.closed = True

        class Allocation:
            created = []

            def __init__(self):
                self.info = types.SimpleNamespace(
                    device_pointer=0x8000 + 0x1000 * len(self.created)
                )
                self.closed = False
                self.created.append(self)

            def close(self):
                self.closed = True
                self.info = None

        class Layout:
            def __init__(self, _shape, _dtype, *, context):
                self.context = context

            def allocate_bip(self, **_options):
                return Allocation()

            def close(self):
                pass

        class Execution:
            def __init__(self, index):
                self.index = index
                self.waited = False
                self.closed = False

            def wait(self):
                self.waited = True

            def explain(self):
                return {
                    "window": (self.index * 4, 0, 5, 4),
                    "decoded_bytes": 20,
                    "storage_read_bytes": 100 if self.index == 0 else 0,
                    "device_scratch_capacity_bytes": 32,
                    "device_scratch_high_water_bytes": 16,
                    "pinned_scratch_capacity_bytes": 8,
                    "pinned_scratch_high_water_bytes": 4,
                    "foreign_device_capacity_bytes": None,
                    "foreign_device_high_water_bytes": None,
                    "foreign_pinned_capacity_bytes": None,
                    "foreign_pinned_high_water_bytes": None,
                    "compressed_h2d_bytes": None,
                    "d2h_bytes": 0,
                    "d2d_bytes": 0,
                    "conversion_bytes": 0,
                    "host_controller_wait_ns": 1,
                    "intermediate_device_capacity_bytes": 36,
                }

            def close(self):
                self.closed = True

        class Prepared:
            def __init__(self, index, *, fail=False):
                self.index = index
                self.fail = fail
                self.closed = False
                self.scratch_shape = (4, 5)
                self.scratch_dtype = "uint8"
                self._receipt = types.SimpleNamespace(
                    scratch=types.SimpleNamespace(extent_bytes=20),
                    sampled_scratch=types.SimpleNamespace(extent_bytes=0),
                )
                self.execution = None

            def enqueue(self, **_buffers):
                if self.fail:
                    raise _core.CugeoRasterError("injected lane failure")
                self.execution = Execution(self.index)
                return self.execution

            def close(self):
                self.closed = True

        def run(*, fail: bool):
            Stream.created = []
            Allocation.created = []
            source = object.__new__(jpeg2000.Jpeg2000Source)
            source._source = _core.ct.c_void_p(1)
            source.path = "sentinel.jp2"
            source.info = jpeg2000.Jpeg2000Info(
                width=8,
                height=4,
                components=1,
                precision=8,
                dtype=DType.UINT8,
                codec="jpeg2000",
                container="jp2",
                metadata_authority="none",
                tile_width=4,
                tile_height=4,
                tiles_x=2,
                tiles_y=1,
            )
            prepared = [Prepared(0), Prepared(1, fail=fail)]
            with (
                mock.patch.object(source, "affine_partition_plan", return_value=plan),
                mock.patch.object(
                    source, "prepare_affine_device", side_effect=prepared
                ),
                mock.patch.object(jpeg2000, "_ManagedCudaStream", Stream),
                mock.patch.object(jpeg2000, "_CudaContext", Context),
                mock.patch.object(jpeg2000, "_synchronize_stream"),
                mock.patch("cugeo.raster._layout_cuda.CudaLayoutCopy", Layout),
                mock.patch.object(jpeg2000.os.path, "getsize", return_value=100),
            ):
                if fail:
                    with self.assertRaisesRegex(
                        _core.CugeoRasterError, "injected lane failure"
                    ):
                        source.read_partitioned_affine_device_into(
                            _CudaArray((4, 8), np.uint8),
                            destination_shape=(4, 8),
                            destination_to_source=plan[0][1],
                            resampling=cugeo.raster.enums.Resampling.bilinear,
                            context=0x2000,
                            producer_stream=0x2500,
                            partitions=2,
                            max_compressed_bytes=100,
                            device_scratch_bytes=32 << 20,
                            pinned_scratch_bytes=1 << 20,
                        )
                    receipt = None
                else:
                    receipt = source.read_partitioned_affine_device_into(
                        _CudaArray((4, 8), np.uint8),
                        destination_shape=(4, 8),
                        destination_to_source=plan[0][1],
                        resampling=cugeo.raster.enums.Resampling.bilinear,
                        context=0x2000,
                        producer_stream=0x2500,
                        partitions=2,
                        max_compressed_bytes=100,
                        device_scratch_bytes=32 << 20,
                        pinned_scratch_bytes=1 << 20,
                    )
            source._source = _core.ct.c_void_p()
            self.assertTrue(all(owner.closed for owner in prepared))
            self.assertTrue(all(stream.closed for stream in Stream.created))
            self.assertTrue(all(owner.closed for owner in Allocation.created))
            return receipt, prepared

        receipt, prepared = run(fail=False)
        self.assertEqual(receipt["logical_output_bytes"], 32)
        self.assertEqual(receipt["decoded_bytes"], 40)
        self.assertEqual(receipt["storage_read_bytes"], 100)
        self.assertEqual(receipt["partition_count"], 2)
        self.assertEqual(receipt["wait_count"], 2)
        self.assertEqual(receipt["compressed_snapshot_count"], 1)
        self.assertEqual(receipt["intermediate_device_capacity_bytes"], 72)
        self.assertEqual(receipt["device_scratch_capacity_bytes"], 32)
        self.assertEqual(receipt["device_scratch_high_water_bytes"], 16)
        self.assertEqual(receipt["pinned_scratch_capacity_bytes"], 8)
        self.assertEqual(receipt["pinned_scratch_high_water_bytes"], 4)
        self.assertEqual(receipt["intermediate_device_allocation_count"], 4)
        self.assertTrue(all(owner.execution.waited for owner in prepared))
        self.assertTrue(all(owner.execution.closed for owner in prepared))
        run(fail=True)

    def test_namespace_and_ctypes_records_match_public_api(self):
        self.assertEqual(
            jpeg2000.__all__,
            [
                "Jpeg2000AffineExecution",
                "Jpeg2000AffinePrepared",
                "Jpeg2000BandMetadata",
                "Jpeg2000BatchReceipt",
                "PendingBatch",
                "Jpeg2000Execution",
                "Jpeg2000Info",
                "Jpeg2000Prepared",
                "Jpeg2000RejectedError",
                "Jpeg2000RejectionReason",
                "Jpeg2000RejectionReceipt",
                "Jpeg2000Source",
            ],
        )
        abi = Path(__file__).resolve().parents[1] / "tests/abi"
        mirrors = json.loads((abi / "mirrors.json").read_text())
        sizes = {parts[0]: int(parts[1].removeprefix("size="))
                 for line in (abi / "snapshots/layout-lp64.txt").read_text().splitlines()[1:]
                 if (parts := line.split())}
        for record in (
            _core._Jpeg2000InfoV1, _core._Jpeg2000GeoreferenceV1,
            _core._Jpeg2000PrepareOptionsV1, _core._Jpeg2000SelectionV1,
            _core._Jpeg2000PrepareReceiptV1, _core._Jpeg2000ExecutionReceiptV1,
            _core._Jpeg2000BatchOptionsV1, _core._Jpeg2000BatchOutputV1,
            _core._Jpeg2000BatchReceiptV1, _core._Jpeg2000AffineOptionsV1,
            _core._DecodeSamplingIo, _core._Jpeg2000AffinePrepareReceiptV1,
            _core._Jpeg2000AffineExecutionReceiptV1,
        ):
            key = f"cugeo.raster._ffi.structures:{record.__name__}"
            native, = [name for name, item in mirrors.items() if key in item.get("ctypes", ())]
            with self.subTest(record=key):
                self.assertEqual(_core.ct.sizeof(record), sizes[native])

    def test_metadata_and_owner_lifecycle(self):
        library = _FakeLibrary()
        with mock.patch.object(_core, "_lib", return_value=library):
            source = jpeg2000.Jpeg2000Source("fixture.jp2")
            self.assertEqual(source.info.shape, (24, 32, 1))
            self.assertIs(source.info.dtype, DType.UINT8)
            self.assertEqual(source.info.container, "jp2")
            self.assertEqual(source.info.metadata_authority, "geojp2")
            self.assertEqual(source.georeference.crs.to_epsg(), 32631)
            self.assertEqual(source.band_metadata[0].color_interpretation, "gray")
            self.assertEqual(source.band_metadata[0].scale, 0.25)
            self.assertEqual(source.band_metadata[0].offset, 4.0)
            self.assertEqual(source.georeference.nodata, -9999.0)
            self.assertEqual(source.georeference.rpcs._native_values(), tuple(map(float, range(92))))
            self.assertEqual(
                source.georeference.transform.to_gdal(),
                (590590.0, 10.0, 0.0, 5790520.0, 0.0, -10.0),
            )
            source.close()
            self.assertTrue(source.closed)
            with self.assertRaisesRegex(ValueError, "closed"):
                source.__enter__()

    def test_every_native_rejection_value_is_preserved_without_message_parsing(self):
        prepare_reasons = (
            jpeg2000.Jpeg2000RejectionReason.BACKEND_UNAVAILABLE,
            jpeg2000.Jpeg2000RejectionReason.COMPRESSED_FILE_TOO_LARGE,
            jpeg2000.Jpeg2000RejectionReason.SCRATCH_BOUND_UNAVAILABLE,
            jpeg2000.Jpeg2000RejectionReason.BACKEND_REJECTED,
        )
        enqueue_reasons = (
            jpeg2000.Jpeg2000RejectionReason.RESOLUTION_UNSUPPORTED,
            jpeg2000.Jpeg2000RejectionReason.WINDOW_OUT_OF_BOUNDS,
            jpeg2000.Jpeg2000RejectionReason.DESTINATION_MISMATCH,
            jpeg2000.Jpeg2000RejectionReason.LAYOUT_UNSUPPORTED,
        )
        observed = set()
        for reason in prepare_reasons:
            with self.subTest(phase="prepare", reason=reason):
                library = _FakeLibrary(prepare_rejection=reason)
                with (
                    mock.patch.object(_core, "_lib", return_value=library),
                    mock.patch.object(
                        _core, "_cuda_stream", side_effect=lambda stream, *args: (0x3000, stream)
                    ),
                ):
                    source = jpeg2000.Jpeg2000Source("fixture.jp2")
                    with self.assertRaises(jpeg2000.Jpeg2000RejectedError) as raised:
                        source.prepare_device(
                            context=0x2000,
                            stream=0x3000,
                            max_compressed_bytes=4096,
                        )
                    self.assertEqual(str(raised.exception), "opaque native failure")
                    self.assertEqual(raised.exception.receipt.phase, "prepare")
                    self.assertIs(raised.exception.receipt.first_rejection, reason)
                    observed.add(reason)
                    source.close()

        destination = _CudaArray((24, 32), np.uint8)
        for reason in enqueue_reasons:
            with self.subTest(phase="enqueue", reason=reason):
                library = _FakeLibrary(enqueue_rejection=reason)
                with (
                    mock.patch.object(_core, "_lib", return_value=library),
                    mock.patch.object(_core, "_require_cuda_array_ready"),
                    mock.patch.object(
                        _core, "_cuda_stream", side_effect=lambda stream, *args: (0x3000, stream)
                    ),
                ):
                    source = jpeg2000.Jpeg2000Source("fixture.jp2")
                    prepared = source.prepare_device(
                        context=0x2000,
                        stream=0x3000,
                        max_compressed_bytes=4096,
                    )
                    with self.assertRaises(jpeg2000.Jpeg2000RejectedError) as raised:
                        prepared.read_device_into(destination)
                    self.assertEqual(str(raised.exception), "opaque native failure")
                    self.assertEqual(raised.exception.receipt.phase, "enqueue")
                    self.assertIs(raised.exception.receipt.first_rejection, reason)
                    observed.add(reason)
                    prepared.close()
                    source.close()

        self.assertEqual(
            observed,
            set(jpeg2000.Jpeg2000RejectionReason)
            - {jpeg2000.Jpeg2000RejectionReason.NONE},
        )
        self.assertNotEqual(
            jpeg2000.Jpeg2000RejectionReason.SCRATCH_BOUND_UNAVAILABLE,
            jpeg2000.Jpeg2000RejectionReason.BACKEND_REJECTED,
        )

    def test_native_rejection_codes_survive_prepare_and_enqueue(self):
        reasons = {
            3: jpeg2000.Jpeg2000RejectionReason.SCRATCH_BOUND_UNAVAILABLE,
            2: jpeg2000.Jpeg2000RejectionReason.BACKEND_UNAVAILABLE,
            4: jpeg2000.Jpeg2000RejectionReason.BACKEND_REJECTED,
        }
        for phase in ("prepare", "enqueue"):
            for status, reason in reasons.items():
                with self.subTest(phase=phase, status=status):
                    library = _FakeLibrary(
                        prepare_rejection=reason if phase == "prepare" else 0,
                        enqueue_rejection=reason if phase == "enqueue" else 0,
                        prepare_status=status,
                        enqueue_status=status,
                    )
                    with (
                        mock.patch.object(_core, "_lib", return_value=library),
                        mock.patch.object(_core, "_require_cuda_array_ready"),
                        mock.patch.object(
                            _core, "_cuda_stream", side_effect=lambda stream, *args: (0x3000, stream)
                        ),
                    ):
                        with jpeg2000.Jpeg2000Source("fixture.jp2") as source:
                            prepared = None
                            if phase == "prepare":
                                operation = lambda: source.prepare_device(
                                    context=0x2000,
                                    stream=0x3000,
                                    max_compressed_bytes=4096,
                                )
                            else:
                                prepared = source.prepare_device(
                                    context=0x2000,
                                    stream=0x3000,
                                    max_compressed_bytes=4096,
                                )
                                operation = lambda: prepared.read_device_into(
                                    _CudaArray((24, 32), np.uint8)
                                )
                            try:
                                with self.assertRaises(
                                    jpeg2000.Jpeg2000RejectedError
                                ) as raised:
                                    operation()
                                failure = raised.exception
                                self.assertEqual(failure.code, status)
                                self.assertEqual(str(failure), "opaque native failure")
                                self.assertEqual(failure.receipt.phase, phase)
                                self.assertIs(failure.receipt.first_rejection, reason)
                                cause_type = (
                                    _core.UnsupportedError if status == 2
                                    else _core.CugeoRasterError
                                )
                                self.assertIs(type(failure.__cause__), cause_type)
                                self.assertEqual(failure.__cause__.code, status)
                            finally:
                                if prepared is not None:
                                    prepared.close()

    def test_rejection_handler_preserves_non_native_controls(self):
        error = _core._error()
        error.message = b"opaque native failure"
        error.code = 3
        receipt = types.SimpleNamespace(
            first_rejection=jpeg2000.Jpeg2000RejectionReason.NONE
        )
        jpeg2000._check_with_rejection(0, error, receipt, "prepare")
        with self.assertRaises(_core.CugeoRasterError) as raised:
            jpeg2000._check_with_rejection(3, error, receipt, "prepare")
        self.assertIs(type(raised.exception), _core.CugeoRasterError)
        self.assertEqual(raised.exception.code, 3)

        receipt.first_rejection = 999
        with self.assertRaises(_core.CugeoRasterError) as raised:
            jpeg2000._check_with_rejection(3, error, receipt, "prepare")
        self.assertEqual(raised.exception.code, 3)
        self.assertIs(type(raised.exception.__cause__), ValueError)

        receipt.first_rejection = (
            jpeg2000.Jpeg2000RejectionReason.SCRATCH_BOUND_UNAVAILABLE
        )
        with mock.patch.object(
            _core, "_check", side_effect=_core.CugeoRasterError("binding failure")
        ):
            with self.assertRaises(jpeg2000.Jpeg2000RejectedError) as raised:
                jpeg2000._check_with_rejection(3, error, receipt, "prepare")
        self.assertEqual(raised.exception.code, 3)
        self.assertIs(type(raised.exception.__cause__), _core.CugeoRasterError)
        self.assertIsNone(raised.exception.__cause__.code)

    def test_execution_retains_destination_and_snapshot_owner_until_close(self):
        class Context:
            def __index__(self):
                return 0x2000

        context = Context()
        context_ref = weakref.ref(context)
        library = _FakeLibrary()
        destination = _CudaArray((24, 32), np.uint8)
        stream = object()
        with (
            mock.patch.object(_core, "_lib", return_value=library),
            mock.patch.object(_core, "_require_cuda_array_ready"),
            mock.patch.object(_core, "_cuda_stream", side_effect=lambda stream, *args: (0x3000, stream)),
        ):
            source = jpeg2000.Jpeg2000Source("fixture.jp2")
            source_ref = weakref.ref(source)
            destination_ref = weakref.ref(destination)
            execution = source.read_device_into(
                destination,
                context=context,
                stream=stream,
                max_compressed_bytes=4096,
            )
            del source, destination, context
            gc.collect()
            # One-shot preparation closes its source-facing owner; native/Rust
            # execution ownership retains the immutable compressed snapshot.
            self.assertIsNone(source_ref())
            self.assertIsNotNone(destination_ref())
            self.assertIsNotNone(context_ref())
            self.assertTrue(execution.query())
            self.assertIs(execution.wait(), destination_ref())
            facts = execution.explain()
            canonical = {
                "schema_version", "parser", "container", "metadata_authority",
                "codec", "backend_policy", "first_rejection", "fallback",
                "context", "stream", "source_x_origin", "source_y_origin",
                "source_x_limit", "source_y_limit", "source_width",
                "source_height", "source_components", "source_precision",
                "source_dtype", "resolution_levels",
                "requested_device_scratch_kind",
                "requested_device_scratch_capacity_bytes",
                "requested_pinned_scratch_kind",
                "requested_pinned_scratch_capacity_bytes", "source_file_bytes",
                "storage_read_bytes", "retained_compressed_bytes",
                "compressed_host_allocation_calls", "cugeo_raster_retained_host_bytes",
                "preparation_duration_ns", "discard_levels", "resolution_bounds",
                "resolution_dimensions", "source_window", "output_residency",
                "output_layout", "logical_output_bytes", "addressed_output_bytes",
                "caller_output_capacity_bytes", "cugeo_raster_output_allocation_calls",
                "host_submission", "host_submission_ns", "device_scratch",
                "device_scratch_capacity_bytes",
                "device_scratch_high_water_bytes",
                "device_scratch_allocation_calls", "pinned_host_scratch",
                "pinned_scratch_capacity_bytes",
                "pinned_scratch_high_water_bytes",
                "pinned_scratch_allocation_calls", "foreign_device_memory",
                "foreign_device_capacity_bytes",
                "foreign_device_high_water_bytes", "foreign_pinned_capacity_bytes",
                "foreign_pinned_memory", "foreign_pinned_high_water_bytes",
                "compressed_h2d_bytes",
                "d2h_bytes", "d2d_bytes", "conversion_bytes",
                "host_controller_wait", "host_controller_wait_ns", "device_completion",
                "raw_processing_status",
            }
            self.assertLessEqual(canonical, set(facts))
            self.assertEqual(facts["allocator_api"], {
                "device": "shared-pool-resource", "pinned": "shared-pool-resource"})
            self.assertEqual(facts["scratch_accounting_scope"],
                             "shared-resource-cumulative-through-observation")
            self.assertEqual(facts["backend"], "direct-nvjpeg2000")
            self.assertEqual(facts["backend_policy"], "direct-nvjpeg2000")
            self.assertFalse(facts["fallback"])
            self.assertTrue(facts["allocator_calls_may_block_host"])
            self.assertTrue(facts["allocator_calls_may_synchronize_device"])
            self.assertEqual(facts["parser"], "native-jpeg2000")
            self.assertEqual(facts["container"], "jp2")
            self.assertEqual(facts["metadata_authority"], "geojp2")
            self.assertEqual(facts["codec"], "jpeg2000")
            self.assertEqual(facts["first_rejection"], "none")
            self.assertEqual(facts["source_dtype"], "uint8")
            self.assertEqual(
                facts["reference_grid_bounds"], (3, 5, 35, 29)
            )
            self.assertEqual(facts["source_file_bytes"], 1024)
            self.assertEqual(facts["storage_read_bytes"], 1024)
            self.assertEqual(facts["cugeo_raster_retained_host_bytes"], 1024)
            self.assertEqual(facts["preparation_duration_ns"], 1234)
            self.assertEqual(facts["host_submission_ns"], 5678)
            self.assertEqual(facts["resolution_bounds"], (2, 3, 34, 27))
            self.assertEqual(facts["resolution_dimensions"], (32, 24))
            self.assertEqual(facts["source_window"], (0, 0, 32, 24))
            self.assertEqual(facts["output_residency"], "cuda-device")
            self.assertEqual(facts["output_layout"], "pitched-bip")
            self.assertFalse(facts["enqueue_explicit_stream_synchronize"])
            self.assertIsNone(facts["device_scratch_capacity_bytes"])
            self.assertEqual(facts["device_scratch_high_water_bytes"], 0)
            self.assertIsNone(facts["pinned_scratch_capacity_bytes"])
            self.assertEqual(facts["pinned_scratch_high_water_bytes"], 0)
            self.assertEqual(facts["foreign_device_high_water_bytes"], 0)
            self.assertEqual(facts["foreign_pinned_high_water_bytes"], 0)
            self.assertEqual(
                facts["device_scratch"],
                {"capacity_bytes": None, "high_water_bytes": 0},
            )
            self.assertEqual(
                facts["foreign_pinned_memory"],
                {"capacity_bytes": None, "high_water_bytes": 0},
            )
            self.assertIsNone(facts["compressed_h2d_bytes"])
            self.assertIsNone(facts["d2h_bytes"])
            self.assertIsNone(facts["d2d_bytes"])
            self.assertIsNone(facts["host_controller_wait_ns"])
            self.assertIsNone(facts["raw_processing_status"])
            execution.close()
            gc.collect()
            self.assertIsNone(context_ref())
            self.assertIn("prepare", library.calls)
            self.assertIn("enqueue", library.calls)
            self.assertIn("execution_close", library.calls)

    def test_affine_execution_retains_all_buffers_and_has_one_combined_completion(self):
        library = _FakeLibrary()
        scratch = _CudaArray((8, 10), np.uint8)
        destination = _CudaArray((5, 6), np.uint8)
        status = _CudaArray((30,), np.uint8)
        stream = object()
        with (
            mock.patch.object(_core, "_lib", return_value=library),
            mock.patch.object(_core, "_require_cuda_array_ready"),
            mock.patch.object(_core, "_cuda_stream", side_effect=lambda stream, *args: (0x3000, stream)),
            jpeg2000.Jpeg2000Source("fixture.jp2") as source,
            ExitStack() as resources,
        ):
            prepared = resources.enter_context(source.prepare_affine_device(
                destination_shape=(5, 6),
                destination_to_source=Affine.from_gdal(*(3.0, 1.5, 0.0, 4.0, 0.0, 1.5)),
                context=0x2000,
                stream=stream,
                max_compressed_bytes=4096,
                resampling=cugeo.raster.enums.Resampling.bilinear,
            ))
            self.assertEqual(prepared.scratch_shape, (8, 10))
            execution = resources.enter_context(prepared.enqueue(
                decode_scratch=scratch,
                destination=destination,
                status=status,
            ))
            refs = tuple(weakref.ref(value) for value in (scratch, destination, status))
            del scratch, destination, status
            gc.collect()
            self.assertTrue(all(reference() is not None for reference in refs))
            self.assertTrue(execution.query())
            self.assertIs(execution.wait(), refs[1]())
            facts = execution.explain()
            self.assertEqual(facts["backend"], "direct-nvjpeg2000")
            self.assertEqual(facts["compute_backend"], "cuda-generic-strided")
            self.assertFalse(facts["fallback"])
            self.assertEqual(facts["device_completion"], "complete")
            self.assertEqual(facts["window"], (3, 4, 10, 8))
            self.assertEqual(facts["destination_window"], (0, 0, 6, 5))
            self.assertEqual(facts["decoded_bytes"], 80)
            self.assertEqual(facts["logical_output_bytes"], 30)
            self.assertEqual(facts["intermediate_device_capacity_bytes"], 110)
            self.assertEqual(facts["decoded_pixel_host_round_trip_bytes"], 0)
            self.assertEqual(facts["public_wait_count"], 1)
            self.assertTrue(facts["allocator_calls_may_block_host"])
            self.assertTrue(facts["allocator_calls_may_synchronize_device"])
            execution.close()
            prepared.close()
            source.close()
            self.assertIn("affine_prepare", library.calls)
            self.assertIn("affine_enqueue", library.calls)
            self.assertIn("affine_wait", library.calls)
            self.assertIn("affine_execution_close", library.calls)

    def test_affine_preflight_rejects_missing_scratch_and_negative_stream(self):
        library = _FakeLibrary()
        with (
            mock.patch.object(_core, "_lib", return_value=library),
            mock.patch.object(_core, "_require_cuda_array_ready"),
            jpeg2000.Jpeg2000Source("fixture.jp2") as source,
            ExitStack() as resources,
        ):
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                source.prepare_affine_device(
                    destination_shape=(5, 6),
                    destination_to_source=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
                    context=0x2000,
                    stream=-1,
                    max_compressed_bytes=4096,
                )
            with mock.patch.object(
                _core, "_cuda_stream", side_effect=lambda stream, *args: (0x3000, stream)
            ):
                prepared = resources.enter_context(source.prepare_affine_device(
                    destination_shape=(5, 6),
                    destination_to_source=Affine.from_gdal(*(0, 1, 0, 0, 0, 1)),
                    context=0x2000,
                    stream=0x3000,
                    max_compressed_bytes=4096,
                ))
                with self.assertRaisesRegex(ValueError, "decode_scratch is required"):
                    prepared.enqueue(
                        decode_scratch=None,
                        destination=_CudaArray((5, 6), np.uint8),
                        status=_CudaArray((30,), np.uint8),
                    )
                prepared.close()
            source.close()

    def test_window_destination_stream_and_closed_failures_are_explicit(self):
        library = _FakeLibrary()
        destination = _CudaArray((24, 32), np.uint8)
        with mock.patch.object(_core, "_lib", return_value=library):
            source = jpeg2000.Jpeg2000Source("fixture.jp2")
            with self.assertRaises(_core.UnsupportedError):
                source.read_device_into(
                    destination, context=0x2000, stream=0x3000,
                    max_compressed_bytes=4096, window=_WindowValue(0.5, 0, 1, 1)
                )
            with self.assertRaises(_core.UnsupportedError):
                source.read_device_into(
                    _CudaArray((1, 1), np.uint8),
                    context=0x2000, stream=0x3000, max_compressed_bytes=4096,
                    window=_WindowValue(0, 0, 0, 1),
                )
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                source.read_device_into(
                    destination, context=0x2000, stream=-1,
                    max_compressed_bytes=4096,
                )
            with self.assertRaisesRegex(ValueError, "backend"):
                source.prepare_device(
                    context=0x2000, stream=0x3000,
                    max_compressed_bytes=4096, backend="automatic",
                )
            source.close()
            with self.assertRaisesRegex(ValueError, "closed"):
                source.read_device_into(
                    destination, context=0x2000, stream=0x3000,
                    max_compressed_bytes=4096,
                )


if __name__ == "__main__":
    unittest.main()
