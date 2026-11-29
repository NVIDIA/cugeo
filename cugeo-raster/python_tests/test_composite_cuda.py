# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import gc
import unittest
import weakref
from unittest import mock

import numpy as np

from cugeo.raster import _composite_cuda as cuda
from cugeo.raster import _core
from cugeo.raster._ffi.errors import ErrorCode


class _Function:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


def _set_handle(pointer, value):
    ct.cast(pointer, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(value)


class _FakeLibrary:
    def __init__(self, *, unavailable=False):
        self.accumulations = 0
        self.lifecycle = 1
        self.fail_accumulate = False

        def prepare(_plan, _context, output, error):
            if unavailable:
                error._obj.code = 5
                error._obj.message = b"CUDA unavailable: fake non-CUDA build"
                _set_handle(output, 0)
                return 5
            _set_handle(output, 101)
            return 0

        def layout(_prepared, _tile, output, _error):
            value = output._obj
            value.state_bytes = 256
            value.state_alignment = 16
            value.scratch_bytes = 4
            value.scratch_alignment = 4
            return 0

        def begin(_prepared, _descriptor, output, _error):
            _set_handle(output, 202)
            return 0

        def accumulate(_session, _descriptor, error):
            self.accumulations += 1
            if self.fail_accumulate:
                error._obj.code = 6
                error._obj.message = b"partial CUDA submission"
                return 6
            return 0

        def next_pass(_session, _error):
            return 0

        def finalize(_session, _descriptor, output, _error):
            self.lifecycle = 2
            _set_handle(output, 303)
            return 0

        def status(_session, output, _error):
            value = output._obj
            value.lifecycle = self.lifecycle
            value.required_passes = 1
            value.accumulated_candidates = self.accumulations
            value.candidate_submissions = self.accumulations
            value.completed_passes = int(self.lifecycle == 2)
            return 0

        def cancel(_session, _error):
            self.lifecycle = 3
            return 0

        def query(_execution, complete, _error):
            complete._obj.value = 1
            return 0

        def close(owner, _error):
            _set_handle(owner, 0)
            return 0

        def typed_receipt(phase):
            def query_typed(_handle, output, _error):
                value = ct.cast(
                    output, ct.POINTER(_core._CompositeComputeReceiptV2)
                )[0]
                value.abi_size = ct.sizeof(_core._CompositeComputeReceiptV2)
                value.schema_version = 2
                value.backend = 2
                value.phase = phase
                value.completion_observed = int(phase == 3)
                value.semantic_conversion_bytes_exact = 1
                value.memory_scope = 2
                value.library_allocation_count_exact = 1
                value.library_allocated_bytes_exact = 1
                value.active_memory_high_water_exact = 1
                value.candidate_dtype = 2
                value.output_dtype = 2
                value.bands = 1
                value.passes = 1
                return 0

            return query_typed

        self.cugeo_raster_composite_prepare_cuda = _Function(prepare)
        self.cugeo_raster_composite_prepared_release = _Function(lambda _prepared: None)
        self.cugeo_raster_composite_prepared_close_v1 = _Function(close)
        self.cugeo_raster_composite_cuda_state_layout = _Function(layout)
        self.cugeo_raster_composite_cuda_begin = _Function(begin)
        self.cugeo_raster_composite_cuda_session_accumulate = _Function(accumulate)
        self.cugeo_raster_composite_cuda_next_pass = _Function(next_pass)
        self.cugeo_raster_composite_cuda_session_finalize = _Function(finalize)
        self.cugeo_raster_composite_cuda_session_status = _Function(status)
        self.cugeo_raster_composite_cuda_session_compute_receipt_v2 = _Function(
            typed_receipt(2)
        )
        self.cugeo_raster_composite_cuda_cancel = _Function(cancel)
        self.cugeo_raster_composite_cuda_session_release = _Function(
            lambda _session, _error: 0
        )
        self.cugeo_raster_composite_cuda_session_close_v1 = _Function(close)
        self.cugeo_raster_composite_execution_query = _Function(query)
        self.cugeo_raster_composite_execution_wait = _Function(
            lambda _execution, _error: 0
        )
        self.cugeo_raster_composite_execution_compute_receipt_v2 = _Function(
            typed_receipt(3)
        )
        self.cugeo_raster_composite_execution_release = _Function(
            lambda _execution, _error: 0
        )
        self.cugeo_raster_composite_execution_close_v1 = _Function(close)


class _DeviceArray:
    _next_pointer = 0x10000

    def __init__(
        self,
        shape,
        typestr,
        *,
        strides=None,
        stream=None,
        read_only=False,
    ):
        self._pointer = _DeviceArray._next_pointer
        _DeviceArray._next_pointer += 0x1000
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": tuple(shape),
            "typestr": typestr,
            "strides": strides,
            "data": (self._pointer, read_only),
            "stream": stream,
        }


class _Reducer:
    kind = "first_valid"
    result_dtype = np.dtype(np.uint16)
    passes = 1


class _Plan:
    _plan = ct.c_void_p(11)
    _output_dimensions = (2, 3, 1)
    output_shape = (1, 2, 3)
    dtype = np.dtype(np.uint16)
    reducer = _Reducer()
    _products = 0


class CompositeCudaBindingTests(unittest.TestCase):
    def test_descriptor_sizes_match_frozen_64_bit_abi(self):
        if ct.sizeof(ct.c_size_t) == 8:
            self.assertEqual(ct.sizeof(cuda._CudaTileV1), 72)
            self.assertEqual(ct.sizeof(cuda._CudaLayoutV1), 72)
            self.assertEqual(ct.sizeof(cuda._CudaBeginV1), 152)
            self.assertEqual(ct.sizeof(cuda._CudaCandidateV1), 304)
            self.assertEqual(ct.sizeof(cuda._CudaOutputV1), 232)
            self.assertEqual(ct.sizeof(cuda._CudaStatusV1), 80)
            self.assertEqual(ct.sizeof(_core._CompositeComputeReceiptV2), 456)

    def test_cuda_unavailable_native_symbol_is_never_advertised_as_working(self):
        library = _FakeLibrary(unavailable=True)
        with mock.patch.object(cuda, "_native_library", return_value=library):
            with self.assertRaises(_core.UnsupportedError) as caught:
                cuda.prepare_cuda(_Plan(), context=7)
        self.assertEqual(caught.exception.code, ErrorCode.CUDA_UNAVAILABLE)

    def test_cai_buffers_are_borrowed_and_retained_until_completion(self):
        library = _FakeLibrary()
        with mock.patch.object(cuda, "_native_library", return_value=library):
            prepared = cuda.prepare_cuda(_Plan(), context=7)
            state = _DeviceArray((256,), "|u1", stream=13)
            scratch = _DeviceArray((4,), "|u1", stream=13)
            session = prepared.begin(state, scratch=scratch, stream=13)
            values = _DeviceArray((2, 3), "<u2", stream=13)
            values_reference = weakref.ref(values)
            session.accumulate(values, scene_id=1)
            del values
            gc.collect()
            self.assertIsNotNone(values_reference())
            self.assertEqual(session.status()["candidate_submissions"], 1)
            self.assertEqual(session.receipt_v2()["schema_version"], 2)
            self.assertEqual(session.receipt_v2()["layout_conversion_bytes"], 0)

            destination = _DeviceArray((2, 3), "<u2", stream=13)
            destination_reference = weakref.ref(destination)
            validity = _DeviceArray((1,), "|u1", stream=13)
            status = _DeviceArray((2, 3), "|u1", stream=13)
            count = _DeviceArray((2, 3), "<u8", stream=13)
            execution = session.finalize_into(destination, validity, status, count)
            session.close()
            del session
            del destination
            gc.collect()
            self.assertIsNotNone(values_reference())
            self.assertIsNotNone(destination_reference())
            self.assertTrue(execution.query())
            self.assertTrue(execution.receipt_v2()["timing"]["completion_observed"])
            gc.collect()
            self.assertIsNone(values_reference())
            self.assertIsNotNone(destination_reference())
            self.assertIs(execution.wait().data, destination_reference())
            execution.close()
            prepared.close()

    def test_different_producer_stream_is_rejected_before_native_submission(self):
        library = _FakeLibrary()
        with mock.patch.object(cuda, "_native_library", return_value=library):
            prepared = cuda.prepare_cuda(_Plan(), context=7)
            session = prepared.begin(
                _DeviceArray((256,), "|u1"),
                scratch=_DeviceArray((4,), "|u1"),
                stream=13,
            )
            values = _DeviceArray((2, 3), "<u2", stream=17)
            with self.assertRaises(ValueError):
                session.accumulate(values, scene_id=1)
            self.assertEqual(library.accumulations, 0)
            session.cancel()
            session.close()
            prepared.close()

    def test_default_stream_arguments_are_normalized(self):
        for stream in (0, 1, 2):
            with self.subTest(stream=stream):
                self.assertEqual(_core._cuda_stream(stream), (stream, stream))

    def test_candidate_owner_survives_partial_submission_error_until_drain(self):
        library = _FakeLibrary()
        with mock.patch.object(cuda, "_native_library", return_value=library):
            prepared = cuda.prepare_cuda(_Plan(), context=7)
            session = prepared.begin(
                _DeviceArray((256,), "|u1"),
                scratch=_DeviceArray((4,), "|u1"),
                stream=13,
            )
            values = _DeviceArray((2, 3), "<u2", stream=13)
            values_reference = weakref.ref(values)
            library.fail_accumulate = True
            with self.assertRaises(_core.CugeoRasterError):
                session.accumulate(values, scene_id=1)
            del values
            gc.collect()
            self.assertIsNotNone(values_reference())
            session.close()
            del session
            gc.collect()
            self.assertIsNone(values_reference())
            prepared.close()

    def test_strided_scalar_metadata_is_preserved_without_copy(self):
        view = cuda._scalar(
            _DeviceArray((2, 3), "<f8", strides=(64, 16)),
            "key",
            "float64",
            (2, 3),
        )
        self.assertEqual(view.row_stride, 64)
        self.assertEqual(view.pixel_stride, 16)
        self.assertEqual(view.extent, 104)

    def test_replay_digest_requires_exact_width_and_is_mandatory_for_multipass(self):
        class _MultipassReducer(_Reducer):
            passes = 2

        class _MultipassPlan(_Plan):
            reducer = _MultipassReducer()

        library = _FakeLibrary()
        with mock.patch.object(cuda, "_native_library", return_value=library):
            prepared = cuda.prepare_cuda(_MultipassPlan(), context=7)
            session = prepared.begin(
                _DeviceArray((256,), "|u1"),
                scratch=_DeviceArray((4,), "|u1"),
                stream=13,
            )
            values = _DeviceArray((2, 3), "<u2", stream=13)
            with self.assertRaises(ValueError):
                session.accumulate(values, scene_id=1)
            with self.assertRaises(ValueError):
                session.accumulate(values, scene_id=1, replay_digest=b"short")
            session.accumulate(values, scene_id=1, replay_digest=(1, 2, 3, 4))
            self.assertEqual(library.accumulations, 1)
            session.cancel()
            session.close()
            prepared.close()


if __name__ == "__main__":
    unittest.main()
