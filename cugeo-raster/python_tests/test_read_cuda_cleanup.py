# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary device-read exception and retained-resource contract controls."""

import ctypes as ct
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest import mock

from cugeo.raster import _core
from cugeo.raster.io import _reader_cuda as reader
from cugeo.raster.io._jpeg2000_masks import _Jpeg2000RecordCost
from cugeo.raster.enums import Resampling


class Resource:
    def __init__(self, failure=None, live=None):
        self.failure, self.live = failure, live
        self.attempted = self.closed = False
        self.ptr = 123
        self.info = SimpleNamespace(device_pointer=4096)

    def close(self):
        self.attempted = True
        if self.live is not None and not self.live.closed:
            raise AssertionError("dependent allocation freed before execution quiescence")
        if self.failure is not None:
            raise self.failure
        self.closed = True


class Execution(Resource):
    def __init__(self, failure=None, wait_failure=None, explain_failure=None):
        super().__init__(failure)
        self.wait_failure, self.explain_failure = wait_failure, explain_failure

    def wait(self):
        if self.wait_failure is not None:
            raise self.wait_failure

    def explain(self):
        if self.explain_failure is not None:
            raise self.explain_failure
        return {"device_completion": "complete"}


def failure(text):
    value = _core.CugeoRasterError(text)
    value.code = 6
    return value


class ReadCudaCleanupTests(unittest.TestCase):
    def test_wait_and_failed_close_retain_dependencies_until_retry(self):
        primary, cleanup = failure("read wait"), failure("execution close")
        execution = Execution(cleanup, wait_failure=primary)
        resources = tuple(Resource(live=execution) for _ in range(3))
        with self.assertRaises(_core.CugeoRasterError) as caught:
            reader._wait_and_close_execution(execution, resources)
        self.assertIs(caught.exception, primary)
        self.assertEqual(caught.exception.code, 6)
        self.assertTrue(any(str(cleanup) in note for note in primary.__notes__))
        self.assertFalse(any(owner.attempted for owner in resources))
        execution.failure = execution.wait_failure = None
        self.assertEqual(reader._wait_and_close_execution(execution, resources),
                         {"device_completion": "complete"})
        self.assertTrue(execution.closed and all(owner.closed for owner in resources))

    def test_explain_error_survives_independent_cleanup_errors(self):
        primary = failure("receipt")
        primary.__cause__ = cause = LookupError("receipt cause")
        execution = Execution(explain_failure=primary)
        cleanup, later = failure("first resource"), failure("second resource")
        resources = (Resource(cleanup), Resource(later), Resource())
        with self.assertRaises(_core.CugeoRasterError) as caught:
            reader._wait_and_close_execution(execution, resources)
        self.assertIs(caught.exception, primary)
        self.assertTrue(execution.closed and all(owner.attempted for owner in resources))
        self.assertTrue(resources[-1].closed)
        self.assertTrue(any(str(cleanup) in note for note in primary.__notes__))
        self.assertIs(primary.__cause__, cause)
        self.assertIs(primary.cleanup_error, later)
        self.assertIn(cleanup, primary.cleanup_errors)
        self.assertIn(later, primary.cleanup_errors)

    def test_success_inside_except_reports_close_failure_without_releasing_dependencies(self):
        cleanup = failure("execution close")
        execution = Execution(failure=cleanup)
        resource = Resource(live=execution)
        outer = LookupError("already handled")
        try:
            raise outer
        except LookupError:
            with self.assertRaises(_core.CugeoRasterError) as caught:
                reader._wait_and_close_execution(execution, (resource,))
        self.assertIs(caught.exception, cleanup)
        self.assertFalse(resource.attempted)
        self.assertFalse(hasattr(outer, "cleanup_error"))

    def test_first_cleanup_failure_is_reported_after_remaining_independent_cleanup(self):
        first, second = failure("first cleanup"), failure("second cleanup")
        resources = (Resource(first), Resource(second), Resource())
        with self.assertRaises(_core.CugeoRasterError) as caught:
            reader._wait_and_close_execution(Execution(), resources)
        self.assertIs(caught.exception, first)
        self.assertTrue(all(owner.attempted for owner in resources))
        self.assertTrue(resources[-1].closed)

    def test_route_close_failure_retains_actual_composed_owner_and_primary(self):
        primary, cleanup = failure("device wait"), failure("device close")
        execution = Execution(cleanup, wait_failure=primary)
        resources = (Resource(live=execution),)
        retained = []
        raw = reader._DeviceRoute("test", "none", "none", None, False, 0, (1, 1), False,
            execution=execution, on_close_failure=retained.append)
        composed = replace(raw, resources=resources, completed_facts=lambda row: row)
        with self.assertRaises(_core.CugeoRasterError) as caught:
            reader._wait_and_close(composed)
        self.assertIs(caught.exception, primary)
        self.assertEqual(retained, [composed])
        self.assertIsNot(retained[0], raw)
        self.assertFalse(resources[0].attempted)
        self.assertTrue(any(str(cleanup) in note for note in primary.__notes__))
        execution.failure = execution.wait_failure = None
        self.assertTrue(reader._close_read(composed.execution, composed.resources))
        self.assertTrue(execution.closed and resources[0].closed)

    def test_failed_close_notification_preserves_cleanup_error_and_owners(self):
        cleanup, notification = failure("close"), failure("notification")
        execution, resource = Execution(cleanup), Resource()

        def reject(route):
            self.assertIs(route.execution, execution)
            raise notification

        device = reader._DeviceRoute("test", "none", "none", None, False, 0, (1, 1), False,
            execution=execution, resources=(resource,), on_close_failure=reject)
        with self.assertRaises(_core.CugeoRasterError) as caught:
            reader._wait_and_close(device)
        self.assertIs(caught.exception, cleanup)
        self.assertTrue(any(str(notification) in note for note in cleanup.__notes__))
        self.assertFalse(resource.attempted)
        execution.failure = None
        self.assertTrue(reader._close_read(device.execution, device.resources))

    def test_successful_route_has_no_failed_close_notification(self):
        retained = []
        execution, resource = Execution(), Resource()
        device = reader._DeviceRoute("test", "none", "none", None, False, 0, (1, 1), False,
            execution=execution, resources=(resource,), on_close_failure=retained.append)
        self.assertEqual(reader._wait_and_close(device), {"device_completion": "complete"})
        self.assertFalse(retained)
        self.assertTrue(execution.closed and resource.closed)

    def _affine(self, source):
        out = SimpleNamespace(__cuda_array_interface__={"version": 3, "shape": (1, 2, 2),
            "typestr": "<u2", "data": (4096, False), "strides": (2, 4, 2), "stream": 1})
        with mock.patch("cugeo.raster.io._jpeg2000_masks.record_cost", return_value=_Jpeg2000RecordCost()):
            return reader._affine_read(source, _core.Window(0, 0, 2, 2), out, {}, (2, 2),
                resampling=Resampling.nearest, stream=0, context_value=9,
                max_compressed_bytes=4096, device_scratch_bytes=None, pinned_scratch_bytes=None,
                effective_discard_levels=0, pool=None, source_nodata=None,
                geometry=SimpleNamespace(requested=(0, 0, 2, 2), boundless=False, has_fill_value=False))

    def test_affine_setup_and_enqueue_preserve_primary_and_cleanup_independent_owners(self):
        for stage in ("prepare", "allocate", "plan_close", "enqueue"):
            with self.subTest(stage=stage):
                primary = failure(stage)
                stream, prepared = Resource(failure("stream close")), Resource(failure("prepared close"))
                prepared.scratch_shape, prepared.scratch_dtype = (1, 2, 2), "uint16"
                prepared._receipt = _core._Jpeg2000AffinePrepareReceiptV1()
                prepared._receipt.scratch.extent_bytes = 8
                prepared.enqueue = mock.Mock(side_effect=primary)
                prepare = (mock.Mock(side_effect=primary) if stage == "prepare"
                           else mock.Mock(return_value=prepared))
                source = SimpleNamespace(info=object(), _prepare_window_device=prepare)
                allocations, plans = [], []

                class Plan(Resource):
                    def __init__(self, shape, *_args, **_kwargs):
                        super().__init__()
                        self.status = shape[-1] == 1
                        if self.status and stage == "plan_close":
                            self.failure = failure("plan close")
                        plans.append(self)

                    def allocate_bip(self, **_kwargs):
                        if stage in ("allocate", "plan_close") and self.status:
                            raise primary
                        owner = Resource(failure("allocation close"))
                        allocations.append(owner)
                        return owner

                with (mock.patch("cugeo.raster.io.jpeg2000._ManagedCudaStream", return_value=stream) as managed_stream,
                      mock.patch("cugeo.raster.io.jpeg2000._synchronize_stream"),
                      mock.patch("cugeo.raster._core._require_cuda_array_ready"),
                      mock.patch("cugeo.raster._core._cuda_stream", side_effect=lambda value, *args: (0, value)),
                      mock.patch("cugeo.raster._read_geometry.request", return_value=object()),
                      mock.patch("cugeo.raster._layout_cuda.CudaLayoutCopy", Plan)):
                    with self.assertRaises(_core.CugeoRasterError) as caught:
                        self._affine(source)
                self.assertIs(caught.exception, primary)
                self.assertEqual(caught.exception.code, 6)
                if stage == "prepare":
                    self.assertFalse(prepared.attempted)
                    managed_stream.assert_not_called()
                    self.assertFalse(allocations)
                else:
                    self.assertTrue(prepared.attempted)
                    self.assertFalse(stream.attempted)
                    self.assertTrue(allocations and all(owner.attempted for owner in allocations))
                self.assertTrue(all(plan.attempted for plan in plans))

    def test_preparation_facts_fail_before_any_native_submission(self):
        from cugeo.raster.io._jpeg2000_prepared import Jpeg2000AffinePrepared
        prepared = Jpeg2000AffinePrepared(ct.c_void_p(1), object(), object(), 123, (2, 2))
        prepared._receipt = _core._Jpeg2000AffinePrepareReceiptV1()
        def enqueue(*args):
            ct.cast(args[3], ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(29)
            return 0
        def close(handle, _error):
            ct.cast(handle, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p()
            return 0
        primary = failure("preparation facts")
        native = SimpleNamespace(cugeo_raster_jpeg2000_affine_prepared_enqueue_v1=mock.Mock(side_effect=enqueue),
            cugeo_raster_jpeg2000_affine_execution_close_v1=close)
        raster = _core._Raster()
        raster.width = raster.height = 2
        raster.bands = 1
        try:
            with (mock.patch.object(prepared, "explain", side_effect=primary),
                  mock.patch("cugeo.raster._core._lib", return_value=native),
                  mock.patch("cugeo.raster._core._cuda_interface", return_value=(raster, {})),
                  mock.patch("cugeo.raster._core._require_cuda_array_ready"),
                  mock.patch("cugeo.raster._core._device_byte_buffer_info", return_value=(object(), 8192, 4, {}))):
                with self.assertRaises(_core.CugeoRasterError) as caught:
                    prepared.enqueue(decode_scratch=None, destination=object(), status=object())
            self.assertIs(caught.exception, primary)
            self.assertFalse(native.cugeo_raster_jpeg2000_affine_prepared_enqueue_v1.called)
        finally:
            prepared._prepared = ct.c_void_p()

    def test_post_submission_python_error_is_preserved_after_safe_close_retry(self):
        from cugeo.raster.io._jpeg2000_prepared import Jpeg2000AffinePrepared
        prepared = Jpeg2000AffinePrepared(ct.c_void_p(1), object(), object(), 123, (2, 2))
        prepared._receipt = _core._Jpeg2000AffinePrepareReceiptV1()
        primary, cleanup = failure("after native submission"), failure("execution close")
        flight = SimpleNamespace(closed=True, retry=False)
        stream, allocation = Resource(), Resource(live=flight)
        source = SimpleNamespace(info=object(), _prepare_window_device=mock.Mock(return_value=prepared))
        raster = _core._Raster()
        raster.width = raster.height = 2
        raster.bands = 1

        def enqueue(*args):
            ct.cast(args[3], ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(29)
            flight.closed = False
            return 77

        def close(handle, _error):
            if not flight.retry:
                flight.retry = True
                return 6
            flight.closed = True
            ct.cast(handle, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p()
            return 0

        def prepared_close(handle, _error):
            self.assertTrue(flight.closed)
            ct.cast(handle, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p()
            return 0

        def check(value, _error):
            if value == 77:
                raise primary
            if value == 6:
                raise cleanup

        class Plan(Resource):
            def __init__(self, *_args, **_kwargs):
                super().__init__()

            def allocate_bip(self, **_kwargs):
                return allocation

        native = SimpleNamespace(cugeo_raster_jpeg2000_affine_prepared_enqueue_v1=enqueue,
            cugeo_raster_jpeg2000_affine_execution_close_v1=close,
            cugeo_raster_jpeg2000_affine_prepared_close_v1=prepared_close)
        try:
            with (mock.patch.object(prepared, "explain", return_value={}),
                  mock.patch("cugeo.raster._core._lib", return_value=native),
                  mock.patch("cugeo.raster._core._check", side_effect=check),
                  mock.patch("cugeo.raster._core._cuda_interface", return_value=(raster, {})),
                  mock.patch("cugeo.raster._core._device_byte_buffer_info", return_value=(object(), 8192, 4, {})),
                  mock.patch("cugeo.raster.io.jpeg2000._ManagedCudaStream", return_value=stream) as managed_stream,
                  mock.patch("cugeo.raster.io.jpeg2000._synchronize_stream"),
                  mock.patch("cugeo.raster._core._require_cuda_array_ready"),
                  mock.patch("cugeo.raster._core._cuda_stream", side_effect=lambda value, *args: (0, value)),
                  mock.patch("cugeo.raster._read_geometry.request", return_value=object()),
                  mock.patch("cugeo.raster._layout_cuda.CudaLayoutCopy", Plan)):
                with self.assertRaises(_core.CugeoRasterError) as caught:
                    self._affine(source)
                self.assertIs(caught.exception, primary)
                self.assertEqual(caught.exception.code, 6)
                self.assertTrue(any(str(cleanup) in note for note in primary.__notes__))
                self.assertTrue(flight.closed and prepared.closed)
                self.assertTrue(allocation.closed)
                managed_stream.assert_not_called()
        finally:
            flight.retry = True
            prepared._prepared = ct.c_void_p()

    def test_cached_cleanup_error_preserves_identity_and_finishes_independent_cleanup(self):
        class CachedFailure(_core.CugeoRasterError):
            def add_note(self, note):
                if len(getattr(self, "__notes__", ())) > 8:
                    raise AssertionError("recursive cleanup notes")
                super().add_note(note)

        cached = CachedFailure("cached cleanup")
        cached.code = 6
        prepared = Resource(cached)
        allocations = [Resource(cached), Resource()]
        stream = Resource()
        resources = reader._ReadResources(prepared, allocations, stream)
        with self.assertRaises(BaseException) as caught:
            reader._wait_and_close_execution(Execution(), (resources,))
        self.assertIs(caught.exception, cached)
        self.assertEqual(caught.exception.code, 6)
        self.assertTrue(all(owner.attempted for owner in allocations))
        self.assertTrue(allocations[-1].closed)
        self.assertFalse(stream.attempted)
