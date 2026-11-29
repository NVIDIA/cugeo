# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TIFF ordinary-read provider failures obey shared cleanup dependencies."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest import mock

from cugeo.raster.io import DType, _reader_cuda as reader
from cugeo.raster.enums import Resampling
from python_tests.test_read_cuda_cleanup import Execution, Resource, failure


class TiffReadCleanupTests(unittest.TestCase):
    def _route(self, stage, primary, cleanup):
        execution = Execution(failure=cleanup if stage == "wait" else None,
                              wait_failure=primary if stage == "wait" else None)
        execution.closed = True
        prepared = Resource(cleanup if stage != "wait" and stage != "success" else None, live=execution)
        allocations = []
        prepared._receipt = SimpleNamespace(scratch=SimpleNamespace(
            height=2, width=2, bands=3, extent_bytes=24))
        prepared.record_cost = lambda: SimpleNamespace(prepared_identity=0, prepared_bytes=0,
            sampling_plan_identity=0, sampling_plan_bytes=0, execution_bytes=0)

        def enqueue(*_args):
            if stage == "enqueue":
                raise primary
            execution.closed = False
            return execution
        prepared.enqueue = enqueue

        class Plan(Resource):
            def __init__(self, shape, *_args, **_kwargs):
                super().__init__()
                self.status = shape[-1] == 1

            def allocate_bip(self, **_kwargs):
                if stage == "allocate" and self.status:
                    raise primary
                owner = Resource(cleanup if stage in ("allocate", "enqueue") else None, live=execution)
                allocations.append(owner)
                return owner

        patches = ExitStack()
        for target, kwargs in (
            ("cugeo.raster.io.jpeg2000._current_cuda_context", dict(return_value=9)),
            ("cugeo.raster._core._cuda_stream", dict(side_effect=lambda value, *args: (0, value))),
            ("cugeo.raster._read_geometry.request", dict(return_value=object())),
            ("cugeo.raster._layout_cuda.CudaLayoutCopy", dict(new=Plan)),
            ("cugeo.raster.io._tiff_sampling._TiffWindowPrepared", dict(return_value=prepared)),
        ):
            patches.enter_context(mock.patch(target, **kwargs))
        return patches, execution, prepared, allocations

    def _read(self):
        out = SimpleNamespace(__cuda_array_interface__={"version": 3, "shape": (3, 2, 2),
            "typestr": "<u2", "data": (4096, False), "strides": (2, 12, 6), "stream": 1})
        geometry = SimpleNamespace(requested=(0, 0, 2, 2), boundless=False, has_fill_value=False)
        return reader._tiff_sampling_read(object(), SimpleNamespace(dtype=DType.UINT16), out, {}, geometry,
                                         (2, 2), Resampling.bilinear, 0)

    def test_wait_and_close_failure_retain_dependencies_for_retry(self):
        primary, cleanup = failure("execution wait"), failure("execution close")
        patches, execution, prepared, allocations = self._route("wait", primary, cleanup)
        with patches:
            returned, resources, _ = self._read()
            self.assertIs(returned, execution)
            with self.assertRaises(BaseException) as caught:
                reader._wait_and_close_execution(execution, resources)
        self.assertIs(caught.exception, primary)
        self.assertEqual(caught.exception.code, 6)
        self.assertTrue(any(str(cleanup) in note for note in primary.__notes__))
        self.assertFalse(prepared.attempted)
        self.assertTrue(allocations)
        self.assertFalse(any(owner.attempted for owner in allocations))
        execution.wait_failure = execution.failure = None
        self.assertEqual(reader._wait_and_close_execution(execution, resources),
                         {"device_completion": "complete"})
        self.assertTrue(prepared.closed)
        self.assertTrue(all(owner.closed for owner in allocations))

    def test_setup_and_enqueue_failures_attempt_independent_cleanup(self):
        for stage in ("allocate", "enqueue"):
            with self.subTest(stage=stage):
                primary, cleanup = failure(stage), failure("cleanup")
                patches, execution, prepared, allocations = self._route(stage, primary, cleanup)
                with patches:
                    with self.assertRaises(BaseException) as caught:
                        self._read()
                self.assertIs(caught.exception, primary)
                self.assertEqual(caught.exception.code, 6)
                self.assertTrue(prepared.attempted)
                self.assertTrue(allocations and all(owner.attempted for owner in allocations))
                self.assertTrue(execution.closed)

    def test_success_explains_and_closes_after_quiescence(self):
        patches, execution, prepared, allocations = self._route("success", None, None)
        with patches:
            returned, resources, _ = self._read()
        self.assertIs(returned, execution)
        self.assertFalse(prepared.closed)
        self.assertEqual(reader._wait_and_close_execution(execution, resources),
                         {"device_completion": "complete"})
        self.assertTrue(execution.closed and prepared.closed)
        self.assertTrue(all(owner.closed for owner in allocations))
