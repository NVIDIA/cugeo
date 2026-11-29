# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU controls for provider admission and allocation-free materialization.

These boundary controls establish no CUDA completion or numerical qualification.
"""

import sys
import unittest
from contextlib import nullcontext
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import patch

import cupy as cp
import granule
import numpy as np
import run as pipeline
from geometry import _TileGeometry
from granule import GranuleSession
from prepared_tables import PreparedSen2CorTables, _Lease
from surface_resources import SurfaceResources, _Owner


class ProcessingError(Exception):
    pass


class CleanupError(Exception):
    pass


class ResourceContracts(unittest.TestCase):
    def test_surface_only_materialization_borrows_without_allocation(self):
        # README.md: no encoding or auxiliary allocations for surface-only demand.
        planes = {
            name: np.ones((2, 3)) for name in ("surface", "status", "validity", "toa")
        }

        def forbid_allocation(size):
            raise AssertionError(f"Unrequested allocation of {size} bytes")

        marker = ContextVar("caller_state", default=None)
        token = marker.set(object())
        previous_context, previous_profile = marker.get(), sys.getprofile()
        try:
            with cp.cuda.using_allocator(forbid_allocation):
                result = pipeline.materialize(
                    None,
                    planes,
                    output_demand=pipeline.OutputDemand(
                        ("bilinear",), ("surface",), False
                    ),
                    stream=None,
                    geometry=None,
                    operation=None,
                )
            self.assertEqual(set(result), {"surface", "status", "validity"})
            for name, array in result.items():
                self.assertIs(array, planes[name])
            self.assertIs(marker.get(), previous_context)
            self.assertIs(sys.getprofile(), previous_profile)
        finally:
            marker.reset(token)

    def test_rejected_session_precedes_physical_provider_access(self):
        class Rejected(ValueError):
            pass

        class Session:
            def validate(self, *args, **kwargs):
                raise Rejected

            @property
            def model(self):
                raise AssertionError("Physical provider accessed before admission")

        previous_profile = sys.getprofile()
        with self.assertRaises(Rejected):
            pipeline.stage_toa(
                {"hashes": {}},
                source=None,
                quality=None,
                stream=None,
                geometry=None,
                granule_session=Session(),
                prepared_grids=None,
                operation=None,
                grid_step=64,
            )
        self.assertIs(sys.getprofile(), previous_profile)

    def test_grid_failure_drains_before_provider_release(self):
        state = SimpleNamespace(pending=False, closed=False)

        class Stream:
            def synchronize(self):
                state.pending = False

        class Grid:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                if state.pending:
                    raise AssertionError("Grid released with submitted work pending")
                state.closed = True

        with self.assertRaises(ZeroDivisionError):
            with pipeline._Operation(Stream()) as operation:
                operation.enter_context(Grid())
                operation.keep(object())
                state.pending = True
                raise ZeroDivisionError
        self.assertTrue(state.closed)
        self.assertFalse(state.pending)

    def test_grid_double_failure_preserves_processing_error_and_cleanup_order(self):
        for drain_fails, close_fails in ((True, False), (False, True), (True, True)):
            with self.subTest(drain=drain_fails, close=close_fails):
                state = SimpleNamespace(
                    drained=False, closed=False, drain_fails=drain_fails,
                    close_fails=close_fails,
                )
                original = ProcessingError()
                original.__cause__ = cause = LookupError("processing cause")
                drain = CleanupError("drain")
                cleanup = CleanupError("close")

                class Stream:
                    def synchronize(
                        self, state=state, drain=drain
                    ):
                        state.drained = True
                        if state.drain_fails:
                            raise drain

                class Grid:
                    def __enter__(self):
                        return self

                    def __exit__(
                        self,
                        *_,
                        state=state,
                        cleanup=cleanup,
                        test=self,
                    ):
                        test.assertTrue(state.drained)
                        if state.close_fails:
                            raise cleanup
                        state.closed = True

                owner = pipeline._Operation(Stream())
                owner.enter_context(Grid())
                owner.keep(object())
                try:
                    with self.assertRaises(ProcessingError) as failure, owner:
                        raise original
                    self.assertIs(failure.exception, original)
                    self.assertIs(failure.exception.__cause__, cause)
                    self.assertIs(failure.exception.cleanup_error, drain if drain_fails else cleanup)
                    self.assertIs(failure.exception.cleanup_owner, owner)
                    self.assertFalse(state.closed)
                finally:
                    state.drain_fails = state.close_fails = False
                    owner.close()
                self.assertTrue(state.closed)

    def test_owner_exit_failure_preserves_original_and_retryable_owner(self):
        for owner_type in (
            _TileGeometry,
            GranuleSession,
            PreparedSen2CorTables,
            _Lease,
            _Owner,
            SurfaceResources,
        ):
            with self.subTest(owner=owner_type.__name__):
                original, cleanup = ProcessingError(), CleanupError()

                class Owner(owner_type):
                    def __init__(self):
                        self.live = True
                        self._closed = True
                        self._handle = self._entry = None

                    def __enter__(self):
                        return self

                    def close(self, cleanup=cleanup):
                        if self.live:
                            raise cleanup

                owner = Owner()
                with self.assertRaises(ProcessingError) as failure, owner:
                    raise original
                self.assertIs(failure.exception, original)
                self.assertIs(failure.exception.cleanup_error, cleanup)
                self.assertTrue(owner.live)
                owner.live = False
                owner.close()

    def test_geometry_constructor_preserves_error_when_cleanup_fails(self):
        original, cleanup = ProcessingError(), CleanupError()

        class Stream(nullcontext):
            def synchronize(self):
                raise cleanup

        class Geometry(_TileGeometry):
            def _initialize(self, *_):
                raise original

        with self.assertRaises(ProcessingError) as failure:
            Geometry(
                {"geometry": {"resource_sha256": {}}, "hashes": {}},
                stream=Stream(),
            )
        self.assertIs(failure.exception, original)
        self.assertIs(failure.exception.cleanup_error, cleanup)

    def test_granule_constructor_preserves_plan_error_when_model_close_fails(self):
        original, cleanup = ProcessingError(), CleanupError()

        class Model(nullcontext):
            product = SimpleNamespace(granules=[SimpleNamespace(detector="D08")])
            fail = True

            def __enter__(self):
                return self

            def plan(self, *_):
                raise original

            def close(self):
                if self.fail:
                    raise cleanup

        class Stream(nullcontext):
            def synchronize(self):
                pass

        configuration = {
            "calibration": {"band": "B04"},
            "paths": {name: "." for name in GranuleSession._physical_paths},
        }
        session = GranuleSession(
            (configuration,),
            stream=Stream(),
            session_library=None,
            inverse_library=None,
            helper_library=None,
            grid_step=64,
        )
        model = Model()
        with patch.object(granule.cp.cuda.driver, "ctxGetCurrent", return_value=42):
            try:
                with (
                    patch.object(granule, "product_from_paths", return_value=SimpleNamespace(root=".")),
                    patch.object(granule.PhysicalModel, "open", return_value=model),
                    self.assertRaises(ProcessingError) as failure,
                ):
                    session.__enter__()
                self.assertIs(failure.exception, original)
                self.assertIs(failure.exception.cleanup_error, cleanup)
                self.assertIs(session.model, model)
            finally:
                model.fail = False
                session.close()


if __name__ == "__main__":
    unittest.main()
