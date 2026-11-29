# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand host lifetime controls with injected submission/provider failures.

Weak references model submitted borrows without extending their lifetime.
These controls establish no CUDA or numerical qualification.
"""

import gc
import hashlib
from pathlib import Path
import tempfile
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import run as pipeline
import granule
import multiband
import operation
import file_runner
from prepared_tables import _counters


class ProcessingError(Exception):
    pass


class DrainError(Exception):
    pass


class Stream:
    ptr = 123

    def __init__(self):
        self.pending = []
        self.fail = False

    def submit(self, *arrays):
        for array in arrays:
            while isinstance(array.base, np.ndarray):
                array = array.base
            self.pending.append(weakref.ref(array))

    def synchronize(self):
        gc.collect()
        if any(ref() is None for ref in self.pending):
            self.pending.clear()
            raise AssertionError("Submitted storage released before completion")
        if self.fail:
            raise DrainError
        self.pending.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class Resource:
    def __init__(self, stream):
        self.stream = stream
        self.closed = False
        self.fail = False

    def __enter__(self):
        return self

    def close(self):
        if self.stream.pending:
            raise AssertionError("Resource released before completion")
        if self.fail:
            raise DrainError
        self.closed = True

    def __exit__(self, *args):
        self.close()


class OperationContracts(unittest.TestCase):
    def test_file_decode_failure_retains_buffers_and_reader_until_drain_retry(self):
        stream = Stream()
        reader = Resource(stream)

        def read(*args, out, **kwargs):
            stream.submit(out)
            stream.fail = True
            raise ProcessingError

        reader.read = read
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            path.write_bytes(b"immutable decoder input")
            configuration = {
                "source_shape": (2, 3),
                "paths": dict.fromkeys(("source", "quality"), str(path)),
                "hashes": dict.fromkeys(("source", "quality"), hashlib.sha256(path.read_bytes()).hexdigest()),
            }
            error = None
            with (
                patch.object(operation.cp, "empty", np.empty),
                patch.object(file_runner, "raster_open", return_value=reader),
            ):
                try:
                    with self.assertRaises(ProcessingError) as caught:
                        with file_runner.read_band(configuration, stream=stream):
                            self.fail("Failed decode returned a source")
                    error = caught.exception
                    self.assertIsInstance(error.cleanup_error, DrainError)
                    self.assertTrue(all(ref() is not None for ref in stream.pending))
                    self.assertFalse(reader.closed)
                finally:
                    stream.fail = False
                    if error is not None:
                        error.cleanup_owner.close()
                self.assertTrue(reader.closed)
                self.assertFalse(stream.pending)

    def test_close_drains_before_retiring_storage(self):
        stream = Stream()
        owner = operation._Operation(stream)
        scratch = owner.keep(np.ones(6))
        ref = weakref.ref(scratch)
        stream.submit(scratch)
        del scratch
        owner.close()
        self.assertFalse(stream.pending)
        self.assertIsNone(ref())

    def test_partial_submission_retains_helper_locals_through_failed_drain_and_retry(
        self,
    ):
        stream = Stream()
        owner = operation._Operation(stream)
        resource = owner.enter_context(Resource(stream))
        refs = []

        def helper():
            scratch = owner.keep(np.ones((2, 3)))
            refs.append(weakref.ref(scratch))
            stream.submit(scratch)
            raise ProcessingError

        stream.fail = True
        try:
            with self.assertRaises(ProcessingError) as caught:
                with owner:
                    helper()
            error = caught.exception
            self.assertIsInstance(error.cleanup_error, DrainError)
            self.assertIs(error.cleanup_owner, owner)
            self.assertTrue(all(ref() is not None for ref in refs))
            self.assertFalse(resource.closed)
            with self.assertRaises(DrainError):
                owner.close()
            self.assertTrue(all(ref() is not None for ref in refs))
        finally:
            stream.fail = False
            owner.close()
        gc.collect()
        self.assertTrue(resource.closed)
        self.assertTrue(all(ref() is None for ref in refs))

    def test_resource_close_failure_is_retryable_after_completed_work(self):
        stream = Stream()
        owner = operation._Operation(stream)
        resource = owner.enter_context(Resource(stream))
        resource.fail = True
        scratch = owner.keep(np.ones(6))
        ref = weakref.ref(scratch)
        del scratch
        try:
            with self.assertRaises(DrainError):
                owner.close()
            self.assertIsNotNone(ref())
            self.assertFalse(resource.closed)
        finally:
            resource.fail = False
            owner.close()
        self.assertIsNone(ref())
        self.assertTrue(resource.closed)

    def test_completed_output_transfers_without_another_wait(self):
        stream = Stream()
        with operation._Operation(stream) as owner:
            result = owner.keep(np.arange(6))
            scratch = owner.keep(np.ones(6))
            ref = weakref.ref(scratch)
            stream.submit(result, scratch)
            stream.synchronize()
            owner.completed()
            del scratch
            stream.fail = True
        self.assertIsNone(ref())
        np.testing.assert_array_equal(result, np.arange(6))

    def test_final_mask_failure_retains_helper_temporary_until_retry(self):
        stream = Stream()
        owner = operation._Operation(stream)
        refs = []

        class Arrays:
            def __getattr__(self, name):
                return getattr(np, name)

            def copyto(self, surface, value, *, where):
                refs.append(weakref.ref(where))
                stream.submit(surface, where)
                stream.fail = True
                raise ProcessingError

        with patch.object(pipeline, "cp", Arrays()):
            try:
                with self.assertRaises(ProcessingError) as caught:
                    with owner:
                        pipeline._finalize_correction(
                            {
                                "status": np.zeros((2, 3), np.uint8),
                                "validity": np.array([63], np.uint8),
                            },
                            np.ones((2, 3)),
                            stream,
                            owner,
                        )
                self.assertIsInstance(caught.exception.cleanup_error, DrainError)
                self.assertTrue(all(ref() is not None for ref in refs))
            finally:
                stream.fail = False
                owner.close()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_failed_finalization_calls_abort_with_dependencies_still_live(self):
        stream = Stream()
        owner = operation._Operation(stream)
        scratch = owner.keep(np.ones(6))
        ref = weakref.ref(scratch)
        del scratch
        stream.fail = True

        class Aborted(Exception):
            pass

        def abort():
            self.assertIsNotNone(ref())
            raise Aborted

        try:
            with self.assertRaises(Aborted):
                owner.__del__(abort)
        finally:
            stream.fail = False
            owner.close()
        self.assertIsNone(ref())

    def test_helper_producer_failures_keep_allocated_outputs_and_scratch(self):
        configuration = {
            "destination": {"height": 2, "width": 3, "transform": (0, 20)},
            "calibration": {"band": "B04", "solar_irradiance": 1000},
        }
        # Each consumer may submit a prefix before reporting a native failure.
        for boundary in ("sample", "normalize", "terrain", "correct", "encode"):
            with self.subTest(boundary=boundary):
                stream = Stream()
                refs = []
                geometry = SimpleNamespace(
                    coordinates=lambda band: {"solar_zenith_deg": np.zeros((2, 3))},
                    terrain=lambda band: (np.ones((2, 3)), np.ones((2, 3))),
                )

                def consume(name, out, workspace=None):
                    arrays = (*out,) if isinstance(out, tuple) else (out,)
                    if workspace is not None:
                        arrays += (workspace,)
                    stream.submit(*arrays)
                    refs.extend(weakref.ref(a) for a in arrays)
                    if boundary == name:
                        stream.fail = True
                        raise ProcessingError
                    stream.synchronize()
                    for array in arrays:
                        array.fill(1)
                    return out

                terms = SimpleNamespace(
                    coefficients=lambda *args, out, **kw: consume("normalize", out)
                )

                class Lut(Resource):
                    provenance = "host input"

                    def sample(self, *, out, **kwargs):
                        consume("sample", out)
                        return terms

                def borrow(*args, **kwargs):
                    return Lut(stream)

                correction = (
                    "flat" if boundary in ("normalize", "encode") else "terrain"
                )
                planes = {
                    "nearest": {
                        "toa": np.ones((2, 3)),
                        "status": np.zeros((2, 3), np.uint8),
                        "validity": np.array([63], np.uint8),
                    }
                }
                with (
                    patch.object(operation.cp, "empty", np.empty),
                    patch.object(pipeline, "cp", np),
                    patch.object(
                        pipeline, "correction_workspace_bytes", return_value=32
                    ),
                    patch.object(
                        pipeline,
                        "correct_surface",
                        new=lambda *a, out, workspace, **kw: consume(
                            "correct", out, workspace
                        ),
                    ),
                    patch.object(
                        pipeline,
                        "terrain_coefficients",
                        new=lambda *a, out, workspace, **kw: consume(
                            "terrain", out, workspace
                        ),
                    ),
                    patch.object(
                        pipeline,
                        "toa_to_surface",
                        new=lambda *a, out, **kw: consume("surface", out),
                    ),
                    patch.object(
                        pipeline,
                        "encode_l2a",
                        new=lambda *a, out, **kw: consume("encode", out),
                    ),
                ):
                    owner = operation._Operation(stream)
                    try:
                        with self.assertRaises(ProcessingError) as caught:
                            with owner:
                                kwargs = dict(
                                    visibility=np.ones((1, 1)),
                                    correction=correction,
                                    stream=stream,
                                    geometry=geometry,
                                    observed={},
                                    lut_resources=SimpleNamespace(borrow=borrow),
                                    operation=owner,
                                )
                                if boundary == "terrain":
                                    pipeline.coefficient_maps(
                                        configuration,
                                        planes["nearest"]["toa"],
                                        **kwargs,
                                    )
                                else:
                                    pipeline.correct_planes(
                                        configuration,
                                        planes,
                                        output_demand=pipeline.DEFAULT_OUTPUT_DEMAND,
                                        **kwargs,
                                    )
                        self.assertIsInstance(
                            caught.exception.cleanup_error, DrainError
                        )
                        self.assertTrue(all(ref() is not None for ref in refs))
                    finally:
                        stream.fail = False
                        owner.close()
                self.assertTrue(refs, "No producer output was submitted")
                self.assertFalse(stream.pending)
                gc.collect()
                self.assertTrue(all(ref() is None for ref in refs))


class SessionContracts(unittest.TestCase):
    def session(self, stream):
        return granule.GranuleSession(
            (
                {
                    "calibration": {"band": "B04"},
                    "paths": dict.fromkeys(
                        granule.GranuleSession._physical_paths, "/host-input"
                    ),
                },
            ),
            stream=stream,
            session_library=None,
            inverse_library=None,
            helper_library=None,
            grid_step=64,
        )

    def test_setup_failure_retains_primary_and_owners_until_retry(self):
        stream = Stream()
        session = self.session(stream)
        model = Resource(stream)
        product = SimpleNamespace(
            root="/host-input", granules=[SimpleNamespace(detector="D01")]
        )
        model.product = product

        def plan(parameters):
            stream.fail = True
            raise ProcessingError

        model.plan = plan
        with (
            patch.object(granule.cp.cuda.driver, "ctxGetCurrent", return_value=42),
            patch.object(granule, "product_from_paths", new=lambda *args: product),
            patch.object(
                granule.PhysicalModel, "open", new=lambda *args, **kwargs: model
            ),
        ):
            try:
                with self.assertRaises(ProcessingError) as caught:
                    session.__enter__()
                self.assertIs(caught.exception.cleanup_owner, session)
                self.assertIsInstance(caught.exception.cleanup_error, DrainError)
                self.assertFalse(model.closed)
                self.assertIs(session.model, model)
            finally:
                stream.fail = False
                session.close()
            self.assertTrue(model.closed)
            self.assertIsNone(session.model)

    def test_warp_setup_failure_rolls_back_physical_preparation(self):
        stream = Stream()
        session = self.session(stream)
        model = Resource(stream)
        product = SimpleNamespace(
            root="/host-input", granules=[SimpleNamespace(detector="D01")]
        )
        model.product = product
        model.plan = lambda parameters: None

        def open_warp(**kwargs):
            raise ProcessingError

        with (
            patch.object(granule.cp.cuda.driver, "ctxGetCurrent", return_value=42),
            patch.object(granule, "product_from_paths", new=lambda *args: product),
            patch.object(
                granule.PhysicalModel, "open", new=lambda *args, **kwargs: model
            ),
            patch.object(granule, "WarpSession", open_warp),
        ):
            with self.assertRaises(ProcessingError):
                session.__enter__()
        self.assertTrue(model.closed)
        self.assertIsNone(session.model)


class CallerContracts(unittest.TestCase):
    """Exercise real orchestration with host providers at its native boundaries."""

    def runtime(self, failure=None, *, failed_drain=False, observe=None):
        stream = Stream()
        resources = []
        calibrated = []

        def consume(name, *inputs, out, workspace=None, **kwargs):
            arrays = out if isinstance(out, tuple) else (out,)
            if workspace is not None:
                arrays += (workspace,)
            stream.submit(*arrays)
            if name == "calibrate":
                calibrated.append(weakref.ref(out))
            for value in inputs:
                for array in value if isinstance(value, tuple) else (value,):
                    if isinstance(array, np.ndarray):
                        stream.submit(array)
            if observe is not None:
                observe(name, out, workspace)
            if failure == name:
                stream.fail = failed_drain
                raise ProcessingError
            stream.synchronize()
            for array in arrays:
                array.fill(1)
            return out

        class Owned(Resource):
            def __init__(self, *args, **kwargs):
                super().__init__(stream)
                resources.append(self)

        class Warp(Owned):
            def prepare_grid(self, registered):
                return Owned()

            def warp_geolocation(self, source, prepared, *, resampling, **kwargs):
                if self.closed or prepared.closed:
                    raise AssertionError("Prepared warp released before last use")
                stage = (
                    "toa-warp"
                    if any(ref() is source for ref in calibrated)
                    else "surface-warp"
                )
                stream.submit(source)
                if failure == stage:
                    stream.fail = failed_drain
                    raise ProcessingError
                stream.synchronize()
                return SimpleNamespace(
                    planes={
                        mode: SimpleNamespace(
                            pixels=np.ones((2, 3), np.float32),
                            status=np.zeros((2, 3), np.uint8),
                            validity=np.array([63], np.uint8),
                        )
                        for mode in resampling
                    },
                    receipt={},
                )

        class Model:
            def sun_vectors(self, *args):
                return np.ones((2, 3))

            def compute(self, *args):
                return SimpleNamespace(
                    first_row=0,
                    line_offset=0,
                    step=1,
                    granules=[SimpleNamespace(granule_id="host")],
                    shape=(2, 2),
                    values=np.ones((3, 2, 2)),
                    registered_grid=lambda *a, **kw: SimpleNamespace(
                        offset=(0, 0), step=(1, 1), convention="pixel_center"
                    ),
                )

            def report(self):
                return {"uncertified_nodes": 0}

            def resource_paths(self):
                return ()

        class Session(Owned):
            solar_sampling = "row"

            def __init__(self, *args, **kwargs):
                super().__init__()
                self.model, self.warp = Model(), Warp()
                self.detector = "1"
                self.granule = SimpleNamespace(size=lambda resolution: (2, 3))
                self.receipt = {}

            def validate(self, *args, **kwargs):
                if self.closed or self.model is None:
                    raise AssertionError("Closed physical session reused")

            def solar_vectors(self, band):
                return self.model.sun_vectors(band, self.detector)

            def close_physical(self):
                stream.synchronize()
                self.model = None

            def close(self):
                stream.synchronize()
                self.warp.close()
                super().close()

        class Geometry(Owned):
            receipt = {}

            def coordinates(self, band):
                return {"solar_zenith_deg": np.ones((2, 3))}

            def terrain(self, band):
                return np.ones((2, 3)), np.ones((2, 3))

            def source_illumination(self, *args):
                return np.ones((2, 3))

            def source_coefficients(self, registered, common):
                return tuple(np.ones((2, 3)) for _ in range(3))

        class Tables(Owned):
            def receipt(self):
                return dict.fromkeys(_counters(), 0)

            def retrieve_visibility(self, *args, out, support, workspace, **kwargs):
                consume("ddv", out=(out, support), workspace=workspace)
                return SimpleNamespace(field=out, support=support, provenance={})

        class Provider:
            def __init__(self, tables):
                self.tables = tables

            def validate_stream(self, stream):
                pass

            def register(self, configs):
                pass

            def verify(self, config):
                pass

            def receipt(self, before):
                return {"work": {"upload_bytes": 0}}

            def borrow(self, config, *, observed, **kwargs):
                provider = self

                class Borrow(Owned):
                    def __enter__(self):
                        observed["lut_uses"].append({"provenance": "host"})
                        return SimpleNamespace(
                            sample=provider.sample, provenance="host"
                        )

                return Borrow()

            def sample(self, *, out, **kwargs):
                consume("sample", out=out)
                return SimpleNamespace(
                    coefficients=lambda *a, out, **kw: consume("coefficients", out=out),
                    band="B04",
                    provenance="host",
                )

        host_cp = SimpleNamespace(
            empty=np.empty,
            full=np.full,
            asarray=np.asarray,
            uint8=np.uint8,
            uint16=np.uint16,
            float32=np.float32,
            cuda=SimpleNamespace(driver=SimpleNamespace(ctxGetCurrent=lambda: 42)),
        )
        for module in (pipeline, multiband):
            for name, value in (
                ("cp", host_cp),
                ("GranuleSession", Session),
                ("NativeGeometry", Geometry),
                ("PreparedSen2CorTables", Tables),
                ("LutResources", Provider),
            ):
                self.enterContext(patch.object(module, name, value))
        self.enterContext(patch.object(operation.cp, "empty", np.empty))
        self.enterContext(patch.object(pipeline, "validate_band_inputs"))
        self.enterContext(patch.object(multiband, "validate_band_inputs"))
        self.enterContext(
            patch.object(
                pipeline, "source_illumination_workspace_bytes", return_value=16
            )
        )
        self.enterContext(
            patch.object(
                pipeline,
                "source_illumination",
                new=lambda *a, **kw: consume("illumination", *a, **kw),
            )
        )
        self.enterContext(
            patch.object(
                pipeline,
                "quality_validity",
                new=lambda *a, **kw: consume("quality", **kw),
            )
        )
        self.enterContext(
            patch.object(
                pipeline,
                "l1b_to_reflectance",
                new=lambda *a, **kw: consume("calibrate", **kw),
            )
        )
        self.enterContext(
            patch.object(
                pipeline,
                "toa_to_surface",
                new=lambda *a, **kw: consume("surface", **kw),
            )
        )
        self.enterContext(
            patch.object(
                pipeline,
                "terrain_coefficients",
                new=lambda *a, **kw: SimpleNamespace(
                    path_reflectance=kw["out"][0],
                    transmission=kw["out"][1],
                    spherical_albedo=kw["out"][2],
                    band="B04",
                    provenance="host",
                ),
            )
        )
        self.enterContext(
            patch.object(pipeline, "correction_workspace_bytes", return_value=32)
        )
        self.enterContext(
            patch.object(multiband, "visibility_workspace_bytes", return_value=32)
        )
        self.enterContext(
            patch.object(
                pipeline,
                "encode_l2a",
                new=lambda *a, **kw: consume("encode", **kw),
            )
        )
        self.enterContext(
            patch.object(
                pipeline,
                "_finalize_correction",
                new=lambda plane, surface, *a: {**plane, "surface": surface},
            )
        )
        self.enterContext(
            patch.object(
                pipeline,
                "correct_surface",
                new=lambda *a, **kw: consume("correct", **kw),
            )
        )
        configs = tuple(
            {
                "calibration": {
                    "band": band,
                    "solar_irradiance": 1000,
                    "physical_gain": 1,
                    "l1b_offset": 0,
                    "nodata": 0,
                    "saturated": 65535,
                    "provenance": "host",
                },
                "hashes": {},
                "source_shape": (2, 3),
                "spacecraft": "S2B",
                "l1c": {},
                "geometry": {"source_solar": "l1b", "resource_sha256": {}},
                "visibility_km": 40,
                "resolution": 20,
                "paths": {
                    "source": "host",
                    "quality": "host",
                    "granule": "host",
                    "dem": "host",
                    "lut": "host",
                },
                "destination": {
                    "height": 2,
                    "width": 3,
                    "transform": (0, 20, 0, 0, 0, -20),
                    "crs": "EPSG:32619",
                },
            }
            for band in ("B04", "B8A", "B12")
        )
        return stream, resources, configs

    def invoke(self, configs, stream, ordering, multiband_call, output_demand=None):
        options = dict(
            stream=stream,
            session_library=None,
            inverse_library=None,
            helper_library=None,
            grid_step=64,
            correction="terrain",
            ordering=ordering,
            output_demand=output_demand
            or pipeline.OutputDemand(("nearest",), ("surface", "encoded"), False),
        )
        if multiband_call:
            decoded = {
                c["calibration"]["band"]: (
                    np.ones((2, 3), np.uint16), np.zeros((9, 2, 3), np.uint8)
                )
                for c in configs
            }
            return multiband.run_multiband(configs, decoded_bands=decoded, **options)
        return pipeline.run(
            configs[0], source=np.ones((2, 3), np.uint16),
            quality=np.zeros((9, 2, 3), np.uint8), **options
        )

    def test_callers_drain_failed_producers_before_releasing_dependencies(self):
        for multiband_call in (False, True):
            for ordering in ("ortho-first", "source-first"):
                for boundary in (
                    "quality",
                    "illumination",
                    "calibrate",
                    "sample",
                    "encode",
                    "ddv",
                    "toa-warp",
                    *(
                        ("surface", "surface-warp")
                        if ordering == "source-first"
                        else ("correct",)
                    ),
                ):
                    if boundary == "ddv" and not multiband_call:
                        continue
                    with self.subTest(
                        multiband=multiband_call, ordering=ordering, boundary=boundary
                    ):
                        stream, resources, configs = self.runtime(boundary)
                        with self.assertRaises(ProcessingError):
                            self.invoke(configs, stream, ordering, multiband_call)
                        self.assertFalse(stream.pending)
                        self.assertTrue(all(resource.closed for resource in resources))

    def test_callers_keep_dependencies_when_drain_fails_and_retry_closes(self):
        for multiband_call in (False, True):
            for ordering in ("ortho-first", "source-first"):
                for boundary in (
                    "illumination",
                    "sample",
                    "encode",
                    "ddv",
                    "toa-warp",
                    *(
                        ("surface", "surface-warp")
                        if ordering == "source-first"
                        else ("correct",)
                    ),
                ):
                    if boundary == "ddv" and not multiband_call:
                        continue
                    with self.subTest(
                        multiband=multiband_call, ordering=ordering, boundary=boundary
                    ):
                        stream, resources, configs = self.runtime(
                            boundary, failed_drain=True
                        )
                        error = None
                        try:
                            with self.assertRaises(ProcessingError) as caught:
                                self.invoke(configs, stream, ordering, multiband_call)
                            error = caught.exception
                            self.assertIsInstance(error.cleanup_error, DrainError)
                            self.assertTrue(stream.pending)
                            self.assertTrue(
                                all(ref() is not None for ref in stream.pending)
                            )
                            self.assertTrue(
                                any(not resource.closed for resource in resources)
                            )
                        finally:
                            stream.fail = False
                            if error is not None:
                                error.cleanup_owner.close()
                        self.assertFalse(stream.pending)
                        self.assertTrue(all(resource.closed for resource in resources))

    def test_caller_outputs_survive_all_internal_owners(self):
        for multiband_call in (False, True):
            for ordering in ("ortho-first", "source-first"):
                with self.subTest(multiband=multiband_call, ordering=ordering):
                    stream, resources, configs = self.runtime()
                    products, grids, _ = self.invoke(
                        configs, stream, ordering, multiband_call
                    )
                    self.assertTrue(all(resource.closed for resource in resources))
                    if not multiband_call:
                        products = {"B04": products}
                    for modes in products.values():
                        np.testing.assert_array_equal(
                            modes["nearest"]["surface"], np.ones((2, 3))
                        )
                        np.testing.assert_array_equal(
                            modes["nearest"]["encoded"], np.ones((2, 3), np.uint16)
                        )

    def correction_retirement(self, *, encoded, fail_later):
        groups = []
        retired = False

        def observe(name, out, workspace):
            nonlocal retired
            if name == "sample":
                for group in groups[:-1]:
                    self.assertTrue(all(ref() is None for ref in group))
                    retired = True
                previous = bool(groups)
                groups.append([weakref.ref(array) for array in out])
                if previous and fail_later:
                    stream.fail = True
                    raise ProcessingError
            elif name == "correct":
                groups[-1].append(weakref.ref(workspace))

        stream, resources, configs = self.runtime(observe=observe)

        class Arrays:
            cuda = pipeline.cp.cuda

            def __getattr__(self, name):
                return getattr(np, name)

            def copyto(self, surface, value, *, where):
                np.copyto(surface, value, where=where)
                stream.submit(where)
                groups[-1].append(weakref.ref(where))

        self.enterContext(patch.object(pipeline, "cp", Arrays()))
        demand = pipeline.OutputDemand(
            ("nearest", "bilinear"),
            ("surface", "encoded") if encoded else ("surface",),
            False,
        )
        return stream, resources, configs, demand, groups, lambda: retired

    def test_correction_scratch_retires_at_subsequent_completion(self):
        finalize = pipeline._finalize_correction
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                stream, resources, configs, demand, groups, retired = (
                    self.correction_retirement(encoded=encoded, fail_later=False)
                )
                self.enterContext(
                    patch.object(pipeline, "_finalize_correction", finalize)
                )
                products, grids, receipt = self.invoke(
                    configs, stream, "ortho-first", True, demand
                )
                self.assertTrue(
                    retired(), "No completed scratch was checked before granule close"
                )
                self.assertTrue(all(ref() is None for group in groups for ref in group))
                self.assertFalse(stream.pending)
                self.assertTrue(all(resource.closed for resource in resources))
                for modes in products.values():
                    for result in modes.values():
                        np.testing.assert_array_equal(
                            result["surface"], np.ones((2, 3))
                        )
                        np.testing.assert_array_equal(
                            result["status"], np.zeros((2, 3), np.uint8)
                        )
                        np.testing.assert_array_equal(
                            result["validity"], np.array([63], np.uint8)
                        )
                        if encoded:
                            np.testing.assert_array_equal(
                                result["encoded"], np.ones((2, 3), np.uint16)
                            )

    def test_pending_correction_scopes_survive_failed_drain_until_retry(self):
        finalize = pipeline._finalize_correction
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                stream, resources, configs, demand, groups, retired = (
                    self.correction_retirement(encoded=encoded, fail_later=True)
                )
                self.enterContext(
                    patch.object(pipeline, "_finalize_correction", finalize)
                )
                error = None
                try:
                    with self.assertRaises(ProcessingError) as caught:
                        self.invoke(configs, stream, "ortho-first", True, demand)
                    error = caught.exception
                    self.assertIsInstance(error.cleanup_error, DrainError)
                    self.assertTrue(stream.pending)
                    self.assertTrue(
                        all(ref() is not None for group in groups for ref in group)
                    )
                finally:
                    stream.fail = False
                    if error is not None:
                        error.cleanup_owner.close()
                self.assertFalse(stream.pending)
                self.assertTrue(all(ref() is None for group in groups for ref in group))
                self.assertTrue(all(resource.closed for resource in resources))


if __name__ == "__main__":
    unittest.main()
