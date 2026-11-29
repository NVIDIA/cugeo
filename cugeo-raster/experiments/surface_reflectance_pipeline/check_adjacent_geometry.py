# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native composition, consumer and lifetime checks on analytic inputs.

Optional official inputs exercise and fingerprint supplied resources and results;
that witness establishes no independent corrected-image or detector-grid truth.
"""

import argparse
import copy
import gc
import hashlib
import os
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@contextmanager
def observed_owners(stream):
    """Retain actual native objects so GC cannot conceal a missing explicit close."""
    import cugeo.raster.extensions.sentinel2._surface_geometry as native

    owners = []
    with ExitStack() as scope:
        for cls in (native.SurfaceGeometryPlan, native.SurfaceGeometryPrepared,
                    native.SurfaceFieldSampler):
            original = cls.__init__

            def acquire(owner, *args, _original=original, **kwargs):
                owners.append(owner)
                _original(owner, *args, **kwargs)

            scope.enter_context(patch.object(cls, "__init__", acquire))
        try:
            yield owners
        finally:
            # Drain before cleaning up resources retained by a failing mutation.
            stream.synchronize()
            for owner in reversed(owners):
                owner.close()


def compare(actual, expected, tolerance):
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=True)


@contextmanager
def held_composition_stream(stream):
    """Gate real queued work until compose returns; watchdog breaks deadlocks.

    This checks causal ordering, not throughput. The callback invokes no CUDA.
    A synchronous submission needs the watchdog's release and fails the check.
    """
    entered, submitted, release, completed = (threading.Event() for _ in range(4))
    state = {}

    def gate(_):
        entered.set()
        state["callback_released"] = release.wait(30)
        completed.set()

    def watchdog():
        state["submitted_before_release"] = submitted.wait(10)
        release.set()

    controller = threading.Thread(target=watchdog)
    controller.start()
    try:
        stream.launch_host_func(gate, None)
        if not entered.wait(10):
            raise AssertionError("CUDA prerequisite gate did not enter")
        yield submitted, completed
    finally:
        release.set()
        controller.join()
        stream.synchronize()
    if not state.get("submitted_before_release"):
        raise AssertionError("Composition waited for pending CUDA work before returning submissions")
    if not state.get("callback_released") or not completed.is_set():
        raise AssertionError("CUDA gate failed to complete")


class AdjacentGeometryChecks(unittest.TestCase):
    evidence = {}

    def setUp(self):
        from adjacent_geometry_fixtures import fixture

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.configuration, self.models = fixture(self.temp.name)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.evidence.setdefault("fixtures", []).append(
            self.configuration["geometry"]["resource_sha256"]
        )

    def assert_closed(self, owners):
        # The native wrappers expose closure by clearing their opaque handle.
        self.assertTrue(owners, "No actual native owner was acquired")
        self.assertFalse([type(o).__name__ for o in owners if getattr(o, "_handle", None)])

    def test_composition_enqueues_retain_inputs_until_scope_drain(self):
        from cugeo.raster.extensions.sentinel2._surface_geometry import _SurfaceGeometryComposition
        from cugeo.raster.extensions.sentinel2.surface_reflectance import compose_surface_geometry

        class ProviderFailure(Exception):
            pass

        shape = (3, 9)
        for count, reuse in ((7, False), (2, True), (1, False)):
            for fail in (False, True):
                with self.subTest(fields=count, reuse=reuse, fail=fail), self.stream:
                    host = np.array([[np.full(shape, 10*p+k, np.float32)
                                      for k in range(count)] for p in range(3)])
                    selected = np.tile(np.array([0, 1, 2, -1, 0, 1, 2, -1, 0], np.int32), (3, 1))
                    if not reuse:
                        host[0, 0, :, 1:7] = np.nan
                        host[1, min(1, count-1), :, 4:7] = np.nan
                        host[:, 0, :, 8] = np.nan
                        selected.fill(-1)
                    expected = np.full((count, *shape), np.nan, np.float32)
                    for at in np.ndindex(shape):
                        if reuse:
                            winner = selected[at]
                            if winner >= 0:
                                expected[(slice(None), *at)] = host[(winner, slice(None), *at)]
                        else:
                            for index, values in enumerate(host):
                                row = values[(slice(None), *at)]
                                if all(np.isfinite(v) for v in row):
                                    expected[(slice(None), *at)] = row
                                    selected[at] = index
                                    break
                    sources = [tuple(cp.asarray(v) for v in values) for values in host]
                    output = tuple(cp.empty(shape, cp.float32) for _ in range(count))
                    selection = cp.asarray(selected) if count != 1 else None
                    # Warm context/validation and allocations before gating work.
                    compose_surface_geometry(sources[0], out=output, selection=selection,
                                             product_index=0, reuse=reuse, stream=self.stream)
                    scope = _SurfaceGeometryComposition(self.stream)
                    references = [weakref.ref(v) for values in sources for v in values]
                    primary = ProviderFailure()
                    with held_composition_stream(self.stream) as (submitted, completed):
                        caught = None
                        try:
                            with scope:
                                for index, candidate in enumerate(sources):
                                    scope.compose(candidate, out=output, selection=selection,
                                                  product_index=index, reuse=reuse)
                                del candidate
                                sources.clear()
                                gc.collect()
                                self.assertTrue(all(ref() is not None for ref in references),
                                                "Queued composition lost a borrowed input")
                                self.assertFalse(completed.is_set(), "Prerequisite was not pending")
                                submitted.set()
                                if fail:
                                    raise primary
                        except ProviderFailure as error:
                            caught = error
                        self.assertIs(caught, primary if fail else None)
                        self.assertTrue(completed.is_set(), "Scope returned before its stream drain")
                        scope.close()
                    gc.collect()
                    self.assertTrue(all(ref() is None for ref in references),
                                    "Completed composition retained input providers")
                    for actual, wanted in zip(output, expected, strict=True):
                        np.testing.assert_array_equal(actual.get(), wanted)
                    if count != 1:
                        np.testing.assert_array_equal(selection.get(), selected)
        self.evidence["composition_queue"] = {"pending_prerequisite": True,
                                               "success_and_provider_error_drained": True,
                                               "independent_scalar_outputs": True}

    def test_detector_nodal_composition_consumers_and_retained_arrays(self):
        from adjacent_geometry_fixtures import detector_fixture

        self.viewing = detector_fixture(self.configuration, self.models)
        self.test_composition_consumers_and_retained_arrays()

    def test_composition_consumers_and_retained_arrays(self):
        from adjacent_geometry_fixtures import oracle, solar, terrain
        from geometry import BANDS, NativeGeometry
        from reference_geometry import convergence, transform
        from surface_resources import SurfaceResources

        c = self.configuration
        d = c["destination"]
        yy, xx = np.indices((d["height"] + 2, d["width"] + 2))
        x = d["transform"][0] + (xx - .5) * 10
        y = d["transform"][3] - (yy - .5) * 10
        counts = []
        for order, shared in product(((0, 1, 2), (0, 2, 1)), (False, True)):
            with self.subTest(order=order, shared=shared), self.stream, observed_owners(self.stream) as owners:
                lon, lat = transform(cp.asarray(x), cp.asarray(y), 32619, 4326)
                gamma = convergence(lon, lat, 32619).get()
                configuration = copy.deepcopy(c)
                configuration["l1c_neighbors"] = [c["l1c_neighbors"][i - 1] for i in order[1:]]
                models = [self.models[i] for i in order]
                kept = []
                with (
                    SurfaceResources(configuration["paths"]["dem"], stream=self.stream,
                                     hgt_cells=configuration["geometry"]["hgt_cells"])
                    if shared else nullcontext()
                ) as surface_resources, NativeGeometry(
                    configuration, stream=self.stream, source_window_shape=(2, 3),
                    surface_resources=surface_resources,
                ) as geometry:
                    for band_id in (3, 8, 0, 12, 8):
                        band = BANDS[band_id]
                        expected, selected = oracle(models, band_id, x, y, gamma, getattr(self, "viewing", None))
                        halo = geometry._halo_for_band(band)
                        for actual, wanted, tolerance in zip(
                            halo._arrays(), expected[:6], (5e-5, 5e-5, 5e-5, .002, 2e-6, 2e-7),
                            strict=True,
                        ):
                            compare(actual.get(), wanted, tolerance)
                        if band == "B04":
                            np.testing.assert_array_equal(geometry._selection.get(), selected)
                            self.assertTrue((selected < 0).any())
                            self.assertTrue((selected == 0).any())
                            self.assertTrue((selected > 0).any())
                            counts.append({str(i): int((selected == i).sum())
                                           for i in np.unique(selected)})
                        coordinates = geometry.coordinates(band)
                        compare(coordinates["view_zenith_deg"].get(), expected[6, 1:-1, 1:-1], 5e-5)
                        if band_id == 8 and hasattr(self, "viewing"):
                            _, b04 = oracle(models, 3, x, y, gamma, self.viewing)
                            self.assertTrue(np.any(selected != b04), "Fixture has no band-dependent selection")
                        for actual, wanted, tolerance in zip(
                            geometry.for_band(band)._arrays(), expected[:6, 1:-1, 1:-1],
                            (5e-5, 5e-5, 5e-5, .002, 2e-6, 2e-7), strict=True,
                        ):
                            compare(actual.get(), wanted, tolerance)
                        kept.extend(halo._arrays())
                        kept.extend(geometry.for_band(band)._arrays())
                        kept.extend(coordinates.values())
                        for policy in ("central", "horn"):
                            geometry.policy["gradient"] = policy
                            result = geometry.terrain(band)
                            for actual, wanted in zip(result, terrain(expected, policy), strict=True):
                                compare(actual.get(), wanted, 3e-5)
                            kept.extend(result)
                    # Interior queries avoid geographic round-trip ambiguity at nodal edges.
                    sx, sy = x + .25, y - .25
                    lon, lat = transform(cp.asarray(sx), cp.asarray(sy), 32619, 4326)
                    rx, ry = transform(lon, lat, 4326, 32619)
                    rx, ry = rx.get(), ry.get()
                    illumination = np.full(sx.shape, np.nan, np.float32)
                    solar_only_population = 0
                    for at in np.ndindex(sx.shape):
                        for model in models:
                            z, a = solar(model, rx[at], ry[at])
                            if np.isfinite(z):
                                illumination[at] = 1.03 * np.cos(np.deg2rad(z))
                                solar_only_population += int(not np.isfinite(a))
                                break
                    if order == (0, 1, 2):
                        self.assertGreater(solar_only_population, 0)
                    registered = SimpleNamespace(
                        source_shape=sx.shape, longitude=lon, latitude=lat,
                        offset=(.5, .5), step=(1, 1), convention="pixel_corner",
                    )
                    result = geometry.source_illumination(registered, "B04")
                    compare(result.get(), illumination, 2e-7)
                    kept.append(result)
                    snapshots = [array.get() for array in kept]
                geometry.close()
                self.assert_closed(owners)
                del geometry
                gc.collect()
                for array, expected in zip(kept, snapshots, strict=True):
                    np.testing.assert_array_equal(array.get(), expected)
        key = "detector_nodal_composition" if hasattr(self, "viewing") else "composition"
        self.evidence[key] = {"selection_populations": counts,
                              "retained_arrays_per_order": len(kept)}

    def test_identity_preflight_rejects_before_native_acquisition(self):
        from geometry import NativeGeometry

        for failure in ("second_neighbor_identity", "dem_identity"):
            with self.subTest(failure=failure), observed_owners(self.stream) as owners:
                configuration = copy.deepcopy(self.configuration)
                if failure == "second_neighbor_identity":
                    resources = configuration["geometry"]["resource_sha256"]
                    neighbor = configuration["l1c_neighbors"][1]
                    path = next(p for p in resources if Path(p).is_relative_to(neighbor))
                    resources[path] = "0" * 64
                else:
                    configuration["hashes"]["dem"] = "0" * 64
                with self.assertRaises(ValueError):
                    NativeGeometry(configuration, stream=self.stream, source_window_shape=(2, 3))
                self.assertFalse(owners, "Invalid identity acquired native resources")
                self.evidence[failure] = {"rejected_before_native_acquisition": True}

    def test_neighbor_failure_unwinds_actual_owners(self):
        from adjacent_geometry_fixtures import digest
        from geometry import NativeGeometry

        with observed_owners(self.stream) as owners:
            configuration = copy.deepcopy(self.configuration)
            path = Path(configuration["l1c_neighbors"][0]) / "EXTRA.xml"
            path.write_text("<extra/>")
            configuration["geometry"]["resource_sha256"][str(path)] = digest(path)
            with self.assertRaises(ValueError):
                NativeGeometry(configuration, stream=self.stream, source_window_shape=(2, 3))
            self.assert_closed(owners)
            with self.stream:
                np.testing.assert_array_equal((cp.arange(97) + 1).get(), np.arange(97) + 1)
            self.evidence["neighbor_inventory"] = {"actual_owners_closed": len(owners)}

    def test_neighbor_semantics_failure_unwinds_actual_owners(self):
        from adjacent_geometry_fixtures import digest
        from cugeo.raster import CugeoRasterError
        from geometry import NativeGeometry

        configuration = copy.deepcopy(self.configuration)
        path = Path(configuration["l1c_neighbors"][1]) / "GRANULE/G/MTD_TL.xml"
        tree = ET.parse(path)
        for parent in tree.iter():
            for child in list(parent):
                if (child.tag.rsplit("}", 1)[-1] == "Mean_Viewing_Incidence_Angle"
                        and child.get("bandId") == "0"):
                    parent.remove(child)
        tree.write(path)
        configuration["geometry"]["resource_sha256"][str(path)] = digest(path)
        with observed_owners(self.stream) as owners:
            with self.assertRaises(CugeoRasterError) as failure:
                NativeGeometry(configuration, stream=self.stream, source_window_shape=(2, 3))
            self.assertEqual(failure.exception.code, 1)
            self.assert_closed(owners)
            self.evidence["neighbor_semantics"] = {"actual_owners_closed": len(owners)}

    def test_malformed_neighbor_detector_grid_unwinds_actual_owners(self):
        import xml.etree.ElementTree as ET
        from adjacent_geometry_fixtures import detector_fixture, digest
        from cugeo.raster import CugeoRasterError
        from cugeo.raster._ffi.errors import ErrorCode
        from geometry import NativeGeometry

        detector_fixture(self.configuration, self.models)
        path = Path(self.configuration["l1c_neighbors"][1]) / "GRANULE/G/MTD_TL.xml"
        tree = ET.parse(path)
        grid = next(e for e in tree.iter("Viewing_Incidence_Angles_Grids")
                    if e.get("detectorId") == "8")
        grid.find("Zenith/COL_STEP").text = "0"
        tree.write(path)
        self.configuration["geometry"]["resource_sha256"][str(path)] = digest(path)
        with self.stream, observed_owners(self.stream) as owners:
            with self.assertRaises(CugeoRasterError) as failure:
                NativeGeometry(self.configuration, stream=self.stream, source_window_shape=(2, 3))
            self.assertEqual(failure.exception.code, ErrorCode.INVALID_ARGUMENT)
            self.assert_closed(owners)
            np.testing.assert_array_equal((cp.arange(97) + 1).get(), np.arange(97) + 1)
        self.evidence["malformed_nodal_neighbor"] = {"actual_owners_closed": len(owners)}

    def test_failed_native_close_retains_dependencies_and_retries(self):
        from adjacent_geometry import configurations
        from adjacent_geometry_fixtures import detector_fixture
        from geometry import NativeGeometry
        from reference_geometry import transform

        class CloseRefusal(Exception):
            pass

        for viewing in ("mean", "nodal"):
            configuration = copy.deepcopy(self.configuration)
            if viewing == "nodal":
                detector_fixture(configuration, self.models)
            for multiple in (False, True):
                c = configuration if multiple else configurations(configuration)[0]
                targets = ("plan", "prepared", "sampler", "neighbor") if multiple else ("plan", "prepared", "sampler")
                for failure in targets:
                    with self.subTest(viewing=viewing, multiple=multiple, failure=failure), \
                         self.stream, observed_owners(self.stream) as owners:
                        geometry = NativeGeometry(c, stream=self.stream, source_window_shape=(2, 3))
                        try:
                            d = c["destination"]
                            yy, xx = cp.indices(geometry.shape, dtype=cp.float64)
                            longitude, latitude = transform(d["transform"][0] + (xx+.5)*d["transform"][1],
                                                            d["transform"][3] + (yy+.5)*d["transform"][5],
                                                            32619, 4326)
                            registered = SimpleNamespace(source_shape=geometry.shape, longitude=longitude,
                                                         latitude=latitude, offset=(.5, .5), step=(1, 1),
                                                         convention="pixel_corner")
                            coefficients = tuple(cp.full(geometry.shape, v, cp.float32) for v in (.01, .8, .1))
                            sampled = geometry.source_coefficients(registered, coefficients)
                            arrays = (*geometry.for_band("B8A")._arrays(), *sampled)
                            snapshots = [a.get() for a in arrays]
                            if failure == "neighbor":
                                child = geometry._neighbors[-1]
                                target = child.prepared
                                dependencies = (child.plan, geometry.prepared, geometry.plan)
                            else:
                                target = {"plan": geometry.plan, "prepared": geometry.prepared,
                                          "sampler": geometry._field_sampler}[failure]
                                dependencies = (() if failure == "plan" else (geometry.plan,))
                                if failure == "sampler":
                                    dependencies = (geometry.prepared, geometry.plan,
                                                    *(o for tile in geometry._neighbors for o in (tile.prepared, tile.plan)))
                            handle = target._handle.value
                            self.assertTrue(handle, "No real native owner at refusal boundary")
                            refusal = CloseRefusal()
                            with patch.object(target, "close", side_effect=refusal):
                                with self.assertRaises(CloseRefusal) as raised:
                                    geometry.close()
                                self.assertIs(raised.exception, refusal)
                                self.assertFalse(geometry._closed)
                                self.assertEqual(target._handle.value, handle, "Refused native owner was released")
                                self.assertTrue(all(o._handle for o in dependencies),
                                                "Dependency released after native provider refusal")
                            geometry.close()
                            geometry.close()
                            self.assert_closed(owners)
                            for array, expected in zip(arrays, snapshots, strict=True):
                                np.testing.assert_array_equal(array.get(), expected)
                        finally:
                            geometry.close()
        self.evidence["native_close_retry"] = {"real_owners_and_field_sampler": True,
                                                "mean_nodal_single_multiple": True,
                                                "retained_outputs_after_retry": True}

    def test_constructor_provider_error_retains_real_failed_close(self):
        import cugeo.raster.extensions.sentinel2._surface_geometry as native
        from geometry import NativeGeometry

        class ProviderFailure(Exception):
            pass

        class CloseRefusal(Exception):
            pass

        primary, refusal = ProviderFailure(), CloseRefusal()
        execute = native.SurfaceGeometryPrepared.execute
        close = native.SurfaceGeometryPrepared.close
        target = []

        def execute_then_fail(owner, *args, **kwargs):
            execute(owner, *args, **kwargs)
            target.append(owner)
            raise primary

        def refuse_target(owner):
            if target and owner is target[0]:
                raise refusal
            close(owner)

        with self.stream, observed_owners(self.stream) as owners:
            geometry = NativeGeometry.__new__(NativeGeometry)
            try:
                with patch.object(native.SurfaceGeometryPrepared, "execute", execute_then_fail), \
                     patch.object(native.SurfaceGeometryPrepared, "close", refuse_target):
                    caught = None
                    try:
                        NativeGeometry.__init__(geometry, self.configuration, stream=self.stream,
                                                source_window_shape=(2, 3))
                    except BaseException as error:
                        caught = error
                    self.assertIs(caught, primary)
                    self.assertIs(primary.cleanup_error, refusal)
                    self.assertTrue(geometry.prepared._handle and geometry.plan._handle,
                                    "Constructor cleanup discarded failed owner or dependency")
                    arrays = geometry.halo._arrays()
                    snapshots = [a.get() for a in arrays]
                geometry.close()
                geometry.close()
                self.assert_closed(owners)
                for array, expected in zip(arrays, snapshots, strict=True):
                    np.testing.assert_array_equal(array.get(), expected)
            finally:
                geometry.close()
        self.evidence["constructor_close_retry"] = {"primary_error_preserved": True,
                                                     "real_prepared_and_plan_closed_on_retry": True}

    def test_body_error_preserved_on_real_neighbor_close_refusal(self):
        from geometry import NativeGeometry

        class BodyFailure(Exception):
            pass

        class CloseRefusal(Exception):
            pass

        with self.stream, observed_owners(self.stream) as owners:
            geometry = NativeGeometry(self.configuration, stream=self.stream, source_window_shape=(2, 3))
            try:
                primary, refusal = BodyFailure(), CloseRefusal()
                target = geometry._neighbors[-1].prepared
                caught = None
                with patch.object(target, "close", side_effect=refusal):
                    try:
                        with geometry:
                            raise primary
                    except BaseException as error:
                        caught = error
                    self.assertIs(caught, primary)
                    self.assertIs(primary.cleanup_error, refusal)
                    self.assertTrue(target._handle and geometry._neighbors[-1].plan._handle
                                    and geometry.prepared._handle and geometry.plan._handle)
                geometry.close()
                self.assert_closed(owners)
            finally:
                geometry.close()
        self.evidence["body_close_retry"] = {"body_error_preserved": True, "real_neighbor_retried": True}

    def test_queued_consumer_and_close_lifetime(self):
        from geometry import NativeGeometry

        kernel = cp.RawKernel('''extern "C" __global__ void pending(unsigned long long *out) {
            unsigned long long start = clock64();
            while (clock64() - start < 500000000ULL) {}
            *out = 1;
        }''', "pending")
        kernel.compile()
        done = cp.cuda.Event()
        with observed_owners(self.stream) as owners, self.stream:
            geometry = NativeGeometry(self.configuration, stream=self.stream,
                                      source_window_shape=(2, 3))
            try:
                source = geometry.for_band("B04").solar_zenith
                expected = source.get() + np.float32(1)
                marker = cp.zeros(1, cp.uint64)
                # Compile the consumer before submitting the pending-work control.
                (source + marker.astype(cp.float32)).get()
                kernel((1,), (1,), (marker,), stream=self.stream)
                result = source + marker.astype(cp.float32)
                done.record(self.stream)
                self.assertFalse(done.done, "Pending-work control did not queue pending work")
                geometry.close()
                geometry.close()
                self.assert_closed(owners)
            finally:
                self.stream.synchronize()
                geometry.close()
            del geometry
            gc.collect()
            np.testing.assert_array_equal(result.get(), expected)
        self.evidence["pending_work_close"] = {"queued_consumer_readable_after_close": True}


def official(path):
    from adjacent_geometry_fixtures import digest
    from geometry import NativeGeometry

    c = json.loads(path.read_text())
    resources = c["geometry"]["resource_sha256"]
    for resource, identity in resources.items():
        if digest(resource) != identity:
            raise ValueError(f"Resource identity changed: {resource}")
    fingerprints = {}
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, NativeGeometry(c, stream=stream, source_window_shape=(2, 3)) as geometry:
        for band in ("B04", "B8A", "B12"):
            arrays = (*geometry.for_band(band)._arrays(), *geometry.terrain(band),
                      geometry.coordinates(band)["view_zenith_deg"])
            for i, array in enumerate(arrays):
                value = array.get()
                if not np.isfinite(value).any():
                    raise AssertionError(f"No official comparison population: {band}/{i}")
                fingerprints[f"{band}/{i}"] = hashlib.sha256(value.tobytes()).hexdigest()
    return {"input_sha256": digest(path), "resources": resources,
            "output_sha256": fingerprints, "independent_image_acceptance": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report must be fresh")
    loader = unittest.TestLoader()
    suite = (loader.loadTestsFromNames(args.cases, AdjacentGeometryChecks) if args.cases
             else loader.loadTestsFromTestCase(AdjacentGeometryChecks))
    if loader.errors or not suite.countTestCases():
        parser.error("No runnable checks or unknown selection")
    try:
        global cp
        import cupy as cp
        from osgeo import gdal
        import geometry
    except ImportError as error:
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            print("SKIP CUDA device unavailable", file=sys.stderr)
            return 77
    except cp.cuda.runtime.CUDARuntimeError as error:
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[3]
                                        / "cugeo-geometry/tools/gpu_run"),
                    "--held", "--exclusive"], check=True)
    gdal.UseExceptions()
    from adjacent_geometry_fixtures import digest
    report = {"passed": False, "analytic": AdjacentGeometryChecks.evidence,
              "source_sha256": {str(p): digest(p) for p in (
                  Path(__file__), Path(geometry.__file__),
                  Path(__file__).with_name("adjacent_geometry_fixtures.py"))},
              "native_sha256": {key: digest(os.environ[key]) for key in (
                  "CUGEO_RASTER_LIBRARY", "CUGEO_PROJ_LIBRARY")}}
    try:
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        report.update(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors))
        if not result.wasSuccessful() or not result.testsRun:
            return 1
        if args.official or args.input:
            if not args.input or not args.input.is_file():
                print("SKIP official witness: supply an existing --input JSON with original XML/resources",
                      file=sys.stderr)
                report["official"] = "unavailable"
                return 77
            report["official"] = official(args.input)
        report["passed"] = True
        return 0
    finally:
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
