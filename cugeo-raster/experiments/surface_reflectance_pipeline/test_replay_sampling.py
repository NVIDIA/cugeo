# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU adapter/provenance controls, not native CUDA qualification.

Synthetic original-XDR fixtures exercise the existing independent model. Host
fields here are model results used to test comparison routing and rejection;
no fixture presents itself as a CUDA provider or a passed pipeline execution.
"""

import hashlib
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from check_replay_sampling import NativeComponents, ReplaySampling
from prepared_table_oracle import sample_raw
from python_tests.test_surface_reflectance_lut import fixture_bytes
from replay_sampling_oracle import (
    Coverage,
    SampleComparison,
    TableIdentity,
    capture_sources,
    compare_payload,
    normalized_payload,
    validate_payload_layout,
)


class SamplingControls(unittest.TestCase):
    def setUp(self):
        self.raw = fixture_bytes()
        self.identity = TableIdentity(
            "B04", 10, "S2B", hashlib.sha256(self.raw).hexdigest()
        )
        self.points = np.array(
            [
                [5, 0, 0, 0, 0],
                [120, 70, 100, 10, 180],
                [40, 30, 0, 5, 90],
                [4, 30, 0, 5, 90],
                [40, 30, np.nan, 5, 90],
            ]
        )

    def comparison(self, points=None):
        points = self.points if points is None else points
        return SampleComparison(
            self.identity, self.raw, list(points.T), (1, len(points))
        )

    def fields(self, points=None):
        points = self.points if points is None else points
        values = sample_raw(self.raw, band="B04", resolution=10, coordinates=points)
        return [column.astype(np.float32).reshape(1, -1) for column in values.T]

    def test_all_six_fields_endpoints_clamped_height_nan_and_invalid(self):
        result = self.comparison().finish(self.fields())
        self.assertEqual(result["compared_values"], 18)
        self.assertEqual(result["nan_values"], 12)
        self.assertGreater(result["pixels"], 0)

    def test_each_corrupted_field_and_nan_mask_rejected(self):
        for field in range(6):
            with self.subTest(field=field):
                values = self.fields()
                values[field][0, 0] += 1
                with self.assertRaises(AssertionError):
                    self.comparison().finish(values)
        values = self.fields()
        values[0][0, -1] = 0
        with self.assertRaises(AssertionError):
            self.comparison().finish(values)

    def test_pre_call_query_is_copied_not_stale_or_mutable(self):
        points = self.points.copy()
        captured = self.comparison(points)
        points[:3, 0] = 80
        with self.assertRaises(AssertionError):
            captured.finish(self.fields(points))
        self.comparison(self.points).finish(self.fields())

    def test_stale_output_from_previous_fresh_query_rejected(self):
        fresh = self.points.copy()
        fresh[:3, 0] = 80
        self.comparison().finish(self.fields())
        with self.assertRaises(AssertionError):
            self.comparison(fresh).finish(self.fields())
        self.comparison(fresh).finish(self.fields(fresh))

    def test_missing_empty_or_all_nan_outputs_rejected(self):
        for fields in ([], self.fields()[:5], [np.empty((0, 0))] * 6):
            with self.subTest(count=len(fields)), self.assertRaises(ValueError):
                self.comparison().finish(fields)
        with self.assertRaises(ValueError):
            self.comparison(self.points[-1:]).finish(self.fields(self.points[-1:]))
        with self.assertRaises(ValueError):
            SampleComparison(self.identity, self.raw, list(self.points.T), (0, 0))
        with self.assertRaises(ValueError):
            SampleComparison(self.identity, self.raw, list(self.points.T), (65, 65))

    def test_semantic_key_content_and_forced_collision_rejected(self):
        key = SimpleNamespace(
            **{**asdict(self.identity), "digest": self.identity.sha256, "raw": self.raw}
        )
        self.identity.verify(self.raw, key, self.raw)
        for name, value in (
            ("band", "B03"),
            ("resolution", 20),
            ("spacecraft", "S2A"),
            ("digest", "0" * 64),
            ("raw", b"changed"),
        ):
            changed = SimpleNamespace(**{**vars(key), name: value})
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.identity.verify(self.raw, changed, self.raw)
        with self.assertRaises(ValueError):
            self.identity.verify(self.raw, key, b"changed registration")

    def test_wrong_band_output_rejected_by_independent_raw_rows(self):
        values = sample_raw(
            self.raw, band="B03", resolution=10, coordinates=self.points
        )
        with self.assertRaises(AssertionError):
            self.comparison().finish([column.reshape(1, -1) for column in values.T])

    def test_comparison_is_consumed_once(self):
        sample = self.comparison()
        sample.finish(self.fields())
        with self.assertRaises(ValueError):
            sample.finish(self.fields())


class CoverageControls(unittest.TestCase):
    def setUp(self):
        self.config = {
            "calibration": {"band": "B04"},
            "resolution": 10,
            "spacecraft": "S2B",
            "hashes": {"lut": "f" * 64},
        }
        self.key = TableIdentity.configuration(self.config)

    def test_complete_keys_allow_provider_reuse_without_claiming_ddv_search(self):
        coverage = Coverage([self.config])
        for _ in range(2):
            coverage.sample(self.key, {"compared_values": 6})
            coverage.wrapper(
                {"payloads": [{"compared_values": 43008, "payload_bytes": 172032}] * 2}
            )
        result = coverage.finish()
        self.assertTrue(result["final_samples"])
        self.assertFalse(result["ddv_internal_search_coefficients_qualified"])

    def test_empty_missing_wrong_key_and_empty_comparison_rejected(self):
        with self.assertRaises(ValueError):
            Coverage([])
        coverage = Coverage([self.config])
        with self.assertRaises(ValueError):
            coverage.finish()
        for key, count in (
            (TableIdentity("B04", 20, "S2B", self.key.sha256), 6),
            (self.key, 0),
        ):
            with self.assertRaises(ValueError):
                coverage.sample(key, {"compared_values": count})
        coverage.sample(self.key, {"compared_values": 6})
        with self.assertRaises(ValueError):
            coverage.finish()


class PayloadControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = fixture_bytes(12)
        cls.identity = TableIdentity(
            "B04", 20, "S2B", hashlib.sha256(cls.raw).hexdigest()
        )
        cls.expected = normalized_payload(cls.identity, cls.raw)

    def test_complete_knots_si_units_and_storage_order(self):
        self.assertEqual(self.expected.shape, (7168, 6))
        self.assertEqual(self.expected.nbytes, 172032)
        np.testing.assert_allclose(
            self.expected[0], [0.115, 50, 800, 0.7, 0.1, 0.12], rtol=8e-7, atol=2e-6
        )
        np.testing.assert_allclose(
            self.expected[-1],
            [0.551, 113.1, 1010.1, 0.724, 0.117, 0.127],
            rtol=8e-7,
            atol=2e-6,
        )
        report = compare_payload(self.identity, self.raw, self.expected)
        self.assertEqual(report["compared_values"], 43008)
        self.assertEqual(report["strides_bytes"], [24, 4])

    def test_corruption_nan_and_permuted_storage_fail(self):
        for index in ((0, 0), (7167, 5), (3584, 3)):
            corrupt = self.expected.copy()
            corrupt[index] += 1
            with self.subTest(index=index), self.assertRaises(AssertionError):
                compare_payload(self.identity, self.raw, corrupt)
        corrupt = self.expected.copy()
        corrupt[123, 2] = np.nan
        with self.assertRaises(AssertionError):
            compare_payload(self.identity, self.raw, corrupt)
        reordered = (
            self.expected.reshape(8, 8, 8, 2, 7, 6)
            .swapaxes(0, 1)
            .copy()
            .reshape(7168, 6)
        )
        with self.assertRaises(AssertionError):
            compare_payload(self.identity, self.raw, reordered)

    def test_missing_population_dtype_and_strides_fail_before_copy(self):
        for value in (
            None,
            self.expected[:0],
            self.expected[:-1],
            self.expected.T,
            self.expected.astype(np.float64),
            self.expected[::-1],
        ):
            with (
                self.subTest(shape=getattr(value, "shape", None)),
                self.assertRaises(ValueError),
            ):
                validate_payload_layout(value)

    def test_wrapper_population_cannot_pass_without_both_complete_payloads(self):
        config = {
            "calibration": {"band": "B04"},
            "resolution": 20,
            "spacecraft": "S2B",
            "hashes": {"lut": self.identity.sha256},
        }
        valid = {"compared_values": 43008, "payload_bytes": 172032}
        for payloads in (
            [],
            [valid],
            [valid, {**valid, "compared_values": 0}],
            [valid, {**valid, "payload_bytes": 0}],
        ):
            with self.subTest(payloads=payloads), self.assertRaises(ValueError):
                Coverage([config]).wrapper({"payloads": payloads})


class CaptureControls(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fixture.atm"
        self.raw = fixture_bytes()
        self.path.write_bytes(self.raw)
        self.config = {
            "calibration": {"band": "B04"},
            "resolution": 10,
            "spacecraft": "S2B",
            "paths": {"lut": str(self.path), "granule": "/original/product"},
            "hashes": {"lut": hashlib.sha256(self.raw).hexdigest()},
        }
        self.observations = [
            {
                "product_id": "product",
                "observation_index": 0,
                "configurations": (self.config,),
            }
        ]
        from run import OutputDemand

        self.demand = OutputDemand(("bilinear",), ("surface",), False)
        self.stream = SimpleNamespace(ptr=123)
        self.tables = SimpleNamespace(
            context=456, device=0, stream=123, _guard=lambda: None
        )

    def observer(self):
        return ReplaySampling(
            self.observations,
            tables=self.tables,
            stream=self.stream,
            output_demand=self.demand,
        )

    def test_raw_capture_snapshot_manifest_replacement_and_bounds(self):
        captured = capture_sources(self.observations)
        self.path.write_bytes(b"replacement")
        self.assertEqual(captured[self.config["hashes"]["lut"]], self.raw)
        with self.assertRaises(ValueError):
            capture_sources(self.observations)
        self.path.write_bytes(self.raw)
        for kwargs in ({"byte_limit": 1}, {"record_limit": 0}):
            with self.assertRaises(ValueError):
                capture_sources(self.observations, **kwargs)

    def test_no_observations_and_no_consumed_execution_fail_closed(self):
        with self.assertRaises(ValueError):
            ReplaySampling(
                [], tables=self.tables, stream=self.stream, output_demand=self.demand
            )
        observer = self.observer()
        with self.assertRaises(ValueError):
            observer.finish()
        with self.assertRaises(ValueError), observer.capture():
            pass
        self.assertFalse(observer.active)
        self.assertIsNone(observer.coverage)

    def test_failure_releases_qualification_scope(self):
        observer = self.observer()
        with self.assertRaises(ZeroDivisionError), observer.capture():
            raise ZeroDivisionError
        self.assertFalse(observer.active)
        self.assertIsNone(observer.coverage)

    def test_provider_sample_outside_scope_refused_before_device(self):
        observer = self.observer()
        with self.assertRaises(ValueError):
            observer.sample(None, {}, self.config)

    def sample_provider(self, observer, *, corrupt=False):
        from cugeo.raster.extensions.sentinel2.surface_reflectance import Sen2CorLUT
        from replay_sampling_oracle import COORDINATES, FIELDS
        from check_replay_sampling import SamplingLease

        identity = TableIdentity.configuration(self.config)
        points = np.array([[40, 30, 0, 5, 90], [80, 10, 1, 4, 45]], dtype=np.float32)
        values = sample_raw(self.raw, band="B04", resolution=10, coordinates=points)
        fields = {
            name: col.astype(np.float32).reshape(1, -1)
            for name, col in zip(FIELDS, values.T)
        }
        if corrupt:
            fields[FIELDS[0]][0, 0] += 1
        provenance = Sen2CorLUT._provenance(self.path.name, identity.sha256, "S2B", 10)
        result = SimpleNamespace(band="B04", provenance=provenance, **fields)
        lease = SimpleNamespace(
            band="B04",
            resolution=10,
            spacecraft="S2B",
            _owner=self.tables,
            _closed=False,
            _require_open=lambda: None,
            _entry=SimpleNamespace(
                key=SimpleNamespace(
                    **asdict(identity),
                    digest=identity.sha256,
                    raw=self.raw,
                    context=456,
                    device=0,
                )
            ),
            _source=SimpleNamespace(raw=self.raw, name=self.path.name),
            provenance=provenance,
            sample=lambda **kwargs: result,
        )
        kwargs = {name: col.reshape(1, -1) for name, col in zip(COORDINATES, points.T)}
        kwargs.update(
            out=tuple(np.empty((1, 2), np.float32) for _ in FIELDS), stream=123
        )
        class Context:
            def __enter__(self):
                return lease

            def __exit__(self, *args):
                pass

        provider = self.enterContext(SamplingLease(Context(), observer, self.config))
        return provider, kwargs, result

    def test_provider_adapter_compares_completed_fields_and_preserves_result(self):
        observer = self.observer()
        provider, kwargs, expected = self.sample_provider(observer)
        # This isolated provider call must not qualify an unconsumed pipeline.
        with self.assertRaises(ValueError), observer.capture():
            self.assertIs(provider.sample(**kwargs), expected)
            self.assertTrue(observer.coverage.samples)
        self.assertFalse(observer.active)

    def test_provider_adapter_rejects_corrupted_completed_field(self):
        observer = self.observer()
        provider, kwargs, _ = self.sample_provider(observer, corrupt=True)
        with self.assertRaises(AssertionError), observer.capture():
            provider.sample(**kwargs)
        self.assertFalse(observer.active)

    def test_ddv_wrapper_covers_extra_key_without_claiming_search_samples(self):
        from cugeo.raster.extensions.sentinel2.surface_reflectance import Sen2CorLUT
        from replay_sampling_oracle import COORDINATES

        raw = fixture_bytes(12)
        self.path.write_bytes(raw)
        self.config["hashes"]["lut"] = hashlib.sha256(raw).hexdigest()
        self.config["calibration"]["band"] = "B12"
        self.config["resolution"] = 20
        observer = self.observer()

        def lease(band):
            identity = TableIdentity.configuration(
                self.config, band=band, resolution=20
            )
            key = SimpleNamespace(
                **asdict(identity),
                digest=identity.sha256,
                raw=raw,
                context=456,
                device=0,
            )
            source = SimpleNamespace(raw=raw, name=self.path.name)
            return SimpleNamespace(
                band=band,
                resolution=20,
                spacecraft="S2B",
                table=normalized_payload(identity, raw),
                _owner=self.tables,
                _closed=False,
                _require_open=lambda: None,
                _entry=SimpleNamespace(key=key),
                _source=source,
                provenance=Sen2CorLUT._provenance(
                    source.name, identity.sha256, "S2B", 20
                ),
            )

        local = {
            "args": (np.ones((1, 2)),) * 3,
            "red_lut": lease("B04"),
            "swir_lut": lease("B12"),
            "kwargs": {
                **{name: np.ones((1, 2)) for name in COORDINATES[1:]},
                "stream": 123,
                "out": np.empty((1, 2)),
                "initial_km": 40,
                "pixel_size_m": 20,
                "red_irradiance": 1400,
                "swir_irradiance": 250,
            },
        }
        evidence = observer._begin_ddv(local)
        self.assertEqual(
            [(key["band"], key["resolution"]) for key in evidence["keys"]],
            [("B04", 20), ("B12", 20)],
        )
        self.assertEqual(len(evidence["inputs"]), 7)
        self.assertTrue(
            all(value["finite_values"] == 2 for value in evidence["inputs"])
        )
        local["red_lut"]._entry.key.resolution = 10
        with self.assertRaises(ValueError):
            observer._begin_ddv(local)

    def test_oversized_or_wrong_grid_refused_before_host_transfer(self):
        observer = self.observer()

        class TransferTrap:
            shape = (1000000, 1000000)

            def get(self, **kwargs):
                raise AssertionError("unbounded transfer must not run")

        for shape in ((1, 2), (1000000, 1000000), (0, 0)):
            with self.assertRaises(ValueError):
                observer._host_grid(TransferTrap(), shape)
        np.testing.assert_array_equal(observer._host_grid(np.ones((1, 2)), (1, 2)), 1)

    def test_completed_coverage_does_not_bypass_receipt_identity(self):
        observer = self.observer()
        from replay_sampling_oracle import Coverage

        key = TableIdentity.configuration(self.config)
        receipt = {
            "output_demand": asdict(self.demand),
            "prepared_tables": {"after": {"context": 999, "device": 0, "stream": 123}},
        }
        with self.assertRaises(ValueError), observer.capture():
            observer.coverage = Coverage([self.config])
            observer.coverage.sample(key, {"compared_values": 6})
            observer.coverage.wrapper(
                {"payloads": [{"compared_values": 43008, "payload_bytes": 172032}] * 2},
            )
            observer(
                self.observations[0]["configurations"],
                {},
                {},
                receipt,
                stream=self.stream,
                output_demand=self.demand,
            )

    def test_binding_configuration_and_consumer_demand_refusals(self):
        observer = self.observer()
        self.tables.context += 1
        with self.assertRaises(ValueError), observer.capture():
            pass
        self.tables.context -= 1
        self.config["resolution"] = 20
        with self.assertRaises(ValueError), observer.capture():
            pass
        self.config["resolution"] = 10
        with self.assertRaises(ValueError):
            observer([], {}, {}, {}, stream=self.stream, output_demand=self.demand)
        with self.assertRaises(ValueError), observer.capture():
            observer([], {}, {}, {}, stream=self.stream, output_demand=self.demand)


class NativeProvenanceControls(unittest.TestCase):
    def setUp(self):
        import ctypes as ct

        from check_replay_sampling import _DlInfo

        self.lib = ct.CDLL(None)
        self.lib.dladdr.argtypes = [ct.c_void_p, ct.POINTER(_DlInfo)]
        self.lib.dladdr.restype = ct.c_int
        info = _DlInfo()
        self.assertNotEqual(
            self.lib.dladdr(ct.cast(self.lib.getpid, ct.c_void_p), ct.byref(info)), 0
        )
        self.path = Path(info.filename.decode()).resolve()
        self.component = {
            "path": str(self.path),
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "source": "CPU libc provenance fixture; no CUDA provider",
        }
        self.assertEqual(self.lib.getpid(), __import__("os").getpid())

    def test_live_actual_function_origin_and_optional_unused_route(self):
        probe = NativeComponents(
            {"used_libc": self.component, "optional": self.component}
        )
        probe.observe(
            "used_libc",
            "getpid",
            function=self.lib.getpid,
            route="actual successful CPU getpid",
        )
        with self.assertRaises(ValueError):
            probe.finish({"used_libc"})
        result = probe.finish(
            {"used_libc"},
            unused={
                "optional": {
                    "route": "not supplied on this CPU route",
                    "facts": {
                        "actual_getpid_origin": "used_libc",
                        "optional_operation_calls": 0,
                    },
                }
            },
        )
        self.assertEqual(result["used"]["used_libc"]["path"], str(self.path))
        self.assertEqual(
            result["used"]["used_libc"]["symbols"]["getpid"][
                "successful_operation_boundaries"
            ],
            1,
        )
        self.assertIn("optional", result["unused"])

    def test_missing_mandatory_cannot_be_reclassified_unused(self):
        probe = NativeComponents({"required": self.component})
        for unused in (
            {},
            {"required": {"route": "incorrect optional claim", "facts": {"calls": 0}}},
        ):
            with self.assertRaises(ValueError):
                probe.finish({"required"}, unused=unused)

    def test_wrong_actual_function_hash_and_absent_live_component_fail(self):
        probe = NativeComponents({"required": self.component})
        with self.assertRaises(ValueError):
            probe.observe(
                "required", "getpid", function=self.lib.getppid, route="wrong function"
            )
        probe = NativeComponents({"required": {**self.component, "sha256": "0" * 64}})
        with self.assertRaises(ValueError):
            probe.observe("required", "getpid", route="wrong approved digest")
        probe = NativeComponents(
            {"required": {**self.component, "path": "/absent-native-component.so"}}
        )
        with self.assertRaises(ValueError):
            probe.observe("required", "getpid", route="missing component must not load")


def main():
    program = unittest.main(exit=False)
    if program.result.testsRun == 0:
        raise SystemExit("No CPU replay-sampling controls executed")
    raise SystemExit(not program.result.wasSuccessful())


if __name__ == "__main__":
    main()
