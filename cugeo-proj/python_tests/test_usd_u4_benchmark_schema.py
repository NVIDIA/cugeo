# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import json
import pathlib
import unittest

import jsonschema

from tools.validate_usd_u4_benchmark import (
    MODES,
    U4BenchmarkValidationError,
    recompute_summary,
    validate_records,
)


ROOT = pathlib.Path(__file__).resolve().parent.parent


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestUsdU4BenchmarkSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (ROOT / "integrations/usd/u4-benchmark-schema.json").read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.schema_validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def identity(*, formal: bool = False, samples: int = 2):
        fingerprint = "5" * 64
        result = {
            "schema": "cugeo.proj.usd.u4-geometry-benchmark.v1",
            "kind": "identity",
            "benchmark_source_sha256": sha256(
                ROOT / "integrations/usd/benchmarks/u4_geometry_benchmark.cpp"
            ),
            "adapter_cuda_manifest_sha256": sha256(
                ROOT / "integrations/usd/adapter-cuda-manifest.json"
            ),
            "cugeo_proj_version": "0.1.0",
            "usd_exchange_version": "3.0.0",
            "openusd_pxr_version": 2608,
            "gpu": "fixture GPU",
            "compute_capability": "8.9",
            "driver_version": 13000,
            "runtime_version": 13010,
            "cuda_toolkit_macro": 13010,
            "host_compiler": "fixture compiler",
            "power_clock_controls": "unrecorded",
            "rows": 65536,
            "side": 256,
            "warmups": 1,
            "samples_per_mode": samples,
            "release_sampling_floor_met": False,
            "dtype": "float64-soa",
            "validity": "all-valid",
            "source_crs": "EPSG:4326",
            "target_crs": "EPSG:32631",
            "corpus": "zone31-grid-plus-wgs84-ellipsoid-patch-v1",
            "planning_allocation_input_transfer_included": False,
            "output_materialization_included": True,
            "output_encoding": "usdc",
            "stream_count": 2,
            "writer_concurrency": 1,
            "output_root": "/tmp/fixture",
            "output_filesystem_type": "0x01021994",
            "output_device": "0:1",
            "host_peak_memory_measured": True,
            "device_process_peak_memory_measured": True,
            "device_process_peak_memory_method": (
                "nvml-v3-compute-process-boundary-maximum-preallocated-no-enqueue-allocation"
            ),
            "device_memory_observation_scope": "lane-global-free-memory",
            "memory_measurement_method": (
                "linux-getrusage-maxrss-and-cuda-meminfo-boundary-minimum"
            ),
            "host_peak_rss_baseline_bytes": 1_000_000,
            "device_free_baseline_bytes": 40_000_000_000,
            "device_total_memory_bytes": 48_000_000_000,
            "plan_explain": json.dumps(
                {
                    "schema": "cugeo.proj.explain.v3",
                    "semantic_fingerprint": fingerprint,
                }
            ),
            "prepared_explain": json.dumps(
                {
                    "schema": "cugeo.proj.prepared-explain.v1",
                    "semantic_fingerprint": fingerprint,
                }
            ),
            "geocentric_plan_explain": json.dumps(
                {
                    "schema": "cugeo.proj.geocentric-plan.v1",
                    "semantic_fingerprint": "sha256:" + "6" * 64,
                    "source_crs": "EPSG:4326",
                    "target_crs": "EPSG:4978",
                    "height_policy": "explicit-ellipsoidal-height-zero",
                }
            ),
            "geocentric_prepared_explain": json.dumps(
                {
                    "schema": "cugeo.proj.prepared-explain.v1",
                    "semantic_fingerprint": "sha256:" + "6" * 64,
                }
            ),
            "timed_boundary": "device-resident-export-through-reopen",
            "storage_sync_policy": "save-and-reopen-no-fsync",
            "validation_policy": "disabled",
            "validation_rule_count": 0,
            "validation_rules_fnv1a64": "none",
        }
        return result

    @staticmethod
    def sample(index: int, order: int, mode: str):
        mode_index = MODES.index(mode)
        wall = 10.0 + mode_index + index * 0.25
        return {
            "schema": "cugeo.proj.usd.u4-geometry-benchmark.v1",
            "kind": "sample",
            "index": index,
            "order": order,
            "mode": mode,
            "wall_ms": wall,
            "coordinate_count": 65536 - mode_index,
            "primitive_count": 1000 + mode_index,
            "output_bytes": 2000 + mode_index,
            "output_fnv1a64": f"{mode_index + 1:016x}",
            "device_setup_ms": 0.1,
            "projection_ms": 0.2,
            "representation_ms": 0.3,
            "device_to_host_ms": 0.4,
            "authoring_queue_wait_ms": 0.0,
            "usd_authoring_ms": 2.0,
            "usdc_save_ms": 1.0,
            "publication_ms": 1.0,
            "durability_ms": 0.0,
            "exporter_total_ms": wall - 0.1,
        }

    def records(self, *, samples: int = 2):
        identity = self.identity(samples=samples)
        raw = []
        by_mode = {mode: [] for mode in MODES}
        for index in range(samples):
            for order in range(4):
                mode = MODES[(index + order) % 4]
                sample = self.sample(index, order, mode)
                raw.append(sample)
                by_mode[mode].append(sample)
        summaries = [
            recompute_summary(identity["schema"], mode, by_mode[mode])
            for mode in MODES
        ]
        memory = {
            "schema": identity["schema"],
            "kind": "memory-summary",
            "host_peak_rss_bytes": 2_000_000,
            "host_peak_rss_delta_bytes": 1_000_000,
            "device_lane_min_free_bytes": 39_000_000_000,
            "device_lane_free_delta_bytes": 1_000_000_000,
            "device_process_peak_bytes": 500_000_000,
        }
        return [identity, *raw, *summaries, memory]

    def test_schema_and_coherent_development_stream_validate(self):
        records = self.records()
        for record in records:
            self.schema_validator.validate(record)
        result = validate_records(records, source_root=ROOT)
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["samples_per_mode"], 2)

    def test_removed_runtime_gate_fields_are_rejected(self):
        legacy = self.identity()
        legacy["removed_runtime_gate"] = True
        with self.assertRaises(jsonschema.ValidationError):
            self.schema_validator.validate(legacy)

    def test_rotation_and_summary_tampering_fail_closed(self):
        records = self.records()
        wrong_order = copy.deepcopy(records)
        wrong_order[2]["mode"] = "mesh"
        with self.assertRaisesRegex(
            U4BenchmarkValidationError, "rotated sample sequence"
        ):
            validate_records(wrong_order, source_root=None)

        wrong_summary = copy.deepcopy(records)
        wrong_summary[-2]["median_wall_ms"] += 1.0
        with self.assertRaisesRegex(U4BenchmarkValidationError, "raw samples"):
            validate_records(wrong_summary, source_root=None)

        wrong_hash = copy.deepcopy(records)
        wrong_hash[5]["output_fnv1a64"] = "f" * 16
        with self.assertRaisesRegex(U4BenchmarkValidationError, "not stable"):
            validate_records(wrong_hash, source_root=None)

    def test_sampling_floor_marker_is_bidirectional(self):
        identity = self.identity(samples=102)
        identity["warmups"] = 20
        identity["release_sampling_floor_met"] = False
        self.schema_validator.validate(identity)

        records = self.records(samples=102)
        records[0] = identity
        with self.assertRaisesRegex(
            U4BenchmarkValidationError, "contradicts warmup/sample"
        ):
            validate_records(records, source_root=None)

    def test_formal_acceptance_requires_all_release_gates(self):
        records = self.records(samples=102)
        identity = self.identity(formal=True, samples=102)
        identity.update(
            {
                "warmups": 20,
                "release_sampling_floor_met": True,
                "power_clock_controls": "persistence=on;clocks=locked",
                "timed_boundary": (
                    "device-resident-export-through-strict-validation"
                ),
                "storage_sync_policy": "fsync-data-and-directory",
                "validation_policy": "all-openusd-validators-strict",
                "validation_rule_count": 27,
                "validation_rules_fnv1a64": "a" * 16,
            }
        )
        for record in records:
            record["schema"] = identity["schema"]
            if record.get("kind") == "sample":
                record["durability_ms"] = 0.1
        records[0] = identity
        result = validate_records(
            records, source_root=None, require_accepted=True
        )
        self.assertEqual(result["status"], "accepted")

    def test_unavailable_is_valid_but_never_accepted(self):
        unavailable = {
            "schema": "cugeo.proj.usd.u4-geometry-benchmark.v1",
            "kind": "unavailable",
            "reason": "no CUDA device",
        }
        self.assertEqual(
            validate_records([unavailable], source_root=None)["status"],
            "unavailable",
        )
        with self.assertRaisesRegex(U4BenchmarkValidationError, "unavailable"):
            validate_records(
                [unavailable], source_root=None, require_accepted=True
            )

    def test_build_binds_u4_benchmark_source(self):
        cmake = "\n".join(
            path.read_text()
            for path in [
                ROOT / "integrations/usd/CMakeLists.txt",
                *(ROOT / "integrations/usd/cmake").glob("*.cmake"),
            ]
        )
        source = (
            ROOT / "integrations/usd/benchmarks/u4_geometry_benchmark.cpp"
        ).read_text()
        self.assertIn("benchmarks/u4_geometry_benchmark.cpp", cmake)
        self.assertIn("CUGEO_PROJ_USD_U4_BENCHMARK_SOURCE_SHA256", cmake)
        self.assertIn("CUGEO_PROJ_USD_U4_BENCHMARK_SOURCE_SHA256", source)


if __name__ == "__main__":
    unittest.main()
