# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema

from tools.validate_usd_benchmark import (
    BenchmarkValidationError,
    recompute_summary,
    validate_records,
)


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestUsdBenchmarkSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (ROOT / "integrations/usd/benchmark-schema.json").read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def measurement():
        return {
            "wall_ms": 10.0,
            "first_submitted_tile_ms": 2.0,
            "device_setup_ms_sum": 0.1,
            "projection_ms_sum": 1.0,
            "representation_ms_sum": 2.0,
            "device_to_host_ms_sum": 3.0,
            "authoring_queue_wait_ms_sum": 0.0,
            "usd_authoring_ms_sum": 1.0,
            "usdc_save_ms_sum": 2.0,
            "publication_ms_sum": 0.5,
            "durability_ms_sum": 0.0,
            "validation_ms_sum": 0.0,
            "output_bytes": 1024,
        }

    @staticmethod
    def identity():
        return {
            "schema": "cugeo.proj.usd.point-pipeline-benchmark.v1",
            "kind": "identity",
            "release_sampling_floor_met": True,
            "cugeo_proj_version": "0.1.0",
            "adapter_version": "0.1.0",
            "adapter_cuda_artifact_id": ("cugeo-proj-usd-pack-kernels-source-v2"),
            "adapter_cuda_architectures": "75-real,89-real,75-virtual",
            "adapter_cuda_source_sha256": "1" * 64,
            "adapter_cuda_header_sha256": "2" * 64,
            "adapter_cuda_manifest_sha256": "3" * 64,
            "benchmark_source_sha256": "4" * 64,
            "adapter_manifest_matches_architectures": True,
            "usd_exchange_version": "3.0.0",
            "openusd_pxr_version": 2608,
            "plan_explain": "{}",
            "prepared_explain": "{}",
            "gpu": "fixture",
            "compute_capability": "8.9",
            "driver_version": 13000,
            "runtime_version": 13000,
            "cuda_toolkit_macro": 13000,
            "host_compiler": "fixture",
            "host": "fixture",
            "power_clock_controls": "unrecorded",
            "rows_per_tile": 1_048_576,
            "tiles_per_batch": 8,
            "warmups": 20,
            "paired_samples": 102,
            "dtype": "float64-soa",
            "validity": "all-valid",
            "corpus": "deterministic-zone31-grid-v1",
            "corpus_digest_algorithm": "fnv1a64",
            "corpus_fnv1a64": "0123456789abcdef",
            "timed_boundary": "device-resident-export-through-reopen",
            "first_submitted_tile_boundary": ("device-resident-export-through-reopen"),
            "planning_allocation_input_transfer_included": False,
            "output_materialization_included": True,
            "validation_enabled": False,
            "validation_policy": "disabled",
            "validation_rule_count": 0,
            "validation_rules_digest_algorithm": "none",
            "validation_rules_fnv1a64": "none",
            "validation_timing_included": False,
            "stream_count": 2,
            "output_encoding": "usdc",
            "storage_sync_policy": "save-and-reopen-no-fsync",
            "durability_timing_included": False,
            "pinned_allocation_policy": ("cudaHostAllocPortable-foreign-vtarray"),
            "writer_concurrency": 1,
            "host_peak_memory_measured": True,
            "device_process_peak_memory_measured": False,
            "device_process_peak_memory_method": "unavailable",
            "device_memory_observation_scope": "lane-global-free-memory",
            "memory_measurement_method": (
                "linux-getrusage-maxrss-and-cuda-meminfo-boundary-minimum"
            ),
            "host_peak_rss_baseline_bytes": 1_000_000,
            "device_free_baseline_bytes": 40_000_000_000,
            "device_total_memory_bytes": 48_000_000_000,
            "serial_strategy": "single-pinned-foreign-vtarray-slot",
            "pipeline_strategy": ("two-pinned-foreign-vtarray-slots-serialized-writer"),
            "output_root": "/tmp/fixture",
            "output_filesystem_type": "0x794c7630",
            "output_device": "0:1",
            "preparation_ms": 5.0,
        }

    def test_all_record_kinds_validate(self):
        self.validator.validate(self.identity())
        self.validator.validate(
            {
                "schema": "cugeo.proj.usd.point-pipeline-benchmark.v1",
                "kind": "paired-sample",
                "index": 0,
                "first": "serial",
                "serial": self.measurement(),
                "pipeline": self.measurement(),
                "ratio_pipeline_over_serial": 1.0,
                "outputs_byte_identical": True,
            }
        )
        self.validator.validate(
            {
                "schema": "cugeo.proj.usd.point-pipeline-benchmark.v1",
                "kind": "summary",
                "serial_median_ms": 10.0,
                "pipeline_median_ms": 9.0,
                "median_ratio_pipeline_over_serial": 0.9,
                "serial_p97_5_ms": 12.0,
                "pipeline_p97_5_ms": 11.0,
                "marginal_p97_5_ratio_pipeline_over_serial": 11.0 / 12.0,
                "serial_median_points_per_second": 100_000.0,
                "pipeline_median_points_per_second": 111_111.0,
                "serial_median_output_bytes_per_second": 102_400.0,
                "pipeline_median_output_bytes_per_second": 113_777.0,
                "serial_median_first_submitted_tile_ms": 2.0,
                "pipeline_median_first_submitted_tile_ms": 1.8,
                "output_bytes_per_batch": 1024,
                "output_bytes_per_point": 1024.0,
                "host_peak_rss_bytes": 2_000_000,
                "host_peak_rss_delta_bytes": 1_000_000,
                "device_lane_min_free_bytes": 39_000_000_000,
                "device_lane_free_delta_bytes": 1_000_000_000,
            }
        )
        self.validator.validate(
            {
                "schema": "cugeo.proj.usd.point-pipeline-benchmark.v1",
                "kind": "unavailable",
                "reason": "CUDA driver initialization failed",
                "storage_sync_policy": "fsync-data-and-directory",
                "validation_policy": "all-openusd-validators-strict",
            }
        )

    def test_sampling_and_equivalence_invariants_fail_closed(self):
        identity = self.identity()
        identity["paired_samples"] = 101
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(identity)

        contradictory = self.identity()
        contradictory["release_sampling_floor_met"] = False
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(contradictory)

        unmatched_artifact = self.identity()
        unmatched_artifact["adapter_manifest_matches_architectures"] = False
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(unmatched_artifact)

        development_sample = self.identity()
        development_sample["warmups"] = 1
        development_sample["paired_samples"] = 2
        development_sample["release_sampling_floor_met"] = False
        development_sample["adapter_manifest_matches_architectures"] = False
        self.validator.validate(development_sample)

        durable = self.identity()
        durable["storage_sync_policy"] = "fsync-data-and-directory"
        durable["durability_timing_included"] = True
        self.validator.validate(durable)

        contradictory_durability = copy.deepcopy(durable)
        contradictory_durability["durability_timing_included"] = False
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(contradictory_durability)

        validated = self.identity()
        validated["timed_boundary"] = "device-resident-export-through-strict-validation"
        validated["validation_enabled"] = True
        validated["validation_policy"] = "all-openusd-validators-strict"
        validated["validation_rule_count"] = 17
        validated["validation_rules_digest_algorithm"] = "fnv1a64"
        validated["validation_rules_fnv1a64"] = "0123456789abcdef"
        validated["validation_timing_included"] = True
        self.validator.validate(validated)

        contradictory_validation = copy.deepcopy(validated)
        contradictory_validation["validation_rule_count"] = 0
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(contradictory_validation)

        disabled_with_timing = self.identity()
        disabled_with_timing["validation_timing_included"] = True
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(disabled_with_timing)

        sample = {
            "schema": "cugeo.proj.usd.point-pipeline-benchmark.v1",
            "kind": "paired-sample",
            "index": 0,
            "first": "serial",
            "serial": self.measurement(),
            "pipeline": self.measurement(),
            "ratio_pipeline_over_serial": 1.0,
            "outputs_byte_identical": True,
        }
        invalid = copy.deepcopy(sample)
        invalid["outputs_byte_identical"] = False
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(invalid)

    def test_removed_runtime_gate_fields_are_rejected(self):
        identity = self.identity()
        identity["removed_runtime_gate"] = True
        with self.assertRaises(jsonschema.ValidationError):
            self.validator.validate(identity)

    def test_harness_binds_its_source_and_durability_boundary(self):
        cmake = "\n".join(
            path.read_text()
            for path in [
                ROOT / "integrations/usd/CMakeLists.txt",
                *(ROOT / "integrations/usd/cmake").glob("*.cmake"),
            ]
        )
        source = (
            ROOT / "integrations/usd/benchmarks/point_pipeline_benchmark.cpp"
        ).read_text()
        self.assertIn("benchmarks/point_pipeline_benchmark.cpp", cmake)
        self.assertIn("CUGEO_PROJ_USD_BENCHMARK_SOURCE_SHA256", cmake)
        self.assertIn("CUGEO_PROJ_USD_BENCHMARK_SOURCE_SHA256", source)
        self.assertIn('"fsync-data-and-directory"', source)
        self.assertIn("PublicationDurability::dataAndDirectory", source)
        self.assertIn("StrictUsdValidator", source)
        self.assertIn('"all-openusd-validators-strict"', source)
        self.assertIn("validation_ms_sum", source)

    def evidence_records(self):
        identity = self.identity()
        identity["warmups"] = 1
        identity["paired_samples"] = 2
        identity["release_sampling_floor_met"] = False
        fingerprint = "5" * 64
        identity["plan_explain"] = json.dumps(
            {
                "schema": "cugeo.proj.explain.v3",
                "semantic_fingerprint": fingerprint,
            }
        )
        identity["prepared_explain"] = json.dumps(
            {
                "schema": "cugeo.proj.prepared-explain.v1",
                "semantic_fingerprint": fingerprint,
            }
        )
        samples = []
        for index, (serial_ms, pipeline_ms) in enumerate(((10.0, 9.0), (11.0, 8.0))):
            serial = self.measurement()
            serial["wall_ms"] = serial_ms
            pipeline = self.measurement()
            pipeline["wall_ms"] = pipeline_ms
            samples.append(
                {
                    "schema": identity["schema"],
                    "kind": "paired-sample",
                    "index": index,
                    "first": "serial" if index == 0 else "pipeline",
                    "serial": serial,
                    "pipeline": pipeline,
                    "ratio_pipeline_over_serial": pipeline_ms / serial_ms,
                    "outputs_byte_identical": True,
                }
            )
        summary = recompute_summary(identity["schema"], identity, samples)
        summary.update(
            {
                "host_peak_rss_bytes": 2_000_000,
                "host_peak_rss_delta_bytes": 1_000_000,
                "device_lane_min_free_bytes": 39_000_000_000,
                "device_lane_free_delta_bytes": 1_000_000_000,
            }
        )
        return [identity, *samples, summary]

    def test_evidence_validator_recomputes_summary_and_sequence(self):
        records = self.evidence_records()
        result = validate_records(records, source_root=None)
        self.assertEqual("validated", result["status"])
        self.assertEqual(2, result["paired_samples"])

        tampered_summary = copy.deepcopy(records)
        tampered_summary[-1]["serial_median_ms"] += 0.25
        with self.assertRaises(BenchmarkValidationError):
            validate_records(tampered_summary, source_root=None)

        unbalanced = copy.deepcopy(records)
        unbalanced[2]["first"] = "serial"
        with self.assertRaises(BenchmarkValidationError):
            validate_records(unbalanced, source_root=None)

        contradictory_memory = copy.deepcopy(records)
        contradictory_memory[-1]["host_peak_rss_delta_bytes"] += 1
        with self.assertRaises(BenchmarkValidationError):
            validate_records(contradictory_memory, source_root=None)

        measured_process_memory = copy.deepcopy(records)
        measured_process_memory[0]["device_process_peak_memory_measured"] = True
        measured_process_memory[0]["device_process_peak_memory_method"] = (
            "nvml-v3-compute-process-boundary-maximum-"
            "preallocated-no-enqueue-allocation"
        )
        measured_process_memory[-1]["device_process_peak_bytes"] = 512_000_000
        validate_records(measured_process_memory, source_root=None)

        missing_process_peak = copy.deepcopy(measured_process_memory)
        del missing_process_peak[-1]["device_process_peak_bytes"]
        with self.assertRaisesRegex(
            BenchmarkValidationError, "process-peak marker and summary field disagree"
        ):
            validate_records(missing_process_peak, source_root=None)

    def test_evidence_validator_keeps_release_acceptance_fail_closed(self):
        with self.assertRaisesRegex(
            BenchmarkValidationError, "does not satisfy release acceptance"
        ):
            validate_records(
                self.evidence_records(),
                source_root=None,
                require_accepted=True,
            )


if __name__ == "__main__":
    unittest.main()
