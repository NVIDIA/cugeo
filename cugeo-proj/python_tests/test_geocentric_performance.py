# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import pathlib
import unittest

import jsonschema

from tools import benchmark_geocentric, validate_geocentric_benchmark


ROOT = pathlib.Path(__file__).resolve().parent.parent
SHA = "a" * 64
UUID = "2bf97bed-11b7-51da-2c17-94e1946f5b06"


def _record():
    case_ids = [case[0] for case in validate_geocentric_benchmark.EXPECTED_CASES]
    rows = 10
    rounds = []
    retained = {case_id: [] for case_id in case_ids}
    for index in range(2):
        offset = index % len(case_ids)
        order = case_ids[offset:] + case_ids[:offset]
        elapsed = {}
        for case_index, case_id in enumerate(order):
            value = 1.0 + case_index / 10.0 + index / 100.0
            elapsed[case_id] = value
            retained[case_id].append(value)
        rounds.append({"index": index, "order": order, "elapsed_ms": elapsed})

    summaries = []
    for spec in validate_geocentric_benchmark.EXPECTED_CASES:
        case_id, operation, direction, corpus, dimensions, artifacts = spec
        values = retained[case_id]
        median = validate_geocentric_benchmark._nearest_rank(values, 0.5)
        summaries.append(
            {
                "case_id": case_id,
                "operation_id": operation,
                "direction": direction,
                "corpus": corpus,
                "dimensions": dimensions,
                "semantic_fingerprint": f"sha256:{SHA}",
                "prepared_source_digest": SHA,
                "cuda_artifacts": list(artifacts),
                "argument_layout_version": 1,
                "samples": 2,
                "median_ms": median,
                "p97_5_ms": validate_geocentric_benchmark._nearest_rank(values, 0.975),
                "median_coordinates_per_second": rows * 1_000.0 / median,
            }
        )

    return {
        "schema": "cugeo.proj.geocentric-performance-preflight.v1",
        "qualification_status": "preflight-only",
        "reason": "release-sampling-floor-not-met",
        "identity": {
            "git_head": "b" * 40,
            "git_status": " M tools/benchmark_geocentric.py",
            "source_tree_clean": False,
            "source_bundle_sha256": SHA,
            "library": {
                "path": "/tmp/libcugeo_proj.so",
                "sha256": SHA,
                "size_bytes": 1,
            },
            "registry_sha256": SHA,
            "cuda_source_sha256": SHA,
            "benchmark_sha256": SHA,
            "schema_sha256": SHA,
            "workloads_sha256": SHA,
            "qualification_record_sha256": None,
            "cugeo_proj_version": "0.1.0",
            "cupy_version": "14.2.0",
            "pyproj_version": "3.7.2",
            "proj_version": "9.6.2",
            "proj_network_enabled": False,
            "cuda": {
                "device_uuid": UUID,
                "device_name": "NVIDIA RTX 6000 Ada Generation",
                "compute_capability": "8.9",
                "multiprocessors": 142,
                "total_global_memory_bytes": 50_841_780_224,
                "driver_version": 13000,
                "runtime_version": 13010,
            },
            "power_clock_controls": "unrecorded",
        },
        "configuration": {
            "rows": rows,
            "warmups": 1,
            "samples_per_case": 2,
            "release_sampling_floor_met": False,
            "seed": benchmark_geocentric.SEED,
            "dtype": "float64",
            "layout": "contiguous-soa",
            "stream": "non-blocking non-default caller stream",
            "timed_boundary": "device-resident-enqueue-through-kernel-completion",
            "planning_included": False,
            "allocation_included": False,
            "transfers_included": False,
            "synchronization_included": True,
            "result_materialization_included": False,
            "correctness_oracle": "cugeo-proj-host-PROJ-network-disabled",
            "corpora": ["representative", "adversarial"],
            "case_order": case_ids,
        },
        "correctness": [
            {
                "case_id": case_id,
                "rows_by_status": {"0": 7, "1": 1, "2": 1, "3": 1, "4": 0},
                "status_mismatch_count": 0,
                "validity_mismatch_count": 0,
                "failed_row_non_nan_count": 0,
                "maximum_ecef_error_metres": 1.0e-9,
                "output_sha256": SHA,
            }
            for case_id in case_ids
        ],
        "rounds": rounds,
        "summaries": summaries,
    }


class TestGeocentricPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (ROOT / "schemas/geocentric-performance.schema.json").read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)

    def test_preflight_record_validates(self):
        result = validate_geocentric_benchmark.validate_record(
            _record(), source_root=None
        )
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["case_count"], 10)
        self.assertEqual(result["round_count"], 2)

    def test_rejects_corrupted_summary(self):
        record = _record()
        record["summaries"][0]["median_ms"] += 0.01
        with self.assertRaisesRegex(
            validate_geocentric_benchmark.GeocentricBenchmarkValidationError,
            "does not match raw samples",
        ):
            validate_geocentric_benchmark.validate_record(record, source_root=None)

    def test_rejects_noncanonical_case_matrix_and_rotation(self):
        record = _record()
        record["configuration"]["case_order"].reverse()
        with self.assertRaisesRegex(
            validate_geocentric_benchmark.GeocentricBenchmarkValidationError,
            "exact public geocentric corpus matrix",
        ):
            validate_geocentric_benchmark.validate_record(record, source_root=None)

        record = _record()
        record["rounds"][1]["order"].reverse()
        with self.assertRaisesRegex(
            validate_geocentric_benchmark.GeocentricBenchmarkValidationError,
            "required cyclic order",
        ):
            validate_geocentric_benchmark.validate_record(record, source_root=None)

    def test_rejects_status_totals_that_do_not_equal_rows(self):
        record = _record()
        record["correctness"][0]["rows_by_status"]["0"] -= 1
        with self.assertRaisesRegex(
            validate_geocentric_benchmark.GeocentricBenchmarkValidationError,
            "status counts do not sum",
        ):
            validate_geocentric_benchmark.validate_record(record, source_root=None)

    def test_release_acceptance_rejects_preflight(self):
        with self.assertRaisesRegex(
            validate_geocentric_benchmark.GeocentricBenchmarkValidationError,
            "preflight-only",
        ):
            validate_geocentric_benchmark.validate_record(
                _record(), source_root=None, require_accepted=True
            )

    def test_schema_rejects_numeric_or_validity_failures(self):
        record = _record()
        record["correctness"][0]["validity_mismatch_count"] = 1
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(self.schema).validate(record)

        record = _record()
        record["correctness"][0]["maximum_ecef_error_metres"] = 1.1e-6
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(self.schema).validate(record)

    def test_defaults_and_formal_guards(self):
        args = benchmark_geocentric._parser().parse_args([])
        self.assertEqual(args.rows, 1_000_000)
        self.assertEqual(args.warmups, 20)
        self.assertEqual(args.samples, 102)
        self.assertFalse(args.preflight)

        with self.assertRaisesRegex(SystemExit, "warmups"):
            benchmark_geocentric.main(["--warmups", "1", "--samples", "2"])
        with self.assertRaisesRegex(SystemExit, "qualification"):
            benchmark_geocentric.main([])

    def test_case_identity_is_checked_beyond_schema(self):
        record = _record()
        changed = copy.deepcopy(record["summaries"][0])
        changed["operation_id"] = record["summaries"][4]["operation_id"]
        record["summaries"][0] = changed
        with self.assertRaises(
            validate_geocentric_benchmark.GeocentricBenchmarkValidationError
        ):
            validate_geocentric_benchmark.validate_record(record, source_root=None)


if __name__ == "__main__":
    unittest.main()
