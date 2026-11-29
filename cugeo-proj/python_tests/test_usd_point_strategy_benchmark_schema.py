# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import json
import pathlib
import unittest

import jsonschema

from tools.validate_usd_point_strategy_benchmark import (
    MODES,
    PointStrategyValidationError,
    recompute_summary,
    validate_records,
)


ROOT = pathlib.Path(__file__).resolve().parent.parent


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestUsdPointStrategyBenchmarkSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(
            (
                ROOT
                / "integrations/usd/point-strategy-benchmark-schema.json"
            ).read_text()
        )
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.schema_validator = jsonschema.Draft202012Validator(cls.schema)

    @staticmethod
    def identity(*, formal: bool = False, samples: int = 2):
        fingerprint = "5" * 64
        result = {
            "schema": "cugeo.proj.usd.point-strategy-benchmark.v1",
            "kind": "identity",
            "cugeo_proj_version": "0.1.0",
            "usd_exchange_version": "3.0.0",
            "openusd_pxr_version": 2608,
            "benchmark_source_sha256": sha256(
                ROOT / "integrations/usd/benchmarks/point_strategy_benchmark.cpp"
            ),
            "benchmark_schema_sha256": sha256(
                ROOT / "integrations/usd/point-strategy-benchmark-schema.json"
            ),
            "adapter_cuda_manifest_sha256": sha256(
                ROOT / "integrations/usd/adapter-cuda-manifest.json"
            ),
            "adapter_cuda_source_sha256": sha256(
                ROOT / "integrations/usd/src/geometry/PointPacking.cu"
            ),
            "adapter_cuda_header_sha256": sha256(
                ROOT / "integrations/usd/src/geometry/PointPacking.h"
            ),
            "adapter_cuda_architectures": "89",
            "adapter_manifest_matches_architectures": False,
            "plan_explain": json.dumps(
                {
                    "schema": "cugeo.proj.explain.v3",
                    "semantic_fingerprint": fingerprint,
                    "source_crs": "EPSG:4326",
                    "target_crs": "EPSG:32631",
                }
            ),
            "prepared_explain": json.dumps(
                {
                    "schema": "cugeo.proj.prepared-explain.v1",
                    "semantic_fingerprint": fingerprint,
                }
            ),
            "gpu": "fixture GPU",
            "compute_capability": "8.9",
            "driver_version": 13000,
            "runtime_version": 13010,
            "cuda_toolkit_macro": 13010,
            "host_compiler": "fixture compiler",
            "host": "fixture host",
            "power_clock_controls": "unrecorded",
            "rows": 4096,
            "warmups": 1,
            "samples_per_mode": samples,
            "release_sampling_floor_met": False,
            "source_crs": "EPSG:4326",
            "target_crs": "EPSG:32631",
            "dtype": "float64-soa-input/float32-aos-usd",
            "validity": "all-valid",
            "rotation": "four-mode-cyclic-v1",
            "corpus": "deterministic-zone31-grid-v1",
            "corpus_digest_algorithm": "xor-fnv1a64-double-soa",
            "corpus_fnv1a64": "6" * 16,
            "preparation_included": False,
            "timed_boundary": "device-resident-or-preprojected-through-reopen",
            "stream_count": 1,
            "output_materialization_included": True,
            "output_encoding": "usdc",
            "modes": list(MODES),
        }
        if formal:
            result.update(
                {
                    "adapter_cuda_architectures": "75-real,89-real,75-virtual",
                    "adapter_manifest_matches_architectures": True,
                    "warmups": 20,
                    "samples_per_mode": 102,
                    "release_sampling_floor_met": True,
                    "power_clock_controls": "application clocks locked",
                }
            )
        return result

    @staticmethod
    def measurement(index: int, mode_index: int):
        wall = (10.0, 9.0, 12.0, 11.0)[mode_index] + index * 0.1
        gpu_path = mode_index >= 2
        return {
            "wall_ms": wall,
            "projection_ms": 0.2 if gpu_path else 0.0,
            "transfer_ms": 0.3 if gpu_path else 0.0,
            "representation_ms": 0.4 if gpu_path else 0.0,
            "vt_array_construction_ms": 0.01,
            "usd_authoring_ms": 4.0,
            "usdc_save_ms": 2.0,
            "reopen_ms": 1.0,
            "output_bytes": 50_510,
            "output_fnv1a64": "7" * 16,
        }

    def records(self, *, formal: bool = False, samples: int = 2):
        identity = self.identity(formal=formal, samples=samples)
        if formal:
            samples = 102
        raw = []
        for index in range(samples):
            raw.append(
                {
                    "schema": identity["schema"],
                    "kind": "sample",
                    "index": index,
                    "order": [
                        MODES[(index + position) % len(MODES)]
                        for position in range(len(MODES))
                    ],
                    "measurements": {
                        mode: self.measurement(index, mode_index)
                        for mode_index, mode in enumerate(MODES)
                    },
                    "outputs_byte_identical": True,
                }
            )
        return [
            identity,
            *raw,
            recompute_summary(identity["schema"], identity["rows"], raw),
        ]

    def test_schema_and_coherent_development_stream_validate(self):
        records = self.records()
        for record in records:
            self.schema_validator.validate(record)
        result = validate_records(records, source_root=None)
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["evidence_class"], "benchmark")

    def test_removed_runtime_gate_fields_are_rejected(self):
        legacy = self.identity()
        legacy["removed_runtime_gate"] = False
        with self.assertRaises(jsonschema.ValidationError):
            self.schema_validator.validate(legacy)

    def test_formal_acceptance_requires_all_gates(self):
        records = self.records(formal=True, samples=102)
        result = validate_records(
            records, source_root=None, require_accepted=True
        )
        self.assertEqual(result["evidence_class"], "benchmark")

        regressed = copy.deepcopy(records)
        for sample in regressed[1:-1]:
            sample["measurements"]["foreign-preprojected"]["wall_ms"] = 20.0
        regressed[-1] = recompute_summary(
            regressed[0]["schema"], regressed[0]["rows"], regressed[1:-1]
        )
        with self.assertRaisesRegex(
            PointStrategyValidationError,
            "median_ratio_foreign_over_ordinary regressed",
        ):
            validate_records(regressed, source_root=None, require_accepted=True)

        tail_regressed = copy.deepcopy(records)
        for sample in tail_regressed[-4:-1]:
            sample["measurements"]["foreign-preprojected"]["wall_ms"] = 30.0
        tail_regressed[-1] = recompute_summary(
            tail_regressed[0]["schema"],
            tail_regressed[0]["rows"],
            tail_regressed[1:-1],
        )
        with self.assertRaisesRegex(
            PointStrategyValidationError,
            "p97_5_ratio_foreign_over_ordinary regressed",
        ):
            validate_records(
                tail_regressed, source_root=None, require_accepted=True
            )

    def test_rotation_output_and_summary_tampering_fail_closed(self):
        records = self.records()
        wrong_order = copy.deepcopy(records)
        wrong_order[1]["order"] = list(reversed(MODES))
        with self.assertRaisesRegex(
            PointStrategyValidationError, "rotated sample sequence"
        ):
            validate_records(wrong_order, source_root=None)

        wrong_hash = copy.deepcopy(records)
        wrong_hash[1]["measurements"][MODES[-1]]["output_fnv1a64"] = "f" * 16
        with self.assertRaisesRegex(
            PointStrategyValidationError, "same USDC output"
        ):
            validate_records(wrong_hash, source_root=None)

        wrong_summary = copy.deepcopy(records)
        wrong_summary[-1]["modes"][MODES[0]]["median_ms"] += 1.0
        with self.assertRaisesRegex(PointStrategyValidationError, "raw samples"):
            validate_records(wrong_summary, source_root=None)

    def test_timing_boundaries_fail_closed(self):
        ordinary_gpu_time = self.records()
        ordinary_gpu_time[1]["measurements"][MODES[0]]["projection_ms"] = 0.1
        with self.assertRaisesRegex(
            PointStrategyValidationError, "unexpected projection_ms"
        ):
            validate_records(ordinary_gpu_time, source_root=None)

        missing_gpu_time = self.records()
        missing_gpu_time[1]["measurements"][MODES[-1]]["transfer_ms"] = 0.0
        with self.assertRaisesRegex(
            PointStrategyValidationError, "omits required transfer_ms"
        ):
            validate_records(missing_gpu_time, source_root=None)

    def test_source_binding_and_build_wiring(self):
        records = self.records()
        result = validate_records(records, source_root=ROOT)
        self.assertEqual(result["status"], "validated")

        cmake = "\n".join(
            path.read_text()
            for path in [
                ROOT / "integrations/usd/CMakeLists.txt",
                *(ROOT / "integrations/usd/cmake").glob("*.cmake"),
            ]
        )
        self.assertIn("cugeo_proj_usd_point_strategy_benchmark", cmake)
        self.assertIn("point-strategy-benchmark-schema.json", cmake)


if __name__ == "__main__":
    unittest.main()
