# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestSolverTelemetrySchema(unittest.TestCase):
    def test_minimal_record_requires_public_enqueue_exhaustion_proof(self):
        schema = json.loads((ROOT / "schemas/solver-telemetry.schema.json").read_text())
        record = {
            "schema": "cugeo.proj.solver-telemetry.v1",
            "source_identity": {
                "git_head": "a" * 40,
                "git_status": "",
                "source_bundle": {
                    "sha256": "d" * 64,
                    "members": [{"path": "source", "sha256": "e" * 64}],
                },
                "library": {"path": "libcugeo_proj.so", "sha256": "b" * 64},
                "generator": {
                    "path": "tools/qualify_solver_telemetry.py",
                    "sha256": "c" * 64,
                },
            },
            "environment": {},
            "diagnostic_build": {
                "cargo_features": ["qualification-telemetry"],
                "telemetry_abi_version": 1,
                "iteration_bins": 32,
                "configured_translation_units": ["world"],
                "production_contract": "compiled out",
            },
            "corpus": {
                "seed": 1,
                "random_rows_per_pair": 1,
                "profiles": ["profile"],
                "pair_outcomes": [{"result": "pass"}],
            },
            "ordinary_execution": {
                "result": "pass",
                "solvers": [
                    {
                        "solver": f"solver-{index}",
                        "invocations": 0,
                        "successes": 0,
                        "failures": 0,
                        "fallbacks": 0,
                        "fallback_fraction": None,
                        "forced_exhaustions": 0,
                        "iterations": {},
                    }
                    for index in range(18)
                ],
            },
            "guarded_path_execution": {
                "result": "pass",
                "probes": [
                    {
                        "profile_id": f"profile-{index}",
                        "direction": "inverse",
                        "geographic_anchor": [30.0, 35.0],
                        "rows": 1,
                        "input_sha256": "f" * 64,
                        "diagnostic_guarded_path_selector": index == 0,
                        "required_solver_invocations": {"solver-0": 1},
                        "observed_solver_invocations": {"solver-0": 1},
                        "maximum_horizontal_error_metres": 0.0,
                        "status_counts": {"OK": 1},
                        "result": "pass",
                    }
                    for index in range(2)
                ],
            },
            "forced_exhaustion": {
                "result": "pass",
                "public_enqueue_path": True,
                "probes": [
                    {
                        "profile_id": "profile",
                        "direction": "inverse",
                        "solver": "solver-0",
                        "forced_iteration_cap": 0,
                        "rows": 1,
                        "status_counts": {"NUMERICAL_FAILURE": 1},
                        "all_output_ordinates_quiet_nan": True,
                        "forced_exhaustions": 1,
                        "result": "pass",
                    }
                ],
            },
            "result": "pass",
        }
        jsonschema.Draft202012Validator(schema).validate(record)
        record["forced_exhaustion"]["public_enqueue_path"] = False
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(schema).validate(record)


if __name__ == "__main__":
    unittest.main()
