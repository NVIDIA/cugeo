# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestQualificationRecordSchema(unittest.TestCase):
    def test_repository_record_matches_declared_schema(self):
        record_path = ROOT / "evidence/fixtures/qualification-record-minimal.json"
        schema = json.loads(
            (ROOT / "schemas/qualification-record.schema.json").read_text()
        )
        record = json.loads(record_path.read_text())
        jsonschema.Draft202012Validator(schema).validate(record)

    def test_registry_wide_record_requires_artifact_identity(self):
        schema = json.loads(
            (ROOT / "schemas/qualification-record.schema.json").read_text()
        )
        record = {
            "schema_version": 1,
            "case": {"id": "all", "generator": "test", "categories": []},
            "source_identity": {
                "git_head": "d" * 40,
                "git_status": "",
                "registry_sha256": "a" * 64,
                "generator_sha256": "b" * 64,
                "cuda_source_sha256": "e" * 64,
                "source_bundle": {
                    "sha256": "f" * 64,
                    "members": [
                        {"path": "Cargo.toml", "sha256": "f" * 64},
                    ],
                },
                "library": {"path": "libcugeo_proj.so", "sha256": "c" * 64},
            },
            "environment": {
                "cuda": {},
                "proj": "test",
                "proj_database": "test",
                "cugeo_proj": "test",
            },
            "numerics": {
                "storage": "float64",
                "calculation": "float64",
                "maximum_horizontal_error_metres": 1.0e-6,
            },
            "outcomes": {"result": "pass"},
            "profiles": [
                {
                    "profile_id": "profile",
                    "registry_status": "implemented",
                    "scope": "supported",
                    "horizontal_tolerance_metres": 1.0e-6,
                    "directions": {
                        direction: {
                            "result": "pass",
                            "rows": 1,
                            "comparison_rows": 1,
                            "expected_native_support": True,
                            "expected_rows_by_status": {"OK": 1},
                            "actual_rows_by_status": {"OK": 1},
                            "status_mismatch_count": 0,
                            "failed_row_non_nan_count": 0,
                            "maximum_horizontal_error_metres": 0.0,
                            "concrete_pairs": 1,
                            "pair_results_by_outcome": {"pass": 1},
                            "pairs": [
                                {
                                    "result": "pass",
                                    "source": "EPSG:4326",
                                    "target": "EPSG:3857",
                                    "rows": 1,
                                    "comparison_rows": 1,
                                }
                            ],
                        }
                        for direction in ("forward", "inverse")
                    },
                }
            ],
        }
        jsonschema.Draft202012Validator(schema).validate(record)
        del record["source_identity"]["library"]["sha256"]
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(schema).validate(record)

    def test_registry_wide_record_requires_source_bundle(self):
        schema = json.loads(
            (ROOT / "schemas/qualification-record.schema.json").read_text()
        )
        source_identity = schema["oneOf"][1]["properties"]["source_identity"]
        self.assertIn("source_bundle", source_identity["required"])
        self.assertEqual(
            source_identity["properties"]["source_bundle"]["$ref"],
            "#/$defs/sourceBundle",
        )


if __name__ == "__main__":
    unittest.main()
