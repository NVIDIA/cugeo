# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the generated SpatialBench Q7 Parquet contract."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import unittest
from pathlib import Path

import pyarrow.parquet as pq


ROOT = (
    Path(__file__).parents[2]
    / "crates/execution/tests/fixtures/spatialbench-q7-local-files"
)
TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
TOOL_PATH = TOOLS / "spatialbench_q7_file_fixture.py"
SPEC = importlib.util.spec_from_file_location("spatialbench_q7_file_fixture", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_fixture_modes  # noqa: E402


class SpatialBenchQ7FixtureTest(unittest.TestCase):
    def test_canonical_parquet_and_result_nullability_agree(self) -> None:
        """Read the real file; do not infer physical nullability from JSON."""
        parquet = pq.ParquetFile(ROOT / "trip.parquet")
        self.assertEqual(
            [(field.name, str(field.type), field.nullable) for field in parquet.schema_arrow],
            [
                ("t_tripkey", "int64", False),
                ("t_pickuploc", "binary", False),
                ("t_dropoffloc", "binary", False),
                ("t_distance", "decimal128(15, 5)", False),
                ("unprojected_note", "string", False),
            ],
        )

        expected = json.loads((ROOT / "q7-expected.json").read_text())
        self.assertEqual(
            [(field["type"], field["nullable"]) for field in expected["result_schema"]],
            [
                ("int64", False),
                ("numeric(15,5)", False),
                ("float64", False),
                ("float64", True),
            ],
        )

        renamed = json.loads((ROOT / "renamed-q7-expected.json").read_text())
        self.assertTrue(all(field["nullable"] for field in renamed["result_schema"]))

    def test_renamed_oracle_pins_postgis_sequential_length_rounding(self) -> None:
        expected = json.loads((ROOT / "renamed-q7-expected.json").read_text())
        diagonal = next(row for row in expected["rows"] if row["case"] == "diagonal")
        self.assertEqual(diagonal["direct_m"]["ieee754_bits"], "4013ffffffffffff")
        self.assertEqual(diagonal["stretch"]["ieee754_bits"], "4024000000000001")
        raw_length = float(diagonal["direct_m"]["decimal"]) * 0.000009
        self.assertEqual(
            struct.pack(">d", raw_length).hex(),
            "3f0797cc39ffd60e",
        )

        z_ignored = next(row for row in expected["rows"] if row["case"] == "z-ignored")
        self.assertEqual(z_ignored["direct_m"]["ieee754_bits"], "4013ffffffffffff")
        self.assertEqual(z_ignored["stretch"]["ieee754_bits"], "4022000000000001")

    def test_checked_in_fixture_passes_the_check(self) -> None:
        TOOL.validate(ROOT)

    def test_generate_and_check_modes_repeat_and_reject_a_corrupted_output(self) -> None:
        file_fixture_modes.assert_generate_and_check_modes(
            self,
            TOOL,
            {
                "trip.parquet",
                "journey-renamed.parquet",
                "catalog.json",
                "q7.sql",
                "renamed-route-detours.sql",
                "q7-expected.json",
                "renamed-q7-expected.json",
                "manifest.json",
            },
        )


if __name__ == "__main__":
    unittest.main()
