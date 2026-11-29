# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier independent source inputs and complete reader comparison controls."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import wkb_decode_input_model as model


class DecodeInputModel(unittest.TestCase):
    def observations(self):
        captured = json.loads((model.FIXTURE / "typed.json").read_text())["readers"]
        self.assertTrue(captured)
        return [{"source": spec["name"], "case": case["name"], "label": spec["name"],
                 "actual": case["expected"]} for spec in captured for case in spec["cases"]]

    def test_independent_input_and_query_inventory(self):
        model.check_fixtures()

    def test_complete_captured_results(self):
        model.check_reader_results(self.observations())

    def test_wrong_valid_payload_fails_then_restores(self):
        original = self.observations()
        changed = copy.deepcopy(original)
        entry = next(row for row in changed if len(row["actual"].splitlines()) > 1)
        lines = entry["actual"].splitlines()
        cells = lines[1].split("\t")
        cells[0] = "999999999"
        lines[1] = "\t".join(cells)
        entry["actual"] = "\n".join(lines) + "\n"
        with self.assertRaises(SystemExit):
            model.check_reader_results(changed)
        model.check_reader_results(original)

    def test_wrong_multiplicity_fails_then_restores(self):
        original = self.observations()
        for duplicate in (False, True):
            changed = copy.deepcopy(original)
            entry = next(row for row in changed if len(row["actual"].splitlines()) > 1)
            lines = entry["actual"].splitlines()
            if duplicate:
                lines.append(lines[1])
            else:
                lines.pop()
            entry["actual"] = "\n".join(lines) + "\n"
            with self.assertRaises(SystemExit):
                model.check_reader_results(changed)
        model.check_reader_results(original)

    def test_empty_comparison_fails(self):
        with self.assertRaises(SystemExit):
            model.check_reader_results([])
