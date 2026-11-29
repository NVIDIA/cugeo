# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete offline scalar-union native conversion and fail-closed input controls."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geometry_buffer_oracle as oracle  # noqa: E402

SPEC = importlib.util.spec_from_file_location("geometry_unary_union_fixture",
                                              ROOT / "tools/geometry_unary_union_fixture.py")
fixture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixture)


class UnaryUnionFixtureTests(unittest.TestCase):
    def test_generated_support_matches_strict_retained_inventories(self) -> None:
        rendered = fixture.render()
        original = oracle.UNION_FIXTURE.read_text().splitlines()[1:]
        scalar = oracle.load_scalar_fixture()
        supplement = oracle.load_scalar_supplement()
        divergences = oracle.load_scalar_divergences()
        self.assertEqual(sum(line.startswith("    {") for line in rendered.splitlines()),
                         len(original) + len(scalar) + len(supplement) + len(divergences))
        for raw in original:
            self.assertIn("    {" + json.dumps(raw) + ",", rendered)
        for row in [*scalar, *supplement, *divergences]:
            with self.subTest(name=row["name"]):
                raw = "\t".join(row[field] for field in oracle.SCALAR_FIELDS)
                self.assertIn("    {" + json.dumps(raw) + ",", rendered)
                outcome = "reference_error" if row["disposition"] == "error" else "answer"
                line = next(line for line in rendered.splitlines()
                            if line.startswith("    {" + json.dumps(raw) + ","))
                self.assertTrue(line.endswith(f'Outcome::{outcome}, "{row["sqlstate"]}"}},'))
        self.assertEqual(fixture.OUTPUT.read_text(encoding="utf-8"), rendered)

    def test_check_rejects_missing_and_changed_support(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.hpp"
            with mock.patch.object(fixture, "OUTPUT", path), mock.patch.object(sys, "argv", ["tool", "check"]):
                with self.assertRaises(SystemExit):
                    fixture.main()
                path.write_text("wrong", encoding="utf-8")
                with self.assertRaises(SystemExit):
                    fixture.main()
            with mock.patch.object(fixture, "OUTPUT", path), mock.patch.object(sys, "argv", ["tool", "generate"]):
                fixture.main()
            self.assertEqual(path.read_text(encoding="utf-8"), fixture.render())

    def test_original_inventory_and_scalar_provenance_are_required(self) -> None:
        with mock.patch.object(oracle, "scalar_cases", return_value=[]):
            with self.assertRaisesRegex(ValueError, "inventory is empty"):
                fixture.render()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "union.tsv"
            path.write_text(oracle.UNION_FIXTURE.read_text(encoding="utf-8").replace(
                "MULTIPOLYGON", "POLYGON", 1), encoding="utf-8")
            with mock.patch.object(oracle, "UNION_FIXTURE", path):
                with self.assertRaisesRegex(ValueError, "differs from case inventory"):
                    fixture.render()
            scalar = Path(directory) / "scalar.tsv"
            scalar.write_bytes(oracle.SCALAR_FIXTURE.read_bytes().replace(b"\tok\t00000\t", b"\tok\t00001\t", 1))
            with mock.patch.object(oracle, "SCALAR_FIXTURE", scalar):
                with self.assertRaisesRegex(ValueError, "record identity differs"):
                    fixture.render()

    def test_complete_supplement_rejects_inventory_and_typed_violations(self) -> None:
        source = oracle.SCALAR_SUPPLEMENT_FIXTURE.read_bytes()
        lines = source.decode().splitlines()
        rows = oracle.load_scalar_supplement()
        error = next(i for i, row in enumerate(rows, 1) if row["disposition"] == "error")
        answer = next(i for i, row in enumerate(rows, 1) if row["disposition"] == "ok")

        def changed(index: int, **fields: str) -> bytes:
            result = lines.copy()
            row = dict(zip(oracle.SCALAR_FIELDS, result[index].split("\t"), strict=True))
            row.update(fields)
            raw = "\t".join(row[field] for field in oracle.SCALAR_FIELDS[:-1])
            result[index] = raw + "\t" + oracle.digest(raw.encode())
            return ("\n".join(result) + "\n").encode()

        variants = {
            "missing row": (("\n".join(lines[:-1]) + "\n").encode(), "missing cases"),
            "duplicate": (("\n".join([*lines, lines[1]]) + "\n").encode(), "duplicate or extra"),
            "extra": (changed(1, name="unlisted"), "duplicate or extra"),
            "truncated": (source[:-1], "truncated"),
            "input": (changed(1, input_wkt="POLYGON EMPTY"), "input differs"),
            "outcome": (changed(error, disposition="other"), "unknown disposition"),
            "error as answer": (changed(error, disposition="ok"), "malformed successful"),
            "error geometry": (changed(error, output_type="ST_Polygon"), "malformed reference error"),
            "answer geometry": (changed(answer, output_members="99"), "output observation differs from EWKB"),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "supplement.tsv"
            with mock.patch.object(oracle, "SCALAR_SUPPLEMENT_FIXTURE", path):
                with self.assertRaises(FileNotFoundError):
                    fixture.render()
                for name, (content, reason) in variants.items():
                    with self.subTest(violation=name):
                        path.write_bytes(content)
                        with self.assertRaisesRegex(ValueError, reason):
                            fixture.render()
            self.assertEqual(fixture.render(), fixture.OUTPUT.read_text())

    def test_cross_corpus_collisions_fail_before_conversion(self) -> None:
        retained = oracle.scalar_cases()[0]
        novel = oracle.SCALAR_SUPPLEMENT_CASES[0]
        for cases in [[(retained[0], novel[1], novel[2])],
                      [(novel[0], retained[1], retained[2])], [novel, novel]]:
            with self.subTest(cases=cases), mock.patch.object(oracle, "SCALAR_SUPPLEMENT_CASES", cases):
                with self.assertRaisesRegex(ValueError, "collision"):
                    fixture.render()
        self.assertEqual(fixture.render(), fixture.OUTPUT.read_text())


if __name__ == "__main__":
    unittest.main()
