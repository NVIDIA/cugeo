# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checked-in ARROW:schema pairs (backends/cudf/tests/fixtures/arrow_schema_pairs/pairs.inc) are
their generator's output, whose verdicts are pyarrow's. A flipped verdict and a removed pair are each refused,
and the generator's flatbuffer rewrite changes exactly the member it names.
"""

from __future__ import annotations

import base64
import importlib.util
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "backends/cudf/tests/fixtures/arrow_schema_pairs"


def load_generator():
    spec = importlib.util.spec_from_file_location("arrow_schema_pairs_generate", FIXTURE / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ArrowSchemaPairsFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generate = load_generator()
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.copy = Path(scratch.name) / "pairs.inc"
        self.copy.write_text((FIXTURE / "pairs.inc").read_text())

    def test_the_checked_in_pairs_are_the_generators_output(self) -> None:
        self.assertEqual(self.generate.check(FIXTURE / "pairs.inc"), [])

    def test_a_flipped_verdict_is_refused(self) -> None:
        lines = self.copy.read_text().splitlines(keepends=True)
        row = next(index for index, line in enumerate(lines) if line.startswith('    {"int_width", '))
        self.assertTrue(lines[row].endswith("false},\n"))
        lines[row] = lines[row][: -len("false},\n")] + "true},\n"
        self.copy.write_text("".join(lines))
        self.assertEqual(self.generate.check(self.copy), ["pairs.inc is not the generator's output"])

    def test_a_removed_pair_is_refused(self) -> None:
        lines = self.copy.read_text().splitlines(keepends=True)
        self.copy.write_text("".join(line for line in lines if not line.startswith('    {"identical", ')))
        self.assertEqual(self.generate.check(self.copy), ["pairs.inc is not the generator's output"])

    def test_the_interval_rewrite_changes_only_the_unit(self) -> None:
        schema = pa.ipc.read_schema(pa.py_buffer(self.generate.with_interval_unit(1)))
        self.assertEqual(schema.names, ["f"])
        self.assertNotEqual(schema.field("f").type, pa.month_day_nano_interval())
        original = self.generate.one(pa.month_day_nano_interval()).serialize().to_pybytes()
        rewritten = self.generate.with_interval_unit(2)
        self.assertEqual(rewritten, original)

    def test_the_type_tag_rewrite_is_refused_by_pyarrow(self) -> None:
        text = base64.b64encode(self.generate.with_type_tag(self.generate.one(pa.null()), 27)).decode()
        self.assertTrue(self.generate.pyarrow_refuses(text))


if __name__ == "__main__":
    unittest.main()
