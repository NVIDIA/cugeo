# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of crates/execution/tests/fixtures/ordinary-columns/generate.py: the DISTINCT
ordering answers are modeled from the stored Parquet input, `--ordering-expectations generate` rewrites
only that answer file, `check` refuses a changed answer, order or NULL, and the plain run rebuilds both
Parquet tables with the schemas and rows of the stored ones. Needs pyarrow: run with `uv run --group test`."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "crates/execution/tests/fixtures/ordinary-columns/generate.py"
SPEC = importlib.util.spec_from_file_location("ordinary_columns_generate", SOURCE)
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

NAMES = ("items.parquet", "owners.parquet", "distinct-ordering.json")


class OrdinaryColumnsFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in NAMES:
            shutil.copyfile(TOOL.HERE / name, self.root / name)
        self.original = self.snapshot()
        self.answers = json.loads(self.original[NAMES[2]])
        patch = mock.patch.object(TOOL, "HERE", self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def snapshot(self) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(self.root.iterdir())}

    def run_main(self, *arguments: str) -> None:
        with mock.patch.object(sys, "argv", ["generate.py", *arguments]):
            TOOL.main()

    def test_check_passes_on_the_stored_files_and_changes_nothing(self) -> None:
        self.run_main("--ordering-expectations", "check")
        self.assertEqual(self.snapshot(), self.original)

    def test_generate_restores_the_answers_from_the_parquet_input_and_touches_nothing_else(self) -> None:
        answers = self.root / NAMES[2]
        for stale in (b"{}\n", None):
            if stale is None:
                answers.unlink()
            else:
                answers.write_bytes(stale)
            self.run_main("--ordering-expectations", "generate")
            self.assertEqual(self.snapshot(), self.original)
            self.run_main("--ordering-expectations", "check")

    def test_generate_models_distinct_answers_over_repeated_input_rows(self) -> None:
        items = pq.read_table(self.root / NAMES[0])
        pq.write_table(pa.concat_tables([items, items.take(list(reversed(range(items.num_rows))))]),
                       self.root / NAMES[0])
        repeated = (self.root / NAMES[0]).read_bytes()
        self.run_main("--ordering-expectations", "generate")
        self.assertEqual(json.loads((self.root / NAMES[2]).read_text()), self.answers)
        self.assertEqual((self.root / NAMES[0]).read_bytes(), repeated)

    def test_check_refuses_a_changed_answer_order_or_null(self) -> None:
        owner = self.answers["owner"]
        for kind, changed in (("answer", owner.replace("10", "11")), ("order", "i_key\n10\n\\N\n20\n30\n"),
                              ("null", owner.replace("\\N", "0"))):
            with self.subTest(corruption=kind):
                (self.root / NAMES[2]).write_text(json.dumps({**self.answers, "owner": changed}, indent=2) + "\n")
                before = self.snapshot()
                with self.assertRaises(SystemExit) as error:
                    self.run_main("--ordering-expectations", "check")
                self.assertNotEqual(error.exception.code, 0)
                self.assertEqual(self.snapshot(), before)
                (self.root / NAMES[2]).write_bytes(self.original[NAMES[2]])
        self.run_main("--ordering-expectations", "check")

    def test_the_plain_run_rebuilds_both_tables_with_the_stored_schemas_and_rows(self) -> None:
        for name in NAMES:
            (self.root / name).unlink()
        self.run_main()
        self.assertEqual(set(self.snapshot()), set(NAMES))
        for name in NAMES[:2]:
            stored = pq.read_table(pa.BufferReader(self.original[name]))
            rebuilt = pq.read_table(self.root / name)
            self.assertEqual(rebuilt.schema, stored.schema, name)
            self.assertEqual(rebuilt.to_pylist(), stored.to_pylist(), name)
        self.assertEqual(json.loads((self.root / NAMES[2]).read_text()), self.answers)


if __name__ == "__main__":
    unittest.main()
