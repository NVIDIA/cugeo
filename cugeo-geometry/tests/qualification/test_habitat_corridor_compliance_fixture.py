# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier service-free checks of the retained habitat corridor compliance answers: identity,
integrity, capture SQL, schema and control checks each fail on a deliberate violation and pass once
restored."""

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
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest  # noqa: E402
SPEC = importlib.util.spec_from_file_location("habitat_corridor_compliance_file_fixture",
                                              ROOT / "tools/habitat_corridor_compliance_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pre_commit_selection as selection  # noqa: E402


def rows(fixture: Path, file: str) -> list[dict]:
    return pq.read_table(fixture / file).to_pylist()


def write_table(fixture: Path, file: str, table: pa.Table) -> None:
    (fixture / file).write_bytes(TOOL.capture.parquet_bytes(table))


def rehash(fixture: Path) -> None:
    """Make the manifest's row counts, file hashes, and row digest agree with the files."""
    manifest = json.loads((fixture / "manifest.json").read_text())
    tables = {}
    for case in manifest["cases"]:
        for answer in case["rows"]:
            file = f"{case['name']}-{answer}.parquet"
            tables[file] = pq.read_table(fixture / file)
            case["rows"][answer] = tables[file].num_rows
    manifest["sha256"] = oracle_manifest.digests({name: (fixture / name).read_bytes() for name in manifest["sha256"]})
    manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
    (fixture / "manifest.json").write_bytes(oracle_manifest.encode(manifest))


def edit_manifest(change):
    def mutate(fixture):
        manifest = json.loads((fixture / "manifest.json").read_text())
        change(manifest)
        (fixture / "manifest.json").write_text(json.dumps(manifest))
    return mutate


class HabitatCorridorSpecification(unittest.TestCase):
    def assert_rejected_then_restored(self, mutate, pattern: str) -> None:
        """`mutate(fixture)` edits a private copy of the fixture; the check refuses it, then accepts a
        fresh copy."""
        with tempfile.TemporaryDirectory() as directory:
            for attempt in ("mutated", "restored"):
                fixture = Path(directory) / attempt
                shutil.copytree(FIXTURE, fixture)
                if attempt == "mutated":
                    mutate(fixture)
                    with self.assertRaisesRegex((ValueError, FileNotFoundError, SystemExit), pattern):
                        TOOL.check_assets(fixture)
                else:
                    TOOL.check_assets(fixture)

    def test_local_input_models_reject_value_schema_and_metadata_drift(self):
        for layer in TOOL.LOCAL_INPUTS:
            faults = ["value", "geometry", "type", "nullability", "field_metadata", "schema_metadata"]
            if pq.read_table(FIXTURE / f"{layer}.parquet").num_rows > 1:
                faults.append("order")
            for fault in faults:
                def mutate(fixture):
                    path = fixture / f"{layer}.parquet"
                    table = pq.read_table(path)
                    values = table.to_pylist()
                    if fault == "value":
                        values[0][table.column_names[0]] += 100
                        table = pa.Table.from_pylist(values, schema=table.schema)
                    elif fault == "geometry":
                        values[0]["geometry"] = None
                        table = pa.Table.from_pylist(values, schema=table.schema)
                    elif fault == "order":
                        table = pa.Table.from_pylist(values[::-1], schema=table.schema)
                    elif fault == "schema_metadata":
                        table = table.replace_schema_metadata({b"changed": b"metadata"})
                    else:
                        field = table.schema.field(0)
                        if fault == "type":
                            field = field.with_type(pa.int32())
                        elif fault == "nullability":
                            field = field.with_nullable(True)
                        else:
                            field = field.with_metadata({b"changed": b"metadata"})
                        table = table.cast(table.schema.set(0, field))
                    pq.write_table(table, path, compression="NONE")
                    rehash(fixture)
                with self.subTest(layer=layer, fault=fault):
                    self.assert_rejected_then_restored(mutate, "differs in value from the generator")

    def test_retained_input_bytes_stay_authoritative(self):
        def changed_bytes(fixture):
            path = fixture / "waterways.parquet"
            retained = path.read_bytes()
            pq.write_table(pq.read_table(path), path, compression="ZSTD")
            self.assertNotEqual(path.read_bytes(), retained)

        self.assert_rejected_then_restored(changed_bytes, "differs from its recorded sha256")

    def test_retained_answers_pass(self):
        manifest = TOOL.check_assets()
        self.assertEqual([case["name"] for case in manifest["cases"]], [name for name, *_ in TOOL.CASES])
        self.assertEqual({case["name"]: case["controls"] for case in manifest["cases"]},
                         {"default": ["wrong_join", "wrong_area"],
                          "grouped": ["wrong_join", "wrong_area", "wrong_ungrouped"], "no_habitat": []})
        self.assertEqual(set(manifest["input_sha256"]),
                         {f"tests/fixtures/pilot-workflow-inputs/{name}" for name in TOOL.SHARED_INPUTS})
        self.assertLessEqual({*TOOL.SQL_ASSETS, *(f"{layer}.parquet" for layer in TOOL.LOCAL_INPUTS)},
                             set(manifest["sha256"]))

    def test_changed_sql_inputs_and_identity_fail(self):
        def append(name: str, rehashed: bool):
            def mutate(fixture):
                with (fixture / name).open("a") as handle:
                    handle.write("\n-- changed\n")
                if rehashed:
                    rehash(fixture)
            return mutate

        def changed_local_input(fixture):
            path = fixture / "habitat.parquet"
            path.write_bytes(TOOL.capture.parquet_bytes(pq.read_table(path).slice(1)))
            rehash(fixture)

        for name, mutate, pattern in (
                *((f"{sql} edited", append(sql, False), f"{sql} differs from its recorded sha256")
                  for sql in TOOL.SQL_ASSETS),
                *((f"{sql} edited and rehashed", append(sql, True), "capture SQL differs from the generator")
                  for sql in TOOL.SQL_ASSETS),
                ("changed local input", changed_local_input, "habitat.parquet differs in value from the generator"),
                ("shared input", edit_manifest(lambda value: value["input_sha256"].update(
                    {name: "0" * 64 for name in value["input_sha256"]})), "differs from its recorded sha256"),
                ("reference build", edit_manifest(lambda value: value["reference"].__setitem__(
                    "build", value["reference"]["build"] + "x")), "reference identity"),
                ("reference library", edit_manifest(lambda value: value["reference"].__setitem__(
                    "geos", "unpinned")), "reference identity")):
            with self.subTest(change=name):
                self.assert_rejected_then_restored(mutate, pattern)

    def test_missing_unlisted_and_changed_files_fail(self):
        def missing(fixture):
            (fixture / "grouped-summary.parquet").unlink()

        def unlisted(fixture):
            (fixture / "extra-summary.parquet").write_bytes(b"extra")

        def changed_answer(fixture):
            write_table(fixture, "default-impacted.parquet",
                        pq.read_table(fixture / "default-impacted.parquet").slice(1))

        def missing_case(fixture):
            manifest = json.loads((fixture / "manifest.json").read_text())
            manifest["cases"].pop()
            (fixture / "manifest.json").write_text(json.dumps(manifest))

        for name, mutate, pattern in (
                ("missing", missing, "grouped-summary.parquet is unreadable"),
                ("unlisted", unlisted, "extra-summary.parquet.*not recorded"),
                ("changed answer", changed_answer, "default-impacted.parquet differs from its recorded sha256"),
                ("changed case count", edit_manifest(lambda value: value["cases"][0]["rows"].__setitem__(
                    "summary", 99)), "answer row count differs from the manifest"),
                ("missing case", missing_case, r"lacks \[.no_habitat.\]")):
            with self.subTest(kind=name):
                self.assert_rejected_then_restored(mutate, pattern)

    def test_control_equal_to_its_answer_fails(self):
        def equal(case: str, control: str):
            def mutate(fixture):
                summary = pq.read_table(fixture / f"{case}-summary.parquet")
                write_table(fixture, f"{case}-{control}.parquet",
                            pa.Table.from_pylist(summary.to_pylist()[::-1], schema=summary.schema))
                rehash(fixture)
            return mutate

        def same_rows_other_geometry(fixture):
            wrong = rows(fixture, "grouped-wrong_area.parquet")
            summary = rows(fixture, "grouped-summary.parquet")
            changed = [{**row, "geometry": wrong[0]["geometry"]} for row in summary]
            write_table(fixture, "grouped-wrong_area.parquet",
                        pa.Table.from_pylist(changed, schema=pq.read_schema(fixture / "grouped-wrong_area.parquet")))
            rehash(fixture)

        for name, mutate, pattern in (
                ("default wrong_join", equal("default", "wrong_join"), "control wrong_join does not differ"),
                ("grouped wrong_ungrouped", equal("grouped", "wrong_ungrouped"),
                 "control wrong_ungrouped does not differ")):
            with self.subTest(control=name):
                self.assert_rejected_then_restored(mutate, pattern)
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "fixture"
            shutil.copytree(FIXTURE, fixture)
            same_rows_other_geometry(fixture)
            tables = {answer: pq.read_table(fixture / f"grouped-{answer}.parquet")
                      for answer in ("summary", "wrong_area")}
            self.assertNotEqual(TOOL._bag(tables["summary"]), TOOL._bag(tables["wrong_area"]))

    def test_wrong_composition_as_final_answer_fails(self):
        """A coherently rehashed final answer replaced by a causal control fails: a parcel counted
        per habitat and protected-area match, the administrative area summed, or regions merged."""
        def substituted(case: str, control: str):
            def mutate(fixture):
                wrong = pq.read_table(fixture / f"{case}-{control}.parquet")
                for answer in ("summary", "complete"):
                    write_table(fixture, f"{case}-{answer}.parquet", wrong)
                rehash(fixture)
            return mutate

        for case, control in (("default", "wrong_join"), ("grouped", "wrong_join"), ("default", "wrong_area"),
                              ("grouped", "wrong_area"), ("grouped", "wrong_ungrouped")):
            with self.subTest(case=case, control=control):
                self.assert_rejected_then_restored(substituted(case, control),
                                                   f"control {control} does not differ")

    def test_schema_drift_fails(self):
        def retyped(file: str, field: str, kind: pa.DataType):
            def mutate(fixture):
                table = pq.read_table(fixture / file)
                index = table.schema.get_field_index(field)
                column = table.column(field).cast(kind)
                write_table(fixture, file, table.set_column(index, table.schema.field(field).with_type(kind), column))
                rehash(fixture)
            return mutate

        def renamed(fixture):
            table = pq.read_table(fixture / "grouped-summary.parquet")
            write_table(fixture, "grouped-summary.parquet",
                        table.rename_columns(["region", *table.column_names[1:]]))
            rehash(fixture)

        for name, mutate in (
                ("float area as float32", retyped("default-impacted.parquet", "impacted_area", pa.float32())),
                ("text region as int64", retyped("grouped-summary.parquet", "reporting_region", pa.int64())),
                ("renamed column", renamed)):
            with self.subTest(drift=name):
                self.assert_rejected_then_restored(mutate, "schema differs")

    def test_zero_compared_rows_fail(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(TOOL, "_check_case"):
            root = Path(directory)
            shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
            manifest = json.loads((root / "manifest.json").read_text())
            for case in manifest["cases"]:
                for answer in case["rows"]:
                    file = f"{case['name']}-{answer}.parquet"
                    write_table(root, file, pq.read_table(root / file).slice(0, 0))
            rehash(root)
            with self.assertRaisesRegex(ValueError, "compared zero rows"):
                TOOL.check_assets(root)

    def test_check_runs_offline(self):
        with mock.patch("sys.argv", ["habitat_corridor_compliance_file_fixture.py", "check"]):
            TOOL.main()


class PreCommitSelection(unittest.TestCase):
    def test_pilot_habitat_selects_its_fixture_inputs_pin_and_no_tooling(self) -> None:
        selection.assert_fixture_check(self, "pilot-habitat", "tools/habitat_corridor_compliance_file_fixture.py",
                                       "tests/fixtures/pilot-workflows/habitat-corridor-compliance/")


if __name__ == "__main__":
    unittest.main()
