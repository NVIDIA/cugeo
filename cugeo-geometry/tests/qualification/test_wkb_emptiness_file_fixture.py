# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier CPU checks of raw capture identity, schemas, outcomes and occurrences."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import wkb_emptiness_file_fixture as fixture  # noqa: E402

ASSETS = fixture.FIXTURE


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "capture"
        shutil.copytree(ASSETS, self.path)
        self.enterContext(mock.patch.object(fixture, "FIXTURE", self.path))
        fixture.check_capture()

    def write(self, name, value):
        data = (value if isinstance(value, bytes) else fixture.oracle_manifest.encode(value) if name == "manifest.json"
                else (json.dumps(value) + "\n").encode())
        (self.path / name).write_bytes(data)
        if name != "manifest.json":
            manifest = self.read("manifest.json")
            manifest["sha256"][name] = hashlib.sha256(data).hexdigest()
            self.write("manifest.json", manifest)

    def read(self, name):
        return json.loads((self.path / name).read_bytes())

    def reject(self, edit, error=None, match=None):
        shutil.rmtree(self.path)
        shutil.copytree(ASSETS, self.path)
        fixture.check_capture()
        edit()
        with self.assertRaises(error or (SystemExit, KeyError, ValueError, FileNotFoundError)) as raised:
            fixture.check_capture()
        if match is not None:
            self.assertRegex(str(raised.exception), match)

    def records_edit(self, edit):
        records = self.read("transport-records.json")
        edit(records)
        self.write("transport-records.json", records)

    def manifest_edit(self, edit):
        manifest = self.read("manifest.json")
        edit(manifest)
        self.write("manifest.json", manifest)

    @staticmethod
    def change_cell(records, name, column, value):
        record = next(record for record in records if record["name"] == name)
        record["rows"][0][column] = value

    def test_import_order_is_offline(self):
        code = ("import region_pair_families_file_fixture; import wkb_emptiness_file_fixture as fixture; "
                "fixture.check_capture()")
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT / "tools",
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_complete_source_inputs_and_records(self):
        inputs = fixture.transport_inputs()
        self.assertEqual([(i, raw) for i, raw in inputs.values() if i in dict(fixture.GEOMS)], fixture.GEOMS)
        self.assertEqual([r["name"] for r in self.read("transport-records.json")], list(fixture.transport_cases()))

    def test_zero_and_all_null_keep_schema_and_domain(self):
        records = {r["name"]: r for r in self.read("transport-records.json")}
        self.assertEqual(records["zero-result"]["rows"], [])
        self.assertTrue(records["zero-result"]["schema"])
        rows = records["all-null"]["rows"]
        self.assertEqual([int(row[1]) for row in rows], fixture.SELECTIONS["all-null"])
        self.assertTrue(rows)
        self.assertTrue(all(row[2] is None and row[3] == "t" for row in rows))

    def test_missing_extra_and_stale_payloads(self):
        for name in fixture._payload_names():
            with self.subTest(payload=name):
                self.reject(lambda: (self.path / name).unlink())
        self.reject(lambda: (self.path / "extra").write_bytes(b"extra"))
        self.reject(lambda: (self.path / "transport.sql").write_bytes(b"stale"))
        self.reject(lambda: self.manifest_edit(lambda m: m["sha256"].pop("transport.sql")))

    def test_missing_and_changed_identity(self):
        for key in ("producer", "inputs", "queries", "outcomes"):
            with self.subTest(field=key):
                self.reject(lambda: self.manifest_edit(lambda m: m["provenance"].pop(key)))
        self.reject(lambda: self.manifest_edit(lambda m: m.pop("reference")), match="reference identity")
        self.reject(lambda: self.manifest_edit(lambda m: m["reference"].update(geos="drift")),
                    match="reference identity")
        self.reject(lambda: self.manifest_edit(lambda m: m["reference"].update(build="other")),
                    match="reference identity")
        self.reject(lambda: self.manifest_edit(lambda m: m["associations"].clear()))
        self.reject(lambda: self.manifest_edit(lambda m: m["provenance"]["producer"].update(python=1)))

    def test_manifest_and_record_completeness(self):
        self.manifest_edit(lambda m: m["provenance"]["producer"].update(python="alternate build"))
        fixture.check_capture()
        for field, value in (("streams", 1), ("ordered", 0)):
            with self.subTest(field=field):
                self.reject(lambda: self.manifest_edit(lambda m: m["cases"][0].update({field: value})),
                            match="manifest cases differ")
        self.reject(lambda: self.manifest_edit(lambda m: m["transport_cases"].clear()))
        self.reject(lambda: self.manifest_edit(lambda m: m["transport_cases"][0].update(ids=[])))
        self.reject(lambda: self.records_edit(lambda records: records.pop()))
        self.reject(lambda: self.records_edit(lambda records: records.clear()))

    def test_unknown_missing_and_contradictory_outcomes(self):
        for fields in ({"outcome": "unknown"}, {"outcome": "reference_error"}, {"sqlstate": "XX000"},
                       {"message": "unexpected"}, {"schema": []}, {"rows": []}, {"ids": []}, {"sql": ""}):
            with self.subTest(fields=fields):
                self.reject(lambda: self.records_edit(lambda records: records[0].update(fields)))
        self.reject(lambda: self.records_edit(lambda records: records[0].pop("outcome")))
        for fields in ({"sqlstate": "00000"}, {"sqlstate": "bad"}, {"message": ""}, {"rows": [["bad"]]}):
            self.reject(lambda: self.records_edit(lambda records: next(
                r for r in records if r["name"] in fixture.TRANSPORT_ERRORS).update(fields)))

    def test_rehashed_occurrence_and_typed_cell_corruption(self):
        for column, value in ((0, "9"), (1, "99"), (2, "00"), (3, "f"), (4, "unknown"), (9, None)):
            with self.subTest(column=column):
                name = "original-1" if column == 9 else "all-null"
                self.reject(lambda: self.records_edit(lambda records: self.change_cell(records, name, column, value)))
        for name, column, value, error, match in (
            ("original-1", 4, "x", SystemExit, "untyped empty cell"),
            ("original-1", 7, "x", ValueError, "invalid literal"),
            ("original-1", 14, "{", json.JSONDecodeError, "Expecting"),
            ("all-null", 5, "ST_Point", SystemExit, "NULL geometry carries reference fields"),
            ("original-1", 9, "", SystemExit, "missing canonical geometry bytes"),
        ):
            with self.subTest(guard=match):
                self.reject(lambda: self.records_edit(lambda records: self.change_cell(records, name, column, value)),
                            error, match)
        for action in (lambda rows: rows.pop(), lambda rows: rows.reverse(), lambda rows: rows.append(rows[0])):
            self.reject(lambda: self.records_edit(lambda records: action(next(
                r for r in records if r["name"] == "selected-reordered-duplicates")["rows"])))

    def test_rehashed_input_schema_and_bytes_corruption(self):
        table = fixture.transport_table()
        for edited in (table.rename_columns(["wrong", "id", "raw"]), table.slice(1),
                       table.set_column(2, "raw", pa.array([None] * table.num_rows, type=pa.binary()))):
            sink = pa.BufferOutputStream()
            pq.write_table(edited, sink, compression="NONE")
            self.reject(lambda: self.write("transport-inputs.parquet", sink.getvalue().to_pybytes()))

    def test_original_input_models_and_recorded_hashes_are_independent_of_writer(self):
        for file in fixture.FILES:
            shutil.rmtree(self.path)
            shutil.copytree(ASSETS, self.path)
            table = pq.read_table(ASSETS / file)
            fields = list(table.schema)
            fields[0] = fields[0].with_metadata({b"changed": b"field"})
            nonnullable = list(table.schema)
            nonnullable[0] = nonnullable[0].with_nullable(not nonnullable[0].nullable)
            edits = {
                "wkb": table.set_column(1, table.schema.field(1), pa.array([None] * table.num_rows, type=pa.binary())),
                "order": table.take(list(reversed(range(table.num_rows)))),
                "type": table.set_column(0, table.column_names[0], table.column(0).cast(pa.int32())),
                "nullability": table.cast(pa.schema(nonnullable, metadata=table.schema.metadata)),
                "field_metadata": table.cast(pa.schema(fields, metadata=table.schema.metadata)),
                "schema_metadata": table.replace_schema_metadata({b"changed": b"schema"}),
            }
            sink = pa.BufferOutputStream()
            pq.write_table(table, sink, compression="zstd")
            live = sink.getvalue().to_pybytes()
            self.assertNotEqual(live, (ASSETS / file).read_bytes())
            self.write(file, live)
            fixture.check_capture()
            self.reject(lambda: (self.path / file).write_bytes(live), fixture.oracle_manifest.StoredOracleError,
                        "differs from its recorded sha256")
            for name, edited in edits.items():
                with self.subTest(file=file, change=name):
                    sink = pa.BufferOutputStream()
                    pq.write_table(edited, sink, compression="NONE")
                    self.reject(lambda: self.write(file, sink.getvalue().to_pybytes()),
                                fixture.oracle_manifest.StoredOracleError, "differs in value from the generator")

    def test_rehashed_sql_and_original_input_corruption(self):
        for name in ("transport.sql", *(f"{name}.sql" for name in fixture.CASES), *fixture.FILES):
            with self.subTest(payload=name):
                self.reject(lambda: self.write(name, b"changed"))


if __name__ == "__main__":
    unittest.main()
