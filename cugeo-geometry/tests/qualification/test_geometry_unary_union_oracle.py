# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Service-independent checks of the retained direct scalar unary-union evidence."""

from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geometry_buffer_oracle as oracle  # noqa: E402


class UnaryUnionOracleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.lines = oracle.SCALAR_FIXTURE.read_text(encoding="utf-8").splitlines()
        self.header = self.lines[0].split("\t")

    def row(self, index: int, **fields: str) -> str:
        cells = self.lines[index].split("\t")
        for field, value in fields.items():
            cells[self.header.index(field)] = value
        cells[-1] = oracle.digest("\t".join(cells[:-1]).encode())
        return "\t".join(cells)

    def refused(self, lines: list[str], reason: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scalar.tsv"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, reason):
                oracle.load_scalar_fixture(path)

    def test_scalar_case_inventory_covers_required_classes(self) -> None:
        cases = oracle.scalar_cases()
        names = {name for name, _, _ in cases}
        self.assertTrue({"null", "polygon-empty", "multipolygon-empty", "ringless-two", "ringless-three",
                         "empty-first", "empty-between", "empty-last", "polygon-ccw",
                         "polygon-cw", "polygon-hole", "polygon-hole-reversed",
                         "polygon-repeated", "singleton-ccw", "singleton-cw",
                         "singleton-hole", "singleton-repeated", "members-forward",
                         "members-reverse", "duplicate", "srid-4326", "xyz", "xym", "xyzm"} <= names)
        oracle.check_union_inventory()

    def test_only_the_offline_check_modes_exist(self) -> None:
        for argv in (["scalar-generate"], ["scalar-check", "--database", "offline_reference"]):
            with self.subTest(argv=argv), mock.patch.object(sys, "argv", ["geometry_buffer_oracle.py", *argv]):
                with self.assertRaises(SystemExit) as error:
                    oracle.main()
                self.assertEqual(error.exception.code, 2)

    def test_record_identity_inventory_and_disposition_guards(self) -> None:
        self.assertEqual(len(oracle.load_scalar_fixture()), len(oracle.scalar_cases()))
        lines = self.lines
        variants = {
            "header": (lines[1:], "header differs"),
            "missing": (lines[:1] + lines[2:], "missing cases"),
            "duplicate": (lines + [lines[1]], "duplicate or extra"),
            "extra": (lines + [self.row(1, name="unlisted")], "duplicate or extra"),
            "empty field": (lines[:1] + [self.row(1, input_wkt="")] + lines[2:], "empty, malformed"),
            "WKT": (lines[:2] + [self.row(2, input_wkt="POLYGON((0 0,1 0,0 0))")] + lines[3:], "input differs"),
            "SRID": (lines[:2] + [self.row(2, input_srid="4326")] + lines[3:], "input differs"),
            "input digest": (lines[:2] + [self.row(2, input_sha256="0" * 64)] + lines[3:], "record identity"),
            "row digest": (lines[:1] + [lines[1].replace("00000", "00001", 1)] + lines[2:], "record identity"),
            "unknown disposition": (lines[:2] + [self.row(2, disposition="unknown")] + lines[3:], "unknown disposition"),
            "bad success state": (lines[:2] + [self.row(2, sqlstate="22023")] + lines[3:], "malformed successful"),
            "bad success message": (lines[:2] + [self.row(2, error_message_hex="626164")] + lines[3:], "malformed successful"),
            "NULL WKB": (lines[:1] + [self.row(1, output_wkb=lines[2].split("\t")[self.header.index("output_wkb")])] + lines[2:], "NULL state differs"),
            "NULL observation": (lines[:1] + [self.row(1, output_type="ST_Polygon")] + lines[2:], "malformed NULL observation"),
            "NULL input": (lines[:1] + [self.row(1, input_wkb=lines[2].split("\t")[self.header.index("input_wkb")])] + lines[2:], "NULL input differs"),
            "domain": (lines[:2] + [self.row(2, output_empty="bad")] + lines[3:], "malformed geometry observation"),
            "malformed hex": (lines[:3] + [self.row(3, output_wkb="not-hex")] + lines[4:], "malformed output_wkb"),
            "unknown output": (lines[:9] + [self.row(9, output_wkb="010100000000000000000000000000000000000000")] + lines[10:], "unexpected EWKB type"),
            "truncated EWKB": (lines[:3] + [self.row(3, input_wkb="010300000001000000")] + lines[4:], "truncated EWKB"),
        }
        for name, (content, reason) in variants.items():
            with self.subTest(name=name):
                self.refused(content, reason)
        with mock.patch.object(oracle, "scalar_cases", return_value=[]):
            with self.assertRaisesRegex(ValueError, "inventory is empty"):
                oracle.load_scalar_fixture()

    def test_typed_ewkb_and_error_rows_are_intrinsically_consistent(self) -> None:
        lines = self.lines
        fields = {"output_type": "ST_MultiPolygon", "output_srid": "4326", "output_zm": "3",
                  "output_members": "5", "output_empty": "t", "output_member_sequences": "other"}
        for field, value in fields.items():
            with self.subTest(field=field):
                self.refused(lines[:9] + [self.row(9, **{field: value})] + lines[10:],
                             "output observation differs from EWKB")
        xy_index = next(i for i, line in enumerate(lines) if line.startswith("polygon-ccw\t"))
        xyzm = next(line for line in lines if line.startswith("xyzm\t"))
        self.refused(lines[:xy_index] + [self.row(xy_index, input_wkb=xyzm.split("\t")[self.header.index("input_wkb")])] + lines[xy_index + 1:],
                     "input EWKB type, axes or SRID")
        srid_index = next(i for i, line in enumerate(lines) if line.startswith("srid-4326\t"))
        singleton = next(line for line in lines if line.startswith("singleton-ccw\t"))
        self.refused(lines[:srid_index] + [self.row(srid_index, input_wkb=singleton.split("\t")[self.header.index("input_wkb")])] + lines[srid_index + 1:],
                     "input EWKB type, axes or SRID")
        multi = next(line for line in lines if line.startswith("members-forward\t"))
        self.refused(lines[:xy_index] + [self.row(xy_index, output_wkb=multi.split("\t")[self.header.index("output_wkb")])] + lines[xy_index + 1:],
                     "output observation differs from EWKB")
        error = {"disposition": "error", "sqlstate": "22023", "error_message_hex": "626164",
                 **{field: "NULL" for field in ("output_wkb", "output_type", "output_empty", "output_srid",
                                                  "output_zm", "output_members", "output_member_sequences")},
                 "output_null": "t"}
        error_lines = lines[:9] + [self.row(9, **error)] + lines[10:]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "error.tsv"
            path.write_text("\n".join(error_lines) + "\n", encoding="utf-8")
            self.assertEqual(len(oracle.load_scalar_fixture(path)), len(oracle.scalar_cases()))
        self.refused(lines[:9] + [self.row(9, **{**error, "output_type": "ST_Polygon"})] + lines[10:],
                     "malformed reference error")
        self.refused(lines[:9] + [self.row(9, **{**error, "error_message_hex": "NULL"})] + lines[10:],
                     "malformed reference error")
        self.refused(lines[:9] + [self.row(9, **{**error, "error_message_hex": "ff"})] + lines[10:],
                     "malformed reference error")
        self.refused(lines[:9] + [self.row(9, **{**error, "output_null": "f"})] + lines[10:],
                     "malformed error NULL state")
        collection = oracle.areal_wkb("010700000001000000010300000000000000")
        self.assertEqual((collection["family"], collection["empty"], collection["members"], collection["sequence"]),
                         (7, True, 0, "-"))

    def test_union_inventory_refuses_changed_wkt(self) -> None:
        changed = oracle.UNION_FIXTURE.read_text(encoding="utf-8").replace("MULTIPOLYGON", "POLYGON", 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "union.tsv"
            path.write_text(changed, encoding="utf-8")
            with mock.patch.object(oracle, "UNION_FIXTURE", path):
                with self.assertRaisesRegex(ValueError, "differs from case inventory"):
                    oracle.check_union_inventory()

    def test_malformed_retained_records_are_refused(self) -> None:
        self.assertTrue(oracle.load_scalar_fixture())
        lines = oracle.SCALAR_FIXTURE.read_text(encoding="utf-8").splitlines()
        header = lines[0].split("\t")

        def changed(field: str, value: str) -> str:
            cells = lines[1].split("\t")
            cells[header.index(field)] = value
            cells[-1] = oracle.digest("\t".join(cells[:-1]).encode())
            return "\t".join(cells)

        variants = {
            "missing": lines[:1] + lines[2:],
            "duplicate": lines + [lines[1]],
            "extra": lines + [changed("name", "unlisted")],
            "empty": lines[:1] + [changed("input_wkt", "")] + lines[2:],
            "malformed": lines[:1] + [changed("output_wkb", "not-hex")] + lines[2:],
            "truncated-wkb": lines[:1] + [changed("input_wkb", "010300000001000000")] + lines[2:],
            "identity": lines[:1] + [changed("input_sha256", "0" * 64)] + lines[2:],
            "disposition": lines[:1] + [changed("disposition", "unknown")] + lines[2:],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scalar.tsv"
            for name, content in variants.items():
                with self.subTest(name=name):
                    path.write_text("\n".join(content) + "\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        oracle.load_scalar_fixture(path)
            path.write_text("\n".join(lines), encoding="utf-8")
            with self.assertRaises(ValueError):
                oracle.load_scalar_fixture(path)
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                oracle.load_scalar_fixture(path)


class ScalarSupplementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.retained = oracle.load_scalar_fixture()
        self.cases = [(row["name"], row["input_wkt"], int(row["input_srid"]))
                      for row in self.retained[:2]]

    def row(self, source: dict[str, str], **changes: str) -> str:
        row = source | changes
        fields = [row[field] for field in oracle.SCALAR_FIELDS[:-1]]
        return "\t".join([*fields, oracle.digest("\t".join(fields).encode())])

    def write(self, path: Path, rows: list[str]) -> None:
        path.write_text("\t".join(oracle.SCALAR_FIELDS) + "\n" +
                        "\n".join(rows) + "\n", encoding="utf-8")

    def test_stored_scalar_bytes_reject_a_rehashed_valid_change(self) -> None:
        """A record edited consistently (its digest recomputed) still differs from the sha256 the
        scalar manifest records, so `scalar-check` refuses it; the unedited copy passes."""
        with tempfile.TemporaryDirectory(dir=oracle.ROOT) as directory:
            root = Path(directory)
            names = ("SCALAR_FIXTURE", "SCALAR_SUPPLEMENT_FIXTURE", "SCALAR_DIVERGENCE_FIXTURE",
                     "SCALAR_MANIFEST")
            for name in names:
                shutil.copyfile(getattr(oracle, name), root / getattr(oracle, name).name)
            paths = {name: root / getattr(oracle, name).name for name in names}
            with mock.patch.multiple(oracle, **paths), \
                    mock.patch.object(sys, "argv", ["geometry_buffer_oracle.py", "scalar-check"]):
                self.assertEqual(oracle.main(), 0)
                cases = {"SCALAR_FIXTURE": oracle.scalar_cases(),
                         "SCALAR_SUPPLEMENT_FIXTURE": oracle.scalar_supplement_cases(),
                         "SCALAR_DIVERGENCE_FIXTURE": oracle.divergence_cases()}
                for name in cases:
                    with self.subTest(fixture=name):
                        path = paths[name]
                        original = path.read_bytes()
                        records = oracle._load_scalar_records(path, cases[name])
                        answer = next(row for row in records if row["disposition"] == "ok")
                        lines = original.decode().splitlines()
                        index = next(i for i, line in enumerate(lines) if line.split("\t")[0] == answer["name"])
                        lines[index] = self.row(answer, output_member_sequences=answer["output_member_sequences"] + "0"
                                                if answer["output_member_sequences"] != "NULL" else "1")
                        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                        with contextlib.redirect_stderr(io.StringIO()) as stderr:
                            self.assertEqual(oracle.check(
                                oracle.SCALAR_MANIFEST, oracle.GENERATOR,
                                {paths[n]: c for n, c in cases.items()},
                                oracle.scalar_capture_sql), 1)
                        self.assertIn("sha256", stderr.getvalue())
                        path.write_bytes(original)
                self.assertEqual(oracle.main(), 0)

    def test_cross_file_names_and_inputs_are_unique(self) -> None:
        retained = self.retained[0]
        novel = oracle.SCALAR_SUPPLEMENT_CASES[0]
        for cases in [[(retained["name"], novel[1], novel[2])],
                      [(novel[0], retained["input_wkt"], int(retained["input_srid"]))],
                      [novel, novel], [("one", novel[1], 0), ("two", novel[1], 0)]]:
            with self.subTest(cases=cases), mock.patch.object(oracle, "SCALAR_SUPPLEMENT_CASES", cases):
                with self.assertRaisesRegex(ValueError, "collision"):
                    oracle.scalar_supplement_cases()
        self.assertTrue(oracle.scalar_supplement_cases())

    def test_supplement_is_complete_and_strict(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "supplement.tsv"
            self.write(path, [self.row(self.retained[0])])
            with mock.patch.object(oracle, "scalar_supplement_cases", return_value=self.cases):
                with self.assertRaisesRegex(ValueError, "missing cases"):
                    oracle.load_scalar_supplement(path)
                self.write(path, [self.row(row) for row in self.retained[:2]])
                self.assertEqual(len(oracle.load_scalar_supplement(path)), len(self.cases))
                for rows in [[], [self.row(self.retained[0])] * 2]:
                    self.write(path, rows)
                    with self.assertRaises(ValueError):
                        oracle.load_scalar_supplement(path)
                self.write(path, [self.row(row) for row in self.retained[:2]])
                path.write_bytes(path.read_bytes().removesuffix(b"\n"))
                with self.assertRaisesRegex(ValueError, "truncated"):
                    oracle.load_scalar_supplement(path)
            self.assertEqual(len(oracle.load_scalar_supplement()), len(oracle.scalar_supplement_cases()))


if __name__ == "__main__":
    unittest.main()
