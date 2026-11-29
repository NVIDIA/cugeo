# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier service-free checks of the retained vegetation-corridor answers."""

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
SPEC = importlib.util.spec_from_file_location("vegetation_corridor_file_fixture",
                                              ROOT / "tools/vegetation_corridor_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pre_commit_selection as selection  # noqa: E402
ANSWERS_SHA256 = "f5476c7b3d481b18bb8fa23f5a2e6c672daec53639da8a2633a299a9ce19df8b"


def rows(root: Path, case: str, answer: str) -> list[dict]:
    return pq.read_table(root / f"{case}-{answer}.parquet").to_pylist()


def write_rows(root: Path, case: str, answer: str, values: list[dict]) -> None:
    path = root / f"{case}-{answer}.parquet"
    path.write_bytes(TOOL.capture.parquet_bytes(
        pa.Table.from_pylist(values, schema=pq.read_schema(path))))


def rehash(root: Path) -> None:
    """Make every recorded count, file hash, and row digest agree with the files in
    `root`."""
    manifest = json.loads((root / "manifest.json").read_text())
    tables = {}
    for case in manifest["cases"]:
        for answer in TOOL.ANSWERS:
            file = f"{case['name']}-{answer}.parquet"
            tables[file] = pq.read_table(root / file)
            case["rows"][answer] = tables[file].num_rows
    manifest["sha256"] = oracle_manifest.digests({name: (root / name).read_bytes() for name in manifest["sha256"]})
    manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
    (root / "manifest.json").write_bytes(oracle_manifest.encode(manifest))


def answer_digest(root: Path) -> str:
    return TOOL.capture.answer_digest({f"{case}-{answer}.parquet": pq.read_table(root / f"{case}-{answer}.parquet")
                                       for case, *_ in TOOL.CASES for answer in TOOL.ANSWERS})


class VegetationCorridorSpecification(unittest.TestCase):
    def assert_retained(self, root: Path) -> None:
        TOOL.check_assets(root)
        self.assertEqual(answer_digest(root), ANSWERS_SHA256)

    def test_retained_answers_cover_every_declared_case(self):
        manifest = TOOL.check_assets()
        self.assertEqual([case["name"] for case in manifest["cases"]], [name for name, *_ in TOOL.CASES])
        default = next(case for case in manifest["cases"] if case["name"] == "default")
        self.assertFalse(default["declared_empty"])
        self.assertTrue(all(default["rows"][answer] for answer in TOOL.ANSWERS))
        self.assertTrue(all(case["declared_empty"] and case["rows"]["complete"] == 0
                            for case in manifest["cases"] if case["name"] != "default"))

    def test_relations_between_stored_answers_fail_and_restoration_passes(self):
        def control_equals_answer(control, answer):
            def mutate(root):
                columns = pq.read_schema(root / f"default-{control}.parquet").names
                write_rows(root, "default", control,
                           [{column: row[column] for column in columns} for row in rows(root, "default", answer)])
            return mutate

        def forms_disagree(root):
            write_rows(root, "default", "complete", rows(root, "default", "complete")[1:])

        def declared_empty(root):
            write_rows(root, "default", "clipped", [])
            write_rows(root, "default", "complete", [])

        mutations = {f"{control}_equals_{answer}": control_equals_answer(control, answer)
                     for control, answer in TOOL.CONTROLLED.items()}
        mutations.update(forms_disagree=forms_disagree, declared_empty=declared_empty)
        for kind, mutate in mutations.items():
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                mutate(root)
                rehash(root)
                with self.assertRaises(ValueError):
                    TOOL.check_assets(root)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                TOOL.check_assets(root)

    def test_rehashed_wrong_answers_fail_the_independent_pin(self):
        def pole_once(root):
            once = {}
            for row in rows(root, "default", "pole_join"):
                once.setdefault(row["pole_id"], row)
            write_rows(root, "default", "pole_join", list(once.values()))

        def unrepaired(root):
            for answer in ("clipped", "complete"):
                write_rows(root, "default", answer, rows(root, "default", "wrong_unrepaired"))

        def fragment_moved(root):
            for answer in ("clipped", "complete"):
                values = rows(root, "default", answer)
                values[0]["geometry"], values[1]["geometry"] = values[1]["geometry"], values[0]["geometry"]
                write_rows(root, "default", answer, values)

        self.assert_retained(FIXTURE)
        for kind, mutate in (("pole_once", pole_once), ("unrepaired", unrepaired),
                             ("fragment_moved", fragment_moved)):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                mutate(root)
                rehash(root)
                with self.assertRaises((ValueError, AssertionError)):
                    self.assert_retained(root)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                self.assert_retained(root)

    def test_zero_compared_rows_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
            for case, *_ in TOOL.CASES:
                for answer in TOOL.ANSWERS:
                    write_rows(root, case, answer, [])
            manifest = json.loads((root / "manifest.json").read_text())
            for case in manifest["cases"]:
                case["declared_empty"] = True
            (root / "manifest.json").write_text(json.dumps(manifest))
            rehash(root)
            cases = tuple((name, lines, True) for name, lines, _ in TOOL.CASES)
            with mock.patch.object(TOOL, "CASES", cases), \
                    self.assertRaisesRegex(ValueError, "zero compared"):
                TOOL.check_assets(root)
            shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
            TOOL.check_assets(root)

    def test_answer_schema_drift_fails_with_rows_and_hashes_coherent(self):
        def retyped(field):
            return pa.field(field.name, pa.int64(), nullable=field.nullable) if field.name == "veg_class" else field

        def metadata_dropped(schema):
            return schema.remove_metadata()

        for kind, change in (("type", lambda schema: pa.schema([retyped(f) for f in schema],
                                                                 metadata=schema.metadata)),
                             ("metadata", metadata_dropped)):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                path = root / "default-vegetation.parquet"
                table = pq.read_table(path)
                path.write_bytes(TOOL.capture.parquet_bytes(table.cast(change(table.schema))))
                rehash(root)
                with self.assertRaisesRegex(ValueError, "answer schema or count differs"):
                    TOOL.check_assets(root)

    def test_answer_file_bytes_change_fails_with_rows_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
            path = root / "default-vegetation.parquet"
            table = pq.read_table(path)
            pq.write_table(table, path, compression="zstd")
            self.assertEqual(pq.read_table(path).to_pylist(), table.to_pylist())
            with self.assertRaisesRegex(ValueError, "default-vegetation.parquet differs from its recorded sha256"):
                TOOL.check_assets(root)

    def test_missing_extra_and_stale_assets_fail(self):
        def stale_sql(root):
            path = root / "complete.sql"
            path.write_text(path.read_text().replace("WHERE NOT ST_IsEmpty(geom)", "WHERE true"))

        def manifest(change):
            def edit(root):
                path = root / "manifest.json"
                value = json.loads(path.read_text())
                change(value)
                path.write_text(json.dumps(value))
            return edit

        def stale_sql_rehashed(root):
            stale_sql(root)
            rehash(root)

        mutations = {
            "missing": lambda root: (root / "default-pole_join.parquet").unlink(),
            "extra": lambda root: (root / "default-unused.parquet").write_bytes(b"extra"),
            "stale_sql": stale_sql,
            "stale_sql_rehashed": stale_sql_rehashed,
            "input": lambda root: (root / "poles.parquet").write_bytes(TOOL.capture.parquet_bytes(
                pa.Table.from_pylist(TOOL.input_rows()["poles.parquet"][1:],
                                     schema=TOOL.input_schema("poles")))),
            "rows_digest": manifest(lambda value: value.__setitem__("rows_sha256", "0" * 64)),
            "parameter": manifest(lambda value: value["parameters"].__setitem__("centroid_radius", 2.0)),
            "case_empty": manifest(lambda value: value["cases"][0].__setitem__("declared_empty", True)),
            "case_rows": manifest(lambda value: value["cases"][0]["rows"].__setitem__("pole_join", 5)),
            "reference": manifest(lambda value: value["reference"].__setitem__("geos", "unpinned")),
            "donor": manifest(lambda value: value["donor"].__setitem__("revision", "0" * 40)),
            "shared_input": manifest(lambda value: value["input_sha256"].update(
                {name: "0" * 64 for name in value["input_sha256"]})),
        }
        for kind, mutate in mutations.items():
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                mutate(root)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    TOOL.check_assets(root)

    def test_authored_sql_edit_fails_on_the_capture_digest_with_every_file_hash_coherent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
            path = root / "complete.sql"
            path.write_text(path.read_text().replace("WHERE NOT ST_IsEmpty(geom)", "WHERE true"))
            rehash(root)
            with self.assertRaisesRegex(ValueError, "the capture SQL differs from the generator"):
                TOOL.check_assets(root)


class PreCommitSelection(unittest.TestCase):
    def test_pilot_vegetation_corridor_selects_its_fixture_inputs_pin_and_no_tooling(self) -> None:
        selection.assert_fixture_check(self, "pilot-vegetation-corridor", "tools/vegetation_corridor_file_fixture.py",
                                       "tests/fixtures/pilot-workflows/vegetation-corridor/")


if __name__ == "__main__":
    unittest.main()
