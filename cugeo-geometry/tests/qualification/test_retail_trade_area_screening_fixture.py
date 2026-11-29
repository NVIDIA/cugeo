# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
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
SPEC = importlib.util.spec_from_file_location("retail_trade_area_screening_file_fixture",
                                              ROOT / "tools/retail_trade_area_screening_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pre_commit_selection as selection  # noqa: E402


def rehash(fixture: Path) -> None:
    """Make the manifest's answer hashes, counts and row digest agree with the stored files,
    as a coherent regeneration would."""
    manifest = json.loads((fixture / "manifest.json").read_text())
    tables = {}
    for case, (_, _, _, controls) in zip(manifest["cases"], TOOL.CASES):
        for answer in TOOL.case_answers(controls):
            file = f"{case['name']}-{answer}.parquet"
            tables[file] = pq.read_table(fixture / file)
            case["rows"][answer] = tables[file].num_rows
    manifest["sha256"] = {name: TOOL.oracle_manifest.digest((fixture / name).read_bytes())
                          for name in manifest["sha256"]}
    manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
    (fixture / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))


def manifest_edit(fixture: Path, change) -> None:
    path = fixture / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_bytes(TOOL.oracle_manifest.encode(manifest))


@contextlib.contextmanager
def private_checkout():
    """A copy of the fixture and of its shared inputs, with the tool and oracle_manifest reading it as
    the checkout; yields its root."""
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name in manifest["input_sha256"]:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, root / name)
        fixture = root / TOOL.FIXTURE_NAME
        shutil.copytree(FIXTURE, fixture, dirs_exist_ok=True)
        with mock.patch.object(TOOL, "FIXTURE", fixture), mock.patch.object(TOOL.oracle_manifest, "ROOT", root):
            yield root


def restore(root: Path) -> None:
    fixture = root / TOOL.FIXTURE_NAME
    for path in fixture.iterdir():
        path.unlink()
    shutil.copytree(FIXTURE, fixture, dirs_exist_ok=True)
    for name in json.loads((FIXTURE / "manifest.json").read_text())["input_sha256"]:
        shutil.copyfile(ROOT / name, root / name)


def append(path: Path, data: bytes) -> None:
    path.write_bytes(path.read_bytes() + data)


class RetailSpecification(unittest.TestCase):
    def assert_fails_then_restores(self, kind: str, mutate, refusal: str) -> None:
        with self.subTest(kind=kind), private_checkout() as root:
            fixture = root / TOOL.FIXTURE_NAME
            TOOL.check_assets(fixture)
            mutate(root, fixture)
            with self.assertRaises((ValueError, SystemExit)) as raised:
                TOOL.check_assets(fixture)
            self.assertRegex(str(raised.exception), refusal)
            restore(root)
            TOOL.check_assets(fixture)

    def test_local_input_models_reject_value_schema_and_metadata_drift(self):
        for layer in TOOL.input_rows():
            faults = ["value", "geometry", "type", "nullability", "field_metadata", "schema_metadata"]
            if pq.read_table(FIXTURE / f"{layer}.parquet").num_rows > 1:
                faults.append("order")
            for fault in faults:
                def mutate(repo, fixture):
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
                    self.assert_fails_then_restores(f"{layer}-{fault}", mutate, "differs in value from the generator")

    def test_retained_input_bytes_stay_authoritative(self):
        def changed_bytes(repo, fixture):
            path = fixture / "parcels.parquet"
            retained = path.read_bytes()
            pq.write_table(pq.read_table(path), path, compression="ZSTD")
            self.assertNotEqual(path.read_bytes(), retained)

        self.assert_fails_then_restores("input bytes", changed_bytes, "differs from its recorded sha256")

    def test_retained_cases_and_controls(self):
        manifest = TOOL.check_assets()
        self.assertEqual([case["name"] for case in manifest["cases"]], [name for name, *_ in TOOL.CASES])
        rows = {case["name"]: case["rows"] for case in manifest["cases"]}
        self.assertNotEqual(rows["default"]["trade_areas"], 0)
        self.assertEqual(rows["all_excluded"]["trade_areas"], 0)
        self.assertTrue(any(controls for *_, controls in TOOL.CASES))

    def test_capture_input_changes_fail(self):
        """A change to a case's SQL, its inputs or the reference identity, without regeneration, fails."""
        sql = lambda name: lambda root, fixture: append(fixture / name, b"\n")
        stored = "^stored files: {} differs from its recorded sha256"
        shared = "tests/fixtures/pilot-workflow-inputs/transit.parquet"
        edits = {
            "complete_sql": (sql("complete.sql"), stored.format("complete.sql")),
            "staged_sql": (sql("staged.sql"), stored.format("staged.sql")),
            "control_sql": (sql("wrong_semijoin.sql"), stored.format("wrong_semijoin.sql")),
            "pin": (lambda root, fixture: manifest_edit(
                fixture, lambda m: m["reference"].__setitem__("postgis", "0.0.0")),
                "^reference identity: the capture differs from the pin: postgis: "),
            "input": (lambda root, fixture: shutil.copyfile(fixture / "pois_no_competitors.parquet",
                                                            fixture / "pois.parquet"),
                      stored.format("pois.parquet")),
            "shared_input": (lambda root, fixture: append(root / shared, b"\0"), stored.format(shared)),
            "parameter": (lambda root, fixture: manifest_edit(
                fixture, lambda m: m["parameters"].__setitem__("road_frontage_distance", 46.0)),
                "^retail provenance or parameter contract differs"),
        }
        for kind, (edit, refusal) in edits.items():
            self.assert_fails_then_restores(kind, edit, refusal)

    def test_missing_unlisted_and_changed_files_fail(self):
        edits = {
            "missing": (lambda root, fixture: (fixture / "default-trade_areas.parquet").unlink(),
                        "^stored files: default-trade_areas.parquet is unreadable"),
            "unlisted": (lambda root, fixture: (fixture / "unused.parquet").write_bytes(b"extra"),
                         "^stored files: \\['unused.parquet'\\] are under the fixture directory but not recorded"),
            "unlisted_control": (lambda root, fixture: shutil.copyfile(
                fixture / "default-wrong_semijoin.parquet", fixture / "all_excluded-wrong_semijoin.parquet"),
                "^stored files: \\['all_excluded-wrong_semijoin.parquet'\\] are under the fixture directory"),
            "file_hash": (lambda root, fixture: pq.write_table(
                pq.read_table(fixture / "default-safe_sites.parquet"),
                fixture / "default-safe_sites.parquet", compression="zstd"),
                "^stored files: default-safe_sites.parquet differs from its recorded sha256"),
            "rows_digest": (lambda root, fixture: manifest_edit(
                fixture, lambda m: m.__setitem__("rows_sha256", "0" * 64)),
                "^retail answer rows differ from pinned PostGIS"),
            "case_rows": (lambda root, fixture: manifest_edit(
                fixture, lambda m: m["cases"][0]["rows"].__setitem__("trade_areas", 0)),
                "^default-trade_areas.parquet: answer schema, NULL or count differs"),
            "case_controls": (lambda root, fixture: manifest_edit(
                fixture, lambda m: m["cases"][2].__setitem__("controls", list(TOOL.CONTROLS))),
                "^retail case contract differs"),
            "case_removed": (lambda root, fixture: manifest_edit(fixture, lambda m: m["cases"].pop()),
                             "cases: the manifest lacks \\['all_excluded'\\]"),
        }
        for kind, (edit, refusal) in edits.items():
            self.assert_fails_then_restores(kind, edit, refusal)

    def test_control_equal_to_its_answer_fails(self):
        """A wrong composition stored as the final answer's rows, coherently rehashed, controls nothing."""
        for case, _, _, controls in TOOL.CASES:
            for control in controls:
                def mutate(root, fixture, case=case, control=control):
                    shutil.copyfile(fixture / f"{case}-trade_areas.parquet", fixture / f"{case}-{control}.parquet")
                    rehash(fixture)
                self.assert_fails_then_restores(f"{case}-{control}", mutate,
                                                f"^{case}: {control} equals the final answer")

    def test_schema_drift_fails(self):
        """An answer whose column names or Arrow types differ from its stage's, coherently rehashed, fails."""
        def retyped(answer, field, kind):
            def mutate(root, fixture):
                path = fixture / f"default-{answer}.parquet"
                table = pq.read_table(path)
                index = table.schema.get_field_index(field)
                schema = table.schema.set(index, pa.field(field, kind, nullable=False))
                pq.write_table(table.cast(schema), path, compression="NONE")
                rehash(fixture)
            return mutate

        def renamed(root, fixture):
            path = fixture / "default-safe_sites.parquet"
            table = pq.read_table(path)
            pq.write_table(table.rename_columns(["parcel_id", "zone", "geometry"]).replace_schema_metadata(
                table.schema.metadata), path, compression="NONE")
            rehash(fixture)

        drifts = {"zoning_int32": retyped("safe_sites", "zoning", pa.int32()),
                  "submarket_int64": retyped("trade_areas", "submarket", pa.int64()),
                  "control_count_int32": retyped("wrong_antijoin", "parcel_count", pa.int32()),
                  "renamed": renamed}
        for kind, mutate in drifts.items():
            self.assert_fails_then_restores(kind, mutate, "^default-[a-z_]+.parquet: answer schema")

    def test_sql_parameter_authority(self):
        for name in ("complete.sql", "staged.sql"):
            for old, new in (("120.0", "121.0"), ("45.0", "44.0"), ("quad_segs=8", "quad_segs=16"),
                             ("IN (0, 1, 2)", "IN (0, 1)"), ("poi_type = 1", "poi_type = 2"),
                             ("/ 250)::text AS", "/ 100)::text AS")):
                with self.subTest(name=name, replacement=new), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    sql = (FIXTURE / name).read_text()
                    self.assertEqual(sql.count(old), 1 if old != "quad_segs=8" else 3)
                    (root / name).write_text(sql.replace(old, new, 1))
                    with self.assertRaisesRegex(ValueError, "parameter authority"):
                        TOOL.sql_asset(name, root)

    def test_check_runs_offline(self):
        with mock.patch("sys.argv", ["retail_trade_area_screening_file_fixture.py", "check"]):
            TOOL.main()


class PreCommitSelection(unittest.TestCase):
    def test_pilot_retail_selects_its_fixture_inputs_pin_and_no_tooling(self) -> None:
        selection.assert_fixture_check(self, "pilot-retail", "tools/retail_trade_area_screening_file_fixture.py",
                                       "tests/fixtures/pilot-workflows/retail-trade-area-screening/")


if __name__ == "__main__":
    unittest.main()
