# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier service-free checks of the retained redevelopment screening answers."""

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
SPEC = importlib.util.spec_from_file_location("redevelopment_screening_file_fixture",
                                              ROOT / "tools/redevelopment_screening_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE
FIXTURE_NAME = FIXTURE.relative_to(ROOT).as_posix()
CASE = "mixed_zones"
# Row digest of the retained SQL oracle answers; a coherent rewrite of the fixture cannot move it.
ANSWERS_SHA256 = "fe22e05b2bbdccdaa1e5e7f079452c2189f6edc48ac43d1af149fd649423f893"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pre_commit_selection as selection  # noqa: E402


class Mirror:
    """A copy of the fixture and its shared inputs under a temporary root that oracle_manifest
    reads, so a mutation never touches the checkout."""

    def __enter__(self) -> Path:
        self._directory = tempfile.TemporaryDirectory()
        root = Path(self._directory.name)
        manifest = json.loads((FIXTURE / "manifest.json").read_text())
        for name in manifest["input_sha256"]:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, root / name)
        shutil.copytree(FIXTURE, root / FIXTURE_NAME, dirs_exist_ok=True)
        self._patch = mock.patch.object(TOOL.oracle_manifest, "ROOT", root)
        self._patch.start()
        return root

    def __exit__(self, *exc) -> None:
        self._patch.stop()
        self._directory.cleanup()


def rehash(fixture: Path) -> None:
    """Rewrites the manifest's row counts, asset hashes and row digest to match `fixture`."""
    manifest = json.loads((fixture / "manifest.json").read_text())
    tables = {}
    for case in manifest["cases"]:
        for answer in TOOL.answers(case["controls"]):
            file = f"{case['name']}-{answer}.parquet"
            table = pq.read_table(fixture / file)
            tables[file] = table
            case["rows"][answer] = table.num_rows
    manifest["sha256"] = {name: TOOL.oracle_manifest.digest((fixture / name).read_bytes())
                          for name in manifest["sha256"]}
    manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
    (fixture / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))


def write_rows(fixture: Path, case: str, answer: str, values: list[dict], schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pylist(values, schema=schema), fixture / f"{case}-{answer}.parquet",
                   compression="NONE")


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) >= 1, (path, old)
    path.write_text(text.replace(old, new, 1))


class RedevelopmentScreeningSpecification(unittest.TestCase):
    def assert_fails_then_restores(self, mutate, message: str) -> None:
        """`mutate(mirror_root, fixture)` returns the mirror-relative names it changed; the
        offline check fails with `message`, then passes once those files are restored."""
        with Mirror() as root:
            fixture = root / FIXTURE_NAME
            TOOL.check_assets(fixture)
            changed = mutate(root, fixture)
            with self.assertRaisesRegex(ValueError, message):
                TOOL.check_assets(fixture)
            for name in changed:
                path = root / name
                if (ROOT / name).exists():
                    shutil.copyfile(ROOT / name, path)
                else:
                    path.unlink()
            TOOL.check_assets(fixture)

    def test_local_input_models_reject_value_schema_and_metadata_drift(self):
        for layer in TOOL.LOCAL_ZONES:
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
                    return [f"{FIXTURE_NAME}/{layer}.parquet", f"{FIXTURE_NAME}/manifest.json"]
                with self.subTest(layer=layer, fault=fault):
                    self.assert_fails_then_restores(mutate, "differs in value from the generator")

    def test_retained_input_bytes_stay_authoritative(self):
        def changed_bytes(repo, fixture):
            path = fixture / "zones_mixed.parquet"
            retained = path.read_bytes()
            pq.write_table(pq.read_table(path), path, compression="ZSTD")
            self.assertNotEqual(path.read_bytes(), retained)
            return [f"{FIXTURE_NAME}/zones_mixed.parquet"]

        self.assert_fails_then_restores(changed_bytes, "differs from its recorded sha256")

    def test_retained_cases_and_controls(self):
        manifest = TOOL.check_assets()
        self.assertEqual([case["name"] for case in manifest["cases"]], [name for name, *_ in TOOL.CASES])
        rows = {case["name"]: case["rows"] for case in manifest["cases"]}
        self.assertEqual(rows["default_empty"]["final"], 0)
        self.assertGreater(rows["zones_far"]["candidates"], 0)
        self.assertEqual(rows["zones_far"]["final"], 0)
        self.assertGreaterEqual(rows[CASE]["final"], 2)
        declared = {case["name"]: case["controls"] for case in manifest["cases"]}
        self.assertEqual(declared, {"default_empty": [], "shared_zones": list(TOOL.CONTROLS),
                                    "mixed_zones": list(TOOL.CONTROLS), "zones_far": ["wrong_join"]})
        self.assertEqual(pq.read_table(FIXTURE / "zones_far-final.parquet").schema.names,
                         ["zone_group", "zone_type", "geometry"])
        self.assertEqual(set(manifest["input_sha256"]),
                         {f"tests/fixtures/pilot-workflow-inputs/{name}" for name in TOOL.COMMON_INPUTS})

    def test_changed_sql_fails_and_restores(self):
        cases = (
            ("authored_sql", f"{FIXTURE_NAME}/staged.sql", "GROUP BY zone_type", "GROUP BY zone_type, geom"),
            ("control_sql", f"{FIXTURE_NAME}/wrong_join.sql", "JOIN redevelopment_station_buffers",
             "LEFT JOIN redevelopment_station_buffers"),
        )
        for kind, name, old, new in cases:
            def mutate(root, fixture, name=name, old=old, new=new):
                edit(root / name, old, new)
                return [name]
            with self.subTest(kind=kind):
                self.assert_fails_then_restores(mutate, f"{Path(name).name} differs from its recorded sha256")

    def test_changed_input_fails_and_restores(self):
        name = "tests/fixtures/pilot-workflow-inputs/parcels.parquet"

        def mutate(root, fixture):
            with (root / name).open("ab") as file:
                file.write(b"\0")
            return [name]
        self.assert_fails_then_restores(mutate, f"{name} differs from its recorded sha256")

    def test_missing_or_unlisted_file_fails_and_restores(self):
        def missing(root, fixture):
            (fixture / f"{CASE}-final.parquet").unlink()
            return [f"{FIXTURE_NAME}/{CASE}-final.parquet"]

        def unlisted(root, fixture):
            (fixture / "default_empty-wrong_join.parquet").write_bytes(
                (fixture / "default_empty-candidates.parquet").read_bytes())
            return [f"{FIXTURE_NAME}/default_empty-wrong_join.parquet"]

        def missing_source(root, fixture):
            (fixture / "wrong_undissolved.sql").unlink()
            return [f"{FIXTURE_NAME}/wrong_undissolved.sql"]

        for mutate, message in ((missing, "final.parquet is unreadable"), (unlisted, "under the fixture directory but not recorded"),
                                (missing_source, "wrong_undissolved.sql is unreadable")):
            with self.subTest(kind=mutate.__name__):
                self.assert_fails_then_restores(mutate, message)

    def test_answer_hash_and_manifest_identity_fail_and_restore(self):
        def answer_bytes(root, fixture):
            table = pq.read_table(fixture / f"{CASE}-fragments.parquet")
            write_rows(fixture, CASE, "fragments", table.to_pylist()[1:], table.schema)
            return [f"{FIXTURE_NAME}/{CASE}-fragments.parquet"]

        def recorded_sql(root, fixture):
            manifest = json.loads((fixture / "manifest.json").read_text())
            manifest["sha256"].pop("wrong_difference.sql")
            (fixture / "manifest.json").write_text(json.dumps(manifest))
            return [f"{FIXTURE_NAME}/manifest.json"]

        def build(root, fixture):
            manifest = json.loads((fixture / "manifest.json").read_text())
            manifest["reference"]["build"] = "other"
            (fixture / "manifest.json").write_text(json.dumps(manifest))
            return [f"{FIXTURE_NAME}/manifest.json"]

        def parcel_fact(root, fixture):
            manifest = json.loads((fixture / "manifest.json").read_text())
            manifest["facts"]["parcels_interior_disjoint"] = False
            (fixture / "manifest.json").write_text(json.dumps(manifest))
            return [f"{FIXTURE_NAME}/manifest.json"]

        for mutate, message in ((answer_bytes, "fragments.parquet differs from its recorded sha256"),
                                (recorded_sql, r"sha256 lacks \['wrong_difference.sql'\]"),
                                (build, "reference identity"),
                                (parcel_fact, "catalogue identity differs")):
            with self.subTest(kind=mutate.__name__):
                self.assert_fails_then_restores(mutate, message)

    def test_control_equal_to_its_answer_fails_and_restores(self):
        for case, control in (("mixed_zones", "wrong_undissolved"), ("shared_zones", "wrong_difference"),
                              ("zones_far", "wrong_join")):
            def mutate(root, fixture, case=case, control=control):
                answer = pq.read_table(fixture / f"{case}-{TOOL.CONTROLS[control]}.parquet")
                write_rows(fixture, case, control, list(reversed(answer.to_pylist())), answer.schema)
                rehash(fixture)
                return [f"{FIXTURE_NAME}/{case}-{control}.parquet", f"{FIXTURE_NAME}/manifest.json"]
            with self.subTest(case=case, control=control):
                self.assert_fails_then_restores(mutate, f"{case}-{control}: control equals its answer")

    def test_coherently_rehashed_wrong_compositions_fail_the_answer_pin_and_restore(self):
        """A fragment moved to another zone type and a duplicated fragment, each rewritten with
        every manifest hash, pass the offline check and fail the pin; a pairwise difference in
        place of the combined one equals its retained control and fails the offline check."""
        def moved_fragment(fixture):
            table = pq.read_table(fixture / f"{CASE}-fragments.parquet")
            rows = table.to_pylist()
            other = next(row["zone_type"] for row in rows if row["zone_type"] != rows[0]["zone_type"])
            rows[0]["zone_type"] = other
            write_rows(fixture, CASE, "fragments", rows, table.schema)

        def duplicated_fragment(fixture):
            table = pq.read_table(fixture / f"{CASE}-fragments.parquet")
            write_rows(fixture, CASE, "fragments", table.to_pylist() + table.to_pylist()[:1], table.schema)

        self.assertEqual(TOOL.check_assets()["rows_sha256"], ANSWERS_SHA256)
        with Mirror() as root:
            fixture = root / FIXTURE_NAME
            wrong = pq.read_table(fixture / f"{CASE}-wrong_difference.parquet")
            write_rows(fixture, CASE, "final", wrong.to_pylist(), wrong.schema)
            rehash(fixture)
            with self.assertRaisesRegex(ValueError, f"{CASE}-wrong_difference: control equals its answer"):
                TOOL.check_assets(fixture)
            for name in (f"{CASE}-final.parquet", "manifest.json"):
                shutil.copyfile(FIXTURE / name, fixture / name)
            self.assertEqual(TOOL.check_assets(fixture)["rows_sha256"], ANSWERS_SHA256)
        for mutate in (moved_fragment, duplicated_fragment):
            with self.subTest(kind=mutate.__name__), Mirror() as root:
                fixture = root / FIXTURE_NAME
                mutate(fixture)
                rehash(fixture)
                self.assertNotEqual(TOOL.check_assets(fixture)["rows_sha256"], ANSWERS_SHA256)
                for name in (f"{CASE}-final.parquet", f"{CASE}-fragments.parquet", "manifest.json"):
                    shutil.copyfile(FIXTURE / name, fixture / name)
                self.assertEqual(TOOL.check_assets(fixture)["rows_sha256"], ANSWERS_SHA256)

    def test_zero_compared_rows_fail_and_restore(self):
        def emptied(root, fixture):
            manifest = json.loads((fixture / "manifest.json").read_text())
            changed = []
            for case in manifest["cases"]:
                for control in case["controls"]:
                    name = f"{case['name']}-{control}.parquet"
                    (fixture / name).unlink()
                    manifest["sha256"].pop(name)
                    case["rows"].pop(control)
                    changed.append(f"{FIXTURE_NAME}/{name}")
                case.update(controls=[], declared_empty=True)
            for path in sorted(fixture.glob("*-*.parquet")):
                pq.write_table(pq.read_table(path).slice(0, 0), path, compression="NONE")
                changed.append(f"{FIXTURE_NAME}/{path.name}")
            (fixture / "manifest.json").write_text(json.dumps(manifest))
            rehash(fixture)
            return [*changed, f"{FIXTURE_NAME}/manifest.json"]
        emptied_cases = tuple((name, inset, zones, True, ()) for name, inset, zones, _, _ in TOOL.CASES)
        with Mirror() as root:
            fixture = root / FIXTURE_NAME
            changed = emptied(root, fixture)
            with mock.patch.object(TOOL, "CASES", emptied_cases):
                manifest = json.loads((fixture / "manifest.json").read_text())
                manifest["capture_sha256"] = TOOL.oracle_manifest.digest(TOOL.capture_sql(fixture).encode())
                (fixture / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))
                with self.assertRaisesRegex(ValueError, "zero compared rows"):
                    TOOL.check_assets(fixture)
            for name in changed:
                shutil.copyfile(ROOT / name, root / name)
            TOOL.check_assets(fixture)

    def test_schema_drift_fails_and_restores(self):
        def renamed(table):
            return table.rename_columns(["zone_kind", *table.schema.names[1:]])

        def widened(table):
            return table.set_column(1, pa.field("zone_type", pa.int64(), nullable=False),
                                    table.column(1).cast(pa.int64()))

        def nullable(table):
            index = table.schema.get_field_index("geometry")
            return table.cast(table.schema.set(index, pa.field("geometry", pa.binary(), nullable=True)))

        for drift in (renamed, widened, nullable):
            def mutate(root, fixture, drift=drift):
                path = fixture / f"{CASE}-final.parquet"
                pq.write_table(drift(pq.read_table(path)), path, compression="NONE")
                rehash(fixture)
                return [f"{FIXTURE_NAME}/{CASE}-final.parquet", f"{FIXTURE_NAME}/manifest.json"]
            with self.subTest(drift=drift.__name__):
                self.assert_fails_then_restores(mutate, f"{CASE}-final.parquet: answer schema differs")

    def test_sql_parameter_authority(self):
        for name in ("complete.sql", "staged.sql"):
            for inset in (TOOL.DEFAULT_INSET, TOOL.NEAR_INSET):
                sql = TOOL.sql_asset(name, inset)
                self.assertIn(str(inset), sql)
                self.assertIn("quad_segs=8", sql)
            for old, new in (("0.15", "0.25"), ("150.0", "151.0"), ("quad_segs=8", "quad_segs=7")):
                with self.subTest(name=name, replacement=new), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / name).write_text((FIXTURE / name).read_text().replace(old, new, 1))
                    with self.assertRaisesRegex(ValueError, "parameter authority"):
                        TOOL.sql_asset(name, TOOL.DEFAULT_INSET, root)

    def test_check_runs_offline(self):
        with mock.patch("sys.argv", ["redevelopment_screening_file_fixture.py", "check"]):
            TOOL.main()


class PreCommitSelection(unittest.TestCase):
    def test_redevelopment_screening_selects_its_fixture_inputs_pin_and_no_tooling(self) -> None:
        selection.assert_fixture_check(self, "redevelopment-screening", "tools/redevelopment_screening_file_fixture.py",
                                       "tests/fixtures/pilot-workflows/redevelopment-screening/")


if __name__ == "__main__":
    unittest.main()
