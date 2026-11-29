# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier service-free checks of the retained emergency response catchments answers."""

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
SPEC = importlib.util.spec_from_file_location(
    "emergency_response_catchments_file_fixture",
    ROOT / "tools/emergency_response_catchments_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pre_commit_selection as selection  # noqa: E402
ROWS_SHA256 = "ec8f43a732ea26e4c25b7b67bcd026f5d9710762c35f29dfd2152e59db81f3ac"
ASSET_SHA256 = {
    "complete.sql": "f56f1236f89a0f76a1fe757d7037e316faa64504a6ade318000939c6b846f74d",
    "staged.sql": "15a2ca664f29128e094a7ccf92a7889e1921fb5f367b2c3e28338ab794d9dea1",
    "incidents.parquet": "e82881911de719dfc21066662a4bbdfdc3734e27d44f03a2f710229882d89b0c",
    "stations_capped.parquet": "34bcc6e7f602c8a8d0f9095ef039eb02b4fe8cd8fa7755117f2905f59285ff7a",
    "stations_far.parquet": "88ce31b7b14c66fb4e9ac967722d9e6255f8fd7d319a484ae5b68269309306de",
}


def rows(root: Path, case: str, answer: str) -> list[dict]:
    return pq.read_table(root / f"{case}-{answer}.parquet").to_pylist()


def write_rows(root: Path, case: str, answer: str, data: list[dict]) -> None:
    path = root / f"{case}-{answer}.parquet"
    path.write_bytes(TOOL.capture.parquet_bytes(
        pa.Table.from_pylist(data, schema=pq.read_table(path).schema)))


def rehash(root: Path) -> None:
    """Make the manifest agree with the retained files, as a coherent forgery would."""
    manifest = json.loads((root / "manifest.json").read_text())
    tables = {}
    for case in manifest["cases"]:
        for answer in TOOL.ANSWERS:
            file = f"{case['name']}-{answer}.parquet"
            tables[file] = pq.read_table(root / file)
            case["rows"][answer] = tables[file].num_rows
    manifest["sha256"] = TOOL.oracle_manifest.digests(
        {name: (root / name).read_bytes() for name in manifest["sha256"]})
    manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
    (root / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))


class EmergencyCatchmentsSpecification(unittest.TestCase):
    def copy(self) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name) / FIXTURE.name
        shutil.copytree(FIXTURE, root)
        return root

    def assert_pinned(self, root: Path) -> None:
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertEqual(manifest["rows_sha256"], ROWS_SHA256)
        self.assertEqual({name: TOOL.oracle_manifest.digest((root / name).read_bytes()) for name in ASSET_SHA256},
                         ASSET_SHA256)

    def assert_restored(self, root: Path) -> None:
        for file in root.iterdir():
            if not (FIXTURE / file.name).exists():
                file.unlink()
        for file in FIXTURE.iterdir():
            shutil.copy2(file, root / file.name)
        TOOL.check_assets(root)
        self.assert_pinned(root)

    def test_retained_full_rows_and_discriminators(self):
        manifest = TOOL.check_assets()
        self.assert_pinned(FIXTURE)
        self.assertTrue(manifest["reference"]["server_version"].startswith("18.6 "))
        self.assertEqual(manifest["reference"]["postgis"], "3.6.4 94d984b")
        self.assertEqual([case["name"] for case in manifest["cases"]],
                         ["default", "capped", "declared_empty"])
        final = {name: rows(FIXTURE, name, "final") for name, *_ in TOOL.CASES}
        self.assertTrue(final["default"] and final["capped"])
        self.assertEqual(final["declared_empty"], [])
        self.assertEqual(rows(FIXTURE, "declared_empty", "complete"), [])
        for case, answer in [(case, answer) for answer, case in TOOL.CONTROLS.items()]:
            with self.subTest(control=answer):
                self.assertNotEqual(rows(FIXTURE, case, answer), final[case])
        coverage = [(r["parcel_id"], r["station_id"]) for r in rows(FIXTURE, "default", "coverage")]
        self.assertEqual(coverage, [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2)])
        self.assertEqual([r["incident_id"] for r in rows(FIXTURE, "default", "served")], [1, 2, 4])
        self.assertEqual({r["served_incidents"] for r in final["default"]}, {3})
        self.assertEqual({r["served_incidents"] for r in rows(FIXTURE, "default", "wrong_served_pairs")},
                         {5})
        stations = [r["station_id"] for r in rows(FIXTURE, "capped", "stations")]
        self.assertEqual(stations, list(range(1, 96, 2)))
        self.assertEqual([(r["district"], r["covered_pairs"]) for r in final["capped"]],
                         [(1, 1), (2, 1), (3, 1), (6, 1)])

    def test_identity_integrity_schema_and_control_failures_restore(self):
        def manifest_edit(edit):
            def apply(root):
                manifest = json.loads((root / "manifest.json").read_text())
                edit(manifest)
                (root / "manifest.json").write_text(json.dumps(manifest))
            return apply

        def changed_sql(root):
            path = root / "staged.sql"
            path.write_text(path.read_text().replace("ST_Within", "ST_Intersects"))

        def changed_input(root):
            table = pq.read_table(root / "incidents.parquet").to_pylist()
            table[2]["geometry"] = TOOL.inputs.wkb.point((5, 5))
            (root / "incidents.parquet").write_bytes(TOOL.capture.parquet_bytes(
                pa.Table.from_pylist(table, schema=TOOL.input_schema("incidents.parquet"))))

        def input_without_geoparquet_metadata(root):
            table = pq.read_table(root / "incidents.parquet")
            pq.write_table(table.replace_schema_metadata(None), root / "incidents.parquet")

        def input_bytes_differ_from_record(root):
            pq.write_table(pq.read_table(root / "incidents.parquet"), root / "incidents.parquet",
                           compression="none")

        def changed_answer(root):
            data = rows(root, "default", "served")
            data[0]["incident_id"] = 3
            write_rows(root, "default", "served", data)

        def missing_answer(root):
            (root / "default-final.parquet").unlink()

        def unlisted_file(root):
            shutil.copy2(root / "default-final.parquet", root / "extra-final.parquet")

        def control_equals_answer(root):
            write_rows(root, "default", "wrong_district", rows(root, "default", "final"))
            rehash(root)

        def schema_drift(root):
            path = root / "default-served.parquet"
            table = pq.read_table(path)
            drifted = table.set_column(0, pa.field("incident_id", pa.int32()),
                                       table.column(0).cast(pa.int32()))
            path.write_bytes(TOOL.capture.parquet_bytes(drifted))
            rehash(root)

        def zero_outputs(root):
            for name, *_ in TOOL.CASES:
                for answer in TOOL.ANSWERS:
                    write_rows(root, name, answer, [])
            rehash(root)

        transit = "tests/fixtures/pilot-workflow-inputs/transit.parquet"
        controls = {
            "changed_sql": (changed_sql, "staged.sql differs from its recorded sha256"),
            "changed_build": (manifest_edit(lambda m: m["reference"].update({"build": "other"})),
                              "reference identity"),
            "changed_pin_image": (manifest_edit(lambda m: m["reference"].update(
                {"pin_image": "postgis/postgis@sha256:" + "0" * 64})), "reference identity"),
            "drifted_reference": (manifest_edit(lambda m: m["reference"].update(
                {"postgis": "3.6.3 0000000"})), "reference identity: the capture differs from the pin"),
            "changed_shared_input_record": (manifest_edit(lambda m: m["input_sha256"].update(
                {transit: "0" * 64})), "transit.parquet differs from its recorded sha256"),
            "changed_capture_record": (manifest_edit(lambda m: m.update({"capture_sha256": "0" * 64})),
                                       "capture SQL differs from the generator"),
            "changed_input": (changed_input, "owned input schema or decoded rows differ"),
            "input_without_geoparquet_metadata": (input_without_geoparquet_metadata,
                                                  "owned input schema or decoded rows differ"),
            "input_bytes_differ_from_record": (input_bytes_differ_from_record,
                                               "incidents.parquet differs from its recorded sha256"),
            "changed_answer": (changed_answer, "default-served.parquet differs from its recorded sha256"),
            "missing_answer": (missing_answer, "default-final.parquet is unreadable"),
            "unlisted_file": (unlisted_file, "under the fixture directory but not recorded"),
            "control_equals_answer": (control_equals_answer,
                                      "control wrong_district equals the final answer"),
            "schema_drift": (schema_drift, "default-served.parquet: answer schema"),
            "zero_outputs": (zero_outputs, "declared empty final or unexamined stage"),
        }
        for name, (control, deciding_check) in controls.items():
            with self.subTest(control=name):
                root = self.copy()
                control(root)
                with self.assertRaisesRegex(ValueError, deciding_check):
                    TOOL.check_assets(root)
                self.assert_restored(root)
        root = self.copy()
        zero_outputs(root)
        with mock.patch.object(TOOL, "_check_case"), self.assertRaisesRegex(ValueError, "zero compared"):
            TOOL.check_assets(root)


class PreCommitSelection(unittest.TestCase):
    def test_pilot_emergency_selects_its_fixture_inputs_pin_and_no_tooling(self) -> None:
        selection.assert_fixture_check(self, "pilot-emergency", "tools/emergency_response_catchments_file_fixture.py",
                                       "tests/fixtures/pilot-workflows/emergency-response-catchments/")


if __name__ == "__main__":
    unittest.main()
