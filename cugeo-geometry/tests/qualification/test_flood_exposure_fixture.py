# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier host checks for retained full-row flood exposure answers."""

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("flood_exposure_file_fixture",
                                           ROOT / "tools/flood_exposure_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE


class FloodExposureSpecification(unittest.TestCase):
    def assert_retained(self, root: Path) -> None:
        """The default case's answers against the inputs' discriminators: the join multiplicity of
        the identical buildings 1 and 2, the selected IDs and payloads, and the repaired and final
        geometry of building 3, the invalid one, against building 1's."""
        default = json.loads((root / "default-answers.json").read_text())
        pairs = [(r["building_id"], r["zone_id"], r["severity"]) for r in default["joined"]["rows"]]
        self.assertEqual(pairs, [(1, 10, 1), (1, 11, 2), (2, 10, 1), (2, 11, 2), (3, 12, 3), (6, 14, 5)])
        self.assertEqual([(r["building_id"], r["occupants"]) for r in default["selected"]["rows"]],
                         [(1, 11), (2, 22), (3, 33), (6, 66)])
        for stage in ("repaired", "risk_zones"):
            geometry = {r["building_id"]: r["geom"] for r in default[stage]["rows"]}
            self.assertEqual(geometry[1], geometry[2], stage)
            self.assertNotEqual(geometry[1], geometry[3], stage)

    def test_retained_full_rows_and_discriminators(self):
        manifest = TOOL.check_assets()
        self.assert_retained(FIXTURE)
        self.assertEqual([case["rows"] for case in manifest["cases"]], [
            {"repaired": 7, "joined": 6, "selected": 4, "risk_zones": 4},
            {"repaired": 7, "joined": 6, "selected": 4, "risk_zones": 4},
            {"repaired": 7, "joined": 0, "selected": 0, "risk_zones": 0}])
        default = json.loads((FIXTURE / "default-answers.json").read_text())
        repaired = default["repaired"]["rows"]
        self.assertIsNone(repaired[3]["geom"])
        self.assertIsNotNone(repaired[4]["geom"])
        self.assertNotEqual(default["risk_zones"]["rows"],
                            json.loads((FIXTURE / "radius20-answers.json").read_text())["risk_zones"]["rows"])
        self.assertEqual(json.loads((FIXTURE / "no_match-answers.json").read_text())["risk_zones"]["rows"], [])
        self.assertEqual(manifest["parameters"]["segments_per_quadrant"],
                         TOOL.inputs.PARAMETERS["buffer_segments_per_quadrant"])
        TOOL.oracle_manifest.check_identity(manifest["reference"])

    def test_input_models_and_recorded_hashes_are_independent_of_writer(self):
        file = "buildings.parquet"
        table = pq.read_table(FIXTURE / file)
        fields = list(table.schema)
        fields[0] = fields[0].with_metadata({b"changed": b"field"})
        nonnullable = list(table.schema)
        nonnullable[0] = nonnullable[0].with_nullable(not nonnullable[0].nullable)
        edits = {
            "values": table.set_column(1, table.schema.field(1), pa.array([99] * table.num_rows, type=pa.int32())),
            "wkb": table.set_column(2, table.schema.field(2), pa.array([None] * table.num_rows, type=pa.binary())),
            "order": table.take(list(reversed(range(table.num_rows)))),
            "type": table.set_column(0, "building_id", table.column(0).cast(pa.int32())),
            "nullability": table.cast(pa.schema(nonnullable, metadata=table.schema.metadata)),
            "field_metadata": table.cast(pa.schema(fields, metadata=table.schema.metadata)),
            "schema_metadata": table.replace_schema_metadata({b"changed": b"schema"}),
        }
        for name, edited in {"writer": table, **edits, "recorded_hash": table}.items():
            with self.subTest(change=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                pq.write_table(edited, root / file,
                               compression="zstd" if name in {"writer", "recorded_hash"} else "NONE")
                if name in {"writer", "recorded_hash"}:
                    self.assertNotEqual((root / file).read_bytes(), (FIXTURE / file).read_bytes())
                if name != "recorded_hash":
                    manifest = json.loads((root / "manifest.json").read_text())
                    manifest["sha256"][file] = TOOL.digest((root / file).read_bytes())
                    (root / "manifest.json").write_text(json.dumps(manifest))
                if name == "writer":
                    TOOL.check_assets(root)
                else:
                    with self.assertRaises(ValueError):
                        TOOL.check_assets(root)

    def test_rehashed_full_row_corruptions_fail_the_discriminators(self):
        for kind, stage in (("selected_id", "selected"), ("payload", "selected"),
                            ("join_multiplicity", "joined"), ("duplicate_selected", "selected"),
                            ("repair_geometry", "repaired"), ("final_geometry", "risk_zones")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                file = "default-answers.json"
                answers = json.loads((root / file).read_text())
                rows = answers[stage]["rows"]
                if kind == "selected_id":
                    rows[0]["building_id"] = 2
                elif kind == "payload":
                    rows[0]["occupants"] = 22
                elif kind == "join_multiplicity":
                    rows.pop(1)
                elif kind == "duplicate_selected":
                    rows.append(rows[0].copy())
                elif kind == "repair_geometry":
                    rows[2]["geom"] = rows[0]["geom"]
                else:
                    rows[0]["geom"] = rows[2]["geom"]
                (root / file).write_bytes(TOOL.encoded(answers))
                manifest = json.loads((root / "manifest.json").read_text())
                manifest["sha256"][file] = TOOL.digest((root / file).read_bytes())
                manifest["cases"][0]["rows"][stage] = len(rows)
                (root / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))
                TOOL.check_assets(root)
                with self.assertRaises(AssertionError):
                    self.assert_retained(root)
                self.assert_retained(FIXTURE)

    def test_declared_empty_result_cannot_become_a_valid_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
            path = root / "no_match-answers.json"
            answers = json.loads(path.read_text())
            default = json.loads((root / "default-answers.json").read_text())
            answers["risk_zones"]["rows"].append(default["risk_zones"]["rows"][0])
            path.write_bytes(TOOL.encoded(answers))
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["cases"][2]["rows"]["risk_zones"] = 1
            manifest["sha256"][path.name] = TOOL.digest(path.read_bytes())
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                TOOL.check_assets(root)
            self.assertEqual(TOOL.check_assets()["cases"][2]["rows"]["risk_zones"], 0)

    def test_missing_extra_or_unexamined_assets_fail(self):
        for kind in ("missing_answer", "extra_answer", "missing_case", "extra_case", "unexamined"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                manifest = json.loads((root / "manifest.json").read_text())
                if kind == "missing_answer":
                    (root / "default-answers.json").unlink()
                elif kind == "extra_answer":
                    (root / "extra-answers.json").write_text("{}")
                elif kind == "missing_case":
                    manifest["cases"].pop()
                elif kind == "extra_case":
                    manifest["cases"].append(manifest["cases"][0].copy())
                else:
                    file = root / "default-answers.json"
                    answers = json.loads(file.read_text())
                    for stage in TOOL.STAGES:
                        answers[stage]["rows"] = []
                        manifest["cases"][0]["rows"][stage] = 0
                    file.write_bytes(TOOL.encoded(answers))
                    manifest["sha256"][file.name] = TOOL.digest(file.read_bytes())
                (root / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))
                with self.assertRaises((ValueError, FileNotFoundError, SystemExit)):
                    TOOL.check_assets(root)


if __name__ == "__main__":
    unittest.main()
