# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pilot_parcel_file_fixture",
                                          ROOT / "tools/pilot_parcel_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE


class ParcelSpecification(unittest.TestCase):
    def test_missing_case_and_zero_declarations_fail_then_restore(self):
        for kind in ("missing_case", "zero_declarations"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                path = root / "manifest.json"
                original = path.read_bytes()
                manifest = json.loads(original)
                if kind == "missing_case":
                    manifest["cases"].pop()
                else:
                    manifest["cases"] = []
                path.write_text(json.dumps(manifest))
                with self.assertRaises((ValueError, SystemExit)):
                    TOOL.check_assets(root)
                path.write_bytes(original)
                self.assertEqual(TOOL.check_assets(root), TOOL.check_assets())

    def test_retained_full_rows_and_contract(self):
        manifest = TOOL.check_assets()
        self.assertEqual([(case["name"], case["rows"]) for case in manifest["cases"]], [
            ("default_empty", {"clipped": 0, "join": 0, "overlay": 0}),
            ("overlap", {"clipped": 4, "join": 5, "overlay": 3}),
            ("mixed", {"clipped": 4, "join": 6, "overlay": 4})])
        self.assertEqual(manifest["cases"][0]["inset_fraction"],
                         TOOL.inputs.PARAMETERS["study_area_inset_fraction"])
        self.assertEqual([case["inset_fraction"] for case in manifest["cases"][1:]], [0.02, 0.02])
        join = pq.read_table(FIXTURE / "overlap-join.parquet").to_pylist()
        overlay = pq.read_table(FIXTURE / "overlap-overlay.parquet").to_pylist()
        self.assertEqual([(r["parcel_id"], r["zone_id"], r["zone_type"]) for r in join],
                         [(1, 1, 0), (1, 2, 1), (1, 3, 2), (2, 4, 3), (2, 5, 0)])
        self.assertEqual([(r["parcel_id"], r["zone_id"], r["zone_type"]) for r in overlay],
                         [(1, 1, 0), (1, 2, 1), (2, 5, 0)])
        self.assertAlmostEqual(struct.unpack_from("<d", overlay[0]["geometry"], 13)[0], -1.6)
        self.assertAlmostEqual(struct.unpack_from("<d", overlay[0]["geometry"], 21)[0], -1.6)
        self.assertEqual([(r["parcel_id"], r["zone_id"]) for r in
                          pq.read_table(FIXTURE / "mixed-join.parquet").to_pylist()].count((1, 1)), 2)
        self.assertNotEqual(pq.read_table(FIXTURE / "mixed-overlay.parquet").to_pylist(), overlay)
        mixed_zones = pq.read_table(FIXTURE / "zones_mixed.parquet").to_pylist()
        self.assertEqual([row["zone_id"] for row in mixed_zones], [1, 2, 3, 4, 5, 6, 1, 7, 8])
        self.assertIsNone(mixed_zones[-2]["geometry"])
        self.assertEqual(mixed_zones[-1]["geometry"], TOOL.inputs.wkb.polygon([]))
        self.assertFalse({7, 8} & {row["zone_id"] for row in
                                   pq.read_table(FIXTURE / "mixed-join.parquet").to_pylist()})
        self.assertEqual(manifest["parameters"]["study_area_inset_fraction"],
                         TOOL.inputs.PARAMETERS["study_area_inset_fraction"])
        TOOL.oracle_manifest.check_identity(manifest["reference"])
        self.assertEqual(manifest["reference"]["postgis"], "3.6.4 94d984b")

    def test_mixed_input_model_and_recorded_hash_are_independent_of_writer(self):
        file = "zones_mixed.parquet"
        table = pq.read_table(FIXTURE / file)
        fields = list(table.schema)
        fields[0] = fields[0].with_metadata({b"changed": b"field"})
        nonnullable = list(table.schema)
        nonnullable[0] = nonnullable[0].with_nullable(not nonnullable[0].nullable)
        edits = {
            "values": table.set_column(0, table.schema.field(0), pa.array([99] * table.num_rows, type=pa.int64())),
            "wkb": table.set_column(2, table.schema.field(2), pa.array([None] * table.num_rows, type=pa.binary())),
            "order": table.take(list(reversed(range(table.num_rows)))),
            "type": table.set_column(0, "zone_id", table.column(0).cast(pa.int32())),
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

    def test_rehashed_row_corruptions_fail_full_row_check(self):
        for kind, file in (("payload", "overlap-overlay.parquet"),
                           ("duplicate_pair", "mixed-join.parquet"),
                           ("polygon_piece", "mixed-overlay.parquet")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                original_file = (root / file).read_bytes()
                original_manifest = (root / "manifest.json").read_bytes()
                table = pq.read_table(root / file)
                rows = table.to_pylist()
                if kind == "payload":
                    rows[0]["zone_type"] = 99
                elif kind == "duplicate_pair":
                    rows.pop(1)
                else:
                    rows[-1]["geometry"] = TOOL.inputs.wkb.polygon([])
                pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), root / file, compression="NONE")
                manifest = json.loads((root / "manifest.json").read_text())
                manifest["sha256"][file] = TOOL.digest((root / file).read_bytes())
                manifest["cases"][0 if file.startswith("default") else
                                  2 if file.startswith("mixed") else 1]["rows"][file.split("-")[1].split(".")[0]] = len(rows)
                (root / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))
                with self.assertRaisesRegex(ValueError, "answer rows differ"):
                    TOOL.check_assets(root)
                (root / file).write_bytes(original_file)
                (root / "manifest.json").write_bytes(original_manifest)
                self.assertEqual(TOOL.check_assets(root), TOOL.check_assets())

    def test_missing_extra_malformed_and_zero_compared_fail(self):
        for kind in ("missing", "extra", "malformed", "catalogue", "zero"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                if kind == "missing":
                    (root / "mixed-overlay.parquet").unlink()
                elif kind == "extra":
                    (root / "extra.parquet").write_bytes(b"extra")
                elif kind == "malformed":
                    (root / "overlap-join.parquet").write_bytes(b"bad")
                elif kind == "catalogue":
                    (root / "manifest.json").unlink()
                else:
                    manifest = json.loads((root / "manifest.json").read_text())
                    for stage in TOOL.STAGES:
                        file = f"overlap-{stage}.parquet"
                        pq.write_table(pa.Table.from_pylist([], schema=TOOL.schema(stage)), root / file,
                                       compression="NONE")
                        manifest["sha256"][file] = TOOL.digest((root / file).read_bytes())
                        manifest["cases"][1]["rows"][stage] = 0
                    (root / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))
                with self.assertRaises((ValueError, FileNotFoundError, OSError)):
                    TOOL.check_assets(root)

    def test_authority_drift_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
            manifest = json.loads((root / "manifest.json").read_text())
            path = root / "complete.sql"
            path.write_text(path.read_text().replace("0.2", "0.25"))
            manifest["sha256"]["complete.sql"] = TOOL.digest(path.read_bytes())
            (root / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))
            with self.assertRaises(ValueError):
                TOOL.check_assets(root)


if __name__ == "__main__":
    unittest.main()
