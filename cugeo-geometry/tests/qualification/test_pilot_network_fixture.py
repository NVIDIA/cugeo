# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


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
SPEC = importlib.util.spec_from_file_location("pilot_network_file_fixture",
                                          ROOT / "tools/pilot_network_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
sys.path.insert(0, str(Path(__file__).resolve().parent))


class SourceSpecification(unittest.TestCase):
    def test_owned_sources_preserve_ids_null_empty_and_schema(self):
        TOOL.source_check()
        self.assertEqual([row["segment_id"] for row in TOOL.case_rows("default")], [1, 2, 3])
        self.assertEqual(TOOL.case_rows("empty_network"), [])
        self.assertEqual(TOOL.case_rows("null_empty"), [
            {"segment_id": 0, "geometry": None},
            {"segment_id": 1, "geometry": TOOL.inputs.wkb.line([])}])
        for name, file in TOOL.LOCAL_INPUTS.items():
            self.assertTrue(pq.read_table(TOOL.FIXTURE / file).schema.equals(
                TOOL.inputs.schema("network"), check_metadata=True))
            self.assertEqual(pq.read_table(TOOL.FIXTURE / file).to_pylist(), TOOL.case_rows(name))

    def test_source_model_accepts_writer_changes_but_retained_hashes_do_not(self):
        for file in TOOL.LOCAL_INPUTS.values():
            with self.subTest(file=file), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(TOOL.FIXTURE, root, dirs_exist_ok=True)
                path = root / file
                retained = path.read_bytes()
                pq.write_table(pq.read_table(path), path, compression="ZSTD")
                self.assertNotEqual(path.read_bytes(), retained)
                TOOL.source_check(root)
                with self.assertRaises(ValueError):
                    TOOL.check_assets(root)

    def test_missing_and_corrupt_local_sources_fail(self):
        for fault in ("missing", "wrong_id", "wrong_geometry", "unordered_ids",
                      "type", "nullability", "field_metadata", "schema_metadata"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for file in ("complete.sql", "staged.sql", *TOOL.LOCAL_INPUTS.values()):
                    shutil.copy2(TOOL.FIXTURE / file, root / file)
                path = root / "network_null_empty.parquet"
                if fault == "missing":
                    path.unlink()
                else:
                    rows = pq.read_table(path).to_pylist()
                    if fault == "wrong_id":
                        rows[0]["segment_id"] = 2
                    elif fault == "unordered_ids":
                        rows[0]["segment_id"], rows[1]["segment_id"] = 1, 0
                    elif fault == "wrong_geometry":
                        rows[1]["geometry"] = None
                    table = pa.Table.from_pylist(rows, schema=TOOL.inputs.schema("network"))
                    if fault == "type":
                        table = table.cast(table.schema.set(0, table.schema.field(0).with_type(pa.int32())))
                    elif fault == "nullability":
                        table = table.cast(table.schema.set(0, table.schema.field(0).with_nullable(True)))
                    elif fault == "field_metadata":
                        table = table.cast(table.schema.set(0, table.schema.field(0).with_metadata(
                            {b"changed": b"metadata"})))
                    elif fault == "schema_metadata":
                        table = table.replace_schema_metadata({b"changed": b"metadata"})
                    path.write_bytes(TOOL.capture.parquet_bytes(table))
                if fault == "unordered_ids":
                    original = TOOL.case_rows
                    with mock.patch.object(TOOL, "case_rows", side_effect=lambda name: (
                            rows if name == "null_empty" else original(name))):
                        with self.assertRaises(ValueError):
                            TOOL.source_check(root)
                else:
                    with self.assertRaises((ValueError, FileNotFoundError, OSError)):
                        TOOL.source_check(root)

    def test_source_parameter_drift_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for file in ("complete.sql", "staged.sql", *TOOL.LOCAL_INPUTS.values()):
                shutil.copy2(TOOL.FIXTURE / file, root / file)
            path = root / "complete.sql"
            path.write_text(path.read_text().replace("25.0", "30.0"))
            with self.assertRaisesRegex(ValueError, "parameter"):
                TOOL.source_check(root)

    def test_bounded_source_shape_model_rejects_wrong_connectivity(self):
        for row in TOOL.case_rows("default"):
            endpoints = TOOL._points(TOOL._tree(row["geometry"])[3])
            ring = TOOL._capsule(endpoints)
            TOOL._check_membership([ring], [endpoints], clipped=False)
            self.assertTrue(TOOL._same_cycle(ring, ring[7:-1] + ring[:8]))
            crossed = ring.copy()
            crossed[7], crossed[8] = crossed[8], crossed[7]
            self.assertFalse(TOOL._same_cycle(crossed, ring))
            with self.assertRaisesRegex(ValueError, "membership"):
                TOOL._check_membership([ring], [((700.0, 700.0), (710.0, 710.0))], clipped=False)


class RetainedSpecification(unittest.TestCase):
    def setUp(self) -> None:
        TOOL.check_assets()

    def copy(self, root: Path) -> None:
        shutil.copytree(TOOL.FIXTURE, root, dirs_exist_ok=True)

    def rehash(self, root: Path, file: str, *, row_count: int | None = None) -> None:
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["sha256"][file] = TOOL.digest((root / file).read_bytes())
        if row_count is not None:
            case, stage = file.removesuffix(".parquet").split("-", 1)
            next(item for item in manifest["cases"] if item["name"] == case)["rows"][stage] = row_count
        tables = {name: pq.read_table(root / name) for name in manifest["sha256"]
                  if name.endswith(".parquet") and name not in TOOL.LOCAL_INPUTS.values()}
        manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
        (root / "manifest.json").write_text(json.dumps(manifest))

    def test_full_case_inventory_and_discriminators(self):
        manifest = TOOL.check_assets()
        self.assertEqual([item["name"] for item in manifest["cases"]], list(TOOL.CASES))
        self.assertEqual([item["rows"] for item in manifest["cases"]],
                         [dict(zip(TOOL.STAGES, TOOL.EXPECTED_ROWS[name])) for name in TOOL.CASES])
        default = pq.read_table(TOOL.FIXTURE / "default-selected_clip.parquet").to_pylist()
        self.assertEqual([(row["group"], row["segment_id"]) for row in default], [(0, 1)])
        wrong = pq.read_table(TOOL.FIXTURE / "default-wrong_per_segment.parquet").to_pylist()
        self.assertEqual([(r["segment_id"], r["topologically_equal"]) for r in wrong],
                         [(1, False), (2, False), (3, False)])
        self.assertEqual(pq.read_table(TOOL.FIXTURE / "empty_network-grouped.parquet").num_rows, 0)
        self.assertEqual(pq.read_table(TOOL.FIXTURE / "empty_network-wrong_ungrouped.parquet").to_pylist(),
                         [{"group": 0, "segment_id": None, "geometry": None}])
        self.assertEqual(pq.read_table(TOOL.FIXTURE / "null_empty-grouped.parquet").to_pylist()[0]
                         ["segment_id"], 0)

    def test_coherently_rehashed_wrong_rows_fail(self):
        faults = (("source_retained", "default-source.parquet"),
                  ("buffered_retained", "default-buffered.parquet"),
                  ("raw_retained", "default-raw_clip.parquet"),
                  ("retained_min", "default-grouped.parquet"),
                  ("complete_retained", "default-complete.parquet"),
                  ("null_grouped_min", "null_empty-grouped.parquet"),
                  ("null_raw_group", "null_empty-raw_clip.parquet"),
                  ("null_raw_min", "null_empty-raw_clip.parquet"),
                  ("null_raw_selected", "null_empty-raw_clip.parquet"),
                  ("null_buffer_first", "null_empty-buffered.parquet"),
                  ("ungrouped_empty", "empty_network-grouped.parquet"),
                  ("empty_wrong_ungrouped", "empty_network-wrong_ungrouped.parquet"),
                  ("extra_admin_row", "empty_network-admin_union.parquet"),
                  ("buffer_shape", "default-buffered.parquet"),
                  ("group_shape", "default-grouped.parquet"),
                  ("admin_shape", "default-admin_union.parquet"),
                  ("clip_shape", "default-raw_clip.parquet"),
                  ("clip_missing_segment", "default-raw_clip.parquet"),
                  ("coherent_missing_segment", "default-raw_clip.parquet"),
                  ("raw_admin_extent", "default-raw_clip.parquet"),
                  ("selected_retained", "default-selected_clip.parquet"),
                  ("wrong_ungrouped_retained", "default-wrong_ungrouped.parquet"),
                  ("per_segment", "default-wrong_per_segment.parquet"),
                  ("per_segment_shape", "default-wrong_per_segment.parquet"),
                  ("null_wrong_ungrouped", "null_empty-wrong_ungrouped.parquet"),
                  ("null_empty", "null_empty-buffered.parquet"))
        for fault, file in faults:
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.copy(root)
                table = pq.read_table(root / file)
                rows = table.to_pylist()
                def save(target: str, values: list[dict]) -> None:
                    declared = pq.read_table(root / target).schema
                    pq.write_table(pa.Table.from_pylist(values, schema=declared), root / target,
                                   compression="NONE")
                    self.rehash(root, target)
                if fault in ("source_retained", "buffered_retained", "raw_retained", "retained_min"):
                    rows[0]["segment_id"] = 2
                elif fault in ("complete_retained", "null_grouped_min", "null_raw_min",
                               "selected_retained", "wrong_ungrouped_retained", "null_wrong_ungrouped"):
                    rows[0]["segment_id"] = 1 if fault.startswith("null_") else 2
                    if fault == "selected_retained":
                        complete = pq.read_table(root / "default-complete.parquet").to_pylist()
                        complete[0]["segment_id"] = 2
                        save("default-complete.parquet", complete)
                elif fault == "null_raw_group":
                    rows[0]["group"] = 7
                elif fault == "null_raw_selected":
                    rows[0]["selected"] = True
                elif fault == "ungrouped_empty":
                    rows = [{"group": 0, "segment_id": None, "geometry": None}]
                    table = pa.Table.from_pylist(rows, schema=TOOL.schema("grouped"))
                    pq.write_table(table, root / file, compression="NONE")
                    self.rehash(root, file, row_count=1)
                    with self.assertRaises(ValueError):
                        TOOL.check_assets(root)
                    continue
                elif fault == "empty_wrong_ungrouped":
                    rows[0]["segment_id"] = 0
                elif fault == "extra_admin_row":
                    rows.append(rows[0].copy())
                elif fault == "null_buffer_first":
                    rows[0]["geometry"] = TOOL.inputs.wkb.polygon([])
                elif fault == "buffer_shape":
                    rows[0]["geometry"] = TOOL.inputs.wkb.polygon([
                        TOOL.inputs.wkb.square(-35, -25, 35, 25)])
                elif fault == "group_shape":
                    buffered = pq.read_table(root / "default-buffered.parquet").to_pylist()
                    rows[0]["geometry"] = TOOL.inputs.wkb.multi(
                        6, [buffered[0]["geometry"], buffered[2]["geometry"]])
                elif fault == "admin_shape":
                    rows[0]["geometry"] = TOOL.inputs.wkb.polygon([
                        TOOL.inputs.wkb.square(-15, -15, 599, 600)])
                elif fault == "clip_shape":
                    rows[0]["geometry"] = pq.read_table(root / "default-grouped.parquet").to_pylist()[0]["geometry"]
                elif fault == "clip_missing_segment":
                    wrong = pq.read_table(root / "default-wrong_per_segment.parquet").to_pylist()
                    rows[0]["geometry"] = TOOL.inputs.wkb.multi(
                        6, [wrong[0]["geometry"], wrong[2]["geometry"]])
                elif fault in ("coherent_missing_segment", "raw_admin_extent"):
                    if fault == "coherent_missing_segment":
                        wrong = pq.read_table(root / "default-wrong_per_segment.parquet").to_pylist()
                        geometry = TOOL.inputs.wkb.multi(
                            6, [wrong[0]["geometry"], wrong[2]["geometry"]])
                    else:
                        rings = TOOL._geometry(rows[0]["geometry"], {6})
                        corner = rings[0].index((-15.0, -15.0))
                        rings[0][corner] = (-15.001, -15.001)
                        geometry = TOOL.inputs.wkb.multi(
                            6, [TOOL.inputs.wkb.polygon([ring]) for ring in rings])
                    rows[0]["geometry"] = geometry
                    for target in ("default-selected_clip.parquet", "default-complete.parquet"):
                        other = pq.read_table(root / target).to_pylist()
                        other[0]["geometry"] = geometry
                        save(target, other)
                elif fault == "per_segment":
                    rows[0]["topologically_equal"] = True
                elif fault == "per_segment_shape":
                    rows[0]["geometry"] = rows[1]["geometry"]
                else:
                    rows[1]["geometry"] = None
                save(file, rows)
                with self.assertRaises(ValueError):
                    TOOL.check_assets(root)

    def test_inventory_and_stale_sql_fail(self):
        for fault in ("missing", "extra", "sql"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.copy(root)
                if fault == "missing":
                    (root / "default-complete.parquet").unlink()
                elif fault == "extra":
                    (root / "extra.parquet").write_bytes(b"extra")
                else:
                    path = root / "complete.sql"
                    path.write_text(path.read_text().replace("MIN(segment_id)", "MAX(segment_id)"))
                with self.assertRaises((ValueError, FileNotFoundError, OSError)):
                    TOOL.check_assets(root)

        rewrites = (
            ("clip", "ST_Intersection(g.geom, a.geom) AS geom", "g.geom AS geom"),
            ("group", 'GROUP BY "group"', 'GROUP BY segment_id, "group"'),
            ("selection", "WHERE selected", "WHERE TRUE"),
            ("predicate", "ST_Intersects(g.geom, a.geom) AS selected", "TRUE AS selected"),
            ("leading", "", "SELECT 1; "),
            ("trailing", "", " SELECT 1;"),
        )
        for file in ("complete.sql", "staged.sql"):
            for fault, old, new in rewrites:
                with self.subTest(file=file, fault=fault), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    self.copy(root)
                    path = root / file
                    sql = path.read_text()
                    if old:
                        self.assertIn(old, sql)
                        sql = sql.replace(old, new, 1)
                    else:
                        sql = new + sql if fault == "leading" else sql + new
                    path.write_text(sql)
                    manifest = json.loads((root / "manifest.json").read_text())
                    manifest["sha256"][file] = TOOL.digest(path.read_bytes())
                    (root / "manifest.json").write_text(json.dumps(manifest))
                    with self.assertRaises(ValueError):
                        TOOL.check_assets(root)

    def test_manifest_provenance_and_row_domain_fail(self):
        for fault in ("pin", "parameter", "input", "answer_digest", "case_source",
                      "zero_default", "duplicate_wrong", "schema"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.copy(root)
                manifest = json.loads((root / "manifest.json").read_text())
                if fault == "pin":
                    manifest["reference"]["postgis"] = "unknown"
                elif fault == "parameter":
                    manifest["parameters"]["network_radius"] = 30.0
                elif fault == "input":
                    manifest["input_sha256"] = {name: "0" * 64 for name in manifest["input_sha256"]}
                elif fault == "answer_digest":
                    manifest["rows_sha256"] = "0" * 64
                elif fault == "case_source":
                    manifest["cases"][0]["source"] = "wrong.parquet"
                else:
                    file = ("default-selected_clip.parquet" if fault == "zero_default" else
                            "default-wrong_per_segment.parquet" if fault == "duplicate_wrong" else
                            "default-grouped.parquet")
                    table = pq.read_table(root / file)
                    rows = table.to_pylist()
                    if fault == "zero_default":
                        rows.clear()
                    elif fault == "duplicate_wrong":
                        rows[1] = rows[0].copy()
                    else:
                        fields = [pa.field(field.name, pa.int32() if field.name == "segment_id" else field.type,
                                           nullable=field.nullable) for field in table.schema]
                        table = pa.Table.from_pylist(rows, schema=pa.schema(fields, metadata=table.schema.metadata))
                    if fault != "schema":
                        table = pa.Table.from_pylist(rows, schema=table.schema)
                    pq.write_table(table, root / file, compression="NONE")
                    manifest["sha256"][file] = TOOL.digest((root / file).read_bytes())
                    if fault == "zero_default":
                        next(item for item in manifest["cases"] if item["name"] == "default") \
                            ["rows"]["selected_clip"] = 0
                    tables = {name: pq.read_table(root / name) for name in manifest["sha256"]
                              if name.endswith(".parquet") and name not in TOOL.LOCAL_INPUTS.values()}
                    manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    TOOL.check_assets(root)


if __name__ == "__main__":
    unittest.main()
