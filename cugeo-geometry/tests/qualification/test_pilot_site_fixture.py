# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier service-free checks of full retained site suitability rows."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pilot_site_file_fixture",
                                          ROOT / "tools/pilot_site_file_fixture.py")
assert SPEC and SPEC.loader
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)
FIXTURE = TOOL.FIXTURE
sys.path.insert(0, str(Path(__file__).resolve().parent))


def rehash(root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text())
    tables = {}
    for case in manifest["cases"]:
        for answer in TOOL.ANSWERS:
            file = f"{case['name']}-{answer}.parquet"
            table = pq.read_table(root / file)
            tables[file] = table
            case["rows"][answer] = table.num_rows
    manifest["sha256"] = {name: TOOL.digest((root / name).read_bytes())
                          for name in manifest["sha256"]}
    manifest["rows_sha256"] = TOOL.capture.answer_digest(tables)
    (root / "manifest.json").write_bytes(TOOL.oracle_manifest.encode(manifest))


def write_rows(root: Path, case: str, answer: str, rows: list[dict],
               *, schema: pa.Schema | None = None) -> None:
    path = root / f"{case}-{answer}.parquet"
    existing = pq.read_table(path)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema or existing.schema),
                   path, compression="NONE")


def rows(root: Path, case: str, answer: str) -> list[dict]:
    return pq.read_table(root / f"{case}-{answer}.parquet").to_pylist()


def manifest_edit(root: Path, change) -> None:
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_bytes(TOOL.oracle_manifest.encode(manifest))


class SiteSpecification(unittest.TestCase):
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

    def test_retained_complete_stages_and_controls(self):
        manifest = TOOL.check_assets()
        self.assertEqual([case["name"] for case in manifest["cases"]],
                         [name for name, *_ in TOOL.CASES])
        self.assertEqual(manifest["cases"][0]["inset_fraction"],
                         TOOL.inputs.PARAMETERS["study_area_inset_fraction"])
        self.assertEqual(manifest["cases"][1]["inset_fraction"], 0.02)
        self.assertEqual(manifest["cases"][1]["parcel_1_pairwise_equals_union_difference"], False)
        self.assertEqual(TOOL._ids(pq.read_table(FIXTURE / "nonempty-final.parquet"), "parcel_id"),
                         [1, 2, 3])

    def test_missing_extra_and_stale_assets_fail(self):
        for kind in ("missing", "extra", "sql", "sql_content", "file_hash",
                     "rows_digest", "manifest", "schema_id", "schema_payload",
                     "schema_nullable", "schema_metadata", "generator", "reference",
                     "case_name", "case_inset", "case_empty",
                     "case_rows", "parameter", "input_hash", "comparison"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                if kind == "missing":
                    (root / "nonempty-final.parquet").unlink()
                elif kind == "extra":
                    (root / "unused.parquet").write_bytes(b"extra")
                elif kind == "sql":
                    (root / "complete.sql").write_text((root / "complete.sql").read_text().replace("0.2", "0.25"))
                elif kind == "sql_content":
                    path = root / "staged.sql"
                    path.write_text(path.read_text().replace("ST_Difference(c.geom, e.geom)", "c.geom"))
                elif kind == "file_hash":
                    path = root / "nonempty-final.parquet"
                    pq.write_table(pq.read_table(path), path, compression="zstd")
                elif kind == "rows_digest":
                    manifest_edit(root, lambda value: value.__setitem__("rows_sha256", "0" * 64))
                elif kind.startswith("schema_"):
                    answer = "exclusion_inputs" if kind == "schema_payload" else "final"
                    path = root / f"nonempty-{answer}.parquet"
                    table = pq.read_table(path)
                    changed = table.schema
                    if kind == "schema_id":
                        changed = changed.set(0, pa.field("parcel_id", pa.int32(), nullable=False))
                    elif kind == "schema_payload":
                        changed = changed.set(1, pa.field("exclusion_type", pa.int64(), nullable=False))
                    elif kind == "schema_nullable":
                        changed = changed.set(1, pa.field("geometry", pa.binary(), nullable=True))
                    else:
                        changed = changed.with_metadata({b"cugeo:space": changed.metadata[b"cugeo:space"]})
                    write_rows(root, "nonempty", answer, table.to_pylist(), schema=changed)
                    rehash(root)
                elif kind in ("generator", "reference", "case_name",
                              "case_inset", "case_empty", "case_rows", "parameter",
                              "input_hash", "comparison"):
                    def change(value):
                        if kind == "generator":
                            value["generator"] = "tools/other_fixture.py"
                        elif kind == "reference":
                            value["reference"]["geos"] = "unselected"
                        elif kind == "case_name":
                            value["cases"][1]["name"] = "other"
                        elif kind == "case_inset":
                            value["cases"][1]["inset_fraction"] = 0.03
                        elif kind == "case_empty":
                            value["cases"][1]["declared_empty"] = True
                        elif kind == "case_rows":
                            value["cases"][1]["rows"]["final"] = 0
                        elif kind == "parameter":
                            value["parameters"]["site_transit_radius"] = 201.0
                        elif kind == "input_hash":
                            value["input_sha256"] = {name: "0" * 64 for name in value["input_sha256"]}
                        else:
                            value["comparison"]["rows"] = "count only"
                    manifest_edit(root, change)
                else:
                    (root / "manifest.json").unlink()
                if kind == "sql_content":
                    with self.assertRaisesRegex(ValueError, "stored files: .* differs from its recorded sha256"):
                        TOOL.check_assets(root)
                else:
                    with self.assertRaises((ValueError, FileNotFoundError, OSError, SystemExit)):
                        TOOL.check_assets(root)

    def test_coherently_rehashed_wrong_rows_fail(self):
        kinds = ("payload", "duplicate", "wrong_difference", "wrong_join", "wrong_piece",
                 "zero", "no_difference", "filter_only", "empty_final", "wrong_union",
                 "square_buffer", "crossing_default_empty", "crossing_nonempty",
                 "swapped_study", "declared_empty", "complete_only",
                 "final_suitable", "bounds_id", "exclusion_id", "station_id", "null_geometry",
                 "bounds_geometry", "exclusion_geometry", "fact")
        for kind in kinds:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                originals = {path.name: path.read_bytes() for path in root.iterdir()}
                if kind == "payload":
                    changed = rows(root, "nonempty", "exclusion_inputs")
                    changed[0]["exclusion_type"] = 99
                    write_rows(root, "nonempty", "exclusion_inputs", changed)
                elif kind == "duplicate":
                    changed = rows(root, "nonempty", "final")
                    changed.append(changed[0].copy())
                    for answer in ("final", "complete"):
                        write_rows(root, "nonempty", answer, changed)
                elif kind in ("wrong_difference", "wrong_join"):
                    changed = rows(root, "nonempty", kind)
                    for answer in ("final", "complete"):
                        write_rows(root, "nonempty", answer, changed)
                elif kind == "wrong_piece":
                    piece = next(row["geometry"] for row in rows(root, "nonempty", "wrong_difference")
                                 if row["parcel_id"] == 1)
                    for answer in ("suitable", "final", "complete"):
                        changed = rows(root, "nonempty", answer)
                        next(row for row in changed if row["parcel_id"] == 1)["geometry"] = piece
                        write_rows(root, "nonempty", answer, changed)
                elif kind in ("no_difference", "filter_only", "empty_final", "final_suitable"):
                    parcel = 2 if kind == "empty_final" else 1
                    replacement = (TOOL.inputs.wkb.polygon([]) if kind == "empty_final" else
                                   next(row["geometry"] for row in rows(root, "nonempty", "clipped")
                                        if row["parcel_id"] == 1))
                    if kind == "filter_only":
                        replacement = next(row["geometry"] for row in TOOL.inputs.tiny_rows()["parcels"]
                                           if row["parcel_id"] == 1)
                    targets = (("clipped",) if kind == "filter_only" else
                               ("final", "complete") if kind == "final_suitable" else
                               ("suitable", "final", "complete"))
                    for answer in targets:
                        changed = rows(root, "nonempty", answer)
                        next(row for row in changed if row["parcel_id"] == parcel)["geometry"] = replacement
                        write_rows(root, "nonempty", answer, changed)
                elif kind == "wrong_union":
                    changed = rows(root, "nonempty", "exclusion_union")
                    changed[0]["geometry"] = rows(root, "nonempty", "exclusion_inputs")[0]["geometry"]
                    write_rows(root, "nonempty", "exclusion_union", changed)
                elif kind == "square_buffer":
                    changed = rows(root, "nonempty", "station_buffers")
                    changed[0]["geometry"] = TOOL.inputs.wkb.polygon([
                        TOOL.inputs.wkb.square(-201, -201, 199, 199)])
                    write_rows(root, "nonempty", "station_buffers", changed)
                elif kind.startswith("crossing_"):
                    case = kind.removeprefix("crossing_")
                    path = root / f"{case}-station_buffers.parquet"
                    original = path.read_bytes()
                    changed = rows(root, case, "station_buffers")
                    ring = list(TOOL._rings(changed[0]["geometry"], rectilinear=False)[0][0])
                    body = ring[:-1]
                    body[1], body[17] = body[17], body[1]
                    changed[0]["geometry"] = TOOL.inputs.wkb.polygon([body + [body[0]]])
                    write_rows(root, case, "station_buffers", changed)
                elif kind == "swapped_study":
                    default = rows(root, "default_empty", "study")
                    nonempty = rows(root, "nonempty", "study")
                    default[0]["geometry"], nonempty[0]["geometry"] = (
                        nonempty[0]["geometry"], default[0]["geometry"])
                    write_rows(root, "default_empty", "study", default)
                    write_rows(root, "nonempty", "study", nonempty)
                elif kind == "bounds_geometry":
                    changed = rows(root, "nonempty", "bounds")
                    changed[0]["geometry"] = rows(root, "nonempty", "study")[0]["geometry"]
                    write_rows(root, "nonempty", "bounds", changed)
                elif kind == "exclusion_geometry":
                    changed = rows(root, "nonempty", "exclusion_inputs")
                    changed[0]["geometry"] = changed[1]["geometry"]
                    write_rows(root, "nonempty", "exclusion_inputs", changed)
                elif kind == "fact":
                    manifest_edit(root, lambda value: value["cases"][1].__setitem__(
                        "parcel_1_pairwise_equals_union_difference", True))
                elif kind == "declared_empty":
                    changed = rows(root, "nonempty", "final")[:1]
                    for answer in ("final", "complete"):
                        write_rows(root, "default_empty", answer, changed)
                elif kind == "complete_only":
                    changed = rows(root, "nonempty", "complete")
                    changed[0]["parcel_id"] = 6
                    write_rows(root, "nonempty", "complete", changed)
                elif kind in ("bounds_id", "exclusion_id", "station_id"):
                    answer, key = {"bounds_id": ("bounds", "parcel_count"),
                                   "exclusion_id": ("exclusion_inputs", "exclusion_id"),
                                   "station_id": ("station_buffers", "station_id")}[kind]
                    changed = rows(root, "nonempty", answer)
                    changed[0][key] = 99
                    write_rows(root, "nonempty", answer, changed)
                elif kind == "null_geometry":
                    changed = rows(root, "nonempty", "final")
                    changed[0]["geometry"] = None
                    original = pq.read_table(root / "nonempty-final.parquet").schema
                    write_rows(root, "nonempty", "final", changed,
                               schema=original.set(1, pa.field("geometry", pa.binary(), nullable=True)))
                else:
                    for answer in ("final", "complete"):
                        write_rows(root, "nonempty", answer, [])
                rehash(root)
                with self.assertRaises(ValueError):
                    TOOL.check_assets(root)
                if kind.startswith("crossing_"):
                    path.write_bytes(original)
                    rehash(root)
                    TOOL.check_assets(root)
                for name, content in originals.items():
                    (root / name).write_bytes(content)
                self.assertEqual(TOOL.check_assets(root), TOOL.check_assets())
                self.assertEqual(TOOL.check_assets()["rows_sha256"],
                                 json.loads((FIXTURE / "manifest.json").read_text())["rows_sha256"])

        for case in ("default_empty", "nonempty"):
            for direction in (1, -1):
                with self.subTest(case=case, direction=direction), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                    changed = rows(root, case, "station_buffers")
                    ring = list(TOOL._rings(changed[0]["geometry"], rectilinear=False)[0][0])
                    body = ring[:-1]
                    cycle = body[5:] + body[:5] if direction == 1 else list(reversed(body[5:] + body[:5]))
                    changed[0]["geometry"] = TOOL.inputs.wkb.polygon([cycle + [cycle[0]]])
                    write_rows(root, case, "station_buffers", changed)
                    rehash(root)
                    TOOL.check_assets(root)

    def test_sql_parameter_authority(self):
        def reject_and_restore(name: str, operation: str, changed: str) -> None:
            with self.subTest(name=name, operation=operation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(FIXTURE, root, dirs_exist_ok=True)
                path = root / name
                path.write_text(changed)
                rehash(root)
                manifest = json.loads((root / "manifest.json").read_text())
                self.assertEqual(manifest["sha256"][name], TOOL.digest(path.read_bytes()))
                self.assertEqual(manifest["rows_sha256"],
                                 json.loads((FIXTURE / "manifest.json").read_text())["rows_sha256"])
                with self.assertRaisesRegex(ValueError, "SQL operator authority"):
                    TOOL.sql_asset(name, 0.2, root)
                with self.assertRaisesRegex(ValueError, "SQL operator authority"):
                    TOOL.check_assets(root)
                path.write_bytes((FIXTURE / name).read_bytes())
                rehash(root)
                TOOL.check_assets(root)

        for name in ("complete.sql", "staged.sql"):
            for inset in (0.2, 0.02):
                with self.subTest(name=name, inset=inset):
                    sql = TOOL.sql_asset(name, inset)
                    self.assertIn(str(inset), sql)
                    self.assertIn("quad_segs=8", sql)
            for old, new in (("200.0", "201.0"), ("quad_segs=8", "quad_segs=7")):
                with self.subTest(name=name, replacement=new), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / name).write_text((FIXTURE / name).read_text().replace(old, new))
                    with self.assertRaisesRegex(ValueError, "parameter authority"):
                        TOOL.sql_asset(name, 0.2, root)
            buffer = ("ST_Buffer(ST_GeomFromWKB(t.geometry, 0), p.station_radius, 'quad_segs=8')"
                      if name == "complete.sql" else
                      "ST_Buffer(ST_GeomFromWKB(geometry, 0), 200.0, 'quad_segs=8')")
            replacements = (
                ("difference", "ST_Difference(c.geom, e.geom) AS geom", "c.geom AS geom"),
                ("clip", "ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom)",
                 "ST_GeomFromWKB(p.geometry, 0)"),
                ("union", "ST_Union(geom) AS geom",
                 "ST_Union(geom) FILTER (WHERE exclusion_id = 1) AS geom"),
                ("buffer", buffer, f"ST_Envelope({buffer})"),
                ("selection", "AND EXISTS (", "OR EXISTS ("),
            )
            for operation, old, new in replacements:
                sql = (FIXTURE / name).read_text()
                self.assertEqual(sql.count(old), 1)
                reject_and_restore(name, operation, sql.replace(old, new))
            sql = (FIXTURE / name).read_text()
            exclusion = "exclusion_inputs" if name == "complete.sql" else "site_exclusion_inputs"
            suitable = ("FROM clipped c CROSS JOIN exclusion_union e" if name == "complete.sql"
                        else "FROM site_clipped c CROSS JOIN site_exclusion_union e")
            inset = "* p.inset_fraction" if name == "complete.sql" else "* 0.2"
            clip_filter = "AND ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom)"
            for operation, old, new, count in (
                ("one_exclusion_where", f"FROM {exclusion}", f"FROM {exclusion} WHERE exclusion_id = 1", 1),
                ("removed_clip_predicate", clip_filter, "", 1),
                ("neutralized_inset", inset, f"{inset} * 0", 4),
                ("suitable_where", suitable, f"{suitable} WHERE c.parcel_id <> 2", 1),
            ):
                self.assertEqual(sql.count(old), count)
                reject_and_restore(name, operation, sql.replace(old, new, 1))
            stripped = sql.rstrip()
            trailing_or_true = (stripped[:-1] + " OR TRUE;" if name == "staged.sql"
                                else stripped + " OR TRUE")
            terminator = (stripped[:-1] if name == "staged.sql" else stripped + ";")
            for operation, changed in (
                ("trailing_or_true", trailing_or_true),
                ("leading_text", "/* leading */\n" + sql),
                ("trailing_text", sql + "/* trailing */\n"),
                ("terminator", terminator),
            ):
                reject_and_restore(name, operation, changed)


if __name__ == "__main__":
    unittest.main()
