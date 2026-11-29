# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier host qualification of planar insurance flood fixture rows."""

from __future__ import annotations

import collections
import hashlib
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import insurance_flood_file_fixture as fixture  # noqa: E402

ASSETS = ROOT / "tests/fixtures/rapids-workflows/insurance-flood"
SQL = ("complete.sql", "staged.sql")
LAYERS = ("parcels", "flood_zones", "admin_boundary")
BASE = ("parcel_id", "policy_class", "parcel_area")
PAIR = BASE + ("zone_id", "zone_type")
SCHEMA = {
    "clipped": BASE + ("geom",), "hits": PAIR + ("geom",),
    "candidates": BASE + ("geom",), "exposure": PAIR + ("geom",),
    "ratios": PAIR + ("geom", "wet_area", "flood_ratio"),
    "qualifying": PAIR + ("geom", "wet_area", "flood_ratio"),
    "risk": PAIR + ("geom", "wet_area", "flood_ratio"),
}


def polygons(blob: bytes) -> list[list[list[tuple[float, float]]]]:
    """Decode Polygon and MultiPolygon WKB in the planar tiny corpus."""
    if not blob:
        return []

    def read(offset: int):
        order = "<" if blob[offset] == 1 else ">"
        kind, = struct.unpack_from(order + "I", blob, offset + 1)
        offset += 5
        if kind == 3:
            count, = struct.unpack_from(order + "I", blob, offset)
            offset += 4
            rings = []
            for _ in range(count):
                size, = struct.unpack_from(order + "I", blob, offset)
                offset += 4
                ring = [struct.unpack_from(order + "dd", blob, offset + 16 * i)
                        for i in range(size)]
                offset += 16 * size
                rings.append(ring)
            return ([rings] if rings else []), offset
        if kind == 6:
            count, = struct.unpack_from(order + "I", blob, offset)
            offset += 4
            if not count:
                raise ValueError("empty MultiPolygon component list")
            result = []
            for _ in range(count):
                part_order = "<" if blob[offset] == 1 else ">"
                part_kind, = struct.unpack_from(part_order + "I", blob, offset + 1)
                if part_kind != 3:
                    raise ValueError(f"nonpolygonal MultiPolygon component {part_kind}")
                part, offset = read(offset)
                if not part:
                    raise ValueError("empty MultiPolygon component")
                result.extend(part)
            return result, offset
        raise ValueError(f"nonpolygonal WKB type {kind}")

    result, end = read(0)
    if end != len(blob):
        raise ValueError("trailing WKB bytes")
    return result


def inside_ring(x: float, y: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    for (ax, ay), (bx, by) in zip(ring, ring[1:]):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def cells(blob: bytes | None) -> frozenset[tuple[int, int]]:
    if blob is None:
        return frozenset()
    result = set()
    for shape in polygons(blob):
        if not shape:
            continue
        points = [point for ring in shape for point in ring]
        if any(x != int(x) or y != int(y) for x, y in points):
            raise ValueError("geometry leaves the integral planar corpus")
        for x in range(int(min(p[0] for p in points)), int(max(p[0] for p in points))):
            for y in range(int(min(p[1] for p in points)), int(max(p[1] for p in points))):
                if inside_ring(x + .5, y + .5, shape[0]) and not any(
                        inside_ring(x + .5, y + .5, hole) for hole in shape[1:]):
                    result.add((x, y))
    return frozenset(result)


def family(region: frozenset[tuple[int, int]]) -> int:
    remaining = set(region)
    components = 0
    while remaining:
        components += 1
        pending = [remaining.pop()]
        while pending:
            x, y = pending.pop()
            for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
    if not components:
        raise ValueError("empty polygonal region")
    return 3 if components == 1 else 6


def geometry(blob: bytes) -> tuple[int, frozenset[tuple[int, int]]]:
    kind_order = "<" if blob[0] == 1 else ">"
    kind, = struct.unpack_from(kind_order + "I", blob, 1)
    return kind, cells(blob)


def vertices(region: frozenset) -> set[tuple[int, int]]:
    return {(x + dx, y + dy) for x, y in region for dx in (0, 1) for dy in (0, 1)}


def touches(left: frozenset, right: frozenset) -> bool:
    return bool(vertices(left) & vertices(right))


def model(tables: dict[str, list[dict]], threshold: float) -> dict[str, list[dict]]:
    mask = frozenset().union(*(cells(r["geometry"]) for r in tables["admin_boundary"]))
    mask_vertices = vertices(mask)
    zones = [(r, cells(r["geometry"])) for r in tables["flood_zones"]]
    stages: dict[str, list[dict]] = {stage: [] for stage in SCHEMA}
    for source in tables["parcels"]:
        original = cells(source["geometry"])
        footprint = original & mask
        # An isolated boundary contact beside polygonal overlap makes a mixed collection.
        mixed = (vertices(original) & mask_vertices) - vertices(footprint)
        if not footprint or mixed:
            continue
        parcel = {"parcel_id": source["parcel_id"],
                  "policy_class": source["policy_class"],
                  "parcel_area": len(footprint), "geom": (family(footprint), footprint)}
        stages["clipped"].append(parcel)
        hits = []
        for zone, region in zones:
            if not region or not touches(footprint, region):
                continue
            pair = {**parcel, "zone_id": zone["zone_id"], "zone_type": zone["zone_type"]}
            hits.append(pair)
            stages["hits"].append(pair)
        if not hits:
            continue
        stages["candidates"].append(parcel)
        for hit in hits:
            zone_cells = next(region for zone, region in zones if zone["zone_id"] == hit["zone_id"])
            wet = footprint & zone_cells
            if not wet:
                continue
            exposure = {**hit, "geom": (family(wet), wet)}
            stages["exposure"].append(exposure)
            ratio = {**exposure, "wet_area": len(wet),
                     "flood_ratio": len(wet) / len(footprint)}
            stages["ratios"].append(ratio)
            if ratio["flood_ratio"] >= threshold:
                stages["qualifying"].append(ratio)
    for parcel_id in {r["parcel_id"] for r in stages["qualifying"]}:
        choices = [r for r in stages["qualifying"] if r["parcel_id"] == parcel_id]
        highest = max(r["flood_ratio"] for r in choices)
        stages["risk"].append(min((r for r in choices if r["flood_ratio"] == highest),
                                  key=lambda r: r["zone_id"]))
    return stages


def row_key(row: dict, columns: tuple[str, ...]) -> tuple:
    return tuple(row[key] for key in columns)


def checked(root: Path) -> dict:
    manifest = fixture.check_assets(root)
    tables = {name: pq.read_table(root / f"{name}.parquet").to_pylist() for name in LAYERS}
    for case in manifest["cases"]:
        expected = model(tables, case["threshold"])
        answers = json.loads((root / f'{case["name"]}-answers.json').read_text())
        if set(answers) != set(SCHEMA):
            raise ValueError(f'{case["name"]}: stage coverage differs')
        for stage, columns in SCHEMA.items():
            answer = answers[stage]
            types = ["bigint" if key.endswith("_id") else
                     "integer" if key in ("policy_class", "zone_type") else
                     "geometry" if key == "geom" else "double precision" for key in columns]
            if set(answer) != {"columns", "types", "rows"} or answer["columns"] != list(columns) or answer["types"] != types:
                raise ValueError(f'{case["name"]}/{stage}: schema differs')
            observed = []
            for row in answer["rows"]:
                if set(row) != set(columns):
                    raise ValueError(f'{case["name"]}/{stage}: row fields differ')
                decoded = {key: (geometry(bytes.fromhex(value)) if key == "geom" and value is not None
                                 else float(value) if key in ("parcel_area", "wet_area", "flood_ratio") and value is not None
                                 else value) for key, value in row.items()}
                observed.append(decoded)
            if collections.Counter(row_key(row, columns) for row in observed) != collections.Counter(
                    row_key(row, columns) for row in expected[stage]):
                raise ValueError(f'{case["name"]}/{stage}: row bag differs')
            if case["rows"][stage] != len(observed):
                raise ValueError(f'{case["name"]}/{stage}: declared count differs')
        if case["declared_empty"] != (len(expected["risk"]) == 0):
            raise ValueError(f'{case["name"]}: declared empty differs')
    return manifest


class InsuranceFloodFileFixture(unittest.TestCase):
    def test_all_retained_rows(self):
        manifest = checked(ASSETS)
        self.assertEqual({case["name"] for case in manifest["cases"]},
                         {"default", "threshold20", "declared_empty"})

    def test_corruption_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "insurance"
            shutil.copytree(ASSETS, root)

            def replace(name: str, mutate) -> None:
                path = root / name
                original = path.read_bytes()
                document = json.loads(original)
                mutate(document)
                path.write_text(json.dumps(document))
                manifest = json.loads((root / "manifest.json").read_text())
                manifest["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                for stage in fixture.STAGES:
                    manifest["cases"][0]["rows"][stage] = len(document[stage]["rows"])
                (root / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises((ValueError, SystemExit, KeyError, TypeError)):
                    checked(root)
                path.write_bytes(original)
                shutil.copy2(ASSETS / "manifest.json", root / "manifest.json")
                checked(root)

            replace("default-answers.json", lambda a: a["risk"]["rows"][0].update(parcel_id=999))
            replace("default-answers.json", lambda a: a["risk"]["rows"][0].update(parcel_id=5))
            replace("default-answers.json", lambda a: a["ratios"]["rows"][0].update(parcel_area="400"))
            replace("default-answers.json", lambda a: a["ratios"]["rows"][0].update(flood_ratio="0.36"))
            def wrong_winner(answers):
                answers["risk"]["rows"][0] = dict(answers["qualifying"]["rows"][0])

            replace("default-answers.json", wrong_winner)
            replace("default-answers.json", lambda a: a["hits"]["rows"].append(dict(a["hits"]["rows"][0])))
            replace("default-answers.json", lambda a: a["risk"]["rows"].append(dict(a["risk"]["rows"][0])))
            replace("default-answers.json", lambda a: a["hits"]["rows"].pop())
            replace("default-answers.json", lambda a: a["clipped"]["rows"][0].update(geom=None))
            replace("default-answers.json", lambda a: a["clipped"]["rows"][0].update(
                geom="010300000000000000"))
            replace("default-answers.json", lambda a: a["exposure"]["rows"][0].update(
                geom=a["exposure"]["rows"][2]["geom"]))

            def change_family(answers, kind, nested=None):
                row = answers["exposure"]["rows"][0]
                polygon = bytes.fromhex(row["geom"])
                if nested is not None:
                    polygon = struct.pack("<BII", 1, nested, 1) + polygon
                row["geom"] = (struct.pack("<BII", 1, kind, 1) + polygon).hex()

            replace("default-answers.json", lambda a: change_family(a, 6))
            replace("default-answers.json", lambda a: change_family(a, 7))
            replace("default-answers.json", lambda a: change_family(a, 6, nested=7))
            replace("default-answers.json", lambda a: a["risk"]["rows"][0].update(policy_class=999))
            replace("default-answers.json", lambda a: a["risk"]["rows"][0].update(policy_class=55))
            replace("default-answers.json", lambda a: a["risk"]["rows"][0].update(zone_type=1))
            replace("default-answers.json", lambda a: a["ratios"].update(types=[]))

            empty_path = root / "declared_empty-answers.json"
            empty = json.loads(empty_path.read_text())
            default = json.loads((root / "default-answers.json").read_text())
            empty["risk"]["rows"].append(default["risk"]["rows"][0])
            empty_path.write_text(json.dumps(empty))
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["sha256"][empty_path.name] = hashlib.sha256(empty_path.read_bytes()).hexdigest()
            manifest["cases"][2]["rows"]["risk"] = 1
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                checked(root)
            shutil.copy2(ASSETS / empty_path.name, empty_path)
            shutil.copy2(ASSETS / "manifest.json", root / "manifest.json")
            checked(root)

            manifest_path = root / "manifest.json"
            original_manifest = manifest_path.read_bytes()
            for mutate in (lambda a: a["cases"].pop(),
                           lambda a: a["reference"].update(postgis="wrong"),
                           lambda a: a["reference"].update(build="wrong"),
                           lambda a: a["input_sha256"].update({"tests/fixtures/pilot-workflow-inputs/inputs.json":
                                                               "0" * 64})):
                document = json.loads(original_manifest)
                mutate(document)
                manifest_path.write_text(json.dumps(document))
                with self.assertRaises((ValueError, SystemExit)):
                    checked(root)
                manifest_path.write_bytes(original_manifest)
                checked(root)

            for name in SQL:
                path = root / name
                original = path.read_bytes()
                path.write_bytes(original.replace(b">= 0.15::double precision", b"> 0.15::double precision"))
                with self.assertRaisesRegex(ValueError, f"{name} differs from its recorded sha256"):
                    checked(root)
                path.write_bytes(original)
                checked(root)

            for name in (f"{layer}.parquet" for layer in LAYERS):
                path = root / name
                original = path.read_bytes()
                table = pq.read_table(path)
                rows = table.to_pylist()
                key = next(key for key in rows[0] if key.endswith("_id"))
                rows[0][key] += 1
                pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path, compression="NONE")
                document = json.loads(original_manifest)
                document["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                manifest_path.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, f"rendered files: {name} differs in value from the generator"):
                    checked(root)
                path.write_bytes(original)
                manifest_path.write_bytes(original_manifest)
                checked(root)

            for name in ("complete.sql", "staged.sql", "parcels.parquet", "flood_zones.parquet",
                         "admin_boundary.parquet", "default-answers.json", "threshold20-answers.json",
                         "declared_empty-answers.json"):
                path = root / name
                original = path.read_bytes()
                path.unlink()
                with self.assertRaises((ValueError, SystemExit, FileNotFoundError)):
                    checked(root)
                path.write_bytes(original)
                checked(root)

            extra = root / "unexamined.json"
            extra.write_text("{}")
            with self.assertRaises((ValueError, SystemExit)):
                checked(root)
            extra.unlink()
            checked(root)
