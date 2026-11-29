#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the planar network reference corpus in pilot-workflows/network.

Owns the two network case inputs, manifest.json and <case>-<stage>.parquet.
The authored complete.sql and staged.sql read source WKB independently. Answers
retain Int64 group and segment IDs, NULL versus typed EMPTY WKB, and row bags.
`source_check` and `check_assets` use no service; `check_assets` reads the
fixture only: the reference identity, the sha256 of every stored file, of the
shared inputs and of the capture SQL (tools/oracle_manifest.py), and the SQL,
input values and answer rings against the generator.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry_makevalid_oracle as wkb_reader  # noqa: E402
import manifest_cases  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import staged_sql  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import oracle_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/network"
CASES = ("default", "empty_network", "null_empty")
STAGES = ("source", "buffered", "grouped", "admin_union", "raw_clip",
          "selected_clip", "complete", "wrong_ungrouped", "wrong_per_segment")
FIELDS = {
    "source": (("segment_id", pa.int64(), False),),
    "buffered": (("segment_id", pa.int64(), False), ("group", pa.int64(), False)),
    "grouped": (("group", pa.int64(), False), ("segment_id", pa.int64(), True)),
    "admin_union": (),
    "raw_clip": (("group", pa.int64(), False), ("segment_id", pa.int64(), False),
                 ("selected", pa.bool_(), True)),
    "selected_clip": (("group", pa.int64(), False), ("segment_id", pa.int64(), False)),
    "complete": (("group", pa.int64(), False), ("segment_id", pa.int64(), False)),
    "wrong_ungrouped": (("group", pa.int64(), False), ("segment_id", pa.int64(), True)),
    "wrong_per_segment": (("group", pa.int64(), False), ("segment_id", pa.int64(), False),
                          ("topologically_equal", pa.bool_(), False)),
}
PG_TYPES = {stage: tuple("boolean" if kind == pa.bool_() else "bigint" for _, kind, _ in fields) +
            ("geometry",) for stage, fields in FIELDS.items()}
NULLABLE_GEOMETRY = {"source", "buffered", "grouped", "raw_clip", "wrong_ungrouped"}
EXPECTED_ROWS = {
    "default": (3, 3, 1, 1, 1, 1, 1, 1, 3),
    "empty_network": (0, 0, 0, 1, 0, 0, 0, 1, 0),
    "null_empty": (2, 2, 1, 1, 1, 0, 0, 1, 0),
}
INPUT_FILES = ("inputs.json", "network.parquet", "admin_boundary.parquet")
SHARED_INPUTS = tuple(f"{inputs.TINY.relative_to(ROOT).as_posix()}/{name}" for name in INPUT_FILES)
LOCAL_INPUTS = {"empty_network": "network_empty.parquet",
                "null_empty": "network_null_empty.parquet"}
COMPARISON = {"rows": "unordered full-row occurrence bag; exact Int64 IDs and WKB between SQL forms",
              "geometry": "bounded finite XY ring/source checks offline; full source-expression WKB EXCEPT ALL live"}
SQL_AUTHORITY = {
    "complete.sql": """
        WITH source AS (
            SELECT segment_id, ST_GeomFromWKB(geometry, 0) AS geom FROM network
        ), buffered AS (
            SELECT segment_id, 0::bigint AS "group",
                   ST_Buffer(geom, 25.0, 'quad_segs=8') AS geom FROM source
        ), grouped AS (
            SELECT "group", MIN(segment_id) AS segment_id, ST_Union(geom) AS geom
            FROM buffered GROUP BY "group"
        ), admin_union AS (
            SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary
        ), raw_clip AS (
            SELECT g."group", g.segment_id, ST_Intersection(g.geom, a.geom) AS geom,
                   ST_Intersects(g.geom, a.geom) AS selected
            FROM grouped g CROSS JOIN admin_union a
        )
        SELECT "group", segment_id, geom FROM raw_clip WHERE selected;
    """,
    "staged.sql": """
        CREATE TEMP VIEW network_source AS
        SELECT segment_id, ST_GeomFromWKB(geometry, 0) AS geom FROM network;
        CREATE TEMP VIEW network_buffered AS
        SELECT segment_id, 0::bigint AS "group",
               ST_Buffer(geom, 25.0, 'quad_segs=8') AS geom FROM network_source;
        CREATE TEMP VIEW network_grouped AS
        SELECT "group", MIN(segment_id) AS segment_id, ST_Union(geom) AS geom
        FROM network_buffered GROUP BY "group";
        CREATE TEMP VIEW network_admin_union AS
        SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary;
        CREATE TEMP VIEW network_raw_clip AS
        SELECT g."group", g.segment_id, ST_Intersects(g.geom, a.geom) AS selected,
               ST_Intersection(g.geom, a.geom) AS geom
        FROM network_grouped g CROSS JOIN network_admin_union a;
        CREATE TEMP VIEW network_selected_clip AS
        SELECT "group", segment_id, geom FROM network_raw_clip WHERE selected;
        CREATE TEMP VIEW network_wrong_ungrouped AS
        SELECT 0::bigint AS "group", MIN(segment_id) AS segment_id, ST_Union(geom) AS geom
        FROM network_buffered;
        CREATE TEMP VIEW network_wrong_per_segment AS
        SELECT b."group", b.segment_id,
               ST_Equals(ST_Intersection(b.geom, a.geom), c.geom) AS topologically_equal,
               ST_Intersection(b.geom, a.geom) AS geom
        FROM network_buffered b CROSS JOIN network_admin_union a
        CROSS JOIN network_selected_clip c
        WHERE c."group" = b."group" AND ST_Intersects(b.geom, a.geom);
    """,
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def schema(stage: str) -> pa.Schema:
    geo = json.loads(inputs.schema("network").metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = ["Polygon", "MultiPolygon"]
    if stage == "source":
        geo["columns"]["geometry"]["geometry_types"] = ["LineString"]
    metadata = dict(inputs.schema("network").metadata)
    metadata[b"geo"] = json.dumps(geo, sort_keys=True, separators=(",", ":")).encode()
    return pa.schema([*(pa.field(name, kind, nullable=nullable)
                        for name, kind, nullable in FIELDS[stage]),
                      pa.field("geometry", pa.binary(), nullable=stage in NULLABLE_GEOMETRY)],
                     metadata=metadata)


def case_rows(name: str) -> list[dict]:
    if name == "empty_network":
        return []
    if name == "null_empty":
        return [{"segment_id": 0, "geometry": None},
                {"segment_id": 1, "geometry": inputs.wkb.line([])}]
    if name == "default":
        return inputs.tiny_rows()["network"]
    raise ValueError(f"unknown network case {name}")


def case_table(name: str) -> pa.Table:
    return pa.Table.from_pylist(case_rows(name), schema=inputs.schema("network"))


def case_bytes(name: str) -> bytes:
    return capture.parquet_bytes(case_table(name))


def source_check(root: Path = FIXTURE) -> dict:
    source = inputs.check(inputs.TINY)
    if source["parameters"]["network_radius"] != 25.0 or \
            source["parameters"]["buffer_segments_per_quadrant"] != 8:
        raise ValueError("network parameter authority differs")
    for name, file in LOCAL_INPUTS.items():
        if not pq.read_table(root / file).equals(case_table(name), check_metadata=True):
            raise ValueError(f"{name}: generated input differs")
    for name in CASES:
        rows = (pq.read_table(inputs.TINY / "network.parquet") if name == "default" else
                pq.read_table(root / LOCAL_INPUTS[name])).to_pylist()
        ids = [row["segment_id"] for row in rows]
        if ids != sorted(ids) or len(ids) != len(set(ids)) or any(
                type(value) is not int or value < 0 for value in ids):
            raise ValueError(f"{name}: segment IDs must be ordered, distinct non-NULL Int64")
        if rows != case_rows(name):
            raise ValueError(f"{name}: source rows differ")
    for file in ("complete.sql", "staged.sql"):
        sql = (root / file).read_text()
        if sql.count("25.0") != 1 or sql.count("quad_segs=8") != 1:
            raise ValueError(f"{file}: network parameter differs")
        if " ".join(sql.split()) != " ".join(SQL_AUTHORITY[file].split()):
            raise ValueError(f"{file}: fixed network SQL differs")
    return source


def prepare_inputs() -> None:
    inputs.check(inputs.TINY)
    for name, file in LOCAL_INPUTS.items():
        (FIXTURE / file).write_bytes(case_bytes(name))
    source_check()


def _sources(name: str, root: Path = FIXTURE) -> tuple[capture.Source, ...]:
    network = (pq.read_table(inputs.TINY / "network.parquet") if name == "default" else
               pq.read_table(root / LOCAL_INPUTS[name]))
    admin = pq.read_table(inputs.TINY / "admin_boundary.parquet")
    if not admin.schema.equals(inputs.schema("admin_boundary"), check_metadata=True):
        raise ValueError("admin source schema differs")
    return (
        capture.Source("network", network,
                       (("segment_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("admin_boundary", admin,
                       (("admin_id", "bigint"), ("admin_name", "text"),
                        ("geometry", "bytea"))),
    )


def _declaration(stage: str) -> tuple:
    declared = schema(stage)
    scalars = tuple((field.name, field.type) for field in list(declared)[:-1])
    return scalars, PG_TYPES[stage], declared


def _stages(root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stage's setup SQL, view and name, in capture order."""
    staged = sql_asset("staged.sql", root)
    return [*((staged, f"network_{stage}", stage) for stage in STAGES if stage != "complete"),
            (f"CREATE TEMP VIEW network_complete AS {sql_asset('complete.sql', root)}",
             "network_complete", "complete")]


def capture_sql(root: Path = FIXTURE) -> str:
    """The capture SQL for each case, in order: its source load, then every stage's
    capture. The independent relationship queries only verify and are not part of it."""
    return "\n".join(text for name in CASES for text in (
        capture.load_sql(_sources(name, root)),
        *(capture.stage_sql(setup, view, *_declaration(stage)) for setup, view, stage in _stages(root)))) + "\n"


def sql_asset(name: str, root: Path = FIXTURE) -> str:
    return (root / name).read_text().strip().rstrip(";")


def stage_queries() -> tuple[tuple[str, str], ...]:
    """Return the authored staged.sql SELECTs in dependency order, without ``complete``."""
    return staged_sql.stage_queries(sql_asset("staged.sql"),
                                    tuple(stage for stage in STAGES if stage != "complete"),
                                    prefix="network_")


def _projection(stage: str, relation: str) -> str:
    fields = [name for name, _, _ in FIELDS[stage]]
    expressions = [f'"{name}"' for name in fields]
    return f"SELECT {', '.join(expressions + ['ST_AsBinary(geom) AS geometry'])} FROM {relation}"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": list(CASES)}}


def _case_input(name: str) -> Path:
    return inputs.TINY / "network.parquet" if name == "default" else FIXTURE / LOCAL_INPUTS[name]


def _tree(blob: bytes | None):
    return wkb_reader.decode(None if blob is None else blob.hex())


def _points(ring):
    return [tuple(struct.unpack(">d", bytes.fromhex(value))[0] for value in point)
            for point in ring]


def _geometry(blob: bytes | None, families: set[int], *, empty: bool = False) -> list[list[tuple]]:
    tree = _tree(blob)
    if tree is None:
        if families:
            raise ValueError("unexpected NULL geometry")
        return []
    family, axes, srid, value = tree
    if family not in families or axes != 0 or srid != 0:
        raise ValueError("geometry family, axes or SRID differs")
    polygons = [tree] if family == 3 else value if family == 6 else []
    rings = []
    for polygon in polygons:
        if polygon[:3] != [3, 0, 0]:
            raise ValueError("mixed polygon family")
        for raw in polygon[3]:
            ring = _points(raw)
            if (len(ring) < 4 or ring[0] != ring[-1] or
                    not all(math.isfinite(x) and math.isfinite(y) for x, y in ring)):
                raise ValueError("invalid polygon ring")
            rings.append(ring)
    if empty != (not rings):
        raise ValueError("geometry EMPTY status differs")
    return rings


def _inside_rectangle(rings, box):
    x0, y0, x1, y1 = box
    return all(x0 - 1e-9 <= x <= x1 + 1e-9 and y0 - 1e-9 <= y <= y1 + 1e-9
               for ring in rings for x, y in ring)


def _same_cycle(actual, expected, tolerance: float = 1e-8) -> bool:
    if len(actual) != len(expected) or actual[0] != actual[-1]:
        return False
    body, target = actual[:-1], expected[:-1]
    def close(a, b):
        return abs(a[0] - b[0]) <= tolerance and abs(a[1] - b[1]) <= tolerance
    return any(all(close(body[(offset + direction * index) % len(body)], point)
                   for index, point in enumerate(target))
               for direction in (1, -1) for offset in range(len(body)))


def _capsule(endpoints: list[tuple[float, float]]) -> list[tuple[float, float]]:
    (ax, ay), (bx, by) = endpoints
    angle = math.atan2(by - ay, bx - ax)
    radius = 25.0
    def point(x, y, theta):
        return (x + radius * math.cos(theta), y + radius * math.sin(theta))
    top = angle + math.pi / 2
    bottom = angle - math.pi / 2
    vertices = ([point(ax, ay, top), point(bx, by, top)] +
                [point(bx, by, top - math.pi * index / 16) for index in range(1, 17)] +
                [point(ax, ay, bottom)] +
                [point(ax, ay, bottom - math.pi * index / 16) for index in range(1, 17)])
    vertices[-1] = vertices[0]
    return vertices


def _distance(point, endpoints):
    (x, y), ((ax, ay), (bx, by)) = point, endpoints
    dx, dy = bx - ax, by - ay
    fraction = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(x - ax - fraction * dx, y - ay - fraction * dy)


def _contains(rings, point):
    x, y = point
    inside = False
    for ring in rings:
        hit = False
        for (ax, ay), (bx, by) in zip(ring, ring[1:]):
            if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                hit = not hit
        inside |= hit
    return inside


def _check_membership(rings, lines, *, clipped: bool) -> None:
    samples = (-40, -32, -28, -26, -24, -16, -14, -8, 0, 8, 14, 16,
               24, 26, 28, 32, 40, 375, 385, 395, 405, 415, 425, 435)
    compared = 0
    for x in samples:
        for y in samples:
            distances = [_distance((x, y), line) for line in lines]
            if any(abs(distance - 25.0) < 1e-6 for distance in distances):
                continue
            expected = any(distance < 25.0 for distance in distances)
            if clipped:
                expected &= -15.0 <= x <= 600.0 and -15.0 <= y <= 600.0
            if _contains(rings, (x, y)) != expected:
                raise ValueError("source-derived network geometry membership differs")
            compared += 1
    if compared == 0:
        raise ValueError("no network geometry samples compared")


def _rows(root: Path, name: str, stage: str, expected: int) -> list[dict]:
    table = pq.read_table(root / f"{name}-{stage}.parquet")
    if not table.schema.equals(schema(stage), check_metadata=True) or table.num_rows != expected:
        raise ValueError(f"{name}-{stage}: schema or row domain differs")
    return table.to_pylist()


def _check_case(root: Path, name: str, counts: dict[str, int]) -> None:
    data = {stage: _rows(root, name, stage, counts[stage]) for stage in STAGES}
    expected_source = case_rows(name)
    if data["source"] != expected_source:
        raise ValueError(f"{name}: source full rows differ")
    if data["complete"] != data["selected_clip"]:
        raise ValueError(f"{name}: complete and selected full rows differ")
    if [(r["segment_id"], r["group"]) for r in data["buffered"]] != [
            (r["segment_id"], 0) for r in expected_source]:
        raise ValueError(f"{name}: buffered IDs or group differ")
    admin = inputs.tiny_rows()["admin_boundary"]
    if len(admin) != 1 or (admin[0]["admin_id"], admin[0]["admin_name"]) != (1, "Region A"):
        raise ValueError("admin source payload differs")
    admin_rings = _geometry(data["admin_union"][0]["geometry"], {3})
    source_admin = _geometry(admin[0]["geometry"], {3})
    if len(admin_rings) != 1 or len(source_admin) != 1 or \
            not _same_cycle(admin_rings[0], source_admin[0]):
        raise ValueError("admin union geometry differs from source polygon")
    box = (-15.0, -15.0, 600.0, 600.0)
    if name == "empty_network":
        if any(data[stage] for stage in STAGES if stage not in ("admin_union", "wrong_ungrouped")):
            raise ValueError("empty source manufactured a group or output")
        if data["wrong_ungrouped"] != [{"group": 0, "segment_id": None, "geometry": None}]:
            raise ValueError("empty ungrouped diagnostic differs")
        return
    if name == "null_empty":
        if data["buffered"][0]["geometry"] is not None:
            raise ValueError("NULL line buffer differs")
        _geometry(data["buffered"][1]["geometry"], {3}, empty=True)
        if data["grouped"][0]["group"] != 0 or data["grouped"][0]["segment_id"] != 0:
            raise ValueError("retained MIN or present group differs")
        _geometry(data["grouped"][0]["geometry"], {3}, empty=True)
        raw = data["raw_clip"][0]
        _geometry(raw["geometry"], {3}, empty=True)
        if (raw["group"], raw["segment_id"], raw["selected"]) != (0, 0, False) or data["selected_clip"]:
            raise ValueError("typed EMPTY clip row or selection differs")
        wrong_group = data["wrong_ungrouped"][0]
        if (wrong_group["group"], wrong_group["segment_id"]) != (0, 0) or data["wrong_per_segment"]:
            raise ValueError("NULL/EMPTY wrong-control rows differ")
        _geometry(wrong_group["geometry"], {3}, empty=True)
        return
    lines = []
    for source_row, buffered in zip(expected_source, data["buffered"]):
        rings = _geometry(buffered["geometry"], {3})
        if len(rings) != 1 or not _inside_rectangle(rings, (-100, -100, 500, 500)):
            raise ValueError("buffered line shape differs")
        line = _tree(source_row["geometry"])
        if line[:3] != [2, 0, 0] or len(line[3]) != 2:
            raise ValueError("source line shape differs")
        endpoints = _points(line[3])
        lines.append(endpoints)
        if not _same_cycle(rings[0], _capsule(endpoints)):
            raise ValueError("buffered line/source capsule differs")
    grouped = data["grouped"][0]
    if (grouped["group"], grouped["segment_id"]) != (0, 1):
        raise ValueError("grouped MIN payload differs")
    merged = _geometry(grouped["geometry"], {6})
    members = _tree(grouped["geometry"])[3]
    if len(members) != 2 or any(len(member[3]) != 1 for member in members) or \
            len(merged) != 2 or _inside_rectangle(merged, box):
        raise ValueError("dissolve topology or full extent differs")
    _check_membership(merged, lines, clipped=False)
    raw = data["raw_clip"][0]
    if (raw["group"], raw["segment_id"], raw["selected"]) != (0, 1, True):
        raise ValueError("raw clip row association differs")
    clipped = _geometry(raw["geometry"], {6})
    clipped_members = _tree(raw["geometry"])[3]
    if len(clipped_members) != 2 or any(len(member[3]) != 1 for member in clipped_members) or \
            len(clipped) != 2 or not _inside_rectangle(clipped, box) or clipped == merged:
        raise ValueError("raw clip topology or admin boundary differs")
    _check_membership(clipped, lines, clipped=True)
    if data["selected_clip"][0] != {"group": 0, "segment_id": 1,
                                    "geometry": raw["geometry"]}:
        raise ValueError("selected clip full row differs")
    wrong_group = data["wrong_ungrouped"][0]
    if (wrong_group["group"], wrong_group["segment_id"]) != (0, 1):
        raise ValueError("default ungrouped diagnostic differs")
    _geometry(wrong_group["geometry"], {6})
    wrong = data["wrong_per_segment"]
    if [(row["group"], row["segment_id"], row["topologically_equal"]) for row in wrong] != [
            (0, segment_id, False) for segment_id in (1, 2, 3)]:
        raise ValueError("per-segment clip discriminator rows differ")
    for row, line in zip(wrong, lines):
        wrong_rings = _geometry(row["geometry"], {3})
        if len(wrong_rings) != 1:
            raise ValueError("per-segment clip ring structure differs")
        _check_membership(wrong_rings, [line], clipped=True)
        if row["geometry"] == raw["geometry"]:
            raise ValueError("per-segment clip equals combined geometry")


def check_assets(root: Path = FIXTURE) -> dict:
    source = source_check(root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    expected_keys = {"generator", "parameters", "parameter_sha256", "space",
                     "comparison", "cases", "rows_sha256"}
    parameters = {"network_radius": 25.0, "buffer_segments_per_quadrant": 8}
    if (set(oracle_manifest.fields_of(manifest)) != expected_keys or manifest["generator"] != "tools/pilot_network_file_fixture.py" or
            manifest["parameters"] != parameters or manifest["space"] != source["space"] or
            manifest["comparison"] != COMPARISON or
            manifest["parameter_sha256"] != digest(json.dumps(
                parameters, sort_keys=True, separators=(",", ":")).encode())):
        raise ValueError("network manifest authority differs")
    expected_files = {"complete.sql", "staged.sql", *LOCAL_INPUTS.values(),
                      *(f"{case}-{stage}.parquet" for case in CASES for stage in STAGES)}
    oracle_manifest.check(root, manifest, names=expected_files, inputs=SHARED_INPUTS,
                          capture=lambda: capture_sql(root))
    tables = {}
    compared = 0
    for case in manifest["cases"]:
        name = case["name"]
        counts = dict(zip(STAGES, EXPECTED_ROWS[name]))
        if case != {"name": name, "source": _case_input(name).name, "rows": counts}:
            raise ValueError(f"{name}: case declaration differs")
        _check_case(root, name, counts)
        for stage in STAGES:
            file = f"{name}-{stage}.parquet"
            table = pq.read_table(root / file)
            tables[file] = table
            compared += table.num_rows
    if compared == 0 or capture.answer_digest(tables) != manifest["rows_sha256"]:
        raise ValueError("network answer full-row digest differs")
    return manifest
