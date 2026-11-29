#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check pinned SQL vegetation-corridor workflow captures.

Owns tests/fixtures/pilot-workflows/vegetation-corridor inputs, manifest and
complete/staged/control answers. Coordinates are planar SRID 0 XY units;
answers are unordered Int64/Int32/WKB row bags. check verifies retained
identity, inputs, answers and control discrimination offline without deriving
geometry.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import oracle_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/vegetation-corridor"
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2",
         "vegetation_corridor.py": "188a17d1214b60ffe0090ce8e655f031c2937f3f45e71bc7847ad8cbc47464f0",
         "_data.py": "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}
CORRIDOR_RADIUS = 10.0
CENTROID_RADIUS = 1.0
SEGMENTS = inputs.PARAMETERS["buffer_segments_per_quadrant"]
PARAMETERS = {"corridor_radius": CORRIDOR_RADIUS, "centroid_radius": CENTROID_RADIUS,
              "segments_per_quadrant": SEGMENTS}
SPACE = {"srid": 0, "axes": ["x", "y"], "units": "coordinate units"}
CASES = (("default", "lines.parquet", False),
         ("disjoint_corridor", "lines_far.parquet", True),
         ("no_lines", "lines_empty.parquet", True))
STAGES = ("buffered", "dissolved", "corridor", "vegetation", "intersected", "clipped",
          "centroid_buffers", "pole_join")
CONTROLS = ("wrong_unrepaired", "wrong_undissolved", "wrong_pole_once")
ANSWERS = (*STAGES, "complete", *CONTROLS)
VEGETATION = (("veg_id", pa.int64()), ("veg_class", pa.int32()))
FIELDS = {
    "buffered": (("line_id", pa.int64()), ("corridor_id", pa.int64())),
    "dissolved": (("corridor_id", pa.int64()),),
    "corridor": (("corridor_id", pa.int64()),),
    "vegetation": VEGETATION, "intersected": VEGETATION, "clipped": VEGETATION,
    "centroid_buffers": (("veg_id", pa.int64()),),
    "pole_join": (("pole_id", pa.int64()), ("veg_id", pa.int64())),
    "complete": VEGETATION, "wrong_unrepaired": VEGETATION, "wrong_undissolved": VEGETATION,
    "wrong_pole_once": (("pole_id", pa.int64()),),
}
PG_TYPES = {answer: tuple("integer" if kind == pa.int32() else "bigint" for _, kind in fields) +
            ("geometry",) for answer, fields in FIELDS.items()}
NULLABLE_GEOMETRY = {"buffered", "vegetation"}
POINT_ANSWERS = {"pole_join", "wrong_pole_once"}
COMPARISON = {"rows": "unordered full typed row multiset, exact scalars and WKB",
              "controls": "each control differs from its answer, on the control's columns, as a full-row WKB bag"}
CONTROLLED = {"wrong_unrepaired": "clipped", "wrong_undissolved": "clipped", "wrong_pole_once": "pole_join"}
CONTROL_SQL = {
    "wrong_unrepaired": (
        "CREATE TEMP VIEW vc_wrong_unrepaired AS SELECT veg_id, veg_class, geom FROM ("
        "SELECT v.veg_id, v.veg_class, ST_CollectionExtract(ST_Intersection("
        "ST_GeomFromWKB(v.geometry, 0), c.geom), 3) AS geom FROM vegetation v "
        "CROSS JOIN vc_corridor c WHERE ST_Intersects(ST_GeomFromWKB(v.geometry, 0), c.geom)"
        ") s WHERE NOT ST_IsEmpty(geom)"),
    "wrong_undissolved": (
        "CREATE TEMP VIEW vc_wrong_undissolved AS SELECT veg_id, veg_class, geom FROM ("
        "SELECT v.veg_id, v.veg_class, ST_CollectionExtract(ST_Intersection(v.geom, b.geom), 3) "
        "AS geom FROM vc_vegetation v JOIN vc_buffered b ON ST_Intersects(v.geom, b.geom)"
        ") s WHERE NOT ST_IsEmpty(geom)"),
    "wrong_pole_once": (
        "CREATE TEMP VIEW vc_wrong_pole_once AS SELECT p.pole_id, "
        "ST_GeomFromWKB(p.geometry, 0) AS geom FROM poles p WHERE EXISTS ("
        "SELECT 1 FROM vc_centroid_buffers b WHERE ST_Within(ST_GeomFromWKB(p.geometry, 0), b.geom))"),
}

wkb = inputs.wkb


SHARED_INPUTS = (f"{inputs.TINY.relative_to(ROOT).as_posix()}/inputs.json",)


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _metadata(kinds: list[str]) -> dict[bytes, bytes]:
    geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {
        "geometry": {"encoding": "WKB", "geometry_types": kinds, "crs": None}}}
    return {b"geo": encoded(geo), b"cugeo:space": encoded(SPACE)}


INPUT_FIELDS = {"lines": (("line_id", pa.int64()),), "vegetation": VEGETATION,
                "poles": (("pole_id", pa.int64()),)}
INPUT_KINDS = {"lines": ["LineString"], "vegetation": ["Polygon"], "poles": ["Point"]}
INPUT_FILES = {"lines.parquet": "lines", "lines_far.parquet": "lines",
               "lines_empty.parquet": "lines", "vegetation.parquet": "vegetation",
               "poles.parquet": "poles"}


def input_schema(layer: str) -> pa.Schema:
    return pa.schema([*(pa.field(name, kind, nullable=False) for name, kind in INPUT_FIELDS[layer]),
                      pa.field("geometry", pa.binary(), nullable=True)],
                     metadata=_metadata(INPUT_KINDS[layer]))


def schema(answer: str) -> pa.Schema:
    kinds = (["Point"] if answer in POINT_ANSWERS else
             ["Polygon"] if answer in ("buffered", "centroid_buffers") else ["Polygon", "MultiPolygon"])
    return pa.schema([*(pa.field(name, kind, nullable=False) for name, kind in FIELDS[answer]),
                      pa.field("geometry", pa.binary(), nullable=answer in NULLABLE_GEOMETRY)],
                     metadata=_metadata(kinds))


def _square(x0: float, y0: float, x1: float, y1: float) -> bytes:
    return wkb.polygon([wkb.square(x0, y0, x1, y1)])


def input_rows() -> dict[str, list[dict]]:
    lines = [(1, wkb.line([(0, 0), (100, 0)])), (2, wkb.line([(50, -30), (50, 30)])),
             (3, wkb.line([(0, 60), (100, 60)])), (4, None), (5, wkb.line([]))]
    hole_outside_shell = wkb.polygon([wkb.square(10, -5, 16, 1), wkb.square(12, 3, 14, 6)])
    nested_holes = wkb.polygon([wkb.square(20, -5, 30, 5), wkb.square(22, -3, 28, 3),
                                wkb.square(24, -1, 26, 1)])
    vegetation = [(10, 1, _square(45, -5, 55, 5)), (11, 1, _square(50, 0, 52, 2)),
                  (12, 2, hole_outside_shell), (13, 3, _square(70, 5, 80, 20)),
                  (14, 3, _square(85, -20, 90, 80)), (15, 4, _square(30, 10, 36, 16)),
                  (16, 4, _square(200, 200, 210, 210)), (17, 5, None),
                  (18, 5, wkb.polygon([])), (19, 2, nested_holes)]
    poles = [(1, (50.6, 0.5)), (2, (75.2, 7.5)), (3, (13.0, -0.5)), (4, (500.0, 500.0)),
             (5, None), (6, (87.5, 30.5)), (7, (25.0, 0.5))]
    return {
        "lines.parquet": [{"line_id": i, "geometry": g} for i, g in lines],
        "lines_far.parquet": [{"line_id": 1, "geometry": wkb.line([(1000, 1000), (1100, 1000)])}],
        "lines_empty.parquet": [],
        "vegetation.parquet": [{"veg_id": i, "veg_class": c, "geometry": g} for i, c, g in vegetation],
        "poles.parquet": [{"pole_id": i, "geometry": None if xy is None else wkb.point(xy)}
                          for i, xy in poles],
    }


def input_table(file: str) -> pa.Table:
    return pa.Table.from_pylist(input_rows()[file], schema=input_schema(INPUT_FILES[file]))


def sql_asset(name: str, root: Path = FIXTURE) -> str:
    if name not in ("complete.sql", "staged.sql"):
        raise ValueError("undeclared vegetation-corridor SQL asset")
    sql = (root / name).read_text().strip().rstrip(";")
    if (sql.count(f"{CORRIDOR_RADIUS}, 'quad_segs={SEGMENTS}'") != 1 or
            sql.count(f"quad_segs={SEGMENTS}") != (2 if name == "staged.sql" else 1) or
            sql.count("ST_MakeValid(") != 2 or sql.count("ST_Union(") != 1 or
            sql.count("ST_Intersection(") != 1):
        raise ValueError(f"{name}: buffer, repair, dissolve or overlay authority differs")
    if name == "staged.sql":
        if sql.count(f"{CENTROID_RADIUS}, 'quad_segs={SEGMENTS}'") != 1:
            raise ValueError("staged.sql: centroid buffer authority differs")
        views = re.findall(r"^CREATE TEMP VIEW ([a-z_]+) AS$", sql, re.M)
        if views != [f"vc_{stage}" for stage in STAGES] or sql.count(";") != len(STAGES) - 1:
            raise ValueError("staged.sql: stage declarations differ")
    return sql


def _sources(lines: str, root: Path = FIXTURE) -> tuple[capture.Source, ...]:
    return (
        capture.Source("lines", pq.read_table(root / lines), (("line_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("vegetation", pq.read_table(root / "vegetation.parquet"),
                       (("veg_id", "bigint"), ("veg_class", "integer"), ("geometry", "bytea"))),
        capture.Source("poles", pq.read_table(root / "poles.parquet"),
                       (("pole_id", "bigint"), ("geometry", "bytea"))),
    )


def _captures(root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stored answer's name, setup SQL and view, in capture order: the stages, the complete
    statement and the controls."""
    staged = sql_asset("staged.sql", root)
    return [*((stage, staged, f"vc_{stage}") for stage in STAGES),
            ("complete", f"CREATE TEMP VIEW vc_complete AS {sql_asset('complete.sql', root)}", "vc_complete"),
            *((control, f"{staged};{CONTROL_SQL[control]}", f"vc_{control}") for control in CONTROLS)]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL that loaded each case's sources, then captured every stored answer, in order."""
    return "\n".join(text for _, lines, _ in CASES for text in (
        capture.load_sql(_sources(lines, root)),
        *(capture.stage_sql(setup, view, FIELDS[answer], PG_TYPES[answer], schema(answer))
          for answer, setup, view in _captures(root)))) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def _bag(table: pa.Table) -> Counter:
    return Counter(tuple(row.values()) for row in table.to_pylist())


def _projected_bag(table: pa.Table, columns: list[str]) -> Counter:
    return Counter(tuple(row[column] for column in columns) for row in table.to_pylist())


def _check_case(name: str, declared_empty: bool, tables: dict[str, pa.Table]) -> None:
    """Check relations between retained captures; never derive geometry."""
    if _bag(tables["clipped"]) != _bag(tables["complete"]):
        raise ValueError(f"{name}: complete and staged final full rows differ")
    if declared_empty != (tables["clipped"].num_rows == 0):
        raise ValueError(f"{name}: declared empty answer differs")
    if declared_empty:
        return
    for control, answer in CONTROLLED.items():
        columns = tables[control].column_names
        if _bag(tables[control]) == _projected_bag(tables[answer], columns):
            raise ValueError(f"{name}: {control} equals {answer}; the control does not discriminate")


FIELD_KEYS = {"generator", "donor", "parameters", "space", "comparison", "cases", "rows_sha256"}


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    if (set(oracle_manifest.fields_of(manifest)) != FIELD_KEYS or
            manifest["generator"] != "tools/vegetation_corridor_file_fixture.py" or
            manifest["donor"] != DONOR or
            manifest["parameters"] != PARAMETERS or manifest["space"] != SPACE or
            manifest["comparison"] != COMPARISON):
        raise ValueError("vegetation-corridor provenance or parameter contract differs")
    expected = {"complete.sql", "staged.sql", *INPUT_FILES,
                *(f"{case}-{answer}.parquet" for case, *_ in CASES for answer in ANSWERS)}
    oracle_manifest.check(root, manifest, names=expected, inputs=SHARED_INPUTS,
                          tables={file: input_table(file) for file in INPUT_FILES}, capture=lambda: capture_sql(root))
    for name in ("complete.sql", "staged.sql"):
        sql_asset(name, root)
    answer_tables, compared = {}, 0
    if len(manifest["cases"]) != len(CASES):
        raise ValueError("vegetation-corridor case catalogue differs")
    for case, (name, lines, declared_empty) in zip(manifest["cases"], CASES):
        if (set(case) != {"name", "lines", "declared_empty", "rows"} or
                (case["name"], case["lines"], case["declared_empty"]) != (name, lines, declared_empty) or
                set(case["rows"]) != set(ANSWERS)):
            raise ValueError(f"{name}: case contract differs")
        tables = {}
        for answer in ANSWERS:
            file = f"{name}-{answer}.parquet"
            table = pq.read_table(root / file)
            if (not table.schema.equals(schema(answer), check_metadata=True) or
                    table.num_rows != case["rows"][answer]):
                raise ValueError(f"{file}: answer schema or count differs")
            tables[answer] = answer_tables[file] = table
            compared += table.num_rows
        _check_case(name, declared_empty, tables)
    if compared == 0:
        raise ValueError("zero compared vegetation-corridor rows")
    if capture.answer_digest(answer_tables) != manifest["rows_sha256"]:
        raise ValueError("vegetation-corridor answer rows differ from the recorded digest")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check"])
    parser.parse_args()
    try:
        check_assets()
    except (ValueError, FileNotFoundError, OSError) as error:
        print(f"vegetation-corridor check: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"vegetation-corridor check: {len(CASES)} cases")


if __name__ == "__main__":
    main()
