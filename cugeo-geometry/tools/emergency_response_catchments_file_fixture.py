#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check planar emergency catchment workflow captures.

tests/fixtures/pilot-workflows/emergency-response-catchments holds owned
inputs, manifest and answers. Planar SRID 0 uses coordinate units; catchments
are 110-unit buffers with eight segments per quadrant. Answers are unordered
full-row bags sorted by every column. check verifies retained inputs/answers
offline and derives no geometry.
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
import oracle_manifest  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/emergency-response-catchments"
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2",
         "emergency_response_catchments.py": "0168b039b916658aa2a8c8fe234a5c6800d1509ed5046141386b3c2fcc66505c",
         "_data.py": "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}
RADIUS = 110.0
MAX_STATIONS = 48
DISTRICTS = 9
SEGMENTS = inputs.PARAMETERS["buffer_segments_per_quadrant"]
PARAMETERS = {"catchment_distance": RADIUS, "max_stations": MAX_STATIONS,
              "district_modulus": DISTRICTS, "buffer_segments_per_quadrant": SEGMENTS,
              "srid": 0, "units": "coordinate units"}
CASES = (("default", "transit.parquet", False),
         ("capped", "stations_capped.parquet", False),
         ("declared_empty", "stations_far.parquet", True))
LOCAL_INPUTS = ("incidents.parquet", "stations_capped.parquet", "stations_far.parquet")
SHARED_INPUTS = ("inputs.json", "parcels.parquet", "transit.parquet", "admin_boundary.parquet")
STAGES = ("admin_union", "clipped", "blocks", "stations", "catchments", "served",
          "coverage", "districts", "final")
CONTROLS = {"wrong_union_area": "default", "wrong_served_pairs": "default",
            "wrong_district": "default", "wrong_uncapped": "capped",
            "wrong_unstepped": "capped"}
ANSWERS = (*STAGES, "complete", *CONTROLS)
_ID = pa.int64()
_FINAL = (("district", _ID), ("covered_pairs", _ID), ("covered_area", pa.float64()),
          ("served_incidents", _ID))
FIELDS = {
    "admin_union": (),
    "clipped": (("parcel_id", _ID),),
    "blocks": (("parcel_id", _ID), ("district", _ID)),
    "stations": (("station_id", _ID),),
    "catchments": (("station_id", _ID),),
    "served": (("incident_id", _ID),),
    "coverage": (("parcel_id", _ID), ("district", _ID), ("station_id", _ID)),
    "districts": _FINAL[:3],
    **{answer: _FINAL for answer in ("final", "complete", *CONTROLS)},
}
PG_TYPES = {answer: tuple("double precision" if kind == pa.float64() else "bigint"
                          for _, kind in fields) + ("geometry",)
            for answer, fields in FIELDS.items()}
GEOMETRY_TYPES = {"stations": ["Point"], "served": ["Point"], "clipped": []}
CONTROL_SQL = {
    "wrong_union_area": """
        SELECT district, count(*) AS covered_pairs, ST_Area(ST_Union(geom)) AS covered_area,
               (SELECT count(*) FROM emergency_served) AS served_incidents,
               ST_ConvexHull(ST_Union(geom)) AS geom
        FROM emergency_coverage GROUP BY district""",
    "wrong_served_pairs": """
        SELECT d.district, d.covered_pairs, d.covered_area,
               (SELECT count(*) FROM incidents i JOIN emergency_catchments c
                  ON ST_Within(ST_GeomFromWKB(i.geometry, 0), c.geom)) AS served_incidents,
               d.geom
        FROM emergency_districts d""",
    "wrong_district": """
        SELECT station_id % 9 AS district, count(*) AS covered_pairs,
               sum(ST_Area(geom)) AS covered_area,
               (SELECT count(*) FROM emergency_served) AS served_incidents,
               ST_ConvexHull(ST_Union(geom)) AS geom
        FROM emergency_coverage GROUP BY station_id % 9""",
}
_UNSELECTED = """
    WITH stations AS (
        SELECT station_id, ST_GeomFromWKB(geometry, 0) AS geom,
               row_number() OVER (ORDER BY station_id) - 1 AS position
        FROM transit
    ), coverage AS (
        SELECT b.district, ST_CollectionExtract(ST_Intersection(
                   b.geom, ST_Buffer(s.geom, 110.0, 'quad_segs=8')), 3) AS geom
        FROM emergency_blocks b JOIN (SELECT * FROM stations{filter}) s
          ON ST_Intersects(b.geom, ST_Buffer(s.geom, 110.0, 'quad_segs=8'))
    )
    SELECT district, count(*) AS covered_pairs, sum(ST_Area(geom)) AS covered_area,
           (SELECT count(*) FROM emergency_served) AS served_incidents,
           ST_ConvexHull(ST_Union(geom)) AS geom
    FROM coverage WHERE NOT ST_IsEmpty(geom) GROUP BY district"""


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def schema(answer: str) -> pa.Schema:
    metadata = dict(inputs.schema("parcels").metadata)
    geo = json.loads(metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = GEOMETRY_TYPES.get(
        answer, ["Polygon", "MultiPolygon"])
    metadata[b"geo"] = _json(geo)
    return pa.schema([*(pa.field(name, kind, nullable=False) for name, kind in FIELDS[answer]),
                      pa.field("geometry", pa.binary(), nullable=False)], metadata=metadata)


def input_schema(file: str) -> pa.Schema:
    base = inputs.schema("transit")
    if file != "incidents.parquet":
        return base
    return pa.schema([pa.field("incident_id", pa.int64(), nullable=False), base.field("geometry")],
                     metadata=base.metadata)


def input_rows() -> dict[str, list[dict]]:
    point = inputs.wkb.point
    incidents = [(1, point((0, 0))), (2, point((5, 5))), (3, point((250, 250))),
                 (4, point((900, 950))), (5, None), (6, point(inputs.wkb.EMPTY_POINT))]
    near = {1: (-1, -1), 2: (1, 1), 3: (515, 405), 97: (405, 515)}
    capped = [(i, point(near.get(i, (10000 + 1000 * i, 10000)))) for i in range(100, 0, -1)]
    return {"incidents.parquet": [{"incident_id": i, "geometry": g} for i, g in incidents],
            "stations_capped.parquet": [{"station_id": i, "geometry": g} for i, g in capped],
            "stations_far.parquet": [{"station_id": 1, "geometry": point((900, 900))}]}


def input_bytes(file: str) -> bytes:
    return capture.parquet_bytes(pa.Table.from_pylist(input_rows()[file], schema=input_schema(file)))


def _station_path(file: str, root: Path = FIXTURE) -> Path:
    return inputs.TINY / file if file == "transit.parquet" else root / file


def sql_asset(name: str, root: Path = FIXTURE) -> str:
    if name not in ("complete.sql", "staged.sql"):
        raise ValueError(f"{name}: undeclared emergency SQL asset")
    sql = (root / name).read_text().strip().rstrip(";")
    if (sql.count("110.0") != 1 or sql.count(f"'quad_segs={SEGMENTS}'") != 1 or
            len(re.findall(r"(?<![\w.])48(?![\w.])", sql)) != 2 or
            len(re.findall(r"% 9(?![\w.])", sql)) != 1):
        raise ValueError(f"{name}: radius, segments, cap or district parameter authority differs")
    return sql


def _sources(stations: str, root: Path = FIXTURE) -> tuple[capture.Source, ...]:
    return (
        capture.Source("parcels", pq.read_table(inputs.TINY / "parcels.parquet"),
                       (("parcel_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("transit", pq.read_table(_station_path(stations, root)),
                       (("station_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("admin_boundary", pq.read_table(inputs.TINY / "admin_boundary.parquet"),
                       (("admin_id", "bigint"), ("admin_name", "text"), ("geometry", "bytea"))),
        capture.Source("incidents", pq.read_table(root / "incidents.parquet"),
                       (("incident_id", "bigint"), ("geometry", "bytea"))),
    )


def _captures(root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stored answer's name, setup SQL and view, in capture order: the stages, the complete
    statement and the controls."""
    staged = sql_asset("staged.sql", root)
    return [*((stage, staged, f"emergency_{stage}") for stage in STAGES),
            ("complete", f"CREATE TEMP VIEW emergency_complete AS {sql_asset('complete.sql', root)}",
             "emergency_complete"),
            *((answer, f"{staged}; CREATE TEMP VIEW emergency_{answer} AS {control_sql(answer)}",
               f"emergency_{answer}") for answer in CONTROLS)]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL that loaded each case's sources, then captured every stored answer, in order."""
    return "\n".join(text for _, stations, _ in CASES for text in (
        capture.load_sql(_sources(stations, root)),
        *(capture.stage_sql(setup, view, FIELDS[answer], PG_TYPES[answer], schema(answer))
          for answer, setup, view in _captures(root)))) + "\n"


def control_sql(answer: str) -> str:
    """SQL of a wrong composition retained to show its answer differs from the final one."""
    if answer == "wrong_uncapped":
        return _UNSELECTED.replace("{filter}", "")
    if answer == "wrong_unstepped":
        return _UNSELECTED.replace("{filter}", " WHERE position < 48")
    return CONTROL_SQL[answer]


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def shared_inputs() -> set[str]:
    """The shared inputs the cases read, named relative to ROOT."""
    common = inputs.TINY.relative_to(ROOT).as_posix()
    return {f"{common}/{name}" for name in SHARED_INPUTS}


def stored_files() -> set[str]:
    return {"complete.sql", "staged.sql", *LOCAL_INPUTS,
            *(f"{name}-{answer}.parquet" for name, *_ in CASES for answer in ANSWERS)}


def source_check(root: Path = FIXTURE) -> None:
    """Check the shared inputs, each owned input's schema (GeoParquet metadata included) and
    decoded rows against its generator, and the SQL parameter authority."""
    source = inputs.check(inputs.TINY)
    if source["parameters"]["buffer_segments_per_quadrant"] != SEGMENTS or SEGMENTS != 8:
        raise ValueError("emergency segment parameter authority differs")
    for file in LOCAL_INPUTS:
        table = pq.read_table(root / file)
        if (not table.schema.equals(input_schema(file), check_metadata=True) or
                table.to_pylist() != input_rows()[file]):
            raise ValueError(f"{file}: owned input schema or decoded rows differ from its generator")
    sql_asset("complete.sql", root)
    sql_asset("staged.sql", root)


def prepare_inputs() -> None:
    FIXTURE.mkdir(parents=True, exist_ok=True)
    for file in LOCAL_INPUTS:
        (FIXTURE / file).write_bytes(input_bytes(file))
    source_check()


def _bag(table: pa.Table) -> Counter:
    """The rows of `table` as a multiset of value tuples; geometry compares by WKB bytes."""
    return Counter(tuple(row.values()) for row in table.to_pylist())


def _check_case(name: str, declared_empty: bool, tables: dict[str, pa.Table]) -> None:
    """Compare the case's retained SQL oracle answers with each other; derives no geometry."""
    if tables["complete"].to_pylist() != tables["final"].to_pylist():
        raise ValueError(f"{name}: complete and staged final full rows differ")
    if declared_empty != (tables["final"].num_rows == 0) or (not declared_empty and any(
            tables[stage].num_rows == 0 for stage in STAGES)):
        raise ValueError(f"{name}: declared empty final or unexamined stage differs")
    for answer, case in CONTROLS.items():
        if name == case and _bag(tables[answer]) == _bag(tables["final"]):
            raise ValueError(f"{name}: control {answer} equals the final answer it controls")


def check_assets(root: Path = FIXTURE) -> dict:
    """The offline check (see the module docstring), failing closed. Returns the manifest; raises
    ValueError."""
    source_check(root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "donor", "parameters", "cases",
                                                     "rows_sha256"} or
            manifest["generator"] != "tools/emergency_response_catchments_file_fixture.py" or
            manifest["donor"] != DONOR or manifest["parameters"] != PARAMETERS):
        raise ValueError("emergency manifest identity or parameter contract differs")
    oracle_manifest.check(root, manifest, names=stored_files(), inputs=shared_inputs(),
                          capture=lambda: capture_sql(root))
    tables_by_file, compared = {}, 0
    for case, (name, stations, declared_empty) in zip(manifest["cases"], CASES):
        if (set(case) != {"name", "stations", "declared_empty", "rows"} or
                (case["name"], case["stations"], case["declared_empty"]) != (name, stations, declared_empty) or
                set(case["rows"]) != set(ANSWERS)):
            raise ValueError(f"{name}: case declaration differs")
        tables = {}
        for answer in ANSWERS:
            file = f"{name}-{answer}.parquet"
            table = pq.read_table(root / file)
            if (not table.schema.equals(schema(answer), check_metadata=True) or
                    table.num_rows != case["rows"][answer]):
                raise ValueError(f"{file}: answer schema or row count differs")
            tables[answer] = tables_by_file[file] = table
            compared += table.num_rows
        _check_case(name, declared_empty, tables)
    if compared == 0 or capture.answer_digest(tables_by_file) != manifest["rows_sha256"]:
        raise ValueError("zero compared rows or emergency answer digest differs")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["prepare-inputs", "check"])
    args = parser.parse_args()
    if args.mode == "prepare-inputs":
        prepare_inputs()
    else:
        check_assets()
    print(f"emergency {args.mode}: {len(CASES)} cases")


if __name__ == "__main__":
    main()
