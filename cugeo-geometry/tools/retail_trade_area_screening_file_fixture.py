#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check pinned SQL retail trade-area screening captures.

Owns tests/fixtures/pilot-workflows/retail-trade-area-screening inputs,
manifest and complete/staged/control answers. Inputs use planar SRID 0 XY
coordinate units, buffers eight segments per quadrant. Answers are unordered
Int64/text/WKB row bags. check validates retained evidence/control
discrimination offline without geometry derivation.
"""

from __future__ import annotations

import argparse
import hashlib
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
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/retail-trade-area-screening"
GENERATOR = "tools/retail_trade_area_screening_file_fixture.py"
FIXTURE_NAME = FIXTURE.relative_to(ROOT).as_posix()
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2", "sha256": {
    "benchmarks/shootout/retail_trade_area_screening.py":
        "58f040148040aa18443829a6d34444959860875fae68e625fa58fac3d3b509c4",
    "benchmarks/shootout/_data.py":
        "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}}
PARAMETERS = {"transit_access_distance": 120.0, "road_frontage_distance": 45.0,
              "competitor_exclusion_distance": 90.0,
              "buffer_segments_per_quadrant": inputs.PARAMETERS["buffer_segments_per_quadrant"],
              "zoning_modulus": 5, "zoning_kept": [0, 1, 2], "competitor_type": 1,
              "submarket_width": 250, "srid": 0, "units": "coordinate units"}
SHARED = ("transit", "network")
CONTROLS = ("wrong_semijoin", "wrong_antijoin")
# (name, POI layer, declared empty final, stored controls). A control must differ from the final
# answer; with every parcel excluded both wrong compositions are empty too, so that case keeps none.
CASES = (("default", "pois", False, CONTROLS), ("no_competitors", "pois_no_competitors", False, CONTROLS),
         ("all_excluded", "pois_all_excluded", True, ()))
STAGES = ("candidates", "transit_access", "frontage", "competitors", "near_transit",
          "near_roads", "safe_sites", "trade_areas")
GROUPED = (("submarket", pa.string()), ("parcel_count", pa.int64()))
SELECTED = (("parcel_id", pa.int64()), ("zoning", pa.int64()))
FIELDS = {"candidates": SELECTED, "near_transit": SELECTED, "near_roads": SELECTED,
          "safe_sites": SELECTED,
          "transit_access": (("station_id", pa.int64()),),
          "frontage": (("segment_count", pa.int64()),),
          "competitors": (("poi_id", pa.int64()),),
          **{answer: GROUPED for answer in ("trade_areas", "complete", *CONTROLS)}}
PG_TYPES = {answer: tuple("text" if kind == pa.string() else "bigint" for _, kind in fields) + ("geometry",)
            for answer, fields in FIELDS.items()}
SQL = ("complete.sql", "staged.sql", *(f"{control}.sql" for control in CONTROLS))
SQL_PARAMETERS = ("120.0, 'quad_segs=8'", "45.0, 'quad_segs=8'", "90.0, 'quad_segs=8'",
                  "parcel_id % 5 IN (0, 1, 2)", "poi_type = 1", "(parcel_id / 250)::text AS submarket",
                  "GROUP BY (parcel_id / 250)::text")
COMPARISON = "unordered full typed row multiset, exact scalars and WKB"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def shared_inputs() -> set[str]:
    """The shared inputs every case loads, named relative to ROOT."""
    common = inputs.TINY.relative_to(ROOT).as_posix()
    return {f"{common}/{name}" for name in ("inputs.json", *(f"{layer}.parquet" for layer in SHARED))}


def _space() -> bytes:
    return inputs.schema("parcels").metadata[b"cugeo:space"]


def _geo(kinds: list[str]) -> bytes:
    geo = json.loads(inputs.schema("parcels").metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = kinds
    return encoded(geo)


def input_schema(layer: str) -> pa.Schema:
    if layer == "parcels":
        fields = [pa.field("parcel_id", pa.int64(), nullable=False)]
        kinds = ["LineString", "MultiPolygon", "Polygon"]
    else:
        fields = [pa.field("poi_id", pa.int64(), nullable=False),
                  pa.field("poi_type", pa.int32(), nullable=False)]
        kinds = ["Point"]
    return pa.schema([*fields, pa.field("geometry", pa.binary(), nullable=True)],
                     metadata={b"geo": _geo(kinds), b"cugeo:space": _space()})


def input_rows() -> dict[str, list[dict]]:
    """Parcel IDs fix zoning (ID mod 5) and submarket (ID div 250); see the manifest cases."""
    wkb = inputs.wkb
    square = lambda *box: wkb.polygon([wkb.square(*box)])
    parcels = [(1, square(-5, -5, 5, 5)), (2, square(30, 30, 40, 40)), (3, square(0, 0, 2, 2)),
               (5, None), (6, wkb.polygon([])),
               (7, wkb.multi(6, [square(-20, 15, -15, 20), square(-50, 60, -45, 65)])),
               (10, wkb.line([(-5, 0), (5, 0)])), (251, square(40, -4, 230, 4)),
               (252, square(60, -80, 70, -70)), (500, square(400, 400, 410, 410)),
               (501, square(-60, -4, -40, 4))]
    point = lambda poi, kind, xy: {"poi_id": poi, "poi_type": kind,
                                   "geometry": None if xy is None else wkb.point(xy)}
    others = [point(4, 0, (0, 0)), point(5, 2, (30, -30))]
    return {"parcels": [{"parcel_id": i, "geometry": g} for i, g in parcels],
            "pois": [point(1, 1, (300, 0)), point(2, 1, (300, 20)), point(3, 1, (-300, 0)),
                     *others, point(9, 1, None)],
            "pois_no_competitors": others,
            "pois_all_excluded": [point(1, 1, (0, 0)), *others]}


def answer_schema(answer: str) -> pa.Schema:
    kinds = ["MultiPolygon", "Polygon"]
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[answer]]
    return pa.schema([*fields, pa.field("geometry", pa.binary(), nullable=False)],
                     metadata={b"geo": _geo(kinds), b"cugeo:space": _space()})


def case_answers(controls: tuple[str, ...]) -> tuple[str, ...]:
    return (*STAGES, "complete", *controls)


def sql_asset(name: str, root: Path = FIXTURE) -> str:
    """The authored SQL `name`: staged.sql is the stage catalogue; complete.sql and each control's
    <control>.sql are one SELECT over the inputs or the staged views, without terminator."""
    if name not in SQL:
        raise ValueError(f"{name}: undeclared retail SQL asset")
    sql = (root / name).read_text().strip()
    if name in ("complete.sql", "staged.sql"):
        for literal in SQL_PARAMETERS:
            if sql.count(literal) != 1:
                raise ValueError(f"{name}: parameter authority differs at {literal!r}")
        if sql.count("ST_Buffer(") != 3 or sql.count("quad_segs=") != 3:
            raise ValueError(f"{name}: buffer parameter authority differs")
    if name == "staged.sql":
        views = re.findall(r"CREATE TEMP VIEW (\w+) AS", sql)
        if views != [f"retail_{stage}" for stage in STAGES] or not sql.endswith(";"):
            raise ValueError("staged.sql: stage catalogue differs")
        return sql
    if sql.endswith(";") or "CREATE" in sql.upper().split():
        raise ValueError(f"{name}: one SELECT without terminator expected")
    return sql


def _sources(pois: str) -> tuple[capture.Source, ...]:
    rows = input_rows()
    tables = [capture.Source("parcels", pa.Table.from_pylist(rows["parcels"], schema=input_schema("parcels")),
                             (("parcel_id", "bigint"), ("geometry", "bytea"))),
              capture.Source("pois", pa.Table.from_pylist(rows[pois], schema=input_schema("pois")),
                             (("poi_id", "bigint"), ("poi_type", "integer"), ("geometry", "bytea"))),
              capture.Source("transit", pq.read_table(inputs.TINY / "transit.parquet"),
                             (("station_id", "bigint"), ("geometry", "bytea"))),
              capture.Source("network", pq.read_table(inputs.TINY / "network.parquet"),
                             (("segment_id", "bigint"), ("geometry", "bytea")))]
    return tuple(tables)


def _captures(controls: tuple[str, ...], root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stored answer's name, setup SQL and view, in capture order: the stages, the complete
    statement and the case's controls."""
    staged = sql_asset("staged.sql", root)
    return [*((stage, staged, f"retail_{stage}") for stage in STAGES),
            ("complete", f"CREATE TEMP VIEW retail_complete AS {sql_asset('complete.sql', root)}",
             "retail_complete"),
            *((control, f"{staged}\nCREATE TEMP VIEW retail_{control} AS {sql_asset(f'{control}.sql', root)}",
               f"retail_{control}") for control in controls)]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL that loaded each case's sources, then captured every stored answer, in order."""
    return "\n".join(text for _, pois, _, controls in CASES for text in (
        capture.load_sql(_sources(pois)),
        *(capture.stage_sql(setup, view, FIELDS[answer], PG_TYPES[answer], answer_schema(answer))
          for answer, setup, view in _captures(controls, root)))) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def _bag(table: pa.Table) -> Counter:
    return Counter(tuple(row.values()) for row in table.to_pylist())


def _check_case(name: str, empty: bool, controls: tuple[str, ...], tables: dict[str, pa.Table]) -> None:
    """Integrity between the case's captured answers; their meaning is the pinned SQL oracle run."""
    if _bag(tables["trade_areas"]) != _bag(tables["complete"]):
        raise ValueError(f"{name}: complete and staged final full rows differ")
    if empty != (tables["trade_areas"].num_rows == 0):
        raise ValueError(f"{name}: declared empty final differs")
    for control in controls:
        if _bag(tables[control]) == _bag(tables["trade_areas"]):
            raise ValueError(f"{name}: {control} equals the final answer it controls")


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    inputs.check(inputs.TINY)
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "donor", "parameters",
                                                     "parameter_sha256", "comparison", "cases", "rows_sha256"} or
            manifest["generator"] != GENERATOR or manifest["donor"] != DONOR or
            manifest["parameters"] != PARAMETERS or
            manifest["parameter_sha256"] != digest(encoded(PARAMETERS)) or
            manifest["comparison"] != COMPARISON):
        raise ValueError("retail provenance or parameter contract differs")
    rows = input_rows()
    expected = {*SQL, *(f"{layer}.parquet" for layer in rows),
                *(f"{case}-{answer}.parquet" for case, _, _, controls in CASES
                  for answer in case_answers(controls))}
    oracle_manifest.check(root, manifest, names=expected, inputs=shared_inputs(),
                          tables={f"{layer}.parquet": pa.Table.from_pylist(data, schema=input_schema(
                              "parcels" if layer == "parcels" else "pois")) for layer, data in rows.items()},
                          capture=lambda: capture_sql(root))
    for name in SQL:
        sql_asset(name, root)
    answer_tables, compared = {}, 0
    for case, definition in zip(manifest["cases"], CASES):
        name, pois, empty, controls = definition
        if (set(case) != {"name", "pois", "declared_empty", "controls", "rows"} or
                (case["name"], case["pois"], case["declared_empty"], tuple(case["controls"])) != definition or
                set(case["rows"]) != set(case_answers(controls))):
            raise ValueError("retail case contract differs")
        tables = {}
        for answer in case_answers(controls):
            file = f"{name}-{answer}.parquet"
            table = pq.read_table(root / file)
            if (not table.schema.equals(answer_schema(answer), check_metadata=True) or
                    table.num_rows != case["rows"][answer] or table.column("geometry").null_count):
                raise ValueError(f"{file}: answer schema, NULL or count differs")
            tables[answer] = answer_tables[file] = table
            compared += table.num_rows
        _check_case(name, empty, controls, tables)
    if compared == 0:
        raise ValueError("zero compared rows")
    if capture.answer_digest(answer_tables) != manifest["rows_sha256"]:
        raise ValueError("retail answer rows differ from pinned PostGIS")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check"])
    parser.parse_args()
    try:
        check_assets()
    except (ValueError, FileNotFoundError, OSError) as error:
        print(f"retail check: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"retail check: {len(CASES)} cases")


if __name__ == "__main__":
    main()
