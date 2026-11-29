#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check independent SQL redevelopment-screening captures.

Owns tests/fixtures/pilot-workflows/redevelopment-screening inputs, manifest
and complete/staged/control answers. Inputs are planar SRID 0 XY coordinate
units; answers are unordered typed full-row bags with non-NULL WKB.
Per-type union equals donor coverage only for interior-disjoint parcels: the
manifest records the pinned reference's answer to that fact and check refuses
a manifest without it. Controls must differ by full-row bags/WKB bytes. check
validates retained evidence offline and derives no geometry.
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
import staged_sql  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import oracle_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/redevelopment-screening"
GENERATOR = "tools/redevelopment_screening_file_fixture.py"
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2",
         "redevelopment_screening.py": "1b3fcc1364f3373453eb47ee709b93720117cfcd87d712d25f452899819d6107",
         "_data.py": "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}
DEFAULT_INSET = 0.15
NEAR_INSET = 0.02
RADIUS = 150.0
SEGMENTS = inputs.PARAMETERS["buffer_segments_per_quadrant"]
PARAMETERS = {"study_area_inset_fraction": DEFAULT_INSET, "transit_radius": RADIUS,
              "buffer_segments_per_quadrant": SEGMENTS, "srid": 0, "units": "coordinate units"}
STAGES = ("bounds", "study", "clipped", "exclusion_inputs", "exclusion_union", "developable",
          "station_buffers", "candidates", "fragments", "final")
# control: the answer whose wrong composition it is
CONTROLS = {"wrong_difference": "final", "wrong_join": "candidates", "wrong_undissolved": "final"}
# (name, inset fraction, zone layer, declared empty final, controls that differ from their answer)
CASES = (("default_empty", DEFAULT_INSET, "zones", True, ()),
         ("shared_zones", NEAR_INSET, "zones", False, tuple(CONTROLS)),
         ("mixed_zones", NEAR_INSET, "zones_mixed", False, tuple(CONTROLS)),
         ("zones_far", NEAR_INSET, "zones_far", True, ("wrong_join",)))
LOCAL_ZONES = ("zones_mixed", "zones_far")
SQL = ("complete.sql", "staged.sql", *(f"{control}.sql" for control in CONTROLS))
COMMON_INPUTS = ("inputs.json", "parcels.parquet", "zones.parquet", "exclusion_zones.parquet",
                 "transit.parquet")
FIELDS = {
    "bounds": (("parcel_count", pa.int64()),),
    "study": (("parcel_count", pa.int64()),),
    "clipped": (("parcel_id", pa.int64()),),
    "exclusion_inputs": (("exclusion_id", pa.int64()), ("exclusion_type", pa.int32())),
    "exclusion_union": (("exclusion_count", pa.int64()),),
    "developable": (("parcel_id", pa.int64()),),
    "station_buffers": (("station_id", pa.int64()),),
    "candidates": (("parcel_id", pa.int64()),),
    "fragments": (("parcel_id", pa.int64()), ("zone_id", pa.int64()), ("zone_type", pa.int32())),
    "final": (("zone_group", pa.string()), ("zone_type", pa.int32())),
}
FIELDS["complete"] = FIELDS["final"]
for _control, _answer in CONTROLS.items():
    FIELDS[_control] = FIELDS[_answer]
PG_TYPES = {answer: tuple({pa.int32(): "integer", pa.int64(): "bigint", pa.string(): "text"}[kind]
                         for _, kind in fields) + ("geometry",) for answer, fields in FIELDS.items()}
# The union per zone type equals the donor's per-type coverage reduction only on these facts.
FACTS = {"parcels_interior_disjoint": True}
PARCEL_FACTS_SQL = (
    "SELECT NOT EXISTS (SELECT 1 FROM parcels a JOIN parcels b ON a.ctid <> b.ctid "
    "WHERE a.geometry IS NOT NULL AND b.geometry IS NOT NULL AND "
    "ST_Relate(ST_GeomFromWKB(a.geometry, 0), ST_GeomFromWKB(b.geometry, 0), '2********'))")
COMPARISON = {"rows": "unordered full typed row multiset, exact scalars and WKB",
              "controls": "each declared control differs from its answer as a row multiset"}


def answers(controls) -> tuple[str, ...]:
    return (*STAGES, "complete", *controls)


def shared_inputs() -> set[str]:
    """The shared inputs every case loads, named relative to ROOT."""
    common = inputs.TINY.relative_to(ROOT).as_posix()
    return {f"{common}/{name}" for name in COMMON_INPUTS}


def schema(answer: str) -> pa.Schema:
    base = inputs.schema("parcels")
    geo = json.loads(base.metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = ["Polygon", "MultiPolygon"]
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[answer]]
    fields.append(pa.field("geometry", pa.binary(), nullable=False))
    metadata = dict(base.metadata)
    metadata[b"geo"] = json.dumps(geo, sort_keys=True, separators=(",", ":")).encode()
    return pa.schema(fields, metadata=metadata)


def zone_rows() -> dict[str, list[dict]]:
    """Workflow-local zone layers, in the shared zones schema.

    zones_mixed: parcel 1 meets types 1 and 2 with area and type 6 only on an
    exclusion edge; parcels 1 and 3 share type 2 across their common edge; two
    type 2 zones overlap; type 1 crosses parcel 2's hole; type 3 lies inside an
    exclusion and type 4 on a parcel no station reaches; NULL and EMPTY zones.
    zones_far: no zone reaches a candidate.
    """
    square = lambda *box: inputs.wkb.polygon([inputs.wkb.square(*box)])
    mixed = [(21, 1, square(-3, 2, 0, 6)), (22, 2, square(9, -5, 12, 12)),
             (23, 2, square(11, 0, 13, 1)), (24, 3, square(2, 2, 6, 6)),
             (25, 4, square(400, 400, 405, 405)), (26, 1, square(21, 21, 29, 25)),
             (27, 5, None), (28, 2, inputs.wkb.polygon([])), (29, 6, square(4, 5, 6, 8))]
    far = [(31, 1, square(1000, 1000, 1001, 1001))]
    return {name: [{"zone_id": i, "zone_type": t, "geometry": g} for i, t, g in rows]
            for name, rows in (("zones_mixed", mixed), ("zones_far", far))}


def zones(layer: str, root: Path = FIXTURE) -> pa.Table:
    return pq.read_table((inputs.TINY if layer == "zones" else root) / f"{layer}.parquet")


def sql_asset(name: str, inset: float, root: Path = FIXTURE) -> str:
    """The authored statement with `inset` as its study-area inset; refuses SQL whose inset, radius
    or buffer segments are not the single parameter occurrence the generator substitutes."""
    if name not in ("complete.sql", "staged.sql") or inset not in (DEFAULT_INSET, NEAR_INSET):
        raise ValueError("undeclared redevelopment SQL asset or inset")
    sql = (root / name).read_text().strip().rstrip(";")
    literal = re.compile(rf"(?<![\w.]){re.escape(str(DEFAULT_INSET))}(?![\w.])")
    complete = name == "complete.sql"
    if len(literal.findall(sql)) != (1 if complete else 4):
        raise ValueError(f"{name}: inset parameter authority differs")
    radius = f"{RADIUS}::double precision" if complete else f"{RADIUS},"
    if (sql.count(radius) != 1 or sql.count(f"quad_segs={SEGMENTS}") != 1 or
            sql.count("ST_Buffer(") != 1):
        raise ValueError(f"{name}: transit parameter authority differs")
    return literal.sub(str(inset), sql)


def stage_queries(inset: float) -> tuple[tuple[str, str], ...]:
    """The authored stage SELECTs of staged.sql at `inset`, in dependency order, bytes unchanged."""
    return staged_sql.stage_queries(sql_asset("staged.sql", inset), STAGES, prefix="redevelopment_")


def control_sql(control: str, root: Path = FIXTURE) -> str:
    return (root / f"{control}.sql").read_text().strip().rstrip(";")


def _sources(zone_layer: str, root: Path = FIXTURE) -> tuple[capture.Source, ...]:
    sources = [capture.Source(name, pq.read_table(inputs.TINY / f"{name}.parquet"), columns)
               for name, columns in (
                   ("parcels", (("parcel_id", "bigint"), ("geometry", "bytea"))),
                   ("exclusion_zones", (("exclusion_id", "bigint"), ("exclusion_type", "integer"),
                                        ("geometry", "bytea"))),
                   ("transit", (("station_id", "bigint"), ("geometry", "bytea"))))]
    sources.append(capture.Source("zones", zones(zone_layer, root),
                                  (("zone_id", "bigint"), ("zone_type", "integer"), ("geometry", "bytea"))))
    return tuple(sources)


def _captures(inset: float, controls, root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stored answer's name, setup SQL and view, in capture order: the stages, the complete
    statement and the case's controls."""
    staged = sql_asset("staged.sql", inset, root)
    return [*((stage, staged, f"redevelopment_{stage}") for stage in STAGES),
            ("complete", f"CREATE TEMP VIEW redevelopment_complete AS {sql_asset('complete.sql', inset, root)}",
             "redevelopment_complete"),
            *((control, f"{staged}; {control_sql(control, root)}", f"redevelopment_{control}")
              for control in controls)]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL that loaded each case's sources, asked the parcel facts after the first load, then
    captured every stored answer, in order."""
    return "\n".join(text for index, (_, inset, zone_layer, _, controls) in enumerate(CASES) for text in (
        capture.load_sql(_sources(zone_layer, root)),
        *((PARCEL_FACTS_SQL,) if index == 0 else ()),
        *(capture.stage_sql(setup, view, FIELDS[answer], PG_TYPES[answer], schema(answer))
          for answer, setup, view in _captures(inset, controls, root)))) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def bag(table: pa.Table) -> Counter:
    """The table's rows as a multiset of typed value tuples; geometry compares by WKB bytes."""
    return Counter(tuple(row.values()) for row in table.to_pylist())


def check_controls(case: str, controls, tables: dict[str, pa.Table]) -> None:
    for control in controls:
        if bag(tables[control]) == bag(tables[CONTROLS[control]]):
            raise ValueError(f"{case}-{control}: control equals its answer {CONTROLS[control]}")


def check_assets(root: Path = FIXTURE) -> dict:
    """The offline check (see the module docstring); returns the manifest."""
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    manifest = json.loads((root / "manifest.json").read_text())
    inputs.check(inputs.TINY)
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "donor", "parameters",
                                                     "comparison", "facts", "cases", "rows_sha256"} or
            manifest["generator"] != GENERATOR or manifest["donor"] != DONOR or
            manifest["parameters"] != PARAMETERS or manifest["comparison"] != COMPARISON or
            manifest["facts"] != FACTS):
        raise ValueError("redevelopment catalogue identity differs")
    expected = {*SQL, *(f"{name}.parquet" for name in LOCAL_ZONES),
                *(f"{case}-{answer}.parquet" for case, *_, controls in CASES
                  for answer in answers(controls))}
    oracle_manifest.check(root, manifest, names=expected, inputs=shared_inputs(),
                          tables={f"{name}.parquet": pa.Table.from_pylist(rows, schema=inputs.schema("zones"))
                                  for name, rows in zone_rows().items()},
                          capture=lambda: capture_sql(root))
    sql_asset("complete.sql", DEFAULT_INSET, root)
    sql_asset("staged.sql", DEFAULT_INSET, root)
    answer_tables, compared = {}, 0
    for case, definition in zip(manifest["cases"], CASES):
        name, inset, zone_layer, empty, controls = definition
        if (set(case) != {"name", "inset_fraction", "zones", "declared_empty", "controls", "rows"} or
                (case["name"], case["inset_fraction"], case["zones"], case["declared_empty"],
                 tuple(case["controls"])) != definition or
                set(case["rows"]) != set(answers(controls))):
            raise ValueError("redevelopment case contract differs")
        tables = {}
        for answer in answers(controls):
            file = f"{name}-{answer}.parquet"
            table = pq.read_table(root / file)
            if not table.schema.equals(schema(answer), check_metadata=True):
                raise ValueError(f"{file}: answer schema differs")
            if table.num_rows != case["rows"][answer]:
                raise ValueError(f"{file}: answer row count differs")
            tables[answer] = table
            answer_tables[file] = table
            compared += table.num_rows
        if (tables["final"].num_rows == 0) != empty:
            raise ValueError(f"{name}: declared empty final differs")
        check_controls(name, controls, tables)
    if compared == 0:
        raise ValueError("zero compared rows")
    if capture.answer_digest(answer_tables) != manifest["rows_sha256"]:
        raise ValueError("redevelopment answer rows differ from the recorded digest")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check"])
    parser.parse_args()
    try:
        check_assets()
    except (ValueError, FileNotFoundError, OSError) as error:
        print(f"redevelopment check: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"redevelopment check: {len(CASES)} cases")


if __name__ == "__main__":
    main()
