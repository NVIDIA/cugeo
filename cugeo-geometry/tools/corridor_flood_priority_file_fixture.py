#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the retained typed PostGIS corridor flood priority workflow answers.

Inputs are planar SRID 0 XY in coordinate units: the shared tiny network and
administrative boundary, and workflow-local vegetation, flood zone, pole and
touching-network layers. complete.sql returns the priority fragments;
staged.sql names every stage of the lineage as a temporary view, including the
existential pole selection; controls.sql holds the wrong compositions each case
discriminates. Answers are unordered full typed row multisets with Int64 IDs,
Int32 payloads and WKB, captured from the pinned PostGIS.

The capture's generator is gone and the manifest declares it stored-only, so this
tool declares no `manifest_sets()` and only checks. Owns manifest.json, the local input *.parquet and <case>-<answer>.parquet under
tests/fixtures/pilot-workflows/corridor-flood-priority/ and reads the authored
complete.sql, staged.sql and controls.sql there. `check_assets` uses no service
(tools/oracle_manifest.py): it verifies the reference identity, the hashes of
every stored file, of the shared inputs and of the capture SQL, that the local
inputs are the ones `input_table` renders, each answer's schema and row count,
and that each stored control, as a bag of rows with geometry by WKB bytes,
differs from the answer it controls. It does not recompute geometry.
"""

from __future__ import annotations

import json
import math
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
import staged_sql  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/corridor-flood-priority"
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2",
         "sha256": {"corridor_flood_priority.py": "080565df90ef0d5da0e58ada111abba2dbc810313a9f57d7fa580cbb686ff05f",
                    "_data.py": "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}}
PARAMETERS = {"network_radius": 18.0, "priority_radius": 12.0,
              "segments_per_quadrant": inputs.PARAMETERS["buffer_segments_per_quadrant"],
              "srid": 0, "units": "coordinate units"}
SPACE = {"srid": 0, "axes": ["x", "y"], "units": "coordinate units"}
CASES = (("default", "network.parquet", "flood_zones.parquet", False),
         ("clip_touch", "network_touch.parquet", "flood_zones.parquet", True),
         ("edge_flood", "network.parquet", "flood_zones_edge.parquet", True))
# The wrong compositions each case discriminates; only these are captured for it.
CASE_CONTROLS = {"default": ("wrong_unclipped_vegetation", "wrong_line_priority", "wrong_pole_join"),
                 "clip_touch": ("wrong_unfiltered_clip", "wrong_unclipped_vegetation"),
                 "edge_flood": ("wrong_unclipped_vegetation", "wrong_line_priority")}
VIEWS = ("network_buffers", "corridor", "admin_area", "clipped_corridor", "admin_corridor",
         "vegetation_in_corridor", "priority", "priority_buffers", "near_priority_poles")
STAGES = (*VIEWS, "complete")
CONTROLS = ("wrong_unfiltered_clip", "wrong_unclipped_vegetation", "wrong_line_priority",
            "wrong_pole_join")
ANSWERS = (*STAGES, *CONTROLS)
GUARDS = {"wrong_unfiltered_clip": "admin_corridor",
          "wrong_unclipped_vegetation": "vegetation_in_corridor",
          "wrong_line_priority": "priority", "wrong_pole_join": "near_priority_poles"}
PRIORITY = (("veg_id", pa.int64()), ("species", pa.int32()), ("zone_id", pa.int64()))
FIELDS = {
    "network_buffers": (("segment_id", pa.int64()), ("group", pa.int64())),
    "corridor": (), "admin_area": (), "clipped_corridor": (), "admin_corridor": (),
    "vegetation_in_corridor": (("veg_id", pa.int64()), ("species", pa.int32())),
    "priority": PRIORITY, "priority_buffers": PRIORITY, "complete": PRIORITY,
    "near_priority_poles": (("pole_id", pa.int64()), ("pole_type", pa.int32())),
}
for _control, _stage in GUARDS.items():
    FIELDS[_control] = FIELDS[_stage]
PG_TYPES = {answer: tuple("integer" if kind == pa.int32() else "bigint" for _, kind in fields) +
            ("geometry",) for answer, fields in FIELDS.items()}
POLYGONAL = ("Polygon", "MultiPolygon")
GEOMETRY_TYPES = {answer: POLYGONAL for answer in ANSWERS}
GEOMETRY_TYPES.update({"clipped_corridor": (*POLYGONAL, "GeometryCollection"),
                       "wrong_unfiltered_clip": (*POLYGONAL, "GeometryCollection"),
                       "wrong_line_priority": ("LineString", *POLYGONAL, "GeometryCollection"),
                       "near_priority_poles": ("Point",), "wrong_pole_join": ("Point",)})
FAMILIES = {"Point": 1, "LineString": 2, "Polygon": 3, "MultiPolygon": 6, "GeometryCollection": 7}
LOCAL_INPUTS = ("vegetation", "flood_zones", "flood_zones_edge", "poles", "network_touch")
SHARED_INPUTS = tuple(f"{inputs.TINY.relative_to(ROOT).as_posix()}/{name}"
                      for name in ("inputs.json", "network.parquet", "admin_boundary.parquet"))
SQL_ASSETS = ("complete.sql", "staged.sql", "controls.sql")
FIXTURE_SOURCES = (*SQL_ASSETS, *(f"{layer}.parquet" for layer in LOCAL_INPUTS))
COMPARISON = {"rows": "unordered full typed row multiset, exact Int64/Int32 scalars and WKB",
              "controls": "each stored control's row bag, geometry by WKB bytes, differs from the "
                          "answer it controls"}
SOURCE_COLUMNS = {
    "network": (("segment_id", "bigint"), ("geometry", "bytea")),
    "admin_boundary": (("admin_id", "bigint"), ("admin_name", "text"), ("geometry", "bytea")),
    "vegetation": (("veg_id", "bigint"), ("species", "integer"), ("geometry", "bytea")),
    "flood_zones": (("zone_id", "bigint"), ("geometry", "bytea")),
    "poles": (("pole_id", "bigint"), ("pole_type", "integer"), ("geometry", "bytea")),
}


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _metadata(types: tuple[str, ...]) -> dict[bytes, bytes]:
    base = inputs.schema("network").metadata
    geo = json.loads(base[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = list(types)
    return {b"geo": encoded(geo), b"cugeo:space": base[b"cugeo:space"]}


def input_schema(layer: str) -> pa.Schema:
    if layer == "network_touch":
        return inputs.schema("network")
    key, payload, kind = {"vegetation": ("veg_id", "species", "Polygon"),
                          "flood_zones": ("zone_id", None, "Polygon"),
                          "flood_zones_edge": ("zone_id", None, "Polygon"),
                          "poles": ("pole_id", "pole_type", "Point")}[layer]
    fields = [pa.field(key, pa.int64(), nullable=False)]
    if payload:
        fields.append(pa.field(payload, pa.int32(), nullable=False))
    fields.append(pa.field("geometry", pa.binary(), nullable=True))
    return pa.schema(fields, metadata=_metadata((kind,)))


def input_rows() -> dict[str, list[dict]]:
    """Workflow-local sources; each discriminator is named where it is built."""
    def box(*corners):
        return inputs.wkb.polygon([inputs.wkb.square(*corners)])
    empty_polygon = inputs.wkb.polygon([])
    vegetation = [
        # Touches the clipped corridor only along x = -15: a line, dropped by the
        # polygonal overlay, but areal against the unclipped corridor.
        (1, 0, box(-25, -5, -15, 5)),
        # Two sources with identical WKB keep both fragments; each meets two zones.
        (2, 1, box(2, 2, 8, 8)), (8, 1, box(2, 2, 8, 8)),
        (3, 2, box(15, -3, 40, 3)),
        (4, 3, box(385, 395, 430, 415)),
        (5, 4, box(100, 100, 110, 110)),
        (6, 0, None), (7, 1, empty_polygon),
    ]
    zones = [(10, box(-20, -20, 5, 5)), (11, box(0, 0, 30, 10)), (12, box(390, 390, 405, 405)),
             (13, None), (14, empty_polygon),
             # Shares only the edge x = 8 with vegetation 2 and 8.
             (15, box(8, 2, 12, 8))]
    edge_zones = [(20, box(8, 2, 12, 8)), (21, box(100, 100, 110, 110))]
    poles = [
        # Inside several priority buffers: selected once, joined once per buffer.
        (1, 0, inputs.wkb.point((5, 5))), (7, 0, inputs.wkb.point((5, 5))),
        (2, 1, inputs.wkb.point((100, 100))),
        # Near the vegetation 1 line, which the polygonal overlay drops.
        (3, 2, inputs.wkb.point((-22, 0))),
        (4, 0, None), (5, 1, inputs.wkb.point((math.nan, math.nan))),
        (6, 2, inputs.wkb.point((400, 415))),
    ]
    network = inputs.tiny_rows()["network"]
    # Its buffer touches the administrative boundary along x = 600, so the clip
    # is a GeometryCollection with a LineString member.
    touch = [*network, {"segment_id": 4, "geometry": inputs.wkb.line([(618, 100), (618, 200)])}]
    return {
        "vegetation": [dict(veg_id=i, species=s, geometry=g) for i, s, g in vegetation],
        "flood_zones": [dict(zone_id=i, geometry=g) for i, g in zones],
        "flood_zones_edge": [dict(zone_id=i, geometry=g) for i, g in edge_zones],
        "poles": [dict(pole_id=i, pole_type=t, geometry=g) for i, t, g in poles],
        "network_touch": touch,
    }


def input_table(layer: str) -> pa.Table:
    return pa.Table.from_pylist(input_rows()[layer], schema=input_schema(layer))


def schema(answer: str) -> pa.Schema:
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[answer]]
    fields.append(pa.field("geometry", pa.binary(), nullable=False))
    return pa.schema(fields, metadata=_metadata(GEOMETRY_TYPES[answer]))


def sql_asset(name: str, root: Path = FIXTURE) -> str:
    """One authored SQL asset; staged.sql and controls.sql declare exactly their views."""
    if name not in SQL_ASSETS:
        raise ValueError(f"undeclared corridor SQL asset {name}")
    sql = (root / name).read_text().strip().rstrip(";")
    expected = {"complete.sql": {"18.0": 1, "12.0": 0, "quad_segs=8": 1},
                "staged.sql": {"18.0": 1, "12.0": 1, "quad_segs=8": 2},
                "controls.sql": {"18.0": 0, "12.0": 0, "quad_segs=8": 0}}[name]
    if {literal: sql.count(literal) for literal in expected} != expected:
        raise ValueError(f"{name}: corridor parameter authority differs")
    views = {"staged.sql": list(VIEWS), "controls.sql": list(CONTROLS)}.get(name)
    if views is not None and re.findall(r"CREATE TEMP VIEW (\w+) AS\n", sql) != views:
        raise ValueError(f"{name}: corridor view declarations differ")
    return sql


def case_sources(name: str, root: Path = FIXTURE) -> dict[str, Path]:
    """Source table name -> Parquet path for one case."""
    _, network, zones, _ = next(case for case in CASES if case[0] == name)
    return {"network": (inputs.TINY if network == "network.parquet" else root) / network,
            "admin_boundary": inputs.TINY / "admin_boundary.parquet",
            "vegetation": root / "vegetation.parquet",
            "flood_zones": root / zones,
            "poles": root / "poles.parquet"}


def _sources(name: str, root: Path = FIXTURE) -> tuple[capture.Source, ...]:
    return tuple(capture.Source(table, pq.read_table(path), SOURCE_COLUMNS[table])
                 for table, path in case_sources(name, root).items())


def _answers(name: str) -> tuple[str, ...]:
    return (*STAGES, *CASE_CONTROLS[name])


def _captures(name: str, root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stored answer of case `name`: its name, setup SQL and view, in capture order: the
    stages, the complete statement and the case's controls."""
    staged = sql_asset("staged.sql", root)
    controls = sql_asset("controls.sql", root)
    return [*((view, staged, view) for view in VIEWS),
            ("complete", f"CREATE TEMP VIEW corridor_complete AS {sql_asset('complete.sql', root)}",
             "corridor_complete"),
            *((control, f"{staged};\n{controls}", control) for control in CASE_CONTROLS[name])]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL `generate` sends for each case, in order: its source load, then every stored
    answer's capture."""
    return "\n".join(text for name, *_ in CASES for text in (
        capture.load_sql(_sources(name, root)),
        *(capture.stage_sql(setup, view, FIELDS[answer], PG_TYPES[answer], schema(answer))
          for answer, setup, view in _captures(name, root)))) + "\n"


def stage_queries() -> tuple[tuple[str, str], ...]:
    """The authored staged.sql SELECTs in dependency order, one per view."""
    return staged_sql.stage_queries(sql_asset("staged.sql"), VIEWS)


CORPUS = {"cases": [name for name, *_ in CASES]}


def _bag(table: pa.Table) -> Counter:
    return Counter(tuple(row.values()) for row in table.to_pylist())


def _check_controls(name: str, tables: dict[str, pa.Table]) -> None:
    for control in CASE_CONTROLS[name]:
        if _bag(tables[control]) == _bag(tables[GUARDS[control]]):
            raise ValueError(f"{name}: control {control} equals the {GUARDS[control]} it controls")


GENERATOR = ("not in the repository: tools/corridor_flood_priority_file_fixture.py; "
             "removed with the live PostGIS reference")
FIELD_KEYS = {"generator", "donor", "parameters", "space", "comparison", "cases", "rows_sha256"}


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", CORPUS)
    if (set(oracle_manifest.fields_of(manifest)) != FIELD_KEYS or
            manifest["generator"] != GENERATOR or
            manifest["donor"] != DONOR or manifest["parameters"] != PARAMETERS or
            manifest["space"] != SPACE or manifest["comparison"] != COMPARISON):
        raise ValueError("corridor provenance, parameter or comparison contract differs")
    expected = {*FIXTURE_SOURCES,
                *(f"{case}-{answer}.parquet" for case, *_ in CASES for answer in _answers(case))}
    oracle_manifest.check(root, manifest, names=expected, inputs=SHARED_INPUTS,
                          tables={f"{layer}.parquet": input_table(layer) for layer in LOCAL_INPUTS},
                          capture=lambda: capture_sql(root))
    for name in SQL_ASSETS:
        sql_asset(name, root)
    if len(manifest["cases"]) != len(CASES):
        raise ValueError("corridor case catalogue differs")
    answer_tables, cases = {}, []
    for case, definition in zip(manifest["cases"], CASES):
        name = definition[0]
        if (set(case) != {"name", "network", "flood_zones", "declared_empty", "rows"} or
                (case["name"], case["network"], case["flood_zones"], case["declared_empty"]) !=
                definition or set(case["rows"]) != set(_answers(name))):
            raise ValueError("corridor case contract differs")
        tables = {}
        for answer in _answers(name):
            file = f"{name}-{answer}.parquet"
            table = pq.read_table(root / file)
            if (not table.schema.equals(schema(answer), check_metadata=True) or
                    table.num_rows != case["rows"][answer]):
                raise ValueError(f"{file}: answer schema or row count differs")
            tables[answer] = answer_tables[file] = table
        cases.append((name, tables))
    if sum(table.num_rows for table in answer_tables.values()) == 0:
        raise ValueError("zero compared corridor rows")
    for name, tables in cases:
        _check_controls(name, tables)
    if capture.answer_digest(answer_tables) != manifest["rows_sha256"]:
        raise ValueError("corridor answer rows differ from the recorded PostGIS digest")
    return manifest
