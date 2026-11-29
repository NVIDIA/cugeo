#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check pinned SQL habitat corridor captures.

Owns tests/fixtures/pilot-workflows/habitat-corridor-compliance inputs,
manifest and answers; authored complete/staged/control SQL is hashed.
Inputs are planar SRID 0 XY coordinate units. Answers are unordered full-row
bags with exact Float64 bits and WKB. check verifies stored rows/control
discrimination offline, without geometry computation.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/habitat-corridor-compliance"
SHARED = ROOT / "tests/fixtures/pilot-workflow-inputs"
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2",
         "habitat_corridor_compliance.py": "7583b2c436383cc62c1112f5d2467350d5602be65bed5393f6c4af9211ee5b43",
         "_data.py": "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}
PARAMETERS = {"riparian_setback": 35.0, "buffer_segments_per_quadrant": 8,
              "reporting_region_modulus": 7, "srid": 0, "units": "coordinate units"}
LOCAL_INPUTS = ("waterways", "habitat", "habitat_far", "parcels_grouped")
SHARED_INPUTS = ("inputs.json", "parcels.parquet", "exclusion_zones.parquet", "admin_boundary.parquet")
SQL_ASSETS = ("complete.sql", "staged.sql", "controls.sql")
CASES = (("default", "parcels", "habitat", False, ("wrong_join", "wrong_area")),
         ("grouped", "parcels_grouped", "habitat", False, ("wrong_join", "wrong_area", "wrong_ungrouped")),
         ("no_habitat", "parcels", "habitat_far", True, ()))
CONTROLLED = "summary"
STAGES = ("admin_union", "admin_clip", "admin_parcels", "waterway_buffers", "riparian",
          "corridor_clip", "corridor_parcels", "habitat_parcels", "impacted", "summary")
CONTROLS = ("wrong_join", "wrong_area", "wrong_ungrouped")
ANSWERS = (*STAGES, "complete")
_REGION = (("parcel_id", pa.int64()), ("reporting_region", pa.string()))
_SUMMARY = (("reporting_region", pa.string()), ("parcel_count", pa.int64()),
            ("impacted_area", pa.float64()))
FIELDS = {"admin_union": (), "admin_clip": (("parcel_id", pa.int64()),),
          "admin_parcels": _REGION, "waterway_buffers": (("waterway_id", pa.int64()),),
          "riparian": (("corridor_id", pa.int64()),), "corridor_clip": _REGION,
          "corridor_parcels": _REGION, "habitat_parcels": _REGION,
          "impacted": (*_REGION, ("impacted_area", pa.float64())),
          **{answer: _SUMMARY for answer in ("summary", "complete", *CONTROLS)}}
_PG = {pa.int64(): "bigint", pa.string(): "text", pa.float64(): "double precision"}
PG_TYPES = {answer: tuple(_PG[kind] for _, kind in fields) + ("geometry",)
            for answer, fields in FIELDS.items()}
NULLABLE_GEOMETRY = {"waterway_buffers"}
ANY_GEOMETRY = {"admin_clip", "corridor_clip"}
COMPARISON = {"rows": "unordered full typed row multiset; exact Int64, text and WKB between SQL forms",
              "impacted_area": "float64 bits of the reference, compared exactly",
              "controls": "each case control is a bag of full rows, geometry by WKB bytes, that differs "
                          "from the summary answer"}
INPUT_SHA256 = tuple(f"{SHARED.relative_to(ROOT).as_posix()}/{name}" for name in SHARED_INPUTS)


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def shared_catalog() -> dict:
    return json.loads((SHARED / "inputs.json").read_text())


def _with_geo(base: pa.Schema, fields: list[pa.Field], kinds: list[str]) -> pa.Schema:
    geo = json.loads(base.metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = kinds
    return pa.schema(fields, metadata={b"geo": encoded(geo), b"cugeo:space": base.metadata[b"cugeo:space"]})


def _parcel_schema() -> pa.Schema:
    return pq.read_schema(SHARED / "parcels.parquet")


def input_schema(layer: str) -> pa.Schema:
    base = _parcel_schema()
    if layer == "parcels_grouped":
        return base
    geometry = pa.field("geometry", pa.binary(), nullable=True)
    if layer == "waterways":
        return _with_geo(base, [pa.field("waterway_id", pa.int64(), nullable=False), geometry], ["LineString"])
    if layer in ("habitat", "habitat_far"):
        return _with_geo(base, [pa.field("habitat_id", pa.int64(), nullable=False),
                                pa.field("species", pa.string(), nullable=False), geometry], ["Polygon"])
    raise ValueError(f"undeclared habitat corridor input {layer}")


def _line(points) -> bytes:
    return struct.pack("<BII", 1, 2, len(points)) + b"".join(struct.pack("<2d", *p) for p in points)


def _polygon(rings) -> bytes:
    return struct.pack("<BII", 1, 3, len(rings)) + b"".join(
        struct.pack("<I", len(ring)) + b"".join(struct.pack("<2d", *p) for p in ring) for ring in rings)


def _square(x0: float, y0: float, x1: float, y1: float) -> bytes:
    return _polygon([[(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]])


def input_rows() -> dict[str, list[dict]]:
    """Workflow-local rows. Waterway 1's corridor edge x = -5 cuts parcel 1 between
    protected areas 1 and 2; waterway 2's corridor edge y = 400 meets parcel 6 in
    a line; habitat 4 lies in parcel 2's hole; parcel 8 shares region 1 with
    parcel 1 and meets habitat only along an edge; parcel 9 shares region 2 with
    the unimpacted parcel 2."""
    square = _square
    waterways = [(1, _line([(30, -50), (30, 50)])), (2, _line([(390, 365), (420, 365)])),
                 (3, None), (4, _line([])), (5, _line([(0, 60), (60, 60)]))]
    habitat = [(1, "heron", square(-4, -4, 0, 0)), (2, "otter", square(2, 2, 6, 6)),
               (3, "heron", square(21, 21, 22, 22)), (4, "newt", square(24, 24, 26, 26)),
               (5, "kingfisher", square(12, -1, 13, 1)), (6, "otter", square(405, 395, 406, 405)),
               (7, "heron", None), (8, "newt", _polygon([]))]
    parcels = pq.read_table(SHARED / "parcels.parquet").to_pylist() + [
        {"parcel_id": 8, "geometry": square(6, -6, 12, 0)},
        {"parcel_id": 9, "geometry": square(-4, -12, -1, -3)}]
    return {"waterways": [{"waterway_id": i, "geometry": g} for i, g in waterways],
            "habitat": [{"habitat_id": i, "species": s, "geometry": g} for i, s, g in habitat],
            "habitat_far": [{"habitat_id": 20, "species": "heron", "geometry": square(1000, 1000, 1001, 1001)},
                            {"habitat_id": 21, "species": "otter", "geometry": None}],
            "parcels_grouped": parcels}


def input_table(layer: str) -> pa.Table:
    return pa.Table.from_pylist(input_rows()[layer], schema=input_schema(layer))


def case_inputs(parcels: str, habitat: str, root: Path = FIXTURE) -> dict[str, pa.Table]:
    """The tables one case loads: the workflow-local inputs stored under `root` and the shared inputs."""
    def shared(name: str) -> pa.Table:
        return pq.read_table(SHARED / f"{name}.parquet")

    def local(layer: str) -> pa.Table:
        return pq.read_table(root / f"{layer}.parquet")
    return {"parcels": shared("parcels") if parcels == "parcels" else local(parcels),
            "waterways": local("waterways"), "habitat": local(habitat),
            "protected_areas": shared("exclusion_zones"), "admin_boundary": shared("admin_boundary")}


def schema(answer: str) -> pa.Schema:
    kinds = [] if answer in ANY_GEOMETRY else ["Polygon", "MultiPolygon"]
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[answer]]
    fields.append(pa.field("geometry", pa.binary(), nullable=answer in NULLABLE_GEOMETRY))
    return _with_geo(_parcel_schema(), fields, kinds)


def sql_asset(name: str, root: Path = FIXTURE) -> str:
    """The authored SQL text without its final semicolon."""
    if name not in SQL_ASSETS:
        raise ValueError(f"undeclared habitat corridor SQL asset {name}")
    return (root / name).read_text().strip().rstrip(";")


def _sources(tables: dict[str, pa.Table]) -> tuple[capture.Source, ...]:
    columns = {"parcels": (("parcel_id", "bigint"),),
               "waterways": (("waterway_id", "bigint"),),
               "habitat": (("habitat_id", "bigint"), ("species", "text")),
               "protected_areas": (("exclusion_id", "bigint"), ("exclusion_type", "integer")),
               "admin_boundary": (("admin_id", "bigint"), ("admin_name", "text"))}
    return tuple(capture.Source(name, tables[name], (*columns[name], ("geometry", "bytea"))) for name in columns)


def _captures(controls: tuple[str, ...], root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Each stored answer of a case with `controls`: its name, setup SQL and view, in capture order."""
    staged = sql_asset("staged.sql", root)
    wrong = f"{staged};{sql_asset('controls.sql', root)}"
    return [*((stage, staged, f"hcc_{stage}") for stage in STAGES),
            ("complete", f"CREATE TEMP VIEW hcc_complete AS {sql_asset('complete.sql', root)}", "hcc_complete"),
            *((control, wrong, f"hcc_{control}") for control in controls)]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL that loaded each case's sources, then captured every stored answer, in order."""
    return "\n".join(text for _, parcels, habitat, _, controls in CASES for text in (
        capture.load_sql(_sources(case_inputs(parcels, habitat, root))),
        *(capture.stage_sql(setup, view, FIELDS[answer], PG_TYPES[answer], schema(answer))
          for answer, setup, view in _captures(controls, root)))) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def case_files(name: str, controls: tuple[str, ...]) -> dict[str, str]:
    """Answer name to file name of one case."""
    return {answer: f"{name}-{answer}.parquet" for answer in (*ANSWERS, *controls)}


def _bag(table: pa.Table) -> Counter:
    return Counter(tuple(row.values()) for row in table.to_pylist())


def _check_case(name: str, empty: bool, controls: tuple[str, ...], tables: dict[str, pa.Table]) -> None:
    """The two SQL forms agree, the declared emptiness holds and every control differs from its answer."""
    if _bag(tables["summary"]) != _bag(tables["complete"]):
        raise ValueError(f"{name}: complete and staged final full rows differ")
    if empty != (tables["summary"].num_rows == 0):
        raise ValueError(f"{name}: declared empty final differs")
    for control in controls:
        if _bag(tables[control]) == _bag(tables[CONTROLLED]):
            raise ValueError(f"{name}: control {control} does not differ from its answer {CONTROLLED}")


def _check_shared() -> dict:
    catalog = shared_catalog()
    if catalog["parameters"]["buffer_segments_per_quadrant"] != PARAMETERS["buffer_segments_per_quadrant"] or \
            catalog["space"] != {"srid": PARAMETERS["srid"], "axes": ["x", "y"], "units": PARAMETERS["units"]}:
        raise ValueError("shared pilot input parameters or space differ")
    return catalog


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    catalog = _check_shared()
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "donor", "parameters", "space",
                                                     "comparison", "cases", "rows_sha256"} or
            manifest["generator"] != "tools/habitat_corridor_compliance_file_fixture.py" or
            manifest["donor"] != DONOR or manifest["parameters"] != PARAMETERS or
            manifest["space"] != catalog["space"] or manifest["comparison"] != COMPARISON):
        raise ValueError("habitat corridor provenance, parameter or comparison contract differs")
    expected = {*SQL_ASSETS, *(f"{layer}.parquet" for layer in LOCAL_INPUTS),
                *(file for name, *_, controls in CASES for file in case_files(name, controls).values())}
    oracle_manifest.check(root, manifest, names=expected, inputs=INPUT_SHA256,
                          tables={f"{layer}.parquet": input_table(layer) for layer in LOCAL_INPUTS},
                          capture=lambda: capture_sql(root))
    for name in SQL_ASSETS:
        sql_asset(name, root)
    if [case.get("name") for case in manifest["cases"]] != [name for name, *_ in CASES]:
        raise ValueError("habitat corridor case catalogue differs")
    answer_tables, compared = {}, 0
    for case, (name, parcels, habitat, empty, controls) in zip(manifest["cases"], CASES):
        files = case_files(name, controls)
        if (set(case) != {"name", "parcels", "habitat", "declared_empty", "controls", "rows"} or
                (case["parcels"], case["habitat"], case["declared_empty"], case["controls"]) !=
                (parcels, habitat, empty, list(controls)) or set(case["rows"]) != set(files)):
            raise ValueError(f"{name}: case contract differs")
        tables = {}
        for answer, file in files.items():
            table = pq.read_table(root / file)
            if not table.schema.equals(schema(answer), check_metadata=True):
                raise ValueError(f"{file}: answer schema differs from its declaration")
            if table.num_rows != case["rows"][answer]:
                raise ValueError(f"{file}: answer row count differs from the manifest")
            tables[answer] = answer_tables[file] = table
            compared += table.num_rows
        _check_case(name, empty, controls, tables)
    if compared == 0:
        raise ValueError("habitat corridor answers compared zero rows")
    if capture.answer_digest(answer_tables) != manifest["rows_sha256"]:
        raise ValueError("habitat corridor answer full rows differ from pinned PostGIS")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check"])
    parser.parse_args()
    try:
        check_assets()
    except (ValueError, FileNotFoundError, OSError) as error:
        print(f"habitat corridor check: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"habitat corridor check: {len(CASES)} cases")


if __name__ == "__main__":
    main()
