#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check planar flood-exposure SQL captures.

Owns tests/fixtures/pilot-workflows/flood-exposure inputs, manifest and answers.
Source IDs distinguish rows with identical WKB. Answers are unordered full-row
bags; final centroid buffers use SRID 0 coordinate units. check verifies stored
identity, hashes, SQL, inputs and schemas offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import oracle_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/flood-exposure"
DONOR_REVISION = "df04ce715479c9480714db70a4c06245020653f2"
DONOR_SHA256 = {"flood_exposure.py": "2fe686b1d6691e28cb951e208fcf318470580eccdecf9babae445cb39d18bdcc",
                "_data.py": "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}
SHARED_INPUTS = (f"{inputs.TINY.relative_to(ROOT).as_posix()}/inputs.json",)
RADIUS = 50.0
SEGMENTS = inputs.PARAMETERS["buffer_segments_per_quadrant"]
CASES = (("default", RADIUS, "flood_zones", False),
         ("radius20", 20.0, "flood_zones", False),
         ("no_match", RADIUS, "flood_zones_far", True))
STAGES = ("repaired", "joined", "selected", "risk_zones")
COLUMNS = {"repaired": ("building_id", "occupants", "geom"),
           "joined": ("building_id", "occupants", "zone_id", "severity", "geom"),
           "selected": ("building_id", "occupants", "geom"),
           "risk_zones": ("building_id", "occupants", "geom")}
TYPES = {stage: ["bigint" if col.endswith("_id") else "integer" if col in ("occupants", "severity")
                 else "geometry" for col in columns] for stage, columns in COLUMNS.items()}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def input_schema(layer: str) -> pa.Schema:
    base = inputs.schema("buildings" if layer == "buildings" else "zones")
    geo = json.loads(base.metadata[b"geo"])
    fields = [pa.field("building_id", pa.int64(), nullable=False),
              pa.field("occupants", pa.int32(), nullable=False)] if layer == "buildings" else [
              pa.field("zone_id", pa.int64(), nullable=False),
              pa.field("severity", pa.int32(), nullable=False)]
    return pa.schema([*fields, pa.field("geometry", pa.binary())], metadata={
        b"geo": encoded(geo).strip(), b"cugeo:space": base.metadata[b"cugeo:space"]})


def input_rows() -> dict[str, list[dict]]:
    square = lambda *box: inputs.wkb.polygon([inputs.wkb.square(*box)])
    invalid = inputs.wkb.polygon([[(10, 0), (16, 4), (10, 5), (14, 0), (10, 0)]])
    holed = inputs.wkb.polygon([inputs.wkb.square(20, 20, 30, 30),
                                list(reversed(inputs.wkb.square(23, 23, 27, 27)))])
    buildings = [(1, 11, square(-2, -2, 0, 0)), (2, 22, square(-2, -2, 0, 0)),
                 (3, 33, invalid), (4, 44, None), (5, 55, inputs.wkb.polygon([])),
                 (6, 66, holed), (7, 77, square(70, 70, 72, 72))]
    zones = [(10, 1, square(-3, -3, 1, 1)), (11, 2, square(-1, -1, 2, 2)),
             (12, 3, square(9, -1, 17, 6)), (13, 4, square(24, 24, 26, 26)),
             (14, 5, square(30, 22, 32, 28)), (15, 6, None),
             (16, 7, inputs.wkb.polygon([]))]
    return {"buildings": [dict(building_id=i, occupants=p, geometry=g) for i, p, g in buildings],
            "flood_zones": [dict(zone_id=i, severity=p, geometry=g) for i, p, g in zones],
            "flood_zones_far": [dict(zone_id=20, severity=8, geometry=square(100, 100, 101, 101))]}


def sql_asset(name: str, radius: float, root: Path = FIXTURE) -> str:
    sql = (root / name).read_text().strip().rstrip(";")
    pattern = re.compile(r"ST_Buffer\(ST_Centroid\(geom\),\s*([0-9.]+),\s*'quad_segs=([0-9]+)'\)")
    matches = pattern.findall(sql)
    if (name not in ("complete.sql", "staged.sql") or len(matches) != 1 or
            matches[0] != (str(RADIUS), str(SEGMENTS)) or sql.count("ST_Buffer(") != 1 or
            radius not in (RADIUS, 20.0)):
        raise ValueError(f"{name}: radius or segments authority differs")
    return pattern.sub(lambda match: match.group(0).replace(str(RADIUS), str(radius)), sql)


def stage_queries(radius):
    """Return authored SELECTs in dependency order without changing their bytes."""
    import staged_sql

    return staged_sql.stage_queries(sql_asset("staged.sql", radius), STAGES, prefix="flood_")


def load_sql(rows: dict[str, list[dict]], zone_layer: str) -> str:
    statements = []
    for table, layer in (("buildings", "buildings"), ("flood_zones", zone_layer)):
        columns = COLUMNS["repaired"][:2] if table == "buildings" else ("zone_id", "severity")
        statements.append(f"CREATE TABLE {table} ({columns[0]} bigint, {columns[1]} integer, geometry bytea);")
        for row in rows[layer]:
            blob = row["geometry"]
            geometry = "NULL" if blob is None else f"decode('{blob.hex()}','hex')"
            statements.append(f"INSERT INTO {table} VALUES ({row[columns[0]]}, {row[columns[1]]}, {geometry});")
    return "\n".join(statements)


def _schema_sql(view: str) -> str:
    return ("SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
            f"WHERE attrelid = 'pg_temp.{view}'::regclass AND attnum > 0 ORDER BY attnum")


def _rows_sql(view: str, stage: str) -> str:
    columns = COLUMNS[stage]
    return f"SELECT {', '.join(columns[:-1])}, encode(ST_AsBinary(geom), 'hex') FROM {view}"


def _queries(radius: float, root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Every answer of a case of `radius`, as (setup SQL, view, stage), in capture order:
    each stage of staged.sql, then complete.sql."""
    staged = sql_asset("staged.sql", radius, root)
    return [*((staged, f"flood_{stage}", stage) for stage in STAGES),
            (f"CREATE TEMP VIEW flood_complete AS {sql_asset('complete.sql', radius, root)}",
             "flood_complete", "risk_zones")]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL that loaded each case's inputs and captured its answers, in order."""
    rows, parts = input_rows(), []
    for _, radius, zones, _ in CASES:
        parts.append(load_sql(rows, zones))
        for setup, view, stage in _queries(radius, root):
            parts += [setup, _schema_sql(view), setup, _rows_sql(view, stage)]
    return "\n".join(parts) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    inputs.check(inputs.TINY)
    parameters = {"radius": RADIUS, "segments_per_quadrant": SEGMENTS,
                  "srid": 0, "units": "coordinate units"}
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "donor", "parameters",
                                                     "parameter_sha256", "cases"} or
            manifest["generator"] != "tools/flood_exposure_file_fixture.py" or
            manifest["donor"] != {"revision": DONOR_REVISION, "sha256": DONOR_SHA256} or
            manifest["parameters"] != parameters or
            manifest["parameter_sha256"] != digest(encoded(parameters))):
        raise ValueError("flood provenance or parameter contract differs")
    sql_asset("complete.sql", RADIUS, root)
    sql_asset("staged.sql", RADIUS, root)
    rows = input_rows()
    expected = {"complete.sql", "staged.sql", *(f"{name}.parquet" for name in rows),
                *(f"{name}-answers.json" for name, *_ in CASES)}
    oracle_manifest.check(root, manifest, names=expected, inputs=SHARED_INPUTS, capture=lambda: capture_sql(root))
    for layer, data in rows.items():
        path = root / f"{layer}.parquet"
        model = pa.Table.from_pylist(data, schema=input_schema(layer))
        if not pq.read_table(path).equals(model, check_metadata=True):
            raise ValueError(f"{layer}: input discriminator differs")
    compared = 0
    for case, definition in zip(manifest["cases"], CASES):
        name, radius, zones, empty = definition
        if (set(case) != {"name", "radius", "zones", "declared_empty", "rows"} or
                (case["name"], case["radius"], case["zones"], case["declared_empty"]) != definition or
                set(case["rows"]) != set(STAGES)):
            raise ValueError("flood case contract differs")
        answers = json.loads((root / f"{name}-answers.json").read_text())
        if set(answers) != set(STAGES):
            raise ValueError(f"{name}: stage catalogue differs")
        for stage in STAGES:
            answer = answers[stage]
            if (set(answer) != {"columns", "types", "rows"} or
                    answer["columns"] != list(COLUMNS[stage]) or answer["types"] != TYPES[stage] or
                    not isinstance(answer["rows"], list) or len(answer["rows"]) != case["rows"][stage]):
                raise ValueError(f"{name}-{stage}: answer schema or count differs")
            for row in answer["rows"]:
                if (set(row) != set(COLUMNS[stage]) or
                        any(type(row[key]) is not int for key in COLUMNS[stage][:-1]) or
                        (row["geom"] is None and stage != "repaired") or
                        (row["geom"] is not None and
                         (not isinstance(row["geom"], str) or not re.fullmatch(r"(?:[0-9a-f]{2})+", row["geom"])))):
                    raise ValueError(f"{name}-{stage}: malformed full row")
            compared += len(answer["rows"])
        if empty != (case["rows"]["risk_zones"] == 0) or (not empty and
                any(case["rows"][stage] == 0 for stage in STAGES)):
            raise ValueError(f"{name}: declared empty or unexamined stage")
    if compared == 0:
        raise ValueError("zero compared rows")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check"])
    parser.parse_args()
    check_assets()
    print(f"flood check: {len(CASES)} cases")


if __name__ == "__main__":
    main()
