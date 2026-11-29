#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the retained parcel clipped, join and polygonal overlay fixtures.

Inputs use planar SRID 0 XY coordinate units. The complete statement and named
stages ran independently in the pinned reference. Answers carry full
Int64 IDs, Int32 zone payload and non-NULL WKB; rows are unordered multisets.
Owns manifest.json, zones_mixed.parquet and <case>-<stage>.parquet under
tests/fixtures/pilot-workflows/parcel/. Reads authored complete.sql and
staged.sql there and records their hashes; it does not write SQL assets.
`check_assets` reads the fixture only: the reference identity, the sha256 of
every stored file, of the shared inputs and of the capture SQL
(tools/oracle_manifest.py), and the SQL, inputs and answer shapes against
the generator.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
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
FIXTURE = ROOT / "tests/fixtures/pilot-workflows/parcel"
SHARED_INPUTS = tuple(f"{inputs.TINY.relative_to(ROOT).as_posix()}/{name}"
                      for name in ("inputs.json", "parcels.parquet", "zones.parquet"))
DEFAULT_INSET = inputs.PARAMETERS["study_area_inset_fraction"]
CASES = (("default_empty", DEFAULT_INSET, "zones", True),
         ("overlap", 0.02, "zones", False),
         ("mixed", 0.02, "zones_mixed", False))
STAGES = ("clipped", "join", "overlay")
FIELDS = {"clipped": (("parcel_id", pa.int64()),),
          "join": (("parcel_id", pa.int64()), ("zone_id", pa.int64()),
                   ("zone_type", pa.int32())),
          "overlay": (("parcel_id", pa.int64()), ("zone_id", pa.int64()),
                      ("zone_type", pa.int32()))}
PG_TYPES = {"clipped": ("bigint", "geometry"),
            "join": ("bigint", "bigint", "integer", "geometry"),
            "overlay": ("bigint", "bigint", "integer", "geometry")}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def schema(stage: str) -> pa.Schema:
    geo = json.loads(inputs.schema("parcels").metadata[b"geo"])
    geo["columns"]["geometry"]["geometry_types"] = ["Polygon", "MultiPolygon"]
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[stage]]
    fields.append(pa.field("geometry", pa.binary(), nullable=False))
    metadata = dict(inputs.schema("parcels").metadata)
    metadata[b"geo"] = json.dumps(geo, sort_keys=True, separators=(",", ":")).encode()
    return pa.schema(fields, metadata=metadata)


def mixed_zone_table() -> pa.Table:
    rows = inputs.tiny_rows()["zones"]
    rows[4] = {**rows[4], "geometry": inputs._square(21, 24, 27, 26)}
    rows.append(rows[0].copy())
    rows.extend(({"zone_id": 7, "zone_type": 2, "geometry": None},
                 {"zone_id": 8, "zone_type": 3, "geometry": inputs.wkb.polygon([])}))
    return pa.Table.from_pylist(rows, schema=inputs.schema("zones"))


def mixed_zones() -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(mixed_zone_table(), sink)
    return sink.getvalue().to_pybytes()


def sql_asset(name: str, inset: float, root: Path = FIXTURE) -> str:
    sql = (root / name).read_text().strip().rstrip(";")
    default = str(DEFAULT_INSET)
    literal = re.compile(rf"(?<![\w.]){re.escape(default)}(?![\w.])")
    if name not in ("complete.sql", "staged.sql") or len(literal.findall(sql)) != (1 if name == "complete.sql" else 4):
        raise ValueError(f"{name}: parameter authority differs")
    if inset not in (DEFAULT_INSET, 0.02):
        raise ValueError("undeclared parcel inset")
    return literal.sub(str(inset), sql)


def stage_queries(inset: float) -> tuple[tuple[str, str], ...]:
    """Return the authored stage SELECTs in dependency order."""
    return staged_sql.stage_queries(sql_asset("staged.sql", inset), ("bounds", "study", *STAGES), prefix="parcel_")


def _sources(zones: str) -> tuple[capture.Source, ...]:
    rows = {name: pq.read_table(inputs.TINY / f"{name}.parquet")
            for name in ("parcels", "zones")}
    if zones == "zones_mixed":
        rows["zones"] = pq.read_table(pa.BufferReader(mixed_zones()))
    return (
        capture.Source("parcels", rows["parcels"],
                       (("parcel_id", "bigint"), ("geometry", "bytea"))),
        capture.Source("zones", rows["zones"],
                       (("zone_id", "bigint"), ("zone_type", "integer"),
                        ("geometry", "bytea"))),
    )


def capture_sql(root: Path = FIXTURE) -> str:
    """The capture SQL for each case, in order, to load its sources and capture every
    stored stage. The discriminator, complete-statement and filter-only queries only verify and
    are not part of it."""
    return "\n".join(text for _, inset, zones, _ in CASES for text in (
        capture.load_sql(_sources(zones)),
        *(capture.stage_sql(sql_asset("staged.sql", inset, root), f"parcel_{stage}", FIELDS[stage],
                            PG_TYPES[stage], schema(stage)) for stage in STAGES))) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES]}}


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    source = inputs.check(inputs.TINY)
    if (set(oracle_manifest.fields_of(manifest)) != {"generator", "parameters", "parameter_sha256",
                                                     "space", "comparison", "cases", "rows_sha256"} or
            manifest["generator"] != "tools/pilot_parcel_file_fixture.py"):
        raise ValueError("parcel catalogue identity differs")
    sql_asset("complete.sql", DEFAULT_INSET, root)
    sql_asset("staged.sql", DEFAULT_INSET, root)
    if (manifest["parameters"] != source["parameters"] or manifest["space"] != source["space"] or
            manifest["parameter_sha256"] != digest(json.dumps(source["parameters"], sort_keys=True,
                                                       separators=(",", ":")).encode())):
        raise ValueError("parcel parameter or coordinate contract differs")
    expected = {"complete.sql", "staged.sql", "zones_mixed.parquet",
                *(f"{case}-{stage}.parquet" for case, *_ in CASES for stage in STAGES)}
    oracle_manifest.check(root, manifest, names=expected, inputs=SHARED_INPUTS,
                          tables={"zones_mixed.parquet": mixed_zone_table()}, capture=lambda: capture_sql(root))
    compared = 0
    answer_tables = {}
    for case, definition in zip(manifest["cases"], CASES):
        name, inset, zones, empty = definition
        if (set(case) != {"name", "inset_fraction", "zones", "declared_empty", "rows"} or
                (case["name"], case["inset_fraction"], case["zones"], case["declared_empty"]) != definition or
                set(case["rows"]) != set(STAGES)):
            raise ValueError("parcel case contract differs")
        for stage in STAGES:
            file = f"{name}-{stage}.parquet"
            table = pq.read_table(root / file)
            if not table.schema.equals(schema(stage), check_metadata=True) or \
                    table.num_rows != case["rows"][stage]:
                raise ValueError(f"{name}-{stage}: answer schema or count differs")
            compared += table.num_rows
            answer_tables[file] = table
        if empty != all(case["rows"][stage] == 0 for stage in STAGES):
            raise ValueError(f"{name}: declared empty differs")
        if not empty and any(case["rows"][stage] == 0 for stage in STAGES):
            raise ValueError(f"{name}: zero compared output")
    if compared == 0:
        raise ValueError("zero compared output")
    if capture.answer_digest(answer_tables) != manifest["rows_sha256"]:
        raise ValueError("parcel answer rows differ from their recorded digest")
    return manifest
