# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check planar insurance-flood SQL captures.

Owns tests/fixtures/rapids-workflows/insurance-flood inputs, answers and manifest.
Source IDs/payloads survive clipping; WKB uses SRID 0 coordinate units and
answers are unordered bags. check verifies retained SQL, input values,
provenance and hashes offline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import oracle_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/rapids-workflows/insurance-flood"
COMMON_INPUTS = ((ROOT / "tests/fixtures/pilot-workflow-inputs/inputs.json").relative_to(ROOT).as_posix(),)
DONOR = {"revision": "df04ce715479c9480714db70a4c06245020653f2",
         "insurance_flood_screening.py": "d1dcc467d151d1e4f02cfebfa4b6c15d370aba166dc014d032014479b290c213",
         "_data.py": "e97e459dbd26fd7b2194629712ea17eaa84413cf9fb1f5875e106e7e48546897"}
CASES = (("default", 0.15, False), ("threshold20", 0.20, False),
         ("declared_empty", 0.60, True))
STAGES = ("clipped", "hits", "candidates", "exposure", "ratios", "qualifying", "risk")
COLUMNS = {
    "clipped": ("parcel_id", "policy_class", "parcel_area", "geom"),
    "hits": ("parcel_id", "policy_class", "parcel_area", "zone_id", "zone_type", "geom"),
    "candidates": ("parcel_id", "policy_class", "parcel_area", "geom"),
    "exposure": ("parcel_id", "policy_class", "parcel_area", "zone_id", "zone_type", "geom"),
    "ratios": ("parcel_id", "policy_class", "parcel_area", "zone_id", "zone_type",
               "geom", "wet_area", "flood_ratio"),
    "qualifying": ("parcel_id", "policy_class", "parcel_area", "zone_id", "zone_type",
                   "geom", "wet_area", "flood_ratio"),
    "risk": ("parcel_id", "policy_class", "parcel_area", "zone_id", "zone_type",
             "geom", "wet_area", "flood_ratio"),
}
TYPES = {stage: ["bigint" if key.endswith("_id") else
                 "integer" if key in ("policy_class", "zone_type") else
                 "geometry" if key == "geom" else "double precision"
                 for key in columns] for stage, columns in COLUMNS.items()}


def encoded(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def environment() -> dict[str, str]:
    return {"python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "pyarrow": pa.__version__}


def schema(layer: str) -> pa.Schema:
    base = inputs.schema("parcels" if layer == "parcels" else
                         "zones" if layer == "flood_zones" else "admin_boundary")
    if layer == "parcels":
        fields = [pa.field("parcel_id", pa.int64(), nullable=False),
                  pa.field("policy_class", pa.int32(), nullable=False), pa.field("geometry", pa.binary())]
    else:
        fields = list(base)
    metadata = dict(base.metadata)
    if layer == "parcels":
        geo = json.loads(metadata[b"geo"])
        geo["columns"]["geometry"]["geometry_types"] = ["Polygon", "MultiPolygon"]
        metadata[b"geo"] = encoded(geo).strip()
    return pa.schema(fields, metadata=metadata)


def input_rows() -> dict[str, list[dict]]:
    wkb = inputs.wkb
    square = lambda *box: wkb.polygon([wkb.square(*box)])
    mixed_ring = [(0, -2), (12, -2), (12, 7), (10, 7), (10, 5),
                  (11, 5), (11, -1), (4, -1), (4, 4), (0, 4), (0, -2)]
    shared = square(-10, -10, 10, 10)
    holed = wkb.polygon([wkb.square(40, 0, 50, 10),
                          list(reversed(wkb.square(43, 3, 47, 7)))])
    multipart = wkb.multi(6, [square(60, 0, 64, 4), square(66, 0, 70, 4)])
    parcels = [(1, 11, shared), (2, 22, square(20, 0, 30, 10)),
               (3, 33, holed), (4, 44, multipart), (5, 55, shared),
               (6, 66, None), (7, 77, wkb.polygon([])),
               (8, 88, square(80, 0, 90, 10)), (9, 99, square(110, 0, 120, 10)),
               (10, 101, square(140, 0, 150, 10)),
               (11, 111, square(95, 0, 99, 4)),
               (12, 121, square(48, 0, 52, 10)),
               (13, 131, square(70, 0, 80, 10))]
    zones = [(1, 1, square(0, 0, 4, 4)), (2, 2, square(0, 0, 5, 4)),
             (3, 3, square(20, 0, 27, 2)), (4, 4, square(20, 2, 27, 4)),
             (5, 5, square(40, 0, 43, 7)), (6, 6, square(44, 4, 46, 6)),
             (7, 7, square(66, 0, 70, 4)), (8, 8, square(90, 0, 94, 10)),
             (9, 9, square(43, 4, 44, 5)), (10, 10, None),
             (11, 11, wkb.polygon([])), (12, 12, wkb.polygon([mixed_ring])),
             (13, 13, square(48, 0, 51, 4)),
             (14, 14, square(70, 0, 75, 4)), (15, 15, square(75, 6, 80, 10))]
    return {
        "parcels": [dict(parcel_id=i, policy_class=p, geometry=g) for i, p, g in parcels],
        "flood_zones": [dict(zone_id=i, zone_type=p, geometry=g) for i, p, g in zones],
        "admin_boundary": [
            dict(admin_id=1, admin_name="West", geometry=square(0, 0, 50, 10)),
            dict(admin_id=2, admin_name="East", geometry=square(40, 0, 100, 10)),
            dict(admin_id=3, admin_name="Collection contact",
                 geometry=wkb.polygon([[(x + 140, y) for x, y in mixed_ring]])),
        ],
    }


def sql_asset(name: str, threshold: float, root: Path = FIXTURE) -> str:
    if name not in ("complete.sql", "staged.sql") or threshold not in (0.15, 0.20, 0.60):
        raise ValueError("SQL asset or threshold differs")
    sql = (root / name).read_text().strip().rstrip(";")
    marker = "0.15::double precision"
    if sql.count(marker) != 1 or sql.count("ST_Intersection(") != 2:
        raise ValueError(f"{name}: clipping, overlay or threshold differs")
    if sql.count("ORDER BY parcel_id, flood_ratio DESC, zone_id") != 1:
        raise ValueError(f"{name}: risk selection has no total order")
    return sql.replace(marker, f"{threshold:.2f}::double precision")


def stage_queries(threshold):
    """Return authored SELECTs in dependency order without changing their bytes."""
    import staged_sql

    return staged_sql.stage_queries(sql_asset("staged.sql", threshold), STAGES, prefix="insurance_")


def load_sql(rows: dict[str, list[dict]]) -> str:
    statements = []
    for layer, data in rows.items():
        keys = [field.name for field in schema(layer) if field.name != "geometry"]
        types = ["bigint" if key.endswith("_id") else "integer" if key != "admin_name"
                 else "text" for key in keys]
        statements.append(f"CREATE TABLE {layer} (" + ", ".join(
            f"{key} {kind}" for key, kind in zip(keys, types)) + ", geometry bytea);")
        for row in data:
            values = [str(row[key]) if isinstance(row[key], int) else "'" + row[key].replace("'", "''") + "'"
                      for key in keys]
            blob = row["geometry"]
            values.append("NULL" if blob is None else f"decode('{blob.hex()}','hex')")
            statements.append(f"INSERT INTO {layer} VALUES (" + ", ".join(values) + ");")
    return "\n".join(statements)


def _schema_sql(view: str) -> str:
    return ("SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
            f"WHERE attrelid='pg_temp.{view}'::regclass AND attnum>0 ORDER BY attnum")


def _rows_sql(view: str, stage: str) -> str:
    projected = [f"encode(ST_AsBinary(geom), 'hex')" if key == "geom" else key for key in COLUMNS[stage]]
    return f"SELECT {', '.join(projected)} FROM {view}"


def _queries(threshold: float, root: Path = FIXTURE) -> list[tuple[str, str, str]]:
    """Every answer of a case of `threshold`, as (setup SQL, view, stage), in capture order:
    each stage of staged.sql, then complete.sql."""
    staged = sql_asset("staged.sql", threshold, root)
    return [*((staged, f"insurance_{stage}", stage) for stage in STAGES),
            (f"CREATE TEMP VIEW insurance_complete AS {sql_asset('complete.sql', threshold, root)}",
             "insurance_complete", "risk")]


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL that loaded each case's inputs and captured its answers, in order."""
    rows, parts = input_rows(), []
    for _, threshold, _ in CASES:
        parts.append(load_sql(rows))
        for setup, view, stage in _queries(threshold, root):
            parts += [setup, _schema_sql(view), setup, _rows_sql(view, stage)]
    return "\n".join(parts) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, *_ in CASES], "documentation": ["README.md"]}}


def check_assets(root: Path = FIXTURE) -> dict:
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    manifest = json.loads((root / "manifest.json").read_text())
    inputs.check(inputs.TINY)
    if (manifest["generator"] != "tools/insurance_flood_file_fixture.py" or
            manifest["donor"] != DONOR or
            manifest["parameters"] != {"thresholds": [case[1] for case in CASES],
                                        "srid": 0, "units": "coordinate units"}):
        raise ValueError("insurance source or parameter identity differs")
    if set(oracle_manifest.fields_of(manifest)) != {"generator", "donor", "environment", "parameters", "cases",
                                                         "documentation"}:
        raise ValueError("manifest fields differ")
    if (not isinstance(manifest["environment"], dict) or
            set(manifest["environment"]) != {"python", "pyarrow"} or
            not all(isinstance(value, str) and value for value in manifest["environment"].values())):
        raise ValueError("generating environment missing")
    expected = {"complete.sql", "staged.sql", *(f"{name}.parquet" for name in input_rows()),
                *(f"{name}-answers.json" for name, *_ in CASES)}
    oracle_manifest.check(root, manifest, names=expected, inputs=COMMON_INPUTS, unrecorded={"README.md"},
                          tables={f"{layer}.parquet": pa.Table.from_pylist(rows, schema=schema(layer))
                                  for layer, rows in input_rows().items()},
                          capture=lambda: capture_sql(root))
    for case, (name, threshold, empty) in zip(manifest["cases"], CASES):
        if (set(case) != {"name", "threshold", "declared_empty", "rows"} or
                (case["name"], case["threshold"], case["declared_empty"]) !=
                (name, threshold, empty) or set(case["rows"]) != set(STAGES)):
            raise ValueError(f"{name}: case contract differs")
        if not empty:
            answers = json.loads((root / f"{name}-answers.json").read_text())
            ratios = {(r["parcel_id"], r["zone_id"]): r["flood_ratio"] for r in answers["ratios"]["rows"]}
            risk = {(r["parcel_id"], r["zone_id"]) for r in answers["risk"]["rows"]}
            if (ratios.get((13, 14)) != "0.2" or ratios.get((13, 15)) != "0.2" or
                    (13, 14) not in risk or (13, 15) in risk):
                raise ValueError(f"{name}: an equal-ratio tie does not select the lowest zone ID")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["check"])
    parser.parse_args()
    check_assets()
    print(f"insurance check: {len(CASES)} cases")


if __name__ == "__main__":
    main()
