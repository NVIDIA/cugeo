#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the projected taxi reverse-geocoding form's inputs and stored PostGIS answers.

Kind: check-only fixture owner. Owns zones.parquet, addresses.parquet, trips.parquet,
<case>-<stage>.parquet and manifest.json under
tests/fixtures/rapids-workflows/taxi-reverse-geocoding/projected/, and reads the authored
complete.sql and staged.sql there. The answers were captured outside the repository from the
pinned PostGIS through tools/pilot_reference_capture.py, sending `capture_sql()`.

Inputs are the spherical form's tiny EPSG:4326 rows with address 24 and pickup 103 moved off the
points they share with address 23 and pickup 102, so no nearest row ties. Membership is the
spherical form's, evaluated in EPSG:4326. Matched points are transformed to EPSG:32618 (WGS 84 /
UTM zone 18N, metres); the nearest address per pickup and nearest pickup per address are planar
KNN in that CRS, `distance_km` the planar distance in metres / 1000. Answers are unordered typed
row multisets; floats keep the reference's bits.

`check_assets` uses no service: it checks each case's answers against an independent
transverse Mercator model, the uniqueness of every nearest row, the source payloads and the
memberships, then the reference identity and every stored file against the manifest
(tools/oracle_manifest.py), and raises ValueError on any difference.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import staged_sql  # noqa: E402
import taxi_reverse_geocoding_file_fixture as spherical  # noqa: E402
import wkb_emptiness_file_fixture as wkb  # noqa: E402

FIXTURE = spherical.FIXTURE / "projected"
CASES = spherical.CASES
PROJECTED = ("projected_addresses", "projected_pickups")
STAGES = ("address_zones", "pickup_zones", "zone_counts", *PROJECTED, "nearest_address", "nearest_pickup",
          "final", "complete")
CLOSE_COLUMNS = ("distance_km",)
COORDINATE_TOLERANCE_M = 1e-6
UTM = {"type": "ProjectedCRS", "name": "WGS 84 / UTM zone 18N", "id": {"authority": "EPSG", "code": 32618}}
MOVED = {("addresses", 24): (-74.0036, 40.7036), ("trips", 103): (-74.0068, 40.7135)}
SOURCE = {"derived_from": "tools/taxi_reverse_geocoding_file_fixture.py",
          "moved": {f"{table}:{key}": list(xy) for (table, key), xy in MOVED.items()}}
PARAMETERS = {"pickup_zone_ordinal_limit": 120, "target_srid": 32618, "distance_unit": "km",
              "zones": {name: zone for name, zone in CASES},
              "tolerance": "|a - b| <= 1e-9 * max(|a|, |b|, 1) km; projected ordinates within 1e-6 m",
              "ties": "none: every nearest row is unique by more than the tolerance"}
COMPARISON = {"rows": "unordered full typed row multiset; exact IDs, text, integers, WKB and occurrences",
              "distance_km": "|a - b| <= 1e-9 * max(|a|, |b|, 1) km", "fare_amount": "exact",
              "projected geometry": "Point WKB type and SRID-free encoding exact; each ordinate within 1e-6 m"}
INPUTS = spherical.INPUTS
FIELDS = {stage: spherical.FIELDS[stage] for stage in STAGES if stage in spherical.FIELDS}
FIELDS["projected_addresses"] = (("address_id", pa.int64()), ("location_id", pa.int64()))
FIELDS["projected_pickups"] = (("trip_id", pa.int64()), ("location_id", pa.int64()))
NULLABLE = spherical.NULLABLE
PG_TYPES = {stage: tuple(spherical._PG[kind] for _, kind in fields) + ("geometry",)
            for stage, fields in FIELDS.items()}


def tiny_rows() -> dict[str, list[dict]]:
    """The spherical form's source rows in file order, with the points of `MOVED` replaced."""
    rows = spherical.tiny_rows()
    for (table, key), xy in MOVED.items():
        column = "address_id" if table == "addresses" else "trip_id"
        next(row for row in rows[table] if row[column] == key)["geometry"] = wkb.point(xy)
    return rows


def input_tables() -> dict[str, pa.Table]:
    return {name: pa.Table.from_pylist(rows, schema=spherical.input_schema(name))
            for name, rows in tiny_rows().items()}


def schema(stage: str) -> pa.Schema:
    if stage not in PROJECTED:
        return spherical.schema(stage)
    geo = json.dumps({"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": {
        "encoding": "WKB", "geometry_types": ["Point"], "crs": UTM, "edges": "planar"}}},
        sort_keys=True, separators=(",", ":")).encode()
    fields = [pa.field(name, kind, nullable=False) for name, kind in FIELDS[stage]]
    return pa.schema([*fields, pa.field("geometry", pa.binary(), nullable=False)], metadata={b"geo": geo})


def sql_asset(name: str, zone: int, root: Path = FIXTURE) -> str:
    """The authored SQL with the declared zone selector substituted for each `:zone` parameter."""
    sql = (root / name).read_text().strip().rstrip(";")
    uses = {"complete.sql": 2, "staged.sql": 4}
    if uses.get(name) != sql.count(":zone") or zone not in dict(CASES).values():
        raise ValueError("undeclared projected taxi SQL asset, zone or parameter")
    return sql.replace(":zone", str(zone))


def stage_queries(zone: int) -> tuple[tuple[str, str], ...]:
    """The authored staged.sql SELECTs in dependency order, every stage but ``complete``."""
    return staged_sql.stage_queries(sql_asset("staged.sql", zone), STAGES[:-1], prefix="taxi_")


def sources() -> tuple[capture.Source, ...]:
    tables = input_tables()
    return tuple(capture.Source(name, tables[name], (*((n, spherical._PG[t]) for n, t, _ in INPUTS[name]),
                                                     ("geometry", "bytea"))) for name in INPUTS)


def _setup(stage: str, zone: int, root: Path) -> str:
    if stage == "complete":
        return f"CREATE TEMP VIEW taxi_complete AS {sql_asset('complete.sql', zone, root)}"
    return sql_asset("staged.sql", zone, root)


def capture_sql(root: Path = FIXTURE) -> str:
    """The SQL the capture sent, in order: the source load, then each case's stage answers."""
    return "\n".join([capture.load_sql(sources()), *(
        capture.stage_sql(_setup(stage, zone, root), f"taxi_{stage}", FIELDS[stage], PG_TYPES[stage],
                          schema(stage)) for _, zone in CASES for stage in STAGES)]) + "\n"


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"cases": [name for name, _ in CASES], "documentation": ["README.md"]}}


def utm18n(lon: float, lat: float) -> tuple[float, float]:
    """WGS 84 longitude/latitude degrees to UTM zone 18N easting/northing metres: Krüger's
    transverse Mercator series in the third flattening to fourth order (Karney 2011, eqs. 7-9 and
    35), central meridian 75°W, scale 0.9996, false easting 500000 m. Series error is below 1e-7 m
    within the zone."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    n = f / (2 - f)
    big_a = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    alpha = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16 + 41 * n ** 4 / 180,
             13 * n ** 2 / 48 - 3 * n ** 3 / 5 + 557 * n ** 4 / 1440,
             61 * n ** 3 / 240 - 103 * n ** 4 / 140,
             49561 * n ** 4 / 161280)
    phi, lam = math.radians(lat), math.radians(lon + 75.0)
    e = 2 * math.sqrt(n) / (1 + n)
    t = math.sinh(math.atanh(math.sin(phi)) - e * math.atanh(e * math.sin(phi)))
    xi, eta = math.atan2(t, math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    x = eta + sum(c * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, c in enumerate(alpha, 1))
    y = xi + sum(c * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, c in enumerate(alpha, 1))
    return 500000.0 + k0 * big_a * x, k0 * big_a * y


def projected_km(a: bytes, b: bytes) -> float:
    """The planar UTM 18N distance between two lon/lat Points, in kilometres."""
    return math.dist(utm18n(*spherical._xy(a)), utm18n(*spherical._xy(b))) / 1000.0


def point_close(blob: bytes, xy: tuple[float, float]) -> bool:
    try:
        got = spherical._xy(blob)
    except ValueError:
        return False
    return all(abs(p - q) <= COORDINATE_TOLERANCE_M for p, q in zip(got, xy))


def nearest_model(zone: int, rows: dict[str, list[dict]]) -> dict[str, dict[int, tuple[float, int]]]:
    """{stage: {id: (distance_km, nearest id)}} for nearest_address and nearest_pickup of `zone` under
    `projected_km`, from the expected memberships; raises ValueError when a nearest row is not unique
    by more than the distance tolerance."""
    points = {"trip_id": {row["trip_id"]: row["geometry"] for row in rows["trips"]},
              "address_id": {row["address_id"]: row["geometry"] for row in rows["addresses"]}}
    members = {"trip_id": [i for i, z in sorted(spherical.EXPECTED_PICKUPS) if z == zone],
               "address_id": [i for i, z in sorted(spherical.EXPECTED_ADDRESSES) if z == zone]}
    model = {}
    for stage, key, other in (("nearest_address", "trip_id", "address_id"),
                              ("nearest_pickup", "address_id", "trip_id")):
        model[stage] = {}
        for value in members[key]:
            ranked = sorted((projected_km(points[key][value], points[other][i]), i) for i in members[other])
            if len(ranked) > 1 and spherical.close(ranked[0][0], ranked[1][0]):
                raise ValueError(f"{stage} {value} has a tied nearest row")
            if ranked:
                model[stage][value] = ranked[0]
    return model


def _check_case(name: str, zone: int, tables: dict[str, pa.Table]) -> None:
    rows = tiny_rows()
    spherical.check_memberships(name, tables, rows)
    addresses = {row["address_id"]: row for row in rows["addresses"]}
    trips = {row["trip_id"]: row for row in rows["trips"]}
    memberships = {"projected_addresses": (spherical.EXPECTED_ADDRESSES, addresses, "address_id"),
                   "projected_pickups": (spherical.EXPECTED_PICKUPS, trips, "trip_id")}
    for stage, (expected, source, key) in memberships.items():
        if spherical._pairs(tables[stage], key, "location_id") != Counter(expected) or any(
                not point_close(row["geometry"], utm18n(*spherical._xy(source[row[key]]["geometry"])))
                for row in tables[stage].to_pylist()):
            raise ValueError(f"{name}: {stage} differs from the memberships or the transverse Mercator model")
    model = nearest_model(zone, rows)
    for stage, key, other in (("nearest_address", "trip_id", "address_id"),
                              ("nearest_pickup", "address_id", "trip_id")):
        wanted = model[stage]
        source = trips if key == "trip_id" else addresses
        observed = tables[stage].to_pylist()
        if (len(observed) != len(wanted) or {row[key] for row in observed} != set(wanted) or any(
                row[other] != wanted[row[key]][1] or not spherical.close(row["distance_km"], wanted[row[key]][0]) or
                row["geometry"] != source[row[key]]["geometry"] for row in observed)):
            raise ValueError(f"{name}: {stage} differs from the projected nearest model")
    final = [(row["trip_id"], trips[row["trip_id"]]["pickup_datetime"], trips[row["trip_id"]]["passenger_count"],
              trips[row["trip_id"]]["fare_amount"], spherical.address_text(addresses[row["address_id"]]),
              row["distance_km"], trips[row["trip_id"]]["geometry"]) for row in tables["nearest_address"].to_pylist()]
    for stage in ("final", "complete"):
        if Counter(tuple(row.values()) for row in tables[stage].to_pylist()) != Counter(final):
            raise ValueError(f"{name}: {stage} payload or address association differs")
    if name == "default":
        by_trip = {row["trip_id"]: row["address_id"] for row in tables["nearest_address"].to_pylist()}
        degrees = min((a for a, z in spherical.EXPECTED_ADDRESSES if z == zone), key=lambda a: math.dist(
            spherical._xy(trips[104]["geometry"]), spherical._xy(addresses[a]["geometry"])))
        by_address = {row["address_id"]: row["trip_id"] for row in tables["nearest_pickup"].to_pylist()}
        if (by_trip[105], by_trip[101], by_trip[104], degrees, by_address[22]) != (23, 25, 26, 33, 102):
            raise ValueError("default: moved-point, NULL-number or metric/degree discriminator lost")
    if (name == "subset_excluded") != (not tables["nearest_address"].num_rows):
        raise ValueError(f"{name}: declared empty nearest domain differs")


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    expected = {"generator", "source", "parameters", "parameter_sha256", "comparison", "cases", "documentation"}
    if (set(oracle_manifest.fields_of(manifest)) != expected or
            manifest["generator"] != "tools/taxi_projected_file_fixture.py" or manifest["source"] != SOURCE or
            manifest["comparison"] != COMPARISON or manifest["parameters"] != PARAMETERS or
            manifest["parameter_sha256"] != hashlib.sha256(oracle_manifest.canonical(PARAMETERS)).hexdigest()):
        raise ValueError("projected taxi catalogue identity differs")
    tables = {}
    for case, (name, zone) in zip(manifest["cases"], CASES):
        if set(case) != {"name", "zone", "rows"} or (case["name"], case["zone"]) != (name, zone) or \
                set(case["rows"]) != set(STAGES):
            raise ValueError("projected taxi case catalogue differs")
        answers = {}
        for stage in STAGES:
            file = f"{name}-{stage}.parquet"
            table = pq.read_table(root / file)
            if not table.schema.equals(schema(stage), check_metadata=True) or table.num_rows != case["rows"][stage]:
                raise ValueError(f"{file}: typed schema or row count differs")
            answers[stage] = tables[file] = table
        _check_case(name, zone, answers)
    stored = {f"{name}.parquet": table for name, table in input_tables().items()}
    oracle_manifest.check(root, manifest, names={"complete.sql", "staged.sql", *stored, *tables},
                          unrecorded={"README.md"}, tables=stored, capture=lambda: capture_sql(root))
    return manifest
