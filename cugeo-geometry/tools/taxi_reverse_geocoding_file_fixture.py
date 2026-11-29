#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the taxi reverse-geocoding workflow's inputs and stored PostGIS answers.

Kind: check-only fixture owner. Owns zones.parquet, addresses.parquet, trips.parquet,
<case>-<stage>.parquet and manifest.json under tests/fixtures/rapids-workflows/taxi-reverse-geocoding/,
and reads the authored complete.sql and staged.sql there. The answers were captured outside the
repository from the pinned PostGIS through tools/pilot_reference_capture.py, sending `capture_sql()`.

Inputs are tiny synthetic EPSG:4326 longitude/latitude WKB with stable source IDs. Zone
membership is strict ST_Contains; pickups match only zones with source ordinal below 120.
Distances are ST_DistanceSphere with radius 6371000 m, in kilometres. Nearest rows break exact
distance ties by the lower ID. Answers are unordered typed row multisets; floats keep the
reference's bits.

`check_assets` uses no service: it renders the inputs and the capture SQL, checks each case's
answers against the independent haversine model, the tie rule, candidate completeness and the
source payloads, then the reference identity and every stored file against the manifest
(tools/oracle_manifest.py), and raises ValueError on any difference.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import staged_sql  # noqa: E402
import wkb_emptiness_file_fixture as wkb  # noqa: E402
from zip_stop_counts_file_fixture import CRS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/rapids-workflows/taxi-reverse-geocoding"
CASES = (("default", 13), ("variation", 4), ("subset_excluded", 121))
STAGES = ("address_zones", "pickup_zones", "zone_counts", "candidates", "nearest_address",
          "nearest_pickup", "final", "complete")
RADIUS_KM = 6371.0
CLOSE_COLUMNS = ("distance_km",)
SOURCE = {"url": "https://github.com/rapidsai/cuspatial/blob/126ef134df17350dd7ac9d700dd35555f575b039/"
                 "notebooks/Taxi_Dropoff_Reverse_Geocoding.ipynb",
          "sha256": "d3f7200b3733797ab8c8c2ac6ff656bf3db73bb048dcffbcb06df33400b6df92",
          "cells": {"inputs": [3, 5], "memberships": [6, 7], "counts": [8], "candidates": [10, 12],
                    "nearest": [12, 14], "address": [15], "final": [17]}}
PARAMETERS = {"pickup_zone_ordinal_limit": 120, "radius_m": 6371000.0, "distance_unit": "km",
              "default_zone": 13, "donor_neighborhood_ordinal": 12,
              "zones": {name: zone for name, zone in CASES},
              "tolerance": "|a - b| <= 1e-9 * max(|a|, |b|, 1) km",
              "ties": "lower address_id per trip; lower trip_id per address"}
COMPARISON = {"rows": "unordered full typed row multiset; exact IDs, text, integers, WKB and occurrences",
              "distance_km": PARAMETERS["tolerance"], "fare_amount": "exact"}
INPUTS = {
    "zones": (("zone_ordinal", pa.int64(), False), ("location_id", pa.int64(), False),
              ("zone", pa.string(), False)),
    "addresses": (("address_id", pa.int64(), False), ("add_number", pa.int64(), True),
                  ("stn_predir", pa.string(), True), ("street_name", pa.string(), True),
                  ("stn_postyp", pa.string(), True)),
    "trips": (("trip_id", pa.int64(), False), ("pickup_datetime", pa.string(), False),
              ("passenger_count", pa.int64(), False), ("fare_amount", pa.float64(), False)),
}
FIELDS = {
    "address_zones": (("address_id", pa.int64()), ("location_id", pa.int64())),
    "pickup_zones": (("trip_id", pa.int64()), ("location_id", pa.int64())),
    "zone_counts": (("location_id", pa.int64()), ("zone_ordinal", pa.int64()),
                    ("address_count", pa.int64()), ("pickup_count", pa.int64())),
    "candidates": (("trip_id", pa.int64()), ("address_id", pa.int64()), ("distance_km", pa.float64())),
    "nearest_address": (("trip_id", pa.int64()), ("address_id", pa.int64()), ("distance_km", pa.float64())),
    "nearest_pickup": (("address_id", pa.int64()), ("trip_id", pa.int64()), ("distance_km", pa.float64())),
    "final": (("trip_id", pa.int64()), ("pickup_datetime", pa.string()), ("passenger_count", pa.int64()),
              ("fare_amount", pa.float64()), ("pickup_address", pa.string()), ("distance_km", pa.float64())),
}
FIELDS["complete"] = FIELDS["final"]
NULLABLE = {("zone_counts", "pickup_count"), ("zone_counts", "geometry"),
            ("final", "pickup_address"), ("complete", "pickup_address")}
_PG = {pa.int64(): "bigint", pa.float64(): "double precision", pa.string(): "text"}
PG_TYPES = {stage: tuple(_PG[kind] for _, kind in fields) + ("geometry",) for stage, fields in FIELDS.items()}


def _box(x0, y0, x1, y1):
    return wkb.polygon([wkb.square(x0, y0, x1, y1)])


def tiny_rows() -> dict[str, list[dict]]:
    """Source rows in file order. Zone 13 (ordinal 12) has a hole, a boundary address and pickup,
    tied duplicate addresses 23/24 and pickups 102/103, a NULL house number (25), a NULL prefix and
    suffix (22, 23) and a doubled space (26); trip 104's spherical nearest (26) is not its planar
    nearest (33). Zone 4 is multipart. Zone 121 (ordinal 120) is outside the pickup zone subset."""
    zones = [(120, 121, "Zone 121", _box(-73.93, 40.70, -73.91, 40.72)),
             (12, 13, "Zone 13", wkb.polygon([wkb.square(-74.02, 40.70, -74.00, 40.72),
                                              list(reversed(wkb.square(-74.012, 40.708, -74.008, 40.712)))])),
             (0, 1, "Zone 1", _box(-74.02, 40.73, -74.00, 40.75)),
             (3, 4, "Zone 4", wkb.multi(6, [_box(-73.99, 40.70, -73.97, 40.72),
                                           _box(-73.95, 40.70, -73.94, 40.71)])),
             (5, 6, "Zone 6", None)]
    addresses = [(21, 100, None, "GREENWICH", "ST", (-74.015, 40.705)),
                 (22, 25, "W", "BROADWAY", None, (-74.005, 40.715)),
                 (24, 9, "E", "RECTOR", "PL", (-74.003, 40.703)),
                 (23, 7, None, "RECTOR", None, (-74.003, 40.703)),
                 (25, None, None, "WATER", "ST", (-74.018, 40.718)),
                 (26, 3, None, "ST  MARKS", "PL", (-74.0004, 40.7185)),
                 (33, 12, None, "MURRAY", "ST", (-74.0015, 40.7195)),
                 (27, 1, None, "HOLE", "ST", (-74.010, 40.710)),
                 (28, 2, None, "EDGE", "ST", (-74.02, 40.71)),
                 (29, 3, None, "NULL", "ST", None),
                 (30, 4, None, "EMPTY", "ST", wkb.EMPTY_POINT),
                 (32, 60, None, "PARK", "AVE", (-73.98, 40.71)),
                 (31, 50, "N", "MAIN", "AVE", (-73.945, 40.705)),
                 (41, 1, None, "FRONT", "ST", (-73.92, 40.71))]
    trips = [(105, "2015-01-15 19:05:39", 1, 12.5, (-74.0031, 40.7032)),
             (101, "2015-01-10 20:33:38", 1, 16.5, (-74.0175, 40.7175)),
             (103, "2015-01-10 20:33:41", 2, 5.0, (-74.006, 40.714)),
             (102, "2015-01-10 20:33:38", 1, 5.5, (-74.006, 40.714)),
             (104, "2015-01-10 20:33:39", 3, 9.25, (-74.0015, 40.7185)),
             (106, "2015-01-10 20:33:40", 1, 7.0, (-74.011, 40.709)),
             (107, "2015-01-10 20:33:42", 1, 6.0, (-74.01, 40.72)),
             (108, "2015-01-10 20:33:43", 1, 8.0, None),
             (112, "2015-01-11 08:01:02", 4, 21.0, (-73.981, 40.711)),
             (111, "2015-01-11 08:01:01", 2, 11.75, (-73.946, 40.706)),
             (121, "2015-01-12 09:00:00", 1, 4.5, (-73.921, 40.711))]
    def point(xy):
        return None if xy is None else wkb.point(xy)
    return {
        "zones": [dict(zone_ordinal=o, location_id=i, zone=n, geometry=g) for o, i, n, g in zones],
        "addresses": [dict(address_id=i, add_number=a, stn_predir=p, street_name=s, stn_postyp=t,
                           geometry=point(xy)) for i, a, p, s, t, xy in addresses],
        "trips": [dict(trip_id=i, pickup_datetime=d, passenger_count=c, fare_amount=f, geometry=point(xy))
                  for i, d, c, f, xy in trips],
    }


def _geo(kinds) -> bytes:
    return json.dumps({"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": {
        "encoding": "WKB", "geometry_types": kinds, "crs": CRS, "edges": "planar"}}},
        sort_keys=True, separators=(",", ":")).encode()


def input_schema(name: str) -> pa.Schema:
    kinds = ["Polygon", "MultiPolygon"] if name == "zones" else ["Point"]
    return pa.schema([*(pa.field(n, t, nullable=null) for n, t, null in INPUTS[name]),
                      pa.field("geometry", pa.binary())], metadata={b"geo": _geo(kinds)})


def input_tables() -> dict[str, pa.Table]:
    return {name: pa.Table.from_pylist(rows, schema=input_schema(name)) for name, rows in tiny_rows().items()}


def schema(stage: str) -> pa.Schema:
    kinds = ["Polygon", "MultiPolygon"] if stage == "zone_counts" else ["Point"]
    fields = [pa.field(name, kind, nullable=(stage, name) in NULLABLE) for name, kind in FIELDS[stage]]
    fields.append(pa.field("geometry", pa.binary(), nullable=(stage, "geometry") in NULLABLE))
    return pa.schema(fields, metadata={b"geo": _geo(kinds)})


def sql_asset(name: str, zone: int, root: Path = FIXTURE) -> str:
    """The authored SQL with the declared zone selector substituted for its one `:zone` parameter."""
    sql = (root / name).read_text().strip().rstrip(";")
    if name not in ("complete.sql", "staged.sql") or zone not in dict(CASES).values() or sql.count(":zone") != 1:
        raise ValueError("undeclared taxi SQL asset, zone or parameter")
    return sql.replace(":zone", str(zone))


def stage_queries(zone: int) -> tuple[tuple[str, str], ...]:
    """The authored staged.sql SELECTs in dependency order, every stage but ``complete``."""
    return staged_sql.stage_queries(sql_asset("staged.sql", zone), STAGES[:-1], prefix="taxi_")


def sources() -> tuple[capture.Source, ...]:
    tables = input_tables()
    return tuple(capture.Source(name, tables[name], (*((n, _PG[t]) for n, t, _ in INPUTS[name]),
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


def haversine_km(a: bytes, b: bytes) -> float:
    """The spherical haversine distance between two lon/lat Points, radius RADIUS_KM."""
    (x1, y1), (x2, y2) = (_xy(a), _xy(b))
    p1, p2 = math.radians(y1), math.radians(y2)
    h = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(x2 - x1) / 2) ** 2)
    return 2 * RADIUS_KM * math.asin(math.sqrt(h))


def _xy(blob: bytes) -> tuple[float, float]:
    if blob is None or len(blob) != 21 or blob[:5] != b"\x01\x01\x00\x00\x00":
        raise ValueError("expected a little-endian XY Point")
    return struct.unpack("<dd", blob[5:])


def close(a: float, b: float) -> bool:
    """Both finite and within 1e-9 of max(|a|, |b|, 1); an infinite or NaN value is never close."""
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1.0)


def address_text(row: dict) -> str | None:
    """The donor's street string: number, prefix, name and suffix joined by single spaces, a NULL
    prefix or suffix read as empty, then each double space replaced once, left to right."""
    if row["add_number"] is None or row["street_name"] is None:
        return None
    return " ".join((str(row["add_number"]), row["stn_predir"] or "", row["street_name"],
                     row["stn_postyp"] or "")).replace("  ", " ")


def _pairs(table: pa.Table, *columns: str) -> Counter:
    return Counter(tuple(row[c] for c in columns) for row in table.to_pylist())


EXPECTED_ADDRESSES = frozenset({(21, 13), (22, 13), (23, 13), (24, 13), (25, 13), (26, 13), (33, 13),
                                (31, 4), (32, 4), (41, 121)})
EXPECTED_PICKUPS = frozenset({(101, 13), (102, 13), (103, 13), (104, 13), (105, 13), (111, 4), (112, 4)})


def check_memberships(name: str, tables: dict[str, pa.Table], rows: dict[str, list[dict]]) -> None:
    """Check the address_zones, pickup_zones and zone_counts answers against the expected
    (id, location_id) memberships of ``rows``, the source rows in the shape `tiny_rows` returns."""
    zones = {row["location_id"]: row for row in rows["zones"]}
    addresses = {row["address_id"]: row for row in rows["addresses"]}
    trips = {row["trip_id"]: row for row in rows["trips"]}
    expected_addresses, expected_pickups = EXPECTED_ADDRESSES, EXPECTED_PICKUPS
    if (_pairs(tables["address_zones"], "address_id", "location_id") != Counter(expected_addresses) or
            _pairs(tables["pickup_zones"], "trip_id", "location_id") != Counter(expected_pickups)):
        raise ValueError(f"{name}: hole, boundary, NULL, EMPTY, multipart or zone-subset membership differs")
    for stage, key, source in (("address_zones", "address_id", addresses), ("pickup_zones", "trip_id", trips)):
        if any(row["geometry"] != source[row[key]]["geometry"] for row in tables[stage].to_pylist()):
            raise ValueError(f"{name}: {stage} point differs from its source row")
    counts = {row["location_id"]: row for row in tables["zone_counts"].to_pylist()}
    if set(counts) != set(zones) or len(counts) != tables["zone_counts"].num_rows:
        raise ValueError(f"{name}: zone_counts must hold every zone once")
    for location, row in counts.items():
        source = zones[location]
        pickups = sum(z == location for _, z in expected_pickups)
        if (row["zone_ordinal"] != source["zone_ordinal"] or row["geometry"] != source["geometry"] or
                row["address_count"] != sum(z == location for _, z in expected_addresses) or
                row["pickup_count"] != (pickups if source["zone_ordinal"] < 120 else None)):
            raise ValueError(f"{name}: zone {location} counts or geometry differ")


def _check_case(name: str, zone: int, tables: dict[str, pa.Table]) -> None:
    rows = tiny_rows()
    check_memberships(name, tables, rows)
    addresses = {row["address_id"]: row for row in rows["addresses"]}
    trips = {row["trip_id"]: row for row in rows["trips"]}
    expected_addresses, expected_pickups = EXPECTED_ADDRESSES, EXPECTED_PICKUPS
    in_zone = lambda pairs: sorted(i for i, z in pairs if z == zone)
    candidates = tables["candidates"].to_pylist()
    expected_pairs = Counter((t, a) for t in in_zone(expected_pickups) for a in in_zone(expected_addresses))
    if _pairs(tables["candidates"], "trip_id", "address_id") != expected_pairs:
        raise ValueError(f"{name}: candidate pairs are not the zone's complete pickup/address product")
    for row in candidates:
        if (row["geometry"] != trips[row["trip_id"]]["geometry"] or not close(
                row["distance_km"], haversine_km(trips[row["trip_id"]]["geometry"],
                                                 addresses[row["address_id"]]["geometry"]))):
            raise ValueError(f"{name}: candidate {row['trip_id']}/{row['address_id']} differs from the "
                             f"spherical model or its pickup point")
    for stage, key, other in (("nearest_address", "trip_id", "address_id"),
                              ("nearest_pickup", "address_id", "trip_id")):
        wanted = {}
        for value in {row[key] for row in candidates}:
            group = [(r["distance_km"], r[other]) for r in candidates if r[key] == value]
            distances = sorted({distance for distance, _ in group})
            if any(close(a, b) for a, b in zip(distances, distances[1:])):
                raise ValueError(f"{name}: distinct candidate distances lie within the tolerance")
            distance, nearest = min(group)
            wanted[value] = (nearest, distance)
        source = addresses if key == "address_id" else trips
        observed = {row[key]: (row[other], row["distance_km"]) for row in tables[stage].to_pylist()}
        if observed != wanted or tables[stage].num_rows != len(wanted) or any(
                row["geometry"] != source[row[key]]["geometry"] for row in tables[stage].to_pylist()):
            raise ValueError(f"{name}: {stage} differs from the candidates' nearest under the tie rule")
    nearest = {row["trip_id"]: row for row in tables["nearest_address"].to_pylist()}
    final = []
    for trip_id, row in nearest.items():
        trip = trips[trip_id]
        final.append((trip_id, trip["pickup_datetime"], trip["passenger_count"], trip["fare_amount"],
                      address_text(addresses[row["address_id"]]), row["distance_km"], trip["geometry"]))
    for stage in ("final", "complete"):
        if Counter(tuple(row.values()) for row in tables[stage].to_pylist()) != Counter(final):
            raise ValueError(f"{name}: {stage} payload or address association differs")
    if name == "default":
        by_trip = {row["trip_id"]: row["address_id"] for row in tables["nearest_address"].to_pylist()}
        planar = min(in_zone(expected_addresses), key=lambda a: math.dist(
            _xy(trips[104]["geometry"]), _xy(addresses[a]["geometry"])))
        if (by_trip[105], by_trip[101], by_trip[104], planar) != (23, 25, 26, 33):
            raise ValueError("default: tie, NULL-number or spherical/planar discriminator lost")
        texts = {row["trip_id"]: row["pickup_address"] for row in tables["final"].to_pylist()}
        if (texts[101], texts[102], texts[104], texts[105]) != (None, "25 W BROADWAY ", "3 ST MARKS PL",
                                                                 "7 RECTOR "):
            raise ValueError("default: NULL or space handling of the address string differs")
        by_address = {row["address_id"]: row["trip_id"] for row in tables["nearest_pickup"].to_pylist()}
        if by_address[22] != 102:
            raise ValueError("default: duplicate pickup tie differs")
    if (name == "subset_excluded") != (not candidates):
        raise ValueError(f"{name}: declared empty candidate domain differs")


def check_assets(root: Path = FIXTURE) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_cases.check(root / "manifest.json", manifest_sets()[FIXTURE])
    expected = {"generator", "source", "parameters", "parameter_sha256", "comparison", "cases", "documentation"}
    if (set(oracle_manifest.fields_of(manifest)) != expected or
            manifest["generator"] != "tools/taxi_reverse_geocoding_file_fixture.py" or manifest["source"] != SOURCE or
            manifest["comparison"] != COMPARISON or
            manifest["parameters"] != PARAMETERS or manifest["parameter_sha256"] != hashlib.sha256(
                oracle_manifest.canonical(PARAMETERS)).hexdigest()):
        raise ValueError("taxi catalogue identity differs")
    tables = {}
    for case, (name, zone) in zip(manifest["cases"], CASES):
        if set(case) != {"name", "zone", "rows"} or (case["name"], case["zone"]) != (name, zone) or \
                set(case["rows"]) != set(STAGES):
            raise ValueError("taxi case catalogue differs")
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
