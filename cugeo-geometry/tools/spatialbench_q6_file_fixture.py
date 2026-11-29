#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or validate the checked-in local-file SpatialBench Q6 fixture.

The fixture uses ordinary Parquet with WKB geometry, matching the canonical
query's explicit ``ST_GeomFromWKB`` calls.  Its oracle is a small independent
implementation over decoded WKB, exact integers, intervals, and rationals; it
does not use the product SQL, planning, or native execution code.

`generate` also writes `manifest.json` (tools/oracle_manifest.py): this generator, the
SHA-256 of every file it writes and, as `derived_from`, the SHA-256 of the input tables
the expected rows are computed from, named as the fixture under
crates/execution/tests/fixtures/spatialbench-q6-local-files/; it records no
reference, since no reference runs. `check` requires the manifest to equal the one the files give.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import oracle_manifest


CANONICAL_SQL = """-- Q6: Zone statistics for trips intersecting a bounding box
SELECT
   z.z_zonekey, z.z_name,
   COUNT(t.t_tripkey) AS total_pickups, AVG(t.t_distance) AS avg_distance,
   AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration
FROM trip t, zone z
WHERE ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(z.z_boundary))
 AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY total_pickups DESC, z.z_zonekey ASC
"""
CANONICAL_SQL_BYTES = CANONICAL_SQL.encode("utf-8")

RENAMED_SQL = """-- Isomorphic Q6: renamed relations, fields, aliases, and predicate order
SELECT
   r.region_id, r.label,
   COUNT(j.journey_id) AS starts, AVG(j.length_exact) AS mean_length,
   AVG(j.ended_at - j.started_at) AS mean_elapsed
FROM journey j, region r
WHERE ST_Within(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromWKB(r.area_wkb))
  AND ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(r.area_wkb))
GROUP BY r.region_id, r.label
ORDER BY starts DESC, r.region_id ASC
"""

DECIMAL_TYPE = pa.decimal128(15, 5)
TIMESTAMP_TYPE = pa.timestamp("ms")
NUMERIC_MIN_SIGNIFICANT_DIGITS = 16
NUMERIC_MAX_DISPLAY_SCALE = 1000
LITERAL_POLYGON = [
    (-112.2110, 34.4197),
    (-111.3110, 34.4197),
    (-111.3110, 35.3197),
    (-112.2110, 35.3197),
    (-112.2110, 34.4197),
]


FIXTURE = "crates/execution/tests/fixtures/spatialbench-q6-local-files"
GENERATOR = "tools/spatialbench_q6_file_fixture.py"
INPUTS = ("trip.parquet", "zone.parquet", "journey.parquet", "region.parquet")
STORED = INPUTS + ("catalog.json", "q6.sql", "renamed-spatial-aggregate.sql", "q6-expected.json")


def _point_wkb(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _box_wkb(x_min: float, y_min: float, x_max: float, y_max: float) -> bytes:
    vertices = (
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
        (x_min, y_min),
    )
    return struct.pack("<BIII", 1, 3, 1, len(vertices)) + b"".join(
        struct.pack("<dd", px, py) for px, py in vertices
    )


def _square_wkb(x: float, y: float, half_width: float = 0.04) -> bytes:
    return _box_wkb(
        x - half_width,
        y - half_width,
        x + half_width,
        y + half_width,
    )


def _at(day: int, milliseconds: int = 0) -> datetime:
    return datetime(2026, 1, 1) + timedelta(days=day, milliseconds=milliseconds)


def _fixture_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    duplicate = _square_wkb(-112.10, 34.60)
    zones = [
        {"z_zonekey": 10, "z_name": "duplicate", "z_boundary": duplicate},
        {"z_zonekey": 10, "z_name": "duplicate", "z_boundary": duplicate},
        {
            "z_zonekey": 20,
            "z_name": "nullable-inputs",
            "z_boundary": _square_wkb(-111.90, 34.80),
        },
        {
            "z_zonekey": 30,
            "z_name": "repeating-third",
            "z_boundary": _square_wkb(-111.70, 35.00),
        },
        {
            # The region touches the literal polygon exactly at x=-111.311.
            "z_zonekey": 40,
            "z_name": "boundary-touch",
            "z_boundary": _box_wkb(-111.3110, 35.16, -111.2310, 35.24),
        },
        {
            "z_zonekey": None,
            "z_name": None,
            "z_boundary": _square_wkb(-112.00, 35.20),
        },
        {
            # Intersects the literal, but an inner filtered join emits no group.
            "z_zonekey": 70,
            "z_name": "empty-selected",
            "z_boundary": _box_wkb(-111.54, 34.56, -111.46, 34.64),
        },
        {
            "z_zonekey": 80,
            "z_name": "outside-literal",
            "z_boundary": _square_wkb(-110.00, 35.00),
        },
        {"z_zonekey": 90, "z_name": "null-boundary", "z_boundary": None},
    ]

    def trip(
        key: int | None,
        x: float,
        y: float,
        pickup: datetime | None,
        dropoff: datetime | None,
        distance: str | None,
    ) -> dict[str, object]:
        return {
            "t_tripkey": key,
            "t_pickuploc": _point_wkb(x, y),
            "t_pickuptime": pickup,
            "t_dropofftime": dropoff,
            "t_distance": None if distance is None else Decimal(distance),
        }

    trips = [
        # Duplicated by the two identical zone rows: COUNT(field)=2 and the
        # exact duration average is 500 microseconds.
        trip(1, -112.10, 34.60, _at(0), _at(0), "1.00000"),
        trip(None, -112.10, 34.60, _at(0), _at(0, 1), "2.00000"),
        # Null aggregate inputs are isolated. Valid durations average to a day.
        trip(2, -111.90, 34.80, _at(0), _at(3), "0.10000"),
        trip(3, -111.90, 34.80, _at(3), _at(2), "0.20000"),
        trip(4, -111.90, 34.80, None, _at(1), "0.70000"),
        trip(5, -111.90, 34.80, _at(1), None, "1.00000"),
        trip(6, -111.90, 34.80, _at(0), _at(1), None),
        # The exact Decimal average is 1/3; the null key is excluded by COUNT.
        trip(None, -111.70, 35.00, _at(0), _at(2), "0.10000"),
        trip(7, -111.70, 35.00, _at(0), _at(0), "0.20000"),
        trip(8, -111.70, 35.00, _at(0), _at(1), "0.70000"),
        trip(9, -111.271, 35.20, _at(0, 2), _at(0), "4.00000"),
        trip(10, -112.00, 35.20, _at(0), _at(1), "6.00000"),
        # Neither row may enter the result: one is outside the literal-selected
        # region set, and one is on a selected zone boundary (not Within).
        trip(11, -110.00, 35.00, _at(0), _at(1), "9.00000"),
        trip(12, -111.46, 34.60, _at(0), _at(1), "8.00000"),
    ]
    return trips, zones


def _tables() -> tuple[pa.Table, pa.Table]:
    trips, zones = _fixture_rows()
    trip_schema = pa.schema(
        [
            pa.field("t_tripkey", pa.int64()),
            pa.field("t_pickuploc", pa.binary(), nullable=False),
            pa.field("t_pickuptime", TIMESTAMP_TYPE),
            pa.field("t_dropofftime", TIMESTAMP_TYPE),
            pa.field("t_distance", DECIMAL_TYPE),
        ]
    )
    zone_schema = pa.schema(
        [
            pa.field("z_zonekey", pa.int64()),
            pa.field("z_name", pa.string()),
            pa.field("z_boundary", pa.binary()),
        ]
    )
    return (
        pa.Table.from_pylist(trips, schema=trip_schema),
        pa.Table.from_pylist(zones, schema=zone_schema),
    )


def _renamed_tables(trip: pa.Table, zone: pa.Table) -> tuple[pa.Table, pa.Table]:
    return (
        trip.rename_columns(
            ["journey_id", "origin_wkb", "started_at", "ended_at", "length_exact"]
        ),
        zone.rename_columns(["region_id", "label", "area_wkb"]),
    )


def _wkb_header(data: bytes, expected_type: int) -> tuple[str, int]:
    _require(len(data) >= 5, "truncated WKB header")
    _require(data[0] in (0, 1), "invalid WKB byte order")
    endian = "<" if data[0] == 1 else ">"
    geometry_type = struct.unpack_from(f"{endian}I", data, 1)[0]
    _require(
        geometry_type == expected_type, f"unexpected WKB geometry type {geometry_type}"
    )
    return endian, 5


def _decode_point(data: bytes) -> tuple[float, float]:
    endian, offset = _wkb_header(data, 1)
    _require(len(data) == offset + 16, "point WKB has an unexpected length")
    point = struct.unpack_from(f"{endian}dd", data, offset)
    _require(
        all(math.isfinite(value) for value in point),
        "point contains non-finite ordinate",
    )
    return point


def _decode_polygon(data: bytes) -> list[tuple[float, float]]:
    endian, offset = _wkb_header(data, 3)
    _require(len(data) >= offset + 8, "truncated polygon WKB")
    ring_count, vertex_count = struct.unpack_from(f"{endian}II", data, offset)
    _require(
        ring_count == 1 and vertex_count >= 4, "fixture polygon shape is unsupported"
    )
    offset += 8
    _require(
        len(data) == offset + vertex_count * 16, "polygon WKB has unexpected length"
    )
    vertices = [
        struct.unpack_from(f"{endian}dd", data, offset + index * 16)
        for index in range(vertex_count)
    ]
    _require(vertices[0] == vertices[-1], "polygon ring is not closed")
    _require(
        all(math.isfinite(value) for vertex in vertices for value in vertex),
        "polygon contains non-finite ordinate",
    )
    return vertices


def _orientation(
    first: tuple[float, float], second: tuple[float, float], third: tuple[float, float]
) -> float:
    return (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (
        third[0] - first[0]
    )


def _point_on_segment(
    point: tuple[float, float], left: tuple[float, float], right: tuple[float, float]
) -> bool:
    return _orientation(left, right, point) == 0.0 and (
        min(left[0], right[0]) <= point[0] <= max(left[0], right[0])
        and min(left[1], right[1]) <= point[1] <= max(left[1], right[1])
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    if ((ab_c > 0) != (ab_d > 0)) and ((cd_a > 0) != (cd_b > 0)):
        return True
    return any(
        (
            value == 0.0 and _point_on_segment(point, left, right)
            for value, point, left, right in (
                (ab_c, c, a, b),
                (ab_d, d, a, b),
                (cd_a, a, c, d),
                (cd_b, b, c, d),
            )
        )
    )


def _point_in_polygon(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
    include_boundary: bool,
) -> bool:
    if any(
        _point_on_segment(point, left, right)
        for left, right in zip(polygon, polygon[1:])
    ):
        return include_boundary
    inside = False
    for left, right in zip(polygon, polygon[1:]):
        if (left[1] > point[1]) != (right[1] > point[1]):
            crossing_x = right[0] + (point[1] - right[1]) * (left[0] - right[0]) / (
                left[1] - right[1]
            )
            if point[0] < crossing_x:
                inside = not inside
    return inside


def _polygons_intersect(
    left: list[tuple[float, float]], right: list[tuple[float, float]]
) -> bool:
    if any(
        _segments_intersect(a, b, c, d)
        for a, b in zip(left, left[1:])
        for c, d in zip(right, right[1:])
    ):
        return True
    return _point_in_polygon(left[0], right, True) or _point_in_polygon(
        right[0], left, True
    )


def _timedelta_microseconds(value: timedelta) -> int:
    return (value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds


def _fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _numeric_leading_group(coefficient: int, scale: int) -> tuple[int, int]:
    if coefficient == 0:
        return 0, 0
    digits = str(abs(coefficient))
    decimal_weight = len(digits) - scale - 1
    weight = decimal_weight // 4
    leading_digits = decimal_weight - weight * 4 + 1
    padded = digits + "0" * max(0, leading_digits - len(digits))
    return weight, int(padded[:leading_digits])


def _postgres_numeric_average(
    coefficient_sum: int, count: int, input_scale: int
) -> dict[str, object] | None:
    if count == 0:
        return None
    numerator_weight, numerator_first = _numeric_leading_group(
        coefficient_sum, input_scale
    )
    denominator_weight, denominator_first = _numeric_leading_group(count, 0)
    quotient_weight = numerator_weight - denominator_weight
    if numerator_first <= denominator_first:
        quotient_weight -= 1
    result_scale = min(
        NUMERIC_MAX_DISPLAY_SCALE,
        max(input_scale, 0, NUMERIC_MIN_SIGNIFICANT_DIGITS - quotient_weight * 4),
    )
    magnitude = abs(coefficient_sum) * 10 ** (result_scale - input_scale)
    coefficient, remainder = divmod(magnitude, count)
    if remainder * 2 >= count:
        coefficient += 1
    digits = str(coefficient).rjust(result_scale + 1, "0")
    integer_digits = len(digits) - result_scale
    text = digits[:integer_digits]
    if result_scale:
        text += "." + digits[integer_digits:]
    if coefficient_sum < 0 and coefficient != 0:
        text = "-" + text
    return {"text": text, "scale": result_scale}


def _oracle_rows(trip: pa.Table, zone: pa.Table) -> list[dict[str, object]]:
    trips = trip.to_pylist()
    zones = zone.to_pylist()
    points = [_decode_point(row["t_pickuploc"]) for row in trips]
    groups: dict[tuple[int | None, str | None], dict[str, object]] = defaultdict(
        lambda: {
            "duration_sum": 0,
            "duration_count": 0,
            "distance_sum": Fraction(0),
            "distance_count": 0,
            "total_pickups": 0,
        }
    )
    for zone_row in zones:
        raw_boundary = zone_row["z_boundary"]
        if raw_boundary is None:
            continue
        polygon = _decode_polygon(raw_boundary)
        if not _polygons_intersect(LITERAL_POLYGON, polygon):
            continue
        matched = False
        for trip_row, point in zip(trips, points):
            if not _point_in_polygon(point, polygon, False):
                continue
            matched = True
            group = groups[(zone_row["z_zonekey"], zone_row["z_name"])]
            if trip_row["t_tripkey"] is not None:
                group["total_pickups"] += 1
            pickup, dropoff = trip_row["t_pickuptime"], trip_row["t_dropofftime"]
            if pickup is not None and dropoff is not None:
                group["duration_sum"] += _timedelta_microseconds(dropoff - pickup)
                group["duration_count"] += 1
            distance = trip_row["t_distance"]
            if distance is not None:
                group["distance_sum"] += Fraction(distance)
                group["distance_count"] += 1
        _require(
            matched or (zone_row["z_zonekey"], zone_row["z_name"]) not in groups,
            "empty inner-join group leaked",
        )

    rows: list[dict[str, object]] = []
    for (key, name), values in groups.items():
        duration_count = values["duration_count"]
        distance_count = values["distance_count"]
        duration = (
            None
            if duration_count == 0
            else Fraction(values["duration_sum"], duration_count)
        )
        distance = (
            None if distance_count == 0 else values["distance_sum"] / distance_count
        )
        _require(
            duration is None or duration.denominator == 1,
            "duration AVG is not integral microseconds",
        )
        rows.append(
            {
                "z_zonekey": key,
                "z_name": name,
                "total_pickups": values["total_pickups"],
                "avg_distance": _postgres_numeric_average(
                    int(values["distance_sum"] * 10**DECIMAL_TYPE.scale),
                    distance_count,
                    DECIMAL_TYPE.scale,
                ),
                "avg_distance_rational": distance,
                "avg_duration": None if duration is None else duration.numerator,
            }
        )
    rows.sort(
        key=lambda row: (
            -row["total_pickups"],
            row["z_zonekey"] is None,
            0 if row["z_zonekey"] is None else row["z_zonekey"],
        )
    )
    return rows


def _expected(trip: pa.Table, zone: pa.Table) -> dict[str, object]:
    rows = _oracle_rows(trip, zone)
    return {
        "schema": 1,
        "result_schema": [
            {
                "name": "z_zonekey",
                "sql_type": "bigint",
                "nullable": True,
                "exact_encoding": "json-integer",
            },
            {
                "name": "z_name",
                "sql_type": "text",
                "nullable": True,
                "exact_encoding": "utf8",
            },
            {
                "name": "total_pickups",
                "sql_type": "bigint",
                "nullable": False,
                "exact_encoding": "json-integer",
            },
            {
                "name": "avg_distance",
                "sql_type": "numeric",
                "nullable": True,
                "exact_encoding": "postgresql-numeric-display-text-and-scale",
            },
            {
                "name": "avg_duration",
                "sql_type": "interval",
                "nullable": True,
                "exact_encoding": "signed-total-microseconds",
            },
        ],
        "rows": [
            {
                "z_zonekey": row["z_zonekey"],
                "z_name": row["z_name"],
                "total_pickups": row["total_pickups"],
                "avg_distance": row["avg_distance"],
                "avg_duration": None
                if row["avg_duration"] is None
                else {"total_microseconds": row["avg_duration"]},
            }
            for row in rows
        ],
        "spatialbench_comparison": {
            "columns": [
                "z_zonekey",
                "z_name",
                "total_pickups",
                "avg_distance",
                "avg_duration_seconds",
            ],
            "normalization": {
                "avg_distance": "exact reduced fraction of decimal128(15,5) values encoded as numerator/denominator",
                "avg_duration_seconds": "exact reduced fraction of seconds encoded as numerator/denominator",
                "null": "JSON null",
            },
            "rows": [
                [
                    row["z_zonekey"],
                    row["z_name"],
                    row["total_pickups"],
                    _fraction_text(row["avg_distance_rational"]),
                    _fraction_text(
                        None
                        if row["avg_duration"] is None
                        else Fraction(row["avg_duration"], 1_000_000)
                    ),
                ]
                for row in rows
            ],
        },
    }


def _catalog() -> dict[str, object]:
    return {
        "schema": 1,
        "kind": "spatialbench-q6-local-files",
        "sql": CANONICAL_SQL,
        "tables": {
            "trip": {
                "path": "trip.parquet",
                "format": "parquet",
                "geometry_encoding": {"t_pickuploc": "WKB"},
                "projected_columns": [
                    "t_tripkey",
                    "t_pickuploc",
                    "t_pickuptime",
                    "t_dropofftime",
                    "t_distance",
                ],
            },
            "zone": {
                "path": "zone.parquet",
                "format": "parquet",
                "geometry_encoding": {"z_boundary": "WKB"},
                "projected_columns": ["z_zonekey", "z_name", "z_boundary"],
            },
            "journey": {
                "path": "journey.parquet",
                "format": "parquet",
                "geometry_encoding": {"origin_wkb": "WKB"},
                "projected_columns": [
                    "journey_id",
                    "origin_wkb",
                    "started_at",
                    "ended_at",
                    "length_exact",
                ],
            },
            "region": {
                "path": "region.parquet",
                "format": "parquet",
                "geometry_encoding": {"area_wkb": "WKB"},
                "projected_columns": ["region_id", "label", "area_wkb"],
            },
        },
        "expected": {
            "path": "q6-expected.json",
            "row_count": 5,
            "order_by": ["total_pickups DESC", "z_zonekey ASC NULLS LAST"],
            "comparison": "exact PostgreSQL result plus rational normalization",
        },
    }


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    trip, zone = _tables()
    journey, region = _renamed_tables(trip, zone)
    for name, table in (
        ("trip", trip),
        ("zone", zone),
        ("journey", journey),
        ("region", region),
    ):
        pq.write_table(
            table, root / f"{name}.parquet", compression="NONE", version="2.6"
        )
    (root / "catalog.json").write_text(json.dumps(_catalog(), indent=2) + "\n")
    (root / "q6.sql").write_bytes(CANONICAL_SQL_BYTES)
    (root / "renamed-spatial-aggregate.sql").write_text(RENAMED_SQL)
    (root / "q6-expected.json").write_text(
        json.dumps(_expected(trip, zone), indent=2, ensure_ascii=False) + "\n"
    )
    (root / "manifest.json").write_bytes(_manifest(root))


def _manifest(root: Path) -> bytes:
    derived_from = {f"{FIXTURE}/{name}": oracle_manifest.digest((root / name).read_bytes()) for name in INPUTS}
    return oracle_manifest.seal(root, {"generator": GENERATOR, "derived_from": derived_from}, sorted(STORED))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(root: Path) -> None:
    catalog = json.loads((root / "catalog.json").read_text())
    _require(catalog == _catalog(), "catalog differs from the Q6 local-file contract")
    _require(
        (root / "q6.sql").read_bytes() == CANONICAL_SQL_BYTES,
        "canonical Q6 SQL bytes changed",
    )
    _require(
        (root / "renamed-spatial-aggregate.sql").read_text() == RENAMED_SQL,
        "renamed Q6 SQL changed",
    )

    expected_trip, expected_zone = _tables()
    expected_journey, expected_region = _renamed_tables(expected_trip, expected_zone)
    tables = {
        "trip": expected_trip,
        "zone": expected_zone,
        "journey": expected_journey,
        "region": expected_region,
    }
    for name, expected in tables.items():
        parquet_file = pq.ParquetFile(root / catalog["tables"][name]["path"])
        _require(
            parquet_file.schema_arrow.equals(expected.schema, check_metadata=True),
            f"{name} schema differs",
        )
        metadata = parquet_file.schema_arrow.metadata
        _require(
            metadata is None or b"geo" not in metadata,
            f"{name} must remain ordinary Parquet",
        )
        actual = parquet_file.read(columns=catalog["tables"][name]["projected_columns"])
        _require(actual.equals(expected, check_metadata=True), f"{name} values differ")

    _require(
        expected_trip.num_rows == 14 and expected_zone.num_rows == 9,
        "source row counts differ",
    )
    _require(
        expected_trip.schema.field("t_distance").type == DECIMAL_TYPE,
        "distance is not decimal128(15,5)",
    )
    _require(
        expected_trip.schema.field("t_pickuptime").type == TIMESTAMP_TYPE,
        "pickup is not timestamp[ms]",
    )
    _require(
        expected_trip.schema.field("t_dropofftime").type == TIMESTAMP_TYPE,
        "dropoff is not timestamp[ms]",
    )
    _require(
        expected_zone["z_boundary"].null_count == 1, "expected one null zone boundary"
    )

    answer = json.loads((root / catalog["expected"]["path"]).read_text())
    _require(
        answer == _expected(expected_trip, expected_zone),
        "Q6 exact typed answer differs",
    )
    rows = answer["rows"]
    _require(
        [row["z_zonekey"] for row in rows] == [20, 10, 30, 40, None],
        "count order, key tie break, or null order changed",
    )
    by_key = {row["z_zonekey"]: row for row in rows}
    _require(
        by_key[10]["total_pickups"] == 2
        and by_key[10]["avg_duration"] == {"total_microseconds": 500},
        "duplicate bag or half-millisecond average changed",
    )
    _require(
        by_key[30]["avg_distance"] == {"text": "0.33333333333333333333", "scale": 20}
        and by_key[30]["total_pickups"] == 2,
        "Numeric average or COUNT(nullable field) changed",
    )
    _require(
        by_key[20]["avg_duration"] == {"total_microseconds": 86_400_000_000},
        "nullable duration inputs changed",
    )
    _require(
        by_key[40]["avg_duration"] == {"total_microseconds": -2_000},
        "boundary-touch prefilter or negative duration changed",
    )
    _require(
        all(row["z_zonekey"] not in (70, 80, 90) for row in rows),
        "empty, outside, or null-boundary zone leaked",
    )
    _require((root / "manifest.json").read_bytes() == _manifest(root), "manifest differs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.root)
    validate(args.root)
    print(f"SpatialBench Q6 local-file fixture is valid: {args.root}")


if __name__ == "__main__":
    main()
