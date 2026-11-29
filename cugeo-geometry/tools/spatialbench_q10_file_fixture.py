#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or validate the checked-in local-file SpatialBench Q10 fixture.

The input files are ordinary Parquet, deliberately without GeoParquet metadata.
Geometry is carried as WKB because the canonical SQL explicitly calls
``ST_GeomFromWKB``.  The oracle evaluates the small fixture with exact integer,
interval, and rational arithmetic, then applies PostgreSQL's Numeric AVG scale
selection and rounding; it does not use a dataframe or SQL engine.

`generate` also writes `manifest.json` (tools/oracle_manifest.py): this generator, the
SHA-256 of every file it writes and, as `derived_from`, the SHA-256 of the input tables
the expected rows are computed from, named as the fixture under
crates/execution/tests/fixtures/spatialbench-q10-local-files/; it records no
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


CANONICAL_SQL = """-- Q10: Zone statistics for trips starting within each zone
SELECT
   z.z_zonekey, z.z_name AS pickup_zone, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_distance) AS avg_distance, COUNT(t.t_tripkey) AS num_trips
FROM zone z LEFT JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY avg_duration DESC NULLS LAST, z.z_zonekey ASC
LIMIT 100 -- Return only the top 100 zones by average trip duration (bounded result set)
"""
CANONICAL_SQL_BYTES = CANONICAL_SQL.encode("utf-8")
RENAMED_SQL = """-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Same semantics through unrelated relation/field/output names and reordered
-- aggregate/projection lineage.
SELECT
   a.district_label AS label_out,
   COUNT(r.ride_id) AS trip_total,
   a.district_id AS key_out,
   AVG(r.meters) AS exact_mean,
   AVG(r.finish_ms - r.begin_ms) AS elapsed_mean
FROM areas a LEFT JOIN rides r
  ON ST_Within(ST_GeomFromWKB(r.origin_blob), ST_GeomFromWKB(a.footprint_blob))
GROUP BY a.district_id, a.district_label
ORDER BY elapsed_mean DESC NULLS LAST, a.district_id ASC
LIMIT 100
"""

DECIMAL_TYPE = pa.decimal128(15, 5)
TIMESTAMP_TYPE = pa.timestamp("ms")
LIMIT = 100
NUMERIC_MIN_SIGNIFICANT_DIGITS = 16
NUMERIC_MAX_DISPLAY_SCALE = 1000


FIXTURE = "crates/execution/tests/fixtures/spatialbench-q10-local-files"
GENERATOR = "tools/spatialbench_q10_file_fixture.py"
INPUTS = ("trip.parquet", "zone.parquet", "rides-renamed.parquet", "areas-renamed.parquet")
STORED = INPUTS + ("catalog.json", "q10.sql", "renamed-spatial-aggregate.sql", "q10-expected.json")


def _point_wkb(x: float, y: float = 0.0) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _square_wkb(center_x: float, half_width: float = 0.5) -> bytes:
    vertices = (
        (center_x - half_width, -half_width),
        (center_x + half_width, -half_width),
        (center_x + half_width, half_width),
        (center_x - half_width, half_width),
        (center_x - half_width, -half_width),
    )
    return struct.pack("<BIII", 1, 3, 1, len(vertices)) + b"".join(
        struct.pack("<dd", x, y) for x, y in vertices
    )


def _at(day: int, milliseconds: int = 0) -> datetime:
    return datetime(2026, 1, 1) + timedelta(days=day, milliseconds=milliseconds)


def _fixture_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    zones = [
        {"z_zonekey": 5, "z_name": "multi-day", "z_boundary": _square_wkb(0.0)},
        {
            "z_zonekey": 10,
            "z_name": "duplicate-half-ms",
            "z_boundary": _square_wkb(10.0),
        },
        {
            # This duplicate source row creates a second spatial match for
            # every contained trip. GROUP BY must collapse the two zone rows
            # while retaining the SQL join bag in COUNT and AVG inputs.
            "z_zonekey": 10,
            "z_name": "duplicate-half-ms",
            "z_boundary": _square_wkb(10.0),
        },
        {"z_zonekey": 20, "z_name": "nullable-fields", "z_boundary": _square_wkb(20.0)},
        {"z_zonekey": 30, "z_name": "repeating-third", "z_boundary": _square_wkb(30.0)},
        {"z_zonekey": 40, "z_name": "negative", "z_boundary": _square_wkb(40.0)},
        {"z_zonekey": 50, "z_name": "empty-zone", "z_boundary": _square_wkb(50.0)},
        {"z_zonekey": None, "z_name": None, "z_boundary": _square_wkb(60.0)},
    ]

    def trip(
        key: int | None,
        x: float,
        pickup: datetime | None,
        dropoff: datetime | None,
        distance: str | None,
    ) -> dict[str, object]:
        return {
            "t_tripkey": key,
            "t_pickuploc": _point_wkb(x),
            "t_pickuptime": pickup,
            "t_dropofftime": dropoff,
            "t_distance": None if distance is None else Decimal(distance),
        }

    trips = [
        # A directly visible multi-day interval.
        trip(1, 0.0, _at(0), _at(3), "5.55555"),
        # Duplicated by the two identical zone rows. Their exact average is
        # 500 microseconds, below the timestamp[ms] source resolution.
        trip(2, 10.0, _at(0), _at(0), "1.00000"),
        trip(3, 10.0, _at(0), _at(0, 1), "2.00000"),
        # Each nullable field is isolated on its own row. The valid durations
        # average to one day; COUNT(field) still sees all five non-null keys.
        trip(4, 20.0, _at(0), _at(3), "0.10000"),
        trip(5, 20.0, _at(3), _at(2), "0.20000"),
        trip(6, 20.0, None, _at(1), "0.70000"),
        trip(7, 20.0, _at(1), None, "1.00000"),
        trip(8, 20.0, _at(0), _at(1), None),
        # The null key contributes to both averages but not COUNT(t_tripkey).
        # The three exact decimal inputs average to the repeating value 1/3.
        trip(None, 30.0, _at(0), _at(2), "0.10000"),
        trip(9, 30.0, _at(0), _at(0), "0.20000"),
        trip(10, 30.0, _at(0), _at(1), "0.70000"),
        trip(11, 40.0, _at(0, 2), _at(0), "4.00000"),
        # A nullable group key/name tied at one day. ASC puts its null key
        # after the non-null tie peers.
        trip(12, 60.0, _at(0), _at(1), "6.00000"),
        # Unmatched inputs: one far outside all zones and one exactly on the
        # empty zone boundary, which strict ST_Within excludes.
        trip(13, 100.0, _at(0), _at(1), "9.00000"),
        trip(14, 50.5, _at(0), _at(1), "8.00000"),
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
            pa.field("z_boundary", pa.binary(), nullable=False),
        ]
    )
    return (
        pa.Table.from_pylist(trips, schema=trip_schema),
        pa.Table.from_pylist(zones, schema=zone_schema),
    )


def _renamed_tables(trip: pa.Table, zone: pa.Table) -> tuple[pa.Table, pa.Table]:
    return (
        trip.rename_columns(["ride_id", "origin_blob", "begin_ms", "finish_ms", "meters"]),
        zone.rename_columns(["district_id", "district_label", "footprint_blob"]),
    )


def _wkb_header(data: bytes, expected_type: int) -> tuple[str, int]:
    _require(len(data) >= 5, "truncated WKB header")
    _require(data[0] in (0, 1), "invalid WKB byte order")
    endian = "<" if data[0] == 1 else ">"
    geometry_type = struct.unpack_from(f"{endian}I", data, 1)[0]
    _require(geometry_type == expected_type, f"unexpected WKB geometry type {geometry_type}")
    return endian, 5


def _decode_point(data: bytes) -> tuple[float, float]:
    endian, offset = _wkb_header(data, 1)
    _require(len(data) == offset + 16, "point WKB has an unexpected length")
    point = struct.unpack_from(f"{endian}dd", data, offset)
    _require(all(math.isfinite(value) for value in point), "point contains a non-finite ordinate")
    return point


def _decode_polygon(data: bytes) -> list[tuple[float, float]]:
    endian, offset = _wkb_header(data, 3)
    _require(len(data) >= offset + 8, "truncated polygon WKB")
    ring_count, vertex_count = struct.unpack_from(f"{endian}II", data, offset)
    _require(ring_count == 1, "fixture polygons must have exactly one ring")
    _require(vertex_count >= 4, "fixture polygon ring is too short")
    offset += 8
    _require(len(data) == offset + vertex_count * 16, "polygon WKB has an unexpected length")
    vertices = [
        struct.unpack_from(f"{endian}dd", data, offset + index * 16)
        for index in range(vertex_count)
    ]
    _require(
        all(math.isfinite(value) for vertex in vertices for value in vertex),
        "polygon contains a non-finite ordinate",
    )
    _require(vertices[0] == vertices[-1], "polygon ring is not closed")
    return vertices


def _point_on_segment(
    point: tuple[float, float], left: tuple[float, float], right: tuple[float, float]
) -> bool:
    cross = (point[0] - left[0]) * (right[1] - left[1]) - (
        point[1] - left[1]
    ) * (right[0] - left[0])
    if cross != 0.0:
        return False
    return (
        min(left[0], right[0]) <= point[0] <= max(left[0], right[0])
        and min(left[1], right[1]) <= point[1] <= max(left[1], right[1])
    )


def _strictly_within(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    for left, right in zip(polygon, polygon[1:]):
        if _point_on_segment(point, left, right):
            return False
    inside = False
    for left, right in zip(polygon, polygon[1:]):
        if (left[1] > point[1]) != (right[1] > point[1]):
            crossing_x = right[0] + (point[1] - right[1]) * (left[0] - right[0]) / (
                left[1] - right[1]
            )
            if point[0] < crossing_x:
                inside = not inside
    return inside


def _timedelta_microseconds(value: timedelta) -> int:
    return (value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds


def _fraction_text(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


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
    """PostgreSQL numeric_div/select_div_scale for a fixed-scale AVG input."""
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
        max(
            input_scale,
            0,
            NUMERIC_MIN_SIGNIFICANT_DIGITS - quotient_weight * 4,
        ),
    )

    magnitude = abs(coefficient_sum) * 10 ** (result_scale - input_scale)
    coefficient, remainder = divmod(magnitude, count)
    # PostgreSQL round_var rounds an exact half away from zero.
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
    polygons = [_decode_polygon(row["z_boundary"]) for row in zones]

    groups: dict[tuple[int | None, str | None], dict[str, object]] = defaultdict(
        lambda: {
            "duration_sum": 0,
            "duration_count": 0,
            "distance_sum": Fraction(0),
            "distance_count": 0,
            "num_trips": 0,
        }
    )
    for zone_row, polygon in zip(zones, polygons):
        group = groups[(zone_row["z_zonekey"], zone_row["z_name"])]
        for trip_row, point in zip(trips, points):
            if not _strictly_within(point, polygon):
                continue
            if trip_row["t_tripkey"] is not None:
                group["num_trips"] += 1
            pickup = trip_row["t_pickuptime"]
            dropoff = trip_row["t_dropofftime"]
            if pickup is not None and dropoff is not None:
                group["duration_sum"] += _timedelta_microseconds(dropoff - pickup)
                group["duration_count"] += 1
            distance = trip_row["t_distance"]
            if distance is not None:
                group["distance_sum"] += Fraction(distance)
                group["distance_count"] += 1

    exact_rows: list[dict[str, object]] = []
    for (key, name), values in groups.items():
        duration_count = values["duration_count"]
        distance_count = values["distance_count"]
        duration = (
            None
            if duration_count == 0
            else Fraction(values["duration_sum"], duration_count)
        )
        distance = (
            None
            if distance_count == 0
            else values["distance_sum"] / distance_count
        )
        _require(
            duration is None or duration.denominator == 1,
            "fixture duration AVG is not an exact integer number of microseconds",
        )
        exact_rows.append(
            {
                "z_zonekey": key,
                "pickup_zone": name,
                "avg_duration": None if duration is None else duration.numerator,
                "avg_distance": _postgres_numeric_average(
                    int(values["distance_sum"] * 10**DECIMAL_TYPE.scale),
                    distance_count,
                    DECIMAL_TYPE.scale,
                ),
                "avg_distance_rational": distance,
                "num_trips": values["num_trips"],
            }
        )

    exact_rows.sort(
        key=lambda row: (
            row["avg_duration"] is None,
            0 if row["avg_duration"] is None else -row["avg_duration"],
            row["z_zonekey"] is None,
            0 if row["z_zonekey"] is None else row["z_zonekey"],
        )
    )
    return exact_rows[:LIMIT]


def _expected(trip: pa.Table, zone: pa.Table) -> dict[str, object]:
    rows = _oracle_rows(trip, zone)
    typed_rows = [
        {
            "z_zonekey": row["z_zonekey"],
            "pickup_zone": row["pickup_zone"],
            "avg_duration": (
                None
                if row["avg_duration"] is None
                else {"total_microseconds": row["avg_duration"]}
            ),
            "avg_distance": row["avg_distance"],
            "num_trips": row["num_trips"],
        }
        for row in rows
    ]
    comparison_rows = [
        [
            row["z_zonekey"],
            row["pickup_zone"],
            _fraction_text(
                None
                if row["avg_duration"] is None
                else Fraction(row["avg_duration"], 1_000_000)
            ),
            _fraction_text(row["avg_distance_rational"]),
            row["num_trips"],
        ]
        for row in rows
    ]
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
                "name": "pickup_zone",
                "sql_type": "text",
                "nullable": True,
                "exact_encoding": "utf8",
            },
            {
                "name": "avg_duration",
                "sql_type": "interval",
                "nullable": True,
                "exact_encoding": "signed-total-microseconds",
            },
            {
                "name": "avg_distance",
                "sql_type": "numeric",
                "nullable": True,
                "exact_encoding": "postgresql-numeric-display-text-and-scale",
            },
            {
                "name": "num_trips",
                "sql_type": "bigint",
                "nullable": False,
                "exact_encoding": "json-integer",
            },
        ],
        "rows": typed_rows,
        "spatialbench_comparison": {
            "columns": [
                "z_zonekey",
                "pickup_zone",
                "avg_duration_seconds",
                "avg_distance",
                "num_trips",
            ],
            "normalization": {
                "avg_duration_seconds": (
                    "exact reduced fraction of seconds encoded as numerator/denominator"
                ),
                "avg_distance": (
                    "exact reduced fraction of decimal128(15,5) values encoded "
                    "as numerator/denominator"
                ),
                "null": "JSON null",
            },
            "rows": comparison_rows,
        },
    }


def _catalog() -> dict[str, object]:
    return {
        "schema": 1,
        "kind": "spatialbench-q10-local-files",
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
        },
        "expected": {
            "path": "q10-expected.json",
            "row_count": 7,
            "order_by": [
                "avg_duration DESC NULLS LAST",
                "z_zonekey ASC NULLS LAST",
            ],
            "comparison": (
                "exact PostgreSQL result plus spatialbench_comparison "
                "rational normalization"
            ),
        },
    }


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    trip, zone = _tables()
    pq.write_table(trip, root / "trip.parquet", compression="NONE", version="2.6")
    pq.write_table(zone, root / "zone.parquet", compression="NONE", version="2.6")
    rides, areas = _renamed_tables(trip, zone)
    pq.write_table(rides, root / "rides-renamed.parquet", compression="NONE", version="2.6")
    pq.write_table(areas, root / "areas-renamed.parquet", compression="NONE", version="2.6")
    (root / "renamed-spatial-aggregate.sql").write_text(RENAMED_SQL)
    (root / "catalog.json").write_text(json.dumps(_catalog(), indent=2) + "\n")
    (root / "q10.sql").write_bytes(CANONICAL_SQL_BYTES)
    (root / "q10-expected.json").write_text(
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
    _require(catalog == _catalog(), "catalog differs from the Q10 local-file contract")
    _require(
        (root / "q10.sql").read_bytes() == CANONICAL_SQL_BYTES,
        "canonical Q10 SQL bytes changed",
    )

    trip_file = pq.ParquetFile(root / catalog["tables"]["trip"]["path"])
    zone_file = pq.ParquetFile(root / catalog["tables"]["zone"]["path"])
    expected_trip, expected_zone = _tables()
    _require(
        trip_file.schema_arrow.equals(expected_trip.schema, check_metadata=True),
        "trip Parquet schema differs",
    )
    _require(
        zone_file.schema_arrow.equals(expected_zone.schema, check_metadata=True),
        "zone Parquet schema differs",
    )
    for parquet_file in (trip_file, zone_file):
        metadata = parquet_file.schema_arrow.metadata
        _require(metadata is None or b"geo" not in metadata, "fixture must remain ordinary Parquet")

    trip_columns = catalog["tables"]["trip"]["projected_columns"]
    zone_columns = catalog["tables"]["zone"]["projected_columns"]
    trip = trip_file.read(columns=trip_columns)
    zone = zone_file.read(columns=zone_columns)
    _require(trip.equals(expected_trip, check_metadata=True), "trip values differ")
    _require(zone.equals(expected_zone, check_metadata=True), "zone values differ")
    expected_rides, expected_areas = _renamed_tables(expected_trip, expected_zone)
    for name, expected in (("rides-renamed.parquet", expected_rides), ("areas-renamed.parquet", expected_areas)):
        _require(pq.read_table(root / name).equals(expected, check_metadata=True), f"{name} differs")
    _require((root / "renamed-spatial-aggregate.sql").read_text() == RENAMED_SQL, "renamed Q10 SQL differs")
    _require(trip.num_rows == 15, "trip row count differs")
    _require(zone.num_rows == 8, "zone source row count differs")
    _require(
        trip.schema.field("t_distance").type == DECIMAL_TYPE,
        "distance is not decimal128(15,5)",
    )
    _require(
        trip.schema.field("t_pickuptime").type == TIMESTAMP_TYPE,
        "pickup is not timestamp[ms]",
    )
    _require(
        trip.schema.field("t_dropofftime").type == TIMESTAMP_TYPE,
        "dropoff is not timestamp[ms]",
    )
    _require(trip["t_tripkey"].null_count == 1, "expected one isolated null trip key")
    _require(trip["t_distance"].null_count == 1, "expected one isolated null distance")
    _require(trip["t_pickuptime"].null_count == 1, "expected one isolated null pickup timestamp")
    _require(trip["t_dropofftime"].null_count == 1, "expected one isolated null dropoff timestamp")
    _require(zone["z_zonekey"].null_count == 1, "expected one null zone key")
    _require(zone["z_name"].null_count == 1, "expected one null zone name")

    raw_trips = trip.to_pylist()
    nullable_columns = ("t_tripkey", "t_distance", "t_pickuptime", "t_dropofftime")
    for column in nullable_columns:
        null_row = next(row for row in raw_trips if row[column] is None)
        _require(
            all(null_row[other] is not None for other in nullable_columns if other != column),
            f"{column} null is not isolated from the other nullable aggregate inputs",
        )

    answer = json.loads((root / catalog["expected"]["path"]).read_text())
    expected = _expected(trip, zone)
    _require(answer == expected, "Q10 exact typed answer differs")
    rows = answer["rows"]
    _require(len(rows) == 7, "Q10 result must contain seven grouped rows")
    _require(
        [row["z_zonekey"] for row in rows] == [5, 20, 30, None, 10, 40, 50],
        "duration ordering, ASC tie break, or NULLS LAST changed",
    )
    by_key = {row["z_zonekey"]: row for row in rows}
    _require(
        by_key[10]["avg_duration"] == {"total_microseconds": 500}
        and by_key[10]["num_trips"] == 4,
        "duplicate zone bag or 0ms/1ms duration average changed",
    )
    _require(
        by_key[30]["avg_distance"]
        == {"text": "0.33333333333333333333", "scale": 20}
        and by_key[30]["num_trips"] == 2,
        "PostgreSQL-rounded repeating Numeric AVG or COUNT(nullable field) changed",
    )
    _require(
        by_key[5]["avg_duration"] == {"total_microseconds": 259_200_000_000},
        "multi-day duration changed",
    )
    _require(
        by_key[40]["avg_duration"] == {"total_microseconds": -2_000},
        "negative duration changed",
    )
    _require(
        by_key[50]["avg_duration"] is None
        and by_key[50]["avg_distance"] is None
        and by_key[50]["num_trips"] == 0,
        "empty zone did not survive left grouping",
    )
    _require(
        rows[3]["pickup_zone"] is None,
        "nullable grouped key/name row changed",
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
    print(f"SpatialBench Q10 local-file fixture is valid: {args.root}")


if __name__ == "__main__":
    main()
