#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or validate the checked-in local-file SpatialBench Q3 fixture.

The fixture is ordinary Parquet with WKB points because the unchanged query
explicitly calls ``ST_GeomFromWKB``.  Its oracle independently evaluates the
small DWithin/date-trunc/grouping shape with integer and rational arithmetic,
then applies PostgreSQL Numeric AVG scale selection and rounding.

`generate` also writes `manifest.json` (tools/oracle_manifest.py): this generator, the
SHA-256 of every file it writes and, as `derived_from`, the SHA-256 of the input tables
the expected rows are computed from, named as the fixture under
crates/execution/tests/fixtures/spatialbench-q3-local-files/; it records no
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


CANONICAL_SQL = """-- Q3: Monthly trip statistics for a buffered box around Sedona city center
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(t.t_tripkey) AS total_trips,
   AVG(t.t_distance) AS avg_distance, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_fare) AS avg_fare
FROM trip t
WHERE ST_DWithin(
             ST_GeomFromWKB(t.t_pickuploc),
             ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'), -- ~26.5 km E-W by ~30 km N-S box around Sedona; corners ~20 km out
             0.045 -- Additional 5km buffer
     )
GROUP BY pickup_month
ORDER BY pickup_month
"""
CANONICAL_SQL_BYTES = CANONICAL_SQL.encode("utf-8")

RENAMED_SQL = """-- Isomorphic Q3 through unrelated relation, field, and output names
SELECT
   DATE_TRUNC('month', j.started_at) AS calendar_bucket,
   COUNT(j.journey_id) AS ride_tally,
   AVG(j.length_exact) AS mean_length,
   AVG(j.finished_at - j.started_at) AS mean_elapsed,
   AVG(j.cost_exact) AS mean_cost
FROM journey j
WHERE ST_DWithin(
   ST_GeomFromWKB(j.origin_blob),
   ST_GeomFromText('POLYGON((-111.6160 35.0047, -111.6160 34.7347, -111.9060 34.7347, -111.9060 35.0047, -111.6160 35.0047))'),
   0.0450)
GROUP BY calendar_bucket
ORDER BY calendar_bucket
"""

DECIMAL_TYPE = pa.decimal128(15, 5)
TIMESTAMP_TYPE = pa.timestamp("ms")
NUMERIC_MIN_SIGNIFICANT_DIGITS = 16
NUMERIC_MAX_DISPLAY_SCALE = 1000
POLYGON = (
    (-111.9060, 34.7347),
    (-111.6160, 34.7347),
    (-111.6160, 35.0047),
    (-111.9060, 35.0047),
    (-111.9060, 34.7347),
)
DISTANCE = 0.045


FIXTURE = "crates/execution/tests/fixtures/spatialbench-q3-local-files"
GENERATOR = "tools/spatialbench_q3_file_fixture.py"
INPUTS = ("trip.parquet", "journey-renamed.parquet")
STORED = INPUTS + ("catalog.json", "q3.sql", "renamed-monthly-proximity.sql", "q3-expected.json")


def _point_wkb(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _at(year: int, month: int, day: int, milliseconds: int = 0) -> datetime:
    return datetime(year, month, day) + timedelta(milliseconds=milliseconds)


def _fixture_rows() -> list[dict[str, object]]:
    def trip(
        key: int | None,
        point: tuple[float, float] | None,
        pickup: datetime | None,
        dropoff: datetime | None,
        distance: str | None,
        fare: str | None,
        ignored: str,
    ) -> dict[str, object]:
        return {
            "t_tripkey": key,
            "t_pickuploc": None if point is None else _point_wkb(*point),
            "t_pickuptime": pickup,
            "t_dropofftime": dropoff,
            "t_distance": None if distance is None else Decimal(distance),
            "t_fare": None if fare is None else Decimal(fare),
            "unprojected_note": ignored,
        }

    center = (-111.76, 34.86)
    return [
        # COUNT(field) excludes the null key while both rows contribute to AVG.
        trip(1, center, _at(2024, 1, 5), _at(2024, 1, 8), "0.10000", "0.30000", "jan-a"),
        trip(None, center, _at(2024, 1, 20), _at(2024, 1, 19), "0.20000", "0.40000", "jan-b"),
        # A point outside the polygon but 0.044 degrees from it proves DWithin,
        # and three decimal inputs force a repeating exact Numeric average.
        trip(2, center, _at(2024, 2, 1), _at(2024, 2, 3), "0.10000", "0.10000", "feb-a"),
        trip(3, (-111.9500, 34.86), _at(2024, 2, 10), _at(2024, 2, 10), "0.20000", None, "feb-buffer"),
        trip(4, center, _at(2024, 2, 15), _at(2024, 2, 16), "0.70000", "0.30000", "feb-c"),
        # Millisecond sources can average to an exact sub-millisecond interval.
        trip(5, center, _at(2024, 3, 1), _at(2024, 3, 1), None, "2.00000", "mar-a"),
        trip(6, center, _at(2024, 3, 31), _at(2024, 3, 31, 1), "1.50000", "4.00000", "mar-b"),
        # This point is outside the polygon near its top edge but within 0.045.
        trip(7, (-111.76, 35.0480), _at(2024, 4, 1, 2), _at(2024, 4, 1), "4.00000", "5.00000", "apr-buffer"),
        # Strict expressions form a NULL month group and NULL duration/fare AVG.
        trip(8, center, None, _at(2024, 5, 1), "6.00000", None, "null-month"),
        # Each remaining row must be filtered: beyond the buffer, far away, or
        # NULL geometry under strict ST_DWithin semantics.
        trip(9, (-111.9520, 34.86), _at(2024, 6, 1), _at(2024, 6, 2), "8.00000", "8.00000", "outside-buffer"),
        trip(10, (0.0, 0.0), _at(2024, 7, 1), _at(2024, 7, 2), "9.00000", "9.00000", "far"),
        trip(11, None, _at(2024, 8, 1), _at(2024, 8, 2), "7.00000", "7.00000", "null-geometry"),
    ]


def _table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("t_tripkey", pa.int64()),
            pa.field("t_pickuploc", pa.binary()),
            pa.field("t_pickuptime", TIMESTAMP_TYPE),
            pa.field("t_dropofftime", TIMESTAMP_TYPE),
            pa.field("t_distance", DECIMAL_TYPE),
            pa.field("t_fare", DECIMAL_TYPE),
            pa.field("unprojected_note", pa.string(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(_fixture_rows(), schema=schema)


def _renamed_table(table: pa.Table) -> pa.Table:
    return table.rename_columns(
        [
            "journey_id",
            "origin_blob",
            "started_at",
            "finished_at",
            "length_exact",
            "cost_exact",
            "unused_label",
        ]
    )


def _decode_point(data: bytes) -> tuple[float, float]:
    _require(len(data) == 21, "point WKB has an unexpected length")
    _require(data[0] in (0, 1), "invalid WKB byte order")
    endian = "<" if data[0] == 1 else ">"
    geometry_type, x, y = struct.unpack_from(f"{endian}Idd", data, 1)
    _require(geometry_type == 1, "fixture geometry is not a WKB point")
    _require(math.isfinite(x) and math.isfinite(y), "point is non-finite")
    return x, y


def _point_segment_distance(
    point: tuple[float, float], left: tuple[float, float], right: tuple[float, float]
) -> float:
    dx, dy = right[0] - left[0], right[1] - left[1]
    length_squared = dx * dx + dy * dy
    ratio = ((point[0] - left[0]) * dx + (point[1] - left[1]) * dy) / length_squared
    ratio = min(1.0, max(0.0, ratio))
    nearest = (left[0] + ratio * dx, left[1] + ratio * dy)
    return math.hypot(point[0] - nearest[0], point[1] - nearest[1])


def _dwithin(point: tuple[float, float]) -> bool:
    x_values = [point[0] for point in POLYGON[:-1]]
    y_values = [point[1] for point in POLYGON[:-1]]
    if min(x_values) <= point[0] <= max(x_values) and min(y_values) <= point[1] <= max(y_values):
        return True
    return min(
        _point_segment_distance(point, left, right)
        for left, right in zip(POLYGON, POLYGON[1:])
    ) <= DISTANCE


def _timedelta_microseconds(value: timedelta) -> int:
    return (value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds


def _timestamp_microseconds(value: datetime) -> int:
    return _timedelta_microseconds(value - datetime(1970, 1, 1))


def _fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _numeric_leading_group(coefficient: int, scale: int) -> tuple[int, int]:
    if coefficient == 0:
        return 0, 0
    digits = str(abs(coefficient))
    decimal_weight = len(digits) - scale - 1
    weight = decimal_weight // 4
    leading_digits = decimal_weight - weight * 4 + 1
    return weight, int((digits + "0" * max(0, leading_digits - len(digits)))[:leading_digits])


def _postgres_numeric_average(
    coefficient_sum: int, count: int, input_scale: int
) -> dict[str, object] | None:
    if count == 0:
        return None
    numerator_weight, numerator_first = _numeric_leading_group(coefficient_sum, input_scale)
    denominator_weight, denominator_first = _numeric_leading_group(count, 0)
    quotient_weight = numerator_weight - denominator_weight
    if numerator_first <= denominator_first:
        quotient_weight -= 1
    result_scale = min(
        NUMERIC_MAX_DISPLAY_SCALE,
        max(input_scale, NUMERIC_MIN_SIGNIFICANT_DIGITS - quotient_weight * 4),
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


def _oracle_rows(table: pa.Table) -> list[dict[str, object]]:
    groups: dict[datetime | None, dict[str, object]] = defaultdict(
        lambda: {
            "count": 0,
            "distance_sum": Fraction(0),
            "distance_count": 0,
            "duration_sum": 0,
            "duration_count": 0,
            "fare_sum": Fraction(0),
            "fare_count": 0,
        }
    )
    for row in table.to_pylist():
        geometry = row["t_pickuploc"]
        if geometry is None or not _dwithin(_decode_point(geometry)):
            continue
        pickup = row["t_pickuptime"]
        month = None if pickup is None else datetime(pickup.year, pickup.month, 1)
        group = groups[month]
        if row["t_tripkey"] is not None:
            group["count"] += 1
        if row["t_distance"] is not None:
            group["distance_sum"] += Fraction(row["t_distance"])
            group["distance_count"] += 1
        if pickup is not None and row["t_dropofftime"] is not None:
            group["duration_sum"] += _timedelta_microseconds(row["t_dropofftime"] - pickup)
            group["duration_count"] += 1
        if row["t_fare"] is not None:
            group["fare_sum"] += Fraction(row["t_fare"])
            group["fare_count"] += 1

    rows: list[dict[str, object]] = []
    for month, group in groups.items():
        duration = (
            None
            if group["duration_count"] == 0
            else Fraction(group["duration_sum"], group["duration_count"])
        )
        _require(
            duration is None or duration.denominator == 1,
            "fixture duration AVG is not an integer number of microseconds",
        )
        distance = (
            None
            if group["distance_count"] == 0
            else group["distance_sum"] / group["distance_count"]
        )
        fare = None if group["fare_count"] == 0 else group["fare_sum"] / group["fare_count"]
        rows.append(
            {
                "month": month,
                "count": group["count"],
                "distance": _postgres_numeric_average(
                    int(group["distance_sum"] * 10**DECIMAL_TYPE.scale),
                    group["distance_count"],
                    DECIMAL_TYPE.scale,
                ),
                "distance_rational": distance,
                "duration": None if duration is None else duration.numerator,
                "fare": _postgres_numeric_average(
                    int(group["fare_sum"] * 10**DECIMAL_TYPE.scale),
                    group["fare_count"],
                    DECIMAL_TYPE.scale,
                ),
                "fare_rational": fare,
            }
        )
    rows.sort(key=lambda row: (row["month"] is None, row["month"] or datetime.max))
    return rows


def _expected(table: pa.Table) -> dict[str, object]:
    rows = _oracle_rows(table)
    typed_rows = [
        {
            "pickup_month": (
                None
                if row["month"] is None
                else {
                    "unix_epoch_microseconds": _timestamp_microseconds(row["month"]),
                    "iso8601": row["month"].isoformat(timespec="microseconds"),
                }
            ),
            "total_trips": row["count"],
            "avg_distance": row["distance"],
            "avg_duration": (
                None if row["duration"] is None else {"total_microseconds": row["duration"]}
            ),
            "avg_fare": row["fare"],
        }
        for row in rows
    ]
    comparison_rows = [
        [
            None if row["month"] is None else row["month"].isoformat(timespec="microseconds"),
            row["count"],
            _fraction_text(row["distance_rational"]),
            _fraction_text(
                None if row["duration"] is None else Fraction(row["duration"], 1_000_000)
            ),
            _fraction_text(row["fare_rational"]),
        ]
        for row in rows
    ]
    return {
        "schema": 1,
        "result_schema": [
            {
                "name": "pickup_month",
                "sql_type": "timestamp without time zone",
                "unit": "microsecond",
                "nullable": True,
                "exact_encoding": "signed-unix-epoch-microseconds-plus-ISO-8601",
            },
            {
                "name": "total_trips",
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
                "unit": "microsecond",
                "nullable": True,
                "exact_encoding": "signed-total-microseconds",
            },
            {
                "name": "avg_fare",
                "sql_type": "numeric",
                "nullable": True,
                "exact_encoding": "postgresql-numeric-display-text-and-scale",
            },
        ],
        "rows": typed_rows,
        "spatialbench_comparison": {
            "columns": [
                "pickup_month",
                "total_trips",
                "avg_distance",
                "avg_duration_seconds",
                "avg_fare",
            ],
            "normalization": {
                "pickup_month": "ISO-8601 timestamp[us] text, or JSON null",
                "avg_distance": "exact reduced fraction of decimal128(15,5) inputs",
                "avg_duration_seconds": "exact reduced fraction of seconds",
                "avg_fare": "exact reduced fraction of decimal128(15,5) inputs",
            },
            "rows": comparison_rows,
        },
    }


def _catalog() -> dict[str, object]:
    return {
        "schema": 1,
        "kind": "spatialbench-q3-local-files",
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
                    "t_fare",
                ],
            },
            "journey": {
                "path": "journey-renamed.parquet",
                "format": "parquet",
                "geometry_encoding": {"origin_blob": "WKB"},
                "projected_columns": [
                    "journey_id",
                    "origin_blob",
                    "started_at",
                    "finished_at",
                    "length_exact",
                    "cost_exact",
                ],
            },
        },
        "expected": {
            "path": "q3-expected.json",
            "row_count": 5,
            "order_by": ["pickup_month ASC NULLS LAST"],
            "comparison": "exact PostgreSQL result plus rational normalization",
        },
    }


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    table = _table()
    renamed = _renamed_table(table)
    pq.write_table(table, root / "trip.parquet", compression="NONE", version="2.6")
    pq.write_table(renamed, root / "journey-renamed.parquet", compression="NONE", version="2.6")
    (root / "catalog.json").write_text(json.dumps(_catalog(), indent=2) + "\n")
    (root / "q3.sql").write_bytes(CANONICAL_SQL_BYTES)
    (root / "renamed-monthly-proximity.sql").write_text(RENAMED_SQL)
    (root / "q3-expected.json").write_text(
        json.dumps(_expected(table), indent=2, ensure_ascii=False) + "\n"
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
    _require(catalog == _catalog(), "catalog differs from the Q3 local-file contract")
    _require((root / "q3.sql").read_bytes() == CANONICAL_SQL_BYTES, "canonical SQL bytes changed")
    _require((root / "renamed-monthly-proximity.sql").read_text() == RENAMED_SQL, "renamed SQL changed")
    _require(".parquet" not in CANONICAL_SQL and ".parquet" not in RENAMED_SQL, "SQL contains a path")

    canonical_file = pq.ParquetFile(root / catalog["tables"]["trip"]["path"])
    renamed_file = pq.ParquetFile(root / catalog["tables"]["journey"]["path"])
    expected = _table()
    expected_renamed = _renamed_table(expected)
    _require(canonical_file.schema_arrow.equals(expected.schema, check_metadata=True), "trip schema differs")
    _require(renamed_file.schema_arrow.equals(expected_renamed.schema, check_metadata=True), "journey schema differs")
    for parquet_file in (canonical_file, renamed_file):
        metadata = parquet_file.schema_arrow.metadata
        _require(metadata is None or b"geo" not in metadata, "fixture must remain ordinary Parquet")
    canonical = canonical_file.read()
    renamed = renamed_file.read()
    _require(canonical.equals(expected, check_metadata=True), "trip values differ")
    _require(renamed.equals(expected_renamed, check_metadata=True), "journey values differ")
    _require(canonical.num_rows == 12, "trip row count differs")
    _require(canonical.schema.field("t_distance").type == DECIMAL_TYPE, "distance type differs")
    _require(canonical.schema.field("t_fare").type == DECIMAL_TYPE, "fare type differs")
    _require(canonical.schema.field("t_pickuptime").type == TIMESTAMP_TYPE, "pickup type differs")
    _require(canonical["t_pickuploc"].null_count == 1, "NULL geometry case differs")
    _require(canonical["t_tripkey"].null_count == 1, "NULL count input differs")
    _require(canonical["t_pickuptime"].null_count == 1, "NULL month case differs")
    _require(canonical["t_distance"].null_count == 1, "NULL distance case differs")
    _require(canonical["t_fare"].null_count == 2, "NULL fare cases differ")

    answer = json.loads((root / catalog["expected"]["path"]).read_text())
    _require(answer == _expected(canonical), "Q3 exact typed answer differs")
    rows = answer["rows"]
    _require(len(rows) == 5, "Q3 result must contain five month groups")
    _require(
        [None if row["pickup_month"] is None else row["pickup_month"]["iso8601"] for row in rows]
        == [
            "2024-01-01T00:00:00.000000",
            "2024-02-01T00:00:00.000000",
            "2024-03-01T00:00:00.000000",
            "2024-04-01T00:00:00.000000",
            None,
        ],
        "month truncation, ordering, or NULLS LAST changed",
    )
    _require(rows[0]["total_trips"] == 1, "COUNT(nullable field) changed")
    _require(
        rows[1]["avg_distance"] == {"text": "0.33333333333333333333", "scale": 20},
        "repeating Numeric AVG changed",
    )
    _require(
        rows[2]["avg_duration"] == {"total_microseconds": 500},
        "sub-millisecond duration AVG changed",
    )
    _require(rows[4]["avg_duration"] is None and rows[4]["avg_fare"] is None, "NULL AVG changed")
    _require((root / "manifest.json").read_bytes() == _manifest(root), "manifest differs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.root)
    validate(args.root)
    print(f"SpatialBench Q3 local-file fixture is valid: {args.root}")


if __name__ == "__main__":
    main()
