#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or validate the checked-in local-file SpatialBench Q5 fixture.

The fixture uses ordinary Parquet and WKB Point values because the unchanged
query explicitly calls ``ST_GeomFromWKB``.  Its oracle independently applies
the inner bag equijoin, monthly grouping, strict HAVING threshold, exact Point
convex hull, PostgreSQL default null ordering, and bounded TopK.

`generate` also writes `manifest.json` (tools/oracle_manifest.py): this generator, the
SHA-256 of every file it writes and, as `derived_from`, the SHA-256 of the input tables
the expected rows are computed from, named as the fixture under
crates/execution/tests/fixtures/spatialbench-q5-local-files/; it records no
reference, since no reference runs. `check` requires the manifest to equal the one the files give.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import oracle_manifest


CANONICAL_SQL = """-- Q5: Monthly travel patterns for repeat customers (convex hull of dropoff locations)
SELECT
   c.c_custkey, c.c_name AS customer_name,
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month,
   ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc))))) AS monthly_travel_hull_area,
   COUNT(*) as dropoff_count
FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey
GROUP BY c.c_custkey, c.c_name, pickup_month
HAVING dropoff_count > 5 -- Only include repeat customers for meaningful hulls
ORDER BY monthly_travel_hull_area DESC, c.c_custkey ASC, pickup_month ASC
LIMIT 100 -- Return only the top 100 repeat customer-months by travel-hull area (bounded result set)
"""
CANONICAL_SQL_BYTES = CANONICAL_SQL.encode("utf-8")

RENAMED_SQL = """-- Isomorphic Q5 through unrelated relations, fields, physical order, and output order
SELECT
   ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(j.destination_blob))))) AS geographic_spread,
   COUNT(*) AS ride_total,
   a.label_text AS account_label,
   DATE_TRUNC('month', j.started_at) AS month_bucket,
   a.account_id AS account_id
FROM journey j JOIN rider_dim a ON j.account_ref = a.account_id
GROUP BY a.account_id, a.label_text, month_bucket
HAVING ride_total > 5
ORDER BY geographic_spread DESC, a.account_id ASC, month_bucket ASC
LIMIT 100
"""

TIMESTAMP_TYPE = pa.timestamp("ms")
LIMIT = 100
COUNT_THRESHOLD = 5


FIXTURE = "crates/execution/tests/fixtures/spatialbench-q5-local-files"
GENERATOR = "tools/spatialbench_q5_file_fixture.py"
INPUTS = ("trip.parquet", "customer.parquet", "journey-renamed.parquet", "rider-renamed.parquet")
STORED = INPUTS + ("catalog.json", "q5.sql", "renamed-monthly-hull.sql", "q5-expected.json")


def _point_wkb(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _empty_point_wkb() -> bytes:
    return _point_wkb(float("nan"), float("nan"))


def _month(month: int = 1) -> datetime:
    return datetime(2026, month, 17, 12, 34, 56)


def _fixture_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    trips: list[dict[str, object]] = []
    customers: list[dict[str, object]] = []
    next_trip = 1

    def customer(key: int | None, name: str, marker: str) -> None:
        customers.append(
            {"c_custkey": key, "ignored_rank": len(customers), "c_name": name,
             "customer_case": marker}
        )

    def trips_for(
        key: int | None,
        points: list[tuple[float, float] | bytes | None],
        marker: str,
        pickup: datetime | None = None,
    ) -> None:
        nonlocal next_trip
        pickup = _month() if pickup is None and marker != "null-month" else pickup
        for point in points:
            if point is None or isinstance(point, bytes):
                wkb = point
            else:
                wkb = _point_wkb(*point)
            trips.append(
                {
                    "t_tripkey": next_trip,
                    "t_custkey": key,
                    "t_pickuptime": pickup,
                    "t_dropoffloc": wkb,
                    "trip_case": marker,
                }
            )
            next_trip += 1

    # The NULL area is a real qualifying group and sorts first under DESC.
    customer(1, "all-null", "all-null")
    trips_for(1, [None] * 6, "all-null")

    customer(2, "all-empty", "all-empty")
    trips_for(2, [_empty_point_wkb()] * 6, "all-empty")

    customer(3, "identical", "identical")
    trips_for(3, [(3.0, 7.0)] * 6, "identical")

    customer(4, "two-point", "two-point")
    trips_for(4, [(0.0, 0.0), (2.0, 2.0)] * 3, "two-point")

    customer(5, "collinear", "collinear")
    trips_for(5, [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)] * 2, "collinear")

    customer(6, "equal-x", "equal-x")
    trips_for(6, [(4.0, 0.0), (4.0, 1.0), (4.0, 3.0)] * 2, "equal-x")

    customer(7, "concave-interior-duplicate", "concave-interior-duplicate")
    trips_for(
        7,
        [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (2.0, 2.0), (0.0, 0.0)],
        "concave-interior-duplicate",
    )

    customer(8, "null-month", "null-month")
    trips_for(8, [(0.0, 0.0), (4.0, 0.0), (0.0, 4.0)] * 2, "null-month", None)

    # Six physical trip rows are duplicated occurrences. Two equal customer
    # rows multiply one group to 12; the different name forms a separate
    # six-row group with the same key and month.
    customer(9, "same-name", "duplicate-customer-a")
    customer(9, "same-name", "duplicate-customer-b")
    customer(9, "different-name", "same-key-different-name")
    trips_for(9, [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)] * 2, "duplicate-trip")

    # Ninety distinct positive areas keep the LIMIT boundary away from peers.
    for offset in range(90):
        key = 1_000 + offset
        area = 100 + offset
        customer(key, f"bulk-{offset:03d}", "positive-area")
        trips_for(
            key,
            [(0.0, 0.0), (float(area), 0.0), (0.0, 2.0)] * 2,
            "positive-area",
            _month(1 + offset % 3),
        )

    # More qualifying zero-area groups push the result above 100. Their keys
    # are unique, so the fifth zero-area row at the LIMIT boundary has no SQL
    # ordering peer.
    for offset in range(10):
        key = 2_000 + offset
        customer(key, f"zero-filler-{offset:02d}", "zero-filler")
        trips_for(key, [(float(offset), 1.0)] * 6, "zero-filler")

    # Strict HAVING: exactly five is excluded while every six-row case above
    # qualifies. These rows still exercise the first-pass group counter.
    customer(5_000, "exactly-five", "having-boundary")
    trips_for(5_000, [(0.0, 0.0), (5.0, 0.0), (0.0, 2.0), (1.0, 1.0), (2.0, 1.0)], "having-boundary")

    # NULL never equals NULL in the inner join; a non-NULL unmatched key also
    # proves that neither input is accidentally left-preserved.
    customer(None, "null-customer-key", "null-join-key")
    trips_for(None, [(9.0, 9.0)], "null-join-key")
    trips_for(9_999, [(9.0, 9.0)], "unmatched-trip")
    return trips, customers


def _tables() -> tuple[pa.Table, pa.Table]:
    trips, customers = _fixture_rows()
    trip_schema = pa.schema(
        [
            pa.field("t_tripkey", pa.int64(), nullable=False),
            pa.field("t_custkey", pa.int64()),
            pa.field("t_pickuptime", TIMESTAMP_TYPE),
            pa.field("t_dropoffloc", pa.binary()),
            pa.field("trip_case", pa.string(), nullable=False),
        ]
    )
    customer_schema = pa.schema(
        [
            pa.field("c_custkey", pa.int64()),
            pa.field("ignored_rank", pa.int64(), nullable=False),
            pa.field("c_name", pa.string(), nullable=False),
            pa.field("customer_case", pa.string(), nullable=False),
        ]
    )
    return (
        pa.Table.from_pylist(trips, schema=trip_schema),
        pa.Table.from_pylist(customers, schema=customer_schema),
    )


def _renamed_tables(trip: pa.Table, customer: pa.Table) -> tuple[pa.Table, pa.Table]:
    trip_rows = list(reversed(trip.to_pylist()))
    customer_rows = list(reversed(customer.to_pylist()))
    renamed_trip = pa.Table.from_pylist(
        [
            {
                "destination_blob": row["t_dropoffloc"],
                "unused_trip_label": row["trip_case"],
                "started_at": row["t_pickuptime"],
                "account_ref": row["t_custkey"],
                "journey_id": row["t_tripkey"],
            }
            for row in trip_rows
        ],
        schema=pa.schema(
            [
                pa.field("destination_blob", pa.binary()),
                pa.field("unused_trip_label", pa.string(), nullable=False),
                pa.field("started_at", TIMESTAMP_TYPE),
                pa.field("account_ref", pa.int64()),
                pa.field("journey_id", pa.int64(), nullable=False),
            ]
        ),
    )
    renamed_customer = pa.Table.from_pylist(
        [
            {
                # The NULL-key row cannot join under SQL equality. Making its
                # renamed label NULL varies physical nullability and values
                # without changing the isomorphic result.
                "label_text": None if row["c_custkey"] is None else row["c_name"],
                "unused_customer_label": row["customer_case"],
                "account_id": row["c_custkey"],
                "source_rank": row["ignored_rank"],
            }
            for row in customer_rows
        ],
        schema=pa.schema(
            [
                # Deliberately nullable despite all labels being present.
                pa.field("label_text", pa.string()),
                pa.field("unused_customer_label", pa.string(), nullable=False),
                pa.field("account_id", pa.int64()),
                pa.field("source_rank", pa.int64(), nullable=False),
            ]
        ),
    )
    return renamed_trip, renamed_customer


def _decode_point(data: bytes) -> tuple[float, float] | None:
    _require(len(data) == 21 and data[0] in (0, 1), "invalid Point WKB")
    endian = "<" if data[0] == 1 else ">"
    geometry_type, x, y = struct.unpack_from(f"{endian}Idd", data, 1)
    _require(geometry_type == 1, "fixture geometry is not Point WKB")
    if math.isnan(x) and math.isnan(y):
        return None
    _require(math.isfinite(x) and math.isfinite(y), "partially empty/nonfinite Point")
    return x, y


def _convex_hull_area(points: list[tuple[float, float]]) -> float:
    unique = sorted(set(points))
    if len(unique) < 3:
        return 0.0

    def cross(origin: tuple[float, float], left: tuple[float, float], right: tuple[float, float]) -> float:
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (left[1] - origin[1]) * (right[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    origin = hull[0]
    total = 0.0
    for index in range(1, len(hull) - 1):
        left, right = hull[index], hull[index + 1]
        total = total + ((left[0] - origin[0]) * (right[1] - origin[1]) - (right[0] - origin[0]) * (left[1] - origin[1]))
    area = abs(total) * 0.5
    return 0.0 if area == 0.0 else area


def _month_start(value: datetime | None) -> datetime | None:
    return None if value is None else datetime(value.year, value.month, 1)


def _epoch_microseconds(value: datetime) -> int:
    return int((value.replace(tzinfo=timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds() * 1_000_000)


def _float(value: float) -> dict[str, object]:
    _require(math.isfinite(value), "oracle float must be finite")
    return {"text": repr(value), "ieee754_bits": struct.pack(">d", value).hex()}


def _oracle_rows(trip: pa.Table, customer: pa.Table) -> tuple[list[dict[str, object]], dict[str, int]]:
    groups: dict[tuple[int, str, datetime | None], list[bytes | None]] = defaultdict(list)
    joined_rows = 0
    for trip_row in trip.to_pylist():
        trip_key = trip_row["t_custkey"]
        if trip_key is None:
            continue
        for customer_row in customer.to_pylist():
            customer_key = customer_row["c_custkey"]
            if customer_key is None or trip_key != customer_key:
                continue
            joined_rows += 1
            groups[(customer_key, customer_row["c_name"], _month_start(trip_row["t_pickuptime"]))].append(trip_row["t_dropoffloc"])

    rows: list[dict[str, object]] = []
    qualifying_members = 0
    for (key, name, month), members in groups.items():
        if len(members) <= COUNT_THRESHOLD:
            continue
        qualifying_members += len(members)
        non_null = [member for member in members if member is not None]
        area = None
        if non_null:
            points = [point for member in non_null if (point := _decode_point(member)) is not None]
            area = _convex_hull_area(points)
        rows.append(
            {
                "c_custkey": key,
                "customer_name": name,
                "pickup_month": None if month is None else {
                    "text": month.isoformat(timespec="microseconds"),
                    "unix_epoch_microseconds": _epoch_microseconds(month),
                },
                "monthly_travel_hull_area": None if area is None else _float(area),
                "dropoff_count": len(members),
            }
        )

    rows.sort(
        key=lambda row: (
            0 if row["monthly_travel_hull_area"] is None else 1,
            0.0 if row["monthly_travel_hull_area"] is None else -float(row["monthly_travel_hull_area"]["text"]),
            row["c_custkey"],
            row["pickup_month"] is None,
            0 if row["pickup_month"] is None else row["pickup_month"]["unix_epoch_microseconds"],
            row["customer_name"],
        )
    )
    qualifying_groups = len(rows)
    return rows[:LIMIT], {
        "joined_rows": joined_rows,
        "groups": len(groups),
        "qualifying_groups": qualifying_groups,
        "qualifying_members": qualifying_members,
        "nonqualifying_rows_elided": joined_rows - qualifying_members,
        "final_rows": min(LIMIT, qualifying_groups),
    }


def _expected(trip: pa.Table, customer: pa.Table) -> dict[str, object]:
    rows, counts = _oracle_rows(trip, customer)
    return {
        "schema": 1,
        "limit": LIMIT,
        "count_threshold": COUNT_THRESHOLD,
        "input_rows": {"trip": trip.num_rows, "customer": customer.num_rows},
        "counts": counts,
        "result_schema": {
            "canonical": [
                {"name": "c_custkey", "type": "int64", "nullable": True},
                {"name": "customer_name", "type": "text", "nullable": False},
                {"name": "pickup_month", "type": "timestamp[us]", "nullable": True},
                {"name": "monthly_travel_hull_area", "type": "float64", "nullable": True},
                {"name": "dropoff_count", "type": "int64", "nullable": False},
            ],
            "renamed": [
                {"name": "geographic_spread", "type": "float64", "nullable": True},
                {"name": "ride_total", "type": "int64", "nullable": False},
                {"name": "account_label", "type": "text", "nullable": True},
                {"name": "month_bucket", "type": "timestamp[us]", "nullable": True},
                {"name": "account_id", "type": "int64", "nullable": True},
            ],
        },
        "rows": rows,
        "observable_cases": {
            "all_null_area_key": 1,
            "included_zero_area_keys": [2, 3, 4, 5, 6],
            "concave_interior_duplicate_key": 7,
            "null_month_key": 8,
            "duplicate_customer_key": 9,
            "excluded_exactly_five_key": 5000,
            "total_qualifying_groups": counts["qualifying_groups"],
            "discarded_after_limit": counts["qualifying_groups"] - LIMIT,
        },
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _catalog(root: Path) -> dict[str, object]:
    return {
        "schema": 1,
        "kind": "spatialbench-q5-local-files",
        "sql": CANONICAL_SQL,
        "tables": {
            "trip": {"path": "trip.parquet", "format": "parquet", "geometry_encoding": {"t_dropoffloc": "WKB"}, "projected_columns": ["t_custkey", "t_pickuptime", "t_dropoffloc"], "source_field_ids": {"t_custkey": 1, "t_pickuptime": 2, "t_dropoffloc": 3}},
            "customer": {"path": "customer.parquet", "format": "parquet", "projected_columns": ["c_custkey", "c_name"], "source_field_ids": {"c_custkey": 0, "c_name": 2}},
            "journey": {"path": "journey-renamed.parquet", "format": "parquet", "geometry_encoding": {"destination_blob": "WKB"}, "projected_columns": ["destination_blob", "started_at", "account_ref"], "source_field_ids": {"destination_blob": 0, "started_at": 2, "account_ref": 3}},
            "rider_dim": {"path": "rider-renamed.parquet", "format": "parquet", "projected_columns": ["label_text", "account_id"], "source_field_ids": {"label_text": 0, "account_id": 2}},
        },
        "inputs": {
            name: {"row_count": pq.ParquetFile(root / item["path"]).metadata.num_rows, "parquet_row_group_count": pq.ParquetFile(root / item["path"]).metadata.num_row_groups, "sha256": _digest(root / item["path"])}
            for name, item in {
                "trip": {"path": "trip.parquet"}, "customer": {"path": "customer.parquet"},
                "journey": {"path": "journey-renamed.parquet"}, "rider_dim": {"path": "rider-renamed.parquet"},
            }.items()
        },
        "expected": {"path": "q5-expected.json", "row_count": 100, "sha256": _digest(root / "q5-expected.json")},
    }


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    trip, customer = _tables()
    journey, rider = _renamed_tables(trip, customer)
    for table, name in [(trip, "trip.parquet"), (customer, "customer.parquet"), (journey, "journey-renamed.parquet"), (rider, "rider-renamed.parquet")]:
        pq.write_table(table, root / name, compression="NONE", version="2.6", row_group_size=173)
    (root / "q5.sql").write_bytes(CANONICAL_SQL_BYTES)
    (root / "renamed-monthly-hull.sql").write_text(RENAMED_SQL)
    (root / "q5-expected.json").write_text(json.dumps(_expected(trip, customer), indent=2, ensure_ascii=False) + "\n")
    (root / "catalog.json").write_text(json.dumps(_catalog(root), indent=2) + "\n")
    (root / "manifest.json").write_bytes(_manifest(root))


def _manifest(root: Path) -> bytes:
    derived_from = {f"{FIXTURE}/{name}": oracle_manifest.digest((root / name).read_bytes()) for name in INPUTS}
    return oracle_manifest.seal(root, {"generator": GENERATOR, "derived_from": derived_from}, sorted(STORED))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(root: Path) -> None:
    _require((root / "q5.sql").read_bytes() == CANONICAL_SQL_BYTES, "canonical Q5 SQL bytes changed")
    _require((root / "renamed-monthly-hull.sql").read_text() == RENAMED_SQL, "renamed Q5 SQL changed")
    catalog = json.loads((root / "catalog.json").read_text())
    _require(catalog == _catalog(root), "catalog differs from the Q5 local-file contract")
    expected_trip, expected_customer = _tables()
    expected_journey, expected_rider = _renamed_tables(expected_trip, expected_customer)
    actual = {}
    for name, expected_table in [("trip", expected_trip), ("customer", expected_customer), ("journey", expected_journey), ("rider_dim", expected_rider)]:
        source = catalog["tables"][name]
        parquet = pq.ParquetFile(root / source["path"])
        _require(parquet.schema_arrow.equals(expected_table.schema, check_metadata=True), f"{name} schema differs")
        metadata = parquet.schema_arrow.metadata
        _require(metadata is None or b"geo" not in metadata, f"{name} must remain ordinary Parquet")
        actual[name] = parquet.read()
        _require(actual[name].equals(expected_table, check_metadata=True), f"{name} values differ")
    answer = json.loads((root / "q5-expected.json").read_text())
    _require(answer == _expected(actual["trip"], actual["customer"]), "Q5 exact typed answer differs")
    _require(actual["customer"]["c_name"].null_count == 0, "canonical customer name must remain non-null")
    _require(actual["rider_dim"]["label_text"].null_count == 1, "renamed unmatched customer name must carry one physical NULL")
    rows = answer["rows"]
    _require(len(rows) == 100 and answer["counts"]["qualifying_groups"] == 110, "Q5 result cardinalities changed")
    _require(answer["counts"] == {"joined_rows": 671, "groups": 111, "qualifying_groups": 110, "qualifying_members": 666, "nonqualifying_rows_elided": 5, "final_rows": 100}, "Q5 bag/HAVING counters changed")
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["c_custkey"]].append(row)
    _require(rows[0]["c_custkey"] == 1 and rows[0]["monthly_travel_hull_area"] is None, "all-NULL area must sort first")
    _require([row["c_custkey"] for row in rows[-5:]] == [2, 3, 4, 5, 6], "zero-area LIMIT boundary changed")
    _require(all(row["monthly_travel_hull_area"]["ieee754_bits"] == "0000000000000000" for row in rows[-5:]), "degenerate areas must be positive zero")
    _require(by_key[7][0]["monthly_travel_hull_area"]["text"] == "16.0", "concave/interior/duplicate hull changed")
    _require(by_key[8][0]["pickup_month"] is None, "NULL month group changed")
    _require(sorted((row["customer_name"], row["dropoff_count"]) for row in by_key[9]) == [("different-name", 6), ("same-name", 12)], "duplicate customer bag changed")
    _require(not by_key[5_000], "COUNT(*) = 5 must fail strict HAVING")
    _require((root / "manifest.json").read_bytes() == _manifest(root), "manifest differs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.root)
    validate(args.root)
    print(f"SpatialBench Q5 local-file fixture is valid: {args.root}")


if __name__ == "__main__":
    main()
