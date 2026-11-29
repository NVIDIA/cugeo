# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the small streamed-TopK fixture for SpatialBench Q4, Q5 and Q12.

Run from the project root with `uv run --group benchmark python <this file>`.
Output is deterministic. The trip table has 3000 rows in 250-row row groups, so
forced small scan chunks split every structure the streamed merges must keep
exact:

* Q4: t_tip takes only 50 distinct values, so the LIMIT 1000 cutoff falls inside
  a tip tie that t_tripkey (distinct, stored out of order) breaks. Zone 5 lies
  inside zone 1, so some selected points count in two zones. No point lies on a
  zone boundary; `q4-expected.json` is computed here independently.
* Q5: every customer-month group has members in several row groups; customer 3
  appears twice with one name (its members join twice) and customer 4 twice
  with two names (two groups); customer 99 has no customer row. Some groups
  hold repeated and collinear dropoff points.
* Q12: t_tripkey is distinct, so every chunking keeps each group in one chunk.

`trip-shuffled.parquet` holds the same rows in a scrambled order, so every
chunk's keys are scattered over the whole key range: streamed merges must not
depend on row order.
"""

import json
import struct
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TRIPS = 3000
ROW_GROUP = 250


def point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def square(x0: float, y0: float, x1: float, y1: float) -> bytes:
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(
        struct.pack("<dd", x, y) for x, y in ring
    )


ZONES = [
    (1, "zone-a", (0.0, 0.0, 8.0, 8.0)),
    (2, "zone-b", (10.0, 0.0, 18.0, 8.0)),
    (3, "zone-c", (20.0, 0.0, 28.0, 8.0)),
    (4, "zone-d", (30.0, 0.0, 38.0, 8.0)),
    (5, "zone-e", (2.0, 2.0, 6.0, 6.0)),
]


def pickup(i: int) -> tuple[float, float]:
    # Quarter-offset lattice: never on an integer zone boundary.
    return ((i * 13) % 41) - 1 + 0.25, ((i * 7) % 10) - 1 + 0.75


def dropoff(i: int) -> tuple[float, float]:
    if i % 17 == 0:
        return 5.5, 5.5  # repeated point in many groups
    if i % 19 == 0:
        return (i % 5) * 1.0, (i % 5) * 1.0  # collinear points
    return ((i * 31) % 97) / 7.0, ((i * 53) % 89) / 11.0


def trip_table() -> tuple[pa.Table, list[tuple]]:
    rows = []
    for i in range(TRIPS):
        tripkey = 1 + (i * 1747) % TRIPS
        tip = Decimal((i * 37) % 50) / Decimal(4)
        custkey = 99 if i % 97 == 0 else 1 + (i * 5) % 12
        month = (i // 7) % 3
        pickuptime = datetime(1998, 1 + month, 1 + (i % 27), (i * 3) % 24)
        rows.append((tripkey, custkey, pickuptime, tip, pickup(i), dropoff(i)))
    schema = pa.schema(
        [
            pa.field("t_tripkey", pa.int64(), nullable=False),
            pa.field("t_custkey", pa.int64(), nullable=False),
            pa.field("t_pickuptime", pa.timestamp("ms"), nullable=False),
            pa.field("t_tip", pa.decimal128(15, 5), nullable=False),
            pa.field("t_pickuploc", pa.binary(), nullable=False),
            pa.field("t_dropoffloc", pa.binary(), nullable=False),
        ]
    )
    table = pa.table(
        {
            "t_tripkey": [row[0] for row in rows],
            "t_custkey": [row[1] for row in rows],
            "t_pickuptime": [row[2] for row in rows],
            "t_tip": [row[3] for row in rows],
            "t_pickuploc": [point(*row[4]) for row in rows],
            "t_dropoffloc": [point(*row[5]) for row in rows],
        },
        schema=schema,
    )
    return table, rows


# Q4 inner LIMITs checked by `q4_limit_live.rs`. 0 selects no trip (the
# zero-row side of the join). The top 60-row tip tie lies
# outside every zone, so 1 and 37 cut inside it and give an empty result; 61,
# 137, 500 and 1001 cut inside later ties; 2999 drops one row; 3000 is the whole
# table and 100000 exceeds it.
Q4_LIMITS = (0, 1, 37, 61, 137, 500, 1001, 2999, 3000, 100000)


def q4_expected(rows: list[tuple], limit: int = 1000) -> list[list]:
    top = sorted(rows, key=lambda row: (-row[3], row[0]))[:limit]
    counts = {}
    for row in top:
        x, y = row[4]
        for key, name, (x0, y0, x1, y1) in ZONES:
            if x0 < x < x1 and y0 < y < y1:
                counts[(key, name)] = counts.get((key, name), 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0][0]))
    return [[key, name, count] for (key, name), count in ordered]


def main() -> None:
    trips, rows = trip_table()
    pq.write_table(trips, HERE / "trip.parquet", row_group_size=ROW_GROUP)
    order = sorted(range(TRIPS), key=lambda row: (row * 2371) % TRIPS)
    pq.write_table(
        trips.take(order), HERE / "trip-shuffled.parquet", row_group_size=ROW_GROUP
    )
    pq.write_table(
        pa.table(
            {
                "z_zonekey": [key for key, _, _ in ZONES],
                "z_name": [name for _, name, _ in ZONES],
                "z_boundary": [square(*box) for _, _, box in ZONES],
            },
            schema=pa.schema(
                [
                    pa.field("z_zonekey", pa.int64(), nullable=False),
                    pa.field("z_name", pa.string(), nullable=False),
                    pa.field("z_boundary", pa.binary()),
                ]
            ),
        ),
        HERE / "zone.parquet",
    )
    customers = [(key, f"Customer#{key:09d}") for key in range(1, 13)]
    customers += [(3, "Customer#000000003"), (4, "Customer#000000004-b")]
    pq.write_table(
        pa.table(
            {
                "c_custkey": [key for key, _ in customers],
                "c_name": [name for _, name in customers],
            },
            schema=pa.schema(
                [
                    pa.field("c_custkey", pa.int64(), nullable=False),
                    pa.field("c_name", pa.string(), nullable=False),
                ]
            ),
        ),
        HERE / "customer.parquet",
    )
    buildings = [
        square(1.0, 1.0, 2.0, 2.0),
        square(12.0, 3.0, 13.5, 4.0),
        square(24.0, 6.0, 25.0, 7.5),
        square(33.0, -0.5, 34.0, 0.5),
        square(39.0, 8.0, 39.5, 8.5),
        square(15.0, 7.0, 15.25, 7.25),
    ]
    pq.write_table(
        pa.table(
            {"b_boundary": buildings},
            schema=pa.schema([pa.field("b_boundary", pa.binary(), nullable=False)]),
        ),
        HERE / "building.parquet",
    )
    (HERE / "q4-expected.json").write_text(
        json.dumps({"rows": q4_expected(rows)}, indent=1) + "\n"
    )
    (HERE / "q4-limits-expected.json").write_text(
        json.dumps(
            {str(limit): q4_expected(rows, limit) for limit in Q4_LIMITS}, indent=1
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
