# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Edge fixtures for streamed scans (tests/live/streamed_edges_live.rs).

Run from the project root with `uv run python <this file>`. Small row groups
force chunks through tie blocks and put malformed rows after matches.
"""

import datetime
import decimal
import json
import math
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
Q1_SCHEMA = pq.read_schema(FIXTURES / "spatialbench-q1-local-files/trip.parquet")
Q7_SCHEMA = pq.read_schema(FIXTURES / "spatialbench-q7-local-files/trip.parquet")
CX, CY = -111.7610, 34.8697
BASE = datetime.datetime(2024, 1, 1)


def wkb_point(x, y):
    return struct.pack("<BIdd", 1, 1, x, y)


def q1_table(rows):
    keys, locs, times, notes = zip(*rows)
    return pa.table(
        {
            "t_tripkey": pa.array(keys, pa.int64()),
            "t_pickuploc": pa.array(locs, pa.binary()),
            "t_pickuptime": pa.array(times, pa.timestamp("ms")),
            "unprojected_note": pa.array(notes, pa.string()),
        },
        schema=Q1_SCHEMA,
    )


def q7_table(rows):
    keys, pick, drop, dist, notes = zip(*rows)
    return pa.table(
        {
            "t_tripkey": pa.array(keys, pa.int64()),
            "t_pickuploc": pa.array(pick, pa.binary()),
            "t_dropoffloc": pa.array(drop, pa.binary()),
            "t_distance": pa.array(dist, pa.decimal128(15, 5)),
            "unprojected_note": pa.array(notes, pa.string()),
        },
        schema=Q7_SCHEMA,
    )


def near_rows(count):
    return [
        (50_000 + i, wkb_point(CX + 0.001 * (i + 1), CY),
         BASE + datetime.timedelta(seconds=i), f"near-{i}")
        for i in range(count)
    ]


TIE_POINT = wkb_point(CX + 0.1, CY + 0.1)

rows = near_rows(20)
rows += [(10_000 - i * 7, TIE_POINT, BASE + datetime.timedelta(minutes=i), f"tie-{i}")
         for i in range(300)]
rows += [(90_000 + i, wkb_point(CX + 5, CY + 5), BASE, f"far-{i}") for i in range(30)]
pq.write_table(q1_table(rows), HERE / "q1-ties-total.parquet", row_group_size=37)

rows = near_rows(20)
rows += [(777, TIE_POINT, BASE + datetime.timedelta(minutes=i), f"full-{i}")
         for i in range(300)]
pq.write_table(q1_table(rows), HERE / "q1-ties-full.parquet", row_group_size=37)

A = wkb_point(0.0, 0.0)
B = wkb_point(0.009, 0.0)
rows = [(20_000 - i * 3, A, B, decimal.Decimal("5000.00000"), f"tie-{i}") for i in range(300)]
rows += [(30_000 + i, A, A, decimal.Decimal("100.00000"), f"null-ratio-{i}") for i in range(60)]
rows += [(40_000 - i, A, B, decimal.Decimal("4000.00000"), f"lower-{i}") for i in range(40)]
pq.write_table(q7_table(rows), HERE / "q7-ties-total.parquet", row_group_size=29)

rows = [(60_000 + i, wkb_point(CX + 0.0001 * i, CY), BASE, f"row-{i}") for i in range(300)]
bad = bytearray(rows[100][1])
bad[0] = 7  # neither big- nor little-endian
rows[100] = (rows[100][0], bytes(bad), rows[100][2], rows[100][3])
pq.write_table(q1_table(rows), HERE / "q1-bad-wkb.parquet", row_group_size=37)

rows = [
    (80002, struct.pack("<BIdd", 1, 1, math.nan, math.nan),
     datetime.datetime(2030, 1, 1, 0, 0, 0, 2000), "empty-point"),
    (80001, None, datetime.datetime(2030, 1, 1, 0, 0, 0, 1000), "null-geometry"),
    # The Q1 local-file fixture's WKB bytes for trip 10867, verbatim.
    (10867, bytes.fromhex("01010000004b37894160ed5bc065aa6054526f4140"),
     datetime.datetime(2024, 2, 21, 0, 0, 1, 887000), "qualifying-logical-rank-051"),
]
pq.write_table(q1_table(rows), HERE / "q1-null-empty-good.parquet")
pq.write_table(q1_table(rows[:2]), HERE / "q1-null-empty.parquet")
rows = [(70_000 + i, wkb_point(CX + 0.0001 * i, CY), BASE, f"row-{i}") for i in range(300)]
square = [(CX, CY), (CX + 0.01, CY), (CX + 0.01, CY + 0.01), (CX, CY + 0.01), (CX, CY)]
polygon = struct.pack("<BII", 1, 3, 1) + struct.pack("<I", len(square)) + b"".join(
    struct.pack("<dd", x, y) for x, y in square)
rows[250] = (rows[250][0], polygon, rows[250][2], rows[250][3])
pq.write_table(q1_table(rows), HERE / "q1-polygon-row-250.parquet", row_group_size=37)

zones = pq.read_table(FIXTURES / "spatialbench-q6-local-files/zone.parquet")
names = zones.column("z_name").to_pylist()
names[names.index("boundary-touch")] = "Coconino County"
zones = zones.set_column(zones.schema.get_field_index("z_name"), "z_name",
                         pa.array(names, zones.schema.field("z_name").type))
geo = {"version": "1.0.0", "primary_column": "z_boundary",
       "columns": {"z_boundary": {"encoding": "WKB", "geometry_types": ["MultiPolygon"]}}}
zones = zones.replace_schema_metadata({**(zones.schema.metadata or {}), b"geo": json.dumps(geo).encode()})
pq.write_table(zones, HERE / "zone-declared-multipolygon.parquet")

def with_geo(table, column, families):
    geo = {"version": "1.0.0", "primary_column": column,
           "columns": {column: {"encoding": "WKB", "geometry_types": families}}}
    return table.replace_schema_metadata(
        {**(table.schema.metadata or {}), b"geo": json.dumps(geo).encode()})


polygon_row_250 = pq.read_table(HERE / "q1-polygon-row-250.parquet")
pq.write_table(with_geo(polygon_row_250, "t_pickuploc", ["Point"]),
               HERE / "q1-declared-point-polygon-row-250.parquet", row_group_size=37)

zones = pq.read_table(FIXTURES / "spatialbench-q6-local-files/zone.parquet")
names = zones.column("z_name").to_pylist()
boundaries = zones.column("z_boundary").to_pylist()
assert names[0] == "duplicate" and names[4] == "boundary-touch"
names[0] = names[4] = "Coconino County"
boundaries[4] = wkb_point(CX, CY)
zones = zones.set_column(zones.schema.get_field_index("z_name"), "z_name",
                         pa.array(names, zones.schema.field("z_name").type))
zones = zones.set_column(zones.schema.get_field_index("z_boundary"), "z_boundary",
                         pa.array(boundaries, zones.schema.field("z_boundary").type))
pq.write_table(zones, HERE / "zone-point-row.parquet")
pq.write_table(zones, HERE / "zone-point-row-no-statistics.parquet", write_statistics=False)
pq.write_table(with_geo(zones, "z_boundary", ["Polygon", "MultiPolygon"]),
               HERE / "zone-declared-region-point-row.parquet")
zones = pq.read_table(FIXTURES / "spatialbench-q6-local-files/zone.parquet")
boundaries = [
    None if b is None else struct.pack("<BII", 1, 6, 1) + b
    for b in zones.column("z_boundary").to_pylist()
]
assert any(b is None for b in boundaries)
zones = zones.set_column(zones.schema.get_field_index("z_boundary"), "z_boundary",
                         pa.array(boundaries, zones.schema.field("z_boundary").type))
pq.write_table(with_geo(zones, "z_boundary", ["MultiPolygon"]),
               HERE / "zone-declared-multipolygon-null.parquet")


def wkb_line(points):
    return struct.pack("<BII", 1, 2, len(points)) + b"".join(struct.pack("<dd", *p) for p in points)


lines = pa.table({
    "l_id": pa.array([1, 2, 3], pa.int64()),
    "l_geom": pa.array([wkb_line([(0.0, 0.0), (3.0, 4.0)]), None,
                        wkb_line([(1.0, 1.0), (1.0, 2.0), (2.0, 2.0)])], pa.binary()),
})
pq.write_table(with_geo(lines, "l_geom", ["LineString"]), HERE / "lines-declared-linestring-null.parquet")
points = pa.table({
    "p_id": pa.array([10, 11, 12], pa.int64()),
    "p_geom": pa.array([wkb_point(0.0, 0.0), wkb_point(1.5, 2.0), wkb_point(9.0, 9.0)], pa.binary()),
})
pq.write_table(points, HERE / "points-on-lines.parquet")
print("ok")
