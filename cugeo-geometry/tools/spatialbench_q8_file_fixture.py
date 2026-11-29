#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or validate the checked-in local-file SpatialBench Q8 fixture.

The files are ordinary GeoParquet with WKB geometry columns.  The accompanying
catalog is the product contract: SQL names logical relations while the caller
maps those relations to local paths and supplies the projected source columns.

`generate` also writes `manifest.json` (tools/oracle_manifest.py): this generator, the
SHA-256 of every file it writes and, as `derived_from`, the SHA-256 of the input tables
the expected rows are computed from, named as the fixture under
crates/execution/tests/fixtures/spatialbench-q8-local-files/; it records no
reference, since no reference runs. `check` requires the manifest to equal the one the files give.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import oracle_manifest


SQL = """-- Q8: Count nearby pickups for each building within 500m radius
SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count
FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045) -- ~500m
GROUP BY b.b_buildingkey, b.b_name
ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC
LIMIT 100 -- Return only the top 100 busiest buildings (bounded result set)"""

RADIUS = 0.0045
LIMIT = 100
SHARED_KEY = 5_000_000_000
FIRST_SINGLETON_KEY = 3_000_000_000
SINGLETON_GROUPS = 102
GEO_VERSION = "1.1.0"
PROJECTION_GUARD_TYPE = pa.decimal256(50, 0)


FIXTURE = "crates/execution/tests/fixtures/spatialbench-q8-local-files"
GENERATOR = "tools/spatialbench_q8_file_fixture.py"
INPUTS = ("trip.parquet", "building.parquet", "building-nonnull.parquet")
STORED = INPUTS + ("catalog.json", "q8.sql", "q8-expected.json")


def _point_wkb(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _square_wkb(center_x: float, center_y: float, half_width: float) -> bytes:
    vertices = (
        (center_x - half_width, center_y - half_width),
        (center_x + half_width, center_y - half_width),
        (center_x + half_width, center_y + half_width),
        (center_x - half_width, center_y + half_width),
        (center_x - half_width, center_y - half_width),
    )
    return struct.pack("<BIII", 1, 3, 1, len(vertices)) + b"".join(
        struct.pack("<dd", x, y) for x, y in vertices
    )


def _fixture_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    trips: list[dict[str, object]] = []
    buildings: list[dict[str, object]] = []

    def add_group(key: int, name: str | None, center_x: float, count: int) -> None:
        buildings.append(
            {
                "b_buildingkey": key,
                "b_name": name,
                "b_boundary": _square_wkb(center_x, 0.0, 0.001),
            }
        )
        for index in range(count):
            trips.append(
                {
                    "t_pickuploc": _point_wkb(center_x, index * 0.0001),
                    # Decimal256 is valid Parquet but has no libcudf column
                    # representation. A GPU reader that ignores the catalog's
                    # projection and requests every physical column will fail.
                    "t_projection_guard": Decimal(len(trips)),
                }
            )

    add_group(SHARED_KEY, None, -30.0, 4)
    add_group(SHARED_KEY, "Café 東京", -20.0, 3)
    add_group(SHARED_KEY, "Annex", -10.0, 3)
    for offset in range(SINGLETON_GROUPS):
        key = FIRST_SINGLETON_KEY + offset
        name = "shared-name" if offset < 2 else f"building-{key}"
        add_group(key, name, offset * 0.02, 1)
    trips.append(
        {
            "t_pickuploc": _point_wkb(100.0, 100.0),
            "t_projection_guard": Decimal(len(trips)),
        }
    )
    return trips, buildings


def _geo_metadata(column: str, geometry_type: str, bbox: list[float]) -> bytes:
    return json.dumps(
        {
            "version": GEO_VERSION,
            "primary_column": column,
            "columns": {
                column: {
                    "encoding": "WKB",
                    "geometry_types": [geometry_type],
                    "crs": None,
                    "bbox": bbox,
                }
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def _tables() -> tuple[pa.Table, pa.Table]:
    trips, buildings = _fixture_rows()
    trip_schema = pa.schema(
        [
            pa.field("t_pickuploc", pa.binary(), nullable=False),
            pa.field("t_projection_guard", PROJECTION_GUARD_TYPE),
        ],
        metadata={b"geo": _geo_metadata("t_pickuploc", "Point", [-30.0, 0.0, 100.0, 100.0])},
    )
    building_schema = pa.schema(
        [
            pa.field("b_buildingkey", pa.int64(), nullable=False),
            pa.field("b_name", pa.string()),
            pa.field("b_boundary", pa.binary(), nullable=False),
            pa.field("b_projection_guard", PROJECTION_GUARD_TYPE),
        ],
        metadata={
            b"geo": _geo_metadata(
                "b_boundary", "Polygon", [-30.001, -0.001, 2.021, 0.001]
            )
        },
    )
    return (
        pa.Table.from_pylist(trips, schema=trip_schema),
        pa.Table.from_pylist(
            [
                {
                    **row,
                    "b_projection_guard": Decimal(index),
                }
                for index, row in enumerate(buildings)
            ],
            schema=building_schema,
        ),
    )


def _nonnull_building_table(building: pa.Table) -> pa.Table:
    """Compatibility input for the current exact native two-key Q8 graph."""
    schema = pa.schema(
        [
            pa.field("b_buildingkey", pa.int64(), nullable=False),
            pa.field("b_name", pa.string(), nullable=False),
            pa.field("b_boundary", pa.binary(), nullable=False),
            pa.field("b_projection_guard", PROJECTION_GUARD_TYPE),
        ],
        metadata=building.schema.metadata,
    )
    rows = building.to_pylist()
    for row in rows:
        if row["b_name"] is None:
            row["b_name"] = "Unnamed"
    return pa.Table.from_pylist(rows, schema=schema)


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
    signed_area = sum(
        left[0] * right[1] - right[0] * left[1]
        for left, right in zip(vertices, vertices[1:])
    )
    _require(signed_area > 0.0, "polygon exterior is not counterclockwise")
    return vertices


def _point_segment_distance_squared(
    point: tuple[float, float], left: tuple[float, float], right: tuple[float, float]
) -> float:
    dx = right[0] - left[0]
    dy = right[1] - left[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0.0:
        return (point[0] - left[0]) ** 2 + (point[1] - left[1]) ** 2
    projection = ((point[0] - left[0]) * dx + (point[1] - left[1]) * dy) / length_squared
    projection = max(0.0, min(1.0, projection))
    nearest = (left[0] + projection * dx, left[1] + projection * dy)
    return (point[0] - nearest[0]) ** 2 + (point[1] - nearest[1]) ** 2


def _point_polygon_distance_squared(
    point: tuple[float, float], polygon: list[tuple[float, float]]
) -> float:
    inside = False
    for left, right in zip(polygon, polygon[1:]):
        if (left[1] > point[1]) != (right[1] > point[1]):
            crossing_x = (right[0] - left[0]) * (point[1] - left[1]) / (
                right[1] - left[1]
            ) + left[0]
            if point[0] < crossing_x:
                inside = not inside
    if inside:
        return 0.0
    return min(
        _point_segment_distance_squared(point, left, right)
        for left, right in zip(polygon, polygon[1:])
    )


def _oracle_rows(trip: pa.Table, building: pa.Table) -> list[dict[str, object]]:
    points = [_decode_point(value) for value in trip["t_pickuploc"].to_pylist()]
    buildings = building.to_pylist()
    polygons = [_decode_polygon(row["b_boundary"]) for row in buildings]
    counts: dict[tuple[int, str | None], int] = defaultdict(int)
    for point in points:
        for row, polygon in zip(buildings, polygons):
            if _point_polygon_distance_squared(point, polygon) <= RADIUS * RADIUS:
                counts[(row["b_buildingkey"], row["b_name"])] += 1
    rows = [
        {
            "b_buildingkey": key,
            "b_name": name,
            "nearby_pickup_count": count,
        }
        for (key, name), count in counts.items()
    ]
    rows.sort(key=lambda row: (-row["nearby_pickup_count"], row["b_buildingkey"]))
    return rows


def _expected_rows() -> list[dict[str, object]]:
    trip, building = _tables()
    return _oracle_rows(
        trip.select(["t_pickuploc"]),
        building.select(["b_buildingkey", "b_name", "b_boundary"]),
    )[:LIMIT]


def _catalog() -> dict[str, object]:
    return {
        "schema": 1,
        "kind": "spatialbench-q8-local-files",
        "sql": SQL,
        "tables": {
            "trip": {
                "path": "trip.parquet",
                "format": "geoparquet",
                "projected_columns": ["t_pickuploc"],
            },
            "building": {
                "path": "building.parquet",
                "format": "geoparquet",
                "projected_columns": ["b_buildingkey", "b_name", "b_boundary"],
            },
        },
        "expected": {
            "path": "q8-expected.json",
            "row_count": LIMIT,
            "order_by": ["nearby_pickup_count DESC", "b_buildingkey ASC"],
            "peer_order": "unspecified",
        },
    }


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    trip, building = _tables()
    pq.write_table(trip, root / "trip.parquet", compression="NONE", version="2.6")
    pq.write_table(building, root / "building.parquet", compression="NONE", version="2.6")
    pq.write_table(
        _nonnull_building_table(building),
        root / "building-nonnull.parquet",
        compression="NONE",
        version="2.6",
    )
    (root / "catalog.json").write_text(json.dumps(_catalog(), indent=2) + "\n")
    (root / "q8.sql").write_text(SQL + "\n")
    (root / "q8-expected.json").write_text(
        json.dumps({"schema": 1, "rows": _expected_rows()}, indent=2, ensure_ascii=False) + "\n"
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
    _require(catalog == _catalog(), "catalog differs from the Q8 local-file contract")
    _require((root / "q8.sql").read_text() == SQL + "\n", "Q8 SQL changed")

    trip_file = pq.ParquetFile(root / catalog["tables"]["trip"]["path"])
    building_file = pq.ParquetFile(root / catalog["tables"]["building"]["path"])
    nonnull_building_file = pq.ParquetFile(root / "building-nonnull.parquet")
    expected_trip, expected_building = _tables()
    _require(
        trip_file.schema_arrow.equals(expected_trip.schema, check_metadata=True),
        "trip GeoParquet schema differs",
    )
    _require(
        building_file.schema_arrow.equals(expected_building.schema, check_metadata=True),
        "building GeoParquet schema differs",
    )
    expected_nonnull_building = _nonnull_building_table(expected_building)
    _require(
        nonnull_building_file.schema_arrow.equals(
            expected_nonnull_building.schema, check_metadata=True
        ),
        "nonnull building GeoParquet schema differs",
    )
    _require(
        nonnull_building_file.read().equals(
            expected_nonnull_building, check_metadata=False
        ),
        "nonnull building GeoParquet values differ",
    )

    # Read exactly the declared product projection. The Decimal256 guard fields
    # are intentionally outside libcudf's column model, so they make an eager
    # all-column GPU read observably incorrect without making the Parquet files
    # themselves invalid.
    trip_columns = catalog["tables"]["trip"]["projected_columns"]
    building_columns = catalog["tables"]["building"]["projected_columns"]
    trip = trip_file.read(columns=trip_columns)
    building = building_file.read(columns=building_columns)
    _require(
        trip.equals(expected_trip.select(trip_columns), check_metadata=False),
        "trip projected values differ",
    )
    _require(
        building.equals(expected_building.select(building_columns), check_metadata=False),
        "building projected values differ",
    )
    _require(
        trip_file.schema_arrow.field("t_projection_guard").type == PROJECTION_GUARD_TYPE,
        "trip projection guard changed",
    )
    _require(
        building_file.schema_arrow.field("b_projection_guard").type == PROJECTION_GUARD_TYPE,
        "building projection guard changed",
    )
    _require(trip.num_rows == 113, "trip row count differs")
    _require(building.num_rows == 105, "building row count differs")
    _require(not trip.schema.field("t_pickuploc").nullable, "trip geometry became nullable")
    _require(not building.schema.field("b_boundary").nullable, "building geometry became nullable")
    _require(not building.schema.field("b_buildingkey").nullable, "building key became nullable")
    _require(building.schema.field("b_name").nullable, "building name must remain nullable")
    _require(building["b_name"].null_count == 1, "expected exactly one null building name")

    for parquet_file, primary, geometry_type in (
        (trip_file, "t_pickuploc", "Point"),
        (building_file, "b_boundary", "Polygon"),
    ):
        metadata = parquet_file.metadata.metadata
        _require(metadata is not None and b"geo" in metadata, "missing GeoParquet metadata")
        geo = json.loads(metadata[b"geo"])
        _require(geo["version"] == GEO_VERSION, "unexpected GeoParquet version")
        _require(geo["primary_column"] == primary, "unexpected primary geometry")
        _require(geo["columns"][primary]["encoding"] == "WKB", "geometry is not WKB")
        _require(
            geo["columns"][primary]["geometry_types"] == [geometry_type],
            "unexpected geometry type",
        )

    answer = json.loads((root / catalog["expected"]["path"]).read_text())
    oracle = _oracle_rows(trip, building)
    _require(len(oracle) == SINGLETON_GROUPS + 3, "unexpected full Q8 group count")
    _require(answer == {"schema": 1, "rows": oracle[:LIMIT]}, "Q8 answer differs")
    _require(len(answer["rows"]) == LIMIT, "Q8 answer must exercise LIMIT 100")
    _require(
        answer["rows"][0]
        == {
            "b_buildingkey": SHARED_KEY,
            "b_name": None,
            "nearby_pickup_count": 4,
        },
        "nullable UTF-8 leading result was lost",
    )
    _require(
        {row["b_name"] for row in answer["rows"][1:3]} == {"Café 東京", "Annex"},
        "two-key grouping or unordered peer rows changed",
    )
    _require(
        answer["rows"][-1]["b_buildingkey"] == FIRST_SINGLETON_KEY + 96,
        "LIMIT 100 boundary changed",
    )
    _require(
        oracle[LIMIT]["b_buildingkey"] == FIRST_SINGLETON_KEY + 97,
        "the fixture does not discriminate the LIMIT 100 boundary",
    )
    for left, right in zip(answer["rows"], answer["rows"][1:]):
        _require(
            left["nearby_pickup_count"] > right["nearby_pickup_count"]
            or (
                left["nearby_pickup_count"] == right["nearby_pickup_count"]
                and left["b_buildingkey"] <= right["b_buildingkey"]
            ),
            "Q8 answer violates count DESC, building key ASC",
        )
    for row in answer["rows"]:
        _require(math.isfinite(row["nearby_pickup_count"]), "non-finite count")
    _require((root / "manifest.json").read_bytes() == _manifest(root), "manifest differs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.root)
    validate(args.root)
    print(f"SpatialBench Q8 local-file fixture is valid: {args.root}")


if __name__ == "__main__":
    main()
