#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or validate the checked-in local-file SpatialBench Q12 fixture.

The oracle is deliberately independent of the product runtime.  It decodes the
small Point/axis-aligned-Polygon WKB domain, computes exact planar point-region
distances, retains the five nearest target *rows* for every valid query row,
then applies SQL bag grouping, Float64 AVG, ordering, and LIMIT 100.

`generate` also writes `manifest.json` (tools/oracle_manifest.py): this generator, the
SHA-256 of every file it writes and, as `derived_from`, the SHA-256 of the input tables
the expected rows are computed from, named as the fixture under
crates/execution/tests/fixtures/spatialbench-q12-local-files/; it records no
reference, since no reference runs. `check` requires the manifest to equal the one the files give.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import oracle_manifest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_SOURCE = (
    REPOSITORY_ROOT
    / "crates/execution/tests/fixtures/spatialbench-q12/q12.sql"
)
SF1_EXPECTED_SOURCE = (
    REPOSITORY_ROOT
    / "crates/execution/tests/fixtures/spatialbench-q12/sf1-expected.json"
)
CANONICAL_SQL_BYTES = CANONICAL_SOURCE.read_bytes()
CANONICAL_SQL = CANONICAL_SQL_BYTES.decode("utf-8")
CANONICAL_SQL_SHA256 = "0814efb6495b494547e365ddb375a537d2cc8a8713798fd1ba3a722bbb917ab7"

RENAMED_SQL = """-- Isomorphic Q12 over unrelated nullable and physically reordered sources/results.
WITH ride_points AS (
   SELECT ride_ref, ST_GeomFromWKB(origin_blob) AS query_shape
   FROM ride_log
),
     footprints AS (
        SELECT ST_GeomFromWKB(footprint_blob) AS target_shape
        FROM structure_dim
     ),
     neighborhood AS (
        SELECT
           r.ride_ref,
           ST_Distance(r.query_shape, f.target_shape) AS edge_gap
        FROM ride_points r JOIN footprints f
          ON ST_KNN(r.query_shape, f.target_shape, 3, FALSE)
     )
SELECT
   AVG(edge_gap) AS isolation_score,
   ride_ref AS journey_identifier
FROM neighborhood
GROUP BY ride_ref
ORDER BY isolation_score DESC, ride_ref ASC
LIMIT 37
"""

K = 5
LIMIT = 100
RENAMED_K = 3
RENAMED_LIMIT = 37
CANONICAL_TRIP_ROW_GROUP_SIZE = 29
RENAMED_TRIP_ROW_GROUP_SIZE = 31
CANONICAL_BUILDING_ROW_GROUP_SIZE = 4
RENAMED_BUILDING_ROW_GROUP_SIZE = 6
DUPLICATE_TRIP_KEY = 10_050
BOUNDARY_KEYS = [600, 100, 500, 200, 400, 300]


FIXTURE = "crates/execution/tests/fixtures/spatialbench-q12-local-files"
GENERATOR = "tools/spatialbench_q12_file_fixture.py"
INPUTS = ("trip.parquet", "building.parquet", "ride-log-renamed.parquet", "structure-renamed.parquet")
STORED = INPUTS + ("catalog.json", "q12.sql", "renamed-isolated-rides.sql", "q12-expected.json", "renamed-q12-expected.json")


def _point_wkb(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _empty_point_wkb() -> bytes:
    return _point_wkb(float("nan"), float("nan"))


def _polygon_wkb(xmin: float, ymin: float, xmax: float, ymax: float) -> bytes:
    points = [
        (xmin, ymin),
        (xmax, ymin),
        (xmax, ymax),
        (xmin, ymax),
        (xmin, ymin),
    ]
    return (
        struct.pack("<BII", 1, 3, 1)
        + struct.pack("<I", len(points))
        + b"".join(struct.pack("<dd", x, y) for x, y in points)
    )


def _empty_polygon_wkb() -> bytes:
    return struct.pack("<BII", 1, 3, 0)


def _trip_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(99):
        key = 10_000 + index
        rows.append(
            {
                "t_tripkey": key,
                "t_pickuploc": _point_wkb(0.0, 1.0 + index * 0.05),
                "trip_note": f"high-average-group-{index:03d}",
            }
        )
        if key == DUPLICATE_TRIP_KEY:
            rows.append(
                {
                    "t_tripkey": key,
                    "t_pickuploc": _point_wkb(0.0, 9.0),
                    "trip_note": "duplicate-left-row-same-group",
                }
            )
    for key in BOUNDARY_KEYS:
        rows.append(
            {
                "t_tripkey": key,
                "t_pickuploc": _point_wkb(0.0, 0.5),
                "trip_note": "equal-average-limit-boundary",
            }
        )
    rows.extend(
        [
            {
                "t_tripkey": 90_001,
                "t_pickuploc": None,
                "trip_note": "null-query-geometry",
            },
            {
                "t_tripkey": 90_002,
                "t_pickuploc": _empty_point_wkb(),
                "trip_note": "empty-query-geometry",
            },
        ]
    )
    # 37 is coprime with 108.  The permutation places retained, cutoff, bag,
    # NULL, and empty rows across every Parquet row group.
    return [rows[(source_row * 37) % len(rows)] for source_row in range(len(rows))]


def _building_rows() -> list[dict[str, object]]:
    def box(center_x: float) -> bytes:
        return _polygon_wkb(center_x - 0.1, -0.1, center_x + 0.1, 0.1)

    return [
        {"b_boundary": box(-1.0), "building_note": "near-west-duplicate-a"},
        {"b_boundary": None, "building_note": "null-target-geometry"},
        {"b_boundary": box(1.0), "building_note": "near-east"},
        {"b_boundary": box(2.0), "building_note": "fifth-tie-east-a"},
        {"b_boundary": _empty_polygon_wkb(), "building_note": "empty-target-geometry"},
        {"b_boundary": box(-1.0), "building_note": "near-west-duplicate-b"},
        {"b_boundary": box(-2.0), "building_note": "fifth-tie-west"},
        {"b_boundary": box(2.0), "building_note": "fifth-tie-east-b"},
        {"b_boundary": box(3.0), "building_note": "far-east"},
        {"b_boundary": box(-3.0), "building_note": "far-west"},
    ]


def _canonical_trip_table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("t_pickuploc", pa.binary()),
            pa.field("trip_note", pa.string(), nullable=False),
            pa.field("t_tripkey", pa.int64(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(_trip_rows(), schema=schema)


def _canonical_building_table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("b_boundary", pa.binary()),
            pa.field("building_note", pa.string(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(_building_rows(), schema=schema)


def _renamed_trip_table() -> pa.Table:
    rows = [
        {
            "unused_ordinal": source_row,
            "origin_blob": row["t_pickuploc"],
            "ride_ref": row["t_tripkey"],
            "row_label": row["trip_note"],
        }
        for source_row, row in enumerate(_trip_rows())
    ]
    schema = pa.schema(
        [
            pa.field("unused_ordinal", pa.int64(), nullable=False),
            pa.field("origin_blob", pa.binary()),
            pa.field("ride_ref", pa.int64()),
            pa.field("row_label", pa.string(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _renamed_building_table() -> pa.Table:
    rows = [
        {
            "unused_label": row["building_note"],
            "footprint_blob": row["b_boundary"],
            "source_rank": source_row,
        }
        for source_row, row in enumerate(_building_rows())
    ]
    schema = pa.schema(
        [
            pa.field("unused_label", pa.string(), nullable=False),
            pa.field("footprint_blob", pa.binary()),
            pa.field("source_rank", pa.int64(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _decode_point(data: bytes) -> tuple[float, float] | None:
    _require(len(data) == 21, "Point WKB length differs")
    _require(data[0] in (0, 1), "Point WKB byte order differs")
    endian = "<" if data[0] == 1 else ">"
    geometry_type, x, y = struct.unpack_from(f"{endian}Idd", data, 1)
    _require(geometry_type == 1, "query geometry is not Point WKB")
    if math.isnan(x) and math.isnan(y):
        return None
    _require(math.isfinite(x) and math.isfinite(y), "query Point is partly non-finite")
    return x, y


def _decode_box(data: bytes) -> tuple[float, float, float, float] | None:
    _require(len(data) >= 9 and data[0] in (0, 1), "Polygon WKB header differs")
    endian = "<" if data[0] == 1 else ">"
    geometry_type, ring_count = struct.unpack_from(f"{endian}II", data, 1)
    _require(geometry_type == 3, "target geometry is not Polygon WKB")
    if ring_count == 0:
        _require(len(data) == 9, "empty Polygon WKB has payload")
        return None
    _require(ring_count == 1, "fixture Polygon must have one ring")
    point_count = struct.unpack_from(f"{endian}I", data, 9)[0]
    _require(point_count == 5 and len(data) == 13 + 16 * point_count, "box ring differs")
    points = [struct.unpack_from(f"{endian}dd", data, 13 + 16 * index) for index in range(5)]
    _require(points[0] == points[-1], "box ring is not closed")
    xs = [point[0] for point in points[:-1]]
    ys = [point[1] for point in points[:-1]]
    bounds = min(xs), min(ys), max(xs), max(ys)
    expected = [
        (bounds[0], bounds[1]),
        (bounds[2], bounds[1]),
        (bounds[2], bounds[3]),
        (bounds[0], bounds[3]),
        (bounds[0], bounds[1]),
    ]
    _require(points == expected, "target Polygon is not the expected axis-aligned box")
    return bounds


def _point_box_distance(point: tuple[float, float], box: tuple[float, float, float, float]) -> float:
    x, y = point
    xmin, ymin, xmax, ymax = box
    dx = max(xmin - x, 0.0, x - xmax)
    dy = max(ymin - y, 0.0, y - ymax)
    # The provider contract uses ordinary binary64 multiply, add, and square
    # root operations.  Do not substitute hypot's separately rounded scaling
    # algorithm when producing the exact controlled-fixture oracle.
    return math.sqrt(dx * dx + dy * dy)


def _postgres_float8_sum(values: list[float]) -> float:
    # PostgreSQL float8_accum advances Sx in input order.  Python 3.12 sum()
    # is compensated and therefore is not the operation's binary64 contract.
    total = 0.0
    for value in values:
        total = total + value
    return total


def _float(value: float) -> dict[str, object]:
    _require(math.isfinite(value), "oracle float must be finite")
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return {"text": repr(value), "ieee754_bits": f"{bits:016x}"}


def _oracle(
    trip: pa.Table,
    building: pa.Table,
    *,
    k: int = K,
    limit: int = LIMIT,
) -> dict[str, object]:
    targets: list[tuple[int, tuple[float, float, float, float]]] = []
    for source_row, row in enumerate(building.to_pylist()):
        geometry = row["b_boundary"]
        if geometry is None:
            continue
        box = _decode_box(geometry)
        if box is not None:
            targets.append((source_row, box))
    _require(len(targets) >= k, "fixture has fewer valid targets than K")

    groups: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    valid_trip_rows = 0
    for source_row, row in enumerate(trip.to_pylist()):
        geometry = row["t_pickuploc"]
        if geometry is None:
            continue
        point = _decode_point(geometry)
        if point is None:
            continue
        valid_trip_rows += 1
        candidates = sorted(
            (
                _point_box_distance(point, box),
                target_source_row,
            )
            for target_source_row, box in targets
        )
        for distance, target_source_row in candidates[:k]:
            groups[row["t_tripkey"]].append((source_row, target_source_row, distance))

    all_rows: list[dict[str, object]] = []
    for key, pairs in groups.items():
        average = _postgres_float8_sum([pair[2] for pair in pairs]) / len(pairs)
        all_rows.append(
            {
                "t_tripkey": key,
                "avg_distance_to_5_nearest": _float(average),
                "left_source_rows": sorted({pair[0] for pair in pairs}),
                "knn_pair_count": len(pairs),
            }
        )
    all_rows.sort(
        key=lambda row: (
            -float(row["avg_distance_to_5_nearest"]["text"]),
            row["t_tripkey"],
        )
    )
    result = all_rows[:limit]
    boundary_average = result[-1]["avg_distance_to_5_nearest"]
    boundary = [
        row
        for row in all_rows
        if row["avg_distance_to_5_nearest"]["ieee754_bits"]
        == boundary_average["ieee754_bits"]
    ]
    duplicate_group = next(row for row in all_rows if row["t_tripkey"] == DUPLICATE_TRIP_KEY)
    return {
        "schema": 1,
        "k": k,
        "input_rows": {"trip": trip.num_rows, "building": building.num_rows},
        "counts": {
            "valid_trip_rows": valid_trip_rows,
            "valid_target_rows": len(targets),
            "groups_before_limit": len(all_rows),
            "final_rows": len(result),
        },
        "result_schema": {
            "canonical": [
                {"name": "t_tripkey", "type": "int64", "nullable": False},
                {
                    "name": "avg_distance_to_5_nearest",
                    "type": "float64",
                    "nullable": True,
                },
            ],
            "renamed": [
                {"name": "isolation_score", "type": "float64", "nullable": True},
                {"name": "journey_identifier", "type": "int64", "nullable": True},
            ],
        },
        "order_by": [
            "avg_distance_to_5_nearest DESC",
            "t_tripkey ASC",
        ],
        "limit": limit,
        "limit_truncated": len(all_rows) > limit,
        "observable_cases": {
            "null_query_rows": 1,
            "empty_query_rows": 1,
            "null_target_rows": 1,
            "empty_target_rows": 1,
            "duplicate_target_source_rows": [[0, 5], [3, 7]],
            "fifth_neighbor_tie_candidate_rows": [3, 6, 7],
            "fifth_neighbor_tie_selected_count": 2,
            "duplicate_trip_group": {
                "t_tripkey": DUPLICATE_TRIP_KEY,
                "left_source_rows": duplicate_group["left_source_rows"],
                "knn_pair_count": duplicate_group["knn_pair_count"],
            },
            "cutoff_tie": {
                "average": boundary_average,
                "member_tripkeys": sorted(row["t_tripkey"] for row in boundary),
                "included_tripkeys": sorted(
                    row["t_tripkey"] for row in boundary if row in result
                ),
                "excluded_tripkeys": sorted(
                    row["t_tripkey"] for row in boundary if row not in result
                ),
            },
        },
        "comparison": {
            "keys_and_order": "exact",
            "float64": "finite values with abs_tol=1e-12 and rel_tol=1e-12",
        },
        "rows": result,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _catalog(
    root: Path,
    expected: dict[str, object],
    renamed_expected: dict[str, object],
) -> dict[str, object]:
    sf1 = json.loads(SF1_EXPECTED_SOURCE.read_text())
    return {
        "schema": 1,
        "kind": "spatialbench-q12-local-files",
        "sql": CANONICAL_SQL,
        "tables": {
            "trip": {
                "path": "trip.parquet",
                "format": "parquet",
                "geometry_encoding": {"t_pickuploc": "WKB"},
                "projected_columns": ["t_pickuploc", "t_tripkey"],
                "source_field_ids": {"t_pickuploc": 0, "t_tripkey": 2},
            },
            "building": {
                "path": "building.parquet",
                "format": "parquet",
                "geometry_encoding": {"b_boundary": "WKB"},
                "projected_columns": ["b_boundary"],
                "source_field_ids": {"b_boundary": 0},
            },
            "ride_log": {
                "path": "ride-log-renamed.parquet",
                "format": "parquet",
                "geometry_encoding": {"origin_blob": "WKB"},
                "projected_columns": ["origin_blob", "ride_ref"],
                "source_field_ids": {"origin_blob": 1, "ride_ref": 2},
            },
            "structure_dim": {
                "path": "structure-renamed.parquet",
                "format": "parquet",
                "geometry_encoding": {"footprint_blob": "WKB"},
                "projected_columns": ["footprint_blob"],
                "source_field_ids": {"footprint_blob": 1},
            },
        },
        "inputs": {
            "trip": {
                "row_count": expected["input_rows"]["trip"],
                "parquet_row_group_size": CANONICAL_TRIP_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(
                    expected["input_rows"]["trip"] / CANONICAL_TRIP_ROW_GROUP_SIZE
                ),
                "sha256": _sha256(root / "trip.parquet"),
            },
            "building": {
                "row_count": expected["input_rows"]["building"],
                "parquet_row_group_size": CANONICAL_BUILDING_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(
                    expected["input_rows"]["building"] / CANONICAL_BUILDING_ROW_GROUP_SIZE
                ),
                "sha256": _sha256(root / "building.parquet"),
            },
            "ride_log": {
                "row_count": expected["input_rows"]["trip"],
                "parquet_row_group_size": RENAMED_TRIP_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(
                    expected["input_rows"]["trip"] / RENAMED_TRIP_ROW_GROUP_SIZE
                ),
                "sha256": _sha256(root / "ride-log-renamed.parquet"),
            },
            "structure_dim": {
                "row_count": expected["input_rows"]["building"],
                "parquet_row_group_size": RENAMED_BUILDING_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(
                    expected["input_rows"]["building"] / RENAMED_BUILDING_ROW_GROUP_SIZE
                ),
                "sha256": _sha256(root / "structure-renamed.parquet"),
            },
        },
        "expected": {
            "path": "q12-expected.json",
            "sha256": _sha256(root / "q12-expected.json"),
            "row_count": expected["counts"]["final_rows"],
            "renamed_path": "renamed-q12-expected.json",
            "renamed_sha256": _sha256(root / "renamed-q12-expected.json"),
            "renamed_row_count": renamed_expected["counts"]["final_rows"],
        },
        "sf1_oracle": {
            "metadata_path": "../spatialbench-q12/sf1-expected.json",
            "row_count": sf1["row_count"],
            "canonical_tsv_sha256": sf1["canonical_tsv_sha256"],
        },
        "reference_semantics": {
            "knn": "five nearest target rows per valid left row; duplicate targets remain distinct",
            "null_empty": "NULL and typed-empty query or target geometry emits no KNN pair",
            "ties": "stable target source row is an internal tie break; tied fifth-neighbor distance leaves the observable average unchanged",
            "average": "Float64 AVG over the complete KNN bag for each trip key",
        },
        "parquet_layout": {
            "compression": "NONE",
            "data_page_size_bytes": 256,
            "write_batch_size": 8,
        },
    }


def _write_parquet(table: pa.Table, path: Path, row_group_size: int) -> None:
    pq.write_table(
        table,
        path,
        compression="NONE",
        version="2.6",
        use_dictionary=False,
        row_group_size=row_group_size,
        data_page_size=256,
        write_batch_size=8,
    )


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    trip = _canonical_trip_table()
    building = _canonical_building_table()
    expected = _oracle(trip, building)
    renamed_expected = _oracle(
        trip, building, k=RENAMED_K, limit=RENAMED_LIMIT
    )
    _write_parquet(trip, root / "trip.parquet", CANONICAL_TRIP_ROW_GROUP_SIZE)
    _write_parquet(
        building,
        root / "building.parquet",
        CANONICAL_BUILDING_ROW_GROUP_SIZE,
    )
    _write_parquet(
        _renamed_trip_table(),
        root / "ride-log-renamed.parquet",
        RENAMED_TRIP_ROW_GROUP_SIZE,
    )
    _write_parquet(
        _renamed_building_table(),
        root / "structure-renamed.parquet",
        RENAMED_BUILDING_ROW_GROUP_SIZE,
    )
    (root / "q12.sql").write_bytes(CANONICAL_SQL_BYTES)
    (root / "renamed-isolated-rides.sql").write_text(RENAMED_SQL)
    (root / "q12-expected.json").write_text(
        json.dumps(expected, indent=2, ensure_ascii=False) + "\n"
    )
    (root / "renamed-q12-expected.json").write_text(
        json.dumps(renamed_expected, indent=2, ensure_ascii=False) + "\n"
    )
    (root / "catalog.json").write_text(
        json.dumps(_catalog(root, expected, renamed_expected), indent=2, ensure_ascii=False) + "\n"
    )
    (root / "manifest.json").write_bytes(_manifest(root))


def _manifest(root: Path) -> bytes:
    derived_from = {f"{FIXTURE}/{name}": oracle_manifest.digest((root / name).read_bytes()) for name in INPUTS}
    return oracle_manifest.seal(root, {"generator": GENERATOR, "derived_from": derived_from}, sorted(STORED))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _assert_table(actual: pa.Table, expected: pa.Table, subject: str) -> None:
    _require(actual.equals(expected, check_metadata=True), f"{subject} values or schema differ")


def validate(root: Path) -> None:
    _require(
        hashlib.sha256(CANONICAL_SQL_BYTES).hexdigest() == CANONICAL_SQL_SHA256,
        "canonical Q12 SQL bytes changed",
    )
    _require((root / "q12.sql").read_bytes() == CANONICAL_SQL_BYTES, "local Q12 SQL changed")
    _require(
        (root / "renamed-isolated-rides.sql").read_text() == RENAMED_SQL,
        "renamed Q12 SQL changed",
    )
    _require(".parquet" not in CANONICAL_SQL and ".parquet" not in RENAMED_SQL, "SQL contains a path")

    files = {
        "trip": ("trip.parquet", _canonical_trip_table(), 4),
        "building": ("building.parquet", _canonical_building_table(), 3),
        "ride_log": ("ride-log-renamed.parquet", _renamed_trip_table(), 4),
        "structure_dim": ("structure-renamed.parquet", _renamed_building_table(), 2),
    }
    for relation, (path, expected_table, row_groups) in files.items():
        parquet = pq.ParquetFile(root / path)
        _require(parquet.metadata.num_row_groups == row_groups, f"{relation} row-group count differs")
        metadata = parquet.schema_arrow.metadata
        _require(metadata is None or b"geo" not in metadata, f"{relation} must remain ordinary Parquet")
        _assert_table(parquet.read(), expected_table, relation)

    trip = files["trip"][1]
    building = files["building"][1]
    expected = _oracle(trip, building)
    renamed_expected = _oracle(
        trip, building, k=RENAMED_K, limit=RENAMED_LIMIT
    )
    _require(
        json.loads((root / "q12-expected.json").read_text()) == expected,
        "Q12 exact typed oracle differs",
    )
    _require(
        json.loads((root / "renamed-q12-expected.json").read_text())
        == renamed_expected,
        "renamed Q12 exact typed oracle differs",
    )
    _require(
        json.loads((root / "catalog.json").read_text())
        == _catalog(root, expected, renamed_expected),
        "Q12 catalog differs",
    )
    _require(expected["counts"] == {
        "valid_trip_rows": 106,
        "valid_target_rows": 8,
        "groups_before_limit": 105,
        "final_rows": 100,
    }, "Q12 row counts differ")
    cases = expected["observable_cases"]
    _require(cases["cutoff_tie"]["member_tripkeys"] == sorted(BOUNDARY_KEYS), "cutoff tie differs")
    _require(cases["cutoff_tie"]["included_tripkeys"] == [100], "cutoff inclusion differs")
    _require(cases["cutoff_tie"]["excluded_tripkeys"] == [200, 300, 400, 500, 600], "cutoff exclusion differs")
    _require(cases["duplicate_trip_group"]["knn_pair_count"] == 10, "left bag was deduplicated")
    _require(cases["fifth_neighbor_tie_selected_count"] == 2, "fifth-neighbor tie differs")
    _require(renamed_expected["k"] == 3, "renamed Q12 K differs")
    _require(renamed_expected["limit"] == 37, "renamed Q12 limit differs")
    _require(
        renamed_expected["counts"]["final_rows"] == 37,
        "renamed Q12 final rows differ",
    )
    _require((root / "manifest.json").read_bytes() == _manifest(root), "manifest differs")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "check"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode == "generate":
        generate(args.root)
    else:
        validate(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
