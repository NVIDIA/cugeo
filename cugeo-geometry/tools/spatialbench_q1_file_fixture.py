#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or validate the checked-in local-file SpatialBench Q1 fixture.

The fixture is ordinary Parquet with WKB Points because the unchanged query
explicitly calls ``ST_GeomFromWKB``.  The independent oracle decodes those WKB
values, evaluates planar point distance, performs the complete global ordering,
and only then applies LIMIT 100.

`generate` also writes `manifest.json` (tools/oracle_manifest.py): this generator, the
SHA-256 of every file it writes and, as `derived_from`, the SHA-256 of the input tables
the expected rows are computed from, named as the fixture under
crates/execution/tests/fixtures/spatialbench-q1-local-files/; it records no
reference, since no reference runs. `check` requires the manifest to equal the one the files give.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import oracle_manifest


CANONICAL_SQL = """-- Q1: Find trips starting within 50km of Sedona city center, ordered by distance
SELECT
   t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS pickup_lon, ST_Y(ST_GeomFromWKB(t.t_pickuploc)) AS pickup_lat, t.t_pickuptime,
   ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS distance_to_center
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45) -- 50km radius around Sedona center
ORDER BY distance_to_center ASC, t.t_tripkey ASC
LIMIT 100 -- Return only the 100 closest trips (bounded result set)
"""
CANONICAL_SQL_BYTES = CANONICAL_SQL.encode("utf-8")
CANONICAL_SQL_SHA256 = "c3e013d4a736b0c462c3bac7d5e0cd349f041b5a5cf2cd280f8f58bbc7e5e962"

RENAMED_SQL = """-- Isomorphic Q1 through unrelated relation, field, and output names
SELECT
   j.ride_key AS ride_id,
   ST_X(ST_GeomFromWKB(j.origin_wkb)) AS origin_x,
   ST_Y(ST_GeomFromWKB(j.origin_wkb)) AS origin_y,
   j.started_at AS departed_at,
   ST_Distance(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS center_gap
FROM journey j
WHERE ST_DWithin(
   ST_GeomFromWKB(j.origin_wkb),
   ST_GeomFromText('POINT (-111.7610 34.8697)'),
   0.45)
ORDER BY center_gap ASC, j.ride_key ASC
LIMIT 100
"""

CENTER = (-111.7610, 34.8697)
RADIUS = 0.45
LIMIT = 100
CANONICAL_QUALIFYING_ROWS = 126
CANONICAL_ROW_GROUP_SIZE = 17
FILTER_QUALIFYING_ROWS = 7
FILTER_ROW_GROUP_SIZE = 4
TIMESTAMP_TYPE = pa.timestamp("ms")
SF1_SOURCE_CSV_SHA256 = "fb8f71673cb229b36f8556f694cdb347bb8b848fa080c6204187bc4501b9b004"
SF1_CANONICAL_TSV_SHA256 = "41fcc135911f9a44cc9f88354f5266140620d98d9602c39686147925fa3f8741"


FIXTURE = "crates/execution/tests/fixtures/spatialbench-q1-local-files"
GENERATOR = "tools/spatialbench_q1_file_fixture.py"
INPUTS = ("trip.parquet", "journey-renamed.parquet")
STORED = INPUTS + ("catalog.json", "q1.sql", "renamed-nearest-trips.sql", "q1-expected.json", "renamed-q1-expected.json")


def _point_wkb(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _empty_point_wkb() -> bytes:
    return _point_wkb(float("nan"), float("nan"))


def _candidate_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    base = datetime(2024, 1, 1, 0, 0, 0)
    boundary_keys = [600, 100, 500, 200, 400, 300]
    for rank in range(CANONICAL_QUALIFYING_ROWS):
        if rank < 98:
            distance = (rank + 1) / 1000.0
            key = 10_000 + rank * 17
        elif rank < 104:
            distance = 0.2
            key = boundary_keys[rank - 98]
        else:
            distance = 0.22 + (rank - 104) * 0.005
            key = 20_000 + rank * 19
        rows.append(
            {
                "t_tripkey": key,
                "t_pickuploc": _point_wkb(CENTER[0] + distance, CENTER[1]),
                "t_pickuptime": base + timedelta(days=rank, milliseconds=rank * 37),
                "unprojected_note": f"qualifying-logical-rank-{rank:03d}",
            }
        )
    return rows


def _fixture_rows() -> list[dict[str, object]]:
    rows = _candidate_rows()
    rows.extend(
        [
            {
                "t_tripkey": 80_001,
                "t_pickuploc": None,
                "t_pickuptime": datetime(2030, 1, 1, 0, 0, 0, 1_000),
                "unprojected_note": "null-geometry",
            },
            {
                "t_tripkey": 80_002,
                "t_pickuploc": _empty_point_wkb(),
                "t_pickuptime": datetime(2030, 1, 1, 0, 0, 0, 2_000),
                "unprojected_note": "empty-point",
            },
            {
                "t_tripkey": 80_003,
                "t_pickuploc": _point_wkb(CENTER[0] + 0.450_000_1, CENTER[1]),
                "t_pickuptime": datetime(2030, 1, 1, 0, 0, 0, 3_000),
                "unprojected_note": "outside-radius",
            },
        ]
    )
    # 53 is coprime with 129.  This deterministic permutation places both the
    # best and rejected candidates throughout every Parquet row group.
    return [rows[(physical_index * 53) % len(rows)] for physical_index in range(len(rows))]


def _table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("t_tripkey", pa.int64(), nullable=False),
            pa.field("t_pickuploc", pa.binary()),
            pa.field("t_pickuptime", TIMESTAMP_TYPE, nullable=False),
            pa.field("unprojected_note", pa.string(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(_fixture_rows(), schema=schema)


def _under_limit_table() -> pa.Table:
    base = datetime(2031, 6, 1, 12, 0, 0)
    qualifying_specs = [
        (31, 0.03),
        (11, 0.01),
        (22, 0.02),
        (15, 0.02),
        (44, 0.04),
        (55, 0.05),
        (66, 0.06),
    ]
    qualifying = [
        {
            "t_tripkey": key,
            "t_pickuploc": _point_wkb(CENTER[0] + distance, CENTER[1]),
            "t_pickuptime": base + timedelta(days=index, milliseconds=index * 113),
            "unprojected_note": f"under-limit-qualifying-{index}",
        }
        for index, (key, distance) in enumerate(qualifying_specs)
    ]
    null_geometry = {
        "t_tripkey": 90_001,
        "t_pickuploc": None,
        "t_pickuptime": datetime(2032, 1, 1, 0, 0, 0, 1_000),
        "unprojected_note": "under-limit-null-geometry",
    }
    empty_point = {
        "t_tripkey": 90_002,
        "t_pickuploc": _empty_point_wkb(),
        "t_pickuptime": datetime(2032, 1, 1, 0, 0, 0, 2_000),
        "unprojected_note": "under-limit-empty-point",
    }
    outside_radius = {
        "t_tripkey": 90_003,
        "t_pickuploc": _point_wkb(CENTER[0] + 0.450_000_1, CENTER[1]),
        "t_pickuptime": datetime(2032, 1, 1, 0, 0, 0, 3_000),
        "unprojected_note": "under-limit-outside-radius",
    }
    # Each rejected row is interleaved before all seven valid rows are seen.
    # Since LIMIT 100 cannot truncate this ten-row input, admitting any rejected
    # row necessarily changes the exact seven-row public result.
    rows = [
        qualifying[4],
        null_geometry,
        qualifying[0],
        empty_point,
        qualifying[6],
        outside_radius,
        qualifying[2],
        qualifying[5],
        qualifying[1],
        qualifying[3],
    ]
    return pa.Table.from_pylist(rows, schema=_table().schema)


def _renamed_table(table: pa.Table) -> pa.Table:
    return table.rename_columns(["ride_key", "origin_wkb", "started_at", "ignored_marker"])


def _decode_point(data: bytes) -> tuple[float, float]:
    _require(len(data) == 21, "point WKB has an unexpected length")
    _require(data[0] in (0, 1), "invalid WKB byte order")
    endian = "<" if data[0] == 1 else ">"
    geometry_type, x, y = struct.unpack_from(f"{endian}Idd", data, 1)
    _require(geometry_type == 1, "fixture geometry is not a WKB point")
    return x, y


def _timestamp_milliseconds(value: datetime) -> int:
    delta = value - datetime(1970, 1, 1)
    microseconds = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    _require(microseconds % 1_000 == 0, "timestamp is not exactly millisecond-aligned")
    return microseconds // 1_000


def _float(value: float) -> dict[str, object]:
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return {
        "decimal": repr(value),
        "ieee754_bits": f"{bits:016x}",
    }


def _oracle_rows(table: pa.Table, row_group_size: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source_row, row in enumerate(table.to_pylist()):
        geometry = row["t_pickuploc"]
        if geometry is None:
            continue
        x, y = _decode_point(geometry)
        if math.isnan(x) and math.isnan(y):
            continue
        _require(math.isfinite(x) and math.isfinite(y), "partially non-finite Point")
        distance = math.hypot(x - CENTER[0], y - CENTER[1])
        if distance <= RADIUS:
            rows.append(
                {
                    "source_row": source_row,
                    "source_row_group": source_row // row_group_size,
                    "t_tripkey": row["t_tripkey"],
                    "pickup_lon": _float(x),
                    "pickup_lat": _float(y),
                    "t_pickuptime": {
                        "unix_epoch_milliseconds": _timestamp_milliseconds(row["t_pickuptime"]),
                        "iso8601": row["t_pickuptime"].isoformat(timespec="milliseconds"),
                    },
                    "distance_to_center": _float(distance),
                }
            )
    rows.sort(
        key=lambda row: (
            int(row["distance_to_center"]["ieee754_bits"], 16),
            row["t_tripkey"],
        )
    )
    return rows


def _result_schema() -> list[dict[str, object]]:
    return [
        {"name": "t_tripkey", "type": "int64", "nullable": False},
        {"name": "pickup_lon", "type": "float64", "nullable": True},
        {"name": "pickup_lat", "type": "float64", "nullable": True},
        {
            "name": "t_pickuptime",
            "type": "timestamp[ms]",
            "nullable": False,
        },
        {"name": "distance_to_center", "type": "float64", "nullable": True},
    ]


def _canonical_expected(table: pa.Table) -> dict[str, object]:
    qualifying = _oracle_rows(table, CANONICAL_ROW_GROUP_SIZE)
    rows = qualifying[:LIMIT]
    boundary_bits = rows[-1]["distance_to_center"]["ieee754_bits"]
    boundary = [
        row for row in qualifying if row["distance_to_center"]["ieee754_bits"] == boundary_bits
    ]
    selected_by_group = [0] * math.ceil(table.num_rows / CANONICAL_ROW_GROUP_SIZE)
    for row in rows:
        selected_by_group[row["source_row_group"]] += 1
    return {
        "schema": 1,
        "result_schema": _result_schema(),
        "input_row_count": table.num_rows,
        "qualifying_row_count": len(qualifying),
        "row_count": len(rows),
        "order_by": ["distance_to_center ASC", "t_tripkey ASC"],
        "selected_rows_per_source_row_group": selected_by_group,
        "cutoff_tie": {
            "distance": rows[-1]["distance_to_center"],
            "member_tripkeys": [row["t_tripkey"] for row in boundary],
            "included_tripkeys": [row["t_tripkey"] for row in boundary if row in rows],
            "excluded_tripkeys": [row["t_tripkey"] for row in boundary if row not in rows],
        },
        "rows": rows,
    }


def _filter_expected(table: pa.Table) -> dict[str, object]:
    rows = _oracle_rows(table, FILTER_ROW_GROUP_SIZE)
    selected_by_group = [0] * math.ceil(table.num_rows / FILTER_ROW_GROUP_SIZE)
    for row in rows:
        selected_by_group[row["source_row_group"]] += 1
    rejected = [
        {
            "source_row": source_row,
            "t_tripkey": row["t_tripkey"],
            "case": row["unprojected_note"].removeprefix("under-limit-"),
        }
        for source_row, row in enumerate(table.to_pylist())
        if row["unprojected_note"].startswith("under-limit-")
        and "qualifying" not in row["unprojected_note"]
    ]
    return {
        "schema": 1,
        "result_schema": _result_schema(),
        "input_row_count": table.num_rows,
        "qualifying_row_count": len(rows),
        "row_count": len(rows),
        "limit": LIMIT,
        "limit_truncated": False,
        "order_by": ["distance_to_center ASC", "t_tripkey ASC"],
        "selected_rows_per_source_row_group": selected_by_group,
        "rejected_inputs": rejected,
        "rows": rows,
    }


def _catalog(canonical: pa.Table, under_limit: pa.Table) -> dict[str, object]:
    canonical_expected = _canonical_expected(canonical)
    filter_expected = _filter_expected(under_limit)
    return {
        "schema": 1,
        "kind": "spatialbench-q1-local-files",
        "sql": CANONICAL_SQL,
        "tables": {
            "trip": {
                "path": "trip.parquet",
                "format": "parquet",
                "geometry_encoding": {"t_pickuploc": "WKB"},
                "projected_columns": ["t_tripkey", "t_pickuploc", "t_pickuptime"],
            },
            "journey": {
                "path": "journey-renamed.parquet",
                "format": "parquet",
                "geometry_encoding": {"origin_wkb": "WKB"},
                "projected_columns": ["ride_key", "origin_wkb", "started_at"],
            },
        },
        "inputs": {
            "trip": {
                "role": "global TopK, cross-row-group merge, and cutoff tiebreak",
                "row_count": canonical.num_rows,
                "qualifying_row_count": canonical_expected["qualifying_row_count"],
                "parquet_row_group_size": CANONICAL_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(
                    canonical.num_rows / CANONICAL_ROW_GROUP_SIZE
                ),
            },
            "journey": {
                "role": "under-limit spatial filtering",
                "row_count": under_limit.num_rows,
                "qualifying_row_count": filter_expected["qualifying_row_count"],
                "parquet_row_group_size": FILTER_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(
                    under_limit.num_rows / FILTER_ROW_GROUP_SIZE
                ),
                "excluded_cases": ["NULL geometry", "empty Point", "outside radius"],
            },
        },
        "parquet_layout": {
            "data_page_size_bytes": 256,
            "write_batch_size": 8,
        },
        "expected": {
            "canonical": {
                "path": "q1-expected.json",
                "row_count": LIMIT,
                "order_by": canonical_expected["order_by"],
            },
            "renamed_under_limit": {
                "path": "renamed-q1-expected.json",
                "row_count": filter_expected["row_count"],
                "order_by": filter_expected["order_by"],
            },
            "comparison": "exact IEEE-754 bits and signed Unix epoch milliseconds",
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
    canonical = _table()
    under_limit = _under_limit_table()
    _write_parquet(canonical, root / "trip.parquet", CANONICAL_ROW_GROUP_SIZE)
    _write_parquet(
        _renamed_table(under_limit),
        root / "journey-renamed.parquet",
        FILTER_ROW_GROUP_SIZE,
    )
    (root / "catalog.json").write_text(
        json.dumps(_catalog(canonical, under_limit), indent=2) + "\n"
    )
    (root / "q1.sql").write_bytes(CANONICAL_SQL_BYTES)
    (root / "renamed-nearest-trips.sql").write_text(RENAMED_SQL)
    (root / "q1-expected.json").write_text(
        json.dumps(_canonical_expected(canonical), indent=2, ensure_ascii=False) + "\n"
    )
    (root / "renamed-q1-expected.json").write_text(
        json.dumps(_filter_expected(under_limit), indent=2, ensure_ascii=False) + "\n"
    )
    (root / "manifest.json").write_bytes(_manifest(root))


def _manifest(root: Path) -> bytes:
    derived_from = {f"{FIXTURE}/{name}": oracle_manifest.digest((root / name).read_bytes()) for name in INPUTS}
    return oracle_manifest.seal(root, {"generator": GENERATOR, "derived_from": derived_from}, sorted(STORED))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(root: Path) -> None:
    _require(
        hashlib.sha256(CANONICAL_SQL_BYTES).hexdigest() == CANONICAL_SQL_SHA256,
        "embedded canonical SQL bytes changed",
    )
    catalog = json.loads((root / "catalog.json").read_text())
    _require(
        catalog == _catalog(_table(), _under_limit_table()),
        "catalog differs from the Q1 local-file contract",
    )
    _require((root / "q1.sql").read_bytes() == CANONICAL_SQL_BYTES, "canonical SQL bytes changed")
    _require(
        (root / "renamed-nearest-trips.sql").read_text() == RENAMED_SQL,
        "renamed SQL changed",
    )
    _require(".parquet" not in CANONICAL_SQL and ".parquet" not in RENAMED_SQL, "SQL contains a path")

    expected_table = _table()
    expected_under_limit = _under_limit_table()
    canonical_file = pq.ParquetFile(root / "trip.parquet")
    renamed_file = pq.ParquetFile(root / "journey-renamed.parquet")
    _require(canonical_file.metadata.num_row_groups == 8, "canonical row-group count differs")
    _require(renamed_file.metadata.num_row_groups == 3, "renamed row-group count differs")
    for parquet_file in (canonical_file, renamed_file):
        metadata = parquet_file.schema_arrow.metadata
        _require(metadata is None or b"geo" not in metadata, "fixture must remain ordinary Parquet")
    _require(
        [canonical_file.metadata.row_group(i).num_rows for i in range(8)]
        == [17, 17, 17, 17, 17, 17, 17, 10],
        "canonical row-group boundaries differ",
    )
    _require(
        [renamed_file.metadata.row_group(i).num_rows for i in range(3)] == [4, 4, 2],
        "renamed row-group boundaries differ",
    )
    canonical = canonical_file.read()
    renamed = renamed_file.read()
    _require(canonical.equals(expected_table, check_metadata=True), "trip values differ")
    _require(
        renamed.equals(_renamed_table(expected_under_limit), check_metadata=True),
        "journey values differ",
    )
    _require(canonical.num_rows == 129, "input row count differs")
    _require(canonical["t_pickuploc"].null_count == 1, "NULL geometry case differs")
    _require(canonical.schema.field("t_pickuptime").type == TIMESTAMP_TYPE, "timestamp type differs")

    answer = json.loads((root / "q1-expected.json").read_text())
    _require(answer == _canonical_expected(canonical), "Q1 exact typed answer differs")
    _require(
        answer["qualifying_row_count"] == CANONICAL_QUALIFYING_ROWS,
        "qualifying count differs",
    )
    _require(len(answer["rows"]) == LIMIT, "TopK result count differs")
    _require(
        all(count > 0 for count in answer["selected_rows_per_source_row_group"]),
        "every source row group must contribute to the global TopK",
    )
    tie = answer["cutoff_tie"]
    _require(tie["member_tripkeys"] == [100, 200, 300, 400, 500, 600], "cutoff tie differs")
    _require(tie["included_tripkeys"] == [100, 200], "cutoff inclusion differs")
    _require(tie["excluded_tripkeys"] == [300, 400, 500, 600], "cutoff exclusion differs")
    _require(answer["rows"][-1]["t_tripkey"] == 200, "tripkey cutoff tiebreak differs")

    filter_answer = json.loads((root / "renamed-q1-expected.json").read_text())
    _require(
        filter_answer == _filter_expected(expected_under_limit),
        "renamed Q1 filter answer differs",
    )
    _require(filter_answer["input_row_count"] == 10, "under-limit input count differs")
    _require(
        filter_answer["qualifying_row_count"] == FILTER_QUALIFYING_ROWS,
        "under-limit qualifying count differs",
    )
    _require(filter_answer["row_count"] == 7, "under-limit result count differs")
    _require(not filter_answer["limit_truncated"], "under-limit result became truncated")
    _require(
        [row["case"] for row in filter_answer["rejected_inputs"]]
        == ["null-geometry", "empty-point", "outside-radius"],
        "under-limit rejection cases differ",
    )
    _require((root / "manifest.json").read_bytes() == _manifest(root), "manifest differs")


def import_sf1(source: Path, output: Path) -> None:
    source_bytes = source.read_bytes()
    _require(
        hashlib.sha256(source_bytes).hexdigest() == SF1_SOURCE_CSV_SHA256,
        "Sedona Q1 SF1 CSV digest differs",
    )
    with source.open(newline="") as stream:
        rows = list(csv.reader(stream))
    _require(len(rows) == 95, "Sedona Q1 SF1 CSV must have one header plus 94 rows")
    payload = "".join("\t".join(row) + "\n" for row in rows).encode("utf-8")
    _require(
        hashlib.sha256(payload).hexdigest() == SF1_CANONICAL_TSV_SHA256,
        "canonical Sedona Q1 SF1 TSV digest differs",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "check", "import-sf1"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "import-sf1":
        _require(args.output is not None, "import-sf1 requires --output")
        import_sf1(args.path, args.output)
        print(f"SpatialBench Q1 SF1 oracle imported: {args.output}")
        return
    _require(args.output is None, "--output is only valid with import-sf1")
    if args.command == "generate":
        generate(args.path)
    validate(args.path)
    print(f"SpatialBench Q1 local-file fixture is valid: {args.path}")


if __name__ == "__main__":
    main()
