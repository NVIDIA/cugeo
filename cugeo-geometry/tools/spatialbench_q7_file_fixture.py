#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check the local-file SpatialBench Q7 fixture using an independent model.

The Python model decodes input WKB and implements SQL planar metrics, null
propagation and ordering. No reference runs: manifests record derived_from
input hashes. generate PATH writes files/manifest; check PATH renders them
in memory and requires exact stored equality.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
import sys
from decimal import Decimal
from functools import cmp_to_key
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import oracle_manifest


CANONICAL_SQL = """-- Q7: Detect potential route detours by comparing reported vs. geometric distances
WITH trip_lengths AS (
   SELECT
       t.t_tripkey,
       t.t_distance AS reported_distance_m,
       ST_Length(
               ST_MakeLine(
                       ST_GeomFromWKB(t.t_pickuploc),
                       ST_GeomFromWKB(t.t_dropoffloc)
               )
       ) / 0.000009 AS line_distance_m -- 1 meter = 0.000009 degree
   FROM trip t
)
SELECT
   t.t_tripkey,
   t.reported_distance_m,
   t.line_distance_m,
   t.reported_distance_m / NULLIF(t.line_distance_m, 0) AS detour_ratio
FROM trip_lengths t
ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC
LIMIT 100 -- Return only the top 100 highest-detour trips (bounded result set)
"""
CANONICAL_SQL_BYTES = CANONICAL_SQL.encode("utf-8")
CANONICAL_SQL_SHA256 = "d6017214d434fc98592b16d07ee298a33e6a0c5a77dfcea1ef4a7c2925a8a7da"

RENAMED_SQL = """-- Isomorphic Q7 with unrelated names, physical order, and result order
WITH route_metrics AS (
   SELECT
       r.observed_m AS meter_reading,
       ST_Length(
               ST_MakeLine(
                       ST_GeomFromWKB(r.destination_blob),
                       ST_GeomFromWKB(r.origin_blob)
               )
       ) / 0.000009 AS direct_m,
       r.ride_identifier AS journey_id
   FROM journey r
)
SELECT
   m.direct_m,
   m.journey_id,
   m.meter_reading,
   m.meter_reading / NULLIF(m.direct_m, 0) AS stretch
FROM route_metrics m
ORDER BY stretch DESC NULLS LAST, meter_reading DESC, journey_id ASC
LIMIT 100
"""

LIMIT = 100
CANONICAL_ROWS = 128
CANONICAL_ROW_GROUP_SIZE = 17
RENAMED_ROWS = 17
RENAMED_ROW_GROUP_SIZE = 5
DECIMAL_TYPE = pa.decimal128(15, 5)
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'backends/cudf/tests/fixtures/stage_oracle'))
from pair_oracle_model import scaled_metric_error, ratio_error  # noqa: E402
FIXTURE = "crates/execution/tests/fixtures/spatialbench-q7-local-files"
GENERATOR = "tools/spatialbench_q7_file_fixture.py"
INPUTS = ("trip.parquet", "journey-renamed.parquet")
STORED = ("trip.parquet", "journey-renamed.parquet", "catalog.json", "q7.sql", "renamed-route-detours.sql",
          "q7-expected.json", "renamed-q7-expected.json")
SF1_SOURCE_CSV_SHA256 = "d9f813c416ba27c5fa78efb1f17b7bf669b3c80e7ee55fc28f9b020df606a2d1"
SF1_CANONICAL_TSV_SHA256 = "a61e6ae0db47267b3ae063b0e68fc5699b076ff313cfd6f93dfdd31d2d36c515"


def _point_wkb(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def _point_z_wkb(x: float, y: float, z: float) -> bytes:
    return struct.pack("<BIddd", 1, 1001, x, y, z)


def _empty_point_wkb() -> bytes:
    return _point_wkb(float("nan"), float("nan"))


def _postgis_length_2d(dx: float, dy: float) -> float:
    # The pinned SQL spatial extension 3.6.4 geometry ST_Length evaluates this exact sequential
    # binary64 expression; Python math.hypot has different rounding here.
    return math.sqrt(dx * dx + dy * dy)


def _canonical_logical_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    # The first 96 ratios are unique.  Two rows then tie on ratio and require
    # reported_distance_m DESC.  A six-row ratio/reported tie straddles LIMIT
    # and requires t_tripkey ASC.  The rest must be discarded globally.
    specs: list[tuple[int, float, float]] = []
    for rank in range(96):
        specs.append((10_000 + rank * 37, float(400 - rank), 10.0 + rank % 7))
    specs.extend([(900, 304.0, 20.0), (100, 304.0, 10.0)])
    specs.extend((key, 300.0, 12.0) for key in [600, 100, 500, 200, 400, 300])
    for rank in range(CANONICAL_ROWS - len(specs)):
        specs.append((20_000 + rank * 41, float(299 - rank), 8.0 + rank % 5))

    for logical_rank, (key, ratio, requested_line_m) in enumerate(specs):
        dx = requested_line_m * 0.000009
        # Use the same independent planar operation as the SQL oracle to establish the
        # exact stored reported value needed for deliberate ratio ties.
        line_m = _postgis_length_2d(dx, 0.0) / 0.000009
        reported = Decimal(str(ratio * line_m)).quantize(Decimal("0.00001"))
        rows.append(
            {
                "t_tripkey": key,
                "t_pickuploc": _point_wkb(0.0, 0.0),
                "t_dropoffloc": _point_wkb(dx, 0.0),
                "t_distance": reported,
                "unprojected_note": f"logical-rank-{logical_rank:03d}",
            }
        )
    return rows


def _canonical_rows() -> list[dict[str, object]]:
    rows = _canonical_logical_rows()
    # 53 is coprime with 128.  This spreads the global winners and cutoff tie
    # across all eight row groups instead of presenting pre-sorted input.
    return [rows[(physical_index * 53) % len(rows)] for physical_index in range(len(rows))]


def _canonical_table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("t_tripkey", pa.int64(), nullable=False),
            pa.field("t_pickuploc", pa.binary(), nullable=False),
            pa.field("t_dropoffloc", pa.binary(), nullable=False),
            pa.field("t_distance", DECIMAL_TYPE, nullable=False),
            pa.field("unprojected_note", pa.string(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(_canonical_rows(), schema=schema)


def _renamed_table() -> pa.Table:
    p = _point_wkb
    empty = _empty_point_wkb()
    rows = [
        # direct_m, key, meter_reading, ratio: diagonal 3-4-5 line.
        {"ignored_marker": "diagonal", "destination_blob": p(0.000027, 0.000036), "observed_m": Decimal("50.00000"), "ride_identifier": 50, "origin_blob": p(0.0, 0.0)},
        # ST_Length is 2D: the large, reversed Z displacement is ignored.
        {"ignored_marker": "z-ignored", "destination_blob": _point_z_wkb(0.000027, 0.000036, -5000.0), "observed_m": Decimal("45.00000"), "ride_identifier": 45, "origin_blob": _point_z_wkb(0.0, 0.0, 5000.0)},
        # Endpoint direction is reversed relative to the displacement.
        {"ignored_marker": "reversed-endpoints", "destination_blob": p(0.0, 0.0), "observed_m": Decimal("48.00000"), "ride_identifier": 40, "origin_blob": p(0.000054, 0.0)},
        # A true duplicate occurrence must not be deduplicated.
        {"ignored_marker": "reversed-endpoints-duplicate", "destination_blob": p(0.0, 0.0), "observed_m": Decimal("48.00000"), "ride_identifier": 40, "origin_blob": p(0.000054, 0.0)},
        {"ignored_marker": "ratio-four-key", "destination_blob": p(0.000045, 0.0), "observed_m": Decimal("20.00000"), "ride_identifier": 12, "origin_blob": p(0.0, 0.0)},
        {"ignored_marker": "ratio-four-null-key", "destination_blob": p(0.000045, 0.0), "observed_m": Decimal("20.00000"), "ride_identifier": None, "origin_blob": p(0.0, 0.0)},
        {"ignored_marker": "zero-reported", "destination_blob": p(0.000036, 0.0), "observed_m": Decimal("0.00000"), "ride_identifier": 30, "origin_blob": p(0.0, 0.0)},
        {"ignored_marker": "null-reported", "destination_blob": p(0.000018, 0.0), "observed_m": None, "ride_identifier": 4, "origin_blob": p(0.0, 0.0)},
        {"ignored_marker": "null-dropoff", "destination_blob": None, "observed_m": Decimal("25.00000"), "ride_identifier": 5, "origin_blob": p(0.0, 0.0)},
        {"ignored_marker": "null-pickup", "destination_blob": p(0.000018, 0.0), "observed_m": Decimal("25.00000"), "ride_identifier": 10, "origin_blob": None},
        {"ignored_marker": "zero-line-positive", "destination_blob": p(1.0, -2.0), "observed_m": Decimal("15.00000"), "ride_identifier": 7, "origin_blob": p(1.0, -2.0)},
        {"ignored_marker": "empty-plus-point", "destination_blob": p(2.0, 3.0), "observed_m": Decimal("14.00000"), "ride_identifier": 14, "origin_blob": empty},
        {"ignored_marker": "both-empty", "destination_blob": empty, "observed_m": Decimal("13.00000"), "ride_identifier": 13, "origin_blob": empty},
        {"ignored_marker": "signed-zero-endpoints", "destination_blob": p(0.0, -0.0), "observed_m": Decimal("12.00000"), "ride_identifier": 12, "origin_blob": p(-0.0, 0.0)},
        {"ignored_marker": "null-line-key", "destination_blob": None, "observed_m": Decimal("10.00000"), "ride_identifier": 9, "origin_blob": p(0.0, 0.0)},
        {"ignored_marker": "null-line-null-key", "destination_blob": p(0.0, 0.0), "observed_m": Decimal("10.00000"), "ride_identifier": None, "origin_blob": None},
        {"ignored_marker": "zero-line-zero-reported", "destination_blob": p(-3.0, 4.0), "observed_m": Decimal("0.00000"), "ride_identifier": 8, "origin_blob": p(-3.0, 4.0)},
    ]
    schema = pa.schema(
        [
            pa.field("ignored_marker", pa.string(), nullable=False),
            pa.field("destination_blob", pa.binary()),
            pa.field("observed_m", DECIMAL_TYPE),
            pa.field("ride_identifier", pa.int64()),
            pa.field("origin_blob", pa.binary()),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _decode_point(data: bytes) -> tuple[float, float] | None:
    _require(len(data) in (21, 29), "point WKB has an unexpected length")
    _require(data[0] in (0, 1), "invalid WKB byte order")
    endian = "<" if data[0] == 1 else ">"
    geometry_type, x, y = struct.unpack_from(f"{endian}Idd", data, 1)
    _require(geometry_type in (1, 1001), "fixture geometry is not a WKB point")
    _require(len(data) == (29 if geometry_type == 1001 else 21), "Point dimensionality differs")
    if math.isnan(x) and math.isnan(y):
        return None
    _require(math.isfinite(x) and math.isfinite(y), "partially non-finite Point")
    return x, y


def _float(value: float | None, error: float | None = None) -> dict[str, object] | None:
    if value is None:
        return None
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return {"decimal": repr(value), "ieee754_bits": f"{bits:016x}"} | ({} if error is None else {"absolute_error": error})


def _numeric(value: Decimal | None) -> dict[str, object] | None:
    if value is None:
        return None
    scaled = value.quantize(Decimal("0.00001"))
    return {"text": format(scaled, "f"), "precision": 15, "scale": 5}


def _compare_nullable(left: object, right: object, *, descending: bool, nulls_first: bool) -> int:
    if left is None or right is None:
        if left is right:
            return 0
        return -1 if (left is None) == nulls_first else 1
    comparison = (left > right) - (left < right)
    return -comparison if descending else comparison


def _compare_rows(left: dict[str, object], right: dict[str, object]) -> int:
    for field, descending, nulls_first in [
        ("ratio", True, False),
        # PostgreSQL defaults DESC to NULLS FIRST when not stated.
        ("reported", True, True),
        # PostgreSQL defaults ASC to NULLS LAST when not stated.
        ("key", False, False),
    ]:
        comparison = _compare_nullable(
            left[field], right[field], descending=descending, nulls_first=nulls_first
        )
        if comparison:
            return comparison
    return 0


def _oracle_rows(
    table: pa.Table,
    row_group_size: int,
    *,
    key_name: str,
    pickup_name: str,
    dropoff_name: str,
    reported_name: str,
    limit: int | None = LIMIT,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source_row, source in enumerate(table.to_pylist()):
        raw = None
        pickup = source[pickup_name]
        dropoff = source[dropoff_name]
        if pickup is None or dropoff is None:
            line = None
        else:
            decoded_pickup = _decode_point(pickup)
            decoded_dropoff = _decode_point(dropoff)
            if decoded_pickup is None or decoded_dropoff is None:
                # ST_MakeLine(Point EMPTY, Point) and the both-empty
                # form produce a valid zero-length line, not SQL NULL.
                raw = 0.0
                line = 0.0
            else:
                pickup_x, pickup_y = decoded_pickup
                dropoff_x, dropoff_y = decoded_dropoff
                raw = _postgis_length_2d(
                    dropoff_x - pickup_x, dropoff_y - pickup_y
                )
                line = raw / 0.000009
        reported = source[reported_name]
        ratio = (
            None
            if reported is None or line is None or line == 0.0
            else float(reported) / line
        )
        rows.append(
            {
                "source_row": source_row,
                "source_row_group": source_row // row_group_size,
                "case": source["unprojected_note"] if "unprojected_note" in source else source["ignored_marker"],
                "key": source[key_name],
                "reported": reported,
                "line": line,
                "ratio": ratio,
                "line_error": scaled_metric_error(raw, 0.000009),
                "ratio_error": ratio_error(None if reported is None else float(reported), line, scaled_metric_error(raw, 0.000009)),
            }
        )
    rows.sort(key=cmp_to_key(_compare_rows))
    return rows if limit is None else rows[:limit]


def _typed_rows(rows: list[dict[str, object]], *, renamed: bool) -> list[dict[str, object]]:
    typed = []
    for row in rows:
        common = {
            "source_row": row["source_row"],
            "source_row_group": row["source_row_group"],
            "case": row["case"],
        }
        if renamed:
            common.update(
                {
                    "direct_m": _float(row["line"], row["line_error"]),
                    "journey_id": row["key"],
                    "meter_reading": _numeric(row["reported"]),
                    "stretch": _float(row["ratio"], row["ratio_error"]),
                }
            )
        else:
            common.update(
                {
                    "t_tripkey": row["key"],
                    "reported_distance_m": _numeric(row["reported"]),
                    "line_distance_m": _float(row["line"], row["line_error"]),
                    "detour_ratio": _float(row["ratio"], row["ratio_error"]),
                }
            )
        typed.append(common)
    return typed


def _canonical_expected(table: pa.Table) -> dict[str, object]:
    rows = _oracle_rows(
        table,
        CANONICAL_ROW_GROUP_SIZE,
        key_name="t_tripkey",
        pickup_name="t_pickuploc",
        dropoff_name="t_dropoffloc",
        reported_name="t_distance",
    )
    selected_by_group = [0] * math.ceil(table.num_rows / CANONICAL_ROW_GROUP_SIZE)
    for row in rows:
        selected_by_group[row["source_row_group"]] += 1
    all_rows = _oracle_rows(
        table,
        CANONICAL_ROW_GROUP_SIZE,
        key_name="t_tripkey",
        pickup_name="t_pickuploc",
        dropoff_name="t_dropoffloc",
        reported_name="t_distance",
        limit=None,
    )
    cutoff = rows[-1]
    tied = [
        row
        for row in all_rows
        if row["ratio"] == cutoff["ratio"] and row["reported"] == cutoff["reported"]
    ]
    return {
        "schema": 1,
        "oracle": "independent WKB decode plus PostGIS planar length, SQL NULLIF/division, and PostgreSQL ordering semantics",
        "result_schema": [
            {"name": "t_tripkey", "type": "int64", "nullable": False},
            {"name": "reported_distance_m", "type": "numeric(15,5)", "nullable": False},
            {"name": "line_distance_m", "type": "float64", "nullable": False},
            {"name": "detour_ratio", "type": "float64", "nullable": True},
        ],
        "input_row_count": table.num_rows,
        "row_count": len(rows),
        "limit": LIMIT,
        "limit_truncated": True,
        "order_by": [
            "detour_ratio DESC NULLS LAST",
            "reported_distance_m DESC NULLS FIRST (PostgreSQL default)",
            "t_tripkey ASC NULLS LAST (PostgreSQL default)",
        ],
        "selected_rows_per_source_row_group": selected_by_group,
        "cutoff_tie": {
            "detour_ratio": _float(cutoff["ratio"]),
            "reported_distance_m": _numeric(cutoff["reported"]),
            "member_tripkeys": sorted(row["key"] for row in tied),
            "included_tripkeys": sorted(row["key"] for row in tied if row in rows),
            "excluded_tripkeys": sorted(row["key"] for row in tied if row not in rows),
        },
        "rows": _typed_rows(rows, renamed=False),
        "omitted_rows": _typed_rows(all_rows[len(rows):], renamed=False),
    }


def _renamed_expected(table: pa.Table) -> dict[str, object]:
    rows = _oracle_rows(
        table,
        RENAMED_ROW_GROUP_SIZE,
        key_name="ride_identifier",
        pickup_name="origin_blob",
        dropoff_name="destination_blob",
        reported_name="observed_m",
    )
    selected_by_group = [0] * math.ceil(table.num_rows / RENAMED_ROW_GROUP_SIZE)
    for row in rows:
        selected_by_group[row["source_row_group"]] += 1
    return {
        "schema": 1,
        "oracle": "independent WKB decode plus PostGIS planar length, SQL NULLIF/division, and PostgreSQL ordering semantics",
        "result_schema": [
            {"name": "direct_m", "type": "float64", "nullable": True},
            {"name": "journey_id", "type": "int64", "nullable": True},
            {"name": "meter_reading", "type": "numeric(15,5)", "nullable": True},
            {"name": "stretch", "type": "float64", "nullable": True},
        ],
        "input_row_count": table.num_rows,
        "row_count": len(rows),
        "limit": LIMIT,
        "limit_truncated": False,
        "order_by": [
            "stretch DESC NULLS LAST",
            "meter_reading DESC NULLS FIRST (PostgreSQL default)",
            "journey_id ASC NULLS LAST (PostgreSQL default)",
        ],
        "selected_rows_per_source_row_group": selected_by_group,
        "observable_cases": [row["case"] for row in rows],
        "rows": _typed_rows(rows, renamed=True),
        "omitted_rows": [],
    }


def _catalog(canonical: pa.Table, renamed: pa.Table) -> dict[str, object]:
    return {
        "schema": 1,
        "kind": "spatialbench-q7-local-files",
        "sql": CANONICAL_SQL,
        "tables": {
            "trip": {
                "path": "trip.parquet",
                "format": "parquet",
                "geometry_encoding": {"t_pickuploc": "WKB", "t_dropoffloc": "WKB"},
                "projected_columns": ["t_tripkey", "t_distance", "t_pickuploc", "t_dropoffloc"],
            },
            "journey": {
                "path": "journey-renamed.parquet",
                "format": "parquet",
                "geometry_encoding": {"origin_blob": "WKB", "destination_blob": "WKB"},
                "projected_columns": ["ride_identifier", "observed_m", "origin_blob", "destination_blob"],
            },
        },
        "inputs": {
            "trip": {
                "role": "global/page TopK, cross-row-group merge, reported/key tie-breaks, and cutoff",
                "row_count": canonical.num_rows,
                "parquet_row_group_size": CANONICAL_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(canonical.num_rows / CANONICAL_ROW_GROUP_SIZE),
                "physical_schema": [
                    {"name": field.name, "type": str(field.type), "nullable": field.nullable}
                    for field in canonical.schema
                ],
            },
            "journey": {
                "role": "fully renamed/reordered under-limit nullable semantics",
                "row_count": renamed.num_rows,
                "parquet_row_group_size": RENAMED_ROW_GROUP_SIZE,
                "parquet_row_group_count": math.ceil(renamed.num_rows / RENAMED_ROW_GROUP_SIZE),
                "cases": [
                    "zero-line retention", "NULL pickup", "NULL dropoff", "NULL reported",
                    "NULL key", "ratio NULLS LAST", "reported DESC default NULLS FIRST",
                    "key ASC default NULLS LAST", "Point EMPTY", "signed zero", "2D length ignores Z",
                    "diagonal", "reversed endpoints", "zero reported", "duplicate occurrences",
                ],
            },
        },
        "parquet_layout": {"data_page_size_bytes": 256, "write_batch_size": 8},
        "reference_semantics": {
            "length": "PostGIS geometry ST_Length is 2D; Point Z ordinates do not contribute",
            "empty": "ST_MakeLine(Point EMPTY, Point) and the both-empty form yield a valid zero-length line",
            "zero": "NULLIF compares both signed zero encodings equal to numeric zero, so division yields NULL",
            "srid": "absent SRIDs are compatible; mixed present SRIDs are an error and are intentionally outside these successful fixtures",
            "duplicates": "duplicate input occurrences are retained",
        },
        "expected": {
            "canonical": {"path": "q7-expected.json", "row_count": LIMIT},
            "renamed_under_limit": {"path": "renamed-q7-expected.json", "row_count": renamed.num_rows},
            "comparison": "exact validity, int64 values, Numeric text, and IEEE-754 binary64 bits",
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
    canonical = _canonical_table()
    renamed = _renamed_table()
    _write_parquet(canonical, root / "trip.parquet", CANONICAL_ROW_GROUP_SIZE)
    _write_parquet(renamed, root / "journey-renamed.parquet", RENAMED_ROW_GROUP_SIZE)
    (root / "catalog.json").write_text(json.dumps(_catalog(canonical, renamed), indent=2) + "\n")
    (root / "q7.sql").write_bytes(CANONICAL_SQL_BYTES)
    (root / "renamed-route-detours.sql").write_text(RENAMED_SQL)
    (root / "q7-expected.json").write_text(json.dumps(_canonical_expected(canonical), indent=2) + "\n")
    (root / "renamed-q7-expected.json").write_text(json.dumps(_renamed_expected(renamed), indent=2) + "\n")
    (root / "manifest.json").write_bytes(_manifest(root))


def _manifest(root: Path) -> bytes:
    derived_from = {f"{FIXTURE}/{name}": oracle_manifest.digest((root / name).read_bytes()) for name in INPUTS}
    return oracle_manifest.seal(root, {"generator": GENERATOR, "derived_from": derived_from}, sorted(STORED))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(root: Path) -> None:
    _require(hashlib.sha256(CANONICAL_SQL_BYTES).hexdigest() == CANONICAL_SQL_SHA256, "embedded canonical SQL bytes changed")
    canonical_expected = _canonical_table()
    renamed_expected = _renamed_table()
    _require(json.loads((root / "catalog.json").read_text()) == _catalog(canonical_expected, renamed_expected), "catalog differs")
    _require((root / "q7.sql").read_bytes() == CANONICAL_SQL_BYTES, "canonical SQL bytes changed")
    _require((root / "renamed-route-detours.sql").read_text() == RENAMED_SQL, "renamed SQL changed")
    _require(".parquet" not in CANONICAL_SQL and ".parquet" not in RENAMED_SQL, "SQL contains a path")

    canonical_file = pq.ParquetFile(root / "trip.parquet")
    renamed_file = pq.ParquetFile(root / "journey-renamed.parquet")
    _require(canonical_file.metadata.num_row_groups == 8, "canonical row-group count differs")
    _require(renamed_file.metadata.num_row_groups == 4, "renamed row-group count differs")
    _require([canonical_file.metadata.row_group(i).num_rows for i in range(8)] == [17, 17, 17, 17, 17, 17, 17, 9], "canonical row-group boundaries differ")
    _require([renamed_file.metadata.row_group(i).num_rows for i in range(4)] == [5, 5, 5, 2], "renamed row-group boundaries differ")
    for parquet_file in (canonical_file, renamed_file):
        metadata = parquet_file.schema_arrow.metadata
        _require(metadata is None or b"geo" not in metadata, "fixture must remain ordinary Parquet")
    canonical = canonical_file.read()
    renamed = renamed_file.read()
    _require(canonical.equals(canonical_expected, check_metadata=True), "canonical Parquet values differ")
    _require(renamed.equals(renamed_expected, check_metadata=True), "renamed Parquet values differ")
    _require(
        [(field.name, str(field.type), field.nullable) for field in canonical.schema]
        == [
            ("t_tripkey", "int64", False),
            ("t_pickuploc", "binary", False),
            ("t_dropoffloc", "binary", False),
            ("t_distance", "decimal128(15, 5)", False),
            ("unprojected_note", "string", False),
        ],
        "canonical Parquet physical schema/nullability differs",
    )

    answer = json.loads((root / "q7-expected.json").read_text())
    _require(answer == _canonical_expected(canonical), "canonical typed oracle differs")
    _require(
        [(field["type"], field["nullable"]) for field in answer["result_schema"]]
        == [
            ("int64", False),
            ("numeric(15,5)", False),
            ("float64", False),
            ("float64", True),
        ],
        "canonical compiled/result nullability contradicts its Parquet schema",
    )
    _require(answer["row_count"] == 100 and answer["input_row_count"] > 100, "canonical cutoff disappeared")
    _require(all(count > 0 for count in answer["selected_rows_per_source_row_group"]), "every row group must contribute")
    _require(answer["cutoff_tie"]["member_tripkeys"] == [100, 200, 300, 400, 500, 600], "cutoff tie differs")
    _require(answer["cutoff_tie"]["included_tripkeys"] == [100, 200], "cutoff inclusion differs")
    _require(answer["cutoff_tie"]["excluded_tripkeys"] == [300, 400, 500, 600], "cutoff exclusion differs")

    _require((root / "manifest.json").read_bytes() == _manifest(root), "manifest differs")

    renamed_answer = json.loads((root / "renamed-q7-expected.json").read_text())
    _require(renamed_answer == _renamed_expected(renamed), "renamed typed oracle differs")
    _require(not renamed_answer["limit_truncated"] and renamed_answer["row_count"] == RENAMED_ROWS, "under-limit retention differs")
    cases = set(renamed_answer["observable_cases"])
    _require(cases == {row["ignored_marker"] for row in renamed.to_pylist()}, "nullable case coverage differs")
    # Null-ratio ordering begins with the NULL reported row, followed by numeric
    # reports descending; equal numeric reports use key ASC with NULL last.
    ordered_cases = renamed_answer["observable_cases"]
    _require(ordered_cases[7:] == ["null-reported", "null-dropoff", "null-pickup", "zero-line-positive", "empty-plus-point", "both-empty", "signed-zero-endpoints", "null-line-key", "null-line-null-key", "zero-line-zero-reported"], "PostgreSQL null defaults differ")


def import_sf1(source: Path, output: Path) -> None:
    source_bytes = source.read_bytes()
    _require(hashlib.sha256(source_bytes).hexdigest() == SF1_SOURCE_CSV_SHA256, "Sedona Q7 SF1 CSV digest differs")
    with source.open(newline="") as stream:
        rows = list(csv.reader(stream))
    _require(len(rows) == 101, "Sedona Q7 SF1 CSV must have one header plus 100 rows")
    payload = "".join("\t".join(row) + "\n" for row in rows).encode("utf-8")
    _require(hashlib.sha256(payload).hexdigest() == SF1_CANONICAL_TSV_SHA256, "canonical Sedona Q7 SF1 TSV digest differs")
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
        print(f"SpatialBench Q7 SF1 oracle imported: {args.output}")
        return
    _require(args.output is None, "--output is only valid with import-sf1")
    if args.command == "generate":
        generate(args.path)
    validate(args.path)
    print(f"SpatialBench Q7 local-file fixture is valid: {args.path}")


if __name__ == "__main__":
    main()
