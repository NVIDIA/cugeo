# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate GeoParquet 1.1 twins of the canonical Q1 local-file trip table.

Owns crates/execution/tests/fixtures/geoparquet-bbox-prune/. Runs no
reference. Run from the project root with
`uv run --group benchmark python tools/geoparquet_bbox_prune_fixture.py`.

Both files hold the rows of `spatialbench-q1-local-files/trip.parquet` plus
51 trips picked up far outside the Q1 radius (around (-100, 40)), which Q1's
exact DWithin rejects, so the canonical `q1-expected.json` oracle applies
unchanged. Rows are sorted by pickup longitude (NULL and empty geometries
first) and written as row groups of at most 17 rows, so row groups occupy
disjoint longitude ranges and the last three hold only the far trips:

- `trip-covered.parquet` declares `t_pickuploc` as a WKB GeoParquet geometry with
  a GeoParquet 1.1 covering: a `t_bbox` struct of float64 xmin/ymin/xmax/ymax
  with Parquet row-group statistics. The Q1 DWithin envelope excludes the far
  row groups. Declared ISO WKB assures SRID 0 for Binary decode, permitting
  the scanner to skip them.
- `trip-uncovered.parquet` is identical but declares no covering, so nothing
  can be pruned.
- `trip-covered-uncompressed.parquet` is `trip-covered.parquet` with its pages
  written uncompressed instead of Snappy-compressed: the same rows, row groups,
  statistics and covering.
- `trip-corrupt-covered.parquet` and `trip-corrupt-uncovered.parquet` are the
  same twins with the WKB of the last (farthest east, far-only row group) trip
  truncated to a malformed 3-byte value; the covering keeps that row's bbox.
  The covered twin skips that row group; the uncovered twin raises the
  demanded decode error.

`manifest.json` (tools/oracle_manifest.py) names this generator, the SHA-256
of each file it writes and, as `derived_from`, the SHA-256 of the source table
it extends and of the canonical Q1 oracle
`spatialbench-q1-local-files/q1-expected.json` that applies to it unchanged; it
records no reference, since no reference ran.
"""

import hashlib
import json
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
HERE = PROJECT / "crates/execution/tests/fixtures/geoparquet-bbox-prune"
SOURCE = HERE.parent / "spatialbench-q1-local-files" / "trip.parquet"
ROW_GROUP_ROWS = 17


def point(wkb):
    if wkb is None:
        return None
    order = "<" if wkb[0] == 1 else ">"
    (kind,) = struct.unpack(order + "I", wkb[1:5])
    assert kind == 1 and len(wkb) == 21, "fixture rows are XY points"
    return struct.unpack(order + "dd", wkb[5:21])


def main() -> None:
    trip = pq.read_table(SOURCE)
    far = pa.table(
        {
            "t_tripkey": pa.array([90_000 + index for index in range(51)], pa.int64()),
            "t_pickuploc": pa.array(
                [struct.pack("<BIdd", 1, 1, -100.0 + 0.01 * index, 40.0) for index in range(51)],
                pa.binary(),
            ),
            "t_pickuptime": pa.array(
                [1_700_000_000_000 + index for index in range(51)], pa.timestamp("ms")
            ),
            "unprojected_note": pa.array(["far"] * 51, pa.string()),
        },
        schema=trip.schema,
    )
    trip = pa.concat_tables([trip, far])
    points = [point(value) for value in trip.column("t_pickuploc").to_pylist()]
    # NULL and empty (NaN) points have no bounding box and sort first.
    points = [None if value is None or value[0] != value[0] else value for value in points]
    order = sorted(
        range(trip.num_rows),
        key=lambda row: (points[row] is not None, points[row] or (0.0, 0.0), row),
    )
    trip = trip.take(pa.array(order))
    points = [points[row] for row in order]
    bbox = pa.array(
        [
            None if value is None else
            {"xmin": value[0], "ymin": value[1], "xmax": value[0], "ymax": value[1]}
            for value in points
        ],
        type=pa.struct([(name, pa.float64()) for name in ("xmin", "ymin", "xmax", "ymax")]),
    )
    covered = trip.append_column("t_bbox", bbox)
    last = trip.num_rows - 1
    assert trip.column("t_tripkey")[last].as_py() == 90_050, "last row is the easternmost far trip"
    wkb = trip.column("t_pickuploc").to_pylist()
    wkb[last] = b"\x01\x01\x00"
    index = trip.schema.get_field_index("t_pickuploc")
    corrupt_wkb = pa.array(wkb, pa.binary())
    corrupt = trip.set_column(index, trip.schema.field(index), corrupt_wkb)
    corrupt_covered = covered.set_column(index, covered.schema.field(index), corrupt_wkb)
    column = {"encoding": "WKB", "geometry_types": []}
    with_covering = dict(column, covering={
        "bbox": {key: ["t_bbox", key] for key in ("xmin", "ymin", "xmax", "ymax")}
    })
    written = []
    for name, table, geometry, compression in (
        ("trip-covered.parquet", covered, with_covering, "snappy"),
        ("trip-uncovered.parquet", trip, column, "snappy"),
        ("trip-corrupt-covered.parquet", corrupt_covered, with_covering, "snappy"),
        ("trip-corrupt-uncovered.parquet", corrupt, column, "snappy"),
        ("trip-covered-uncompressed.parquet", covered, with_covering, "none"),
    ):
        geo = {"version": "1.1.0", "primary_column": "t_pickuploc",
               "columns": {"t_pickuploc": geometry}}
        table = table.replace_schema_metadata({"geo": json.dumps(geo, sort_keys=True)})
        pq.write_table(table, HERE / name, row_group_size=ROW_GROUP_ROWS,
                       write_statistics=True, compression=compression)
        written.append(name)
    oracle = SOURCE.parent / "q1-expected.json"
    manifest = {
        "generator": relative(Path(__file__).resolve()),
        "derived_from": {relative(path): sha256(path) for path in (oracle, SOURCE)},
        "sha256": {name: sha256(HERE / name) for name in written},
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def relative(path: Path) -> str:
    return path.relative_to(PROJECT).as_posix()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
