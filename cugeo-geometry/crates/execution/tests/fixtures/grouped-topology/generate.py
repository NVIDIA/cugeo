# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the caller-data files for the grouped topology live matrix.

Run from the project root with `uv run --group benchmark python <this file>`.
These are the rows `native_grouped_request_live.rs` bound in memory before
grouped requests moved to projected file sources (5dd847d): one point at
(1, 1) and one 2x2 square zone keyed 7. Geometries are raw little-endian WKB
in Binary columns and the key is a nullable Int64. `points.parquet` and
`zones.parquet` keep the original caller typing (nullable geometry);
`points-required.parquet` and `zones-required.parquet` hold the same rows with
required (non-nullable) geometry columns.
"""

import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def point(x: float, y: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, x, y)


def square(size: float) -> bytes:
    ring = ((0.0, 0.0), (size, 0.0), (size, size), (0.0, size), (0.0, 0.0))
    return struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(
        struct.pack("<dd", x, y) for x, y in ring
    )


def main() -> None:
    for suffix, nullable in (("", True), ("-required", False)):
        points = pa.table(
            [pa.array([point(1.0, 1.0)], type=pa.binary())],
            schema=pa.schema([pa.field("geom", pa.binary(), nullable=nullable)]),
        )
        zones = pa.table(
            [pa.array([square(2.0)], type=pa.binary()), pa.array([7], type=pa.int64())],
            schema=pa.schema(
                [
                    pa.field("geom", pa.binary(), nullable=nullable),
                    pa.field("key", pa.int64()),
                ]
            ),
        )
        pq.write_table(points, HERE / f"points{suffix}.parquet")
        pq.write_table(zones, HERE / f"zones{suffix}.parquet")


if __name__ == "__main__":
    main()
