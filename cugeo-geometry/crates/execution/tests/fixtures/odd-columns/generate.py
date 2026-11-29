# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a zone table whose extra columns have no canonical type.

Run from the project root with `uv run --group benchmark python <this file>`.
The rows and first three columns are exactly
`spatialbench-streamed-top-k/zone.parquet`. The added columns are a
GeoParquet GeoArrow `point` geometry, a UTC-adjusted timestamp, a nanosecond
timestamp, a list and a DECIMAL(30,2). Schema discovery must register the
geometry, the UTC-adjusted timestamp and the list as opaque so a query that
never references them runs unchanged; the decimal is a canonical
Decimal.
"""

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "spatialbench-streamed-top-k" / "zone.parquet"


def main() -> None:
    zone = pq.read_table(SOURCE)
    rows = zone.num_rows
    centroid = pa.array(
        [{"x": float(index), "y": float(-index)} for index in range(rows)],
        type=pa.struct([("x", pa.float64()), ("y", pa.float64())]),
    )
    moment = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    table = (
        zone.append_column("z_centroid", centroid)
        .append_column(
            "z_seen_utc", pa.array([moment] * rows, type=pa.timestamp("us", tz="UTC"))
        )
        .append_column(
            "z_seen_ns",
            pa.array([moment.replace(tzinfo=None)] * rows, type=pa.timestamp("ns")),
        )
        .append_column("z_tags", pa.array([["a", "b"]] * rows, type=pa.list_(pa.string())))
        .append_column(
            "z_amount",
            pa.array([Decimal("1234567890123456789012.34")] * rows, type=pa.decimal128(30, 2)),
        )
    )
    geo = {
        "version": "1.1.0",
        "primary_column": "z_boundary",
        "columns": {
            "z_boundary": {"encoding": "WKB", "geometry_types": ["Polygon"]},
            "z_centroid": {"encoding": "point", "geometry_types": ["Point"]},
        },
    }
    metadata = dict(table.schema.metadata or {})
    metadata[b"geo"] = json.dumps(geo, separators=(",", ":")).encode()
    pq.write_table(table.replace_schema_metadata(metadata), HERE / "zone.parquet")


if __name__ == "__main__":
    main()
