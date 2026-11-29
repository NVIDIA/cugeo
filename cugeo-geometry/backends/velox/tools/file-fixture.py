#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent Parquet fixture bytes; no SDK or adapter result oracle."""
import argparse
import json
from pathlib import Path
import struct
import pyarrow as pa
import pyarrow.parquet as pq


def point(x, y=1.0):
    return struct.pack("<BIdd", 1, 1, x, y)


def rectangle(lo, hi):
    return struct.pack("<BIII", 1, 3, 1, 5) + b"".join(
        struct.pack("<dd", x, y)
        for x, y in [(lo, 0), (hi, 0), (hi, 4), (lo, 4), (lo, 0)]
    )


def write(path, columns, geometries):
    table = pa.table(columns)
    geo = {"version": "1.1.0", "primary_column": next(iter(geometries)), "columns": {
        name: {"encoding": "WKB", "geometry_types": [family], "crs": None,
               "edges": "planar"} for name, family in geometries.items()}}
    table = table.replace_schema_metadata({"geo": json.dumps(geo).encode()})
    # Explicit footer keys survive disabling Arrow's encoded schema metadata.
    with pq.ParquetWriter(path, table.schema, compression="NONE", store_schema=False) as writer:
        writer.add_key_value_metadata({"geo": json.dumps(geo)})
        writer.write_table(table, row_group_size=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "points.parquet", {
        "unused": pa.array([b"malformed excluded column"] * 7, pa.binary()),
        "blob": pa.array([point(x) if x is not None else None for x in [1, 3, 5.5, 7, 0, None, 3]], pa.binary()),
        "key": pa.array([9007199254740993, 3, 5, 7, 0, 99, 3], pa.int64()),
        "note": pa.array(["P", None, "P", "P", "P", "P", "P"], pa.string()),
        "occurrence": pa.array(range(7), pa.int32()),
    }, {"blob": "Point"})
    write(args.output / "regions.parquet", {
        "blob": pa.array([rectangle(0, 4), rectangle(2, 6)], pa.binary()),
        "key": pa.array([41, 42], pa.int64()),
        "note": pa.array(["A", None], pa.string()),
    }, {"blob": "Polygon"})


if __name__ == "__main__":
    main()
