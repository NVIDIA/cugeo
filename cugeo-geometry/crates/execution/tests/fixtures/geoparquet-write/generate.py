# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate small sources for the GeoParquet write admission tests.

Run from the project root with `uv run --group benchmark python <this file>`.

Every file holds `id` (int64) and `geom` (binary WKB Points, one NULL row):

- `plain-xy.parquet`: plain binary (no `geo` footer), XY rows only. Admitted;
  plain binary carries no CRS information, so the output declares
  `"crs": null`.
- `plain-z.parquet`: plain binary with one ISO Point Z row among XY rows.
  Admitted; the Z row is written as ISO Point Z WKB and geometry_types names
  `Point` and `Point Z`.
- `geo-crs-null.parquet`: GeoParquet with `"crs": null`, XY. Admitted; the
  output keeps `"crs": null`.
- `geo-z.parquet`: GeoParquet declaring `["Point Z"]`. Admitted, Z kept.
- `plain-multi-z.parquet`: plain binary with an ISO MultiPoint Z row, an ISO
  MultiLineString Z row and a NULL row. Admitted; both families keep one
  part per point or line and their Z.
- `plain-m.parquet`: plain binary with one ISO Point M row among XY rows. The
  plan cannot see it; the native header scan refuses it, because GeoParquet
  1.1 cannot express M.
- `geo-zm.parquet`: GeoParquet declaring `["Point ZM"]`. Refused by the plan.
- `geo-spherical.parquet`: GeoParquet with `"edges": "spherical"`. Refused by
  the plan.
"""

import json
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def point(x, y, z=None, m=None):
    if z is None and m is None:
        return struct.pack("<BIdd", 1, 1, x, y)
    if m is None:
        return struct.pack("<BIddd", 1, 1001, x, y, z)
    if z is None:
        return struct.pack("<BIddd", 1, 2001, x, y, m)
    return struct.pack("<BIdddd", 1, 3001, x, y, z, m)


def multipoint_z(points):
    body = b"".join(struct.pack("<BIddd", 1, 1001, *p) for p in points)
    return struct.pack("<BII", 1, 1004, len(points)) + body


def multilinestring_z(lines):
    body = b"".join(
        struct.pack("<BII", 1, 1002, len(line))
        + b"".join(struct.pack("<ddd", *p) for p in line)
        for line in lines
    )
    return struct.pack("<BII", 1, 1005, len(lines)) + body


def write(name, rows, column=None):
    table = pa.table(
        {
            "id": pa.array(range(len(rows)), pa.int64()),
            "geom": pa.array(rows, pa.binary()),
        }
    )
    if column is not None:
        geo = {"version": "1.1.0", "primary_column": "geom",
               "columns": {"geom": {"encoding": "WKB", **column}}}
        table = table.replace_schema_metadata({"geo": json.dumps(geo)})
    pq.write_table(table, HERE / name, compression="NONE")


xy = [point(1.0, 2.0), None, point(3.0, 4.0), point(-5.5, 6.25)]
write("plain-xy.parquet", xy)
write("plain-z.parquet", [point(1.0, 2.0), point(3.0, 4.0, 9.0), None])
write("geo-crs-null.parquet", xy, {"geometry_types": ["Point"], "crs": None})
write("geo-z.parquet", [point(1.0, 2.0, 3.0)], {"geometry_types": ["Point Z"]})
write("plain-multi-z.parquet", [
    multipoint_z([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]),
    multilinestring_z([[(0.0, 0.0, 1.0), (1.0, 1.0, 2.0)]]),
    None,
])
write("plain-m.parquet", [point(1.0, 2.0), point(3.0, 4.0, m=7.0), None])
write("geo-zm.parquet", [point(1.0, 2.0, 3.0, 4.0)], {"geometry_types": ["Point ZM"]})
write("geo-spherical.parquet", xy, {"geometry_types": ["Point"], "edges": "spherical"})
