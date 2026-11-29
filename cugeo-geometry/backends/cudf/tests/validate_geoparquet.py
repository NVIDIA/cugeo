#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate GeoParquet 1.1 files with pyarrow (independent of libcudf).

Checks, for every file argument: the `geo` footer shape (version, primary
column, per-column encoding, geometry_types against the GeoParquet 1.1 schema
pattern, crs as absent/null/PROJJSON object, bbox, edges, covering), that each
geometry column is Parquet binary holding well-formed ISO WKB whose family and
dimension appear in geometry_types, that each covering column is a root struct
of float64 xmin/ymin/xmax/ymax equal to the row's WKB bounds (null for NULL and
EMPTY rows), that the metadata bbox is the union of the row bounds, and that
every row group carries min/max statistics for the covering leaves.

Run: uv run python backends/cudf/tests/validate_geoparquet.py FILE...
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys

import pyarrow as pa
import pyarrow.parquet as pq

FAMILIES = {1: "Point", 2: "LineString", 3: "Polygon", 4: "MultiPoint",
            5: "MultiLineString", 6: "MultiPolygon", 7: "GeometryCollection"}
# Names observed WKB rows; the M/ZM forms can never satisfy GEOMETRY_TYPE.
SUFFIX = {0: "", 1: " Z", 2: " M", 3: " ZM"}
# GeoParquet 1.1 schema.json, columns.*.geometry_types.items.pattern.
GEOMETRY_TYPE = re.compile(r"^(GeometryCollection|(Multi)?(Point|LineString|Polygon))( Z)?$")


class Wkb:
    """Minimal ISO WKB reader returning (type name, xy bounds or None)."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.xs: list[float] = []
        self.ys: list[float] = []

    def u8(self) -> int:
        value = self.data[self.pos]
        self.pos += 1
        return value

    def u32(self, order: str) -> int:
        (value,) = struct.unpack_from(order + "I", self.data, self.pos)
        self.pos += 4
        return value

    def f64s(self, order: str, count: int) -> tuple[float, ...]:
        values = struct.unpack_from(order + "d" * count, self.data, self.pos)
        self.pos += 8 * count
        return values

    def geometry(self) -> tuple[int, int]:
        order = "<" if self.u8() == 1 else ">"
        code = self.u32(order)
        family, dimension = code % 1000, code // 1000
        if family not in FAMILIES or dimension > 3:
            raise ValueError(f"bad WKB type {code}")
        ordinates = 2 + (dimension in (1, 2)) + 2 * (dimension == 3)

        def point() -> None:
            values = self.f64s(order, ordinates)
            if not all(math.isnan(v) for v in values[:2]):
                self.xs.append(values[0])
                self.ys.append(values[1])

        def sequence() -> None:
            for _ in range(self.u32(order)):
                point()

        if family == 1:
            point()
        elif family == 2:
            sequence()
        elif family == 3:
            for _ in range(self.u32(order)):
                sequence()
        else:
            for _ in range(self.u32(order)):
                self.geometry()
        return family, dimension

    def parse(self) -> tuple[str, tuple[float, float, float, float] | None]:
        family, dimension = self.geometry()
        if self.pos != len(self.data):
            raise ValueError("trailing WKB bytes")
        name = FAMILIES[family] + SUFFIX[dimension]
        if not self.xs:
            return name, None
        return name, (min(self.xs), min(self.ys), max(self.xs), max(self.ys))


def fail(path: str, message: str) -> None:
    raise SystemExit(f"{path}: {message}")


def validate(path: str) -> None:
    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata
    geo_bytes = (parquet.schema_arrow.metadata or {}).get(b"geo")
    if geo_bytes is None:
        fail(path, "no geo metadata")
    geo = json.loads(geo_bytes)
    if geo.get("version") != "1.1.0":
        fail(path, f"version {geo.get('version')!r}")
    columns = geo.get("columns")
    if not isinstance(columns, dict) or not columns:
        fail(path, "columns must be a non-empty object")
    if geo.get("primary_column") not in columns:
        fail(path, "primary_column is not a geometry column")
    table = parquet.read()
    schema = table.schema
    for name, column in columns.items():
        if column.get("encoding") != "WKB":
            fail(path, f"{name}: encoding {column.get('encoding')!r}")
        if column.get("edges", "planar") != "planar":
            fail(path, f"{name}: edges")
        types = column.get("geometry_types")
        if not isinstance(types, list) or len(set(types)) != len(types):
            fail(path, f"{name}: geometry_types")
        for declared in types:
            if not isinstance(declared, str) or not GEOMETRY_TYPE.match(declared):
                fail(path, f"{name}: geometry_types entry {declared!r} violates the spec pattern")
        # Absent crs means OGC:CRS84; null means unknown; otherwise PROJJSON.
        if "crs" in column and column["crs"] is not None and not isinstance(column["crs"], dict):
            fail(path, f"{name}: crs {column['crs']!r} is neither null nor an object")
        field = schema.field(name)
        if not (pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type)):
            fail(path, f"{name}: Arrow type {field.type} is not binary")
        values = table.column(name).to_pylist()
        seen: set[str] = set()
        boxes: list[tuple[float, float, float, float] | None] = []
        for row, value in enumerate(values):
            if value is None:
                boxes.append(None)
                continue
            try:
                kind, box = Wkb(value).parse()
            except (ValueError, struct.error, IndexError) as error:
                fail(path, f"{name} row {row}: {error}")
            seen.add(kind)
            boxes.append(box)
        if types and not seen <= set(types):
            fail(path, f"{name}: WKB types {sorted(seen)} not declared in {types}")
        if seen != set(types):
            fail(path, f"{name}: declared {types}, observed {sorted(seen)}")
        present = [box for box in boxes if box is not None]
        if present:
            union = [min(b[0] for b in present), min(b[1] for b in present),
                     max(b[2] for b in present), max(b[3] for b in present)]
            if column.get("bbox") != union:
                fail(path, f"{name}: bbox {column.get('bbox')} != {union}")
        elif "bbox" in column:
            fail(path, f"{name}: bbox without a nonempty row")
        covering = column.get("covering")
        if covering is None:
            continue
        leaves = covering["bbox"]
        struct_name = leaves["xmin"][0]
        for key in ("xmin", "ymin", "xmax", "ymax"):
            if leaves[key] != [struct_name, key]:
                fail(path, f"{name}: covering leaf {key} = {leaves[key]}")
        struct_field = schema.field(struct_name)
        if not pa.types.is_struct(struct_field.type) or [
            (child.name, child.type) for child in struct_field.type
        ] != [(key, pa.float64()) for key in ("xmin", "ymin", "xmax", "ymax")]:
            fail(path, f"{struct_name}: covering type {struct_field.type}")
        rows = table.column(struct_name).to_pylist()
        for row, (box, cover) in enumerate(zip(boxes, rows)):
            expected = None if box is None else dict(zip(("xmin", "ymin", "xmax", "ymax"), box))
            if cover != expected:
                fail(path, f"{struct_name} row {row}: {cover} != {expected}")
        for group in range(metadata.num_row_groups):
            row_group = metadata.row_group(group)
            for index in range(row_group.num_columns):
                chunk = row_group.column(index)
                if chunk.path_in_schema.startswith(struct_name + "."):
                    stats = chunk.statistics
                    if stats is None or (chunk.num_values > stats.null_count and
                                         not stats.has_min_max):
                        fail(path, f"row group {group} {chunk.path_in_schema}: no statistics")
    crs = {name: ("omitted" if "crs" not in column else
                  "null" if column["crs"] is None else "object")
           for name, column in columns.items()}
    print(f"{path}: ok ({metadata.num_rows} rows, {metadata.num_row_groups} row groups, "
          f"crs {crs})")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for path in sys.argv[1:]:
        validate(path)


if __name__ == "__main__":
    main()
