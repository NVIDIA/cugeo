#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check cudf-attributes/{values.parquet,postgis.json,manifest.json}.

Run with the benchmark group. Inputs reuse the device-export corpus;
additional values cover decimal widths, NaN and signed temporal ties. Expected
rows come from PostgreSQL and temporal ticks from exact rational rounding of
input ticks. `check_fixture` reads the fixture only (tools/oracle_manifest.py):
the reference identity, the sha256 of every stored file and of the capture SQL
against `capture_sql`, the column list, and the input's values against
`table`. Mismatches fail.
"""

from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import device_export_file_fixture as base
import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "crates/execution/tests/fixtures/cudf-attributes"


def table():
    source = base.table().drop(["bin", "geom", "dt"])
    source = source.rename_columns(["geometry" if n == "t" else n for n in source.column_names])
    source = source.append_column("day", base.table()["dt"].cast(pa.timestamp("s")))
    source = source.set_column(source.schema.get_field_index("f8"), "f8", pa.array(
        [0.0, -0.0, float("nan"), float("inf"), -float("inf"), -1e-308, 3.0, 3.0, 5.0, None]))
    source = source.append_column("d9", pa.array(
        [Decimal(x) if x is not None else None for x in
         ["9999999.99", "-9999999.99", "0", "0.01", "-0.01", "1", "2", "2", "3", None]],
        type=pa.decimal128(9, 2)))
    source = source.append_column("d38", pa.array(
        [Decimal(x) if x is not None else None for x in
         ["999999999999999999999999999999999999.99",
          "-999999999999999999999999999999999999.99", "0", "0.01", "-0.01",
          "1", "2", "2", "3", None]], type=pa.decimal128(38, 2)))
    for kind in (pa.timestamp, pa.duration):
        for unit in ("s", "ms", "us", "ns"):
            name = ("stamp_" if kind is pa.timestamp else "span_") + unit
            source = source.append_column(name, pa.array(
                [-2501, -2500, -1500, -500, 500, 1500, 2500, 2501, 0, None], type=kind(unit)))
    return source


def sql_value(value, dtype):
    if value is None:
        return "NULL"
    if pa.types.is_boolean(dtype):
        return "TRUE" if value else "FALSE"
    text = str(value).replace("'", "''")
    return "'" + text + "'"


def manifest_sets():
    return {DEST: {"columns": table().column_names}}


def read_table():
    # Parquet stores second timestamps as milliseconds; the corpus declares
    # the producer's input units, and this exact cast restores them.
    return pq.read_table(DEST / "values.parquet").cast(table().schema, safe=True)


def capture_sql(source) -> str:
    """The one capture script: create and fill `attrs` from `source`,
    then select its column types and its rows as JSON."""
    declarations, columns, projected = [], [], []
    for field, column in zip(source.schema, source.columns):
        dtype, name = field.type, field.name
        if pa.types.is_timestamp(dtype) or pa.types.is_duration(dtype):
            values = column.cast(pa.int64()).to_pylist()
            unit = dtype.unit
            values = [None if x is None else x * 1000 if unit == "s" else
                      round(Fraction(x, 1000)) if unit == "ns" else x for x in values]
            sql_type = "timestamp without time zone" if pa.types.is_timestamp(dtype) else "interval"
        else:
            values = column.to_pylist()
            if pa.types.is_decimal(dtype):
                sql_type = f"numeric({dtype.precision},{dtype.scale})"
            else:
                sql_type = {"int64": "bigint", "int32": "integer", "bool": "boolean",
                            "double": "double precision", "string": "text"}[str(dtype)]
        declarations.append(f'"{name}" {sql_type}')
        cells = [sql_value(v, dtype) for v in values]
        if pa.types.is_timestamp(dtype) or pa.types.is_duration(dtype):
            unit = "millisecond" if dtype.unit in ("s", "ms") else "microsecond"
            origin = "TIMESTAMP 'epoch' + " if pa.types.is_timestamp(dtype) else ""
            cells = ["NULL" if v is None else f"{origin}{v} * INTERVAL '1 {unit}'" for v in values]
        columns.append(cells)
        expression = f'"{name}"'
        if pa.types.is_timestamp(dtype) or pa.types.is_duration(dtype):
            scale = 1000 if dtype.unit in ("s", "ms") else 1_000_000
            expression = f"(EXTRACT(epoch FROM {expression}) * {scale})::bigint"
        elif pa.types.is_floating(dtype):
            expression = f"CASE WHEN {expression} IS NULL THEN NULL WHEN {expression} = 'NaN'::float8 " \
                         f"THEN 'nan' ELSE encode(float8send({expression}), 'hex') END"
        elif pa.types.is_decimal(dtype):
            expression += "::text"
        projected.append(expression)
    rows = ",".join("(" + ",".join(row) + ")" for row in zip(*columns))
    return ("CREATE TABLE attrs (" + ",".join(declarations) + "); INSERT INTO attrs VALUES " +
            rows + "; SELECT json_agg(json_build_object('name',attname,'type',format_type(atttypid,NULL),"
            "'declared',format_type(atttypid,atttypmod)) ORDER BY attnum) FROM pg_attribute "
            "WHERE attrelid='attrs'::regclass AND attnum>0 AND NOT attisdropped; "
            "SELECT json_agg(r) FROM (SELECT json_build_array(" +
            ",".join(projected) + ") AS r FROM attrs ORDER BY id) q;")


def _fields():
    return {"generator": "tools/cudf_attribute_file_fixture.py", "columns": table().column_names}


def check_fixture():
    manifest = json.loads((DEST / "manifest.json").read_text())
    manifest_cases.check(DEST / "manifest.json", manifest_sets()[DEST])
    oracle_manifest.check(DEST, manifest, fields=_fields(), capture=capture_sql(table()))
    oracle_manifest.check_table("values.parquet", read_table(), table())
    print(f"{DEST.name}: ok")
