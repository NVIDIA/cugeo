# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pilot capture utility: render the SQL that loaded fixed-schema WKB sources and captured typed
full-row SQL oracle answers, write answer Parquet, and compute answer digests.

`load_sql` and `stage_sql` render the SQL a pilot's capture sent, so a generator's check can digest
its capture SQL. The caller owns its SQL, case definitions and Arrow schema. Source scalars are
integers, finite doubles or text, NULL only in a nullable Arrow field; geometry is nullable WKB. Answer scalars are bigint, integer, boolean,
double precision, real or text; answers retain declared scalar and WKB types, NULLs, multiplicity
and sorted row order. Float answers keep the reference's IEEE 754 bits. Text travels hex-encoded
UTF-8, so any character, including separators and line breaks, round-trips.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq

import oracle_support


@dataclass(frozen=True)
class Source:
    name: str
    table: pa.Table
    columns: tuple[tuple[str, str], ...]


def _identifier(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError(f"invalid pilot SQL identifier {name!r}")
    return f'"{name}"'


def load_sql(sources: tuple[Source, ...]) -> str:
    """The script that replaces each named table with its typed scalar/WKB rows.

    ``columns`` lists SQL name and type for every Arrow field, in table order.
    """
    if not sources:
        raise ValueError("no pilot sources")
    if len({source.name for source in sources}) != len(sources):
        raise ValueError("duplicate pilot source name")
    statements = []
    for source in sources:
        table_name = _identifier(source.name)
        fields = source.table.schema
        if (not source.columns or len(fields) != len(source.columns) or
                [field.name for field in fields] != [name for name, _ in source.columns] or
                len({field.name for field in fields}) != len(fields) or
                source.columns[-1] != ("geometry", "bytea") or
                not pa.types.is_binary(fields[-1].type)):
            raise ValueError(f"{source.name}: source schema differs")
        for field, (_, kind) in zip(list(fields)[:-1], source.columns[:-1]):
            expected = {"bigint": pa.int64(), "integer": pa.int32(),
                        "double precision": pa.float64(), "text": pa.string()}.get(kind)
            if expected is None or field.type != expected:
                raise ValueError(f"{source.name}: source scalar schema differs")
        columns = ", ".join(f"{_identifier(name)} {kind}" for name, kind in source.columns)
        statements.append(f"DROP TABLE IF EXISTS {table_name}; CREATE TABLE {table_name} ({columns});")
        for row in source.table.to_pylist():
            values = []
            for field, (name, kind) in zip(fields, source.columns[:-1]):
                value = row[name]
                if value is None:
                    if not field.nullable:
                        raise ValueError(f"{source.name}: NULL in non-nullable source scalar {name}")
                    values.append("NULL")
                elif kind == "text":
                    if "\x00" in value:
                        raise ValueError(f"{source.name}: NUL source text")
                    values.append(oracle_support.literal(value))
                elif kind == "double precision":
                    if not math.isfinite(value):
                        raise ValueError(f"{source.name}: nonfinite source float")
                    values.append(f"{value!r}::double precision")
                else:
                    values.append(str(value))
            blob = row["geometry"]
            values.append("NULL" if blob is None else
                          f"decode({oracle_support.literal(blob.hex())},'hex')")
            statements.append(f"INSERT INTO {table_name} VALUES ({', '.join(values)});")
    return "\n".join(statements)


def _stage_commands(setup: str, view: str, fields: tuple[tuple[str, pa.DataType], ...],
                    pg_types: tuple[str, ...], schema: pa.Schema) -> tuple[str, str]:
    """The catalog query for the view's column types and its full-row query, each sent after
    ``setup`` in one session."""
    columns = [name for name, _ in fields]
    view_name = _identifier(view)
    expected_types = {pa.int64(): "bigint", pa.int32(): "integer", pa.bool_(): "boolean",
                      pa.float64(): "double precision", pa.float32(): "real", pa.string(): "text"}
    if (len(pg_types) != len(columns) + 1 or schema.names != [*columns, "geometry"] or
            len(set(schema.names)) != len(schema) or
            schema[-1].type != pa.binary() or
            any(field.type != kind or kind not in expected_types
                for field, (_, kind) in zip(list(schema)[:-1], fields)) or
            pg_types != tuple(expected_types[kind] for _, kind in fields) + ("geometry",)):
        raise ValueError(f"{view}: capture declaration differs")
    for name in columns:
        _identifier(name)
    exact = {pa.float64(): "encode(float8send({}), 'hex')", pa.float32(): "encode(float4send({}), 'hex')",
             pa.string(): "encode(convert_to({}, 'UTF8'), 'hex')"}
    projection = ", ".join((*(exact.get(kind, "{}").format(_identifier(name)) for name, kind in fields),
                             "encode(ST_AsBinary(geom), 'hex')"))
    return (f"SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
            f"WHERE attrelid = 'pg_temp.{view_name}'::regclass AND attnum > 0 ORDER BY attnum",
            f"SELECT {projection} FROM {view_name}")


def stage_sql(setup: str, view: str, fields: tuple[tuple[str, pa.DataType], ...],
              pg_types: tuple[str, ...], schema: pa.Schema) -> str:
    """The SQL that captured the typed rows of `view` after `setup`, in order."""
    types, rows = _stage_commands(setup, view, fields, pg_types, schema)
    return "\n".join((setup, types, setup, rows))


def parquet_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="NONE")
    return sink.getvalue().to_pybytes()


def answer_digest(tables: dict[str, pa.Table]) -> str:
    rows = []
    for name, table in sorted(tables.items()):
        encoded = [json.dumps({key: value.hex() if isinstance(value, bytes) else value
                               for key, value in row.items()}, sort_keys=True, separators=(",", ":"))
                   for row in table.to_pylist()]
        rows.append((name, sorted(encoded)))
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
