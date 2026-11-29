#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generates ARROW:schema value pairs and pyarrow's verdict on each.

Run from cugeo-geometry/ with `uv run --group benchmark python <this file>`;
`--check` fails unless `pairs.inc` is the generator's output.

A value is what a Parquet footer's ARROW:schema holds: base64 of the Arrow
IPC Schema message pyarrow serializes for a schema, which is what
`pq.write_table` stores. Each pair's `equal` is pyarrow's verdict:
`pa.ipc.read_schema` decodes both values and `Schema.equals` compares them
with their metadata. The pairs differ in one type parameter, nullability,
name, child, dictionary encoding or metadata entry each, or only in bytes
pyarrow does not compare (metadata order, bytes after the message). Values
pyarrow cannot write, an unknown type tag, an interval unit other than
MONTH_DAY_NANO, and a union tag (a field's type, the message's header) that
is set while its payload is absent, are pyarrow's serialization with one
flatbuffer member rewritten in place.

`kGeoPairs` differ in the `geo` schema metadata entry. pyarrow compares that
value as text; their `equal` is GeoParquet 1.1's rule instead: the files of a
dataset may differ in a column's `bbox`, which describes one file, and in JSON
member order and whitespace, and in nothing else.

`kPandasPairs` differ in the `pandas` schema metadata entry
`pa.Table.from_pandas` writes for a frame. pyarrow compares that value as text;
their `equal` is the dataset rule instead: the files of a dataset may differ in
the `start`, `stop` and `step` of a RangeIndex, which describe one file's rows,
and in JSON member order and whitespace, and in nothing else.

`kInvalid` values do not decode: pyarrow's `read_schema` refuses each, except
those whose `geo` or `pandas` entry is malformed, which pyarrow does not read,
and `unsupported` marks the one whose field type tag is newer than the Arrow
format nanoarrow 0.8.0 generates its readers from, a missing capability
rather than an invalid value.
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa

HERE = Path(__file__).resolve().parent
SPDX_HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
    "// SPDX-License-Identifier: Apache-2.0", "")
# The Type union member after LargeListView (26) in Arrow's Schema.fbs.
UNKNOWN_TYPE_TAG = 27


def value(schema: pa.Schema) -> str:
    return base64.b64encode(schema.serialize().to_pybytes()).decode()


def one(field_type, nullable=True, metadata=None) -> pa.Schema:
    return pa.schema([pa.field("f", field_type, nullable=nullable, metadata=metadata)])


def types() -> list[tuple[str, pa.Schema, pa.Schema]]:
    union_children = [pa.field("a", pa.int32()), pa.field("b", pa.string())]
    return [
        ("null_bool", one(pa.null()), one(pa.bool_())),
        ("int_width", one(pa.int32()), one(pa.int64())),
        ("int_sign", one(pa.int32()), one(pa.uint32())),
        ("float_precision", one(pa.float32()), one(pa.float64())),
        ("decimal_scale", one(pa.decimal128(10, 2)), one(pa.decimal128(10, 3))),
        ("decimal_precision", one(pa.decimal128(10, 2)), one(pa.decimal128(11, 2))),
        ("decimal_width", one(pa.decimal128(10, 2)), one(pa.decimal256(10, 2))),
        ("date_unit", one(pa.date32()), one(pa.date64())),
        ("time32_unit", one(pa.time32("s")), one(pa.time32("ms"))),
        ("time64_unit", one(pa.time64("us")), one(pa.time64("ns"))),
        ("timestamp_unit", one(pa.timestamp("us")), one(pa.timestamp("ns"))),
        ("timestamp_zone_present", one(pa.timestamp("us")), one(pa.timestamp("us", tz="UTC"))),
        ("timestamp_zone", one(pa.timestamp("us", tz="UTC")), one(pa.timestamp("us", tz="Europe/Paris"))),
        ("duration_unit", one(pa.duration("s")), one(pa.duration("ms"))),
        ("interval_type", one(pa.month_day_nano_interval()), one(pa.duration("ns"))),
        ("fixed_size_binary_width", one(pa.binary(4)), one(pa.binary(5))),
        ("fixed_size_list_size", one(pa.list_(pa.int32(), 2)), one(pa.list_(pa.int32(), 3))),
        ("list_large_list", one(pa.list_(pa.int32())), one(pa.large_list(pa.int32()))),
        ("list_list_view", one(pa.list_(pa.int32())), one(pa.list_view(pa.int32()))),
        ("list_view_large", one(pa.list_view(pa.int32())), one(pa.large_list_view(pa.int32()))),
        ("string_large_string", one(pa.string()), one(pa.large_string())),
        ("string_string_view", one(pa.string()), one(pa.string_view())),
        ("binary_binary_view", one(pa.binary()), one(pa.binary_view())),
        ("map_keys_sorted", one(pa.map_(pa.string(), pa.int32())),
         one(pa.map_(pa.string(), pa.int32(), keys_sorted=True))),
        ("union_mode", one(pa.sparse_union(union_children)), one(pa.dense_union(union_children))),
        ("union_type_codes", one(pa.sparse_union(union_children, [0, 1])),
         one(pa.sparse_union(union_children, [3, 7]))),
        ("run_end_width", one(pa.run_end_encoded(pa.int32(), pa.string())),
         one(pa.run_end_encoded(pa.int64(), pa.string()))),
        ("dictionary_index", one(pa.dictionary(pa.int32(), pa.string())),
         one(pa.dictionary(pa.int8(), pa.string()))),
        ("dictionary_index_sign", one(pa.dictionary(pa.int32(), pa.string())),
         one(pa.dictionary(pa.uint32(), pa.string()))),
        ("dictionary_ordered", one(pa.dictionary(pa.int32(), pa.string())),
         one(pa.dictionary(pa.int32(), pa.string(), ordered=True))),
        ("dictionary_value", one(pa.dictionary(pa.int32(), pa.string())),
         one(pa.dictionary(pa.int32(), pa.large_string()))),
        ("dictionary_present", one(pa.string()), one(pa.dictionary(pa.int32(), pa.string()))),
    ]


def structure() -> list[tuple[str, pa.Schema, pa.Schema]]:
    point = pa.struct([pa.field("x", pa.float64()), pa.field("y", pa.float64())])
    a, b = pa.field("a", pa.int32()), pa.field("b", pa.string())
    return [
        ("nullability", one(pa.int32()), one(pa.int32(), nullable=False)),
        ("name", pa.schema([a]), pa.schema([a.with_name("c")])),
        ("field_order", pa.schema([a, b]), pa.schema([b, a])),
        ("field_count", pa.schema([a]), pa.schema([a, b])),
        ("child_name", one(point), one(pa.struct([pa.field("x", pa.float64()), pa.field("z", pa.float64())]))),
        ("child_nullability", one(point),
         one(pa.struct([pa.field("x", pa.float64(), nullable=False), pa.field("y", pa.float64())]))),
        ("child_type", one(point), one(pa.struct([pa.field("x", pa.float32()), pa.field("y", pa.float64())]))),
        ("list_child_nullability", one(pa.list_(pa.field("item", pa.int32()))),
         one(pa.list_(pa.field("item", pa.int32(), nullable=False)))),
        ("field_metadata", one(pa.int32(), metadata={"k": "1"}), one(pa.int32(), metadata={"k": "2"})),
        ("field_metadata_present", one(pa.int32()), one(pa.int32(), metadata={"k": "1"})),
        ("field_metadata_order", one(pa.int32(), metadata={"a": "1", "b": "2"}),
         one(pa.int32(), metadata={"b": "2", "a": "1"})),
        ("schema_metadata", pa.schema([a], metadata={"k": "1"}), pa.schema([a], metadata={"k": "2"})),
        ("schema_metadata_key", pa.schema([a], metadata={"k": "1"}), pa.schema([a], metadata={"k": "1", "j": "1"})),
        ("schema_metadata_order", pa.schema([a], metadata={"a": "1", "b": "2"}),
         pa.schema([a], metadata={"b": "2", "a": "1"})),
        ("identical", pa.schema([a, b], metadata={"k": "1"}), pa.schema([a, b], metadata={"k": "1"})),
    ]


def geo(**column) -> str:
    member = {"encoding": "WKB", "geometry_types": ["Point"], "bbox": [0, 0, 1, 1]}
    member.update(column)
    return json.dumps({"version": "1.1.0", "primary_column": "g", "columns": {"g": member}})


def geo_schema(text: str | None) -> pa.Schema:
    return pa.schema([pa.field("g", pa.binary())], metadata=None if text is None else {"geo": text})


def geo_pairs() -> list[tuple[str, str, str, bool]]:
    base = geo_schema(geo())
    reordered = json.loads(geo())
    reordered["columns"]["g"] = dict(reversed(list(reordered["columns"]["g"].items())))
    return [
        ("bbox", value(base), value(geo_schema(geo(bbox=[5, 5, 6, 6]))), True),
        ("bbox_absent", value(base), value(geo_schema(json.dumps(
            {"version": "1.1.0", "primary_column": "g",
             "columns": {"g": {"encoding": "WKB", "geometry_types": ["Point"]}}}))), True),
        ("member_order", value(base), value(geo_schema(json.dumps(reordered, indent=2))), True),
        ("crs", value(base), value(geo_schema(geo(crs={"id": {"authority": "EPSG", "code": 3857}}))), False),
        ("geometry_types", value(base), value(geo_schema(geo(geometry_types=["Polygon"]))), False),
        ("geo_present", value(geo_schema(None)), value(base), False),
    ]


def frame_schema(rows: int, index=None, name=None, edit=None) -> pa.Schema:
    """The schema `pa.Table.from_pandas` writes for a frame of `rows` rows with
    `index` (a RangeIndex from 0 when None) named `name`, after `edit(pandas)`
    edits its decoded `pandas` value or returns the text to write instead."""
    frame = pd.DataFrame({"id": pd.array(range(rows), dtype="int64")},
                         index=pd.RangeIndex(rows) if index is None else index)
    frame.index.name = name
    schema = pa.Table.from_pandas(frame).schema
    if edit is None:
        return schema
    pandas = json.loads(schema.metadata[b"pandas"])
    edited = edit(pandas)
    return schema.with_metadata({b"pandas": edited if isinstance(edited, str) else json.dumps(pandas)})


def on_field(schema: pa.Schema) -> pa.Schema:
    """`schema` with its metadata on its first field instead, where a `pandas`
    entry is ordinary field metadata."""
    return pa.schema([schema.field(0).with_metadata(schema.metadata), *list(schema)[1:]])


def pandas_pairs() -> list[tuple[str, str, str, bool]]:
    base = frame_schema(3)
    materialized = pd.Index([7, 8, 9], dtype="int64")

    def edit_column(pandas):
        pandas["columns"][0]["metadata"] = {"unit": "m"}

    def other_index(pandas):
        assert pandas["index_columns"] == ["__index_level_0__"]
        pandas["index_columns"] = ["id"]

    def reorder(pandas):
        pandas["index_columns"][0] = dict(reversed(list(pandas["index_columns"][0].items())))
        return json.dumps(dict(reversed(list(pandas.items()))), indent=2)

    return [
        ("range_stop", value(base), value(frame_schema(4)), True),
        ("range_start_step", value(base), value(frame_schema(3, pd.RangeIndex(10, 16, 2))), True),
        ("member_order", value(base), value(frame_schema(3, edit=reorder)), True),
        ("index_name", value(base), value(frame_schema(3, name="row")), False),
        ("column_metadata", value(base), value(frame_schema(3, edit=edit_column)), False),
        ("non_range_index", value(frame_schema(3, materialized)),
         value(frame_schema(3, materialized, edit=other_index)), False),
        ("pandas_present", value(base.remove_metadata()), value(base), False),
        ("field_level", value(on_field(base)), value(on_field(frame_schema(4))), False),
    ]


def patched(schema: pa.Schema, patch) -> bytes:
    """The serialized single-field `schema` after `patch(message, member, reference, field)`
    edits it: `member(table, index)` is the message offset of a table member,
    `reference(table, index)` the table an offset member names, and `field` the
    field's table."""
    message = bytearray(schema.serialize().to_pybytes())
    assert message[:4] == b"\xff\xff\xff\xff"
    base = 8

    def u32(at):
        return struct.unpack_from("<I", message, base + at)[0]

    def member(table, index):
        vtable = table - struct.unpack_from("<i", message, base + table)[0]
        size = struct.unpack_from("<H", message, base + vtable)[0]
        slot = 4 + 2 * index
        assert slot < size, "member absent from the vtable"
        offset = struct.unpack_from("<H", message, base + vtable + slot)[0]
        assert offset != 0, "member absent"
        return table + offset

    def reference(table, index):
        at = member(table, index)
        return at + u32(at)

    root = u32(0)
    schema_table = reference(root, 2)  # Message.header
    fields = reference(schema_table, 1)  # Schema.fields
    assert u32(fields) == 1
    field = fields + 4 + u32(fields + 4)
    patch(message, lambda table, index: base + member(table, index), reference, field)
    return bytes(message)


def with_type_tag(schema: pa.Schema, tag: int) -> bytes:
    """`schema` with its one field's Type union tag set to `tag`."""
    def patch(message, member, reference, field):
        message[member(field, 2)] = tag  # Field.type_type
    return patched(schema, patch)


def without_type_payload(schema: pa.Schema) -> bytes:
    """`schema` with its one field's Type union payload absent from the field's
    vtable while its type tag stays set; Arrow's verifier admits that, as an
    absent optional member."""
    def patch(message, member, reference, field):
        assert member(field, 3)  # Field.type is present before the rewrite.
        vtable = field - struct.unpack_from("<i", message, 8 + field)[0]
        struct.pack_into("<H", message, 8 + vtable + 4 + 2 * 3, 0)  # Field.type
    return patched(schema, patch)


def without_header_payload(schema: pa.Schema) -> bytes:
    """`schema`'s Schema message with its MessageHeader union payload absent
    from the message's vtable while its header type stays Schema."""
    def patch(message, member, reference, field):
        root = struct.unpack_from("<I", message, 8)[0]
        assert member(root, 2)  # Message.header is present before the rewrite.
        vtable = root - struct.unpack_from("<i", message, 8 + root)[0]
        struct.pack_into("<H", message, 8 + vtable + 4 + 2 * 2, 0)  # Message.header
    return patched(schema, patch)


# One type of each Type union member pyarrow writes.
PAYLOAD_TYPES = (
    ("null", pa.null()), ("int", pa.int32()), ("floating_point", pa.float64()),
    ("binary", pa.binary()), ("utf8", pa.string()), ("bool", pa.bool_()),
    ("decimal", pa.decimal128(10, 2)), ("date", pa.date32()), ("time", pa.time64("us")),
    ("timestamp", pa.timestamp("ms", tz="UTC")), ("interval", pa.month_day_nano_interval()),
    ("list", pa.list_(pa.int32())), ("struct", pa.struct([("a", pa.int32())])),
    ("union", pa.dense_union([pa.field("a", pa.int32())])),
    ("fixed_size_binary", pa.binary(4)), ("fixed_size_list", pa.list_(pa.int32(), 2)),
    ("map", pa.map_(pa.string(), pa.int32())), ("duration", pa.duration("s")),
    ("large_binary", pa.large_binary()), ("large_utf8", pa.large_string()),
    ("large_list", pa.large_list(pa.int32())),
    ("run_end_encoded", pa.run_end_encoded(pa.int32(), pa.int32())),
    ("binary_view", pa.binary_view()), ("utf8_view", pa.string_view()),
    ("list_view", pa.list_view(pa.int32())), ("large_list_view", pa.large_list_view(pa.int32())),
)


def with_interval_unit(unit: int) -> bytes:
    """A month_day_nano interval field with its Interval.unit set to `unit`."""
    def patch(message, member, reference, field):
        struct.pack_into("<h", message, member(reference(field, 3), 0), unit)  # Field.type, Interval.unit
    return patched(one(pa.month_day_nano_interval()), patch)


def invalid() -> list[tuple[str, str, bool]]:
    schema = value(one(pa.int32()))
    raw = base64.b64decode(schema)
    batch = pa.record_batch([pa.array([1], pa.int32())], names=["f"]).serialize().to_pybytes()
    empty_batch = pa.RecordBatch.from_arrays([], names=[]).serialize().to_pybytes()
    return [
        ("empty", "", False),
        ("base64_length", "abc", False),
        ("base64_digit", "not base64!!", False),
        ("base64_padding", "====", False),
        ("truncated", base64.b64encode(raw[:20]).decode(), False),
        ("record_batch", base64.b64encode(batch).decode(), False),
        ("record_batch_without_columns", base64.b64encode(empty_batch).decode(), False),
        ("not_flatbuffer", base64.b64encode(b"\xff\xff\xff\xff\x10\x00\x00\x00" + bytes(16)).decode(), False),
        ("geo_malformed", value(geo_schema('{"version": "1.1.0",')), False),
        ("pandas_not_json", value(frame_schema(3, edit=lambda pandas: json.dumps(pandas)[:-1])), False),
        ("pandas_range_without_stop",
         value(frame_schema(3, edit=lambda pandas: pandas["index_columns"][0].pop("stop") and None)), False),
        ("pandas_range_step_zero",
         value(frame_schema(3, edit=lambda pandas: pandas["index_columns"][0].update(step=0))), False),
        ("unknown_type", base64.b64encode(with_type_tag(one(pa.null()), UNKNOWN_TYPE_TAG)).decode(), True),
        ("type_none_with_payload", base64.b64encode(with_type_tag(one(pa.int32()), 0)).decode(), False),
        ("header_payload_absent", base64.b64encode(without_header_payload(one(pa.int32()))).decode(), False),
        *[(f"type_payload_absent_{name}", base64.b64encode(without_type_payload(one(field_type))).decode(), False)
          for name, field_type in PAYLOAD_TYPES],
    ]


def pyarrow_equal(left: str, right: str) -> bool:
    def read(text):
        return pa.ipc.read_schema(pa.py_buffer(base64.b64decode(text)))
    return read(left).equals(read(right), check_metadata=True)


def pyarrow_refuses(text: str) -> bool:
    try:
        pa.ipc.read_schema(pa.py_buffer(base64.b64decode(text)))
    except (pa.ArrowException, ValueError, OSError):  # fail-open-ok: the refusal is the observation; render() asserts it per invalid value
        return True
    return False


def cxx(text: str) -> str:
    return json.dumps(text)


def render() -> str:
    pairs = [(name, value(left), value(right)) for name, left, right in types() + structure()]
    # Interval units: YEAR_MONTH 0, DAY_TIME 1, MONTH_DAY_NANO 2 (Schema.fbs).
    pairs.append(("interval_unit", value(one(pa.month_day_nano_interval())),
                  base64.b64encode(with_interval_unit(1)).decode()))
    trailing = value(one(pa.int32()))
    pairs.append(("bytes_after_message", trailing,
                  base64.b64encode(base64.b64decode(trailing) + bytes(8)).decode()))
    lines = [
        *SPDX_HEADER,
        "// Generated by generate.py with pyarrow",
        f"// {pa.__version__} and pandas {pd.__version__}. Do not edit.",
        "#pragma once",
        "",
        "namespace arrow_schema_pairs {",
        "",
        "// Two ARROW:schema values and whether pyarrow decodes them to equal schemas.",
        "struct Pair final {",
        "  char const* name;",
        "  char const* left;",
        "  char const* right;",
        "  bool equal;",
        "};",
        "",
        "inline constexpr Pair kPairs[] = {",
    ]
    for name, left, right in pairs:
        lines.append(f"    {{{cxx(name)}, {cxx(left)}, {cxx(right)}, "
                     f"{'true' if pyarrow_equal(left, right) else 'false'}}},")
    lines += ["};", "", "// Equal under GeoParquet 1.1's dataset rule, not pyarrow's.",
              "inline constexpr Pair kGeoPairs[] = {"]
    for name, left, right, equal in geo_pairs():
        lines.append(f"    {{{cxx(name)}, {cxx(left)}, {cxx(right)}, {'true' if equal else 'false'}}},")
    lines += ["};", "", "// Equal under the dataset rule for `pandas` metadata, not pyarrow's.",
              "inline constexpr Pair kPandasPairs[] = {"]
    for name, left, right, equal in pandas_pairs():
        lines.append(f"    {{{cxx(name)}, {cxx(left)}, {cxx(right)}, {'true' if equal else 'false'}}},")
    lines += [
        "};",
        "",
        "// A value that does not decode; `unsupported` is a field type newer than",
        "// the decoded format, the others are invalid.",
        "struct Invalid final {",
        "  char const* name;",
        "  char const* value;",
        "  bool unsupported;",
        "};",
        "",
        "inline constexpr Invalid kInvalid[] = {",
    ]
    for name, text, unsupported in invalid():
        if not name.startswith(("geo_", "pandas_")) and not pyarrow_refuses(text):
            raise SystemExit(f"pyarrow decodes the invalid value {name}")
        lines.append(f"    {{{cxx(name)}, {cxx(text)}, {'true' if unsupported else 'false'}}},")
    lines += ["};", "", "}  // namespace arrow_schema_pairs", ""]
    return "\n".join(lines)


def check(target: Path = HERE / "pairs.inc") -> list[str]:
    """Every way `target` differs from the generator's output; empty when it is that output."""
    if not target.exists() or target.read_text() != render():
        return ["pairs.inc is not the generator's output"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        problems = check()
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1 if problems else 0
    (HERE / "pairs.inc").write_text(render())
    return 0


if __name__ == "__main__":
    sys.exit(main())
