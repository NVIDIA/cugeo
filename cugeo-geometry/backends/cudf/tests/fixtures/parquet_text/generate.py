#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check fixtures.inc: valid uncompressed PLAIN Parquet and independent input rows.

`uv run --project cugeo-geometry --only-group dev python
cugeo-geometry/backends/cudf/tests/fixtures/parquet_text/generate.py check`
needs only the host standard library. No provider code or GPU is executed.
Each required text/binary/int64 column has one page per three-row group.
The text column records its unencoded byte-array size.
Legacy signed bounds, missing column order, mixed old/new bounds and valid
truncated TYPE_ORDER row-group bounds differ only in footer statistics.
`check` fails on absent or different output: fixtures.inc must be what `render` writes, and
reference.json records the pinned reference's finite input-record equality answers, captured outside
the repository, with the sha256 of fixtures.inc and of the capture SQL (tools/oracle_manifest.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "tools"))

NAMES = [b"", b"a", b"a\0b", b"a\0c", "café".encode(), "東京".encode(),
         "🌍".encode(), b"x" * 80 + b"a", b"x" * 80 + b"b"]
MODES = ("legacy", "mixed", "unordered", "truncated")
GENERATOR = "backends/cudf/tests/fixtures/parquet_text/generate.py"


def manifest_sets():
    return {HERE: {"statistics": list(MODES)}}


def varint(value):
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def integer(value):
    return varint((value << 1) ^ (value >> 63))


def binary(value):
    return varint(len(value)) + value


def sequence(kind, values):
    prefix = bytes([len(values) << 4 | kind]) if len(values) < 15 else bytes([240 | kind]) + varint(len(values))
    return prefix + b"".join(values)


def record(fields):
    result, previous = bytearray(), 0
    for number, kind, value in fields:
        if not 0 < number - previous < 16:
            raise ValueError("compact field order")
        result.append((number - previous) << 4 | kind)
        result.extend(value)
        previous = number
    return bytes(result) + b"\0"


def bounds(values, mode):
    order = (lambda value: tuple(b if b < 128 else b - 256 for b in value)) if mode in ("legacy", "mixed") else None
    low, high = min(values, key=order), max(values, key=order)
    if mode == "legacy":
        return record([(1, 8, binary(high)), (2, 8, binary(low))])
    if mode == "mixed":
        return record([(2, 8, binary(low)), (5, 8, binary(max(values)))])
    if mode == "truncated":
        low = low[:4] if len(low) > 8 and low.isascii() else low
        high = high[:3] + bytes([high[3] + 1]) if len(high) > 8 and high.isascii() else high
    return record([(5, 8, binary(high)), (6, 8, binary(low)),
                   (7, 2 if mode == "truncated" else 1, b""),
                   (8, 2 if mode == "truncated" else 1, b"")])


def parquet(first, last, mode):
    output, groups = bytearray(b"PAR1"), []
    for begin in range(first, last, 3):
        rows = list(range(begin, min(begin + 3, last)))
        columns, size = [], 0
        for name, physical, values in (
            (b"name", 6, [NAMES[r] for r in rows]),
            (b"payload", 6, [str(r).encode() + b"\0\xff" for r in rows]),
            (b"key", 2, [struct.pack("<q", 7 * r) for r in rows]),
        ):
            data = b"".join(struct.pack("<I", len(v)) + v if physical == 6 else v for v in values)
            page = record([(1, 5, integer(0)), (2, 5, integer(len(data))), (3, 5, integer(len(data))),
                           (5, 12, record([(1, 5, integer(len(rows))), (2, 5, integer(0)),
                                           (3, 5, integer(3)), (4, 5, integer(3))]))])
            offset = len(output)
            output.extend(page + data)
            extent = len(page) + len(data)
            meta = [(1, 5, integer(physical)), (2, 9, sequence(5, [integer(0)])),
                    (3, 9, sequence(8, [binary(name)])), (4, 5, integer(0)),
                    (5, 6, integer(len(rows))), (6, 6, integer(extent)),
                    (7, 6, integer(extent)), (9, 6, integer(offset))]
            if name == b"name":
                meta.append((12, 12, bounds(values, mode)))
                meta.append((16, 12, record([(1, 6, integer(sum(map(len, values))))])))
            columns.append(record([(2, 6, integer(offset)), (3, 12, record(meta))]))
            size += extent
        groups.append(record([(1, 9, sequence(12, columns)), (2, 6, integer(size)),
                              (3, 6, integer(len(rows)))]))
    schema = [record([(4, 8, binary(b"schema")), (5, 5, integer(3))])]
    for name, physical in ((b"name", 6), (b"payload", 6), (b"key", 2)):
        fields = [(1, 5, integer(physical)), (3, 5, integer(0)), (4, 8, binary(name))]
        if name == b"name":
            fields.append((6, 5, integer(0)))
        schema.append(record(fields))
    fields = [(1, 5, integer(1)), (2, 9, sequence(12, schema)), (3, 6, integer(last - first)),
              (4, 9, sequence(12, groups))]
    if mode in ("mixed", "truncated"):
        fields.append((7, 9, sequence(12, [record([(1, 12, b"\0")])] * 3)))
    footer = record(fields)
    return bytes(output) + footer + struct.pack("<I", len(footer)) + b"PAR1"


def cpp(value):
    return 'std::string{"' + "".join(f"\\x{b:02x}" for b in value) + '", ' + str(len(value)) + '}'


def render():
    lines = ["// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
             "// SPDX-License-Identifier: Apache-2.0", "// Generated by generate.py; do not edit.",
             "struct TextStatsFixture { char const* name; std::vector<std::string> files; };",
             "std::vector<std::string> const text_stats_names{" + ",".join(map(cpp, NAMES)) + "};",
             "std::vector<TextStatsFixture> const text_stats_fixtures{"]
    for mode in MODES:
        files = [cpp(parquet(0, 6, mode)), cpp(parquet(6, 9, mode))]
        lines.append('{"' + mode + '", {' + ",".join(files) + "}},")
    return "\n".join([*lines, "};", ""])


def capture_queries():
    values = ",".join(f"({i},decode('{v.hex()}','hex'))" for i, v in enumerate(NAMES))
    sql = f"WITH inputs(i,v) AS (VALUES {values}), literals(j,k) AS (VALUES {values}) SELECT j,i,encode(v,'hex'),encode(i::text::bytea || decode('00ff','hex'),'hex'),7*i FROM inputs,literals WHERE v=k ORDER BY j,i;"
    text_values = ",".join(f"({i},decode('{v.hex()}','hex'))" for i, v in enumerate(NAMES) if b'\0' not in v)
    text = f"WITH inputs(i,v) AS (VALUES {text_values}), literals(j,k) AS (VALUES {text_values}) SELECT bool_and((convert_from(v,'UTF8') COLLATE \"C\" = convert_from(k,'UTF8') COLLATE \"C\") = (v=k)) FROM inputs,literals;"
    return sql, text


def capture_sql():
    return "\n".join(capture_queries()) + "\n"


def expected_answers():
    rows = [[str(j), str(i), value.hex(), (str(i).encode()+b'\0\xff').hex(), str(7*i)]
            for j, literal in enumerate(NAMES) for i, value in enumerate(NAMES) if value == literal]
    return {'rows': rows, 'text_equals_bytes': True}




def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('mode', choices=('check',))
    parser.parse_args()
    import oracle_manifest
    from manifest_cases import problems
    manifest = json.loads((HERE / 'reference.json').read_text())
    errors = problems(manifest, manifest_sets()[HERE])
    if errors:
        raise ValueError(errors)
    oracle_manifest.check(
        HERE, manifest, names=('fixtures.inc',), rendered={'fixtures.inc': render().encode()},
        fields={'generator': GENERATOR, 'statistics': list(MODES), 'answers': expected_answers()},
        unrecorded={'generate.py', 'reference.json'}, capture=capture_sql())
    print('Parquet text fixtures: check')


if __name__ == '__main__':
    main()
