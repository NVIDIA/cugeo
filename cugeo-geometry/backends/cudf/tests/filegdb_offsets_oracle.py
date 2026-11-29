# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare host row indexes with independent IDs, scalar rows and physical spans.

Takes the offsets executable and corpus directory. Scalar parsing below uses
catalog XML, not the host schema parser, and never decodes geometry.
"""

import json
import pathlib
import struct
import subprocess
import sys
import tempfile

from filegdb_schema_oracle import definitions, text


def varuint(data, at):
    value = 0
    for shift in range(0, 35, 7):
        byte = data[at]
        at += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, at
    raise AssertionError("bad independent row length")


def physical_spans(data):
    descriptor = struct.unpack_from("<Q", data, 32)[0]
    at = descriptor + 4 + struct.unpack_from("<I", data, descriptor)[0]
    result = set()
    while at < len(data):
        length = struct.unpack_from("<i", data, at)[0]
        assert length != 0
        result.add((at + 4, abs(length)))
        at += 4 + abs(length)
    assert at == len(data)
    return result


def attributes(payload, definition, encoding):
    fields = definition.findall("GPFieldInfoExs/GPFieldInfoEx")
    nullable = sum(text(f, "IsNullable") == "true" for f in fields)
    mask = int.from_bytes(payload[:(nullable + 7) // 8], "little")
    at = (nullable + 7) // 8
    null_bit = 0
    result = {}
    for f in fields:
        name = text(f, "Name")
        kind = text(f, "FieldType").removeprefix("esriFieldType")
        is_null = False
        if text(f, "IsNullable") == "true":
            is_null = bool(mask & (1 << null_bit))
            null_bit += 1
        if kind == "OID":
            continue
        if is_null:
            value = None
        elif kind in ("Geometry", "String", "Blob", "XML"):
            length, at = varuint(payload, at)
            value = payload[at:at + length]
            assert len(value) == length
            at += length
            if kind in ("String", "XML"):
                value = value.decode(encoding)
        elif kind in ("GUID", "GlobalID"):
            value = payload[at:at + 16]
            at += 16
        else:
            code = {"SmallInteger": "h", "Integer": "i", "Single": "f", "Double": "d", "Date": "d"}[kind]
            value = struct.unpack_from("<" + code, payload, at)[0]
            at += struct.calcsize(code)
        if kind not in ("Geometry", "GUID", "GlobalID", "Blob", "Date"):
            result[name] = value
    assert at == len(payload)
    return result


def index_controls(executable, corpus):
    directory = corpus / "ordinary/ordinary.gdb"
    table = directory / "a00000009.gdbtable"
    original = (directory / "a00000009.gdbtablx").read_bytes()
    present, _, width = struct.unpack_from("<III", original, 4)
    footer = 16 + present * 1024 * width
    expected = [row["fid"] for layer in json.loads((corpus / "ordinary.rows.json").read_text())
                if layer["name"] == "Points" for row in layer["rows"]]
    cases = []
    useful = bytearray(original)
    struct.pack_into("<I", useful, footer + 12, 2)
    cases.append(("ignored useful words", useful, None))
    short = bytearray(original[:footer + 20])
    struct.pack_into("<I", short, footer, 1)
    cases.append(("one-word bitmap", short, None))
    reserved = bytearray(original)
    struct.pack_into("<I", reserved, footer + 4, 4)
    cases.append(("trailing absent logical block", reserved, None))
    rank = bytearray(original)
    rank[footer + 16] |= 2
    cases.append(("wrong block rank", rank, 23))
    beyond = bytearray(original)
    beyond[footer + 16] |= 128
    cases.append(("bitmap bit beyond logical bound", beyond, 23))
    coverage = bytearray(original)
    struct.pack_into("<I", coverage, footer + 4, 2)
    cases.append(("insufficient block coverage", coverage, 23))
    cases.append(("unknown trailer extension", original + bytes(4), 25))
    with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
        path = pathlib.Path(tmp) / "index.gdbtablx"
        for label, data, status in cases:
            path.write_bytes(data)
            result = subprocess.check_output([str(executable), str(table), str(path)], text=True).splitlines()
            if status is None:
                assert [int(line.split()[0]) for line in result] == expected, label
            else:
                assert result == [f"STATUS {status}"], label
    return len(cases)


def compare(executable, corpus):
    manifest = json.loads((corpus / "manifest.json").read_text())
    count = 0
    for database in manifest["databases"]:
        directory = corpus / database["path"]
        xml = definitions(directory)
        exports = {entry["name"]: entry for entry in json.loads(
            (corpus / database["decoded"]).read_text())}
        for layer in database["layers"]:
            reference = exports[layer["name"]]
            assert reference["oracle"]["status"] == "passed"
            table = (directory / layer["table"]).read_bytes()
            spans = physical_spans(table)
            rows = [tuple(map(int, line.split())) for line in subprocess.check_output(
                [str(executable), str(directory / layer["table"]), str(directory / layer["index"])],
                text=True,
            ).splitlines()]
            expected = reference["rows"]
            assert [row[0] for row in rows] == [row["fid"] for row in expected], layer["name"]
            descriptor = struct.unpack_from("<Q", table, 32)[0]
            flags = struct.unpack_from("<I", table, descriptor + 8)[0]
            encoding = "utf-8" if flags & 256 else "utf-16-le"
            for (_, offset, length), wanted in zip(rows, expected, strict=True):
                assert (offset, length) in spans
                assert length == struct.unpack_from("<i", table, offset - 4)[0]
                got = attributes(table[offset:offset + length], xml[layer["name"]], encoding)
                for key, value in got.items():
                    assert value == wanted["attributes"][key], (layer["name"], wanted["fid"], key)
                count += 1
    for case in manifest["negatives"]:
        directory = corpus / case["path"]
        actual = subprocess.check_output([
            str(executable), str(directory / "a00000009.gdbtable"),
            str(directory / "a00000009.gdbtablx"),
        ], text=True).split()
        assert actual == ["STATUS", str({"CUGEO_GEOMETRY_CUDF_IO_ERROR": 23, "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE": 25}[case["status"]])], case["name"]
    assert count > 0
    controls = index_controls(executable, corpus)
    print(f"PASS {count} independent ObjectIDs, physical spans and scalar row identities; {controls} index controls")


if __name__ == "__main__":
    assert len(sys.argv) == 3
    compare(pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve())
