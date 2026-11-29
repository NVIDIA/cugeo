# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check host discovery/bindings against the complete independent catalog.

Takes the catalog executable and corpus path. Mutation controls write only
private temporary directories beneath the executable's build directory.
"""

import json
import os
import pathlib
import shutil
import subprocess
import struct
import uuid
import sys
import tempfile

from filegdb_schema_oracle import definitions, text, TYPES
from filegdb_offsets_oracle import varuint


def unhex(value):
    return "" if value == "-" else bytes.fromhex(value).decode()


def run(executable, directory, name, *args):
    lines = subprocess.check_output(
        [str(executable), str(directory), name, *args], text=True, timeout=3,
    ).splitlines()
    return [line.split() for line in lines]


def private_copy(source, target):
    shutil.copytree(source, target)
    target.chmod(0o700)
    for path in target.rglob("*"):
        path.chmod(0o700 if path.is_dir() else 0o600)


def item_text(directory, oid, field, value):
    # GDB_Items: two null-mask bytes, implicit OID, UUID, Type, then strings.
    table = directory / "a00000004.gdbtable"
    index = directory / "a00000004.gdbtablx"
    data, offsets = bytearray(table.read_bytes()), bytearray(index.read_bytes())
    width = struct.unpack_from("<I", offsets, 12)[0]
    slot = 16 + (oid - 1) * width
    offset = int.from_bytes(offsets[slot:slot + width], "little")
    size = struct.unpack_from("<I", data, offset)[0]
    row = bytearray(data[offset + 4:offset + 4 + size])
    at = 2 + 32
    for name, bit in (("Name", 0), ("PhysicalName", 1), ("Path", 2)):
        assert not row[bit // 8] & (1 << (bit % 8))
        begin = at
        length, at = varuint(row, at)
        end = at + length
        if name == field:
            if value is None:
                row[bit // 8] |= 1 << (bit % 8)
                row[begin:end] = b""
            else:
                assert len(value) < 128
                row[begin:end] = bytes([len(value)]) + value
            break
        at = end
    relocated = len(data)
    data.extend(struct.pack("<I", len(row)) + row)
    struct.pack_into("<Q", data, 24, len(data))
    struct.pack_into("<I", data, 8, max(struct.unpack_from("<I", data, 8)[0], len(row)))
    offsets[slot:slot + width] = relocated.to_bytes(width, "little")
    table.write_bytes(data)
    index.write_bytes(offsets)


def payload_descriptor(directory, raster):
    table = directory / "a00000009.gdbtable"
    data = bytearray(table.read_bytes())
    at = struct.unpack_from("<Q", data, 32)[0]
    size = struct.unpack_from("<I", data, at)[0]
    descriptor = bytearray(data[at:at + size + 4])
    if raster:
        assert descriptor[-4:] == bytes.fromhex("deadbeef")
        descriptor = descriptor[:-4]
        def utf16(value):
            encoded = value.encode("utf-16-le")
            return bytes([len(encoded) // 2]) + encoded
        # Primary Raster field layout, external storage and no coordinate grid.
        descriptor.extend(utf16("UnusedRaster") + b"\0\x09\0\x05" + utf16("Raster Column") + b"\0\0\0\0")
        descriptor.extend(bytes.fromhex("deadbeef"))
        struct.pack_into("<H", descriptor, 12, struct.unpack_from("<H", descriptor, 12)[0] + 1)
        struct.pack_into("<I", descriptor, 0, len(descriptor) - 4)
    else:
        descriptor[8] = 9
    struct.pack_into("<Q", data, 32, len(data))
    data.extend(descriptor)
    struct.pack_into("<Q", data, 24, len(data))
    struct.pack_into("<I", data, 8, max(struct.unpack_from("<I", data, 8)[0], len(descriptor)))
    table.write_bytes(data)


def review_controls(executable, ordinary, manifest):
    controls = 0
    source = manifest["databases"][0]
    decoded = json.loads((ordinary.parent.parent / source["decoded"]).read_text())
    expected_ids = [row["fid"] for layer in decoded if layer["name"] == "Points" for row in layer["rows"]]
    lines_oid = next(item["id"] for item in source["catalog"]["items"] if item["name"] == "Lines")
    survey_oid = next(item["id"] for item in source["catalog"]["items"] if item["name"] == "Survey")
    for field, value in (("Name", None), ("Path", None), ("Name", b"\xff"),
                         ("Path", b"\xff"), ("Path", b"not-a-path")):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "input.gdb"
            private_copy(ordinary, target)
            item_text(target, lines_oid, field, value)
            assert not any(line[0] == "STATUS" for line in run(executable, target, "Points"))
            rejected = run(executable, target, "Lines")
            assert [int(line[1]) for line in rejected if line[0] == "STATUS"] == [1 if field == "Name" else 23]
            controls += 1
    for field in ("Name", "Path"):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "input.gdb"
            private_copy(ordinary, target)
            item_text(target, survey_oid, field, None)
            assert not any(line[0] == "STATUS" for line in run(executable, target, "Multipoints"))
            assert [line for line in run(executable, target, "Points") if line[0] == "STATUS"] == [["STATUS", "23"]]
            controls += 1
    for component in ("a00000001.gdbtable", "a00000004.gdbtablx", "a00000009.gdbtable"):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "input.gdb"
            private_copy(ordinary, target)
            path = target / component
            path.unlink()
            os.mkfifo(path)
            assert [line for line in run(executable, target, "Points") if line[0] == "STATUS"] == [["STATUS", "23"]]
            controls += 1
    for operation in ("--directory-rename", "--directory-replace"):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "input.gdb"
            private_copy(ordinary, target)
            assert not any(line[0] == "STATUS" for line in run(executable, target, "Points", operation))
            controls += 1
    with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
        target = pathlib.Path(tmp) / "input.gdb"
        private_copy(ordinary, target)
        assert not any(line[0] == "STATUS" for line in run(executable, os.path.relpath(target), "Points", "--chdir"))
        controls += 1
    assert not any(line[0] == "STATUS" for line in run(executable, ordinary, "Points", "--allocations"))
    controls += 1
    for raster in (False, True):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "input.gdb"
            private_copy(ordinary, target)
            payload_descriptor(target, raster)
            actual = run(executable, target, "Points")
            assert not any(line[0] == "STATUS" for line in actual)
            if raster:
                assert any(line[:3] == ["F", "UnusedRaster".encode().hex(), "9"] for line in actual)
            else:
                assert next(line for line in actual if line[0] == "B")[3] == "9"
            assert [int(line[1]) for line in actual if line[0] == "R"] == expected_ids
            controls += 1
    return controls



def compare(executable, corpus):
    manifest = json.loads((corpus / "manifest.json").read_text())
    layers = 0
    for database in manifest["databases"]:
        directory = corpus / database["path"]
        xml = definitions(directory)
        exports = {entry["name"]: entry for entry in json.loads((corpus / database["decoded"]).read_text())}
        for layer in database["layers"]:
            other = next((item["name"] for item in database["layers"] if item["name"] != layer["name"]), None)
            lines = run(executable, directory, layer["name"], *([other] if other else []))
            assert not any(line[0] == "STATUS" for line in lines), layer["name"]
            tables = [{"id": int(line[1]), "format": int(line[2]), "name": unhex(line[3])}
                      for line in lines if line[0] == "T"]
            items = [{"id": int(line[1]), "name": unhex(line[2]), "path": unhex(line[3]), "type": unhex(line[4])}
                     for line in lines if line[0] == "I"]
            assert tables == database["catalog"]["system"], layer["name"]
            assert items == database["catalog"]["items"], layer["name"]
            bound = next(line for line in lines if line[0] == "B")
            assert unhex(bound[1]) == layer["name"]
            assert unhex(bound[2]) == (layer["feature_dataset"] or "")
            fields = [line[1:] for line in lines if line[0] == "F"]
            declared = xml[layer["name"]].findall("GPFieldInfoExs/GPFieldInfoEx")
            assert len(fields) == len(declared) > 0
            for actual, wanted in zip(fields, declared, strict=True):
                assert unhex(actual[0]) == text(wanted, "Name")
                assert int(actual[1]) == TYPES[text(wanted, "FieldType").removeprefix("esriFieldType")]
                assert bool(int(actual[2])) == (text(wanted, "IsNullable") == "true")
            if layer["geometry_type"] is not None:
                geom = next(line for line in lines if line[0] == "G")
                reference = xml[layer["name"]].find("SpatialReference")
                wkt = (text(reference, "WKT") if layer["crs"] is not None
                       else "{B286C06B-0879-11D2-AACA-00C04FA33C20}")
                assert unhex(geom[1]) == wkt
                assert bool(int(geom[2])) == (layer["crs"] is not None)
            assert [int(line[1]) for line in lines if line[0] == "R"] == [row["fid"] for row in exports[layer["name"]]["rows"]]
            layers += 1
    assert layers > 0
    ordinary = corpus / manifest["databases"][0]["path"]
    controls = 0
    for operation in ("rename", "replace"):
        for component in ("a00000001.gdbtable", "a00000001.gdbtablx", "a00000004.gdbtable", "a00000004.gdbtablx", "a00000009.gdbtable", "a00000009.gdbtablx"):
            with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
                target = pathlib.Path(tmp) / "input.gdb"
                private_copy(ordinary, target)
                lines = run(executable, target, "Points", operation, component)
                assert not any(line[0] == "STATUS" for line in lines), (operation, component)
                controls += 1
    for operation in ("unrelated", "ambiguous", "malformed", "utf-names", "missing-parent", "malformed-row", "unsupported-format", "unknown-item"):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "input.gdb"
            private_copy(ordinary, target)
            name = "Points"
            expected = None
            if operation == "unrelated":
                (target / "a0000000c.gdbtable").write_bytes(b"unsupported raster/compressed table")
            elif operation in ("malformed-row", "unsupported-format", "unknown-item"):
                number = "01" if operation == "unsupported-format" else "04"
                table = target / f"a000000{number}.gdbtable"
                index = (target / f"a000000{number}.gdbtablx").read_bytes()
                oid = (next(t["id"] for t in manifest["databases"][0]["catalog"]["system"] if t["name"] == "Polygons")
                       if operation == "unsupported-format" else
                       next(t["id"] for t in manifest["databases"][0]["catalog"]["items"] if t["name"] == "Polygons"))
                width = struct.unpack_from("<I", index, 12)[0]
                offset = int.from_bytes(index[16 + (oid - 1) * width:16 + oid * width], "little")
                data = bytearray(table.read_bytes())
                length = struct.unpack_from("<I", data, offset)[0]
                if operation == "malformed-row":
                    struct.pack_into("<I", data, offset, 0xffffffff)
                    expected = 23
                elif operation == "unsupported-format":
                    struct.pack_into("<I", data, offset + length, 2)
                else:
                    kind = next(t["type"] for t in manifest["databases"][0]["catalog"]["items"] if t["name"] == "Polygons")
                    raw = bytes(data[offset + 4:offset + 4 + length])
                    before = uuid.UUID(kind).bytes_le
                    assert raw.count(before) == 1
                    data[offset + 4:offset + 4 + length] = raw.replace(before, bytes(16))
                table.write_bytes(data)
                if operation != "malformed-row":
                    selected = run(executable, target, "Polygons")
                    assert [int(line[1]) for line in selected if line[0] == "STATUS"] == [25]
            else:
                for component in ("a00000001.gdbtable", "a00000004.gdbtable"):
                    path = target / component
                    data = path.read_bytes()
                    if operation == "ambiguous":
                        data = data.replace(b"Polygons", b"Measures")
                        name = "Measures"
                        expected = 1
                    elif operation == "missing-parent":
                        if component == "a00000004.gdbtable":
                            data = data.replace(b"\\Survey\\Points", b"\\Murvey\\Points")
                        expected = 23
                    elif operation == "malformed":
                        if component == "a00000004.gdbtable":
                            data = data.replace(b"\\Survey\\Points", b"XSurvey\\Points")
                        expected = 23
                    else:
                        data = data.replace(b"Points", "水水".encode())
                        name = "水水"
                    path.write_bytes(data)
            lines = run(executable, target, name)
            statuses = [int(line[1]) for line in lines if line[0] == "STATUS"]
            assert statuses == ([] if expected is None else [expected]), operation
            if operation == "utf-names":
                bound = next(line for line in lines if line[0] == "B")
                assert unhex(bound[1]) == name
            controls += 1
    controls += review_controls(executable, ordinary, manifest)
    print(f"PASS {layers} complete catalogs/bindings; {controls} mutation/lifetime controls")


if __name__ == "__main__":
    assert len(sys.argv) == 3
    compare(pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve())
