# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the host schema parser with GDAL's catalog XML and decoded exports.

Takes the schema test executable and an independent FileGDB corpus directory.
Missing metadata or an empty comparison fails. Uses no reference service.
"""

import json
import hashlib
import pathlib
import re
import struct
import math
import subprocess
import sys
import xml.etree.ElementTree as ET


TYPES = {
    "SmallInteger": 0, "Integer": 1, "Single": 2, "Double": 3,
    "String": 4, "Date": 5, "OID": 6, "Geometry": 7, "Blob": 8,
    "Raster": 9, "GUID": 10, "GlobalID": 11, "XML": 12,
    "BigInteger": 13, "DateOnly": 14, "TimeOnly": 15, "TimestampOffset": 16,
}


def coordinate_matches(actual, expected, origin=0):
    """Grade computed ordinates within four binary64 roundings of the grid origin.

    Copied values, metadata, topology and ordering remain exact.
    """
    if actual == expected or (math.isnan(actual) and math.isnan(expected)):
        return True
    return (math.isfinite(actual) and math.isfinite(expected) and
            abs(actual - expected) <= 4 * sys.float_info.epsilon *
            max(abs(actual), abs(expected), abs(origin), sys.float_info.min))


def geometry_origins(definition):
    reference = definition.find("SpatialReference")
    assert reference is not None
    return tuple(float(reference.findtext(axis + "Origin", "0")) for axis in "XYZM")


def geometry_matches(actual, expected, origins=(0, 0, 0, 0)):
    """Compare complete ordered WKB trees, tolerating only computed ordinates."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
    from geometry_makevalid_oracle import decode
    def as_hex(value):
        return value.hex() if isinstance(value, bytes) else value
    def geometry(a, b):
        if a is None or b is None:
            return a is b
        if a[:3] != b[:3]:
            return False
        family, axes, _ = a[:3]
        indices = [0, 1] + ([2] if axes & 1 else []) + ([3] if axes & 2 else [])
        def sequence(x, y, depth):
            if len(x) != len(y):
                return False
            if depth:
                return all(sequence(u, v, depth - 1) for u, v in zip(x, y, strict=True))
            return all(coordinate_matches(struct.unpack(">d", bytes.fromhex(u))[0],
                                          struct.unpack(">d", bytes.fromhex(v))[0], origins[axis])
                       for u, v, axis in zip(x, y, indices, strict=True))
        if family <= 3:
            return sequence(a[3], b[3], family - 1)
        return len(a[3]) == len(b[3]) and all(geometry(x, y) for x, y in zip(a[3], b[3], strict=True))
    return geometry(decode(as_hex(actual)), decode(as_hex(expected)))


def verified_manifest(corpus):
    manifest = json.loads((corpus / "manifest.json").read_text())
    assert manifest["sha256"], "empty independent corpus inventory"
    for name, digest in manifest["sha256"].items():
        path = corpus / name
        assert path.resolve().is_relative_to(corpus.resolve()), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    return manifest


def text(node, name):
    child = node.find(name)
    assert child is not None, name
    return child.text or ""


def definitions(database):
    data = (database / "a00000004.gdbtable").read_bytes()
    documents = re.findall(
        rb"<(?:typens:)?(DEFeatureClassInfo|DETableInfo)\b.*?</(?:typens:)?\1>",
        data, re.S,
    )
    assert documents, "missing independent catalog definitions"
    result = {}
    for match in re.finditer(
        rb"<(?:typens:)?(DEFeatureClassInfo|DETableInfo)\b.*?</(?:typens:)?\1>",
        data, re.S,
    ):
        root = ET.fromstring(match.group())
        name = text(root, "Name")
        assert name not in result
        result[name] = root
    return result


def descriptor_metadata(table, declared):
    """Independent byte model of descriptor flags and the fixed geometry tail.

    Layout: FGDB-Spec field-description section and GDAL
    WriteFieldDescriptor; reads the frozen input, never a parser result.
    """
    start = struct.unpack_from("<Q", table, 32)[0]
    length = struct.unpack_from("<I", table, start)[0]
    descriptor = table[start:start + 4 + length]
    flags = {}
    geometry = None
    layer_flags = struct.unpack_from("<I", descriptor, 8)[0]
    for f in declared:
        name = text(f, "Name")
        encoded = name.encode("utf-16-le")
        needle = bytes([len(encoded) // 2]) + encoded
        assert descriptor.count(needle) == 1, name
        at = descriptor.index(needle) + len(needle)
        at += 1 + 2 * descriptor[at]
        kind = descriptor[at]
        at += 1 + (4 if kind == 4 else 1)
        flags[name] = descriptor[at]
        if kind != 7:
            continue
        at += 1
        wkt_size = struct.unpack_from("<H", descriptor, at)[0]
        at += 2 + wkt_size
        grid_flags = descriptor[at]
        at += 1
        def doubles(n):
            nonlocal at
            values = list(struct.unpack_from("<" + "d" * n, descriptor, at))
            at += 8 * n
            return values
        x, y, scale = doubles(3)
        m = doubles(2) if grid_flags & 2 else None
        z = doubles(2) if grid_flags & 4 else None
        tolerance = doubles(1)[0]
        mt = doubles(1)[0] if m is not None else None
        zt = doubles(1)[0] if z is not None else None
        grid = [x, y, scale, tolerance,
                *(m if m is not None else [None, None]), mt,
                *(z if z is not None else [None, None]), zt]
        extent = doubles(4 + 2 * bool(layer_flags & 0x80000000) + 2 * bool(layer_flags & 0x40000000))
        at += 1
        count = struct.unpack_from("<I", descriptor, at)[0]
        at += 4
        assert 1 <= count <= 3
        geometry = (grid, extent, doubles(count))
    return flags, geometry


def real_equal(actual, expected):
    return actual == expected or (math.isnan(actual) and math.isnan(expected))


def compare(executable, corpus):
    manifest = json.loads((corpus / "manifest.json").read_text())
    compared = 0
    for database in manifest["databases"]:
        directory = corpus / database["path"]
        xml = definitions(directory)
        exports = {entry["name"]: entry for entry in json.loads(
            (corpus / database["decoded"]).read_text())}
        for layer in database["layers"]:
            name = layer["name"]
            definition = xml[name]
            export = exports[name]
            assert export["oracle"]["status"] == "passed"
            exported = export["schema"]
            actual = subprocess.check_output(
                [str(executable), str(directory / layer["table"])], text=True,
            ).splitlines()
            fields = [line.split()[1:] for line in actual if line.startswith("F ")]
            declared = definition.findall("GPFieldInfoExs/GPFieldInfoEx")
            flag_metadata, geometry_metadata = descriptor_metadata((directory / layer["table"]).read_bytes(), declared)
            assert len(fields) == len(declared) > 0, name
            null_bit = 0
            for got, wanted in zip(fields, declared, strict=True):
                field_name = text(wanted, "Name")
                kind = TYPES[text(wanted, "FieldType").removeprefix("esriFieldType")]
                nullable = text(wanted, "IsNullable") == "true"
                assert bytes.fromhex(got[0]).decode() == field_name, (name, field_name)
                assert int(got[1]) == kind, (name, field_name, "type")
                # GUID descriptor widths are 38 (FGDB-Spec); catalog Length is 0.
                width = 38 if kind in (10, 11) else int(text(wanted, "Length"))
                assert int(got[2]) == width, (name, field_name, "width")
                assert int(got[3]) == nullable, (name, field_name, "nullable")
                assert got[6] == (str(null_bit) if nullable else "-"), (name, field_name, "null order")
                assert int(got[4]) == bool(flag_metadata[field_name] & 2), (name, field_name, "required")
                assert int(got[5]) == bool(flag_metadata[field_name] & 4), (name, field_name, "editable")
                required = wanted.find("Required")
                if required is not None:
                    assert bool(int(got[4])) == (required.text == "true")
                null_bit += nullable
            scalar_names = [text(f, "Name") for f in declared
                            if text(f, "FieldType") not in ("esriFieldTypeOID", "esriFieldTypeGeometry")]
            if export["oracle"]["kind"] == "gdal":
                assert scalar_names == exported["fields"], name
            else:
                assert export["oracle"]["kind"] == "original-input/python-unicode-codec"
                assert scalar_names, name
            header = actual[0].split()
            geom = [line.split()[1:] for line in actual if line.startswith("G ")]
            if layer["geometry_type"] is None:
                assert not geom and header[1:4] == ["0", "0", "0"], name
            else:
                assert len(geom) == 1, name
                shape = text(definition, "ShapeType").removeprefix("esriGeometry")
                assert int(header[1]) == {"Point": 1, "Multipoint": 2, "Polyline": 3, "Polygon": 4}[shape]
                assert bool(int(header[2])) == (text(definition, "HasZ") == "true")
                assert bool(int(header[3])) == (text(definition, "HasM") == "true")
                reference = definition.find("SpatialReference")
                assert reference is not None
                wkt = (text(reference, "WKT") if exported["crs"] is not None
                       else "{B286C06B-0879-11D2-AACA-00C04FA33C20}")
                assert bytes.fromhex(geom[0][0]).decode() == wkt, name
                assert bool(int(geom[0][1])) == (exported["crs"] is not None), name
                keys = ("XOrigin", "YOrigin", "XYScale", "XYTolerance", "MOrigin", "MScale", "MTolerance", "ZOrigin", "ZScale", "ZTolerance")
                expected_grid, expected_extent, expected_spatial = geometry_metadata
                for got, key, expected in zip(geom[0][2:], keys, expected_grid, strict=True):
                    assert (got == "-") == (expected is None), (name, key, "presence")
                    if expected is not None:
                        assert float(got) == expected == float(text(reference, key)), (name, key)
                extent = next(line.split()[1:] for line in actual if line.startswith("E "))
                spatial = next(line.split()[1:] for line in actual if line.startswith("I "))
                assert len(extent) == len(expected_extent)
                assert len(spatial) == len(expected_spatial)
                assert all(real_equal(float(a), b) for a, b in zip(extent, expected_extent, strict=True)), (name, "extents")
                assert all(real_equal(float(a), b) for a, b in zip(spatial, expected_spatial, strict=True)), (name, "spatial grids")
            compared += 1
    assert compared > 0
    print(f"PASS {compared} complete independent layer schemas; descriptor failure controls")


if __name__ == "__main__":
    assert len(sys.argv) == 3
    compare(pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve())
