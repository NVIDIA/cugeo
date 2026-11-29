# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare native FileGDB test cases from canonical independent records.

Takes a corpus directory and a build output directory. Every manifest hash is
checked before writing nonempty full and small family case files. No reference
service, CUDA execution or cuDF code is used in preparation.

With --public-header, output is a C header containing retained Point and polygon
fields, quantization and geometry from independent GDAL WKB for installed clients.
--check compares that generated header without writing it.
"""
import hashlib
import argparse
import json
import pathlib
import struct
import sys
import xml.etree.ElementTree as ET


def checked_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["sha256"], "empty independent FileGDB inventory"
    for name, digest in manifest["sha256"].items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve()), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    retained = json.loads((root / "capture-inputs.json").read_text())
    assert retained["raw"]
    assert all(manifest["sha256"][name] == digest for name, digest in retained["raw"].items())
    return manifest, retained


def record_at(table, index, fid):
    blocks, _, width = struct.unpack_from("<III", index, 4)
    footer = 16 + blocks * 1024 * width
    words = struct.unpack_from("<I", index, footer)[0]
    bitmap = int.from_bytes(index[footer + 16:footer + 16 + words * 4], "little")
    block, slot = divmod(fid - 1, 1024)
    assert not words or bitmap & (1 << block)
    rank = (bitmap & ((1 << block) - 1)).bit_count() if words else block
    at = 16 + (rank * 1024 + slot) * width
    offset = int.from_bytes(index[at:at + width], "little")
    assert offset
    size = struct.unpack_from("<I", table, offset)[0]
    payload = table[offset + 4:offset + 4 + size]
    assert len(payload) == size
    return offset, payload


def geometry_field(payload, definition):
    fields = definition.findall("GPFieldInfoExs/GPFieldInfoEx")
    assert fields
    # These generated spatial tables put Geometry before any stored attribute;
    # OID is implicit. This model locates bytes, never decodes geometry.
    stored = [field for field in fields if field.findtext("FieldType") != "esriFieldTypeOID"]
    assert stored and stored[0].findtext("FieldType") == "esriFieldTypeGeometry"
    nullable = [field for field in fields if field.findtext("IsNullable") == "true"]
    at = (len(nullable) + 7) // 8
    assert at <= len(payload)
    geometry = stored[0]
    if geometry in nullable:
        bit = nullable.index(geometry)
        if payload[bit // 8] & (1 << (bit % 8)):
            return False, b""
    size = 0
    for shift in range(0, 35, 7):
        assert at < len(payload)
        byte = payload[at]
        at += 1
        size |= (byte & 127) << shift
        if byte < 128:
            break
    else:
        raise AssertionError("unbounded geometry length")
    assert size <= len(payload) - at
    return True, payload[at:at + size]


def definitions(directory):
    import re
    data = (directory / "a00000004.gdbtable").read_bytes()
    result = {}
    for match in re.finditer(rb"<(?:typens:)?(DEFeatureClassInfo|DETableInfo)\b.*?</(?:typens:)?\1>", data, re.S):
        definition = ET.fromstring(match.group())
        name = definition.findtext("Name")
        assert name and name not in result
        result[name] = definition
    assert result
    return result


def cases(root, manifest, retained, family):
    records = []
    sources = []
    for database in manifest["databases"]:
        directory = root / database["path"]
        declarations = definitions(directory)
        exports = {layer["name"]: layer for layer in json.loads((root / database["decoded"]).read_text())}
        for layer in database["layers"]:
            if layer["geometry_type"] is not None:
                sources.append((database["name"], directory, layer["table"], declarations[layer["name"]], exports[layer["name"]], {}))
    for capture in retained["captures"]:
        independent = json.loads((root / capture["decoded"]).read_text())
        assert independent == capture["layers"]
        for layer in independent:
            document = capture["definitions"].get(layer["name"])
            if document is None:
                assert not any(row["wkb"] for row in layer["rows"]), layer["name"]
                continue
            definition = ET.fromstring(document)
            if definition.find("ShapeType") is None:
                assert not any(row["wkb"] for row in layer["rows"]), layer["name"]
                continue
            table_id, = [item["id"] for item in capture["catalog"]["system"] if item["name"] == layer["name"]]
            table_name = f"a{table_id:08x}.gdbtable"
            captured_records = {row["fid"]: row for row in capture["records"] if row["table"] == table_name}
            sources.append((capture["name"], root / capture["path"], table_name, definition, layer, captured_records))
    for name, directory, table_name, definition, layer, captured in sources:
        shape = definition.findtext("ShapeType").removeprefix("esriGeometry")
        declared = {"Point": 1, "Multipoint": 4, "Polyline": 5, "Polygon": 6}[shape]
        group = "points" if declared in (1, 4) else "lines" if declared == 5 else "polygons"
        if group != family:
            continue
        table = (directory / table_name).read_bytes()
        index = (directory / pathlib.Path(table_name).with_suffix(".gdbtablx")).read_bytes()
        reference = definition.find("SpatialReference")
        assert reference is not None
        origin = [float(reference.findtext(key, "0")) for key in ("XOrigin", "YOrigin", "ZOrigin", "MOrigin")]
        scale = [float(reference.findtext(key, "1")) for key in ("XYScale", "XYScale", "ZScale", "MScale")]
        for row in layer["rows"]:
            offset, payload = record_at(table, index, row["fid"])
            if captured:
                record = captured[row["fid"]]
                assert offset == record["offset"] and payload.hex() == record["payload_hex"]
            present, raw = geometry_field(payload, definition)
            state = row.get("state", "NULL" if row["wkb"] is None else "EMPTY" if not row["coordinates"] else "PRESENT")
            assert present == (state != "NULL")
            label = f"{name}/{layer['name'].encode().hex()}/{row['fid']}"
            values = [label, str(declared), "3", str(int(present)), raw.hex() or "-", row["wkb"] or "-"]
            values.extend(format(value, ".17g") for value in (*origin, *scale))
            values.append(format(4 * sys.float_info.epsilon, ".17g"))
            records.append((state, len(row["coordinates"]), " ".join(values)))
    assert records, f"empty {family} oracle selection"
    return records


def main(root, output):
    manifest, retained = checked_manifest(root)
    output.mkdir(parents=True, exist_ok=True)
    for family in ("points", "lines", "polygons"):
        rows = cases(root, manifest, retained, family)
        selected = {}
        for state, vertices, line in rows:
            if vertices <= 16 and (state not in selected or vertices < selected[state][0]):
                selected[state] = (vertices, line)
        assert selected
        full = [row[2] for row in rows]
        small = [value[1] for value in selected.values()]
        for suffix, lines in (("", full), ("_small", small)):
            (output / ("filegdb_" + family + suffix + ".cases")).write_text("\n".join(lines) + "\n")
        print(f"PREPARED {family}: {len(full)} complete independent rows, {len(small)} small representatives")


def public_header(root):
    """C/C++ installed-client inputs and geometry from retained GDAL WKB."""
    manifest, retained = checked_manifest(root)
    lines = ["// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
             "// SPDX-License-Identifier: Apache-2.0", "",
             "/* Generated by tests/io/filegdb_oracle.py --public-header from retained GDAL rows. */"]

    def array(ctype, name, values):
        values = [value.hex() if isinstance(value, float) else str(value) for value in values]
        lines.append(f"static const {ctype} {name}[]={{" + ",".join(values) + "};")

    for group, layer, prefix in (("points", "Points", "fg_point"), ("polygons", "Polygons", "fg_polygon")):
        rows = [line.split() for _, _, line in cases(root, manifest, retained, group)
                if line.startswith(f"ordinary/{layer.encode().hex()}/")]
        present, = [row for row in rows if row[0].endswith("/1")]
        empty, = [row for row in rows if row[0].endswith("/2")]
        array("unsigned char", prefix + "_data", bytes.fromhex(present[4]))
        array("unsigned char", prefix + "_empty", bytes.fromhex(empty[4]))
        array("double", prefix + "_origin", map(float, present[6:10]))
        array("double", prefix + "_scale", map(float, present[10:14]))
        wkb, at = bytes.fromhex(present[5]), 0
        coordinates, parts, rings = [], [0], [0]

        def read(fmt):
            nonlocal at
            value, = struct.unpack_from("<" + fmt, wkb, at)
            at += struct.calcsize("<" + fmt)
            return value

        def geometry():
            assert read("B") == 1
            family = read("I")
            assert family in (1, 3, 6)
            if family == 6:
                for _ in range(read("I")):
                    geometry()
                return
            for _ in range(1 if family == 1 else read("I")):
                for _ in range(1 if family == 1 else read("I")):
                    coordinates.extend((read("d"), read("d"), 0., 0.))
                rings.append(len(coordinates) // 4)
            parts.append(len(rings) - 1)

        geometry()
        assert at == len(wkb) and coordinates
        array("double", prefix + "_coordinates", coordinates)
        if group == "polygons":
            array("uint64_t", prefix + "_parts", parts)
            array("uint64_t", prefix + "_rings", rings)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--public-header", action="store_true", help="write the installed-client C fixture instead of case lists")
    parser.add_argument("--check", action="store_true", help="compare the public header without writing")
    args = parser.parse_args()
    if args.public_header:
        content = public_header(args.root.resolve())
        if args.check:
            assert args.output.read_text() == content, "generated public FileGDB fixture differs"
            print("CHECKED public FileGDB fixture against retained GDAL inputs/geometry")
        else:
            args.output.write_text(content)
    else:
        assert not args.check, "--check requires --public-header"
        main(args.root.resolve(), args.output.resolve())
