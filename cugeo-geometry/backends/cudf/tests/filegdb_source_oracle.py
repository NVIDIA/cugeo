# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare public FileGDB batches with complete independent attribute/WKB rows.

Inputs are the native driver and the canonical corpus. Batches of zero, one,
three and every live row preserve OIDs, masks, bytes and source release lifetime.
"""
import json
import pathlib
import re
import struct
import subprocess
import sys
import shutil
import tempfile
import xml.etree.ElementTree as ET

from filegdb_schema_oracle import definitions, text, verified_manifest, geometry_matches, geometry_origins
from filegdb_datetime_oracle import milliseconds

TYPES = {"SmallInteger": (2, "i"), "Integer": (2, "i"),
         "OID": (3, "q"), "Single": (4, "d"), "Double": (4, "d"),
         "Date": (12, "q"), "String": (5, None), "GUID": (5, None),
         "GlobalID": (5, None), "XML": (5, None), "Blob": (9, None)}


def expected(kind, value):
    if value is None:
        return "-"
    if kind == "Date":
        value = milliseconds(value)
    code = TYPES[kind][1]
    if code:
        return struct.pack("<" + code, value).hex()
    if kind == "Blob":
        return value["hex"]
    return value.encode().hex()


def run(executable, directory, layer, first, count, geometry, names):
    result = subprocess.run([str(executable), str(directory), layer, str(first), str(count),
                             (str(int(geometry)) if isinstance(geometry, bool) else geometry), *names], check=False, capture_output=True, text=True)
    assert result.returncode == 0, (layer, first, count, result.stdout, result.stderr)
    return result.stdout.splitlines()


def encoded_length(n):
    value = bytearray()
    while n >= 128:
        value.append((n & 127) | 128)
        n >>= 7
    return value + bytes([n])

def catalog_definition(directory, transform):
    """Replace the retained Definition cell using the primary GDB_Items layout."""
    from filegdb_offsets_oracle import varuint
    table, index = directory / "a00000004.gdbtable", directory / "a00000004.gdbtablx"
    data, offsets = bytearray(table.read_bytes()), bytearray(index.read_bytes())
    blocks, _, width = struct.unpack_from("<III", offsets, 4)
    for slot in range(16, 16 + blocks * 1024 * width, width):
        offset = int.from_bytes(offsets[slot:slot + width], "little")
        if not offset:
            continue
        assert offset + 4 <= len(data)
        size = struct.unpack_from("<I", data, offset)[0]
        assert size <= len(data) - offset - 4
        record = bytes(data[offset + 4:offset + 4 + size])
        if b"<WKID>3857</WKID>" not in record:
            continue
        mask, = struct.unpack_from("<H", record)
        at = 2 + 32
        for bit, fixed in ((0, False), (1, False), (2, False), (3, True), (4, True), (5, False), (6, False), (7, False)):
            if mask & (1 << bit):
                continue
            if fixed:
                at += 4
            else:
                length, at = varuint(record, at)
                at += length
            assert at <= len(record)
        assert not mask & (1 << 8)
        begin = at
        length, at = varuint(record, at)
        assert length <= len(record) - at
        xml = transform(record[at:at + length])
        record = record[:begin] + encoded_length(len(xml)) + xml + record[at + length:]
        offsets[slot:slot + width] = len(data).to_bytes(width, "little")
        data.extend(struct.pack("<I", len(record)) + record)
        struct.pack_into("<Q", data, 24, len(data))
        struct.pack_into("<I", data, 8, max(struct.unpack_from("<I", data, 8)[0], len(record)))
        table.write_bytes(data)
        index.write_bytes(offsets)
        return
    raise AssertionError("missing independent Definition")


def source_controls(executable, corpus, ordinary, exports):
    from filegdb_catalog_oracle import private_copy
    from filegdb_text_oracle import descriptor_kind
    boundary = corpus / "captured/boundary.gdb"
    declaration = definitions(boundary)["Rings"]
    fields = declaration.findall("GPFieldInfoExs/GPFieldInfoEx")
    oid, = [text(field, "Name") for field in fields if text(field, "FieldType") == "esriFieldTypeOID"]
    captures = json.loads((corpus / "capture-inputs.json").read_text())["captures"]
    reference, = [capture for capture in captures if capture["name"] == "boundary"]
    row = reference["layers"][0]["rows"][0]
    for variant in ("latest", "extent", "esri-latest", "esri-only"):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "model.gdb"
            private_copy(boundary, target)
            def transform(xml):
                if variant == "latest":
                    return xml.replace(b"<WKID>3857</WKID>", b"<WKID>3395</WKID>")
                if variant == "extent":
                    begin = xml.index(b"<SpatialReference")
                    return xml[:begin] + b"<Extent><SpatialReference><WKID>4326</WKID><LatestWKID>4326</LatestWKID></SpatialReference></Extent>" + xml[begin:]
                xml = xml.replace(b"<WKID>3857</WKID>", b"<WKID>102100</WKID>")
                return xml.replace(b"<LatestWKID>3857</LatestWKID>", b"<LatestWKID>0</LatestWKID>") if variant == "esri-only" else xml
            catalog_definition(target, transform)
            output = run(executable, target, "Rings", 0, 1, "metadata", [])
            srid, kind = (102100, 8) if variant == "esri-only" else (3857, 9)
            wanted = [f"M {i} {kind} 1 {srid}" if text(field, "FieldType") == "esriFieldTypeGeometry" else f"M {i} 3 0 0" for i, field in enumerate(fields)]
            assert [line for line in output if line.startswith("M ")] == wanted, (variant, output, wanted)
            output = run(executable, target, "Rings", 0, 1, True, [oid])
            if variant == "esri-only":
                assert output == ["STATUS 25"], output
            else:
                geometry, = [line.split()[2] for line in output if line.startswith("G ")]
                assert geometry_matches(geometry, row["wkb"], geometry_origins(declaration)), (variant, output)
            output = run(executable, target, "Rings", 0, 1, False, [oid])
            assert [line for line in output if line.startswith("V ")] == ["V 0 0 " + struct.pack("<q", row["fid"]).hex()], output
    for variant, logical, modes, names, kinds in (
            ("bigint", "Attributes", (False,), ("OBJECTID", "text"), ("OID", "String")),
            ("relocated", "Points", (False, "compact-budget", "compact-no-overread"),
             ("OBJECTID", "label", "value"), ("OID", "String", "Integer"))):
        with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
            target = pathlib.Path(tmp) / "model.gdb"
            private_copy(corpus / ordinary["path"], target)
            layer, = [layer for layer in ordinary["layers"] if layer["name"] == logical]
            table, index = target / layer["table"], target / layer["index"]
            raw = bytearray(table.read_bytes())
            if variant == "bigint":
                descriptor, at = descriptor_kind(raw, "observed")
                assert descriptor[at] == 5
                descriptor[at] = 13
                struct.pack_into("<Q", raw, 32, len(raw))
                raw.extend(descriptor)
                struct.pack_into("<Q", raw, 24, len(raw))
                table.write_bytes(raw)
                slot = [text(field, "Name") for field in definitions(corpus / ordinary["path"])[logical].findall("GPFieldInfoExs/GPFieldInfoEx")].index("observed")
                metadata = run(executable, target, logical, 0, 4, "metadata", [])
                assert f"M {slot} 8 0 0" in metadata and "M 0 3 0 0" in metadata, metadata
                assert run(executable, target, logical, 0, 4, False, ["observed"]) == ["STATUS 25"]
            else:
                offsets = bytearray(index.read_bytes())
                width, = struct.unpack_from("<I", offsets, 12)
                offset = int.from_bytes(offsets[16:16 + width], "little")
                size, = struct.unpack_from("<I", raw, offset)
                sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "cuda/tests/io"))
                from filegdb_oracle import record_at
                assert exports[logical]["rows"][0]["fid"] == 1
                later = [record_at(raw, offsets, row["fid"])[0] for row in exports[logical]["rows"][1:]]
                position = (64 << 20) + min(value + 4 for value in later if value) - 7
                with table.open("r+b") as stream:
                    stream.seek(position)
                    stream.write(raw[offset:offset + 4 + size])
                    stream.seek(24)
                    stream.write(struct.pack("<Q", position + 4 + size))
                offsets[16:16 + width] = position.to_bytes(width, "little")
                index.write_bytes(offsets)
            rows = exports[logical]["rows"]
            for mode in modes:
                output = run(executable, target, logical, 0, len(rows), mode, names)
                assert output[-1] == "PASS", output
                for slot, (name, kind) in enumerate(zip(names, kinds, strict=True)):
                    wanted = [f"V {slot} {i} " + expected(kind, row["fid"] if kind == "OID" else row["attributes"][name]) for i, row in enumerate(rows)]
                    assert [line for line in output if line.startswith(f"V {slot} ")] == wanted, (variant, mode, output, wanted)
    # Original fixed/scalar bytes and GDAL-projected values are retained; only
    # unused Blob bodies and physical placement change in this format model.
    from filegdb_scalar_oracle import raw_values
    with tempfile.TemporaryDirectory(dir=executable.parent) as tmp:
        target = pathlib.Path(tmp) / "model.gdb"
        private_copy(corpus / ordinary["path"], target)
        layer, = [item for item in ordinary["layers"] if item["name"] == "Attributes"]
        fields = definitions(corpus / ordinary["path"])["Attributes"].findall("GPFieldInfoExs/GPFieldInfoEx")
        rows = exports["Attributes"]["rows"]
        table, index = target / layer["table"], target / layer["index"]
        data, offsets = bytearray(table.read_bytes()), bytearray(index.read_bytes())
        stored = [raw_values(data, offsets, fields, row["fid"]) for row in rows]
        blob, = [text(field, "Name") for field in fields if text(field, "FieldType") == "esriFieldTypeBlob"]
        first = next(item for item in stored if item[blob] is not None)
        for item in stored:
            if item[blob] is not None: item[blob] = b"\0\xff" * (1 << 19)
        def records():
            result = []
            nullable = [field for field in fields if text(field, "IsNullable") == "true"]
            for item in stored:
                mask = sum(1 << bit for bit, field in enumerate(nullable) if item[text(field, "Name")] is None)
                record = bytearray(mask.to_bytes((len(nullable) + 7) // 8, "little"))
                for field in fields:
                    name, kind = text(field, "Name"), text(field, "FieldType").removeprefix("esriFieldType")
                    value = item[name]
                    if kind == "OID" or value is None: continue
                    if kind in ("String", "Blob", "XML", "Geometry"): record.extend(encoded_length(len(value)))
                    record.extend(value)
                result.append(bytes(record))
            return result
        first[blob] += bytes((-sum(map(len, records()))) % 256)
        bounded = records()
        total = sum(map(len, bounded))
        assert total % 256 == 0 and total > 65536
        width, = struct.unpack_from("<I", offsets, 12)
        for row, record in zip(rows, bounded, strict=True):
            assert 1 <= row["fid"] <= 1024
            slot = 16 + (row["fid"] - 1) * width
            offsets[slot:slot + width] = len(data).to_bytes(width, "little")
            data.extend(struct.pack("<I", len(record)) + record)
        struct.pack_into("<Q", data, 24, len(data))
        struct.pack_into("<I", data, 8, max(struct.unpack_from("<I", data, 8)[0], max(map(len, bounded))))
        table.write_bytes(data); index.write_bytes(offsets)
        output = run(executable, target, "Attributes", 0, len(rows), f"compact-allocation:{total}", ["OBJECTID", "text"])
        assert output[-1] == "PASS", output
        for slot, name in enumerate(("OBJECTID", "text")):
            kind = "OID" if slot == 0 else "String"
            wanted = [f"V {slot} {i} " + expected(kind, row["fid"] if slot == 0 else row["attributes"][name])
                      for i, row in enumerate(rows)]
            assert [line for line in output if line.startswith(f"V {slot} ")] == wanted
    print("PASS source CRS authority/direct-child/LatestWKID, BigInteger Opaque, relocated compact budget/allocation full-row controls")


def rejection_controls(executable, corpus, ordinary, exports, admitted_only=False):
    """Returns the number of rejected-geometry inputs read."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tools"))
    from filegdb_file_fixture import rejected_geometry_inputs
    names, kinds = ("OBJECTID", "label", "value"), ("OID", "String", "Integer")
    rows = exports["Points"]["rows"]
    definition = definitions(corpus / ordinary["path"])["Points"]
    origins = geometry_origins(definition)
    table, = [layer["table"] for layer in ordinary["layers"] if layer["name"] == "Points"]
    inputs = 0
    with tempfile.TemporaryDirectory(dir=executable.parent) as temporary:
        for name, directory, rejected, fatal in rejected_geometry_inputs(corpus, pathlib.Path(temporary)):
            if admitted_only and name != "malformed-first": continue
            inputs += 1
            for mode in (("admit",) if admitted_only else (False, "admit")):
                output = run(executable, directory, "Points", 0, len(rows), mode, names)
                if fatal is not None and mode == "admit":
                    assert output == [f"STATUS {fatal}"], (name, output)
                    continue
                assert output[-1] == "PASS", (name, mode, output)
                for column, (field, kind) in enumerate(zip(names, kinds, strict=True)):
                    wanted = [f"V {column} {i} " + expected(kind, row["fid"] if field == "OBJECTID" else row["attributes"][field])
                              for i, row in enumerate(rows)]
                    assert [line for line in output if line.startswith(f"V {column} ")] == wanted, (name, mode, output)
                if mode == "admit":
                    assert [line for line in output if line.startswith("R ")] == [
                        f"R {i} {int(row['fid'] in rejected)}" for i, row in enumerate(rows)], output
                    geometries = [line.split()[2] for line in output if line.startswith("G ")]
                    assert len(geometries) == len(rows)
                    for got, row in zip(geometries, rows, strict=True):
                        want = None if row["fid"] in rejected else row["wkb"]
                        assert geometry_matches(None if got == "-" else got, want, origins), (name, row["fid"], got, want)
            if admitted_only: continue
            strict = run(executable, directory, "Points", 0, len(rows), True, names)
            assert strict == ["STATUS 25" if name == "unsupported-malformed" else "STATUS 23"], (name, strict)
            if fatal is None:
                output = run(executable, directory, "Points", 0, len(rows), "admit-replace:" + table, names)
                assert output == ["STATUS 23"], (name, output)
    return inputs


CONTROL_PARTS = ("captured_0", "captured_1", "source", "rejections", "rest")


def main(executable, corpus, small=False, share=0, shares=1, controls="all", rejections_only=False):
    """Runs the batch reads `i` with i % shares == share (none with shares 0),
    then the captured, negative and control reads of `controls`: "all", none
    (None), or one of CONTROL_PARTS (the captured reads in two shares, the
    source controls, the rejection controls, and the rest)."""
    manifest = verified_manifest(corpus)
    if rejections_only:
        ordinary, = [entry for entry in manifest["databases"] if entry["name"] == "ordinary"]
        exports = {layer["name"]: layer for layer in json.loads((corpus / ordinary["decoded"]).read_text())}
        rejection_controls(executable, corpus, ordinary, exports, admitted_only=True)
        print("PASS public admitted malformed FileGDB rows, complete attributes and released-source geometry")
        return
    batches = cells = geometries = 0
    reads = -1
    for database in manifest["databases"]:
        if small and database["name"] != "ordinary": continue
        directory = corpus / database["path"]
        declared = definitions(directory)
        exports = {layer["name"]: layer for layer in json.loads((corpus / database["decoded"]).read_text())}
        for layer in database["layers"]:
            if small and layer["name"] not in ("Points", "Attributes"): continue
            reference = exports[layer["name"]]
            assert reference["oracle"]["status"] == "passed"
            fields = [(text(field, "Name"), text(field, "FieldType").removeprefix("esriFieldType"))
                      for field in declared[layer["name"]].findall("GPFieldInfoExs/GPFieldInfoEx")]
            fields = [(name, kind) for name, kind in fields if kind in TYPES]
            names = [name for name, _ in fields]
            rows = reference["rows"]
            ranges = [(0, len(rows))] if small else [(0, 0), (0, len(rows))]
            for budget in (() if small else (1, 3)):
                ranges.extend((first, min(budget, len(rows)-first)) for first in range(0, len(rows), budget))
            for first, count in ranges:
                reads += 1
                if not shares or reads % shares != share: continue
                selected = rows[first:first+count]
                geometry = layer["geometry_type"] is not None
                output = run(executable, directory, layer["name"], first, count, geometry, names)
                assert output[-1] == "PASS", (database["name"], layer["name"], first, count, output)
                data = [line.split(" ") for line in output]
                for slot, (name, kind) in enumerate(fields):
                    assert [line for line in data if line[:2] == ["C", str(slot)]] == [["C", str(slot), str(TYPES[kind][0]), str(count)]]
                    wanted = [["V", str(slot), str(position), expected(kind, row["fid"] if kind == "OID" else row["attributes"][name])]
                              for position, row in enumerate(selected)]
                    assert [line for line in data if line[:2] == ["V", str(slot)]] == wanted, (layer["name"], name, first, count, data, wanted)
                    cells += count
                if geometry:
                    wanted = [["G", str(position), row["wkb"] or "-"] for position, row in enumerate(selected)]
                    actual = [line for line in data if line[0] == "G"]
                    assert len(actual) == len(wanted)
                    origins = geometry_origins(declared[layer["name"]])
                    for got, want in zip(actual, wanted, strict=True):
                        assert got[:2] == want[:2] and geometry_matches(
                            None if got[2] == "-" else got[2], None if want[2] == "-" else want[2], origins), (layer["name"], got, want)
                    geometries += count
                batches += 1
            for first, count in ([] if small else [(len(rows)+1, 0), (len(rows), 1)]):
                reads += 1
                if not shares or reads % shares != share: continue
                assert run(executable, directory, layer["name"], first, count, False, names) == ["STATUS 1"]
        if not small:
            assert run(executable, directory, "absent logical layer", 0, 0, False, []) == ["STATUS 1"]
    if small:
        assert batches and cells and geometries
        print(f"PASS small source: {batches} complete batches, {cells} cells, {geometries} geometry rows")
        return
    if shares:
        assert batches and cells and geometries
        print(f"PASS public source share {share}/{shares}: {batches} complete batches, {cells} attribute cells, {geometries} geometry rows")
    if not controls:
        return
    assert controls == "all" or controls in CONTROL_PARTS, controls
    runs = lambda part: controls in ("all", part)
    retained = json.loads((corpus / "capture-inputs.json").read_text())
    captured_batches = captured_rows = empty_wrappers = 0
    captured_reads = -1
    for capture in retained["captures"]:
        for layer in capture["layers"]:
            document = capture["definitions"].get(layer["name"])
            if document is None:
                continue
            definition = ET.fromstring(document)
            if definition.find("ShapeType") is None:
                continue
            captured_reads += 1
            if not runs(f"captured_{captured_reads % 2}"): continue
            fid, = [text(field, "Name") for field in definition.findall("GPFieldInfoExs/GPFieldInfoEx")
                    if text(field, "FieldType") == "esriFieldTypeOID"]
            output = run(executable, corpus / capture["path"], layer["name"], 0, len(layer["rows"]), True, [fid])
            assert output[-1] == "PASS", (capture["name"], layer["name"], output)
            data = [line.split(" ") for line in output]
            wanted = [["V", "0", str(i), struct.pack("<q", row["fid"]).hex()]
                      for i, row in enumerate(layer["rows"])]
            assert [line for line in data if line[:2] == ["V", "0"]] == wanted
            actual = [line for line in data if line[0] == "G"]
            assert len(actual) == len(layer["rows"])
            for i, (got, row) in enumerate(zip(actual, layer["rows"], strict=True)):
                expected_geometry = row["wkb"]
                if expected_geometry and row["state"] == "EMPTY":
                    raw = bytes.fromhex(expected_geometry)
                    if struct.unpack_from("<I", raw, 1)[0] % 1000 in (4, 5, 6):
                        # Zero encoded parts have no retained child EMPTY wrapper.
                        normalized = (raw[:5] + struct.pack("<I", 0)).hex()
                        empty_wrappers += expected_geometry != normalized
                        expected_geometry = normalized
                assert got[:2] == ["G", str(i)] and geometry_matches(
                    None if got[2] == "-" else got[2], expected_geometry, geometry_origins(definition)), (capture["name"], layer["name"], got, expected_geometry)
            captured_batches += 1
            captured_rows += len(layer["rows"])
    if runs("captured_0") or runs("captured_1"):
        assert captured_batches and captured_rows
        print(f"PASS captured source: {captured_batches} batches, {captured_rows} full geometry/OID rows, {empty_wrappers} zero-part EMPTY wrapper models")
    ordinary, = [entry for entry in manifest["databases"] if entry["name"] == "ordinary"]
    exports = {layer["name"]: layer for layer in json.loads((corpus / ordinary["decoded"]).read_text())}
    if runs("source"):
        source_controls(executable, corpus, ordinary, exports)
    if runs("rejections"):
        inputs = rejection_controls(executable, corpus, ordinary, exports)
        assert inputs
        print(f"PASS rejected geometry controls: {inputs} malformed or unsupported Points inputs")
    if not runs("rest"):
        return
    capture, = [capture for capture in retained["captures"] if capture["name"] == "xml-globalid"]
    layer, = [layer for layer in capture["layers"] if layer["name"] == "Attr_é水"]
    names = ["OBJECTID", *layer["columns"]]
    output = run(executable, corpus / capture["path"], layer["name"], 0, len(layer["rows"]), False, names)
    assert output[-1] == "PASS", output
    data = [line.split(" ") for line in output]
    for slot, name in enumerate(names):
        wanted = [["V", str(slot), str(position), expected("OID" if slot == 0 else "String", row["fid"] if slot == 0 else row["attributes"][name])]
                  for position, row in enumerate(layer["rows"])]
        assert [line for line in data if line[:2] == ["V", str(slot)]] == wanted, (name, data, wanted)
    for negative in manifest["negatives"]:
        directory = corpus / negative["path"]
        logical, = definitions(directory)
        code = 25 if negative["category"] == "unsupported" else 23
        assert run(executable, directory, logical, 0, 0, False, []) == [f"STATUS {code}"], negative
    directory = corpus / ordinary["path"]
    points, = [layer for layer in ordinary["layers"] if layer["name"] == "Points"]
    assert run(executable, directory, "Points", 0, 1, "allocation", ["OBJECTID"]) == ["STATUS 17"]
    point_rows = next(layer["rows"] for layer in json.loads((corpus / ordinary["decoded"]).read_text()) if layer["name"] == "Points")
    assert run(executable, directory, "Points", 0, len(point_rows), "no-data-allocation", []) == ["PASS"]
    with tempfile.TemporaryDirectory(dir=executable.parent) as temporary:
        target = pathlib.Path(temporary) / "source.gdb"
        shutil.copytree(directory, target)
        assert run(executable, target, "Points", 0, 1, "replace:" + points["table"], ["OBJECTID"]) == ["STATUS 23"]
    with tempfile.TemporaryDirectory(dir=executable.parent) as temporary:
        target = pathlib.Path(temporary) / "source.gdb"
        shutil.copytree(directory, target)
        attributes, = [layer for layer in ordinary["layers"] if layer["name"] == "Attributes"]
        table = target / attributes["table"]
        from filegdb_text_oracle import descriptor_kind
        raw = bytearray(table.read_bytes())
        descriptor, at = descriptor_kind(raw, "observed")
        assert descriptor[at] == 5
        descriptor[at] = 14
        struct.pack_into("<Q", raw, 32, len(raw))
        raw.extend(descriptor)
        struct.pack_into("<Q", raw, 24, len(raw))
        table.write_bytes(raw)
        assert run(executable, target, "Attributes", 0, 1, "unsupported-allocation", ["observed"]) == ["STATUS 25"]
        output = run(executable, target, "Attributes", 0, 4, False, ["OBJECTID", "text"])
        assert output[-1] == "PASS", output
    print(f"PASS public source controls: four actual XML/GlobalID rows; six canonical negatives; allocation/refusal-order/replacement controls; original-input Unicode models retain their qualification")


if __name__ == "__main__":
    assert len(sys.argv) in (3, 4)
    # --small; --share=<i>/<n>: the batch reads i % n only; --controls: the
    # captured, negative and control reads only; --controls=<part>: one of
    # CONTROL_PARTS only.
    option = sys.argv[3] if len(sys.argv) == 4 else None
    share, shares, controls = 0, 1, "all"
    if option is not None and option.startswith("--controls"):
        shares = 0
        if option != "--controls":
            controls = option.removeprefix("--controls=")
            assert controls in CONTROL_PARTS, option
    elif option is not None and option not in ("--small", "--rejections"):
        assert option.startswith("--share="), option
        selector = re.fullmatch(r"--share=([0-9]+)/([0-9]+)", option)
        assert selector, option
        share, shares = map(int, selector.groups())
        assert share < shares, option
        controls = None
    main(pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), option == "--small",
         share, shares, controls, rejections_only=option == "--rejections")
