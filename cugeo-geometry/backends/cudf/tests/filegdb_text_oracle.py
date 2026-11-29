# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Variable-column checks using GDAL captures and original-byte models.

Merge representative; giant extents and allocation sweeps are nightly. No
reference service is invoked. XML/GlobalID byte models are not GDAL captures.
"""
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import uuid

from filegdb_schema_oracle import definitions, text, verified_manifest
from filegdb_scalar_oracle import run


def value(kind, value):
    if value is None:
        return None
    return bytes.fromhex(value["hex"]) if kind == "Blob" else value.encode()


def check(output, names, kinds, expected, materialized=True, first_slot=0):
    assert output[-1] == "PASS", output
    data = [line.split() for line in output]
    assert [bytes.fromhex(line[2]).decode() for line in data if line[0] == "F"][first_slot:] == names
    for slot, (name, kind) in enumerate(zip(names, kinds, strict=True), start=first_slot):
        wanted = []
        nulls = 0
        for row in expected:
            payload = value(kind, row["attributes"][name])
            nulls += payload is None
            tokens = [str(row["fid"]), str(int(payload is not None))]
            if payload is None: tokens.append("-")
            elif payload: tokens.append(payload.hex())
            wanted.append(tokens)
        assert [line[2:] for line in data if line[:2] == ["V", str(slot)]] == wanted, (name, data, wanted)
        counts = [line[2:] for line in data if line[:2] == ["C", str(slot)]]
        assert counts == ([[str(len(expected)), str(nulls)]] if materialized else [])


def capture_types(output, capture, layer, table_name, raw_table, fid_name):
    data = [line.split() for line in output]
    names = [fid_name, *layer["columns"]]
    tags = {item["field"]: item for item in capture["field_tags"] if item["table"] == table_name}
    assert [bytes.fromhex(line[2]).decode() for line in data if line[0] == "F"] == names
    assert [int(line[3]) for line in data if line[0] == "F"] == [6, *[tags[name]["tag"] for name in layer["columns"]]]
    expected = [["T", "0", "int64", "0"]]
    for slot, name in enumerate(layer["columns"], start=1):
        tag = tags[name]
        at = tag["tag_file_offset"]
        assert raw_table[at] == tag["tag"]
        flag = raw_table[at + (5 if tag["tag"] == 4 else 2)]
        expected.append(["T", str(slot), "string", str(flag & 1)])
    assert [line for line in data if line[0] == "T"] == expected


def compare_captures(exe, corpus, manifest):
    retained = json.loads((corpus / "capture-inputs.json").read_text())
    total = 0
    for name in ("xml-globalid", "xml-catalog-baseline"):
        capture = next(item for item in retained["captures"] if item["name"] == name)
        entry = next(item for item in manifest["captures"] if item["name"] == name)
        layers = json.loads((corpus / entry["decoded"]).read_text())
        assert layers == capture["layers"] and layers
        directory = corpus / entry["path"]
        for layer in layers:
            table_id, = [item["id"] for item in capture["catalog"]["system"] if item["name"] == layer["name"]]
            table_name = f"a{table_id:08x}.gdbtable"
            table, index = directory / table_name, directory / f"a{table_id:08x}.gdbtablx"
            tags = {item["field"]: item["tag"] for item in capture["field_tags"] if item["table"] == table_name}
            names, rows = layer["columns"], layer["rows"]
            assert names and rows
            kinds = [{4: "String", 11: "GlobalID", 12: "XML"}[tags[field]] for field in names]
            raw_table = table.read_bytes()
            first_field = struct.unpack_from("<Q", raw_table, 32)[0] + 14
            size = raw_table[first_field] * 2
            fid_name = raw_table[first_field + 1:first_field + 1 + size].decode("utf-16-le")
            at = first_field + 1 + size
            at += 1 + 2 * raw_table[at]
            assert raw_table[at:at + 3] == b"\x06\x04\x02"
            output = run(exe, table, index, "normal", [fid_name, *names])
            assert output[-1] == "PASS", (name, layer["name"], output)
            capture_types(output, capture, layer, table_name, raw_table, fid_name)
            data = [line.split() for line in output]
            assert [line[2:] for line in data if line[:2] == ["V", "0"]] == [[str(row["fid"]), "1", struct.pack("<q", row["fid"]).hex()] for row in rows]
            assert [line[2:] for line in data if line[:2] == ["C", "0"]] == [[str(len(rows)), "0"]]
            check(output, names, kinds, rows, first_slot=1)
            records = [record for record in capture["records"] if record["table"] == table_name]
            if records:
                assert [record["fid"] for record in records] == [row["fid"] for row in rows]
                for record in records:
                    at = record["offset"]
                    payload = bytes.fromhex(record["payload_hex"])
                    assert struct.unpack_from("<I", raw_table, at)[0] == len(payload)
                    assert raw_table[at + 4:at + 4 + len(payload)] == payload
                payload_rows = [{"fid": row["fid"], "attributes": {"xml": row["attributes"]["xml"], "gid": {"hex": uuid.UUID(row["attributes"]["gid"]).bytes_le.hex()}}} for row in rows]
                check(run(exe, table, index, "normal", ["p:xml", "p:gid"]), names, ["XML", "Blob"], payload_rows, materialized=False)
                assert run(exe, table, index, "variable-row-limit", [fid_name, *names]) == ["STATUS 4"]
                assert run(exe, table, index, "allocation", names) == ["STATUS 17"]
            else:
                assert capture["evidence"]["system_record_spans"].startswith("unavailable:")
            total += len(rows)
            print(f"PASS {name}/{layer['name']}: {len(rows)} complete GDAL rows/types/masks; independent record spans {'captured' if records else 'unavailable'}")
    assert total > 0
    print(f"PASS {total} canonical GDAL attribute rows; controlled raw payloads and extent/allocation order checked")


def descriptor_kind(table, name):
    start = struct.unpack_from("<Q", table, 32)[0]
    n = struct.unpack_from("<I", table, start)[0]
    descriptor = bytearray(table[start:start + n + 4])
    encoded = name.encode("utf-16-le")
    needle = bytes([len(encoded) // 2]) + encoded
    assert descriptor.count(needle) == 1
    at = descriptor.index(needle) + len(needle)
    at += 1 + descriptor[at] * 2
    return descriptor, at


def compare(exe, corpus, small=False, share=0, shares=1, captures=True):
    """Checks the text layers `i` with i % shares == share (none with shares
    0), then, with `captures`, the GDAL captures; `captures` also runs the
    wide models first."""
    if captures:
        assert subprocess.check_output([str(exe), "--wide-model"], text=True, timeout=30).strip() == "PASS independent wide variable byte models"
    manifest = verified_manifest(corpus)
    utf8_layers = 0
    batches = values = controls = models = 0
    provenance = {}
    layers = -1
    for database in manifest["databases"]:
        if small and database["name"] != "ordinary" and "utf16" not in database["path"]: continue
        directory = corpus / database["path"]
        xml = definitions(directory)
        exports = {layer["name"]: layer for layer in json.loads((corpus / database["decoded"]).read_text())}
        for layer in database["layers"]:
            if small and layer["name"] not in ("Attributes", "Text"): continue
            fields = xml[layer["name"]].findall("GPFieldInfoExs/GPFieldInfoEx")
            selected = [(text(f, "Name"), text(f, "FieldType").removeprefix("esriFieldType")) for f in fields if text(f, "FieldType").removeprefix("esriFieldType") in ("String", "Blob", "GUID", "GlobalID", "XML")]
            if not selected: continue
            layers += 1
            if not shares or layers % shares != share: continue
            names, kinds = map(list, zip(*selected))
            table, index = directory / layer["table"], directory / layer["index"]
            reference = exports[layer["name"]]
            assert reference["oracle"]["status"] == "passed"
            origin = reference["oracle"]["kind"]
            assert origin in ("gdal", "original-input/python-unicode-codec")
            if origin != "gdal": assert reference["gdal_export"]["status"] == "unavailable"
            for mode in (("normal",) if small else ("normal", "reverse", "empty", "high")):
                expected = reference["rows"] if mode in ("normal", "high") else reference["rows"][::-1] if mode == "reverse" else []
                check(run(exe, table, index, mode, names), names, kinds, expected)
                batches += 1
                values += len(expected) * len(names)
                provenance[origin] = provenance.get(origin, 0) + len(expected) * len(names)
            if small: continue
            if layer["name"] == "Attributes":
                check(run(exe, table, index, "nulls", names), names, kinds, [reference["rows"][1]])
                batches += 1
                values += len(names)
                provenance[origin] = provenance.get(origin, 0) + len(names)
                # GlobalID has the same 16-byte layout as GUID; change only
                # the original descriptor kind, retain independently captured values.
                with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
                    target = pathlib.Path(tmp)
                    data = bytearray(table.read_bytes())
                    descriptor, at = descriptor_kind(data, "guid")
                    assert descriptor[at] == 10
                    descriptor[at] = 11
                    struct.pack_into("<Q", data, 32, len(data))
                    data.extend(descriptor)
                    struct.pack_into("<Q", data, 24, len(data))
                    (target / "table").write_bytes(data)
                    (target / "index").write_bytes(index.read_bytes())
                    check(run(exe, target / "table", target / "index", "normal", ["guid"]), ["guid"], ["GlobalID"], reference["rows"])
                    models += 1
            if layer["name"] != "Text": continue
            encoding = "utf-8" if "utf8" in database["path"] else "utf-16-le"
            original = reference["rows"][0]["attributes"]["text"].encode(encoding)
            for operation in ("invalid", "embedded-nul"):
                with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
                    target = pathlib.Path(tmp)
                    data = bytearray(table.read_bytes())
                    assert data.count(original) == 1
                    at = data.index(original)
                    if operation == "invalid":
                        if encoding == "utf-8": data[at + 1] = 0x41
                        else: data[at:at + 2] = b"\x00\xdc"
                    else:
                        # A Unicode scalar of the original encoded width is
                        # replaced by U+0000, preserving every following byte.
                        if encoding == "utf-8": data[at + 2] = 0
                        else: data[at + 2:at + 4] = b"\0\0"
                    (target / "table").write_bytes(data)
                    (target / "index").write_bytes(index.read_bytes())
                    output = run(exe, target / "table", target / "index", "normal", ["text"])
                    if operation == "invalid":
                        assert output == ["STATUS 23"]
                        controls += 1
                    else:
                        raw = bytes(data[at:at + len(original)]).decode(encoding)
                        check(output, ["text"], ["String"], [{"fid": 1, "attributes": {"text": raw}}])
                        models += 1
            if encoding == "utf-8":
                utf8_layers += 1
                assert run(exe, table, index, "variable-row-limit", ["OBJECTID", "text"]) == ["STATUS 4"]
                controls += 1
                for table_utf8 in (True, False):
                    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
                        target = pathlib.Path(tmp)
                        data = bytearray(table.read_bytes())
                        descriptor, at = descriptor_kind(data, "text")
                        assert descriptor[at] == 4
                        descriptor[at:at + 5] = b"\x0c\0"
                        assert descriptor[at + 3] == 0
                        del descriptor[at + 3]
                        assert descriptor[9] & 1
                        if not table_utf8:
                            descriptor[9] &= ~1
                        struct.pack_into("<I", descriptor, 0, len(descriptor) - 4)
                        struct.pack_into("<Q", data, 32, len(data))
                        data.extend(descriptor)
                        struct.pack_into("<Q", data, 24, len(data))
                        (target / "table").write_bytes(data)
                        (target / "index").write_bytes(index.read_bytes())
                        check(run(exe, target / "table", target / "index", "normal", ["text"]), ["text"], ["XML"], reference["rows"])
                        models += 1
    if small:
        assert batches and values
        print(f"PASS small text: {batches} batches, {values} complete values/masks ({provenance})")
        return
    if shares:
        assert batches and values
        print(f"PASS text share {share}/{shares}: {batches} batches; {values} complete values/masks ({provenance}); {controls} encoding controls; {models} independent original-byte models")
    assert not utf8_layers or (controls and models)
    if shares == 1:
        assert utf8_layers
    if not captures:
        return
    compare_captures(exe, corpus, manifest)


if __name__ == "__main__":
    assert len(sys.argv) in (3, 4)
    # --small; --share=<i>/<n>: the text layers i % n only; --captures: the
    # wide models and the GDAL captures only.
    option = sys.argv[3] if len(sys.argv) == 4 else None
    share, shares, captures = 0, 1, True
    if option == "--captures":
        shares = 0
    elif option is not None and option != "--small":
        assert option.startswith("--share="), option
        selector = re.fullmatch(r"--share=([0-9]+)/([0-9]+)", option)
        assert selector, option
        share, shares = map(int, selector.groups())
        assert share < shares, option
        captures = False
    compare(pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), option == "--small",
            share, shares, captures)
