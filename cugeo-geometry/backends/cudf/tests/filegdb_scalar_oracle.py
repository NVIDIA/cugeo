# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private fixed-column oracle: independent GDAL rows and original record bytes.

Merge representative; exhaustive extent/allocation sweeps are nightly. Takes
an executable and read-only corpus path, with no reference service dependency.
"""
import json
import pathlib
import struct
import subprocess
import sys
import tempfile

from filegdb_schema_oracle import definitions, text

STORED = {"SmallInteger": "h", "Integer": "i", "Single": "f", "Double": "d", "OID": "q"}
FIXED = {"SmallInteger": "i", "Integer": "i", "Single": "d", "Double": "d", "OID": "q"}
WIDTHS = {"SmallInteger": 2, "Integer": 4, "Single": 4, "Double": 8,
          "Date": 8, "GUID": 16, "GlobalID": 16}


def raw_values(table, index, fields, fid):
    """FGDB-Spec row model over original bytes; never consumes cuGeo spans."""
    present, _, width = struct.unpack_from("<III", index, 4)
    footer = 16 + present * 1024 * width
    words = struct.unpack_from("<I", index, footer)[0]
    bitmap = int.from_bytes(index[footer + 16:], "little")
    block, slot = divmod(fid - 1, 1024)
    rank = (bitmap & ((1 << block) - 1)).bit_count() if words else block
    assert not words or bitmap & (1 << block)
    start = 16 + (rank * 1024 + slot) * width
    at = int.from_bytes(index[start:start + width], "little")
    size = struct.unpack_from("<I", table, at)[0]
    row = table[at + 4:at + 4 + size]
    nullable = [f for f in fields if text(f, "IsNullable") == "true"]
    mask_bytes = (len(nullable) + 7) // 8
    mask = int.from_bytes(row[:mask_bytes], "little")
    at, bit, result = mask_bytes, 0, {}
    for field in fields:
        name, kind = text(field, "Name"), text(field, "FieldType").removeprefix("esriFieldType")
        null = False
        if text(field, "IsNullable") == "true":
            null = bool(mask & (1 << bit))
            bit += 1
        if kind == "OID":
            result[name] = struct.pack("<q", fid)
        elif null:
            result[name] = None
        else:
            if kind in ("Geometry", "String", "Blob", "XML"):
                size = 0
                for shift in range(0, 35, 7):
                    byte = row[at]
                    at += 1
                    size |= (byte & 127) << shift
                    if byte < 128:
                        break
            else:
                size = WIDTHS[kind]
            result[name] = row[at:at + size]
            assert len(result[name]) == size
            at += size
    assert at == len(row)
    return result


def run(exe, table, index, mode, names):
    return subprocess.check_output([str(exe), str(table), str(index), mode, *names], text=True, timeout=30).splitlines()


def managed_raster_model(exe, corpus):
    manifest = json.loads((corpus / "manifest.json").read_text())
    database = manifest["databases"][0]
    directory = corpus / database["path"]
    layer = next(layer for layer in database["layers"] if layer["name"] == "Attributes")
    reference = next(layer for layer in json.loads((corpus / database["decoded"]).read_text()) if layer["name"] == "Attributes")
    fields = definitions(directory)["Attributes"].findall("GPFieldInfoExs/GPFieldInfoEx")
    data = bytearray((directory / layer["table"]).read_bytes())
    offsets = bytearray((directory / layer["index"]).read_bytes())
    start = struct.unpack_from("<Q", data, 32)[0]
    size = struct.unpack_from("<I", data, start)[0]
    descriptor = bytearray(data[start:start + size + 4])
    def utf16(value):
        encoded = value.encode("utf-16-le")
        return bytes([len(encoded) // 2]) + encoded
    anchor = utf16("text")
    assert descriptor.count(anchor) == 1
    assert [text(f, "Name") for f in fields[:2]] == ["OBJECTID", "text"]
    # FGDB-Spec managed raster: nonnullable Int32 reference, no coordinate grid.
    raster = utf16("raster") + b"\0\x09\0\0" + utf16("Raster Column") + b"\0\0\0\x01"
    at = descriptor.index(anchor)
    descriptor[at:at] = raster
    struct.pack_into("<H", descriptor, 12, struct.unpack_from("<H", descriptor, 12)[0] + 1)
    struct.pack_into("<I", descriptor, 0, len(descriptor) - 4)
    mask_bytes = (sum(text(f, "IsNullable") == "true" for f in fields) + 7) // 8
    width = struct.unpack_from("<I", offsets, 12)[0]
    assert width == 5 and [row["fid"] for row in reference["rows"]] == [1, 2, 3, 4]
    for row in reference["rows"]:
        slot = 16 + (row["fid"] - 1) * width
        begin = int.from_bytes(offsets[slot:slot + width], "little")
        size = struct.unpack_from("<I", data, begin)[0]
        record = data[begin + 4:begin + 4 + size]
        record[mask_bytes:mask_bytes] = struct.pack("<i", row["fid"] * 17)
        offsets[slot:slot + width] = len(data).to_bytes(width, "little")
        data.extend(struct.pack("<I", len(record)) + record)
        struct.pack_into("<I", data, 8, max(struct.unpack_from("<I", data, 8)[0], len(record)))
    struct.pack_into("<Q", data, 32, len(data))
    data.extend(descriptor)
    struct.pack_into("<Q", data, 24, len(data))
    struct.pack_into("<I", data, 8, max(struct.unpack_from("<I", data, 8)[0], len(descriptor)))
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        target = pathlib.Path(tmp)
        (target / "table").write_bytes(data)
        (target / "index").write_bytes(offsets)
        output = run(exe, target / "table", target / "index", "normal", ["OBJECTID", "small"])
        assert output[-1] == "PASS", output
        parsed = [line.split() for line in output]
        assert [line for line in parsed if line[0] == "F"] == [["F", "0", "OBJECTID".encode().hex(), "6"], ["F", "1", "small".encode().hex(), "0"]]
        for column, name in enumerate(("OBJECTID", "small")):
            expected = []
            for row in reference["rows"]:
                value = row["fid"] if column == 0 else row["attributes"][name]
                expected.append([str(row["fid"]), str(int(value is not None)), "-" if value is None else struct.pack("<q" if column == 0 else "<i", value).hex()])
            assert [line[2:] for line in parsed if line[:2] == ["V", str(column)]] == expected, (name, parsed, expected)
            assert [line[2:] for line in parsed if line[:2] == ["C", str(column)]] == [["4", str(sum(row["attributes"][name] is None for row in reference["rows"]) if column else 0)]]
        assert run(exe, target / "table", target / "index", "normal", ["raster"]) == ["STATUS 25"]
    return 1


def compare(exe, corpus, small=False):
    manifest = json.loads((corpus / "manifest.json").read_text())
    batches = values = 0
    for database in manifest["databases"]:
        if small and database["name"] != "ordinary": continue
        directory = corpus / database["path"]
        xml = definitions(directory)
        exports = {layer["name"]: layer for layer in json.loads((corpus / database["decoded"]).read_text())}
        for layer in database["layers"]:
            if small and layer["name"] != "Attributes": continue
            fields = xml[layer["name"]].findall("GPFieldInfoExs/GPFieldInfoEx")
            names, kinds = [], []
            for field in fields:
                name, kind = text(field, "Name"), text(field, "FieldType").removeprefix("esriFieldType")
                names.append(name if kind in FIXED else "p:" + name)
                kinds.append(kind)
            table, index = directory / layer["table"], directory / layer["index"]
            reference = exports[layer["name"]]
            assert reference["oracle"]["status"] == "passed"
            for mode in (("normal",) if small else ("normal", "reverse", "empty")):
                expected = reference["rows"]
                if mode == "reverse": expected = expected[::-1]
                if mode == "empty": expected = []
                output = run(exe, table, index, mode, names)
                assert output[-1] == "PASS", (layer["name"], mode, output)
                data = [line.split() for line in output]
                actual_fields = [bytes.fromhex(line[2]).decode() for line in data if line[0] == "F"]
                assert actual_fields == [name.removeprefix("p:") for name in names]
                raw = [raw_values(table.read_bytes(), index.read_bytes(), fields, row["fid"]) for row in expected]
                for slot, (name, kind) in enumerate(zip(actual_fields, kinds, strict=True)):
                    got = [line[2:] for line in data if line[:2] == ["V", str(slot)]]
                    wanted = []
                    for row, model in zip(expected, raw, strict=True):
                        payload = model[name]
                        if kind in FIXED:
                            value = row["fid"] if kind == "OID" else row["attributes"][name]
                            from_gdal = None if value is None else struct.pack("<" + FIXED[kind], value)
                            assert payload == (None if value is None else struct.pack("<" + STORED[kind], value)), (layer["name"], name, row["fid"])
                            payload = from_gdal
                        wanted.append([str(row["fid"]), str(int(payload is not None)), "-" if payload is None else payload.hex()])
                    # Empty present payloads have no token after the validity bit.
                    assert got == [line if line[-1] else line[:-1] for line in wanted], (layer["name"], mode, name, got, wanted)
                    if kind in FIXED:
                        counts = [line[2:] for line in data if line[:2] == ["C", str(slot)]]
                        assert counts == [[str(len(expected)), str(sum(model[name] is None for model in raw))]]
                    values += len(expected)
                batches += 1
    if small:
        assert batches and values
        print(f"PASS small scalar: {batches} complete batches, {values} values/masks/spans")
        return
    directory = corpus / manifest["databases"][0]["path"]
    points = manifest["databases"][0]["layers"][0]
    table, index = directory / points["table"], directory / points["index"]
    projected = run(exe, table, index, "normal", ["value"])
    expected_rows = next(l["rows"] for l in json.loads((corpus / manifest["databases"][0]["decoded"]).read_text()) if l["name"] == "Points")
    expected = [["V", "0", str(r["fid"]), str(int(r["attributes"]["value"] is not None)), "-" if r["attributes"]["value"] is None else struct.pack("<i", r["attributes"]["value"]).hex()] for r in expected_rows]
    assert [line.split() for line in projected if line.startswith("V ")] == expected
    assert run(exe, table, index, "row-limit", ["value"]) == ["STATUS 4"]
    assert run(exe, table, index, "allocation", ["value"]) == ["STATUS 17"]
    controls = 3
    for mode in ("bad-span", "short-mask", "short-field", "bad-variable"):
        assert run(exe, table, index, mode, ["value"]) == ["STATUS 23"], mode
        controls += 1
    attrs = next(l for l in manifest["databases"][0]["layers"] if l["name"] == "Attributes")
    nulls = run(exe, directory / attrs["table"], directory / attrs["index"], "nulls", ["small", "integer", "single", "double"])
    assert [line.split()[2:] for line in nulls if line.startswith("V ")] == [["2", "0", "-"]] * 4
    assert [line.split()[2:] for line in nulls if line.startswith("C ")] == [["1", "1"]] * 4
    controls += 1
    models = managed_raster_model(exe, corpus)
    assert batches and values
    print(f"PASS {batches} batches; {values} complete values/masks/spans; {models} managed-raster model; {controls} corrupt/extent/projection controls")


if __name__ == "__main__":
    assert len(sys.argv) in (3, 4) and (len(sys.argv) == 3 or sys.argv[3] == "--small")
    compare(pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), len(sys.argv) == 4)
