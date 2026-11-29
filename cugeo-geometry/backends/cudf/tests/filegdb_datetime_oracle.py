# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary datetime checks from independent captures and format byte models.

Merge representative; exhaustive ranges/allocation sweeps are nightly. Times
are timezone-naive milliseconds at ordinary whole-second reference precision.
"""
import datetime
import json
import math
import pathlib
import struct
import sys
import tempfile

from filegdb_schema_oracle import definitions, text, verified_manifest
from filegdb_scalar_oracle import run
from filegdb_text_oracle import descriptor_kind


# Exact little-endian binary64 inputs and GDAL 3.12.4 / pyogrio 0.13
# datetime_as_string observations for the first Dates record.
GDAL_DAY_WITNESSES = (
    ("000000c040f8d840", "1970-01-01T00:16:53"),
    ("000000c03ff8d840", "1969-12-31T23:54:23"),
    ("2a308bbb152fce40", "1942-04-23T04:04:30"),
)


def milliseconds(value):
    if value is None: return None
    delta = datetime.datetime.fromisoformat(value) - datetime.datetime(1970, 1, 1)
    return delta.days * 86400000 + delta.seconds * 1000 + delta.microseconds // 1000


def check(output, fields, rows):
    assert output[-1] == "PASS", output
    data = [line.split() for line in output]
    assert [bytes.fromhex(line[2]).decode() for line in data if line[0] == "F"] == fields
    for slot, name in enumerate(fields):
        expected = []
        nulls = 0
        for row in rows:
            value = row["fid"] if name == "OBJECTID" else milliseconds(row["attributes"][name])
            nulls += value is None
            expected.append([str(row["fid"]), str(int(value is not None)), "-" if value is None else struct.pack("<q", value).hex()])
        assert [line[2:] for line in data if line[:2] == ["V", str(slot)]] == expected, (name, data, expected)
        assert [line[2:] for line in data if line[:2] == ["C", str(slot)]] == [[str(len(rows)), str(nulls)]]


def compare_sql_capture(exe, corpus):
    retained = json.loads((corpus / "capture-inputs.json").read_text())["sql"]
    inputs = retained["gdal_inputs"]
    reference = json.loads((corpus / "temporal-sql.rows.json").read_text())
    schema = json.loads((corpus / "temporal-sql.schema.json").read_text())
    assert reference == retained["rows"] and schema == retained["schema"]
    assert schema == [
        {"column_name": "source", "data_type": "text", "datetime_precision": None, "is_nullable": "NO", "ordinal_position": 1},
        {"column_name": "objectid", "data_type": "bigint", "datetime_precision": None, "is_nullable": "NO", "ordinal_position": 2},
        {"column_name": "observed", "data_type": "timestamp without time zone", "datetime_precision": 3, "is_nullable": "YES", "ordinal_position": 3},
    ]
    status = retained["status"]
    assert status["status"] == "passed" and status["cleanup"] == "dropped-and-absence-verified"
    catalog = json.loads((corpus / "manifest.json").read_text())
    actual = []
    for group in inputs:
        assert group["arrow_schema"] == "OBJECTID: int64 not null\nobserved: timestamp[ms]"
        matches = [(database, layer) for database in catalog["databases"] for layer in database["layers"] if layer["name"] == group["layer"]]
        (database, layer), = matches
        table = corpus / database["path"] / layer["table"]
        index = corpus / database["path"] / layer["index"]
        output = run(exe, table, index, "normal", ["OBJECTID", "observed"])
        rows = [{"fid": row["objectid"], "attributes": {"observed": row["observed"]}} for row in group["rows"]]
        check(output, ["OBJECTID", "observed"], rows)
        data = [line.split() for line in output]
        assert [line for line in data if line[0] == "F"] == [["F", "0", "OBJECTID".encode().hex(), "6"], ["F", "1", "observed".encode().hex(), "5"]]
        assert [line for line in data if line[0] == "T"] == [["T", "0", "int64", "0"], ["T", "1", "timestamp[ms]", "1"]]
        oids = [line[2:] for line in data if line[:2] == ["V", "0"]]
        times = [line[2:] for line in data if line[:2] == ["V", "1"]]
        for oid, timestamp, independently_decoded in zip(oids, times, group["rows"], strict=True):
            assert oid[0] == timestamp[0] == str(independently_decoded["objectid"])
            assert oid[1] == "1"
            objectid, = struct.unpack("<q", bytes.fromhex(oid[2]))
            is_null = timestamp[1] == "0"
            epoch = None if is_null else struct.unpack("<q", bytes.fromhex(timestamp[2]))[0]
            observed = None if is_null else (datetime.datetime(1970, 1, 1) + datetime.timedelta(milliseconds=epoch)).isoformat(timespec="milliseconds")
            assert epoch == independently_decoded["epoch_milliseconds"]
            assert is_null == independently_decoded["is_null"]
            actual.append({"source": group["source"], "objectid": objectid, "oid_is_null": False,
                           "observed": observed, "is_null": is_null, "epoch_milliseconds": epoch,
                           "oid_type": "bigint", "timestamp_type": "timestamp without time zone"})
    assert actual == reference, (actual, reference)
    assert actual and len(actual) == status["rows"]
    print(f"PASS {len(actual)} complete native temporal/OID rows match retained independent SQL values, epochs, masks and timestamp(3)/bigint types")


def date_witnesses(exe, table, index, reference_rows):
    original, offsets = table.read_bytes(), index.read_bytes()
    width = struct.unpack_from("<I", offsets, 12)[0]
    first = int.from_bytes(offsets[16:16 + width], "little")
    assert struct.unpack_from("<I", original, first)[0] == 9
    for encoded, observed in GDAL_DAY_WITNESSES:
        with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
            target = pathlib.Path(tmp)
            data = bytearray(original)
            data[first + 5:first + 13] = bytes.fromhex(encoded)
            (target / "table").write_bytes(data)
            (target / "index").write_bytes(offsets)
            rows = [{"fid": row["fid"], "attributes": {"observed": observed if row["fid"] == 1 else row["attributes"]["observed"]}} for row in reference_rows]
            output = run(exe, target / "table", target / "index", "normal", ["OBJECTID", "observed"])
            check(output, ["OBJECTID", "observed"], rows)
            assert [line.split() for line in output if line.startswith("T ")] == [["T", "0", "int64", "0"], ["T", "1", "timestamp[ms]", "1"]]
    return len(GDAL_DAY_WITNESSES)


def compare(exe, corpus, small=False):
    manifest = verified_manifest(corpus)
    batches = values = controls = models = 0
    for database in manifest["databases"]:
        directory = corpus / database["path"]
        xml = definitions(directory)
        exports = {layer["name"]: layer for layer in json.loads((corpus / database["decoded"]).read_text())}
        for layer in database["layers"]:
            fields = [text(f, "Name") for f in xml[layer["name"]].findall("GPFieldInfoExs/GPFieldInfoEx") if text(f, "FieldType") == "esriFieldTypeDate"]
            if not fields: continue
            reference = exports[layer["name"]]
            assert reference["oracle"] == {"kind": "gdal", "status": "passed"}
            table, index = directory / layer["table"], directory / layer["index"]
            for mode in (("normal",) if small else ("normal", "reverse", "empty", "high")):
                expected = reference["rows"] if mode in ("normal", "high") else reference["rows"][::-1] if mode == "reverse" else []
                check(run(exe, table, index, mode, ["OBJECTID", *fields]), ["OBJECTID", *fields], expected)
                values += len(expected) * (len(fields) + 1)
                batches += 1
            if small: continue
            if layer["name"] == "Attributes":
                check(run(exe, table, index, "nulls", fields), fields, [reference["rows"][1]])
                batches += 1
                values += len(fields)
    if small:
        assert batches and values
        print(f"PASS small datetime: {batches} complete batches, {values} GDAL values/masks")
        return
    database = next(d for d in manifest["databases"] if d["name"] == "dates")
    directory = corpus / database["path"]
    layer = database["layers"][0]
    table, index = directory / layer["table"], directory / layer["index"]
    original, offsets = table.read_bytes(), index.read_bytes()
    reference_rows = json.loads((corpus / database["decoded"]).read_text())[0]["rows"]
    witnesses = date_witnesses(exe, table, index, reference_rows)
    width = struct.unpack_from("<I", offsets, 12)[0]
    first = int.from_bytes(offsets[16:16 + width], "little")
    assert struct.unpack_from("<I", original, first)[0] == 9
    # Original-input/specification day values, not cuGeo-derived expectations.
    cases = [-1.25, -0.5, 0.0, 0.25, 25569.0]
    cases += [25569.0 + second / 86400 for second in (-1.5, -0.5, 0.5, 1.5)]
    edge = (2**63 - 1) / 1000 / 86400 + 25569
    cases += [math.nextafter(edge, -math.inf), edge, math.nextafter(edge, math.inf), -edge]
    cases += [math.nan, math.inf, -math.inf, 1e300, -1e300]
    for days in cases:
        with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
            target = pathlib.Path(tmp)
            data = bytearray(original)
            struct.pack_into("<d", data, first + 5, days)
            (target / "table").write_bytes(data)
            (target / "index").write_bytes(offsets)
            output = run(exe, target / "table", target / "index", "normal", ["observed"])
            if not math.isfinite(days):
                assert output == ["STATUS 23"], days
                controls += 1
                continue
            seconds = (days - 25569.0) * 3600 * 24
            rounded = math.floor(seconds + 0.5) * 1000 if math.isfinite(seconds) else 2**64
            if not -(2**63) <= rounded < 2**63:
                assert output == ["STATUS 43"], (days, output)
                controls += 1
            else:
                assert output[-1] == "PASS", (days, output)
                expected = []
                for row in reference_rows:
                    timestamp = rounded if row["fid"] == 1 else milliseconds(row["attributes"]["observed"])
                    expected.append([str(row["fid"]), str(int(timestamp is not None)), "-" if timestamp is None else struct.pack("<q", timestamp).hex()])
                assert [line.split()[2:] for line in output if line.startswith("V 0 ")] == expected, (days, output, expected)
                models += 1
    for kind, stored_width in ((14, 8), (15, 8), (16, 10)):
        with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
            target = pathlib.Path(tmp)
            data = bytearray(original)
            descriptor, at = descriptor_kind(data, "observed")
            assert descriptor[at:at + 4] == b"\x05\x08\x05\0"
            descriptor[at] = kind
            descriptor[at + 1] = stored_width
            struct.pack_into("<I", descriptor, 0, len(descriptor) - 4)
            struct.pack_into("<Q", data, 32, len(data))
            data.extend(descriptor)
            struct.pack_into("<Q", data, 24, len(data))
            (target / "table").write_bytes(data)
            (target / "index").write_bytes(offsets)
            assert run(exe, target / "table", target / "index", "normal", ["observed"]) == ["STATUS 25"]
            assert run(exe, target / "table", target / "index", "allocation", ["OBJECTID", "observed"]) == ["STATUS 25"]
            expected = json.loads((corpus / database["decoded"]).read_text())[0]["rows"]
            check(run(exe, target / "table", target / "index", "normal", ["OBJECTID"]), ["OBJECTID"], expected)
            controls += 3
    assert batches and values and controls and models
    print(f"PASS {batches} batches; {values} complete GDAL values/masks; {witnesses} exact-input GDAL rounding witnesses; {models} independent day models; {controls} nonfinite/range/capability/projection controls")
    compare_sql_capture(exe, corpus)
    print("GAP independently exported extended temporal types are absent")


if __name__ == "__main__":
    assert len(sys.argv) in (3, 4) and (len(sys.argv) == 3 or sys.argv[3] == "--small")
    compare(pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), len(sys.argv) == 4)
