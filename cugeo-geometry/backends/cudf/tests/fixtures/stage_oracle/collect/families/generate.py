# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render file-query inputs and projections of sealed collection captures."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
INPUTS = HERE.parent / "family_inputs"
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest

GENERATOR = str(Path(__file__).resolve().relative_to(ROOT))
INPUT_FIELDS = {"generator": GENERATOR, "query_count": 5, "row_count": 23}
FIELDS = {"generator": GENERATOR, "query_count": 10, "row_count": 19,
          "skipped": {"xyz_visible_collect": "ST_NDims is outside the scalar vocabulary"}}
INPUT_FILES = {"reference-request.json", "reference-request.sql", "results.json", "reference.json",
               "runtime-attestation.json", "capture-receipt.json", "input-identity.json",
               "xyz.parquet", "polygon.parquet", "multi.parquet", "empty.parquet", "mixed_dimensions.parquet"}
FILES = {"reference-request.json", "reference-request.sql", "results.json", "reference.json",
         "runtime-attestation.json", "capture-receipt.json", "generate.py", "cases.json"}
REQUEST = str((HERE / "reference-request.json").relative_to(ROOT))


def read(path):
    return json.loads(path.read_text())


def input_tables():
    captured = read(INPUTS / "results.json")["queries"]
    assert len(captured) == INPUT_FIELDS["query_count"]
    assert sum(len(record["rows"]) for record in captured.values()) == INPUT_FIELDS["row_count"]
    tables = {}
    for name, record in captured.items():
        assert record["sqlstate"] == "00000"
        columns = {}
        for index, column in enumerate(record["columns"]):
            values = [row[index] for row in record["rows"]]
            if column == "geometry":
                columns[column] = pa.array([bytes.fromhex(value) if value is not None else None
                                            for value in values], type=pa.binary())
            elif column == "ord":
                columns[column] = pa.array([int(value) for value in values], type=pa.int64())
            else:
                columns[column] = pa.array(values, type=pa.string())
        tables[name + ".parquet"] = pa.table(columns)
    return tables


def cases():
    request = read(HERE / "reference-request.json")
    captured = read(HERE / "results.json")["queries"]
    assert request["reference_pin"] == oracle_manifest.PIN
    assert set(request["queries"]) == set(captured)
    assert len(captured) == FIELDS["query_count"]
    assert sum(len(record["rows"]) for record in captured.values()) == FIELDS["row_count"]
    rendered = []
    for name, sql in request["queries"].items():
        if name in FIELDS["skipped"]:
            continue
        record = captured[name]
        source = ("xyz" if name.startswith("xyz_") else "polygon" if name.startswith("polygon_")
                  else "multi" if name.startswith("multi_") else "empty" if name.startswith("all_empty_")
                  else "mixed_dimensions")
        if source == "mixed_dimensions":
            sql = "SELECT ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(geometry)))) FROM points"
            kinds = "a"
        else:
            sql = sql.split("\n) ", 1)[1]
            prefix = "SELECT grp," + ("ord," if source == "multi" else "")
            sql = "WITH src AS (" + prefix + "ST_GeomFromWKB(geometry) AS g FROM points) " + sql
            kinds = ("ssc" if source == "multi" else "sas" if name == "polygon_grouped_hull"
                     else "stt" if name == "all_empty_members_and_envelope" else "st" if source == "empty"
                     else "sa")
        case = {"name": name, "sql": sql + ";", "source": f"../family_inputs/{source}.parquet",
                "kinds": kinds, "rows": record["rows"], "sqlstate": record["sqlstate"]}
        if source == "multi":
            case["sql"] = (case["sql"].replace("g ORDER BY ord", "g")
                           .replace("ST_NPoints(c),", "").replace("ST_NumGeometries(c),", ""))
            assert "ST_NumGeometries" not in case["sql"] and "g ORDER BY" not in case["sql"]
            case["rows"] = [[row[index] for index in (0, 1, 4)] for row in case["rows"]]
            case["projection_of"] = {"query": name, "columns": [0, 1, 4], "member_order": "free",
                                     "skipped": "collection ST_NPoints and ST_NumGeometries are outside current admission"}
        rendered.append(case)
    return (json.dumps(rendered, indent=2) + "\n").encode()


def check():
    for directory in (INPUTS, HERE):
        reference = read(directory / "reference.json")
        oracle_manifest.check_identity(reference)
        assert read(directory / "runtime-attestation.json")["reference"] == reference
    assert read(INPUTS / "reference.json") == read(HERE / "reference.json")
    receipt = read(INPUTS / "capture-receipt.json")
    assert receipt["repeated_query_packets"] >= 2
    for name in ("reference-request.json", "reference-request.sql", "reference.json", "results.json", "runtime-attestation.json"):
        assert oracle_manifest.digest((INPUTS / name).read_bytes()) == receipt["file_digests"][name]
    assert oracle_manifest.digest((HERE / "reference-request.json").read_bytes()) == receipt["file_digests"]["source-reference-request.json"]
    for name, recorded in read(INPUTS / "input-identity.json").items():
        assert oracle_manifest.digest((INPUTS / name).read_bytes()) == recorded["sha256"]
    oracle_manifest.check(INPUTS, read(INPUTS / "manifest.json"), names=INPUT_FILES,
                          tables=input_tables(), inputs=[REQUEST], fields=INPUT_FIELDS,
                          capture=(INPUTS / "reference-request.sql").read_text())
    oracle_manifest.check(HERE, read(HERE / "manifest.json"), names=FILES,
                          rendered={"cases.json": cases()}, fields=FIELDS,
                          capture=(HERE / "reference-request.sql").read_text())


def generate():
    for name, table in input_tables().items():
        pq.write_table(table, INPUTS / name, row_group_size=2)
    (HERE / "cases.json").write_bytes(cases())
    for directory, fields, names in [(INPUTS, INPUT_FIELDS, INPUT_FILES), (HERE, FIELDS, FILES)]:
        manifest = fields | {"reference": read(directory / "reference.json")}
        if directory == INPUTS:
            manifest["input_sha256"] = oracle_manifest.input_digests([REQUEST])
        (directory / "manifest.json").write_bytes(oracle_manifest.seal(
            directory, manifest, names=names, capture=(directory / "reference-request.sql").read_text()))
    check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "check"])
    args = parser.parse_args()
    (generate if args.mode == "generate" else check)()
    print("collection family captures: checked")
