# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project sealed Point captures to file queries with per-group demand semantics."""

import argparse
import json
from pathlib import Path
import struct
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest

GENERATOR = str(Path(__file__).resolve().relative_to(ROOT))
PACKETS = ("nonfinite", "original", "demand_first", "refuted_topk", "refuted_family")
FILES = {"generate.py", "cases.json", "input-identity.json", "mixed.parquet", "nonfinite.parquet",
         "mixed-refuted.parquet", "family-refuted.parquet"}
CAPTURE_FILES = {"reference-request.json", "reference-request.sql", "results.json", "reference.json",
                 "runtime-attestation.json", "capture-receipt.json"}
FIELDS = {"generator": GENERATOR,
          "comparison": "Guarded mixed dimensions use the demand-first captures; direct demand uses the original XX000 capture.",
          "reference_divergence": "PostgreSQL constructs the bad aggregate before the guard. cuGeo absorbs an error where AND, OR or CASE has already decided the row."}


def read(path):
    return json.loads(path.read_text())


def tables():
    record = read(HERE / "original/results.json")["queries"]["exact_inputs"]
    assert record["sqlstate"] == "00000" and record["columns"] == ["grp", "geometry"]
    mixed = pa.table({"grp": pa.array([row[0] for row in record["rows"]], pa.string()),
                      "geometry": pa.array([bytes.fromhex(row[1]) for row in record["rows"]], pa.binary())})
    nonfinite = pa.table({"grp": pa.array(["good", "good", "good", "bad"], pa.string()),
                         "geometry": pa.array([struct.pack("<BIdd", 1, 1, x, y)
                                               for x, y in [(0, 0), (4, 0), (0, 3), (float("nan"), 0)]], pa.binary())})
    family = read(HERE / "refuted_family/results.json")["queries"]["exact_inputs"]
    assert family["sqlstate"] == "00000" and family["columns"] == ["grp", "geometry"]
    family = pa.table({"grp": pa.array([row[0] for row in family["rows"]], pa.string()),
                       "geometry": pa.array([bytes.fromhex(row[1]) for row in family["rows"]], pa.binary())})
    return {"mixed.parquet": mixed, "nonfinite.parquet": nonfinite,
            "mixed-refuted.parquet": mixed, "family-refuted.parquet": family}


def cases():
    rendered = []
    for packet in ("nonfinite", "original"):
        requests = read(HERE / packet / "reference-request.json")["queries"]
        captured = read(HERE / packet / "results.json")["queries"]
        for name, sql in requests.items():
            if name == "exact_inputs":
                continue
            expected = captured[name]
            expected_packet, expected_name = packet, name
            if packet == "original" and "guarded" in name:
                expected_packet = "demand_first"
                expected_name = name.replace("mixed_guarded_", "demand_first_")
                expected = read(HERE / expected_packet / "results.json")["queries"][expected_name]
            sql = sql.split(")\nSELECT ", 1)[1] if packet == "nonfinite" else sql.split("\n) SELECT ", 1)[1]
            sql = "WITH src(grp,g) AS (SELECT grp,ST_GeomFromWKB(geometry) FROM points) SELECT " + sql
            rendered.append({"name": name, "sql": sql + ";", "kinds": "si" if name.endswith("_or") else "sa",
                             "source": "mixed.parquet" if packet == "original" else "nonfinite.parquet",
                             "rows": expected["rows"], "sqlstate": expected["sqlstate"],
                             "reference": {"packet": expected_packet, "query": expected_name}})
    for packet, names, source in [("refuted_topk", ("count_gated_topk", "demanded_topk"), "mixed-refuted.parquet"),
                                  ("refuted_family", ("mixed_family_topk",), "family-refuted.parquet")]:
        captured = read(HERE / packet / "results.json")["queries"]
        requests = read(HERE / packet / "reference-request.json")["queries"]
        for name in names:
            reference = "demand_first_topk" if name == "count_gated_topk" else name
            expected = captured[reference]
            sql = "WITH src(grp,g) AS (SELECT grp,ST_GeomFromWKB(geometry) FROM points) " + requests[name].split("\n) ", 1)[1]
            rendered.append({"name": name, "sql": sql + ";", "kinds": "sa", "source": source,
                             "rows": expected["rows"], "sqlstate": expected["sqlstate"],
                             "reference": {"packet": packet, "query": reference}, "expect_replay": True})
    assert len(rendered) == 11
    return (json.dumps(rendered, indent=2) + "\n").encode()


def packet_fields(packet):
    records = read(HERE / packet / "results.json")["queries"]
    return {"generator": GENERATOR, "queries": len(records),
            "rows": sum(len(record["rows"]) for record in records.values())}


def check():
    for packet in PACKETS:
        directory = HERE / packet
        reference = read(directory / "reference.json")
        assert read(directory / "runtime-attestation.json")["reference"] == reference
        receipt = read(directory / "capture-receipt.json")
        assert receipt["repeated_query_packets"] >= 2
        for name in CAPTURE_FILES - {"capture-receipt.json"}:
            assert oracle_manifest.digest((directory / name).read_bytes()) == receipt["file_digests"][name]
        oracle_manifest.check(directory, read(directory / "manifest.json"), names=CAPTURE_FILES,
                              fields=packet_fields(packet),
                              capture=(directory / "reference-request.sql").read_text())
    assert oracle_manifest.digest((HERE / "mixed.parquet").read_bytes()) == read(HERE / "input-identity.json")["mixed.parquet"]["sha256"]
    for source in ("mixed-refuted.parquet", "family-refuted.parquet"):
        metadata = pq.ParquetFile(HERE / source).metadata
        assert metadata.num_row_groups == 3
        for index in range(metadata.num_row_groups):
            statistics = metadata.row_group(index).column(1).statistics
            assert statistics.min[:5] == statistics.max[:5] == bytes.fromhex("0101000000")
    oracle_manifest.check(HERE, read(HERE / "manifest.json"), names=FILES,
                          rendered={"cases.json": cases()}, tables=tables(), fields=FIELDS)


def generate():
    for name, table in tables().items():
        if "refuted" not in name:
            pq.write_table(table, HERE / name, row_group_size=2)
    (HERE / "cases.json").write_bytes(cases())
    reference = read(HERE / "original/reference.json")
    for packet in PACKETS:
        directory = HERE / packet
        (directory / "manifest.json").write_bytes(oracle_manifest.seal(
            directory, packet_fields(packet) | {"reference": read(directory / "reference.json")},
            names=CAPTURE_FILES, capture=(directory / "reference-request.sql").read_text()))
    (HERE / "manifest.json").write_bytes(oracle_manifest.seal(HERE, FIELDS | {"reference": reference}, names=FILES))
    check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "check"])
    args = parser.parse_args()
    (generate if args.mode == "generate" else check)()
    print("collection demand captures: checked")
