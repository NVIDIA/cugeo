# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate local-file cases from sealed external PostgreSQL/PostGIS output."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest

FILES = {
    "attested-receipt.json", "attested-results.json", "cases.json", "generate.py",
    "points.csv", "points.parquet", "reference.json", "request.json",
    "reference-request.sql", "results.json", "runtime-attestation.json",
}
FIELDS = {"generator": str(Path(__file__).resolve().relative_to(ROOT)),
          "query_count": 23, "row_count": 70, "reproduced_runs": 2}


def render():
    receipt = json.loads((HERE / "attested-receipt.json").read_text())
    for source, name in [
        ("original/reference-request.json", "request.json"),
        ("original/reference-request.sql", "reference-request.sql"),
        ("original/prior-results.json", "results.json"),
        ("original/results.json", "attested-results.json"),
        ("reference.json", "reference.json"),
        ("runtime-attestation.json", "runtime-attestation.json"),
    ]:
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == receipt["file_digests"][source], name
    request = json.loads((HERE / "request.json").read_text())
    reference = json.loads((HERE / "reference.json").read_text())
    pin = json.loads((ROOT / "tests/fixtures/reference-environment.json").read_text())
    assert request["reference_pin"] == pin
    assert reference["postgis_full_version"] == pin["postgis_full_version"]
    oracle_manifest.check_identity(reference)
    assert receipt["repeated_query_packets"] >= 2 and receipt["prior_results_reproduced"]
    captured = json.loads((HERE / "results.json").read_text())["queries"]
    attested = json.loads((HERE / "attested-results.json").read_text())["queries"]
    assert {name: value["rows"] for name, value in attested.items()} == captured
    statements = re.findall(r"^SELECT .*;$", (HERE / "reference-request.sql").read_text(), re.M)
    assert re.findall(r"^-- (.+)$", (HERE / "reference-request.sql").read_text(), re.M) == request["queries"]
    assert len(statements) == len(request["queries"]) == FIELDS["query_count"]
    assert set(captured) == set(request["queries"])
    assert sum(map(len, captured.values())) == FIELDS["row_count"]
    cases = []
    for name, statement in zip(request["queries"], statements, strict=True):
        statement = re.sub(r"encode\((.*?), 'hex'\)", r"\1", statement)
        # SQL text already uses bytewise C ordering; COLLATE is reference syntax.
        statement = statement.replace(' COLLATE "C"', '')
        statement = statement.replace("FROM input", "FROM (SELECT id, grp, ST_GeomFromWKB(geometry) AS g FROM points) input")
        assert "encode(" not in statement and "decode(" not in statement
        width = len(captured[name][0])
        assert all(len(row) == width for row in captured[name])
        kinds = ("s" if name.startswith("grouped_") else "")
        kinds += ("gt" if "collect" in name else "ea" if "envelope" in name else
                  "a" if "subquery" in name or "top_k" in name else "g")
        assert len(kinds) == width, name
        cases.append({"name": name, "sql": statement, "kinds": kinds, "rows": captured[name]})
    for case in list(cases):
        if "envelope_area" not in case["name"]:
            continue
        # Projection of captured columns adds no reference-engine observation.
        cases.append({
            "name": case["name"].replace("envelope_area", "envelope"),
            "sql": case["sql"].replace(", ST_Area(ST_ConvexHull(ST_Collect(g)))", ""),
            "kinds": case["kinds"][:-1],
            "rows": [row[:-1] for row in case["rows"]],
            "projection_of": case["name"],
        })
    files = {"cases.json": (json.dumps(cases, indent=2) + "\n").encode()}
    rows = io.StringIO(newline="")
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(["id", "grp", "wkb"])
    writer.writerows((r["id"], r["grp"], r["wkb"]) for r in request["input_rows"])
    files["points.csv"] = rows.getvalue().encode()
    table = pa.table({
        "id": pa.array([r["id"] for r in request["input_rows"]], type=pa.int64()),
        "grp": pa.array([r["grp"] for r in request["input_rows"]], type=pa.string()),
        "geometry": pa.array([bytes.fromhex(r["wkb"]) if r["wkb"] is not None else None
                              for r in request["input_rows"]], type=pa.binary()),
    })
    return files, table


def check():
    files, table = render()
    manifest = json.loads((HERE / "manifest.json").read_text())
    oracle_manifest.check(HERE, manifest, names=FILES, rendered=files,
                          tables={"points.parquet": table}, fields=FIELDS,
                          capture=(HERE / "reference-request.sql").read_text())
    assert manifest["reference"] == json.loads((HERE / "reference.json").read_text())
    attestation = json.loads((HERE / "runtime-attestation.json").read_text())
    assert manifest["reference"] == attestation["reference"]


def generate():
    files, table = render()
    for name, data in files.items():
        (HERE / name).write_bytes(data)
    pq.write_table(table, HERE / "points.parquet", row_group_size=3)
    reference = json.loads((HERE / "reference.json").read_text())
    oracle_manifest.check_identity(reference)
    (HERE / "manifest.json").write_bytes(oracle_manifest.seal(
        HERE, FIELDS | {"reference": reference}, names=FILES,
        capture=(HERE / "reference-request.sql").read_text()))
    check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "check"])
    args = parser.parse_args()
    (generate if args.mode == "generate" else check)()
    print("collection oracle: 23 sealed captures, 70 captured rows, 5 column projections")
