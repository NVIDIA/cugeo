# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generator for MakeLine inputs and cases from stored external PostGIS captures.

Owns generated cases, rows.inc, pairs.parquet and manifest.json under
tests/fixtures/make-line. Checks receipt hashes, reference identity, rendered
SQL, corpus membership and output digests without running the reference.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

from manifest_cases import problems

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "tests/fixtures/make-line"


def polygon_cases(pin, reference):
    request = json.loads((HERE / "polygon-request.json").read_text())
    receipt = json.loads((HERE / "polygon-receipt.json").read_text())
    results = json.loads((HERE / "polygon-results.json").read_text())["queries"]
    assert request["reference_pin"] == pin
    files = [("reference-request.json", "polygon-request.json"),
             ("reference-request.sql", "polygon-consumer-request.sql"),
             ("results.json", "polygon-results.json"),
             ("runtime-identity.json", "polygon-reference.json")]
    def captured_bytes(local):
        data = (HERE / local).read_bytes()
        # External digest keys use the receipt vocabulary locally; restore
        # the captured request's spelling before checking its original hash.
        return data.replace(b'"file_digests":', b'"sha256":') if local == "polygon-request.json" else data

    for external, local in files:
        assert hashlib.sha256(captured_bytes(local)).hexdigest() == receipt["file_digests"][external], local
    sql = "\n".join("-- " + name + "\n" + query + ";" for name, query in request["queries"].items()) + "\n"
    assert (HERE / "polygon-consumer-request.sql").read_text() == sql
    assert hashlib.sha256(sql.encode()).hexdigest() == request["file_digests"]["reference-request.sql"]
    assert set(results) == set(request["queries"]) and results
    assert len(results) == receipt["query_count"]
    assert sum(len(row["rows"]) for row in results.values()) == receipt["row_count"]
    assert sum(row["sqlstate"] != "00000" for row in results.values()) == receipt["error_count"] == 0
    primary = json.loads((HERE / "polygon-reference.json").read_text())
    containers = []
    for run in (1, 2):
        proof = json.loads((HERE / f"polygon-run-{run}-receipt.json").read_text())
        identity_file = "polygon-reference.json" if run == 1 else "polygon-run-2-reference.json"
        identity = json.loads((HERE / identity_file).read_text())
        for external, local in files:
            local = identity_file if external == "runtime-identity.json" else local
            assert hashlib.sha256(captured_bytes(local)).hexdigest() == proof["file_digests"][external], local
        assert identity["reference"] == reference
        assert (identity["image_id"], identity["image_recipe"]) == (primary["image_id"], primary["image_recipe"])
        assert identity["network_mode"] == "none" and identity["listen_addresses"] == ""
        assert identity["encoding"] == "UTF8" and identity["collation"] == identity["ctype"] == "C"
        assert identity["reference"]["initdb"] == proof["initialization"] == "--locale=C --encoding=UTF8"
        containers.append(identity["container_id"])
    assert len(set(containers)) == receipt["reproduced_runs"] == 2
    assert containers == receipt["independent_container_ids"]
    cases = []
    for name, query in request["queries"].items():
        query = query.replace("ST_GeomFromText('POINT EMPTY')", "ST_GeomFromWKB(a)")
        if "ST_GeomFromWKB(a)" not in query:
            # The selected row retains the captured literal while making
            # the operand per-row for the admitted predicate composition.
            query = re.sub(r"ST_GeomFromText\('POINT\([^']+\)'\)",
                           lambda match: "(CASE WHEN id=7 THEN " + match[0] +
                           " ELSE ST_GeomFromWKB(a) END)", query, count=1)
        query = query.replace("AS g) q", "AS g FROM pairs WHERE id=7) q")
        cases.append({"name": "polygon_" + name, "sql": query, **results[name]})
    return cases


def render():
    request = json.loads((HERE / "request.json").read_text())
    receipt = json.loads((HERE / "receipt.json").read_text())
    reference = json.loads((HERE / "reference.json").read_text())
    captured = json.loads((HERE / "results.json").read_text())["queries"]
    pin = json.loads((ROOT / "tests/fixtures/reference-environment.json").read_text())
    assert request["reference_pin"] == pin
    assert reference["postgis_full_version"] == pin["postgis_full_version"]
    assert reference["server_version_num"] == "180006"
    for external, local in [("reference-request.json", "request.json"),
                            ("reference-request.sql", "reference-request.sql"),
                            ("runtime-identity.json", "reference.json"),
                            ("results.json", "results.json")]:
        assert hashlib.sha256((HERE / local).read_bytes()).hexdigest() == receipt["file_digests"][external], local
    assert receipt["reproduced_runs"] >= 2
    capture = "\n\n".join("-- " + name + "\n" + sql + ";" for name, sql in request["queries"].items()) + "\n"
    assert (HERE / "reference-request.sql").read_text() == capture
    assert set(captured) == set(request["queries"]) and captured
    assert len(captured) == receipt["query_count"]
    assert sum(len(c["rows"]) for c in captured.values()) == receipt["row_count"]
    cases = []
    for name, query in request["queries"].items():
        if query.startswith("WITH input"):
            query = "WITH input AS (SELECT id, ST_GeomFromWKB(a) AS a, ST_GeomFromWKB(b) AS b FROM pairs)\n" + query.split("\n)\n", 1)[1]
        query = re.sub(r"encode\((.*?), 'hex'\)", r"\1", query)
        if name == "guarded_mixed_srid":
            query = query.replace("THEN ST_AsEWKB(ST_MakeLine(a,ST_SetSRID(b,4326))) ELSE NULL",
                                  "THEN ST_MakeLine(a,ST_SetSRID(b,4326)) ELSE NULL")
        assert "encode(" not in query and "decode(" not in query
        cases.append({"name": name, "sql": query, **captured[name]})
    singleton_request = json.loads((HERE / "singleton-request.json").read_text())
    singleton_receipt = json.loads((HERE / "singleton-receipt.json").read_text())
    singleton_reference = json.loads((HERE / "singleton-reference.json").read_text())
    singleton_results = json.loads((HERE / "singleton-results.json").read_text())["queries"]
    assert singleton_request["reference_pin"] == pin
    assert singleton_reference["reference"] == json.loads((HERE / "manifest.json").read_text())["reference"]
    for external, local in [("reference-request.json", "singleton-request.json"),
                            ("reference-request.sql", "singleton-consumer-request.sql"),
                            ("runtime-identity.json", "singleton-reference.json"),
                            ("results.json", "singleton-results.json")]:
        assert hashlib.sha256((HERE / local).read_bytes()).hexdigest() == singleton_receipt["file_digests"][external], local
    assert singleton_receipt["reproduced_runs"] >= 2
    singleton_sql = "\n\n".join("-- " + name + "\n" + sql + ";" for name, sql in singleton_request["queries"].items()) + "\n"
    assert (HERE / "singleton-consumer-request.sql").read_text() == singleton_sql
    assert set(singleton_results) == set(singleton_request["queries"]) and singleton_results
    assert len(singleton_results) == singleton_receipt["query_count"]
    assert sum(len(c["rows"]) for c in singleton_results.values()) == singleton_receipt["row_count"]
    assert sum(c["sqlstate"] != "00000" for c in singleton_results.values()) == singleton_receipt["error_count"]
    for name, query in singleton_request["queries"].items():
        query = re.sub(r"encode\((.*?), 'hex'\)", r"\1", query)
        query = query.replace("ST_GeomFromText('POINT EMPTY')", "ST_GeomFromWKB(a)")
        query += " FROM pairs WHERE id=7"
        cases.append({"name": "singleton_" + name, "sql": query, **singleton_results[name]})
    direct = captured["direct_rows"]["rows"]
    cases.append({"name": "direct_geometry", "sql": "SELECT id, ST_MakeLine(ST_GeomFromWKB(a),ST_GeomFromWKB(b)) FROM pairs ORDER BY id",
                  "columns": ["id", "line"], "sqlstate": "00000", "message": None,
                  "rows": [[row[0], row[2]] for row in direct]})
    for name, sql in [
        ("case_geometry", "SELECT id, CASE WHEN id > 0 THEN ST_MakeLine(ST_GeomFromWKB(a),ST_GeomFromWKB(b)) ELSE NULL END FROM pairs ORDER BY id"),
        ("coalesce_geometry", "SELECT id, COALESCE(ST_MakeLine(ST_GeomFromWKB(a),ST_GeomFromWKB(b)), NULL::geometry) FROM pairs ORDER BY id"),
        ("aliased_geometry", "SELECT id, l FROM (SELECT id, ST_MakeLine(ST_GeomFromWKB(a),ST_GeomFromWKB(b)) AS l FROM pairs) s ORDER BY id"),
    ]:
        cases.append({"name": name, "sql": sql, "columns": ["id", "line"],
                      "sqlstate": "00000", "message": None,
                      "rows": [[row[0], row[2]] for row in direct]})
    for name, sql in [
        ("scalar_endpoint", "SELECT id, ST_MakeLine(ST_GeomFromWKB(a), (SELECT ST_GeomFromText('POINT (9 8)'))) FROM pairs ORDER BY id"),
        ("broadcast_endpoint", "SELECT p.id, ST_MakeLine(ST_GeomFromWKB(p.a), s.g) FROM pairs p CROSS JOIN (SELECT ST_GeomFromText('POINT (9 8)') AS g FROM pairs ORDER BY id LIMIT 1) s ORDER BY p.id"),
    ]:
        cases.append({"name": name, "sql": sql, "columns": ["id", "line"],
                      "sqlstate": "00000", "message": None,
                      "rows": captured["literal_right"]["rows"]})
    call = "ST_MakeLine(ST_GeomFromWKB(a),ST_SetSRID(ST_GeomFromWKB(b),4326))"
    null_rows = captured["null_mixed_srid"]["rows"]
    null_inputs = {str(row["id"]) for row in request["input_rows"] if row["a_wkb"] is None}
    cases.append({"name": "conjunct_demand", "sql": f"SELECT id, {call} FROM pairs WHERE ST_NPoints({call}) IS NULL AND a IS NULL ORDER BY id",
                  "columns": ["id", "line"], "sqlstate": "00000", "message": None,
                  "rows": [row for row in null_rows if row[0] in null_inputs]})
    cases.append({"name": "limit_demand", "sql": f"SELECT id, {call} FROM pairs WHERE id>=4 ORDER BY id LIMIT 3",
                  "columns": ["id", "line"], "sqlstate": "00000", "message": None,
                  "rows": [row for row in null_rows if int(row[0]) <= 6]})
    cases.append({"name": "limit_demands_error", "sql": f"SELECT id, {call} FROM pairs WHERE id>=4 ORDER BY id LIMIT 4",
                  **captured["mixed_srid_empty_left"]})
    text = "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n// SPDX-License-Identifier: Apache-2.0\n\n// Generated from stored MakeLine reference inputs and answers.\n"
    text += "static const CapturedRow captured_rows[] = {\n"
    direct = captured["direct_rows"]["rows"]
    for source, row in zip(request["input_rows"], direct, strict=True):
        assert str(source["id"]) == row[0]
        values = [source["a_wkb"], source["b_wkb"], row[1]]
        text += "    {" + ", ".join("nullptr" if v is None else json.dumps(v) for v in values) + "},\n"
    text += "};\n"
    text += "static const char captured_mixed_srid_message[] = " + json.dumps(captured["mixed_srid_nonempty"]["message"]) + ";\n"
    polygons = polygon_cases(pin, json.loads((HERE / "manifest.json").read_text())["reference"])
    return {"cases.json": json.dumps(cases, indent=2) + "\n", "rows.inc": text,
            "polygon-cases.json": json.dumps(polygons, indent=2) + "\n"}


def manifest_sets():
    outputs = render()
    return {HERE: {"cases": [case["name"] for case in json.loads(outputs["cases.json"])],
                   "polygon_cases": [case["name"] for case in json.loads(outputs["polygon-cases.json"])]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        manifest = json.loads((HERE / "manifest.json").read_text())
        assert not problems(manifest, manifest_sets()[HERE]), "manifest case membership"
    for name, text in render().items():
        path = HERE / name
        if args.check:
            assert path.read_text() == text, name
        else:
            path.write_text(text)
    if not args.check:
        import pyarrow as pa
        import pyarrow.parquet as pq
        rows = json.loads((HERE / "request.json").read_text())["input_rows"]
        table = pa.table({"id": pa.array([r["id"] for r in rows], pa.int64()),
                          **{k: pa.array([bytes.fromhex(r[k + "_wkb"]) if r[k + "_wkb"] else None
                                          for r in rows], pa.binary()) for k in ("a", "b")}})
        pq.write_table(table, HERE / "pairs.parquet", compression="NONE", store_schema=False)
        manifest_path = HERE / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["generator"] = "tools/geometry_make_line_fixture.py"
        manifest.update(manifest_sets()[HERE])
        manifest["reference"]["postgis_full_version"] = json.loads((HERE / "reference.json").read_text())["postgis_full_version"]
        manifest["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(HERE.iterdir()) if p.is_file() and p != manifest_path}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        manifest = json.loads((HERE / "manifest.json").read_text())
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    print("MakeLine stored oracle: inputs, receipt and generated cases agree")


if __name__ == "__main__":
    main()
