#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched existing cuGeo/cuDF lane; validation precedes explicit timing mode.

This lane reads Parquet and compiles SQL on every query. Velox's Values lanes
start with packed host vectors, so their query latencies have different source
and planning boundaries. These observations alone do not justify a speedup.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time

import cugeo.geometry
import pyarrow as pa
import pyarrow.parquet as pq

XS = (1, 3, 5, 9, 3, 0, None)
SQL = """SELECT r.key AS region_id, COUNT(*) AS matches
FROM points p JOIN regions r
ON ST_Within(ST_GeomFromWKB(p.shape), ST_GeomFromWKB(r.shape))
GROUP BY r.key ORDER BY r.key"""
PAIRS = """SELECT p.key AS point_id, r.key AS region_id
FROM points p JOIN regions r
ON ST_Within(ST_GeomFromWKB(p.shape), ST_GeomFromWKB(r.shape))
ORDER BY p.key, r.key"""


def point(x):
    return None if x is None else struct.pack("<BIdd", 1, 1, x, 1.0)


def rectangle(low):
    return struct.pack("<BIII", 1, 3, 1, 5) + b"".join(
        struct.pack("<dd", x, y)
        for x, y in ((low, 0), (low + 4, 0), (low + 4, 4), (low, 4), (low, 0))
    )


def expected_pairs(rows):
    return tuple((9007199254740993 + row, region)
                 for row in range(rows) for region, low in ((1, 0), (2, 2))
                 if XS[row % 7] is not None and low < XS[row % 7] < low + 4)


def expected_counts(rows):
    output = []
    for region, low in ((1, 0), (2, 2)):
        count = rows // 7 * 3 + sum(
            x is not None and low < x < low + 4 for x in XS[:rows % 7])
        if count:
            output.append((region, count))
    return tuple(output)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, rows):
    root.mkdir(parents=True, exist_ok=False)
    for name, keys, shapes, family in (
        ("points", [9007199254740993 + row for row in range(rows)],
         [point(XS[row % 7]) for row in range(rows)], "Point"),
        ("regions", [1, 2], [rectangle(0), rectangle(2)], "Polygon"),
    ):
        geo = json.dumps({"version": "1.1.0", "primary_column": "shape",
                          "columns": {"shape": {"encoding": "WKB",
                          "geometry_types": [family], "crs": None, "edges": "planar"}}})
        table = pa.table({"key": pa.array(keys, pa.int64()),
                          "shape": pa.array(shapes, pa.binary())})
        with pq.ParquetWriter(root / f"{name}.parquet", table.schema,
                              compression="NONE", store_schema=False) as writer:
            writer.add_key_value_metadata({"geo": geo})
            writer.write_table(table, row_group_size=4096)
    document = {"rows": rows, "sql": SQL, "parquet_row_group_rows": 4096,
                "files": {path.name: digest(path) for path in sorted(root.glob("*.parquet"))}}
    (root / "fixture.json").write_text(json.dumps(document, indent=2) + "\n")
    return document


def validate(result, wanted):
    if result.types != ("bigint", "bigint") or result.rows != wanted:
        raise RuntimeError(f"independent matched oracle: {result.types}, {result.rows} != {wanted}")


def query(tables, profile_path=None):
    if profile_path is None:
        start = time.perf_counter_ns()
        result = cugeo.geometry.sql(SQL, tables=tables)
        return result, time.perf_counter_ns() - start, None
    # Rust/C++ diagnostics write to the process FD, beyond Python's redirect.
    # This harness runs one query at a time in its own process.
    with profile_path.open("x") as output:
        previous = os.dup(2)
        try:
            os.dup2(output.fileno(), 2)
            start = time.perf_counter_ns()
            result = cugeo.geometry.sql(SQL, tables=tables)
            elapsed = time.perf_counter_ns() - start
        finally:
            os.dup2(previous, 2)
            os.close(previous)
    memory = []
    for line in profile_path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:  # fail-open-ok: the profile file interleaves stderr text with JSON records; a non-JSON line holds no record
            continue
        if isinstance(record, dict) and record.get("cugeo_geometry_cudf_query_profile") == 1 and record.get("stage") == "device_memory":
            memory.append(record)
    # The selected query shares one discovery/execution context. Do not treat
    # the maximum of multiple independent context peaks as a query peak.
    if len(memory) != 1 or "error" in memory[0]:
        raise RuntimeError("exactly one valid query-context memory observation required")
    return result, elapsed, memory[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--benchmark", action="store_true")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--rows", type=int, default=7)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--profile-output", type=Path,
                        help="New directory for opt-in stage/peak-memory logs; includes profiling overhead")
    args = parser.parse_args()
    if not 0 <= args.rows <= 1000000 or not 1 <= args.repetitions <= 1000:
        parser.error("bounded fixture extent/repetitions required")
    if args.validate:
        document = prepare(args.fixture, args.rows)
    else:
        document = json.loads((args.fixture / "fixture.json").read_text())
    for name, wanted in document["files"].items():
        if digest(args.fixture / name) != wanted:
            raise RuntimeError("fixture identity changed")
    rows = document["rows"]
    if args.profile_output:
        args.profile_output.mkdir(parents=True, exist_ok=False)
        os.environ["CUGEO_GEOMETRY_CUDF_QUERY_PROFILE"] = "1"
    tables = {name: cugeo.geometry.table_from_file(args.fixture / f"{name}.parquet")
              for name in ("points", "regions")}
    if args.validate:
        profile = args.profile_output / "validation.log" if args.profile_output else None
        result, _, _ = query(tables, profile)
        validate(result, expected_counts(rows))
        if rows <= 64:
            validate(cugeo.geometry.sql(PAIRS, tables=tables), expected_pairs(rows))
        print("matched native cuGeo/cuDF independent counts/pairs: PASS")
        return
    for iteration in range(args.repetitions):
        profile = args.profile_output / f"query-{iteration}.log" if args.profile_output else None
        result, elapsed, memory = query(tables, profile)
        validate(result, expected_counts(rows))
        print(json.dumps({"velox_benchmark": 1, "lane": "existing_cugeo_cudf",
                          "rows": rows, "iteration": iteration, "query_ns": elapsed,
                          "process_first_query": iteration == 0,
                          "source": "parquet", "sql_compile_included": True,
                          "file_read_included": True, "host_result_included": True,
                          "fixture_sha256": digest(args.fixture / "fixture.json"),
                          "charged_device_peak": memory["peak_bytes"] if memory else None,
                          "memory_scope": "native_context_rmm_allocations" if memory else "unobserved",
                          "profile_included": memory is not None,
                          "live_at_context_teardown": memory["used_bytes"] if memory else None,
                          "prepared_state_reused_between_queries": False}))


if __name__ == "__main__":
    main()
