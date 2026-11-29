#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact, SedonaDB-independent cross-check of the checked-in Q12 SF1 oracle.

Full brute-force KNN in DuckDB (6M trips x 20k buildings) takes about 1.1 ms
per trip on 8 threads, roughly 1.8 hours, so this check is complete by bound
instead of by enumeration:

1. numpy/scipy/shapely: for every trip, an upper bound on its average distance
   to its five nearest buildings, namely the mean of the five smallest planar
   distances to one boundary coordinate per building row. dist(p, B) <= dist(p, v)
   for any coordinate v of B, and the true 5-NN mean is the minimum over all
   5-subsets, so it can only be smaller. A trip whose bound is below the
   oracle's 100th value cannot be in the top 100.
2. DuckDB spatial: exact brute-force KNN for every remaining candidate through a
   LATERAL join (ORDER BY ST_Distance LIMIT 5), ranked as Q12 ranks
   (average DESC, t_tripkey ASC).

The oracle passes when the candidates' top 100 has the oracle's keys in the
oracle's order and every average agrees within the probe runner's tolerance
(rel 1e-6, abs 1e-9). Run in the sedona-spatialbench uv environment under the
host-memory cap:

    systemd-run --user --scope -q -p MemoryMax=48G -p MemorySwapMax=0 \\
      uv run --project ../../sedona-spatialbench --no-sync --frozen python \\
      tools/spatialbench_q12_sf1_crosscheck.py <sf1-dir>

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree

ORACLE = (
    Path(__file__).resolve().parents[1]
    / "crates/execution/tests/fixtures/spatialbench-q12/sf1-expected.tsv"
)
RTOL, ATOL = 1e-6, 1e-9


def main() -> int:
    sf1 = Path(sys.argv[1])
    building_path = sf1 / "building/building.1.parquet"
    with ORACLE.open(newline="") as handle:
        oracle = [(int(k), float(v)) for k, v in list(csv.reader(handle, delimiter="\t"))[1:]]
    threshold = oracle[-1][1]

    buildings = shapely.from_wkb(pq.read_table(building_path, columns=["b_boundary"]).column(0).to_pylist())
    assert not (shapely.is_missing(buildings) | shapely.is_empty(buildings)).any()
    vertex = np.array([shapely.get_coordinates(g)[0] for g in buildings])
    trips = pq.ParquetDataset(sf1 / "trip").read(columns=["t_tripkey", "t_pickuploc"])
    keys = trips.column("t_tripkey").to_numpy()
    points = shapely.get_coordinates(shapely.from_wkb(trips.column("t_pickuploc").to_pylist()))
    assert len(points) == len(keys)
    distances, _ = cKDTree(vertex).query(points, k=5, workers=8)
    upper = distances.mean(axis=1)
    keep = upper >= threshold * (1 - 1e-9)
    candidates = keys[keep]

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; SET threads=8")
    con.execute("CREATE TABLE candidate(k BIGINT)")
    con.executemany("INSERT INTO candidate VALUES (?)", [[int(k)] for k in candidates])
    ranked = con.execute(
        f"""
        WITH b AS (SELECT ST_GeomFromWKB(b_boundary) g FROM '{building_path}'),
        t AS (SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) p FROM '{sf1}/trip/*.parquet'
              WHERE t_tripkey IN (SELECT k FROM candidate))
        SELECT t.t_tripkey, avg(n.d), count(*)
        FROM t, LATERAL (SELECT ST_Distance(t.p, b.g) d FROM b ORDER BY d LIMIT 5) n
        GROUP BY t.t_tripkey ORDER BY 2 DESC, 1 ASC LIMIT 100"""
    ).fetchall()
    assert all(count == 5 for _, _, count in ranked)
    pairs = list(zip(ranked, oracle))
    report = {
        "duckdb": duckdb.__version__,
        "trips": int(len(keys)),
        "buildings": int(len(buildings)),
        "candidates": int(len(candidates)),
        "max_excluded_upper_bound_margin": float(threshold - upper[~keep].max()),
        "keys_and_order_equal": [k for k, _, _ in ranked] == [k for k, _ in oracle],
        "within_tolerance": len(ranked) == len(oracle)
        and all(math.isclose(a, v, rel_tol=RTOL, abs_tol=ATOL) for (_, a, _), (_, v) in pairs),
        "bit_identical_averages": sum(a == v for (_, a, _), (_, v) in pairs),
        "max_abs_diff": max(abs(a - v) for (_, a, _), (_, v) in pairs),
    }
    print(json.dumps(report))
    return 0 if report["keys_and_order_equal"] and report["within_tolerance"] else 1


if __name__ == "__main__":
    sys.exit(main())
