#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only check: answers questions about the Parquet results history that ``results_history.py`` writes.

    uv run --only-group history python tools/results_history_query.py [--root DIR] history --host HOST
        (--case ID [--scale SCALE] | --test NAME | --suite NAME)
    uv run --only-group history python tools/results_history_query.py [--root DIR] regressions --host HOST
        [--percent X] [--min-ms MS] [--all]
    uv run --only-group history python tools/results_history_query.py [--root DIR] failures [--host HOST] [--gate]
    uv run --only-group history python tools/results_history_query.py [--root DIR] sql QUERY

The root is ``--root``, else ``$CUGEO_RESULTS_HISTORY``. DuckDB reads the history as three views, one per kind,
with the partition columns ``kind``, ``host`` and ``date``: ``spatialbench``, ``test`` and ``gate``
(``results_history.py`` names their columns). A kind with no file yet is an empty view of the same columns.

- ``history``: one host's rows for a SpatialBench case (every scale, or ``--scale``), a test, or a gate suite,
  oldest run first: when it ran, the commit, the run, and its outcome or status with its time.
- ``regressions``: the cases whose ``e2e_ms`` grew by more than ``--percent`` (default 10) and more than
  ``--min-ms`` (default 0) against the previous run of the same case and scale on the same host; the previous
  run is the latest earlier one that measured the case. Only the host's latest run is compared, or every run
  with ``--all``.
- ``failures``: per host and test (per gate suite with ``--gate``), the first and last run in which it failed
  or erred (for a gate suite, failed or was stopped by its window's deadline), with their commits, how many runs failed, and its status in the latest run that ran it.
- ``sql``: any query over the three views.

Every answer prints as tab-separated rows under a header, times in UTC. Exit status: 0 with a printed answer, 1 when the
answer has no row, 2 for a usage error or a missing history root.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import duckdb
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_history import SCHEMAS  # noqa: E402

KINDS = ("spatialbench", "test", "gate")
RUN_COLUMNS = "started_at, commit, run_id"


def connect(root: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    for kind in KINDS:
        files = root / f"kind={kind}"
        if any(files.rglob("*.parquet")):
            # Files written before a column existed read it as NULL.
            con.register(f"{kind}_schema", SCHEMAS[kind].empty_table())
            con.read_parquet(str(files / "**" / "*.parquet"), hive_partitioning=True, union_by_name=True).create_view(
                f"{kind}_files")
            con.execute(f"CREATE VIEW {kind} AS SELECT * FROM {kind}_files UNION ALL BY NAME "
                        f"SELECT * FROM {kind}_schema")
        else:
            empty = SCHEMAS[kind].append(pa.field("kind", pa.string())).append(pa.field("host", pa.string()))
            con.register(kind, empty.append(pa.field("date", pa.date32())).empty_table())
    return con


def history(con, args) -> duckdb.DuckDBPyRelation:
    if args.case:
        scale = "AND scale = $scale" if args.scale else ""
        return con.sql(f"SELECT {RUN_COLUMNS}, suite, scale, outcome, e2e_ms, "
                       "peak_device_bytes, device_memory_limit_bytes, device_free_bytes "
                       f"FROM spatialbench WHERE host = $host AND case_id = $case {scale} "
                       "ORDER BY started_at, scale",
                       params={"host": args.host, "case": args.case} | ({"scale": args.scale} if args.scale else {}))
    if args.test:
        return con.sql(f"SELECT {RUN_COLUMNS}, suite, status, time_s FROM test WHERE host = $host AND test = $test "
                       "ORDER BY started_at, suite", params={"host": args.host, "test": args.test})
    return con.sql(f"SELECT {RUN_COLUMNS}, status, duration_s, failure_class FROM gate "
                   "WHERE host = $host AND suite = $suite ORDER BY started_at",
                   params={"host": args.host, "suite": args.suite})


def regressions(con, args) -> duckdb.DuckDBPyRelation:
    latest = "" if args.all else ("AND run_id = (SELECT arg_max(run_id, started_at) FROM spatialbench "
                                  "WHERE host = $host)")
    return con.sql(f"""
        WITH timed AS (
            SELECT host, run_id, started_at, commit, case_id, scale, e2e_ms,
                   lag(e2e_ms) OVER w AS previous_ms, lag(commit) OVER w AS previous_commit,
                   lag(run_id) OVER w AS previous_run
            FROM spatialbench
            WHERE host = $host AND e2e_ms IS NOT NULL AND outcome IN ('ok-fast', 'ok-slow', 'ref-unavailable')
            WINDOW w AS (PARTITION BY host, case_id, scale ORDER BY started_at, run_id))
        SELECT started_at, commit, run_id, case_id, scale, previous_commit, previous_run, previous_ms, e2e_ms,
               round(100 * (e2e_ms - previous_ms) / previous_ms, 1) AS percent
        FROM timed
        WHERE previous_ms > 0 AND e2e_ms > previous_ms * (1 + $percent / 100) AND e2e_ms - previous_ms > $min_ms
              {latest}
        ORDER BY started_at, percent DESC, case_id, scale""",
                   params={"host": args.host, "percent": args.percent, "min_ms": args.min_ms})


def failures(con, args) -> duckdb.DuckDBPyRelation:
    kind, key, failed = (("gate", "suite", "status IN ('FAIL', 'STOP')") if args.gate else
                         ("test", "suite, test", "status IN ('fail', 'error')"))
    host = "WHERE host = $host" if args.host else ""
    return con.sql(f"""
        WITH rows AS (SELECT * FROM {kind} {host}),
        failed AS (
            SELECT host, {key}, count(DISTINCT run_id) AS failed_runs,
                   min(started_at) AS first_failed_at, arg_min(commit, started_at) AS first_commit,
                   max(started_at) AS last_failed_at, arg_max(commit, started_at) AS last_commit
            FROM rows WHERE {failed} GROUP BY host, {key}),
        latest AS (SELECT host, {key}, arg_max(status, started_at) AS latest_status FROM rows GROUP BY host, {key})
        SELECT failed.*, latest.latest_status FROM failed JOIN latest USING (host, {key})
        ORDER BY last_failed_at DESC, host, {key}""",
                   params={"host": args.host} if args.host else None)


def show(relation: duckdb.DuckDBPyRelation) -> int:
    rows = relation.project(", ".join(f'CAST("{column}" AS VARCHAR)' for column in relation.columns)).fetchall()
    print("\t".join(relation.columns))
    for row in rows:
        print("\t".join("" if value is None else str(value) for value in row))
    return 0 if rows else 1


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    top.add_argument("--root", help="the history root (default $CUGEO_RESULTS_HISTORY)")
    sub = top.add_subparsers(dest="command", required=True)
    one = sub.add_parser("history", help="a case's, test's or suite's results across runs on one host")
    one.add_argument("--host", required=True)
    subject = one.add_mutually_exclusive_group(required=True)
    subject.add_argument("--case")
    subject.add_argument("--test")
    subject.add_argument("--suite")
    one.add_argument("--scale")
    slower = sub.add_parser("regressions", help="cases slower than in the host's previous run")
    slower.add_argument("--host", required=True)
    slower.add_argument("--percent", type=float, default=10.0)
    slower.add_argument("--min-ms", type=float, default=0.0)
    slower.add_argument("--all", action="store_true", help="every run, not only the latest")
    failing = sub.add_parser("failures", help="first and last failure of each test")
    failing.add_argument("--host")
    failing.add_argument("--gate", action="store_true", help="gate suites instead of tests")
    query = sub.add_parser("sql", help="any query over the spatialbench, test and gate views")
    query.add_argument("query")
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "history" and args.scale and not args.case:
        print("results_history_query: --scale applies to --case only", file=sys.stderr)
        return 2
    root = args.root or os.environ.get("CUGEO_RESULTS_HISTORY")
    if not root or not Path(root).is_dir():
        print(f"results_history_query: no history root at {root!r}: pass --root or set CUGEO_RESULTS_HISTORY",
              file=sys.stderr)
        return 2
    con = connect(Path(root))
    if args.command == "sql":
        return show(con.sql(args.query))
    return show({"history": history, "regressions": regressions, "failures": failures}[args.command](con, args))


if __name__ == "__main__":
    sys.exit(main())
