#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SpatialBench with and without cugeo-geometry-cudf's device memory router, on one build.

    CUGEO_GEOMETRY_CUDF_LIBRARY=<build>/libcugeo_geometry_cudf.so \\
      uv run --group test python tools/router_spatialbench.py --data DIR --out OUT \\
        [--queries q1 q2 ...] [--rounds 2] [--warmup 1] [--samples 5]

Each round runs two fresh processes, one per configuration, in alternating
order (router first in odd rounds):

- router: the product default. The first query's context installs the router
  over RMM's initial resource; libcudf temporaries made inside a call are
  charged to the context's pool and limit, the rest pass to cudaMalloc.
- pool: before the first query the process makes an RMM CudaAsyncMemoryResource
  (a stream-ordered pool, as the context's is) RMM's current device resource,
  so the router stands aside and libcudf allocates every temporary from that
  pool directly.

Each process registers DIR/{trip,zone,customer,building} with
`cugeo.geometry.table_from_file` and times, per query, `warmup` untimed and
`samples` timed calls of `cugeo.geometry.sql(text, tables=...)` up to the
materialized host `Result.rows`. The queries are the canonical cases
(`spatialbench_generalization/cases/canonical/*/query.sql`): by default every
one, in query-number order; --queries names a subset.

Writes OUT/round-<n>-<configuration>.json (each sample, the row count and a
digest of the sorted rows) and OUT/summary.tsv: per query, each
configuration's median over every round's samples, its spread
((max - min) / median), the router's difference (router / pool - 1) and
whether both configurations returned the same rows. OUT must not exist.
Exits 1 when a query failed or the configurations' rows differ.

An evidence writer: it measures, it asserts no timing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE / "spatialbench_generalization" / "cases" / "canonical"
TABLES = ("trip", "zone", "customer", "building")
CONFIGURATIONS = ("router", "pool")


def canonical_queries() -> list[str]:
    """The canonical case names with a query, in query-number order."""
    names = [case.name for case in CASES.iterdir() if (case / "query.sql").is_file()]
    if not names:
        sys.exit(f"no canonical case under {CASES}")
    return sorted(names, key=lambda name: (len(name), name))


def query_text(name: str) -> str:
    return (CASES / name / "query.sql").read_text()


def rows_digest(rows: list) -> str:
    return hashlib.sha256(repr(sorted(map(repr, rows))).encode()).hexdigest()


def measure(configuration: str, data: Path, queries: list[str], warmup: int, samples: int) -> dict:
    if configuration == "pool":
        import rmm.mr

        rmm.mr.set_current_device_resource(rmm.mr.CudaAsyncMemoryResource())
    import cugeo.geometry as cugeo

    tables = {name: cugeo.table_from_file(str(data / name)) for name in TABLES}
    measured = {}
    for name in queries:
        text = query_text(name)
        record: dict = {"samples_ms": []}
        try:
            for index in range(warmup + samples):
                started = time.perf_counter()
                rows = cugeo.sql(text, tables=tables).rows
                elapsed = (time.perf_counter() - started) * 1e3
                if index >= warmup:
                    record["samples_ms"].append(elapsed)
            record["rows"] = len(rows)
            record["digest"] = rows_digest(rows)
        except Exception as error:  # noqa: BLE001 - recorded, and fails the run
            record["error"] = f"{type(error).__name__}: {error}"
        measured[name] = record
    return {"configuration": configuration, "queries": measured}


def child(args: argparse.Namespace) -> int:
    result = measure(args.configuration, args.data, args.queries, args.warmup, args.samples)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    return 0


def spread(values: list[float]) -> float:
    middle = statistics.median(values)
    return (max(values) - min(values)) / middle if middle else 0.0


def driver(args: argparse.Namespace) -> int:
    if args.out.exists():
        sys.exit(f"{args.out} exists")
    if not os.environ.get("CUGEO_GEOMETRY_CUDF_LIBRARY"):
        sys.exit("CUGEO_GEOMETRY_CUDF_LIBRARY is not set")
    args.out.mkdir(parents=True)
    runs: dict[str, list[dict]] = {configuration: [] for configuration in CONFIGURATIONS}
    for round_index in range(1, args.rounds + 1):
        order = CONFIGURATIONS if round_index % 2 else tuple(reversed(CONFIGURATIONS))
        for configuration in order:
            output = args.out / f"round-{round_index}-{configuration}.json"
            command = [sys.executable, __file__, "child", "--configuration", configuration,
                       "--data", str(args.data), "--output", str(output),
                       "--warmup", str(args.warmup), "--samples", str(args.samples),
                       "--queries", *args.queries]
            print(f"round {round_index} {configuration}", flush=True)
            subprocess.run(command, check=True)
            runs[configuration].append(json.loads(output.read_text()))
    failed = False
    lines = ["query\trouter_ms\trouter_spread\tpool_ms\tpool_spread\trouter_vs_pool\tsame_rows"]
    for name in args.queries:
        medians = {}
        spreads = {}
        digests = set()
        for configuration in CONFIGURATIONS:
            samples = []
            for run in runs[configuration]:
                record = run["queries"][name]
                if "error" in record:
                    print(f"{name} {configuration}: {record['error']}", file=sys.stderr)
                    failed = True
                    continue
                samples.extend(record["samples_ms"])
                digests.add(record["digest"])
            medians[configuration] = statistics.median(samples) if samples else float("nan")
            spreads[configuration] = spread(samples) if samples else float("nan")
        same = len(digests) == 1
        failed = failed or not same
        lines.append(f"{name}\t{medians['router']:.1f}\t{spreads['router']:.1%}\t"
                     f"{medians['pool']:.1f}\t{spreads['pool']:.1%}\t"
                     f"{medians['router'] / medians['pool'] - 1:+.1%}\t{'yes' if same else 'no'}")
    (args.out / "summary.tsv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


def main() -> int:
    queries = canonical_queries()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("child")
    run.add_argument("--configuration", choices=CONFIGURATIONS, required=True)
    run.add_argument("--output", type=Path, required=True)
    for target in (parser, run):
        target.add_argument("--data", type=Path, required=target is run)
        target.add_argument("--queries", nargs="+", choices=queries, default=queries)
        target.add_argument("--warmup", type=int, default=1)
        target.add_argument("--samples", type=int, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if args.command == "child":
        return child(args)
    if args.data is None or args.out is None:
        parser.error("--data and --out are required")
    return driver(args)


if __name__ == "__main__":
    sys.exit(main())
