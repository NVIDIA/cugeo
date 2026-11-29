#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tables of the point-in-polygon comparison's timings, in Markdown, from run.py's records.

For each cell of cells.tsv that has records under OUT, and each side:

- cold: iteration 0 of each process (the first run in a fresh process), median over the repetitions;
- warm: every later iteration of every repetition, median, and the spread (minimum to maximum) of build + query;
- throughput: points per second over the warm median of build + query.

`ratio` is cuSpatial's time over cuGeo's (above 1: cuGeo is faster), warm and cold. A side whose records are
not `ok` shows its status and the cell's size. A cuGeo iteration without an index hit has no build split; its
total is its first run's time. Per family, the crossover line names the cells between which the warm ratio
passes 1. `pairs` is the pair count both sides returned in every iteration, or each side's distinct counts when
they differ; a timing beside differing counts is not a like-for-like comparison. check.py, not this report,
decides correctness.

The records must come from one setting: the GPU, driver and commit of every record, and the versions, parameters
(allocator and quadtree) of every `ok` record of a side, are each one value, and the `ok` records of a cell hold
one pair of input digests. Otherwise the report exits 2 naming the field, since pooled medians of different
settings are not a measured comparison.

    report.py --out OUT [--cells cells.tsv]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cuspatial_comparison import grid  # noqa: E402


def totals(iterations: list[dict]) -> list[float]:
    return [i["first_ms"] if i.get("build_ms") is None else i["build_ms"] + i["query_ms"] for i in iterations]


def part(iterations: list[dict], key: str) -> str:
    values = [i[key] for i in iterations if i.get(key) is not None]
    return f"{statistics.median(values):.2f}" if values else "n/a"


def summary(records: list[dict]) -> dict | None:
    ok = [r for r in records if r["status"] == "ok"]
    if not ok or len(ok) != len(records):
        return None
    cold = [r["iterations"][0] for r in ok]
    warm = [i for r in ok for i in r["iterations"][1:]]
    warm_totals = totals(warm)
    return {"cold": f"{part(cold, 'build_ms')} / {part(cold, 'query_ms')}",
            "warm": f"{part(warm, 'build_ms')} / {part(warm, 'query_ms')}",
            "cold_total": statistics.median(totals(cold)), "warm_total": statistics.median(warm_totals),
            "spread": f"{min(warm_totals):.2f}-{max(warm_totals):.2f}", "reps": len(ok), "warm_n": len(warm),
            "pairs": sorted({i["pairs"] for r in ok for i in r["iterations"]})}


def pairs(sides: dict) -> str:
    """`N` when both sides returned N pairs in every iteration, else each side's distinct counts."""
    counts = {side: "/".join(map(str, s["pairs"])) if s else "" for side, s in sides.items()}
    if counts["cugeo"] == counts["cuspatial"] and "/" not in counts["cugeo"]:
        return counts["cugeo"]
    return f"cuGeo {counts['cugeo'] or '-'}; cuSpatial {counts['cuspatial'] or '-'}"


def mixed_settings(records: list[dict]) -> str:
    """Empty when the records share one setting (module docstring), else the first field that varies."""
    for field in ("gpu", "driver", "commit"):
        if len({r["context"].get(field) for r in records}) > 1:
            return f"records come from more than one {field}"
    ok = [r for r in records if r["status"] == "ok"]
    for side in ("cugeo", "cuspatial"):
        for field in ("versions", "parameters"):
            if len({json.dumps(r.get(field, {}), sort_keys=True) for r in ok if r["side"] == side}) > 1:
                return f"{side} records come from more than one set of {field}"
    inputs: dict[str, set] = {}
    for r in ok:
        inputs.setdefault(r["cell"], set()).add((r["points_digest"], r["polygons_digest"]))
    for cell, digests in inputs.items():
        if len(digests) > 1:
            return f"{cell}: records hold more than one input"
    return ""


def size(cell: grid.Cell) -> str:
    rings = 1 + cell.h
    return f"{cell.n} points, {cell.p // cell.ps} polygons x {cell.v * rings} vertices"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cells", type=Path, default=HERE / "cells.tsv")
    args = parser.parse_args()
    records = [json.loads(line) for line in (args.out / "records.jsonl").read_text().splitlines()]
    if conflict := mixed_settings(records):
        print(f"report: {conflict}; report one setting per OUT", file=sys.stderr)
        return 2
    with args.cells.open(newline="") as handle:
        plan = list(csv.DictReader(handle, delimiter="\t"))
    contexts = {(r["context"].get("gpu"), r["context"].get("driver"), r["context"].get("commit")) for r in records}
    versions = {json.dumps(r.get("versions", {}), sort_keys=True) for r in records if r["status"] == "ok"}
    parameters = {json.dumps(r.get("parameters", {}), sort_keys=True) for r in records if r["status"] == "ok"}
    print("Records: " + "; ".join(f"GPU {g}, driver {d}, commit {c}" for g, d, c in sorted(contexts, key=str)))
    print("Versions: " + "; ".join(sorted(versions)))
    print("Parameters: " + "; ".join(sorted(parameters)) + "\n")
    print("Times in ms, build / query; spread is the warm build + query range; ratio is cuSpatial / cuGeo. cuGeo's "
          "build is its first run minus its second; a negative build is within run-to-run noise.\n")
    for family in dict.fromkeys(row["family"] for row in plan):
        rows = [row for row in plan if row["family"] == family]
        if not any(r["cell"] == grid.Cell.parse(row["cell"]).spec() for row in rows for r in records):
            continue
        print(f"### {family}\n")
        print("| cell | cuGeo cold | cuGeo warm | cuGeo spread | cuSpatial cold | cuSpatial warm | cuSpatial spread "
              "| cuGeo Mpts/s | cuSpatial Mpts/s | ratio warm | ratio cold | pairs | runs |")
        print("|" + " --- |" * 13)
        ratios = []
        for row in rows:
            cell = grid.Cell.parse(row["cell"])
            sides = {side: summary([r for r in records if r["cell"] == cell.spec() and r["side"] == side])
                     for side in ("cugeo", "cuspatial")}
            statuses = {side: sorted({r["status"] for r in records if r["cell"] == cell.spec() and r["side"] == side})
                        for side in sides}
            if not any(statuses.values()):
                continue
            cols = [row["cell"]]
            for side in ("cugeo", "cuspatial"):
                s = sides[side]
                cols += [s["cold"], s["warm"], s["spread"]] if s else [f"{','.join(statuses[side]) or 'missing'} "
                                                                       f"({size(cell)})", "", ""]
            for side in ("cugeo", "cuspatial"):
                s = sides[side]
                cols.append(f"{cell.n / s['warm_total'] / 1e3:.1f}" if s else "")
            if sides["cugeo"] and sides["cuspatial"]:
                warm = sides["cuspatial"]["warm_total"] / sides["cugeo"]["warm_total"]
                cold = sides["cuspatial"]["cold_total"] / sides["cugeo"]["cold_total"]
                cols += [f"{warm:.2f}", f"{cold:.2f}"]
                ratios.append((row["cell"], warm))
            else:
                cols += ["", ""]
            cols.append(pairs(sides) if any(sides.values()) else "")
            cols.append(" / ".join(f"{sides[s]['reps']}x{1 + sides[s]['warm_n'] // sides[s]['reps']}"
                                   if sides[s] else "-" for s in ("cugeo", "cuspatial")))
            print("| " + " | ".join(cols) + " |")
        crossings = [f"{a} ({ra:.2f}) to {b} ({rb:.2f})" for (a, ra), (b, rb) in zip(ratios, ratios[1:])
                     if (ra - 1) * (rb - 1) < 0]
        print(f"\nCrossover: {'; '.join(crossings) if crossings else 'none'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
