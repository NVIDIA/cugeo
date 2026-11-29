#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Region-pair reach check over a canonical SpatialBench run (check, stdlib only).

Reads the latest attempt of each canonical case, q1 to q12, that `run.py run --cases 'canonical/*'` wrote under
OUT/runs/SCALE (QUERY.meta.json and QUERY.N.meta.json, the attempts run.py names), and sums the region-pair cursor counters of its `stage_program` profile records:
`region_pair_cursors` (cugeo_geometry_cuda_region_pair_cursor_create calls), `region_pair_cursor_strategies` and
`region_pair_cursor_declines` (cursors per reported candidate_strategy and candidate_decline) and
`region_pair_cursor_ms`. Prints one tab-separated row per query: its grade, those sums, and the stages its plan
selected (the run's `plans`), completed SPATIAL_JOIN candidate/refinement/exact-match sums and candidate
amplification (refinement pairs / exact matches; the refinement count when there is no match).

OPENS names the queries whose plans open region-pair cursors: Q9, whose building self-join runs keyed self-pairs.
Exits 1 when a query OPENS names reports no cursor, or another query reports one, naming each. Exits 2, naming the
query and the file, when a case has no run, a run file is missing, is not JSON or is not shaped as run.py writes it
(a `case` object; an `engine` object with an integer `rc` and a string `err`; a string `status` and `started`; a
list of `plans` objects), its engine failed, its profile has an error or no stage_program record, or a record lacks a
counter, holds a strategy or decline object whose names are not exactly the ones stage_executor.cpp writes or whose
counts do not sum to its region_pair_cursors, or holds a time that is not a finite nonnegative float.

    uv run --no-project python tools/spatialbench_generalization/region_pair_reach.py --out DIR [--scale sf1]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spatialbench_generalization.profile import read_profile  # noqa: E402

QUERIES = tuple(f"q{n}" for n in range(1, 13))
ATTEMPT = re.compile(r"(\.[0-9]+)?")
OPENS = frozenset({"q9"})
# The keys of region_pair_cursor_strategies and region_pair_cursor_declines, as
# backends/cudf/src/stage_executor.cpp writes them from the name tables of
# Env::RegionPairCursors (backends/cudf/src/stage_plan/stage_values.hpp).
STRATEGIES = frozenset({"none", "binary_bvh", "packed_str", "quadtree"})
PAIR_COUNTS = ("candidate_pairs", "refinement_pairs", "exact_match_pairs")
DECLINES = frozenset({"none", "nonfinite", "capacity", "empty", "degenerate_extent", "construction_failed"})


class Unreadable(Exception):
    """A case whose run or profile the check cannot read."""


def shaped(meta) -> bool:
    """Whether `meta` holds the fields this check reads, typed as run.py writes them."""
    if not isinstance(meta, dict):
        return False
    case, engine, plans = meta.get("case"), meta.get("engine"), meta.get("plans")
    return (isinstance(case, dict) and isinstance(case.get("id"), str) and isinstance(meta.get("started"), str)
            and isinstance(meta.get("attempt", ""), str) and ATTEMPT.fullmatch(meta.get("attempt", "")) is not None
            and isinstance(engine, dict) and type(engine.get("rc")) is int and isinstance(engine.get("err"), str)
            and isinstance(meta.get("status"), str) and isinstance(plans, list)
            and all(isinstance(plan, dict) and isinstance(plan.get("selection", "?"), str) for plan in plans))


def read_meta(path: Path, query: str) -> dict:
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError) as error:
        raise Unreadable(f"{query}: {path}: unreadable ({type(error).__name__}: {error})") from error
    if not shaped(meta):
        raise Unreadable(f"{query}: {path}: not a run.py meta")
    meta["path"] = path
    return meta


def latest(runs: Path, query: str) -> dict:
    paths = [p for p in runs.glob(f"{query}.*meta.json")
             if ATTEMPT.fullmatch(p.name.removeprefix(query).removesuffix(".meta.json"))]
    metas = [read_meta(p, query) for p in sorted(paths)]
    metas = [m for m in metas if m["case"]["id"] == query and m["case"].get("family") == "canonical"]
    if not metas:
        raise Unreadable(f"{query}: no canonical run under {runs}")
    return max(metas, key=lambda m: (m["started"], int(m["attempt"][1:]) if m.get("attempt") else 1))


def count(value) -> bool:
    return type(value) is int and value >= 0


def finite_time(value) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(float(value)) and value >= 0
    except OverflowError:
        return False


def counter(record: dict, key: str, where: str, names: frozenset[str] | None = None):
    """`key` of `record`: a finite nonnegative time, as a float, for a `_ms` key; with `names`, a count per name
    holding exactly `names` and summing to the record's region_pair_cursors; else a count."""
    value = record.get(key)
    if key.endswith("_ms"):
        if not finite_time(value):
            raise Unreadable(f"{where}: stage_program record without a valid {key}")
        return float(value)
    if names is not None:
        valid = (isinstance(value, dict) and set(value) == names and all(count(v) for v in value.values())
                 and sum(value.values()) == record.get("region_pair_cursors"))
    else:
        valid = count(value)
    if not valid:
        raise Unreadable(f"{where}: stage_program record without a valid {key}")
    return value


def reach(meta: dict, query: str) -> dict:
    """The query's sums and its printed row; Unreadable for anything this check cannot read."""
    if meta["engine"]["rc"] != 0:
        raise Unreadable(f"{query}: {meta['path']}: engine exited {meta['engine']['rc']}")
    where = f"{query}: {meta['path']}: engine.err {meta['engine']['err']!r}"
    try:
        text = Path(meta["engine"]["err"]).read_text(errors="replace")
    except (OSError, ValueError) as error:
        raise Unreadable(f"{where}: unreadable ({type(error).__name__}: {error})") from error
    profile = read_profile(text)
    if profile.error is not None:
        raise Unreadable(f"{where}: {profile.error}")
    records = [r for r in profile.other_stages if r.get("stage") == "operator" and r.get("operator") == "stage_program"]
    if not records:
        raise Unreadable(f"{where}: no stage_program profile record")
    row = {"cursors": 0, "strategies": {}, "declines": {}, "cursor_ms": 0.0, **dict.fromkeys(PAIR_COUNTS, 0)}
    for record in records:
        for key in PAIR_COUNTS:
            row[key] += counter(record, key, where)
        row["cursors"] += counter(record, "region_pair_cursors", where)
        row["cursor_ms"] += counter(record, "region_pair_cursor_ms", where)
        for key, field, names in (("strategies", "region_pair_cursor_strategies", STRATEGIES),
                                  ("declines", "region_pair_cursor_declines", DECLINES)):
            for name, count in counter(record, field, where, names).items():
                row[key][name] = row[key].get(name, 0) + count
    if not math.isfinite(row["cursor_ms"]):
        raise Unreadable(f"{where}: region_pair_cursor_ms sums past a finite float")
    plan = ";".join(plan.get("selection", "?") for plan in meta["plans"]) or "-"
    amplification = (f"{row['refinement_pairs'] / row['exact_match_pairs']:.6g}"
                     if row["exact_match_pairs"] else str(row["refinement_pairs"]))
    row["line"] = "\t".join((query, meta["status"], str(row["cursors"]), named(row["strategies"]),
                             named(row["declines"]), f"{row['cursor_ms']:.3f}", plan,
                             *(str(row[key]) for key in PAIR_COUNTS), amplification))
    return row


def named(counts: dict) -> str:
    return ",".join(f"{name}={count}" for name, count in sorted(counts.items()) if count) or "-"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the run.py --out directory")
    parser.add_argument("--scale", default="sf1")
    args = parser.parse_args(argv)
    runs = args.out / "runs" / args.scale
    rows = {}
    try:
        for query in QUERIES:
            try:
                rows[query] = reach(latest(runs, query), query)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
                raise Unreadable(f"{query}: unreadable run ({type(error).__name__}: {error})") from error
    except Unreadable as error:
        print(f"region-pair reach: {error}", file=sys.stderr)
        return 2
    print("\t".join(("query", "grade", "cursors", "strategies", "declines", "cursor_ms", "plan",
                      *PAIR_COUNTS, "candidate_amplification")))
    for row in rows.values():
        print(row["line"])
    wrong = [query for query in QUERIES if (rows[query]["cursors"] > 0) != (query in OPENS)]
    for query in wrong:
        print(f"region-pair reach: {query} opened {rows[query]['cursors']} region-pair cursors, expected "
              f"{'at least one' if query in OPENS else 'none'}", file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
