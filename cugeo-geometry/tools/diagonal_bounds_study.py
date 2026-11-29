#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline replay of the diagonal support directions' rejections.

Runs outside the engine, uses no GPU and queries no reference. Requires the
library's pinned shapely.

`bounds` computes a geometry's inclusive, saturated, outward fp32 row box
independently on the host. Binary64 sums and differences are widened by one
binary64 neighbor before reducing their bounds; a separate variant rounds these
bounds outward to fp32, allowing infinities.

`replay` reads a probe directory (`rows.tsv` of WKB occurrences, `oracle.tsv` of
exact intersection verdicts, `probe.json` of their digests and rejection counts)
and the shared coverage-study probe's pair TSV, requires that exact pair bag and
matching production/replay/oracle verdicts, fails on a diagonal rejection of a
matching pair, and sums ray-edge inspections and segment-contact calls
separately by rejection. Whole-stage replay operations do not measure production
scheduling or cycles. It writes JSON to stdout and never changes an index.

    uv run --only-group benchmark --with shapely==2.1.2 python tools/diagonal_bounds_study.py \
      --probe-dir PROBE replay PAIRS.tsv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct


FLOAT_MAX = float.fromhex("0x1.fffffep+127")


def round32(value: float, upward: bool) -> float:
    """Directed binary64-to-binary32 conversion, preserving infinities."""
    try:
        rounded = struct.unpack("=f", struct.pack("=f", value))[0]
    except OverflowError:
        rounded = math.copysign(math.inf, value)
    if (upward and rounded < value) or (not upward and rounded > value):
        if rounded == 0:
            return math.copysign(2.0 ** -149, 1 if upward else -1)
        bits = struct.unpack("=I", struct.pack("=f", rounded))[0]
        bits += 1 if (rounded > 0) == upward else -1
        rounded = struct.unpack("=f", struct.pack("=I", bits))[0]
    return rounded


@dataclass(frozen=True)
class Bounds:
    box: tuple[float, ...]
    diagonal64: tuple[float, ...]
    diagonal32: tuple[float, ...]


def bounds(coordinates) -> Bounds | None:
    """Bounds of finite XY vertices of linear geometry; None for EMPTY/NULL."""
    low = [math.inf] * 4
    high = [-math.inf] * 4
    for x, y in coordinates:
        x, y = float(x), float(y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("nonfinite XY coordinate")
        for axis, value in enumerate((x, y, x + y, x - y)):
            lo = value if axis < 2 else math.nextafter(value, -math.inf)
            hi = value if axis < 2 else math.nextafter(value, math.inf)
            low[axis] = min(low[axis], lo)
            high[axis] = max(high[axis], hi)
    if low[0] > high[0]:
        return None
    box = tuple(round32(min(FLOAT_MAX, max(-FLOAT_MAX, v)), up)
                for v, up in ((low[0], False), (high[0], True),
                              (low[1], False), (high[1], True)))
    diagonal = (low[2], high[2], low[3], high[3])
    stored = tuple(round32(v, bool(i % 2)) for i, v in enumerate(diagonal))
    return Bounds(box, diagonal, stored)


def separated(a, b) -> bool:
    """Strict interval separation; touching projections remain candidates."""
    return a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def replay_summary(oracle: dict, intervals: dict, rows) -> dict:
    """Check the complete oracle pair bag and sum replay operations by rejection."""
    seen = set()
    totals = {key: 0 for key in ("pairs", "rejected64", "rejected32", "ray_edges", "segment_tests",
                                "rejected64_ray_edges", "rejected64_segment_tests",
                                "rejected32_ray_edges", "rejected32_segment_tests")}
    for row in rows:
        a, b = int(row["left"]), int(row["right"])
        pair = (a, b)
        if pair in seen or pair not in oracle:
            raise ValueError("duplicate or unexpected replay pair")
        seen.add(pair)
        if int(row["intersects"]) != oracle[pair] or int(row["replay"]) != oracle[pair]:
            raise ValueError("replay, production or oracle verdict differs")
        counts = {key: int(row[f"replay_{key}"]) for key in ("ray_edges", "segment_tests")}
        if any(v < 0 for v in counts.values()):
            raise ValueError("negative replay work")
        totals["pairs"] += 1
        for key, value in counts.items():
            totals[key] += value
        for bits in (64, 32):
            reject = separated(getattr(intervals[a], f"diagonal{bits}"),
                               getattr(intervals[b], f"diagonal{bits}"))
            if reject and oracle[pair]:
                raise ValueError("diagonal rejection lost an ST_Intersects match")
            if reject:
                totals[f"rejected{bits}"] += 1
                for key, value in counts.items():
                    totals[f"rejected{bits}_{key}"] += value
    if not seen or seen != oracle.keys():
        raise ValueError("empty or incomplete replay pair bag")
    return totals


def replay(probe_dir: Path, pairs: Path) -> dict:
    import shapely

    record = json.loads((probe_dir / "probe.json").read_text())
    if set(record["files"]) != {"rows.tsv", "oracle.tsv"}:
        raise ValueError("probe input inventory differs")
    for name, digest in record["files"].items():
        if sha256(probe_dir / name) != digest:
            raise ValueError("probe input digest differs")
    intervals = {}
    with (probe_dir / "rows.tsv").open() as stream:
        for line in stream:
            key, payload = line.strip().split("\t")
            key = int(key)
            if key in intervals:
                raise ValueError("duplicate input occurrence")
            g = None if payload == "NULL" else shapely.from_wkb(bytes.fromhex(payload))
            intervals[key] = bounds([] if g is None else shapely.get_coordinates(g))
    oracle = {}
    for line in (probe_dir / "oracle.tsv").read_text().splitlines():
        a, b, hit = map(int, line.split("\t"))
        if (a, b) in oracle or hit not in (0, 1):
            raise ValueError("duplicate or malformed oracle pair")
        oracle[a, b] = hit
    with pairs.open() as stream:
        totals = replay_summary(oracle, intervals, csv.DictReader(stream, delimiter="\t"))
    for bits in (64, 32):
        if totals[f"rejected{bits}"] != record["measurement"][f"rejected{bits}"]:
            raise ValueError("replayed rejection count differs from host measurement")
    return {"workload": record["measurement"]["workload"], **totals,
            "scope": "whole-stage evaluator replay; production sliced scheduling and wall time unmeasured",
            "pairs_sha256": sha256(pairs), "probe_sha256": sha256(probe_dir / "probe.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe-dir", type=Path, required=True,
                        help="directory holding the exported WKB occurrences and the complete pair oracle")
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("replay")
    p.add_argument("pairs", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.probe_dir, args.pairs)), flush=True)


if __name__ == "__main__":
    main()
