#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check backends/cuda/tests/geometry/fixtures/length-rows-oracle.tsv.

Each case is a LineString of `vertices` vertices alternating between (0, 0) and (x, y), vertex k
at (x, y) for odd k; every segment has the length sqrt(x^2 + y^2). A line holds the case's name,
vertex count, x and y (Python's round-trip repr) and the big-endian hex of the reference's
float8 ST_Length. `backends/cuda/tests/sdk/geometry_functions.cpp` builds the same rows
and grades LENGTH against these values within the agreement band of
backends/cuda/contracts/geometry-functions.md ("Length and perimeter").

The values were captured outside this repository from the pinned reference recorded in
length-rows-manifest.json (tools/oracle_manifest.py), by `capture_sql()`'s query run in a private
scratch database: one row per case, in case order, its last column the hex value. Nothing in this
tool runs that query. `check` reads files only: it exits 1 when the reference identity, the TSV,
the sha256 of the capture SQL or the cases differ from the manifest or this tool.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from oracle_support import GEOMETRY_FIXTURE_FILES, check, literal

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "backends/cuda/tests/geometry/fixtures/length-rows-oracle.tsv"
MANIFEST = FIXTURE.with_name("length-rows-manifest.json")
GENERATOR = "tools/geometry_length_oracle.py"
# (name, vertices, x, y): the longest row of each summation shape of the LENGTH kernel (one
# thread up to 32 vertices, one warp up to 8192, the block beyond), whose identical segments
# make a sequential sum round the same way at every step.
CASES = (
    ("alternating 32", 32, 1.0, 0.1),
    ("alternating 8192", 8192, 1.0, 0.1),
    ("alternating 100001 diagonal", 100001, 1.0, 1.0),
)


def capture_sql() -> str:
    """The text of the capture query, whose sha256 the manifest records."""
    selects = [
        f"SELECT {i},{literal(name)},{vertices},{x!r}::float8,{y!r}::float8,"
        f"encode(float8send(ST_Length(ST_MakeLine(ARRAY("
        f"SELECT ST_MakePoint(CASE WHEN k % 2 = 1 THEN {x!r}::float8 ELSE 0 END,"
        f"CASE WHEN k % 2 = 1 THEN {y!r}::float8 ELSE 0 END)"
        f" FROM generate_series(0,{vertices - 1}) k ORDER BY k)))),'hex')"
        for i, (name, vertices, x, y) in enumerate(CASES)]
    return "\nUNION ALL\n".join(selects) + "\nORDER BY 1;\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("check",))
    parser.parse_args()
    return check(MANIFEST, GENERATOR, {FIXTURE: [list(case) for case in CASES]}, capture_sql,
                 GEOMETRY_FIXTURE_FILES)


if __name__ == "__main__":
    sys.exit(main())
