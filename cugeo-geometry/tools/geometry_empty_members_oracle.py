#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WKT cases of the cugeo-geometry-cuda EMPTY-member fixtures.

Independent SQL member lists, WKB and function answers are retained in
backends/cuda/tests/geometry/fixtures/empty-members-*.tsv and sealed
by empty-members-manifest.json; geometry_buffer_oracle.py consumes CASES.
"""

SQUARE = "(0 0,4 0,4 4,0 4,0 0)"
HOLED = "((10 0,13 0,13 3,10 3,10 0),(11 1,11 2,12 1,11 1))"
CASES = [
    ("multipolygon-first", f"MULTIPOLYGON(EMPTY,({SQUARE}),{HOLED})"),
    ("multipolygon-middle", f"MULTIPOLYGON(({SQUARE}),EMPTY,{HOLED})"),
    ("multipolygon-last", f"MULTIPOLYGON(({SQUARE}),{HOLED},EMPTY)"),
    ("multipolygon-every", "MULTIPOLYGON(EMPTY,EMPTY)"),
    ("multipolygon-none", "MULTIPOLYGON EMPTY"),
    ("multipoint-first", "MULTIPOINT(EMPTY,(1 1),(2 2))"),
    ("multipoint-middle", "MULTIPOINT((1 1),EMPTY,(2 2))"),
    ("multipoint-last", "MULTIPOINT((1 1),(2 2),EMPTY)"),
    ("multipoint-every", "MULTIPOINT(EMPTY,EMPTY)"),
    ("multipoint-none", "MULTIPOINT EMPTY"),
    ("multilinestring-first", "MULTILINESTRING(EMPTY,(0 0,1 1),(2 2,3 3,4 2))"),
    ("multilinestring-middle", "MULTILINESTRING((0 0,1 1),EMPTY,(2 2,3 3,4 2))"),
    ("multilinestring-last", "MULTILINESTRING((0 0,1 1),(2 2,3 3,4 2),EMPTY)"),
    ("multilinestring-every", "MULTILINESTRING(EMPTY,EMPTY)"),
    ("multilinestring-none", "MULTILINESTRING EMPTY"),
    ("point", "POINT(5 5)"),
    ("point-empty", "POINT EMPTY"),
    ("linestring", "LINESTRING(20 0,22 0,22 2)"),
    ("linestring-empty", "LINESTRING EMPTY"),
    ("polygon", f"POLYGON({SQUARE})"),
    ("polygon-empty", "POLYGON EMPTY"),
]
