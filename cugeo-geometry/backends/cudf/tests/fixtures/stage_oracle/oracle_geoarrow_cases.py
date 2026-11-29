# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from oracle_cases import CASES

HEX = "encode(ST_AsBinary({0}, 'NDR'), 'hex')"

def constant_rows(row: str) -> str:
    """`trip` crossed with the one geometry `row` selects, by trip id."""
    return f"""
        SELECT t.id, {HEX.format('p.g')}
        FROM trip t, ({row}) p
        ORDER BY t.id"""

CASES += [
    # Trip 1003's pickup is NULL: every row of the result is NULL.
    ('ga_null_constant', True, 'is',
     constant_rows('SELECT pickup AS g FROM trip WHERE id = 1003 LIMIT 1')),
    ('ga_constant_point', True, 'is',
     constant_rows('SELECT pickup AS g FROM trip WHERE id = 1001 LIMIT 1')),
    # Two rings: the repeat copies the ring offsets of every row.
    ('ga_constant_polygon', True, 'is',
     constant_rows("SELECT boundary AS g FROM zone WHERE name = 'hole' LIMIT 1")),
    # Two parts: the repeat copies three levels of offsets.
    ('ga_constant_multipolygon', True, 'is',
     constant_rows("SELECT boundary AS g FROM zone WHERE name = 'Z2' LIMIT 1")),
    ('ga_zero_rows', True, 'is', f"""
        SELECT t.id, {HEX.format('t.pickup')} FROM trip t WHERE t.id < 0 ORDER BY t.id"""),
]
