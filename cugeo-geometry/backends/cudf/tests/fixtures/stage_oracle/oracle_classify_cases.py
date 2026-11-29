# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from oracle_cases import CASES
from oracle_pair_cases import EMPTY_PT, multi, poly, pt, sq

def _cw(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]

JC_ZONES = [
    poly(sq(0, 0, 4, 4)),
    poly(sq(2, 2, 6, 6), _cw(3, 3, 5, 5)),
    multi([sq(6, 0, 8, 2)], [sq(8, 0, 10, 2)]),
    poly([(0, 6), (4, 6), (0, 10), (0, 6)]),
    poly(sq(0, 0, 4, 4)),
    poly([(5, 5), (9, 9), (9, 5), (5, 9), (5, 5)]),
    poly(sq(0, 0, 10, 10), _cw(1, 1, 2, 2), _cw(7, 1, 9, 3)),
    multi([sq(0, 0, 10, 10), _cw(2, 2, 8, 8)], [sq(4, 4, 6, 6)]),
    poly(sq(6, 6, 10, 10), [(8, 8), (9, 9), (10, 8), (8, 8)]),
    poly(sq(0, 5, 10, 5.5)),
    poly([(3, 3), (3, 3), (7, 3), (7, 7), (7, 7), (3, 7), (3, 3)]),
    poly([(1.25, 0.25), (9.75, 3.5), (4.5, 9.25), (1.25, 0.25)]),
    multi([sq(0.5, 0.5, 1.5, 1.5)], [sq(1.5, 1.5, 2.5, 2.5)]),
]

_GRID = ([pt(i * 0.5, j * 0.5) for i in range(21) for j in range(21)]
         + [pt(3.3333333333333335, 6.666666666666667), pt(2.0000000000000004, 8.0),
            pt(-1, -1), None, EMPTY_PT])
JC_TRIP_ROWS = len(_GRID)

CLASSIFY_TABLES = [
    ('jc_zone', [('zone_id', 'bigint NOT NULL', 'i'), ('name', 'text', 's'),
                 ('boundary', 'geometry', 'g')],
     [(z + 1, f'z{z + 1}', g) for z, g in enumerate(JC_ZONES)]),
    ('jc_trip', [('id', 'bigint NOT NULL', 'i'), ('pickup', 'geometry', 'g'),
                 ('dropoff', 'geometry', 'g')],
     [(5000 + (t * 7919) % 100003, _GRID[(t * 37 + 11) % len(_GRID)],
       _GRID[(t * t * 13 + t * 5 + 3) % len(_GRID)]) for t in range(JC_TRIP_ROWS)]),
]

_PREDICATES = {
    'within': 'ST_Within({a}, {b})',
    'contains': 'ST_Contains({a}, {b})',
    'intersects': 'ST_Intersects({a}, {b})',
    'covers': 'ST_Covers({a}, {b})',
    'covered_by': 'ST_CoveredBy({a}, {b})',
    'dwithin': 'ST_DWithin({a}, {b}, 0.5::float8)',
}

def _join(name, predicate, point, region_first):
    a, b = ('z.boundary', f't.{point}') if region_first else (f't.{point}', 'z.boundary')
    on = _PREDICATES[predicate].format(a=a, b=b)
    CASES.append((name, False, 'ii', f'SELECT t.id, z.zone_id FROM jc_trip t JOIN jc_zone z ON {on}'))

for _predicate in _PREDICATES:
    for _region_first in (False, True):
        _join(f'jc_{_predicate}_{"rf" if _region_first else "pf"}_dropoff', _predicate, 'dropoff',
              _region_first)
_join('jc_within_pf_pickup', 'within', 'pickup', False)
