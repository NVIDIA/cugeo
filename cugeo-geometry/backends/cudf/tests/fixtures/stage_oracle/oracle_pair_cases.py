# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pair_oracle_model.py derives expectations independently of captured SQL rows;
PP_BLDG_OVERLAP is a hand-listed dyadic overlap model. Stored captures validate
these models and retain divergences separately; stage_oracle.json seals provenance."""
from __future__ import annotations

import math
import struct
from decimal import Decimal
from typing import NamedTuple

import pair_oracle_model as m

# Every geometry tuple ends in its SRID (None: plain WKB, SRID 0).

def pt(x, y, srid=None):
    return ('POINT', x, y, srid)

def empty_pt(srid=None):
    return ('POINT_EMPTY', srid)

EMPTY_PT = empty_pt()

def sq(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]

def poly(*rings, srid=None):
    return ('POLYGON', [list(rings)], srid)

def multi(*polygons):
    return ('MULTIPOLYGON', [list(rings) for rings in polygons], None)

def empty_poly(srid=None):
    return ('POLYGON', [], srid)

def line(*points, srid=None):
    return ('LINESTRING', list(points), srid)

EMPTY_POLY = empty_poly()

def wkb(geom):
    """Little-endian WKB hex (EWKB when the geometry has an SRID); None for NULL."""
    if geom is None:
        return None
    kind, srid = geom[0], geom[-1]

    def header(code, srid=None):
        if srid is None:
            return struct.pack('<BI', 1, code)
        return struct.pack('<BII', 1, code | 0x20000000, srid)

    def polygon(rings, srid=None):
        out = header(3, srid) + struct.pack('<I', len(rings))
        for ring in rings:
            out += struct.pack('<I', len(ring)) + b''.join(struct.pack('<dd', *p) for p in ring)
        return out

    if kind == 'POINT_EMPTY':  # EMPTY Point: the NaN, NaN payload
        return (header(1, srid) + struct.pack('<dd', math.nan, math.nan)).hex()
    if kind == 'POINT':
        return (header(1, srid) + struct.pack('<dd', geom[1], geom[2])).hex()
    if kind == 'POLYGON':
        return polygon(geom[1][0] if geom[1] else [], srid).hex()
    if kind == 'LINESTRING':
        return (header(2, srid) + struct.pack('<I', len(geom[1]))
                + b''.join(struct.pack('<dd', *p) for p in geom[1])).hex()
    return (header(6, srid) + struct.pack('<I', len(geom[1]))
            + b''.join(polygon(r) for r in geom[1])).hex()

def model_point(geom):
    if geom is None:
        return None
    return m.EMPTY if geom[0] == 'POINT_EMPTY' else (geom[1], geom[2])

def model_polygons(geom):
    return None if geom is None else geom[1]

INF = math.inf
NAN = math.nan
# pp_trip: same-row pickup/dropoff Points and a Decimal(15,5) distance. Keys
# are not in insertion order. Ratio ties: 9, 17, 23 and 80 (dist 10, length
# 5) tie on ratio and distance (id decides); 4 (dist 20, length 10) ties
# them on ratio only. Ratio +0 ties -0 (8, 50, 52: distance decides).
PP_TRIP = [
    (17, '10', pt(0, 0), pt(3, 4)),
    (4, '20', pt(1, 1), pt(7, 9)),
    (9, '10', pt(10, 10), pt(13, 6)),
    (23, '10', pt(0, 0), pt(-3, -4)),
    (2, '5', pt(2, 2), pt(2, 2)),                       # length 0: NULLIF -> NULL ratio
    (31, '7.5', None, pt(1, 1)),
    (12, '3', pt(1, 1), None),
    (5, None, pt(0, 0), pt(6, 8)),                       # NULL decimal
    (40, '-12.34567', pt(0.1, 0.2), pt(0.7, 1.1)),       # negative, non-dyadic
    (8, '0', pt(0, 0), pt(1, 0)),                        # ratio +0; efficiency NULL
    (15, '99999.99999', pt(-0.0, 0.0), pt(0.0, 1e-200)),  # dy*dy underflows: length 0
    (27, '1.5', EMPTY_PT, pt(3, 3)),                     # length +0, distance NULL
    (33, '2.5', pt(3, 3), EMPTY_PT),
    (1, '4', EMPTY_PT, EMPTY_PT),
    (50, '8', pt(0, 0), pt(1e200, 1e200)),               # length +Inf, distance NULL
    (52, '-3', pt(0, 0), pt(1e200, -1e200)),             # ratio -3 / Inf = -0
    (51, '1', pt(0, 0), pt(1e39, 0)),                    # distance >= FLT_MAX: NULL
    (60, '-0.00001', pt(5, 5), pt(5, 6)),
    (61, '12345.6789', pt(1.5, -2.25), pt(-3.75, 4.125)),
    (70, '9999999999.99999', pt(0, 0), pt(0, 1e-3)),     # largest ratio
    (3, '0.5', None, None),
    (71, '3.3', pt(7.1, 2.9), pt(7.1, 2.9)),
    (80, '10', pt(0, 0), pt(4, 3)),
    (90, '1', pt(1, 0), pt(0, 0)),
    (95, '-7', pt(0, 0), pt(0, 2)),
    (53, '2', pt(0, 200), pt(m.FLT_MAX, 200)),            # distance == FLT_MAX: NULL
    (54, '2', pt(0, 300), pt(math.nextafter(m.FLT_MAX, 0), 300)),  # 1 ulp below: returned
]
PP_TRIP_NONFINITE = [
    (45, '6', pt(100, 100), pt(NAN, 1)),                  # one NaN: not EMPTY; length NaN,
                                                          # distance NULL, ratio NaN
    (46, '1', pt(0, 0), pt(INF, 0)),                      # length +Inf, distance NULL
    (47, '2', pt(INF, 1), pt(INF, 1)),                    # Inf - Inf: length NaN
    (48, '3', pt(0, 0), pt(3, 4)),
]
# pp_trip_big: a Point-pair length is either below ~1.34e154 or +Inf (dx*dx
# overflows first), so `/ 0.000009` cannot overflow; a smaller literal
# divisor can. Row 1's distance form is NULL (>= FLT_MAX); row 4's length is
# +Inf, and Inf / literal is +Inf without an error.
PP_TRIP_BIG = [
    (1, '1', pt(0, 0), pt(1e150, 0)),
    (2, '2', pt(0, 0), pt(1e-30, 0)),
    (3, '3', pt(1, 1), pt(4, 5)),
    (4, '4', pt(0, 0), pt(1e305, 0)),
]
# pp_trip_srid: EWKB with SRID 4326. Mixed SRIDs error even beside EMPTY; a
# NULL side short-circuits (strict); equal nonzero SRIDs measure normally.
PP_TRIP_SRID = [
    (1, '1', pt(0, 0), pt(3, 4)),
    (2, '2', None, pt(1, 1, 4326)),
    (3, '3', pt(1, 1, 4326), pt(4, 5, 4326)),
    (4, '4', pt(0, 0), pt(1, 1, 4326)),
]
# pp_trip_srid_empty: an EMPTY Point with SRID 4326 beside a plain Point still
# raises the mixed-SRID error (EMPTY does not short-circuit it).
PP_TRIP_SRID_EMPTY = [
    (1, '1', pt(0, 0), pt(3, 4)),
    (2, '2', empty_pt(4326), pt(1, 1)),
]

# pp_bldg: (label, key, geometry, area). Pair overlaps are in PP_BLDG_OVERLAP.
PP_BLDG = [
    ('A', 10, poly(sq(0, 0, 4, 4)), 16.0),
    ('B', 3, poly(sq(2, 2, 6, 6)), 16.0),
    ('C', 7, poly(sq(0, 0, 4, 4)), 16.0),                  # identical to A: IoU 1
    ('D', 5, poly(sq(1, 1, 2, 2)), 1.0),                   # inside A/C, touches B at a corner
    ('N5', -5, poly(sq(3, 3, 5, 5)), 4.0),                 # negative key, inside B
    ('E', 1, poly(sq(20, 0, 22, 2)), 4.0),
    ('F', 2, poly(sq(22, 0, 24, 2)), 4.0),                 # shares an edge with E
    ('G', 4, poly([(20, 0), (21, 1), (22, 2), (20, 0)]), 0.0),  # collapsed (lineal)
    ('H', 8, multi([sq(30, 0, 32, 2)], [sq(34, 0, 36, 2)]), 8.0),
    ('I', 9, poly(sq(31, 1, 35, 3)), 8.0),                 # overlaps both H parts
    ('K1', 6, poly(sq(40, 0, 42, 2)), 4.0),                # duplicate key 6
    ('K2', 6, poly(sq(41, 0, 43, 2)), 4.0),
    ('L', 13, poly(sq(41.5, 0, 44, 2)), 5.0),
    ('KN', None, poly(sq(40, 0, 44, 2)), 8.0),             # NULL key never pairs
    ('NG', 11, None, None),                                # NULL geometry
    ('EM', 12, EMPTY_POLY, 0.0),                           # EMPTY never intersects
    ('H1', 16, poly(sq(60, 0, 70, 10), sq(62, 2, 68, 8)), 64.0),  # with a hole
    ('H2', 17, poly(sq(63, 3, 67, 7)), 16.0),              # inside the hole
    ('H3', 18, poly(sq(61, 1, 64, 4)), 9.0),
    ('H4', 19, poly(sq(62, 2, 63, 3)), 1.0),               # touches the hole ring
]
PP_BLDG_OVERLAP = {
    ('A', 'B'): 4.0, ('A', 'C'): 16.0, ('A', 'D'): 1.0, ('A', 'N5'): 1.0,
    ('B', 'C'): 4.0, ('B', 'D'): 0.0, ('B', 'N5'): 4.0, ('C', 'D'): 1.0, ('C', 'N5'): 1.0,
    ('E', 'F'): 0.0, ('E', 'G'): 0.0, ('F', 'G'): 0.0, ('H', 'I'): 2.0,
    ('K1', 'L'): 1.0, ('K2', 'L'): 3.0, ('K1', 'K2'): 2.0, ('KN', 'K1'): 4.0,
    ('KN', 'K2'): 4.0, ('KN', 'L'): 5.0,
    ('H1', 'H3'): 5.0, ('H1', 'H4'): 0.0, ('H2', 'H3'): 1.0, ('H2', 'H4'): 0.0,
    ('H3', 'H4'): 1.0,
}
# pp_bldg_mixed: LineStrings beside Polygons and a MultiPolygon. A line has
# area 0, and so has its intersection with anything. PP_BLDG_MIXED_OVERLAP
# lists every intersecting pair.
PP_BLDG_MIXED = [
    ('P1', 1, poly(sq(0, 0, 4, 4)), 16.0),
    ('P2', 2, poly(sq(2, 2, 6, 6)), 16.0),
    ('L1', 3, line((-1, 1), (5, 1)), 0.0),                 # crosses P1
    ('L2', 4, line((0, -2), (0, 10)), 0.0),                # along P1's edge; meets L1
    ('L3', 5, line((6, 6), (8, 8)), 0.0),                  # touches P2's corner
    ('L4', 6, line((1, 1), (3, 3)), 0.0),                  # P1 into P2; ends on L1
    ('M1', 7, multi([sq(10, 0, 12, 2)], [sq(5, 5, 7, 7)]), 8.0),
    ('L5', 8, line((20, 20), (21, 21)), 0.0),
    ('L6', 15, line((20, 20), (21, 21)), 0.0),             # identical to L5: union 0
    ('LH', 9, line((63, 5), (66, 5)), 0.0),                # inside H's hole
    ('H', 10, poly(sq(60, 0, 70, 10), sq(62, 2, 68, 8)), 64.0),
    ('LR', 11, line((61, 5), (64, 5)), 0.0),               # crosses H's hole ring; overlaps LH
    ('LN', 12, None, None),
    ('LE', 13, line(), 0.0),                               # EMPTY never intersects
    ('LK', None, line((0, 0), (4, 4)), 0.0),               # NULL key never pairs
]
PP_BLDG_MIXED_OVERLAP = {
    ('P1', 'P2'): 4.0, ('P1', 'L1'): 0.0, ('P1', 'L2'): 0.0, ('P1', 'L4'): 0.0,
    ('P2', 'L3'): 0.0, ('P2', 'L4'): 0.0, ('P2', 'M1'): 1.0, ('L1', 'L2'): 0.0,
    ('L1', 'L4'): 0.0, ('L3', 'M1'): 0.0, ('L5', 'L6'): 0.0, ('H', 'LR'): 0.0,
    ('LH', 'LR'): 0.0,
}
# pp_bldg_points: a Point column. Points intersect when their coordinates are
# equal (-0 equals 0), and every area is 0.
PP_BLDG_POINTS = [
    ('A', 1, pt(0, 0), 0.0),
    ('B', 2, pt(0, 0), 0.0),
    ('C', 3, pt(-0.0, 0.0), 0.0),
    ('D', 4, pt(1, 2), 0.0),
    ('E', 5, pt(1, 2), 0.0),
    ('F', 5, pt(1, 2), 0.0),                               # equal keys never pair
    ('G', 6, pt(3, 3), 0.0),
    ('H', None, pt(0, 0), 0.0),
    ('I', 7, None, None),
    ('J', 8, EMPTY_PT, 0.0),
    ('K', 9, pt(1e300, -1e-300), 0.0),
    ('L', 10, pt(1e300, -1e-300), 0.0),
    ('M', 11, pt(1, math.nextafter(2.0, 3.0)), 0.0),       # one ulp from D
]
PP_BLDG_POINTS_OVERLAP = {
    ('A', 'B'): 0.0, ('A', 'C'): 0.0, ('B', 'C'): 0.0, ('D', 'E'): 0.0, ('D', 'F'): 0.0,
    ('E', 'F'): 0.0, ('K', 'L'): 0.0,
}
# Zero-length lines use their vertex. The captured self-join agrees, although
# the literal Z1/L predicate differs; see
# cugeo-geometry/backends/cudf/contracts/carried-geometry.md.
PP_BLDG_ZERO = [
    ('Z1', 1, line((1, 1), (1, 1)), 0.0),
    ('Z2', 2, line((1, 1), (1, 1)), 0.0),                  # Z1's copy
    ('L', 3, line((0, 0), (2, 2)), 0.0),                   # passes through Z1
    ('P', 4, poly(sq(5, 5, 9, 9)), 16.0),
    ('Z3', 5, line((7, 7), (7, 7), (7, 7)), 0.0),          # inside P
    ('Z4', 6, line((5, 6), (5, 6)), 0.0),                  # on P's edge
    ('Z5', 7, line((20, 20), (20, 20)), 0.0),              # touches nothing
]
PP_BLDG_ZERO_OVERLAP = {
    ('Z1', 'Z2'): 0.0, ('Z1', 'L'): 0.0, ('Z2', 'L'): 0.0, ('P', 'Z3'): 0.0, ('P', 'Z4'): 0.0,
}
# pp_bldg_nd: convex, non-dyadic shapes (areas compared within tolerance).
PP_BLDG_ND = [
    ('P', 14, poly([(50.1, 0.3), (53.7, 0.3), (53.7, 2.9), (50.1, 2.9), (50.1, 0.3)])),
    ('Q', 2**62, poly([(52.2, 1.1), (55.3, 1.7), (54.1, 4.4), (52.2, 1.1)])),
    ('R', -9, poly([(51.3, 2.2), (52.9, 1.4), (54.6, 2.6), (53.1, 3.9), (51.1, 3.3),
                    (51.3, 2.2)])),
]
# The bowtie has area 0 and a valid pair bag, but captured ST_Intersection raises TopologyException.
PP_BLDG_BAD = [
    (1, poly([(0, 0), (4, 4), (4, 0), (0, 4), (0, 0)])),
    (2, poly(sq(0, 0, 4, 4))),
    (3, poly(sq(10, 10, 11, 11))),
]
# pp_bldg_srid: SRID 0 beside SRID 4326 polygons; rows 2 and 3 share SRID 4326
# (they intersect: overlap 4, IoU 0.25). pp_bldg_srid_empty: the SRID side is
# EMPTY, which still raises.
PP_BLDG_SRID = [
    ('S1', 1, poly(sq(0, 0, 4, 4)), 16.0),
    ('S2', 2, poly(sq(2, 2, 6, 6), srid=4326), 16.0),
    ('S3', 3, poly(sq(3, 3, 5, 5), srid=4326), 4.0),
]
PP_BLDG_SRID_EMPTY = [(1, poly(sq(0, 0, 4, 4))), (2, empty_poly(4326))]
# pp_empty_srid: EMPTY rows of two families, with SRID 4326 (ids 1, 2) and
# SRID 0 (ids 3, 4). The EMPTY side of a join decides no distance, so only
# the radius and SRID checks are observed.
PP_EMPTY_SRID = [(1, empty_poly(4326)), (2, line(srid=4326)), (3, EMPTY_POLY), (4, line())]
# pp_knn_srid: KNN targets of SRID 4326 after a NULL row, so the first target
# a query's SRID error names is the second row.
PP_KNN_SRID = [(1, None), (2, poly(sq(2, 2, 6, 6), srid=4326)),
               (3, poly(sq(3, 3, 5, 5), srid=4326))]
# pp_far / pp_far_zone: distances 9007199254740992/4/6 from the zone, so the
# int8 -> float8 rounding of a bigint radius decides the count.
PP_FAR_ZONE = [(1, poly(sq(-1, -1, 0, 0)))]
PP_FAR = [(1, pt(9007199254740994.0, 0)), (2, pt(9007199254740992.0, 0)),
          (3, pt(9007199254740996.0, 0))]

# pp_f8: Float64 operands by group. 'ok' rows never error under any case's
# unguarded operation; 'lazy' rows error only if a CASE evaluates the branch
# it guards; 'lazy_iou' errors only if the second WHEN is evaluated; 'e_*'
# rows each raise one error.
PP_F8 = [
    (0, 'ok', 1.5, 2.25, 0.75), (1, 'ok', NAN, 1.0, 0.0), (2, 'ok', -0.0, -0.0, -0.0),
    (3, 'ok', -0.0, 0.0, 0.0), (4, 'ok', INF, 1.0, 2.0), (5, 'ok', -INF, INF, 1.0),
    (6, 'ok', None, 1.0, 1.0), (7, 'ok', 1.0, None, None), (8, 'ok', 0.1, 0.2, 0.3),
    (9, 'ok', 1e-310, 1e10, 5.0), (10, 'ok', 5.0, INF, NAN), (11, 'ok', 0.25, 0.25, 0.5),
    (12, 'ok', 0.0, 0.0, 0.0), (13, 'ok', 1.0, 1.0, NAN), (14, 'ok', 3.0, -3.0, 2.0),
    (15, 'ok', 2.5, 2.5, 5.0), (16, 'ok', NAN, NAN, 1.0),
    (20, 'lazy', 1e308, 1e308, 1.0), (21, 'lazy', 1e-300, 1e300, 1.0),
    (22, 'lazy', 1e308, 0.5, 1.0),
    (23, 'lazy_iou', 1e308, 1e308, 0.0),
    (30, 'e_add', 1.7976931348623157e308, 1.7976931348623157e308, 0.0),
    (31, 'e_sub', -1e308, 1e308, 0.0), (32, 'e_div_ovf', 1e308, 1e-10, 0.0),
    (33, 'e_div_unf', 1e-300, 1e300, 0.0), (34, 'e_lit_unf', 5e-324, 0.0, 0.0),
    (35, 'e_lit_ovf', 1e300, 0.0, 0.0),
]

POINT_TRIP_COLUMNS = [('id', 'bigint NOT NULL', 'i'), ('dist', 'numeric(15,5)', 'd'),
                      ('pickup', 'geometry', 'g'), ('dropoff', 'geometry', 'g')]
PAIR_TABLES = [
    ('pp_trip', POINT_TRIP_COLUMNS, [(i, d, a, b) for i, d, a, b in PP_TRIP]),
    ('pp_trip_big', POINT_TRIP_COLUMNS, PP_TRIP_BIG),
    ('pp_trip_nonfinite', POINT_TRIP_COLUMNS, PP_TRIP_NONFINITE),
    ('pp_trip_srid', POINT_TRIP_COLUMNS, PP_TRIP_SRID),
    ('pp_trip_srid_empty', POINT_TRIP_COLUMNS, PP_TRIP_SRID_EMPTY),
    ('pp_bldg', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')],
     [(k, g) for _, k, g, _ in PP_BLDG]),
    ('pp_bldg_nd', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')],
     [(k, g) for _, k, g in PP_BLDG_ND]),
    ('pp_bldg_bad', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')], PP_BLDG_BAD),
    ('pp_bldg_mixed', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')],
     [(k, g) for _, k, g, _ in PP_BLDG_MIXED]),
    ('pp_bldg_points', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')],
     [(k, g) for _, k, g, _ in PP_BLDG_POINTS]),
    ('pp_bldg_zero', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')],
     [(k, g) for _, k, g, _ in PP_BLDG_ZERO]),
    ('pp_bldg_srid', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')],
     [(k, g) for _, k, g, _ in PP_BLDG_SRID]),
    ('pp_bldg_srid_empty', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')],
     PP_BLDG_SRID_EMPTY),
    ('pp_empty_srid', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')], PP_EMPTY_SRID),
    ('pp_knn_srid', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')], PP_KNN_SRID),
    ('pp_far_zone', [('id', 'bigint', 'i'), ('geom', 'geometry', 'g')], PP_FAR_ZONE),
    ('pp_far', [('id', 'bigint', 'i'), ('pt', 'geometry', 'g')], PP_FAR),
    ('pp_f8', [('ord', 'bigint NOT NULL', 'i'), ('grp', 'text', 's'), ('a', 'float8', 'f'),
               ('b', 'float8', 'f'), ('c', 'float8', 'f')], PP_F8),
]

def _sql_value(value, kind):
    if value is None:
        return 'NULL'
    if kind == 'g':
        return f"ST_GeomFromEWKB(decode('{wkb(value)}', 'hex'))"
    if kind == 'f':
        if math.isnan(value):
            return "'NaN'::float8"
        if math.isinf(value):
            return "'Infinity'::float8" if value > 0 else "'-Infinity'::float8"
        return f"'{value!r}'::float8"
    if kind == 's':
        return "'" + value.replace("'", "''") + "'"
    return str(value)

def load_statements(tables):
    """DROP, CREATE and INSERT statements of (name, columns, rows) tables in
    the PAIR_TABLES form."""
    out = []
    for name, columns, rows in tables:
        out.append(f'DROP TABLE IF EXISTS {name};')
        out.append(f'CREATE TABLE {name} (' + ', '.join(f'{c} {t}' for c, t, _ in columns) + ');')
        for row in rows:
            out.append(f'INSERT INTO {name} VALUES (' + ', '.join(
                _sql_value(v, k) for v, (_, _, k) in zip(row, columns)) + ');')
    return out

class PairError(NamedTuple):
    sqlstate: str
    contains: str  # a substring the PostgreSQL message (and native diagnostic) must contain


class MetricGrading(NamedTuple):
    rows: list                 # independent complete population, before LIMIT
    errors: list               # absolute error per cell; -1: exact column
    keys: tuple                # (column, descending, nulls_first), actual SQL keys
    signed: tuple = ()         # nonzero signs and raw/scaled zeros remain exact
    minimum_magnitudes: list | None = None  # one-sided quotient bounds; None: no half-lines


class PairCase(NamedTuple):
    name: str
    ordered: bool           # False: compare as a bag
    types: str              # generate.py cell tags; 'd' = Decimal(15,5) text
    tolerance: tuple        # columns compared within 1e-12 relative; () = exact bits
    sql: str
    expect: object
    # Captured SQL result when it differs from the documented `expect`.
    postgis: object = None
    # The allowed leniency (contracts/expressions.md, "Qual order"): `postgis`
    # is the error PostgreSQL raises only because of its evaluation order,
    # and `expect` the rows cuGeo returns instead.
    lenient: bool = False
    delivery_errors: tuple[PairError, ...] = ()
    metrics: tuple[int, ...] = ()  # finite metric columns: 1e-14 max(1, abs(R)); zeros exact

    grading: MetricGrading | None = None

    def generator_tuple(self):
        return (self.name, self.ordered, self.types, self.sql)

PAIR_CASES: list[PairCase] = []

def case(name, ordered, types, sql, expect, tolerance=(), postgis=None, lenient=False,
         delivery_errors=(), metrics=(), grading=None):
    PAIR_CASES.append(
        PairCase(name, ordered, types, tuple(tolerance), sql, expect, postgis, lenient,
                 tuple(delivery_errors), tuple(metrics), grading))

def expect_rows(fn):
    try:
        return fn()
    except m.PgError as error:
        return PairError(error.sqlstate, error.message)

MAKELINE = 'ST_Length(ST_MakeLine(t.pickup, t.dropoff))'
MAKELINE_SWAP = 'ST_Length(ST_MakeLine(t.dropoff, t.pickup))'
DISTANCE = 'ST_Distance(t.pickup, t.dropoff)'
Q7 = """
    WITH trip_lengths AS (
        SELECT t.id, t.dist AS reported, {metric} / {divisor} AS line
        FROM {table} t {where})
    SELECT t.id, t.reported, t.line, {ratio} AS ratio
    FROM trip_lengths t
    ORDER BY ratio {order}, reported DESC, id ASC
    LIMIT {limit}"""
RATIO = 't.reported / NULLIF(t.line, 0)'

def trip_table(name):
    return {'pp_trip': PP_TRIP, 'pp_trip_big': PP_TRIP_BIG,
            'pp_trip_nonfinite': PP_TRIP_NONFINITE}[name]

def q7_model(table='pp_trip', metric='makeline', divisor=0.000009, ratio='detour',
             where=None, order=(True, False), limit=100):
    rows = []
    for key, dist, a, b in trip_table(table):
        dist = None if dist is None else Decimal(dist).quantize(Decimal('0.00001'))
        if where is not None and not where(dist):
            continue
        a, b = model_point(a), model_point(b)
        length = {'makeline': m.makeline_length, 'distance': m.point_distance,
                  'documented_distance': m.documented_point_distance}[metric](a, b)
        line = m.div(length, divisor)
        if ratio == 'detour':
            value = m.div(m.f8(dist), m.nullif(line, 0.0))
        else:  # efficiency: line / NULLIF(reported, 0), NULLIF in numeric
            value = m.div(line, m.f8(None if dist == 0 else dist))
        rows.append((key, dist, line, value))
    desc, nulls_first = order
    return m.order_by(rows, (3, desc, nulls_first), (1, True, None), (0, False, None),
                      limit=limit)


def q7_grading(options):
    full = options | dict(limit=None)
    rows = expect_rows(lambda: q7_model(**full))
    if isinstance(rows, PairError):
        return None
    metric = full.get('metric', 'makeline')
    raw = {k: {'makeline': m.makeline_length, 'distance': m.point_distance,
               'documented_distance': m.documented_point_distance}[metric](model_point(a), model_point(b))
           for k, _, a, b in trip_table(full.get('table', 'pp_trip'))}
    divisor = full.get('divisor', 0.000009)
    errors, minima = [], []
    for key, reported, line, ratio in rows:
        minimum = 0.0
        line_error = m.scaled_metric_error(raw[key], divisor)
        if full.get('ratio', 'detour') == 'detour':
            ratio_error = m.ratio_error(m.f8(reported), line, line_error)
            minimum = m.ratio_minimum_magnitude(m.f8(reported), line, line_error)
        else:
            denominator = m.f8(reported)
            ratio_error = 0.0 if denominator in (None, 0) or not line_error else \
                math.nextafter(line_error / abs(denominator) + 2 * math.ulp(abs(ratio) + line_error / abs(denominator)), math.inf)
        errors.append((-1.0, -1.0, line_error, ratio_error))
        minima.append((0.0, 0.0, 0.0, minimum))
    desc, nulls_first = full.get('order', (True, False))
    return MetricGrading(rows, errors, ((3, desc, nulls_first), (1, True, True), (0, False, False)),
                         (2, 3), minima if any(row[3] > 0 for row in minima) else None)


def raw_grading(rows, column, keys):
    return MetricGrading(rows, [tuple(m.metric_error(v) if c == column else -1.0
                                    for c, v in enumerate(row)) for row in rows], keys, (column,))


def q7_case(name, metric=MAKELINE, divisor='0.000009', ratio=RATIO, where='',
            order='DESC NULLS LAST', limit=100, table='pp_trip', model=None, postgis=None):
    sql = Q7.format(metric=metric, divisor=divisor, table=table, where=where, ratio=ratio,
                    order=order, limit=limit)
    options = dict(table=table, limit=limit, **(model or {}))
    reference = (expect_rows(lambda: q7_model(**(options | postgis)))
                 if postgis is not None else None)
    case(name, True, 'idff', sql, expect_rows(lambda: q7_model(**options)), postgis=reference,
         grading=q7_grading(options))

q7_case('pp_q7')
q7_case('pp_q7_limit0', limit=0)
q7_case('pp_q7_limit1', limit=1)
q7_case('pp_q7_limit7', limit=7)            # cuts the ratio tie group 4/9/17/23/80
q7_case('pp_q7_limit1000', limit=1000)
q7_case('pp_q7_makeline_swap', metric=MAKELINE_SWAP)
q7_case('pp_q7_sci_literal', divisor='9e-6')
q7_case('pp_q7_asc', order='ASC NULLS LAST', model=dict(order=(False, False)))
q7_case('pp_q7_nulls_first', order='DESC NULLS FIRST', model=dict(order=(True, True)))
# At 1e-200 separation the captured distance underflows to 0; native distance
# is 1e-200, changing the ratio's NULL state and rank.
q7_case('pp_q7_distance', metric=DISTANCE, model=dict(metric='documented_distance'),
        postgis=dict(metric='distance'))
q7_case('pp_q7_filter', where='WHERE t.dist > 0',
        model=dict(where=lambda d: d is not None and d > 0))
q7_case('pp_q7_efficiency', ratio='t.line / NULLIF(t.reported, 0)',
        model=dict(ratio='efficiency'))
# Non-SpatialBench shape: other literal divisor, k, directions and NULL placement.
q7_case('pp_q7_other_literal', divisor='2.5', order='ASC NULLS FIRST', limit=9,
        model=dict(divisor=2.5, order=(False, True)))
# Inlined (no CTE): the metric appears twice and must bind to one pair metric.
case('pp_q7_inline', True, 'idff', f"""
    SELECT t.id, t.dist AS reported, {MAKELINE} / 0.000009 AS line,
           t.dist / NULLIF({MAKELINE} / 0.000009, 0) AS ratio
    FROM pp_trip t ORDER BY ratio DESC NULLS LAST, reported DESC, t.id ASC LIMIT 100""",
     q7_model(), grading=q7_grading({}))

def metric_bag(distance):
    return [(k, m.makeline_length(model_point(a), model_point(b)),
             distance(model_point(a), model_point(b)),
             m.makeline_length(model_point(b), model_point(a))) for k, _, a, b in PP_TRIP]

case('pp_metric_bag', False, 'ifff', f"""
    SELECT t.id, {MAKELINE}, {DISTANCE}, {MAKELINE_SWAP} FROM pp_trip t""",
     metric_bag(m.documented_point_distance), postgis=metric_bag(m.point_distance),
     metrics=(1, 2, 3))
# `+` and `-` over the metric and a Decimal, ordered by the result.
SLACK_ROWS = m.order_by([(k, m.sub(m.add(m.makeline_length(model_point(a), model_point(b)), 1.5),
                                    m.f8(None if d is None else Decimal(d))))
                        for k, d, a, b in PP_TRIP], (1, True, False), (0, False, False))
SLACK_ERRORS = {k: m.slack_error(m.makeline_length(model_point(a), model_point(b)),
                               m.f8(None if d is None else Decimal(d))) for k, d, a, b in PP_TRIP}
case('pp_q7_slack', True, 'if', f"""
    SELECT t.id, {MAKELINE} + 1.5 - t.dist AS slack FROM pp_trip t
    ORDER BY slack DESC NULLS LAST, t.id LIMIT 12""", SLACK_ROWS[:12],
     grading=MetricGrading(SLACK_ROWS, [(-1.0, SLACK_ERRORS[r[0]]) for r in SLACK_ROWS],
                           ((1, True, False), (0, False, False))))

def _strictly_inside_a(p):
    return p is not None and p != m.EMPTY and 0 < p[0] < 4 and 0 < p[1] < 4

# The metric over a frame filtered by a scalar-subquery region (Within).
ZONE_LENGTHS = m.order_by([(k, m.makeline_length(model_point(a), model_point(b)))
                          for k, _, a, b in PP_TRIP if _strictly_inside_a(model_point(a))],
                         (1, True, True), (0, False, False))
case('pp_q7_zone_length', True, 'if', f"""
    SELECT t.id, {MAKELINE} AS len FROM pp_trip t
    WHERE ST_Within(t.pickup, (SELECT geom FROM pp_bldg WHERE id = 10 LIMIT 1))
    ORDER BY len DESC, t.id ASC LIMIT 5""", ZONE_LENGTHS[:5],
     grading=raw_grading(ZONE_LENGTHS, 1, ((1, True, True), (0, False, False))))
q7_case('pp_q7_big', table='pp_trip_big')
q7_case('pp_q7_big_distance', table='pp_trip_big', metric=DISTANCE,
        model=dict(metric='distance'))

q7_case('pp_q7_nonfinite', table='pp_trip_nonfinite')
q7_case('pp_q7_nonfinite_distance', table='pp_trip_nonfinite', metric=DISTANCE,
        model=dict(metric='distance'))
case('pp_metric_bag_nonfinite', False, 'ifff', f"""
    SELECT t.id, {MAKELINE}, {DISTANCE}, {MAKELINE_SWAP} FROM pp_trip_nonfinite t""",
     [(k, m.makeline_length(model_point(a), model_point(b)),
       m.point_distance(model_point(a), model_point(b)),
       m.makeline_length(model_point(b), model_point(a))) for k, _, a, b in PP_TRIP_NONFINITE],
     metrics=(1, 2, 3))

def big_lengths(divisor):
    return [(k, m.div(m.makeline_length(model_point(a), model_point(b)), divisor))
            for k, _, a, b in PP_TRIP_BIG]

case('pp_len_div_underflow', True, 'if', f"""
    SELECT t.id, {MAKELINE} / 1e300 FROM pp_trip_big t ORDER BY t.id""",
     expect_rows(lambda: big_lengths(1e300)))
case('pp_len_div_overflow', True, 'if', f"""
    SELECT t.id, {MAKELINE} / 1e-160 FROM pp_trip_big t ORDER BY t.id""",
     expect_rows(lambda: big_lengths(1e-160)))
case('pp_q7_srid', True, 'idff', Q7.format(metric=MAKELINE, divisor='0.000009',
                                            table='pp_trip_srid', where='', ratio=RATIO,
                                            order='DESC NULLS LAST', limit=100),
     PairError('XX000', 'Operation on mixed SRID geometries (Point, 0) != (Point, 4326)'))
case('pp_q7_srid_distance', True, 'idff', Q7.format(metric=DISTANCE, divisor='0.000009',
                                                     table='pp_trip_srid', where='',
                                                     ratio=RATIO, order='DESC NULLS LAST',
                                                     limit=100),
     PairError('XX000', 'Operation on mixed SRID geometries (Point, 0) != (Point, 4326)'))
MIXED_EMPTY = PairError('XX000', 'Operation on mixed SRID geometries (Point, 4326) != (Point, 0)')
case('pp_q7_srid_empty', True, 'idff', Q7.format(metric=MAKELINE, divisor='0.000009',
                                                  table='pp_trip_srid_empty', where='',
                                                  ratio=RATIO, order='DESC NULLS LAST',
                                                  limit=100), MIXED_EMPTY)
case('pp_q7_srid_empty_distance', True, 'idff', Q7.format(
    metric=DISTANCE, divisor='0.000009', table='pp_trip_srid_empty', where='', ratio=RATIO,
    order='DESC NULLS LAST', limit=100), MIXED_EMPTY)
case('pp_srid_filtered', True, 'if', f"""
    SELECT t.id, {MAKELINE} FROM pp_trip_srid t WHERE t.id <> 4 ORDER BY t.id""",
     [(1, 5.0), (2, None), (3, 5.0)], metrics=(1,))

def q9_pairs(rows, overlap_of, comparator='<'):
    """(b1, b2, area1, area2, overlap) for every qualifying ordered pair."""
    out = []
    for la, ka, ga, aa in rows:
        for lb, kb, gb, ab in rows:
            if la == lb or ka is None or kb is None:
                continue
            if not (ka < kb if comparator == '<' else ka != kb):
                continue
            overlap = overlap_of(la, lb)
            if overlap is not None:
                out.append((ka, kb, aa, ab, overlap))
    return out

def bldg_overlap(la, lb):
    return PP_BLDG_OVERLAP.get((la, lb), PP_BLDG_OVERLAP.get((lb, la)))

def iou(area1, area2, overlap):
    if m.eq(overlap, 0.0):
        return 0.0
    if m.eq(m.sub(m.add(area1, area2), overlap), 0.0):
        return 1.0
    return m.div(overlap, m.sub(m.add(area1, area2), overlap))

def with_iou(pairs):
    return [p + (iou(p[2], p[3], p[4]),) for p in pairs]

Q9 = """
    WITH b1 AS (SELECT id, geom FROM {table}),
         b2 AS (SELECT id, geom FROM {table}),
         pairs AS (
             SELECT b1.id AS building_1, b2.id AS building_2,
                    ST_Area(b1.geom) AS area1, ST_Area(b2.geom) AS area2,
                    ST_Area(ST_Intersection({inter})) AS overlap_area
             FROM b1 JOIN b2 ON {cmp} AND ST_Intersects({pred}))
    SELECT building_1, building_2, area1, area2, overlap_area,
           CASE WHEN overlap_area = 0 THEN 0.0
                WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0
                ELSE overlap_area / (area1 + area2 - overlap_area) END AS iou
    FROM pairs ORDER BY {order} LIMIT {limit}"""
Q9_ORDER = 'iou DESC, building_1 ASC, building_2 ASC'
Q9_KEYS = ((5, True, None), (0, False, None), (1, False, None))
BLDG_PAIRS = with_iou(q9_pairs(PP_BLDG, bldg_overlap))
BLDG_PAIRS_NEQ = with_iou(q9_pairs(PP_BLDG, bldg_overlap, '<>'))

def q9_case(name, limit=100, cmp='b1.id < b2.id', pred='b1.geom, b2.geom',
            inter='b1.geom, b2.geom', order=Q9_ORDER, keys=Q9_KEYS, pairs=BLDG_PAIRS,
            table='pp_bldg', tolerance=(), expect=None, postgis_pairs=None):
    sql = Q9.format(table=table, cmp=cmp, pred=pred, inter=inter, order=order, limit=limit)
    postgis = (m.order_by(postgis_pairs, *keys, limit=limit)
               if postgis_pairs is not None else None)
    case(name, True, 'iiffff', sql,
         expect if expect is not None else m.order_by(pairs, *keys, limit=limit), tolerance,
         postgis)

q9_case('pp_q9')
q9_case('pp_q9_limit10', limit=10)         # cuts the 1/16 tie between (5,7) and (5,10)
q9_case('pp_q9_limit1000', limit=1000)
q9_case('pp_q9_argswap', pred='b2.geom, b1.geom')
q9_case('pp_q9_inter_swap', inter='b2.geom, b1.geom')
q9_case('pp_q9_gt', cmp='b2.id > b1.id')
q9_case('pp_q9_neq', cmp='b1.id <> b2.id', pairs=BLDG_PAIRS_NEQ)
q9_case('pp_q9_order_overlap', order='overlap_area DESC, building_1 ASC, building_2 ASC',
        keys=((4, True, None), (0, False, None), (1, False, None)))
# Non-SpatialBench order: ascending IoU with NULLS LAST, the second key descending, k = 6.
q9_case('pp_q9_asc', order='iou ASC NULLS LAST, building_2 DESC, building_1 DESC', limit=6,
        keys=((5, False, False), (1, True, None), (0, True, None)))
case('pp_q9_single_cte', True, 'iiffff', """
    WITH b AS (SELECT id, geom FROM pp_bldg),
         pairs AS (
             SELECT b1.id AS building_1, b2.id AS building_2,
                    ST_Area(b1.geom) AS area1, ST_Area(b2.geom) AS area2,
                    ST_Area(ST_Intersection(b1.geom, b2.geom)) AS overlap_area
             FROM b b1 JOIN b b2 ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom))
    SELECT building_1, building_2, area1, area2, overlap_area,
           CASE WHEN overlap_area = 0 THEN 0.0
                WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0
                ELSE overlap_area / (area1 + area2 - overlap_area) END AS iou
    FROM pairs ORDER BY iou DESC, building_1 ASC, building_2 ASC LIMIT 100""",
     m.order_by(BLDG_PAIRS, *Q9_KEYS, limit=100))
case('pp_q9_count_pairs', True, 'i', """
    SELECT count(*) FROM pp_bldg b1 JOIN pp_bldg b2
    ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom)""", [(len(BLDG_PAIRS),)])
case('pp_q9_count_pairs_neq', True, 'i', """
    SELECT count(*) FROM pp_bldg b1 JOIN pp_bldg b2
    ON b1.id <> b2.id AND ST_Intersects(b2.geom, b1.geom)""", [(len(BLDG_PAIRS_NEQ),)])
# Area subsets: the overlap alone and the right area alone, as bags.
case('pp_q9_overlap_only', False, 'iif', """
    SELECT l.id, r.id, ST_Area(ST_Intersection(l.geom, r.geom)) FROM pp_bldg l
    JOIN pp_bldg r ON r.id > l.id AND ST_Intersects(r.geom, l.geom)""",
     [(p[0], p[1], p[4]) for p in BLDG_PAIRS])
case('pp_q9_area2_only', False, 'iif', """
    SELECT l.id, r.id, ST_Area(r.geom) FROM pp_bldg l
    JOIN pp_bldg r ON l.id < r.id AND ST_Intersects(l.geom, r.geom)""",
     [(p[0], p[1], p[3]) for p in BLDG_PAIRS])

def _overlap_sums():
    groups = {}
    for p in BLDG_PAIRS:
        total, count = groups.get(p[0], (0.0, 0))
        groups[p[0]] = (total + p[4], count + 1)
    return [(k, s, c) for k, (s, c) in groups.items()]

# A grouped aggregate over the pairs (non-SpatialBench composition).
case('pp_q9_overlap_per_building', False, 'ifi', """
    SELECT l.id, sum(ST_Area(ST_Intersection(l.geom, r.geom))), count(*) FROM pp_bldg l
    JOIN pp_bldg r ON l.id < r.id AND ST_Intersects(l.geom, r.geom) GROUP BY l.id""",
     _overlap_sums())

def mixed_overlap(la, lb):
    return PP_BLDG_MIXED_OVERLAP.get((la, lb), PP_BLDG_MIXED_OVERLAP.get((lb, la)))

MIXED_PAIRS = with_iou(q9_pairs(PP_BLDG_MIXED, mixed_overlap))
q9_case('pp_q9_mixed', table='pp_bldg_mixed', pairs=MIXED_PAIRS)
q9_case('pp_q9_mixed_neq', table='pp_bldg_mixed', cmp='b1.id <> b2.id',
        pairs=with_iou(q9_pairs(PP_BLDG_MIXED, mixed_overlap, '<>')))
# IoU as overlap / NULLIF(union, 0): a pair of lines has a NULL IoU, which
# sorts first under DESC.
case('pp_q9_mixed_nullif', True, 'iiffff', """
    WITH pairs AS (
             SELECT b1.id AS building_1, b2.id AS building_2,
                    ST_Area(b1.geom) AS area1, ST_Area(b2.geom) AS area2,
                    ST_Area(ST_Intersection(b1.geom, b2.geom)) AS overlap_area
             FROM pp_bldg_mixed b1 JOIN pp_bldg_mixed b2
             ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom))
    SELECT building_1, building_2, area1, area2, overlap_area,
           overlap_area / NULLIF(area1 + area2 - overlap_area, 0) AS iou
    FROM pairs ORDER BY iou DESC, building_1 ASC, building_2 ASC LIMIT 100""",
     m.order_by([p + (m.div(p[4], m.sub(m.add(p[2], p[3]), p[4]))
                      if not m.eq(m.sub(m.add(p[2], p[3]), p[4]), 0.0) else None,)
                 for p in q9_pairs(PP_BLDG_MIXED, mixed_overlap)], *Q9_KEYS, limit=100))

def points_overlap(la, lb):
    return PP_BLDG_POINTS_OVERLAP.get((la, lb), PP_BLDG_POINTS_OVERLAP.get((lb, la)))

q9_case('pp_q9_points', table='pp_bldg_points',
        pairs=with_iou(q9_pairs(PP_BLDG_POINTS, points_overlap)))
q9_case('pp_q9_points_neq', table='pp_bldg_points', cmp='b1.id <> b2.id',
        pairs=with_iou(q9_pairs(PP_BLDG_POINTS, points_overlap, '<>')))

def zero_overlap(table):
    return lambda la, lb: table.get((la, lb), table.get((lb, la)))

q9_case('pp_q9_zero_length', table='pp_bldg_zero',
        pairs=with_iou(q9_pairs(PP_BLDG_ZERO, zero_overlap(PP_BLDG_ZERO_OVERLAP))))

ND_LABELS = {label: (key, geom) for label, key, geom in PP_BLDG_ND}

def nd_rows():
    return [(label, key, geom, m.shoelace(geom[1][0][0])) for label, key, geom in PP_BLDG_ND]

def nd_overlap(la, lb):
    clipped = m.clip_convex(ND_LABELS[la][1][1][0][0], ND_LABELS[lb][1][1][0][0])
    return m.shoelace(clipped) if clipped else None

q9_case('pp_q9_non_dyadic', table='pp_bldg_nd', tolerance=(2, 3, 4, 5),
        pairs=with_iou(q9_pairs(nd_rows(), nd_overlap)))
q9_case('pp_q9_topology_error', table='pp_bldg_bad',
        expect=PairError('XX000', 'TopologyException'))
case('pp_q9_topology_areas', True, 'iiff', """
    SELECT b1.id, b2.id, ST_Area(b1.geom), ST_Area(b2.geom) FROM pp_bldg_bad b1
    JOIN pp_bldg_bad b2 ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom)
    ORDER BY b1.id, b2.id""", [(1, 2, 0.0, 16.0)])
case('pp_q9_topology_count', True, 'i', """
    SELECT count(*) FROM pp_bldg_bad b1 JOIN pp_bldg_bad b2
    ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom)""", [(1,)])
# Mixed SRIDs in the region pair: the error names whichever pair the join
# meets first, so only the common fragment is pinned.
MIXED = PairError('XX000', 'Operation on mixed SRID geometries')
q9_case('pp_q9_srid', table='pp_bldg_srid', expect=MIXED)
q9_case('pp_q9_srid_empty', table='pp_bldg_srid_empty', expect=MIXED)
case('pp_q9_srid_count', True, 'i', """
    SELECT count(*) FROM pp_bldg_srid b1 JOIN pp_bldg_srid b2
    ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom)""", MIXED)
# Filtering to one SRID before the join measures normally.
q9_case('pp_q9_srid_same', table='pp_bldg_srid WHERE id > 1',
        pairs=with_iou(q9_pairs(PP_BLDG_SRID[1:], lambda la, lb: 4.0)))

def dwithin_counts(radius, trips=PP_TRIP, buildings=PP_BLDG):
    """ST_DWithin is strict: a NULL side never calls it. A negative radius
    raises only when some pair with two non-NULL sides (EMPTY included) is
    evaluated, so it is data-dependent."""
    counts = {}
    for _, key, geom, _ in buildings:
        for _, _, pickup, _ in trips:
            if radius is None or geom is None or pickup is None:
                continue
            if radius < 0:
                raise m.PgError('XX000', 'Tolerance cannot be less than zero')
            d = m.point_polygons_distance(model_point(pickup), model_polygons(geom))
            if d is not None and d <= radius:
                counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))

DW = """
    SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, {radius}) GROUP BY b.id"""
case('pp_dwithin_one', False, 'ii', DW.format(radius='1::float8'), dwithin_counts(1.0))
case('pp_dwithin_zero', False, 'ii', DW.format(radius='0::float8'), dwithin_counts(0.0))
case('pp_dwithin_fraction', False, 'ii', DW.format(radius='0.75'), dwithin_counts(0.75))
case('pp_dwithin_negative', False, 'ii', DW.format(radius='(-1)::float8'),
     expect_rows(lambda: dwithin_counts(-1.0)))
# The negative-radius error depends on the data: no pickups, or only NULL
# pickups, give 0 rows without an error; only-EMPTY pickups raise. Pickups are
# selected by key so no spatial filter decides it.
DW_NEG = """
    SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, (-1)::float8) WHERE t.id IN ({keys}) GROUP BY b.id"""
for _suffix, _keys in (('empty', (-1,)), ('nullonly', (31, 3)), ('emptyonly', (27, 1))):
    case(f'pp_dwithin_negative_{_suffix}', False, 'ii',
         DW_NEG.format(keys=', '.join(map(str, _keys))),
         expect_rows(lambda: dwithin_counts(-1.0, [r for r in PP_TRIP if r[0] in _keys])))
# One EMPTY operand side of each family against non-EMPTY rows: an EMPTY
# operand is within no distance, and a negative radius still raises on its
# non-NULL pairs. The EMPTY side is selected by key before the join.
EMPTY_PICKUP_KEYS = (27, 1)
EMPTY_LINE = [r for r in PP_BLDG_MIXED if r[1] == 13]

def empty_line_counts(radius):
    """pp_bldg_mixed id 13 (EMPTY LineString) against pp_bldg."""
    for _, _, geom, _ in PP_BLDG:
        for _, _, line_geom, _ in EMPTY_LINE:
            if geom is not None and line_geom is not None and radius < 0:
                raise m.PgError('XX000', 'Tolerance cannot be less than zero')
    return []

case('pp_dwithin_zero_emptyonly', False, 'ii', f"""
    SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, 0::float8)
    WHERE t.id IN ({', '.join(map(str, EMPTY_PICKUP_KEYS))}) GROUP BY b.id""",
     dwithin_counts(0.0, [r for r in PP_TRIP if r[0] in EMPTY_PICKUP_KEYS]))
for _prefix, _radius in (('negative', -1.0), ('zero', 0.0)):
    _literal = f'({_radius:g})::float8'
    case(f'pp_dwithin_{_prefix}_empty_polygon', False, 'ii', f"""
    SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, {_literal}) WHERE b.id = 12 GROUP BY b.id""",
         expect_rows(lambda: dwithin_counts(_radius, PP_TRIP,
                                            [r for r in PP_BLDG if r[1] == 12])))
    case(f'pp_dwithin_{_prefix}_empty_line', False, 'ii', f"""
    SELECT b.id, count(*) FROM pp_bldg b JOIN pp_bldg_mixed l
    ON ST_DWithin(l.geom, b.geom, {_literal}) WHERE l.id = 13 GROUP BY b.id""",
         expect_rows(lambda: empty_line_counts(_radius)))
    # One constant non-NULL Point (a projection kept by LIMIT 1) against the
    # EMPTY Polygon.
    case(f'pp_dwithin_{_prefix}_constant_point', False, 'ii', f"""
    SELECT b.id, count(*) FROM pp_bldg b
    JOIN (SELECT 'POINT (0 0)'::geometry AS p FROM pp_trip LIMIT 1) t
    ON ST_DWithin(t.p, b.geom, {_literal}) WHERE b.id = 12 GROUP BY b.id""",
         expect_rows(lambda: dwithin_counts(_radius, [(0, None, pt(0, 0), None)],
                                            [r for r in PP_BLDG if r[1] == 12])))
# Only the NULL row of pp_bldg (id 11): no pair is evaluated, so a negative
# radius raises nothing.
case('pp_dwithin_negative_null_polygon', False, 'ii', """
    SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, (-1)::float8) WHERE b.id = 11 GROUP BY b.id""",
     expect_rows(lambda: dwithin_counts(-1.0, PP_TRIP, [r for r in PP_BLDG if r[1] == 11])))
# Mixed SRIDs in the DWithin join (also with an EMPTY SRID side); one SRID
# filtered before the join measures normally.
case('pp_dwithin_srid', False, 'ii', """
    SELECT b.id, count(*) FROM pp_bldg_srid b JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, 1::float8) GROUP BY b.id""", MIXED)
case('pp_dwithin_srid_empty', False, 'ii', """
    SELECT b.id, count(*) FROM pp_bldg_srid_empty b JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, 1::float8) GROUP BY b.id""", MIXED)
case('pp_dwithin_srid_same', False, 'ii', """
    SELECT b.id, count(*) FROM pp_bldg_srid b JOIN pp_trip_srid t
    ON ST_DWithin(t.pickup, b.geom, 2::float8) WHERE b.id > 1 AND t.id = 3 GROUP BY b.id""",
     dwithin_counts(2.0, [r for r in PP_TRIP_SRID if r[0] == 3], PP_BLDG_SRID[1:]))
# The SRID check covers EMPTY operands of every family: an EMPTY SRID-4326
# row of pp_empty_srid against SRID-0 rows raises at a non-negative radius,
# the radius check comes first at -1, and a NULL radius or a side of only
# NULL rows evaluates nothing. The SRID-0 EMPTY rows (ids 3, 4) measure
# normally.
def _is_empty(geom):
    return (geom[0] == 'POINT_EMPTY' or (geom[0] in ('POLYGON', 'LINESTRING') and not geom[1]))

def _srid_of(geom):
    return geom[-1] or 0

FAMILY_NAMES = {'POINT': 'Point', 'POINT_EMPTY': 'Point', 'LINESTRING': 'LineString',
                'POLYGON': 'Polygon', 'MULTIPOLYGON': 'MultiPolygon'}

def mixed_srid(first, second, function=None):
    prefix = '' if function is None else f'{function}: '
    return PairError('XX000', f'{prefix}Operation on mixed SRID geometries '
                     f'({FAMILY_NAMES[first[0]]}, {_srid_of(first)}) != '
                     f'({FAMILY_NAMES[second[0]]}, {_srid_of(second)})')

def dwithin_value_errors(radius, firsts, seconds, keeps=lambda a, b: True, leading=None,
                         join='inner'):
    """ST_DWithin(first, second, radius) over (key, geometry) rows, evaluated
    only on the pairs `keeps(first key, second key)` keeps (a NULL key keeps
    none): the residual comparison PostgreSQL orders before it. `leading`,
    when given, is a further residual PostgreSQL evaluates first on every
    pair, (key, geometry) rows in: True, False or None (NULL).
    Strict: a NULL radius or operand evaluates nothing. A negative radius
    raises before differing SRIDs. Every evaluated pair here has an EMPTY
    operand or an error radius, which matches nothing, so the rows are those
    of no match: none for an inner or SEMI join, and (first key, count) per
    first key for a LEFT or ANTI join. Each case's rows make the answer
    independent of the order PostgreSQL visits the pairs in."""
    for first_key, first in firsts:
        for second_key, second in seconds:
            if leading is not None and leading((first_key, first), (second_key, second)) is not True:
                continue
            if first_key is None or second_key is None or not keeps(first_key, second_key):
                continue
            if radius is None or first is None or second is None:
                continue
            if radius < 0:
                raise m.PgError('XX000', 'Tolerance cannot be less than zero')
            if _srid_of(first) != _srid_of(second):
                error = mixed_srid(first, second)
                raise m.PgError(error.sqlstate, error.contains)
            assert _is_empty(first) or _is_empty(second), (first_key, second_key)
    if join in ('inner', 'semi'):
        return []
    counts = {}
    for key, _ in firsts:
        counts[key] = counts.get(key, 0) + 1
    return list(counts.items())

def _keyed(rows, keys=None):
    return [(k, g) for k, g in rows if keys is None or k in keys]

TRIP_PICKUPS = [(k, a) for k, _, a, _ in PP_TRIP]
BLDG_GEOMS = [(k, g) for _, k, g, _ in PP_BLDG]
BLDG_POINT_GEOMS = [(k, g) for _, k, g, _ in PP_BLDG_POINTS]
SRID_OTHERS = {  # name: (SQL table, geometry column, rows, empty_srid ids mixed / same)
    'polygon_points': ('pp_trip', 'pickup', TRIP_PICKUPS, 1, 3),
    'line_polygons': ('pp_bldg', 'geom', BLDG_GEOMS, 2, 4),
    'polygon_polygons': ('pp_bldg', 'geom', BLDG_GEOMS, 1, 3),
}
SRID_EMPTY_SQL = """
    SELECT e.id, count(*) FROM pp_empty_srid e JOIN {table} o
    ON ST_DWithin(e.geom, o.{column}, {radius}) WHERE e.id = {key}{other} GROUP BY e.id"""
for _pair, (_table, _column, _rows, _mixed, _same) in SRID_OTHERS.items():
    for _prefix, _key, _radius in (('srid', _mixed, 1.0), ('same_srid', _same, 1.0),
                                   ('null_srid', _mixed, None), ('negative_srid', _mixed, -1.0)):
        _literal = 'NULL::float8' if _radius is None else f'({_radius:g})::float8'
        case(f'pp_dwithin_{_prefix}_empty_{_pair}', False, 'ii',
             SRID_EMPTY_SQL.format(table=_table, column=_column, radius=_literal, key=_key,
                                   other=''),
             expect_rows(lambda: dwithin_value_errors(
                 _radius, _keyed(PP_EMPTY_SRID, (_key,)), _rows)))
    # The other side's NULL geometry rows only: pp_trip 31 and 3, pp_bldg 11.
    _nulls = (31, 3) if _table == 'pp_trip' else (11,)
    case(f'pp_dwithin_srid_nullonly_{_pair}', False, 'ii',
         SRID_EMPTY_SQL.format(table=_table, column=_column, radius='1::float8', key=_mixed,
                               other=f" AND o.id IN ({', '.join(map(str, _nulls))})"),
         expect_rows(lambda: dwithin_value_errors(
             1.0, _keyed(PP_EMPTY_SRID, (_mixed,)), _keyed(_rows, _nulls))))
# A constant operand's SRID is checked too: `POINT (0 0)` (SRID 0), kept
# alone by LIMIT 1, against pp_empty_srid's SRID-4326 EMPTY Polygon or
# LineString raises at radius 1; against its SRID-0 EMPTY Polygon, or
# pp_bldg's NULL row, nothing does, and neither does a NULL constant. Nor
# does it against pp_bldg_points' EMPTY Point 8 or NULL Point 7.
CONSTANT_SQL = """
    SELECT e.id, count(*) FROM {table} e
    JOIN (SELECT {value}::geometry AS p FROM pp_trip LIMIT 1) c
    ON ST_DWithin(c.p, e.geom, 1::float8) WHERE e.id = {key} GROUP BY e.id"""
for _name, _value, _table, _rows, _key in (
        ('srid_constant_empty_polygon', pt(0, 0), 'pp_empty_srid', PP_EMPTY_SRID, 1),
        ('srid_constant_empty_line', pt(0, 0), 'pp_empty_srid', PP_EMPTY_SRID, 2),
        ('same_srid_constant_empty', pt(0, 0), 'pp_empty_srid', PP_EMPTY_SRID, 3),
        ('null_constant_empty', None, 'pp_empty_srid', PP_EMPTY_SRID, 1),
        ('srid_constant_nullonly', pt(0, 0), 'pp_bldg', BLDG_GEOMS, 11),
        ('constant_empty_point', pt(0, 0), 'pp_bldg_points', BLDG_POINT_GEOMS, 8),
        ('constant_null_point', pt(0, 0), 'pp_bldg_points', BLDG_POINT_GEOMS, 7)):
    case(f'pp_dwithin_{_name}', False, 'ii',
         CONSTANT_SQL.format(table=_table, key=_key,
                             value="'POINT (0 0)'" if _value is not None else 'NULL'),
         expect_rows(lambda: dwithin_value_errors(1.0, [(0, _value)], _keyed(_rows, (_key,)))))
# Behind an id comparison with the constant's id 5 (cost 1, no error), ordered
# before ST_DWithin, the constant's SRID error is raised only on a pair the
# comparison keeps.
CONSTANT_RESIDUAL_SQL = """
    SELECT e.id, count(*) FROM pp_empty_srid e
    JOIN (SELECT 'POINT (0 0)'::geometry AS p, 5::bigint AS cid FROM pp_trip LIMIT 1) c
    ON ST_DWithin(c.p, e.geom, 1::float8) AND {residual} WHERE e.id = 1 GROUP BY e.id"""
for _form, _residual, _keeps in (('rejects', 'c.cid < e.id', lambda c, e: c < e),
                                 ('keeps', 'e.id < c.cid', lambda c, e: e < c)):
    case(f'pp_dwithin_srid_constant_{_form}', False, 'ii',
         CONSTANT_RESIDUAL_SQL.format(residual=_residual),
         expect_rows(lambda: dwithin_value_errors(1.0, [(5, pt(0, 0))],
                                                  _keyed(PP_EMPTY_SRID, (1,)), keeps=_keeps)))
# The same constant against pp_bldg's non-EMPTY Polygon 10: a negative radius
# raises on the evaluated pair, an id comparison ordered before ST_DWithin
# that rejects the pair leaves nothing to evaluate, and so does a NULL
# radius. Against Polygon 3 and the EMPTY Polygon 12, a comparison that keeps
# only the pair with 12 leaves no pair of non-EMPTY rows.
CONSTANT_NONEMPTY_SQL = """
    SELECT b.id, count(*) FROM pp_bldg b
    JOIN (SELECT 'POINT (0 0)'::geometry AS p, 5::bigint AS cid FROM pp_trip LIMIT 1) c
    ON ST_DWithin(c.p, b.geom, {radius}){residual} WHERE b.id {keys} GROUP BY b.id"""
for _name, _radius, _literal, _residual, _keeps, _keys in (
        ('negative_constant_nonempty', -1.0, '(-1)::float8', '', None, (10,)),
        ('constant_nonempty_rejects', 1.0, '1::float8', ' AND b.id < c.cid',
         lambda c, b: b < c, (10,)),
        ('null_radius_constant_nonempty', None, 'NULL::float8', '', None, (10,)),
        ('constant_residual_keeps_empty', 1.0, '1::float8', ' AND c.cid < b.id',
         lambda c, b: c < b, (3, 12))):
    case(f'pp_dwithin_{_name}', False, 'ii',
         CONSTANT_NONEMPTY_SQL.format(radius=_literal, residual=_residual,
                                      keys=f'= {_keys[0]}' if len(_keys) == 1
                                      else f"IN ({', '.join(map(str, _keys))})"),
         expect_rows(lambda: dwithin_value_errors(_radius, [(5, pt(0, 0))],
                                                  _keyed(BLDG_GEOMS, _keys),
                                                  keeps=_keeps or (lambda c, b: True))))
# Topology predicates check SRIDs before EMPTY too: an EMPTY SRID-4326 row of
# pp_empty_srid against SRID-0 rows raises the predicate's mixed-SRID error
# under ST_Intersects and ST_Contains, its SRID-0 twin matches nothing, and a
# side of only NULL rows evaluates nothing; ST_Within, ST_CoveredBy and
# ST_Touches raise it with their own message prefixes. ST_Covers alone
# answers FALSE for an EMPTY operand before its SRID check.
TOPOLOGY_FUNCTIONS = {'intersects': 'ST_Intersects', 'contains': 'contains', 'within': 'within',
                      'covers': 'covers', 'coveredby': 'coveredby', 'touches': 'touches'}
TOPOLOGY_PAIRS = {'intersects': ('polygon_points', 'line_polygons', 'polygon_polygons'),
                  'contains': ('polygon_points', 'polygon_polygons'),
                  'within': ('polygon_points',), 'covers': ('polygon_points',),
                  'coveredby': ('polygon_points',), 'touches': ('polygon_points',)}
# The predicates whose message prefix one case of each form covers.
TOPOLOGY_FORMS = ('intersects', 'contains')
SRID_TOPOLOGY_SQL = """
    SELECT e.id, count(*) FROM pp_empty_srid e JOIN {table} o
    ON {function}(e.geom, o.{column}) WHERE e.id = {key}{other} GROUP BY e.id"""

def topology_value_errors(predicate, firsts, seconds):
    """`predicate`(first, second) over (key, geometry) rows, every pair of
    which has an EMPTY operand: a pair of two non-NULL operands with differing
    SRIDs raises, except under ST_Covers; any other pair matches nothing."""
    for _, first in firsts:
        for _, second in seconds:
            if first is None or second is None:
                continue
            if predicate != 'covers' and _srid_of(first) != _srid_of(second):
                error = mixed_srid(first, second, TOPOLOGY_FUNCTIONS[predicate])
                raise m.PgError(error.sqlstate, error.contains)
            assert _is_empty(first) or _is_empty(second)
    return []

for _predicate, _pairs in TOPOLOGY_PAIRS.items():
    for _pair in _pairs:
        _table, _column, _rows, _mixed, _same = SRID_OTHERS[_pair]
        _nulls = (31, 3) if _table == 'pp_trip' else (11,)
        _forms = (('srid_empty', _mixed, ''), ('same_srid_empty', _same, ''),
                  ('srid_nullonly', _mixed, f" AND o.id IN ({', '.join(map(str, _nulls))})"))
        for _form, _key, _other in _forms if _predicate in TOPOLOGY_FORMS else _forms[:1]:
            case(f'pp_{_predicate}_{_form}_{_pair}', False, 'ii',
                 SRID_TOPOLOGY_SQL.format(table=_table, column=_column, key=_key, other=_other,
                                          function=f'ST_{_predicate.capitalize()}'),
                 expect_rows(lambda: topology_value_errors(
                     _predicate, _keyed(PP_EMPTY_SRID, (_key,)),
                     _keyed(_rows, _nulls if _other else None))))
# A constant carried from a source of several families names its own row's
# family: pp_bldg_mixed's Polygon 1 and LineString 3 at SRID 4326, the Polygon
# kept by LIMIT 1 and carried through a cross join, against pp_empty_srid's
# SRID-0 EMPTY Polygon.
CARRIED_SQL = """
    SELECT e.id, count(*) FROM pp_empty_srid e JOIN (SELECT m.p FROM pp_trip CROSS JOIN
    (SELECT ST_SetSRID(geom, 4326) AS p FROM pp_bldg_mixed WHERE id IN (1, 3) ORDER BY id
    LIMIT 1) m LIMIT 1) c ON {call} WHERE e.id = 3 GROUP BY e.id"""
CARRIED_POLYGON = [(k, g[:-1] + (4326,)) for _, k, g, _ in PP_BLDG_MIXED if k == 1]
case('pp_dwithin_carried_constant_empty', False, 'ii',
     CARRIED_SQL.format(call='ST_DWithin(c.p, e.geom, 1::float8)'),
     expect_rows(lambda: dwithin_value_errors(1.0, CARRIED_POLYGON,
                                              _keyed(PP_EMPTY_SRID, (3,)))))
case('pp_intersects_carried_constant_empty', False, 'ii',
     CARRIED_SQL.format(call='ST_Intersects(c.p, e.geom)'),
     expect_rows(lambda: topology_value_errors('intersects', CARRIED_POLYGON,
                                               _keyed(PP_EMPTY_SRID, (3,)))))
# A carried EMPTY constant, pp_empty_srid's SRID-0 EMPTY Polygon 3, is within
# no distance of pp_bldg's Polygon 10 or pp_bldg_points' Points 1 and 4.
CARRIED_EMPTY_SQL = """
    SELECT o.id, count(*) FROM {table} o JOIN (SELECT m.geom AS p FROM pp_trip CROSS JOIN
    (SELECT geom FROM pp_empty_srid WHERE id = 3 LIMIT 1) m LIMIT 1) c
    ON ST_DWithin(c.p, o.geom, 1::float8) WHERE o.id IN ({keys}) GROUP BY o.id"""
for _name, _table, _rows, _keys in (('polygon', 'pp_bldg', BLDG_GEOMS, (10,)),
                                    ('points', 'pp_bldg_points', BLDG_POINT_GEOMS, (1, 4))):
    case(f'pp_dwithin_carried_empty_constant_{_name}', False, 'ii',
         CARRIED_EMPTY_SQL.format(table=_table, keys=', '.join(map(str, _keys))),
         expect_rows(lambda: dwithin_value_errors(1.0, _keyed(PP_EMPTY_SRID, (3,)),
                                                  _keyed(_rows, _keys))))
# A topology predicate's SRID error follows qual order too: pp_bldg's Polygon
# 10 at SRID 4326 against the SRID-0 pickups of pp_trip rows 20 and up, with
# an id comparison (cost 1, no error) ordered before the predicate. One that
# no pair satisfies leaves nothing to evaluate the predicate on; its converse
# keeps every pair, and the first pair of two present operands raises
# (ST_Covers counts only non-EMPTY operands as present).
TOPOLOGY_ORDER = {'intersects': True, 'contains': True, 'within': False, 'covers': True,
                  'coveredby': False, 'touches': True}  # polygon first
TOPOLOGY_ORDER_SQL = """
    SELECT b.id, count(*) FROM (SELECT id, ST_SetSRID(geom, 4326) AS geom FROM pp_bldg
    WHERE id = 10) b JOIN pp_trip t ON {function}({operands}) AND {residual}
    WHERE {trips} GROUP BY b.id"""
SRID_POLYGON_10 = [(k, g[:-1] + (4326,)) for k, g in BLDG_GEOMS if k == 10]

def ordered_topology_errors(predicate, keeps, trips=lambda t: t >= 20):
    """`predicate` over SRID_POLYGON_10 and the pickups of the rows `trips`
    admits, evaluated only on the pairs `keeps(building id, trip id)` keeps."""
    polygon_first = TOPOLOGY_ORDER[predicate]
    for b_id, polygon in SRID_POLYGON_10:
        for t_id, pickup in TRIP_PICKUPS:
            if not trips(t_id) or pickup is None or not keeps(b_id, t_id):
                continue
            if predicate == 'covers' and _is_empty(pickup):
                continue
            first, second = (polygon, pickup) if polygon_first else (pickup, polygon)
            error = mixed_srid(first, second, TOPOLOGY_FUNCTIONS[predicate])
            raise m.PgError(error.sqlstate, error.contains)
    return []

for _predicate, _polygon_first in TOPOLOGY_ORDER.items():
    for _form, _residual, _keeps in (('rejects', 't.id < b.id', lambda b, t: t < b),
                                     ('keeps', 'b.id < t.id', lambda b, t: b < t)):
        case(f'pp_{_predicate}_srid_ordered_{_form}', False, 'ii',
             TOPOLOGY_ORDER_SQL.format(
                 function=f'ST_{_predicate.capitalize()}', residual=_residual, trips='t.id >= 20',
                 operands='b.geom, t.pickup' if _polygon_first else 't.pickup, b.geom'),
             expect_rows(lambda: ordered_topology_errors(_predicate, _keeps)))
# Under ST_Covers a kept pair with an EMPTY pickup is not present: the
# comparison keeps only trip 1's EMPTY Point of trips 1 and 23, or trip 27's
# EMPTY Point and trip 31's NULL of trips 1, 27 and 31, and nothing raises.
for _form, _residual, _keeps, _trips in (
        ('keeps_empty', 't.id < b.id', lambda b, t: t < b, (1, 23)),
        ('keeps_empty_null', 'b.id < t.id', lambda b, t: b < t, (1, 27, 31))):
    case(f'pp_covers_srid_ordered_{_form}', False, 'ii',
         TOPOLOGY_ORDER_SQL.format(function='ST_Covers', residual=_residual,
                                   operands='b.geom, t.pickup',
                                   trips=f"t.id IN ({', '.join(map(str, _trips))})"),
         expect_rows(lambda: ordered_topology_errors('covers', _keeps,
                                                     lambda t: t in _trips)))
# A carried EMPTY constant is not present under ST_Covers either:
# pp_empty_srid's SRID-4326 EMPTY Polygon 1, kept by LIMIT 1 and carried
# through a cross join, against pp_bldg's SRID-0 Polygon 10, behind an id
# comparison that keeps the pair.
case('pp_covers_carried_constant_empty', False, 'ii', """
    SELECT b.id, count(*) FROM pp_bldg b JOIN (SELECT m.id AS cid, m.geom AS p FROM pp_trip
    CROSS JOIN (SELECT id, geom FROM pp_empty_srid WHERE id = 1 LIMIT 1) m LIMIT 1) c
    ON ST_Covers(c.p, b.geom) AND c.cid < b.id WHERE b.id = 10 GROUP BY b.id""",
     expect_rows(lambda: topology_value_errors('covers', _keyed(PP_EMPTY_SRID, (1,)),
                                               _keyed(BLDG_GEOMS, (10,)))))
# The value errors follow qual order: the residual id comparison (cost 1, no
# error) is ordered before ST_DWithin wherever it is written, so ST_DWithin
# raises only when a pair of non-NULL operands survives it. Each strategy's
# rows are chosen so that one comparison rejects every pair and its converse
# keeps some: pp_trip ids >= 20 exceed every pp_bldg and pp_bldg_points id,
# and pp_bldg ids >= 16 exceed every pp_bldg_mixed id. The pp_trip row 27 is
# an EMPTY Point alone (the EMPTY-only run).
RESIDUAL_SQL = """
    SELECT {group}.id, count(*) FROM {first_table} {first} JOIN {second_table} {second}
    ON ST_DWithin({first}.{first_column}, {second}.{second_column}, {radius})
    AND {residual} WHERE {where} GROUP BY {group}.id"""
TRIP_FROM_20 = tuple(k for k, _ in TRIP_PICKUPS if k >= 20)
RESIDUAL_STRATEGIES = {
    # name: (first: table, alias, column, rows), (second: ...), group alias,
    #       WHERE, radius, the rejecting residual's operand aliases
    'points': (('pp_bldg_points', 'p', 'geom', [(k, g) for _, k, g, _ in PP_BLDG_POINTS]),
               ('pp_trip', 't', 'pickup', _keyed(TRIP_PICKUPS, TRIP_FROM_20)),
               'p', 't.id >= 20', -1.0, ('t', 'p')),
    'point_region': (('pp_trip', 't', 'pickup', _keyed(TRIP_PICKUPS, TRIP_FROM_20)),
                     ('pp_bldg', 'b', 'geom', BLDG_GEOMS),
                     'b', 't.id >= 20', -1.0, ('t', 'b')),
    'region_pair': (('pp_bldg_mixed', 'l', 'geom', [(k, g) for _, k, g, _ in PP_BLDG_MIXED]),
                    ('pp_bldg', 'b', 'geom', _keyed(BLDG_GEOMS, (16, 17, 18, 19))),
                    'b', 'b.id >= 16', -1.0, ('b', 'l')),
    'emptyonly': (('pp_trip', 't', 'pickup', _keyed(TRIP_PICKUPS, (27,))),
                  ('pp_bldg', 'b', 'geom', BLDG_GEOMS),
                  'b', 't.id = 27', -1.0, ('t', 'b')),
    'srid': (('pp_empty_srid', 'e', 'geom', _keyed(PP_EMPTY_SRID, (1,))),
             ('pp_trip', 't', 'pickup', _keyed(TRIP_PICKUPS, TRIP_FROM_20)),
             'e', 'e.id = 1 AND t.id >= 20', 1.0, ('t', 'e')),
}
for _name, (_first, _second, _group, _where, _radius, (_low, _high)) in (
        RESIDUAL_STRATEGIES.items()):
    for _form, (_a, _b) in (('rejects', (_low, _high)), ('keeps', (_high, _low))):
        _aliases = {_first[1]: 0, _second[1]: 1}

        def _keeps(first_key, second_key, a=_a, b=_b, aliases=_aliases):
            keys = (first_key, second_key)
            return keys[aliases[a]] < keys[aliases[b]]

        case(f'pp_dwithin_residual_{_name}_{_form}', False, 'ii', RESIDUAL_SQL.format(
            group=_group, first_table=_first[0], first=_first[1], first_column=_first[2],
            second_table=_second[0], second=_second[1], second_column=_second[2],
            radius=f'({_radius:g})::float8', residual=f'{_a}.id < {_b}.id', where=_where),
             expect_rows(lambda: dwithin_value_errors(_radius, _first[3], _second[3], _keeps)))
# The mixed-SRID message names the evaluated row's family: pp_bldg_mixed rows
# 1 (a Polygon) and 3 (a LineString) against the EMPTY SRID-4326 LineString
# of pp_empty_srid (id 2), where e.id < l.id keeps only row 3's pair.
case('pp_dwithin_srid_later_row', False, 'ii', RESIDUAL_SQL.format(
    group='l', first_table='pp_bldg_mixed', first='l', first_column='geom',
    second_table='pp_empty_srid', second='e', second_column='geom', radius='(1)::float8',
    residual='e.id < l.id', where='l.id IN (1, 3) AND e.id = 2'),
     expect_rows(lambda: dwithin_value_errors(
         1.0, [(k, g) for _, k, g, _ in PP_BLDG_MIXED if k in (1, 3)],
         _keyed(PP_EMPTY_SRID, (2,)), lambda l, e: e < l)))
# Only the NULL row of pp_bldg_mixed (id 12) against pp_bldg: the region-pair
# join evaluates no pair, so a negative radius raises nothing.
case('pp_dwithin_negative_null_line', False, 'ii', """
    SELECT b.id, count(*) FROM pp_bldg b JOIN pp_bldg_mixed l
    ON ST_DWithin(l.geom, b.geom, (-1)::float8) WHERE l.id = 12 GROUP BY b.id""",
     expect_rows(lambda: dwithin_value_errors(
         -1.0, [(k, g) for _, k, g, _ in PP_BLDG_MIXED if k == 12],
         [(k, g) for _, k, g, _ in PP_BLDG])))
# Residuals the qual order puts before the predicate, over pp_bldg_points p
# and the pp_trip rows t with t.id >= 20 (TRIP_FROM_20) at radius -1:
# - ST_Area of ST_Centroid(p.geom) (cost 351, no error) is FALSE on every
#   pair (a Point's area is 0): the join returns no rows. So is
#   ST_X(ST_Centroid(p.geom)) < ST_X(p.geom) (cost 253; a Point is its own
#   centroid).
# - p.id < t.id (cost 1) keeps every pair, and ST_DWithin (5000) raises
#   before a division by zero that costs more (5355) is evaluated.
BLDG_POINTS = [(k, g) for _, k, g, _ in PP_BLDG_POINTS]
TRIP_ROWS = _keyed(TRIP_PICKUPS, TRIP_FROM_20)
# The pp_bldg_points rows with an id that is neither NULL nor repeated (row 7
# has a NULL geometry), for the outer joins, which group by it.
POINT_KEYS = (1, 2, 3, 4, 6, 7, 8, 9, 10, 11)
POINT_KEYS_SQL = f"p.id IN ({', '.join(map(str, POINT_KEYS))})"

def _centroids(column, depth):
    return 'ST_Centroid(' * depth + column + ')' * depth

def _points_join(residual, where='t.id >= 20'):
    return f"""
    SELECT p.id, count(*) FROM pp_bldg_points p JOIN pp_trip t
    ON ST_DWithin(p.geom, t.pickup, (-1)::float8) AND {residual} WHERE {where} GROUP BY p.id"""

def _null_or_false(first, second):
    return None if first[1] is None or second[1] is None else False

case('pp_dwithin_before_centroid', False, 'ii',
     _points_join(f'ST_Area({_centroids("p.geom", 1)}) < ST_Area(t.pickup)'),
     expect_rows(lambda: dwithin_value_errors(-1.0, BLDG_POINTS, TRIP_ROWS,
                                              leading=_null_or_false)))
case('pp_dwithin_before_centroid_x', False, 'ii',
     _points_join(f'ST_X({_centroids("p.geom", 1)}) < ST_X(p.geom)'),
     expect_rows(lambda: dwithin_value_errors(-1.0, BLDG_POINTS, TRIP_ROWS,
                                              leading=_null_or_false)))
case('pp_dwithin_trailing_raising', False, 'ii', _points_join(
    f'p.id < t.id AND ST_Area({_centroids("p.geom", 21)}) / '
    '(ST_X(t.pickup) - ST_X(t.pickup)) < 1'),
     expect_rows(lambda: dwithin_value_errors(-1.0, BLDG_POINTS, TRIP_ROWS,
                                              lambda p, t: p < t)))
# t.id < p.id (cost 1) rejects every pair and is ordered before a division by
# zero that costs less than ST_DWithin, in both written orders: neither is
# evaluated, and the join returns no rows.
_REJECTED_DIVISION = ('t.id < p.id', 'ST_X(p.geom) / (ST_X(t.pickup) - ST_X(t.pickup)) < 1')
for _name, _conjuncts in (('pp_dwithin_rejected_division', _REJECTED_DIVISION),
                          ('pp_dwithin_rejected_division_first', _REJECTED_DIVISION[::-1])):
    case(_name, False, 'ii', _points_join(' AND '.join(_conjuncts)),
         expect_rows(lambda: dwithin_value_errors(-1.0, BLDG_POINTS, TRIP_ROWS,
                                                  lambda p, t: t < p)))
# t.id < p.id keeps only pairs of pp_trip row 3 (NULL pickup) when t is rows
# 3 and 90: no kept pair has two non-NULL operands.
case('pp_dwithin_residual_null_pairs', False, 'ii',
     _points_join('t.id < p.id', 't.id IN (3, 90)'),
     expect_rows(lambda: dwithin_value_errors(
         -1.0, BLDG_POINTS, _keyed(TRIP_PICKUPS, (3, 90)), lambda p, t: t < p)))
# pp_trip (every row) against pp_bldg_points with t.id < p.id: the first
# pickups (ids 17 and 4) leave the first pairs unkept, so the first kept pair
# of two non-NULL operands is pair 17 in left-row order.
case('pp_dwithin_residual_later_page', False, 'ii', """
    SELECT p.id, count(*) FROM pp_trip t JOIN pp_bldg_points p
    ON ST_DWithin(t.pickup, p.geom, (-1)::float8) AND t.id < p.id GROUP BY p.id""",
     expect_rows(lambda: dwithin_value_errors(-1.0, TRIP_PICKUPS, BLDG_POINTS,
                                              lambda t, p: t < p)))
# LEFT, SEMI and ANTI joins over the points strategy (p rows POINT_KEYS): the
# residual rejects (t.id < p.id) or keeps (p.id < t.id) every pair.
OUTER_JOINS = {
    'left': """
    SELECT p.id, count(*) FROM pp_bldg_points p LEFT JOIN pp_trip t
    ON ST_DWithin(p.geom, t.pickup, (-1)::float8) AND {residual} AND t.id >= 20
    WHERE {keys} GROUP BY p.id""",
    'semi': """
    SELECT p.id, count(*) FROM pp_bldg_points p WHERE {keys} AND EXISTS (SELECT 1
    FROM pp_trip t WHERE ST_DWithin(p.geom, t.pickup, (-1)::float8) AND {residual}
    AND t.id >= 20) GROUP BY p.id""",
    'anti': """
    SELECT p.id, count(*) FROM pp_bldg_points p WHERE {keys} AND NOT EXISTS (SELECT 1
    FROM pp_trip t WHERE ST_DWithin(p.geom, t.pickup, (-1)::float8) AND {residual}
    AND t.id >= 20) GROUP BY p.id""",
}
for _join, _sql in OUTER_JOINS.items():
    for _form, _residual, _keeps in (('rejects', 't.id < p.id', lambda p, t: t < p),
                                     ('keeps', 'p.id < t.id', lambda p, t: p < t)):
        case(f'pp_dwithin_residual_{_join}_{_form}', False, 'ii',
             _sql.format(residual=_residual, keys=POINT_KEYS_SQL),
             expect_rows(lambda: dwithin_value_errors(-1.0, _keyed(BLDG_POINTS, POINT_KEYS),
                                                      TRIP_ROWS, _keeps, join=_join)))
# LIMIT over a join's row errors (contracts/limit.md): the pp_limit_* cases.
# PostgreSQL runs each join as a Nested Loop whose outer side is the left
# (preserved) one, read in table order; an INNER join here has one row on
# one side, so its pairs come in the same order whichever side is outer. A
# SEMI or ANTI join stops at a row's first match, and the Limit stops
# pulling once it holds its n rows. Each case has exactly n rows that raise
# nothing (`_enough`: PostgreSQL returns them) or fewer (`_few`: it raises
# the row error). An INNER or SEMI join whose predicate raises outputs no
# row that raises nothing (each side carries one SRID, and the radius is a
# constant), so it has `_few` cases only.
LIMIT_SIDES = {  # name: (SQL table, geometry column, (key, geometry) rows)
    'trip': ('pp_trip', 'pickup', TRIP_PICKUPS),
    'empty_srid': ('pp_empty_srid', 'geom', PP_EMPTY_SRID),
    'bldg': ('pp_bldg', 'geom', BLDG_GEOMS),
    'points': ('pp_bldg_points', 'geom', BLDG_POINT_GEOMS),
}
LIMIT_JOINS = {
    'inner': 'SELECT a.id, b.id FROM {a} JOIN {b} ON {on} LIMIT {n}',
    'left': 'SELECT a.id, b.id FROM {a} LEFT JOIN {b} ON {on} LIMIT {n}',
    'semi': 'SELECT a.id FROM {a} WHERE EXISTS (SELECT 1 FROM {b} WHERE {on}) LIMIT {n}',
    'anti': 'SELECT a.id FROM {a} WHERE NOT EXISTS (SELECT 1 FROM {b} WHERE {on}) LIMIT {n}',
}

def _limit_side(name, keys, alias):
    table, column, _ = LIMIT_SIDES[name]
    geom = column if column == 'geom' else f'{column} AS geom'
    return (f"(SELECT id, {geom} FROM {table} "
            f"WHERE id IN ({', '.join(map(str, keys))})) {alias}")

def nested_loop(outer, inner, join, condition, reference=False):
    """The rows of a Nested Loop over (key, geometry) rows, in order: per
    pair `condition` holds on (True), (outer key, inner key) for an INNER or
    LEFT join; (outer key, None) for a LEFT join's row it holds on for no
    pair; (outer key,) for a SEMI join's row at its first match, or an ANTI
    join's row without one. `condition` may raise m.PgError."""
    for outer_row in outer:
        if not reference and join in ('semi', 'anti'):
            values, errors = pair_decisions(outer_row, inner, condition)
            if any(value is True for value in values):
                if join == 'semi':
                    yield (outer_row[0],)
            elif errors:
                raise m.PgError(errors[0].sqlstate, errors[0].contains)
            elif join == 'anti':
                yield (outer_row[0],)
            continue
        matched = False
        for inner_row in inner:
            if condition(outer_row, inner_row) is not True:
                continue
            matched = True
            if join in ('semi', 'anti'):
                break
            yield (outer_row[0], inner_row[0])
        if join == 'left' and not matched:
            yield (outer_row[0], None)
        elif join == ('semi' if matched else 'anti'):
            yield (outer_row[0],)

def limited(rows, limit):
    """The first `limit` of the iterator `rows`, pulling no row past them."""
    out = []
    for _ in range(limit):
        row = next(rows, None)
        if row is None:
            break
        out.append(row)
    return out

def limit_predicate(function, radius=None):
    """function(a.geom, b.geom[, radius]) on two (key, geometry) rows: NULL
    for a NULL operand; else a negative radius, then differing SRIDs, raise
    (EMPTY operands included), as dwithin_value_errors and
    topology_value_errors check them; else FALSE for an EMPTY operand, and
    for two Points their distance against the radius."""
    def condition(first, second):
        a, b = first[1], second[1]
        if a is None or b is None:
            return None
        if function == 'dwithin' and radius < 0:
            raise m.PgError('XX000', 'Tolerance cannot be less than zero')
        if _srid_of(a) != _srid_of(b):
            error = mixed_srid(a, b, None if function == 'dwithin'
                               else TOPOLOGY_FUNCTIONS[function])
            raise m.PgError(error.sqlstate, error.contains)
        if _is_empty(a) or _is_empty(b):
            return False
        assert function == 'dwithin' and a[0] == b[0] == 'POINT', (first[0], second[0])
        return math.hypot(a[1] - b[1], a[2] - b[2]) <= radius
    return condition

def conjunction(*conditions):
    """Filtering AND with decisive rejection; retain the reference's qual model."""
    def condition(first, second):
        errors = []
        for each in conditions:
            try:
                if each(first, second) is not True:
                    return False
            except m.PgError as error:
                errors.append(error)
        if errors:
            raise errors[0]
        return True
    condition.reference = lambda a, b: all(each(a, b) is True for each in conditions)
    return condition

def pair_decisions(outer, inner, condition):
    """Independent predicate values and data errors for one left input row."""
    values, errors = [], []
    for right in inner:
        try:
            values.append(condition(outer, right))
        except m.PgError as error:
            errors.append(PairError(error.sqlstate, error.message))
    return values, errors

def unordered_delivery_errors(outer, inner, join, condition, limit):
    """Errors an unordered delivery may demand before LIMIT selects its prefix.

    A true existence witness settles SEMI/ANTI for its left row. Other
    predicate errors can precede any unrelated successful output. This does
    not authorize dropping that error to fill an incomplete prefix.
    """
    if limit == 0:
        return ()
    errors = set()
    for left in outer:
        values, raised = pair_decisions(left, inner, condition)
        if join in ('semi', 'anti') and any(value is True for value in values):
            continue
        errors.update(raised)
    return tuple(sorted(errors))

def trailing_division(key):
    """ST_Area(<21 ST_Centroid>(a.geom)) / (b.id - key) < 1 (costlier than
    ST_DWithin, so evaluated after it) on two present Points: the area is 0,
    so TRUE except where b.id = key, which divides by zero."""
    return lambda first, second: m.div(0.0, float(second[0] - key)) < 1

def limit_join_cases(name, first, second, on, condition, limits):
    """pp_limit_{name}_{join}_{suffix}: first JOIN second ON `on` under
    LIMIT n, for each join of `limits` and its (suffix, n) pairs; `first`
    and `second` are (LIMIT_SIDES name, keys)."""
    outer = _keyed(LIMIT_SIDES[first[0]][2], first[1])
    inner = _keyed(LIMIT_SIDES[second[0]][2], second[1])
    sides = dict(a=_limit_side(*first, 'a'), b=_limit_side(*second, 'b'), on=on)
    for join, suffixes in limits.items():
        for suffix, n in suffixes:
            expected = expect_rows(lambda: limited(nested_loop(outer, inner, join, condition), n))
            reference = expect_rows(lambda: limited(nested_loop(
                outer, inner, join, getattr(condition, 'reference', condition), reference=True), n))
            different = reference != expected
            case(f'pp_limit_{name}_{join}_{suffix}', False,
                 'ii' if join in ('inner', 'left') else 'i',
                 LIMIT_JOINS[join].format(n=n, **sides),
                 expected, postgis=reference if different else None,
                 lenient=different and isinstance(reference, PairError) and
                         not isinstance(expected, PairError),
                 delivery_errors=() if isinstance(expected, PairError) else
                     unordered_delivery_errors(outer, inner, join, condition, n))

LIMIT_FEW = (('few', 1),)
LIMIT_BOTH = (('enough', 1), ('few', 2))
# pp_trip rows 31 (a NULL pickup: no pair raises) and 40 (an SRID-0 Point,
# whose pair raises) against an EMPTY SRID-4326 Polygon (the SRID error) or
# a Polygon or Point at radius -1 (the radius error).
for _name, _second, _on, _condition, _joins in (
        ('intersects_srid', ('empty_srid', (1,)), 'ST_Intersects(a.geom, b.geom)',
         limit_predicate('intersects'), ('inner', 'left', 'semi', 'anti')),
        ('dwithin_srid', ('empty_srid', (1,)), 'ST_DWithin(a.geom, b.geom, 1::float8)',
         limit_predicate('dwithin', 1.0), ('left', 'anti')),
        ('dwithin_negative_polygon', ('bldg', (10,)),
         'ST_DWithin(a.geom, b.geom, (-1)::float8)', limit_predicate('dwithin', -1.0),
         ('inner', 'left', 'anti')),
        ('dwithin_negative_points', ('points', (1,)),
         'ST_DWithin(a.geom, b.geom, (-1)::float8)', limit_predicate('dwithin', -1.0),
         ('inner', 'left', 'semi', 'anti'))):
    limit_join_cases(_name, ('trip', (31, 40)), _second, _on, _condition,
                     {j: LIMIT_FEW if j in ('inner', 'semi') else LIMIT_BOTH for j in _joins})
# b.id < a.id (cost 1) goes before the predicate: it rejects the pair of
# pp_trip row 2, a present Point that joins nothing and raises nothing, and
# keeps row 40's, which raises.
for _name, _second in (('dwithin_negative_points_ordered', ('points', (6,))),
                       ('dwithin_negative_polygon_ordered', ('bldg', (3,)))):
    limit_join_cases(_name, ('trip', (2, 40)), _second,
                     'b.id < a.id AND ST_DWithin(a.geom, b.geom, (-1)::float8)',
                     conjunction(lambda a, b: b[0] < a[0], limit_predicate('dwithin', -1.0)),
                     {'left': LIMIT_BOTH, 'anti': LIMIT_BOTH})
# A residual's row error: ST_DWithin(a, b, 1) holds on the pairs below
# except as stated, and trailing_division divides by zero on the pairs of
# pp_trip row `key`. pp_bldg_points row 1, POINT (0 0), lies within 1 of
# pickups 17, 23 and 40 and not of 2; row 4, POINT (1 2), of pickup 2 only.
# `_matched`: a SEMI or ANTI join's row 1 matches pickup 17 before its pair
# with 40 raises, so PostgreSQL stops at the match and raises nothing, even
# under a LIMIT the rows do not fill.
# `_wrapped`: (b.id / (b.id - key) IS NULL OR (b.id <> key AND NOT
# ST_IsEmpty(<21 ST_Centroid>(a.geom)))), an int8 division read through IS
# NULL beside an arm that raises nothing, holds no float8 arithmetic and
# costs as much, so PostgreSQL still evaluates it after ST_DWithin: the same
# truth on every pair that raises nothing and the same pairs raising. A pair
# it raised on is not kept although IS NULL holds over the NULL its division
# yields once marked.
_TRAILING_LESS = f'ST_Area({_centroids("a.geom", 21)}) / (b.id::float8 - {{key}}) < 1'
LIMIT_TRAILING_ON = f'ST_DWithin(a.geom, b.geom, 1::float8) AND {_TRAILING_LESS}'
LIMIT_TRAILING_WRAPPED_ON = (
    'ST_DWithin(a.geom, b.geom, 1::float8) AND (b.id / (b.id - {key}) IS NULL OR '
    f'(b.id <> {{key}} AND NOT ST_IsEmpty({_centroids("a.geom", 21)})))')
for _joins, _firsts, _seconds, _key, _limits, _wrapped in (
        (('inner', 'left'), (1,), (17, 23, 40), 40, (('enough', 2), ('few', 3)), True),
        (('semi',), (1, 4), (17, 2), 2, LIMIT_BOTH, True),
        (('anti',), (1, 4), (2,), 2, LIMIT_BOTH, True),
        (('semi', 'anti'), (1,), (17, 40), 40, (('matched', 2),), False)):
    for _name, _on in (('dwithin_residual', LIMIT_TRAILING_ON),
                       ('dwithin_residual_wrapped', LIMIT_TRAILING_WRAPPED_ON))[:1 + _wrapped]:
        limit_join_cases(_name, ('points', _firsts), ('trip', _seconds), _on.format(key=_key),
                         conjunction(limit_predicate('dwithin', 1.0), trailing_division(_key)),
                         {j: _limits for j in _joins})
# A KNN_JOIN's SRID error: pp_trip rows 31 (a NULL pickup) and 40 (an SRID-0
# Point) against pp_knn_srid, PostgreSQL's LATERAL `ORDER BY a <-> b LIMIT k`
# (ranked) and the same with the eligibility filter, ordered by ST_Distance
# (filtered). Each query row ranks the targets in table order, so a non-NULL
# query row raises at the first non-NULL target of another SRID (EMPTY rows
# included; the filtered form reads neither EMPTY nor NULL rows), and the
# outer Limit stops pulling query rows once it holds its n rows. A ranked
# NULL query row raises nothing and takes min(k, targets) NULL distances;
# the filter keeps no row that raises nothing, so its form has a `_few`
# case only.
KNN_LIMIT_SQL = {
    'ranked': """
        SELECT a.id, n.d FROM {a} CROSS JOIN LATERAL (
          SELECT ST_Distance(a.geom, b.geom) AS d FROM pp_knn_srid b
          ORDER BY a.geom <-> b.geom LIMIT {k}) n LIMIT {n}""",
    'filtered': """
        SELECT a.id, n.d FROM {a} CROSS JOIN LATERAL (
          SELECT ST_Distance(a.geom, b.geom) AS d FROM pp_knn_srid b
          WHERE b.geom IS NOT NULL AND NOT ST_IsEmpty(b.geom)
          ORDER BY d LIMIT {k}) n
        WHERE a.geom IS NOT NULL AND NOT ST_IsEmpty(a.geom) LIMIT {n}""",
}

def knn_limit_rows(queries, targets, k, ranked):
    """(query key, distance) of the LATERAL KNN over (key, geometry) rows in
    table order: per query row the eligibility filter keeps (ranked: every
    row), the SRID error at the first target it reads of another SRID, or
    min(k, targets) NULL distances where no target measures. Raises
    m.PgError; a query and target that would measure are outside the cases."""
    for key, query in queries:
        if not ranked and (query is None or _is_empty(query)):
            continue
        read = [g for _, g in targets if g is not None and (ranked or not _is_empty(g))]
        if query is not None:
            for target in read:
                if _srid_of(target) != _srid_of(query):
                    error = mixed_srid(query, target, 'ST_Distance')
                    raise m.PgError(error.sqlstate, error.contains)
            assert not read, (key, 'measures a target')
        for _ in range(min(k, len(targets)) if ranked else 0):
            yield (key, None)

def knn_delivery_errors(queries, targets, ranked, limit):
    """Distance checks an unordered outer delivery can demand before LIMIT.

    Each kept query needs every eligible target's key. Another query may be
    delivered first; no failed query is skipped to complete the prefix.
    """
    if limit == 0:
        return ()
    return tuple(sorted({
        mixed_srid(query, target, 'ST_Distance')
        for _, query in queries if query is not None and (ranked or not _is_empty(query))
        for _, target in targets if target is not None and (ranked or not _is_empty(target))
        if _srid_of(query) != _srid_of(target)}))

for _form, _limits in (('ranked', (('enough', 2), ('few', 3))), ('filtered', (('few', 1),))):
    for _suffix, _n in _limits:
        _queries = _keyed(TRIP_PICKUPS, (31, 40))
        _ranked = _form == 'ranked'
        _expected = expect_rows(lambda: limited(knn_limit_rows(
            _queries, PP_KNN_SRID, 2, _ranked), _n))
        case(f'pp_limit_knn_{_form}_{_suffix}', False, 'if',
             KNN_LIMIT_SQL[_form].format(a=_limit_side('trip', (31, 40), 'a'), k=2, n=_n),
             _expected, delivery_errors=() if isinstance(_expected, PairError) else
                 knn_delivery_errors(_queries, PP_KNN_SRID, _ranked, _n))
# A keyed self-join residual's row error: pp_bldg_points rows 1, 2 and 3,
# one Point (0 0) (row 3's -0 equals 0), in a self-join on a.id < b.id AND
# ST_Intersects, whose pairs all intersect, and 1 / (b.id - 3) < 1, which
# divides by zero on the pairs of row 3. PostgreSQL's Nested Loop reads
# (1, 2) first, then (1, 3). `_wrapped` is (b.id / (b.id - 3) IS NULL OR
# b.id < 3), the same truth and the same raising pairs.
REGION_LIMIT_SQL = """
    WITH s AS (SELECT id, geom FROM pp_bldg_points WHERE id IN (1, 2, 3))
    SELECT a.id, b.id FROM s a JOIN s b
      ON a.id < b.id AND ST_Intersects(a.geom, b.geom)
        AND {residual}
    LIMIT {n}"""
REGION_LIMIT_RESIDUALS = {
    'pp_limit_region_pair_residual': '1::float8 / (b.id::float8 - 3) < 1',
    'pp_limit_region_pair_residual_wrapped': '(b.id / (b.id - 3) IS NULL OR b.id < 3)',
}

def points_intersect(first, second):
    """ST_Intersects of two (key, Point) rows: NULL for a NULL operand, FALSE
    for an EMPTY one, else whether the coordinates are equal."""
    a, b = first[1], second[1]
    if a is None or b is None:
        return None
    if _is_empty(a) or _is_empty(b):
        return False
    return a[1:3] == b[1:3]

_REGION_ROWS = _keyed(BLDG_POINT_GEOMS, (1, 2, 3))
for _name, _residual in REGION_LIMIT_RESIDUALS.items():
    for _suffix, _n in (('enough', 1), ('few', 2)):
        _condition = conjunction(lambda a, b: a[0] < b[0], points_intersect,
                                 lambda a, b: m.div(1.0, float(b[0] - 3)) < 1)
        _expected = expect_rows(lambda: limited(nested_loop(
            _REGION_ROWS, _REGION_ROWS, 'inner', _condition), _n))
        case(f'{_name}_{_suffix}', False, 'ii',
             REGION_LIMIT_SQL.format(residual=_residual, n=_n),
             _expected, delivery_errors=() if isinstance(_expected, PairError) else
                 unordered_delivery_errors(_REGION_ROWS, _REGION_ROWS, 'inner', _condition, _n))
# The allowed leniency: PostgreSQL orders a qual by cost alone and raises
# where the two-group order, or a join's evaluation over the pairs its
# predicate matches, never evaluates the raising conjunct (expressions.md,
# "Qual order"). Each case records PostgreSQL's error and cuGeo's rows.
DIVISION_BY_ZERO = PairError('22012', 'division by zero')
# A FILTER: 1 / (id - 4) (cost 4) before ST_Area(geom) > 0 (51) raises on
# pp_bldg row 4, whose area is 0; ST_Area, which cannot raise, goes first.
case('pp_lenient_filter_area_division', False, 'i', """
    SELECT b.id FROM pp_bldg b
    WHERE ST_Area(b.geom) > 0 AND 1::float8 / (b.id::float8 - 4) > 0""",
     [(k,) for _, k, g, area in PP_BLDG
      if g is not None and k is not None and area > 0 and 1 / (k - 4) > 0],
     postgis=DIVISION_BY_ZERO, lenient=True)

def point_dwithin_counts(radius, keeps):
    """p.id, count(*) of pp_bldg_points p JOIN pp_trip t ON ST_DWithin(p,
    t, radius) AND keeps(p, t), `keeps` evaluated only on the matched pairs
    of two non-EMPTY Points (cuGeo's residual evaluation)."""
    counts = {}
    for _, p_id, p, _ in PP_BLDG_POINTS:
        for t_id, _, t, _ in PP_TRIP:
            if p is None or t is None or p[0] == 'POINT_EMPTY' or t[0] == 'POINT_EMPTY':
                continue
            if math.hypot(p[1] - t[1], p[2] - t[2]) <= radius and keeps((p_id, p), (t_id, t)):
                counts[p_id] = counts.get(p_id, 0) + 1
    return list(counts.items())

def _unmatched_division(p, t):
    assert t[0] != 9, 'pp_trip row 9 matches no Point within the radius'
    return p[1][1] / (t[0] - 9) < 0.3

# A SPATIAL_JOIN at radius 1: the residual ST_X(p) / (t.id - 9) < 0.3 (cost
# 5) divides by zero only on pp_trip row 9, which no Point lies within 1 of,
# and rejects the matched pairs of Points 4 and 5 with trip 12 (value 1/3).
case('pp_lenient_dwithin_unmatched_division', False, 'ii', """
    SELECT p.id, count(*) FROM pp_bldg_points p JOIN pp_trip t
    ON ST_DWithin(p.geom, t.pickup, 1::float8)
    AND ST_X(p.geom) / (t.id::float8 - 9) < 0.3 GROUP BY p.id""",
     point_dwithin_counts(1.0, _unmatched_division), postgis=DIVISION_BY_ZERO, lenient=True)
# At radius -1: 21 nested ST_Centroid calls (cost 5351, no error) rejecting
# every pair go first, where PostgreSQL evaluates ST_DWithin (5000) first.
case('pp_lenient_dwithin_after_centroid', False, 'ii',
     _points_join(f'ST_Area({_centroids("p.geom", 21)}) < ST_Area(t.pickup)'),
     dwithin_value_errors(-1.0, BLDG_POINTS, TRIP_ROWS, leading=_null_or_false),
     postgis=PairError('XX000', 'Tolerance cannot be less than zero'), lenient=True)

def _null_pair_division(p, t):
    """The residual over the pairs the search forms (two non-NULL
    geometries); NULL where ST_X of an EMPTY Point is."""
    if p[1] is None or t[1] is None or p[1][0] != 'POINT':
        return None
    return p[1][1] / (t[0] - 31) > 1

# At radius -1: ST_X(p) / (t.id - 31) > 1 divides by zero only on pp_trip row
# 31, whose pickup is NULL; the radius search forms only pairs of two
# non-NULL geometries, and the division rejects each of them.
case('pp_lenient_dwithin_null_pair_division', False, 'ii',
     _points_join('ST_X(p.geom) / (t.id::float8 - 31) > 1', 't.id IN (9, 31)'),
     dwithin_value_errors(-1.0, BLDG_POINTS, _keyed(TRIP_PICKUPS, (9, 31)),
                          leading=_null_pair_division),
     postgis=DIVISION_BY_ZERO, lenient=True)
case('pp_dwithin_null', False, 'ii', DW.format(radius='NULL::float8'), [])
case('pp_dwithin_null_left', False, 'ii', """
    SELECT b.id, count(t.id) FROM pp_bldg b LEFT JOIN pp_trip t
    ON ST_DWithin(t.pickup, b.geom, NULL::float8) GROUP BY b.id""",
     [(k, 0) for k in sorted({k for _, k, _, _ in PP_BLDG}, key=lambda k: (k is None, k or 0))])
FAR = """
    SELECT z.id, count(f.id) FROM pp_far_zone z LEFT JOIN pp_far f
    ON ST_DWithin(z.geom, f.pt, {radius}) GROUP BY z.id"""
for _literal in ('9007199254740993::bigint', '9007199254740995::bigint',
                 '9007199254740994::float8'):
    _radius = float(int(_literal.split('::')[0]))  # int -> float8: nearest, ties to even
    case(f'pp_dwithin_far_{_literal.split("::")[0][-1]}', False, 'ii',
         FAR.format(radius=f'{_literal}::float8' if 'bigint' in _literal else _literal),
         [(1, sum(1 for _, p in PP_FAR if p[1] <= _radius))])  # distance = x

def f8_rows(*groups):
    return [r for r in PP_F8 if r[1] in groups]

def f8_case(name, types, select, where, fn, order='ord', keys=((0, False, None),)):
    """ORDER BY `order` in SQL; `keys` is the same order for the model."""
    groups = where.split(',')
    sql = (f"SELECT ord, {select} FROM pp_f8 WHERE grp IN ("
           + ', '.join(f"'{g}'" for g in groups) + f") ORDER BY {order}")
    case(name, True, types, sql, expect_rows(lambda: m.order_by(
        [(r[0],) + fn(*r[2:]) for r in f8_rows(*groups)], *keys)))

f8_case('pp_f8_add_sub', 'ifff', 'a + b, a - b, b - a', 'ok',
        lambda a, b, c: (m.add(a, b), m.sub(a, b), m.sub(b, a)))
f8_case('pp_f8_nullif', 'ifffff',
        'a / NULLIF(b, 0), NULLIF(a, 0), NULLIF(a, b), NULLIF(c, 0.0), b / NULLIF(c, 0)', 'ok',
        lambda a, b, c: (m.div(a, m.nullif(b, 0.0)), m.nullif(a, 0.0), m.nullif(a, b),
                         m.nullif(c, 0.0), m.div(b, m.nullif(c, 0.0))))
f8_case('pp_f8_literal_divisor', 'iffff', 'a / 2.5, a / -0.000009, c / 1e-5, b / 4', 'ok',
        lambda a, b, c: (m.div(a, 2.5), m.div(a, -0.000009), m.div(c, 1e-5), m.div(b, 4.0)))

def q9_iou(a, b, c):
    return (iou(a, b, c),)

f8_case('pp_f8_iou_case', 'if', f"""
    CASE WHEN c = 0 THEN 0.0 WHEN (a + b - c) = 0 THEN 1.0 ELSE c / (a + b - c) END""",
        'ok,lazy_iou', q9_iou)
f8_case('pp_f8_guard_case', 'if',
        'CASE WHEN b = 0 THEN -1.0 ELSE a / NULLIF(b, 0) END', 'ok',
        lambda a, b, c: (-1.0 if m.eq(b, 0.0) else m.div(a, m.nullif(b, 0.0)),))
f8_case('pp_f8_lazy_add', 'if', 'CASE WHEN a > 1e300 THEN 0.0 ELSE a + b END', 'ok,lazy',
        lambda a, b, c: (0.0 if m.gt(a, 1e300) else m.add(a, b),))
f8_case('pp_f8_lazy_div', 'if',
        'CASE WHEN a > 1e300 OR b > 1e299 THEN 1.0 ELSE a / NULLIF(b, 0) END', 'ok,lazy',
        lambda a, b, c: (1.0 if (m.gt(a, 1e300) or m.gt(b, 1e299))
                         else m.div(a, m.nullif(b, 0.0)),))
f8_case('pp_f8_lazy_rows_live', 'if', 'a + b', 'lazy', lambda a, b, c: (m.add(a, b),))
f8_case('pp_f8_lazy_iou_live', 'ib', '(a + b - c) = 0', 'lazy_iou',
        lambda a, b, c: (m.eq(m.sub(m.add(a, b), c), 0.0),))
f8_case('pp_f8_order_desc', 'if', 'a + b AS s', 'ok', lambda a, b, c: (m.add(a, b),),
        order='s DESC, ord', keys=((1, True, None), (0, False, None)))
f8_case('pp_f8_order_asc', 'if', 'a / NULLIF(b, 0) AS q', 'ok',
        lambda a, b, c: (m.div(a, m.nullif(b, 0.0)),), order='q ASC, ord DESC',
        keys=((1, False, None), (0, True, None)))
def plan_time_fold(*_constants, rows):
    """The folded constants were evaluated (and could raise) before any row."""
    return rows

# Literal-only constant folding can raise overflow even for an unselected CASE arm over zero rows.
case('pp_f8_const_case_overflow', True, 'if', """
    SELECT ord, CASE WHEN c = 0 THEN 0.0 ELSE 1.7e308::float8 + 1.7e308::float8 END
    FROM pp_f8 WHERE grp = 'none' ORDER BY ord""",
     expect_rows(lambda: plan_time_fold(m.add(1.7e308, 1.7e308), rows=[])))
for _group, _select, _fn in (
        ('e_add', 'a + b', lambda a, b, c: (m.add(a, b),)),
        ('e_sub', 'a - b', lambda a, b, c: (m.sub(a, b),)),
        ('e_div_ovf', 'a / NULLIF(b, 0)', lambda a, b, c: (m.div(a, m.nullif(b, 0.0)),)),
        ('e_div_unf', 'a / NULLIF(b, 0)', lambda a, b, c: (m.div(a, m.nullif(b, 0.0)),)),
        ('e_lit_unf', 'a / 2.0', lambda a, b, c: (m.div(a, 2.0),)),
        ('e_lit_ovf', 'a / 1e-10', lambda a, b, c: (m.div(a, 1e-10),))):
    f8_case(f'pp_f8_{_group}', 'if', _select, _group, _fn)
