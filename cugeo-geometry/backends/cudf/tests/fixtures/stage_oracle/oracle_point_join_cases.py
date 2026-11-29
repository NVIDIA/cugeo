# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDK tests own native errors for mixed SRIDs."""
from __future__ import annotations

import pair_oracle_model as m
from oracle_pair_cases import (MIXED, PP_TRIP, PP_TRIP_SRID, PairError, case,
                               expect_rows, model_point)

NEGATIVE = PairError('XX000', 'Tolerance cannot be less than zero')

def _srid(geom):
    return 0 if geom is None or geom[-1] is None else geom[-1]

def within(a, b, radius, metric=m.point_distance):
    """Operands must be non-NULL; the default metric models the captured distance rule."""
    if a == m.EMPTY or b == m.EMPTY:
        return False
    d = metric(a, b)
    return radius >= (m.FLT_MAX if d is None else d)  # NULL is the FLT_MAX start

def dwithin_join(radius, left=PP_TRIP, right=PP_TRIP, left_col=2, right_col=3,
                 keep=lambda a, b: True, kind='inner', distance=False,
                 metric=m.documented_point_distance):
    rows = []
    for a in left:
        matched = False
        for b in right:
            if not keep(a, b):
                continue
            pa, pb = a[left_col], b[right_col]
            if radius is None or pa is None or pb is None:
                continue
            if radius < 0:
                raise m.PgError('XX000', NEGATIVE.contains)
            if _srid(pa) != _srid(pb):
                raise m.PgError('XX000', MIXED.contains)
            ma, mb = model_point(pa), model_point(pb)
            if within(ma, mb, radius, metric):
                matched = True
                rows.append((a[0], b[0]) + ((metric(ma, mb),) if distance else ()))
        if kind == 'left' and not matched:
            rows.append((a[0], None) + ((None,) if distance else ()))
    return rows

PJ = """
    SELECT a.id, b.id{extra} FROM {left} a {kind} JOIN {right} b
    ON {on}ST_DWithin({first}, {second}, {radius}){where}"""

def pj_case(name, radius_sql, model, *, left='pp_trip', right='pp_trip',
            first='a.pickup', second='b.dropoff', on='', where='', kind='',
            extra='', types='ii', postgis=None):
    sql = PJ.format(extra=extra, left=left, kind=kind, right=right, on=on, first=first,
                    second=second, radius=radius_sql, where=where)
    case(name, False, types, sql, expect_rows(model),
         postgis=None if postgis is None else expect_rows(postgis))

FLT_MAX_SQL = '3.4028234663852886e38::float8'

pj_case('pp_pj_one', '1::float8', lambda: dwithin_join(1.0))
# Captured ST_Distance underflows 1e-200 to 0, so ST_DWithin matches at radius 0.
pj_case('pp_pj_zero', '0::float8', lambda: dwithin_join(0.0),
        postgis=lambda: dwithin_join(0.0, metric=m.point_distance))
# (0,0)-(3,4) and (0,0)-(4,3) at exactly 5: the boundary is inclusive.
pj_case('pp_pj_five', '5::float8', lambda: dwithin_join(5.0))
pj_case('pp_pj_swapped', '1::float8', lambda: dwithin_join(1.0),
        first='b.dropoff', second='a.pickup')
# Pickup against pickup with a key inequality residual.
pj_case('pp_pj_self_lt', '2::float8',
        lambda: dwithin_join(2.0, right_col=2, keep=lambda a, b: a[0] < b[0]),
        second='b.pickup', on='a.id < b.id AND ')
pj_case('pp_pj_filtered', '2::float8',
        lambda: dwithin_join(2.0, keep=lambda a, b: a[0] < 50), where=' WHERE a.id < 50')
# Every non-EMPTY pair is within FLT_MAX (a distance >= FLT_MAX counts as
# FLT_MAX); ST_Distance over those pairs is NULL at and above FLT_MAX.
pj_case('pp_pj_flt_max_distance', FLT_MAX_SQL,
        lambda: dwithin_join(m.FLT_MAX, distance=True),
        extra=', ST_Distance(a.pickup, b.dropoff)', types='iif',
        postgis=lambda: dwithin_join(m.FLT_MAX, distance=True, metric=m.point_distance))
pj_case('pp_pj_distance', '5::float8', lambda: dwithin_join(5.0, distance=True),
        extra=', ST_Distance(a.pickup, b.dropoff)', types='iif',
        postgis=lambda: dwithin_join(5.0, distance=True, metric=m.point_distance))
pj_case('pp_pj_left', '1::float8', lambda: dwithin_join(1.0, kind='left'), kind='LEFT')
pj_case('pp_pj_null', 'NULL::float8', lambda: dwithin_join(None))
pj_case('pp_pj_null_left', 'NULL::float8', lambda: dwithin_join(None, kind='left'),
        kind='LEFT')
pj_case('pp_pj_negative', '(-1)::float8', lambda: dwithin_join(-1.0))
# Only NULL pickups on the left: DWithin is never called, so no error.
pj_case('pp_pj_negative_nullonly', '(-1)::float8',
        lambda: dwithin_join(-1.0, keep=lambda a, b: a[0] in (31, 3)),
        where=' WHERE a.id IN (31, 3)')
# Only EMPTY (and NULL) pickups on the left: no pair can match, but DWithin
# is still called on EMPTY x Point pairs, so the negative radius raises.
pj_case('pp_pj_negative_emptyonly', '(-1)::float8',
        lambda: dwithin_join(-1.0, keep=lambda a, b: a[0] in (27, 1, 31)),
        where=' WHERE a.id IN (27, 1, 31)')
pj_case('pp_pj_srid', '1::float8',
        lambda: dwithin_join(1.0, PP_TRIP_SRID, PP_TRIP_SRID),
        left='pp_trip_srid', right='pp_trip_srid')
pj_case('pp_pj_srid_same', '5::float8',
        lambda: dwithin_join(5.0, PP_TRIP_SRID, PP_TRIP_SRID,
                             keep=lambda a, b: a[0] == 3 and b[0] == 3),
        left='pp_trip_srid', right='pp_trip_srid', where=' WHERE a.id = 3 AND b.id = 3')
