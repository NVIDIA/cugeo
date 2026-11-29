# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from oracle_join_cases import *  # noqa: F401,F403
from oracle_pair_cases import line

SJ_POINT = 'SELECT t.id FROM trip t WHERE {not_}EXISTS (SELECT 1 FROM zone z WHERE {on})'
SJ_ZONE = 'SELECT z.zone_id FROM zone z WHERE {not_}EXISTS (SELECT 1 FROM trip t WHERE {on})'
SJ_TRIP_VEND = 'SELECT t.id FROM trip t WHERE {not_}EXISTS (SELECT 1 FROM vend v WHERE {on})'
SJ_VEND_TRIP = 'SELECT v.label FROM vend v WHERE {not_}EXISTS (SELECT 1 FROM trip t WHERE {on})'
SJ_WITHIN = 'ST_Within(t.pickup, z.boundary)'
SJ_DWITHIN = 'ST_DWithin(z.boundary, t.pickup, 0.25)'
SJ_TEXT = 'v.vendor = t.vendor'
SJ_RESIDUAL = 'v.vendor = t.vendor AND t.passengers > v.code'
SJ_NULL_SAFE = 'v.vendor IS NOT DISTINCT FROM t.vendor'
SJ_KEYLESS = 't.passengers > v.code'

for _not, _kind in (('', 'semi'), ('NOT ', 'anti')):
    CASES += [
        (f'sj_point_{_kind}', False, 'i', SJ_POINT.format(not_=_not, on=SJ_WITHIN)),
        (f'sj_point_{_kind}_residual', False, 'i',
         SJ_POINT.format(not_=_not, on=SJ_WITHIN + ' AND z.zone_id <> 1')),
        (f'sj_point_{_kind}_dwithin_count', True, 'i',
         SJ_POINT.format(not_=_not, on=SJ_DWITHIN).replace('t.id', 'count(*)', 1)),
        (f'sj_point_{_kind}_groups', False, 'si',
         SJ_POINT.format(not_=_not, on=SJ_WITHIN).replace('t.id', 't.vendor, count(*)', 1) +
         ' GROUP BY t.vendor'),
        (f'sj_zone_{_kind}', False, 'i',
         SJ_ZONE.format(not_=_not, on=SJ_WITHIN + ' AND t.id < 1012')),
        (f'sj_zone_{_kind}_dwithin', False, 'i',
         SJ_ZONE.format(not_=_not, on=SJ_DWITHIN + ' AND t.id < 1010')),
        (f'sj_trip_vend_{_kind}', False, 'i', SJ_TRIP_VEND.format(not_=_not, on=SJ_TEXT)),
        (f'sj_trip_vend_{_kind}_residual', False, 'i',
         SJ_TRIP_VEND.format(not_=_not, on=SJ_RESIDUAL)),
        (f'sj_trip_vend_{_kind}_null_safe', False, 'i',
         SJ_TRIP_VEND.format(not_=_not, on=SJ_NULL_SAFE)),
        (f'sj_vend_trip_{_kind}', False, 's', SJ_VEND_TRIP.format(not_=_not, on=SJ_TEXT)),
        (f'sj_vend_trip_{_kind}_residual', False, 's',
         SJ_VEND_TRIP.format(not_=_not, on=SJ_RESIDUAL)),
        (f'sj_vend_trip_{_kind}_null_safe', False, 's',
         SJ_VEND_TRIP.format(not_=_not, on=SJ_NULL_SAFE)),
        (f'sj_trip_vend_{_kind}_keyless', False, 'i',
         SJ_TRIP_VEND.format(not_=_not, on=SJ_KEYLESS)),
        (f'sj_vend_trip_{_kind}_keyless', False, 's',
         SJ_VEND_TRIP.format(not_=_not, on=SJ_KEYLESS)),
        (f'sj_trip_vend_{_kind}_true', False, 'i', SJ_TRIP_VEND.format(not_=_not, on='TRUE')),
        (f'sj_vend_trip_{_kind}_true', False, 's', SJ_VEND_TRIP.format(not_=_not, on='TRUE')),
        (f'sj_trip_vend_{_kind}_true_keyless', False, 'i',
         SJ_TRIP_VEND.format(not_=_not, on='TRUE AND ' + SJ_KEYLESS)),
        (f'sj_vend_trip_{_kind}_true_keyless', False, 's',
         SJ_VEND_TRIP.format(not_=_not, on='TRUE AND ' + SJ_KEYLESS)),
    ]

for _not, _kind in (('', 'semi'), ('NOT ', 'anti')):
    for _name, _predicate in (
        ('within', 'ST_Within(t.pickup, z.boundary)'),
        ('contains', 'ST_Contains(z.boundary, t.pickup)'),
        ('intersects', 'ST_Intersects(t.pickup, z.boundary)'),
        ('covers', 'ST_Covers(z.boundary, t.pickup)'),
        ('covered_by', 'ST_CoveredBy(t.pickup, z.boundary)'),
        ('touches', 'ST_Touches(t.pickup, z.boundary)'),
        ('point_contains', 'ST_Contains(t.pickup, z.boundary)'),
    ):
        for _side in ('point', 'region'):
            _select = 't.id, t.vendor, t.passengers' if _side == 'point' else 'z.zone_id, z.name'
            _from = 'trip t' if _side == 'point' else 'zone z'
            _opposite = 'zone z' if _side == 'point' else 'trip t'
            CASES.append((f'sj_exists_{_kind}_{_side}_{_name}', False,
                          'isi' if _side == 'point' else 'is',
                          f'SELECT {_select} FROM {_from} WHERE {_not}EXISTS '
                          f'(SELECT 1 FROM {_opposite} WHERE {_predicate})'))

    CASES += [
        (f'sj_exists_{_kind}_point_selected', False, 'isi',
         'SELECT t.id, t.vendor, t.passengers FROM trip t '
         f'WHERE t.id IN (1000,1002,1003,1005,1018,1031,1047) AND {_not}EXISTS '
         '(SELECT 1 FROM zone z WHERE z.zone_id IN (1,3) AND ST_Within(t.pickup,z.boundary))'),
        (f'sj_exists_{_kind}_region_selected', False, 'is',
         f'SELECT z.zone_id, z.name FROM zone z WHERE z.zone_id IN (1,3,5) AND {_not}EXISTS '
         '(SELECT 1 FROM trip t WHERE t.id IN (1000,1002,1003,1005,1018,1031,1047) '
         'AND ST_Within(t.pickup,z.boundary))'),
        (f'sj_exists_{_kind}_point_repeated', False, 'isi',
         'SELECT t.id, z.name, t.passengers FROM trip t CROSS JOIN zone z '
         f'WHERE t.id IN (1000,1002,1003,1005,1018,1031,1047) AND {_not}EXISTS '
         '(SELECT 1 FROM zone d WHERE ST_Within(t.pickup,d.boundary))'),
        (f'sj_exists_{_kind}_region_repeated', False, 'isi',
         'SELECT z.zone_id, z.name, t.passengers FROM zone z CROSS JOIN trip t '
         f'WHERE z.zone_id IN (1,3,5) AND {_not}EXISTS '
         '(SELECT 1 FROM trip d WHERE ST_Contains(z.boundary,d.pickup))'),
        (f'sj_exists_{_kind}_point_empty', False, 'isi',
         f'SELECT t.id, t.vendor, t.passengers FROM trip t WHERE {_not}EXISTS '
         '(SELECT 1 FROM zone z WHERE false AND ST_Within(t.pickup,z.boundary))'),
        (f'sj_exists_{_kind}_region_empty', False, 'is',
         f'SELECT z.zone_id, z.name FROM zone z WHERE {_not}EXISTS '
         '(SELECT 1 FROM trip t WHERE false AND ST_Within(t.pickup,z.boundary))'),
    ]

    CASES += [
        (f'sj_exists_{_kind}_error_demanded', False, 'isi',
         f'SELECT t.id, t.vendor, t.passengers FROM trip t WHERE {_not}EXISTS '
         '(SELECT 1 FROM zone z WHERE ST_DWithin(t.pickup,z.boundary,-0.5))'),
        (f'sj_exists_{_kind}_error_absorbed', False, 'isi',
         f'SELECT t.id, t.vendor, t.passengers FROM trip t WHERE {_not}EXISTS '
         '(SELECT 1 FROM zone z WHERE ST_DWithin(t.pickup,z.boundary,-0.5) AND t.id < 0)'),
        (f'sj_exists_{_kind}_guarded', False, 'isi',
         f'SELECT t.id, t.vendor, t.passengers FROM trip t WHERE {_not}EXISTS '
         '(SELECT 1 FROM zone z WHERE ST_Within('
         'CASE WHEN t.id < 1010 THEN t.pickup ELSE t.pickup END,z.boundary))'),
    ]

CASES += [
    ('sj_exists_anti_final_chunk', False, 'is',
     'SELECT z.zone_id, z.name FROM zone z WHERE NOT EXISTS '
     '(SELECT 1 FROM trip t WHERE t.id IN (1000,1043) AND ST_Within(t.pickup,z.boundary))'),
    ('sj_exists_anti_before_final', False, 'is',
     'SELECT z.zone_id, z.name FROM zone z WHERE NOT EXISTS '
     '(SELECT 1 FROM trip t WHERE t.id = 1000 AND ST_Within(t.pickup,z.boundary))'),
    ('sj_exists_anti_point_mixed', False, 'isi',
     'SELECT t.id, t.vendor, t.passengers FROM trip t WHERE NOT EXISTS '
     '(SELECT 1 FROM zone_m z WHERE ST_Within(t.pickup,z.boundary))'),
    ('sj_exists_anti_region_mixed', False, 'is',
     'SELECT z.zone_id, z.name FROM zone_m z WHERE NOT EXISTS '
     '(SELECT 1 FROM trip t WHERE ST_Within(t.pickup,z.boundary))'),
]

CASES.append(('sj_exists_anti_empty_partitions', False, 'isi',
              'SELECT t.id,t.vendor,t.passengers FROM trip t WHERE NOT EXISTS '
              '(SELECT 1 FROM trip d WHERE ST_DWithin(t.pickup,d.pickup,0.5))'))

# Region x region SEMI and ANTI joins over ST_Intersects: zone_d's
# duplicate rows, a MultiPolygon touching zone 5's shell, and its EMPTY,
# NULL and far rows against zone's hole and MultiPolygon, either side
# preserved.
SJ_REGIONS = ('SELECT {select} FROM {preserved} WHERE {not_}EXISTS (SELECT 1 FROM {other} '
              'WHERE ST_Intersects(d.boundary, z.boundary){residual})')
for _kind, _not in (('semi', ''), ('anti', 'NOT ')):
    CASES += [
        (f'sj_regions_{_kind}_ties', False, 'is',
         SJ_REGIONS.format(select='d.zone_id, d.name', preserved='zone_d d', other='zone z',
                           not_=_not, residual='')),
        (f'sj_regions_{_kind}_zones', False, 'is',
         SJ_REGIONS.format(select='z.zone_id, z.name', preserved='zone z', other='zone_d d',
                           not_=_not, residual='')),
        (f'sj_regions_{_kind}_residual', False, 'is',
         SJ_REGIONS.format(select='z.zone_id, z.name', preserved='zone z', other='zone_d d',
                           not_=_not, residual=' AND 2 < d.zone_id')),
        (f'sj_regions_{_kind}_repeated', False, 'isi',
         SJ_REGIONS.format(select='z.zone_id, z.name, t.passengers',
                           preserved='zone z CROSS JOIN trip t',
                           other='zone_d d', not_=_not, residual='')
         .replace(f' WHERE {_not}EXISTS', f' WHERE t.id IN (1000,1002) AND {_not}EXISTS', 1)),
    ]

# The exact-envelope refusal and a successful match arrive in different chunks;
# only result-dependent errors may survive the SEMI/ANTI decision.
_FAR = 2.0 ** 700
SEMI_TABLES = [
    ('sj_far', [('id', 'bigint NOT NULL', 'i'), ('g', 'geometry', 'g')],
     [(42, line((_FAR, _FAR), (1, 1), (-1, 1), (-1, 3), (_FAR, _FAR), (1, 3), (-1, 3))),
      (43, None)]),
    ('sj_near', [('id', 'bigint NOT NULL', 'i'), ('g', 'geometry', 'g')],
     [(1, line((-_FAR, _FAR), *[(4 * i / 40, 3.5 if i % 2 else 0.5) for i in range(41)])),
      (2, line((-2, 1), (-1, 1)))]),
]
CASES += [(f'sj_regions_{kind}_refused', False, 'i',
           f'SELECT l.id FROM sj_far l WHERE {not_}EXISTS '
           '(SELECT 1 FROM sj_near r WHERE ST_Intersects(l.g, r.g))')
          for kind, not_ in (('semi', ''), ('anti', 'NOT '))]
# sj_far with its LineString row repeated: three preserved rows, so both
# sj_near rows in one chunk probe them as pairs until the refusal sends the
# chunk to first match; each repetition is kept or dropped once.
CASES += [(f'sj_regions_{kind}_refused_repeated', False, 'i',
           'SELECT l.id FROM (SELECT * FROM sj_far UNION ALL SELECT * FROM sj_far WHERE id = 42) l '
           f'WHERE {not_}EXISTS (SELECT 1 FROM sj_near r WHERE ST_Intersects(l.g, r.g))')
          for kind, not_ in (('semi', ''), ('anti', 'NOT '))]
