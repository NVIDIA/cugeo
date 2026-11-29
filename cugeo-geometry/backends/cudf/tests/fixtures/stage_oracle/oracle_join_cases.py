# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from oracle_cases import *  # noqa: F401,F403
from oracle_pair_cases import EMPTY_PT, pt

LJ_Q10 = """
        SELECT z.zone_id, z.name COLLATE "C", {avg_ride}, count(t.id), count(*), avg(t.fare),
               sum(t.passengers), max(t.fare)
        FROM zone z LEFT JOIN trip t ON ST_Within(t.pickup, z.boundary) AND {on}
        GROUP BY z.zone_id, z.name ORDER BY z.zone_id"""
LJ_AVG_RIDE = EPOCH.format('avg(t.dropoff_ts - t.pickup_ts)')
LJ_MONTH = EPOCH.format("date_trunc('month', t.pickup_ts)")
CASES += [
    ('lj_q10', True, 'isuiinid', LJ_Q10.format(avg_ride=LJ_AVG_RIDE, on='t.id < 1012')),
    ('lj_residual_region', True, 'isuiinid', LJ_Q10.format(avg_ride=LJ_AVG_RIDE,
                                                          on='z.zone_id <> 1')),
    ('lj_residual_none', True, 'isuiinid', LJ_Q10.format(avg_ride=LJ_AVG_RIDE,
                                                        on='t.passengers > 100')),
    ('lj_empty_points', True, 'isuiinid', LJ_Q10.format(avg_ride=LJ_AVG_RIDE, on='t.id < 0')),
    ('lj_null_region', True, 'iii', """
        SELECT z.zone_id, count(*), count(t.id)
        FROM zone_n z LEFT JOIN trip t ON ST_Within(t.pickup, z.boundary)
        GROUP BY z.zone_id ORDER BY z.zone_id"""),
    ('lj_dwithin', True, 'iii', """
        SELECT z.zone_id, count(*), count(t.id)
        FROM zone z LEFT JOIN trip t ON ST_DWithin(z.boundary, t.pickup, 0.25) AND t.id < 1010
        GROUP BY z.zone_id ORDER BY z.zone_id"""),
    ('lj_anti', False, 'i', """
        SELECT z.zone_id FROM zone z LEFT JOIN trip t
        ON ST_Within(t.pickup, z.boundary) AND t.id < 1012 WHERE t.id IS NULL"""),
    ('lj_anti_count', False, 'i', """
        SELECT count(*) FROM zone z LEFT JOIN trip t
        ON ST_Within(t.pickup, z.boundary) AND t.id < 1006 WHERE t.id IS NULL"""),
    ('lj_point_groups', False, 'isiiii', """
        SELECT z.zone_id, z.name COLLATE "C", count(*), count(t.id), count(z.zone_id),
               sum(t.passengers)
        FROM trip t LEFT JOIN zone z ON ST_Within(t.pickup, z.boundary)
        GROUP BY z.zone_id, z.name"""),
    ('lj_point_pairs', False, 'ii', """
        SELECT t.id, z.zone_id FROM trip t LEFT JOIN zone z
        ON ST_Within(t.pickup, z.boundary) AND z.zone_id <> 5"""),
    ('lj_null_key', False, 'iii', """
        SELECT t.passengers, count(*), count(t.id)
        FROM zone z LEFT JOIN trip t ON ST_Within(t.pickup, z.boundary) AND t.id < 1012
        GROUP BY t.passengers"""),
    ('lj_minmax', True, 'isttsd', f"""
        SELECT z.zone_id, z.name COLLATE "C", {EPOCH.format('min(t.pickup_ts)')},
               {EPOCH.format('max(t.pickup_ts)')}, min(t.vendor COLLATE "C"), max(t.fare)
        FROM trip t JOIN zone z ON ST_Within(t.pickup, z.boundary)
        GROUP BY z.zone_id, z.name ORDER BY z.zone_id"""),
    ('lj_minmax_left', True, 'isttsd', f"""
        SELECT z.zone_id, z.name COLLATE "C", {EPOCH.format('min(t.pickup_ts)')},
               {EPOCH.format('max(t.pickup_ts)')}, min(t.vendor COLLATE "C"), max(t.fare)
        FROM zone z LEFT JOIN trip t ON ST_Within(t.pickup, z.boundary) AND t.id < 1012
        GROUP BY z.zone_id, z.name ORDER BY z.zone_id"""),
    ('lj_month', True, 'sti', f"""
        SELECT z.name COLLATE "C", {LJ_MONTH}, count(*)
        FROM trip t JOIN zone z ON ST_Within(t.pickup, z.boundary)
        WHERE z.name IN ('dup', 'hole') GROUP BY 1, 2 ORDER BY 1, 2"""),
    ('lj_month_left', True, 'stii', f"""
        SELECT z.name COLLATE "C", {LJ_MONTH}, count(*), count(t.id)
        FROM zone z LEFT JOIN trip t ON ST_Within(t.pickup, z.boundary) AND t.id < 1010
        GROUP BY 1, 2 ORDER BY 1, 2"""),
    ('lj_chain_point_left', False, 'iii', """
        SELECT zp.zone_id, zd.zone_id, count(*) FROM trip t
        JOIN zone zp ON ST_Within(t.pickup, zp.boundary)
        LEFT JOIN zone zd ON ST_Within(t.dropoff, zd.boundary) GROUP BY 1, 2"""),
    ('lj_chain_both', False, 'iiii', """
        SELECT z.zone_id, zd.zone_id, count(*), count(t.id)
        FROM zone z LEFT JOIN trip t ON ST_Within(t.pickup, z.boundary) AND t.id < 1012
        LEFT JOIN zone zd ON ST_Within(t.dropoff, zd.boundary) GROUP BY 1, 2"""),
    ('lj_chain_region_left', False, 'iii', """
        SELECT zd.zone_id, count(*), count(j.id) FROM zone zd LEFT JOIN
        (SELECT t.* FROM trip t JOIN zone zp ON ST_Within(t.pickup, zp.boundary)
         WHERE zp.zone_id = 5) j ON ST_Within(j.dropoff, zd.boundary) GROUP BY 1"""),
    ('lj_repeated_region', False, 'ii', """
        SELECT count(*), count(t2.id) FROM
        (SELECT z.* FROM zone z JOIN trip t ON ST_Within(t.pickup, z.boundary)) r
        LEFT JOIN trip t2 ON ST_Intersects(t2.pickup, r.boundary) AND t2.id < 1003"""),
]

DUAL_Q11 = """
        SELECT count(*) FROM {t}
        JOIN {zp} ON ST_Within(t.pickup, zp.boundary)
        JOIN {zd} ON ST_Within(t.dropoff, zd.boundary) WHERE zp.zone_id {op} zd.zone_id"""
CASES += [
    ('dual_q11_same_zone', False, 'i', DUAL_Q11.format(
        t='trip t', zp='zone zp', zd='zone zd', op='=')),
    ('dual_q11_null_zone', False, 'i', DUAL_Q11.format(
        t='trip t', zp='zone_n zp', zd='zone_n zd', op='<>')),
    ('dual_q11_keyed_zone', False, 'i', DUAL_Q11.format(
        t='trip t', zp='zone_k zp', zd='zone_k zd', op='<>')),
    ('dual_q11_trip_filter', False, 'i', DUAL_Q11.format(
        t='(SELECT * FROM trip WHERE id < 1030) t', zp='zone zp', zd='zone zd', op='<>')),
    ('dual_q11_zone_filter', False, 'i', DUAL_Q11.format(
        t='trip t', zp='zone zp', zd="(SELECT * FROM zone WHERE name <> 'Z1') zd", op='<>')),
]

GRA_AGGS = ('count(*), count(t.id), count(t.fare), sum(t.passengers), sum(t.fare), '
            'avg(t.fare), ' + EPOCH.format('avg(t.dropoff_ts - t.pickup_ts)'))
GRA_TYPES = 'iiiinnu'
GRA = "SELECT z.zone_id, " + GRA_AGGS + " FROM {t} JOIN {z} ON {on} GROUP BY z.zone_id"
GRA_NAMED = ('SELECT z.zone_id, z.name COLLATE "C", ' + GRA_AGGS +
             ' FROM {z} {kind} JOIN {t} ON {on} GROUP BY z.zone_id, z.name')
GRA_WITHIN = 'ST_Within(t.pickup, z.boundary)'
CASES += [
    ('gra_within', False, 'i' + GRA_TYPES, GRA.format(t='trip t', z='zone z', on=GRA_WITHIN)),
    ('gra_contains', False, 'i' + GRA_TYPES, GRA.format(
        t='zone z', z='trip t', on='ST_Contains(z.boundary, t.pickup)')),
    ('gra_intersects', False, 'i' + GRA_TYPES, GRA.format(
        t='trip t', z='zone z', on='ST_Intersects(t.pickup, z.boundary)')),
    ('gra_intersects_rp', False, 'i' + GRA_TYPES, GRA.format(
        t='zone z', z='trip t', on='ST_Intersects(z.boundary, t.pickup)')),
    ('gra_covers', False, 'i' + GRA_TYPES, GRA.format(
        t='zone z', z='trip t', on='ST_Covers(z.boundary, t.pickup)')),
    ('gra_covered_by', False, 'i' + GRA_TYPES, GRA.format(
        t='trip t', z='zone z', on='ST_CoveredBy(t.pickup, z.boundary)')),
    ('gra_dwithin', False, 'i' + GRA_TYPES, GRA.format(
        t='trip t', z='zone z', on='ST_DWithin(t.pickup, z.boundary, 0.5)')),
    ('gra_dwithin_rp', False, 'i' + GRA_TYPES, GRA.format(
        t='zone z', z='trip t', on='ST_DWithin(z.boundary, t.pickup, 1.25)')),
    ('gra_q10', True, 'is' + GRA_TYPES, GRA_NAMED.format(
        z='zone z', kind='LEFT', t='trip t', on=GRA_WITHIN) + ' ORDER BY z.zone_id'),
    ('gra_q10_sparse', True, 'is' + GRA_TYPES, GRA_NAMED.format(
        z='zone z', kind='LEFT', t='(SELECT * FROM trip WHERE passengers > 2) t',
        on=GRA_WITHIN) + ' ORDER BY z.zone_id'),
    ('gra_q10_empty', True, 'is' + GRA_TYPES, GRA_NAMED.format(
        z='zone z', kind='LEFT', t='(SELECT * FROM trip WHERE id < 0) t',
        on=GRA_WITHIN) + ' ORDER BY z.zone_id'),
    ('gra_q10_null_region', True, 'is' + GRA_TYPES, GRA_NAMED.format(
        z='zone_n z', kind='LEFT', t='trip t', on=GRA_WITHIN) + ' ORDER BY z.zone_id'),
    ('gra_null_region', False, 'is' + GRA_TYPES, GRA_NAMED.format(
        z='zone_n z', kind='', t='trip t', on=GRA_WITHIN)),
    ('gra_q6', False, 'is' + GRA_TYPES, GRA_NAMED.format(
        z=f"(SELECT * FROM zone WHERE ST_Intersects(ST_GeomFromText('{Q3_POLYGON_WKT}'), "
          "boundary)) z", kind='', t='trip t', on=GRA_WITHIN)),
    ('gra_q4', True, 'isi', """
        SELECT z.zone_id, z.name COLLATE "C", count(*) FROM zone z
        JOIN (SELECT pickup FROM trip ORDER BY tip DESC, id LIMIT 20) t
        ON ST_Within(t.pickup, z.boundary)
        GROUP BY z.zone_id, z.name ORDER BY 3 DESC, 1"""),
    ('gra_q8', True, 'isi', """
        SELECT z.zone_id, z.name COLLATE "C", count(*) FROM trip t JOIN zone z
        ON ST_DWithin(t.pickup, z.boundary, 0.5)
        GROUP BY z.zone_id, z.name ORDER BY 3 DESC, 1 LIMIT 3"""),
    ('gra_dup_names', False, 's' + GRA_TYPES,
     'SELECT z.name COLLATE "C", ' + GRA_AGGS +
     ' FROM trip t JOIN zone z ON ' + GRA_WITHIN + ' GROUP BY z.name'),
    ('gra_dup_names_left', False, 's' + GRA_TYPES,
     'SELECT z.name COLLATE "C", ' + GRA_AGGS +
     ' FROM zone z LEFT JOIN trip t ON ' + GRA_WITHIN + ' GROUP BY z.name'),
    ('gra_keyed', False, 'is' + GRA_TYPES, GRA_NAMED.format(
        z='zone_k z', kind='', t='trip t', on=GRA_WITHIN)),
    ('gra_keyed_left', False, 'is' + GRA_TYPES, GRA_NAMED.format(
        z='zone_k z', kind='LEFT', t='trip t', on=GRA_WITHIN)),
    ('gra_big_sum', False, 'iin', """
        SELECT z.zone_id, count(*), sum(t.big) FROM trip t JOIN zone z
        ON ST_Intersects(t.pickup, z.boundary) GROUP BY z.zone_id"""),
    ('gra_float_avg', False, 'iiff', """
        SELECT z.zone_id, count(*), avg(t.tip), sum(t.tip) FROM trip t JOIN zone z
        ON ST_Within(t.pickup, z.boundary) GROUP BY z.zone_id"""),
    ('gra_float_avg_left', False, 'iiff', """
        SELECT z.zone_id, count(*), avg(t.tip), sum(t.tip) FROM zone z LEFT JOIN trip t
        ON ST_Within(t.pickup, z.boundary) GROUP BY z.zone_id"""),
    ('gra_keyless_left', True, GRA_TYPES,
     'SELECT ' + GRA_AGGS + ' FROM zone z LEFT JOIN trip t ON ' + GRA_WITHIN),
]

# One fused frame (or LEFT seeds alone) whose region rows repeat a key: both
# 'dup' zones matched under Intersects / DWithin, grouped by name, INNER and
# LEFT; keyless INNER (every region row one group); an empty Point side under
# LEFT, grouped by name, over the prefiltered zones, and keyless; and a
# keyless INNER COUNT(*) alone.
GRA_EMPTY_TRIPS = '(SELECT * FROM trip WHERE id < 0) t'
GRA_Q6_ZONES = (f"(SELECT * FROM zone WHERE ST_Intersects(ST_GeomFromText('{Q3_POLYGON_WKT}'), "
                "boundary)) z")
GRA_BY_NAME = ('SELECT z.name COLLATE "C", ' + GRA_AGGS +
               ' FROM {z} {kind} JOIN {t} ON {on} GROUP BY z.name')
CASES += [
    ('gra_dup_names_intersects', False, 's' + GRA_TYPES, GRA_BY_NAME.format(
        z='zone z', kind='', t='trip t', on='ST_Intersects(t.pickup, z.boundary)')),
    ('gra_dup_names_intersects_left', False, 's' + GRA_TYPES, GRA_BY_NAME.format(
        z='zone z', kind='LEFT', t='trip t', on='ST_Intersects(t.pickup, z.boundary)')),
    ('gra_dup_names_dwithin', False, 's' + GRA_TYPES, GRA_BY_NAME.format(
        z='zone z', kind='', t='trip t', on='ST_DWithin(t.pickup, z.boundary, 0.5)')),
    ('gra_dup_names_dwithin_left', False, 's' + GRA_TYPES, GRA_BY_NAME.format(
        z='zone z', kind='LEFT', t='trip t', on='ST_DWithin(t.pickup, z.boundary, 0.5)')),
    ('gra_dup_names_left_empty', False, 's' + GRA_TYPES, GRA_BY_NAME.format(
        z='zone z', kind='LEFT', t=GRA_EMPTY_TRIPS, on=GRA_WITHIN)),
    ('gra_dup_names_prefilter_left_empty', False, 's' + GRA_TYPES, GRA_BY_NAME.format(
        z=GRA_Q6_ZONES, kind='LEFT', t=GRA_EMPTY_TRIPS, on=GRA_WITHIN)),
    ('gra_keyless', True, GRA_TYPES,
     'SELECT ' + GRA_AGGS + ' FROM trip t JOIN zone z ON ' + GRA_WITHIN),
    ('gra_keyless_intersects', True, GRA_TYPES,
     'SELECT ' + GRA_AGGS + ' FROM trip t JOIN zone z ON ST_Intersects(t.pickup, z.boundary)'),
    ('gra_keyless_left_empty', True, GRA_TYPES,
     'SELECT ' + GRA_AGGS + ' FROM zone z LEFT JOIN ' + GRA_EMPTY_TRIPS + ' ON ' + GRA_WITHIN),
    ('gra_keyless_count', True, 'i',
     'SELECT count(*) FROM trip t JOIN zone z ON ' + GRA_WITHIN),
]

AVG_BIG = "SELECT vendor, avg(big) AS a FROM trip {where}GROUP BY vendor ORDER BY {order}"
CASES += [
    ('text_sort_desc_nulls_first', True, 'is', """
        SELECT id, vendor FROM trip ORDER BY vendor COLLATE "C" DESC NULLS FIRST, id"""),
    ('text_top_k_asc', True, 'is', """
        SELECT id, vendor FROM trip ORDER BY vendor COLLATE "C", id DESC LIMIT 20"""),
    ('numeric_sort_tie', True, 'sn', AVG_BIG.format(
        where='WHERE vendor IS NOT NULL ', order='a, vendor COLLATE "C"')),
    ('numeric_sort_tie_desc', True, 'sn', AVG_BIG.format(
        where='WHERE vendor IS NOT NULL ',
        order='a DESC NULLS FIRST, vendor COLLATE "C" DESC')),
    ('numeric_top_k_tie', True, 'sn', AVG_BIG.format(
        where='WHERE vendor IS NOT NULL ', order='a, vendor COLLATE "C" LIMIT 2')),
    ('numeric_sort_wide', True, 'sn', AVG_BIG.format(
        where='', order='a, vendor COLLATE "C"')),
    ('geometry_sort', True, 'i', """
        SELECT id FROM trip ORDER BY pickup, id"""),
    ('geometry_top_k', True, 'i', """
        SELECT id FROM trip ORDER BY pickup, id LIMIT 20"""),
]

CR_CHAIN = """
        SELECT count(*) FROM {t}
        JOIN zone zp ON ST_Within(t.pickup, zp.boundary)
        JOIN {zd} zd ON {second} WHERE {where}"""
CR_WITHIN = 'ST_Within(t.dropoff, zd.boundary)'
CR_TRIPS = ('(SELECT * FROM trip WHERE id IN (1001, 1002, 1007, 1010, 1013, 1016, 1017, '
            '1020, 1022, 1028, 1029, 1033, 1037, 1043)) t')
CASES += [
    ('cr_same_zone', False, 'i', CR_CHAIN.format(
        t='trip t', zd='zone', second=CR_WITHIN, where='zp.zone_id = zd.zone_id')),
    ('cr_text_keys', False, 'i', CR_CHAIN.format(
        t='trip t', zd='zone', second=CR_WITHIN, where='zp.name <> zd.name')),
    ('cr_null_keys', False, 'i', CR_CHAIN.format(
        t='trip t', zd='zone', second=CR_WITHIN, where='zd.name <> t.vendor')),
    ('cr_zone_n', False, 'i', CR_CHAIN.format(
        t='trip t', zd='zone_n', second=CR_WITHIN, where='zp.zone_id <> zd.zone_id')),
    ('cr_filtered', False, 'i', CR_CHAIN.format(
        t=CR_TRIPS, zd='zone', second=CR_WITHIN, where='zp.zone_id <> zd.zone_id')),
    ('cr_dwithin', False, 'i', CR_CHAIN.format(
        t='trip t', zd='zone', second='ST_DWithin(t.dropoff, zd.boundary, 0.75)',
        where='zp.zone_id <> zd.zone_id')),
]

# Over tied zone_d distances, retain only columns independent of tie selection.
KNN = """
        SELECT {cols} FROM {t} CROSS JOIN LATERAL (
          SELECT z.zone_id, z.name, ST_Distance({q}, z.boundary) AS d FROM {z} z
          WHERE z.boundary IS NOT NULL AND NOT ST_IsEmpty(z.boundary)
          ORDER BY d LIMIT {k}) n
        WHERE {q} IS NOT NULL AND NOT ST_IsEmpty({q}){where}{tail}"""

def knn(cols, k, z='zone_d', t='trip t', q='t.pickup', where='', tail=''):
    return KNN.format(cols=cols, k=k, z=z, t=t, q=q, where=where, tail=tail)

CASES += [
    ('knn_ties_k1', True, 'if', knn('t.id, n.d', 1, tail=' ORDER BY 1, 2')),
    ('knn_ties_k2', True, 'if', knn('t.id, n.d', 2, tail=' ORDER BY 1, 2')),
    ('knn_ties_k3', True, 'if', knn('t.id, n.d', 3, tail=' ORDER BY 1, 2')),
    # k above the five eligible targets: every eligible target.
    ('knn_ties_all', True, 'iif', knn('t.id, n.zone_id, n.d', 10, tail=' ORDER BY 1, 2')),
    # Q12 shape: AVG of the k nearest distances per query, top 5.
    ('knn_ties_q12', True, 'if', knn('t.id, avg(n.d)', 3,
                                     tail=' GROUP BY t.id ORDER BY 2 DESC, 1 LIMIT 5')),
    # A FILTER on the distance over the pairs.
    ('knn_ties_near', True, 'if', knn('t.id, n.d', 3, where=' AND n.d <= 2.5',
                                      tail=' ORDER BY 1, 2')),
    # Target keys over zone_g.
    ('knn_general_by_target', True, 'iif', knn(
        'n.zone_id, count(*), avg(n.d)', 2, z='zone_g', tail=' GROUP BY 1 ORDER BY 1')),
    ('knn_general_1nn_filtered', True, 'iif', knn(
        't.id, n.zone_id, n.d', 1, z='(SELECT * FROM zone_g WHERE zone_id <> 4)',
        t='(SELECT * FROM trip WHERE passengers >= 3) t', tail=' ORDER BY 1')),
    ('knn_general_cross_filter', False, 'ii', knn(
        'n.zone_id, count(*)', 3, z='zone_g', where=' AND n.zone_id < t.passengers',
        tail=' GROUP BY 1')),
    # The query side is a join's pairs (a trip once per pickup zone).
    ('knn_general_pairs_query', True, 'iii', knn(
        'zp.zone_id, n.zone_id, count(*)', 1, z='zone_g',
        t='trip t JOIN zone zp ON ST_Within(t.pickup, zp.boundary)', q='t.dropoff',
        tail=' GROUP BY 1, 2 ORDER BY 1, 2')),
    # The target side repeats a zone once per nearby dropoff (a breaker over a
    # join's pairs): repeated target rows are distinct targets.
    ('knn_repeated_targets', True, 'if', knn(
        't.id, n.d', 4,
        z="""(SELECT g.zone_id, g.name, g.boundary FROM zone_g g
              JOIN trip r ON ST_DWithin(r.dropoff, g.boundary, 0.5))""",
        tail=' ORDER BY 1, 2')),
    # k far above the five targets (the SQL int4 maximum): every target.
    ('knn_general_k_max', True, 'iif', knn('t.id, n.zone_id, n.d', 2147483647, z='zone_g',
                                           tail=' ORDER BY 1, 3')),
    # A zero-or-one side: the first trip (trip rows are in id order) as the
    # query side, the first zone_g row as the target side.
    ('knn_general_limit1_query', True, 'iif', knn(
        't.id, n.zone_id, n.d', 3, z='zone_g',
        t='(SELECT * FROM trip ORDER BY id LIMIT 1) t', tail=' ORDER BY 3')),
    ('knn_general_limit1_target', True, 'iif', knn(
        't.id, n.zone_id, n.d', 3, z='(SELECT * FROM zone_g ORDER BY zone_id LIMIT 1)',
        tail=' ORDER BY 1')),
    # An empty side (LIMIT 0) on either side pairs nothing.
    ('knn_general_limit0_query', True, 'iif', knn(
        't.id, n.zone_id, n.d', 3, z='zone_g',
        t='(SELECT * FROM trip ORDER BY id LIMIT 0) t', tail=' ORDER BY 3')),
    ('knn_general_limit0_target', True, 'iif', knn(
        't.id, n.zone_id, n.d', 3, z='(SELECT * FROM zone_g ORDER BY zone_id LIMIT 0)',
        tail=' ORDER BY 1')),
    # Emission order (no SORT after the join): query frame-row order, then
    # distance. The query side is sorted (a reordered frame), or is a sorted
    # join's pairs (a trip's dropoff once per pickup zone: repeated Points).
    ('knn_general_order_sorted', True, 'iif', knn(
        't.id, n.zone_id, n.d', 2, z='zone_g',
        tail=' ORDER BY t.passengers DESC NULLS FIRST, t.id, n.d')),
    ('knn_general_order_repeated', True, 'iiif', knn(
        'zp.zone_id, t.id, n.zone_id, n.d', 2, z='zone_g',
        t='trip t JOIN zone zp ON ST_Within(t.pickup, zp.boundary)', q='t.dropoff',
        tail=' ORDER BY 1, 2, 4')),
    # Targets with a hole (zone 5: a shell with a hole around the lattice
    # centre): a Point in the hole is at the hole ring's distance.
    ('knn_hole_only', True, 'iif', knn('t.id, n.zone_id, n.d', 1,
                                       z='(SELECT * FROM zone WHERE zone_id = 5)',
                                       tail=' ORDER BY 1')),
    ('knn_hole_zones_k2', True, 'if', knn('t.id, n.d', 2, z='zone', tail=' ORDER BY 1, 2')),
    # A KNN_JOIN's pairs joined to their own GROUP BY: the chained join's
    # build side is complete only after a whole pass of the KNN root.
    ('knn_self_group', True, 'iin', 'WITH p AS (' + knn('t.id, n.zone_id', 2, z='zone_g') + """)
        SELECT p.zone_id, count(*), sum(g.c) FROM p
        JOIN (SELECT zone_id, count(*) AS c FROM p GROUP BY zone_id) g ON p.zone_id = g.zone_id
        GROUP BY p.zone_id ORDER BY 1"""),
    # A chained KNN_JOIN whose target side is its root join's own pairs: each
    # pair's dropoff against the zones repeated once per pair (tie-safe
    # columns only: repeated zones are equidistant targets).
    ('knn_self_targets', True, 'if', """
        WITH near AS (SELECT r.id, r.dropoff, g.zone_id, g.name, g.boundary FROM zone_g g
                      JOIN trip r ON ST_DWithin(r.dropoff, g.boundary, 0.5))""" +
     knn('q.id, n.d', 2, z='near', t='near q', q='q.dropoff', tail=' ORDER BY 1, 2')),
]

DATE_TRUNC_UNITS = ['microseconds', 'milliseconds', 'second', 'minute', 'hour', 'day',
                    'week', 'month', 'quarter', 'year', 'decade', 'century', 'millennium']
CASES += [
    (f'date_trunc_{unit}', True, 'itt', f"""
        SELECT id, {EPOCH.format(f"date_trunc('{unit}', pickup_ts)")},
               {EPOCH.format(f"date_trunc('{unit}', event_ms)")} FROM trip ORDER BY id""")
    for unit in DATE_TRUNC_UNITS
] + [
    ('date_trunc_week_group', False, 'ti', f"""
        SELECT {EPOCH.format("date_trunc('week', pickup_ts)")}, count(*) FROM trip GROUP BY 1"""),
]

# ORDERED AVG uses ord as input order; floating accumulation is non-associative.
# The final four rows overflow the sum or sum of squares (22003), so main cases
# exclude them with F8_OK.
F8_ROWS = [
    ('c', 1e16), ('k', 0.1), (None, 2.5), ('c', 1.0), ('k', 0.1), ('n', 1.0),
    ('c', -1e16), ('k', 0.1), ('z', -0.0), ('c', 1.0), ('k', 0.1), ('n', math.nan),
    ('c', 3.0), ('k', 0.1), (None, -7.25), ('i', math.inf), ('k', 0.1), ('i', 5.0),
    ('null', None), ('k', 0.1), ('c', 1e-3), ('k', 0.1), ('null', None), ('k', 0.1),
    ('c', -3.0), ('k', 0.1), ('ni', -math.inf), ('k', 1e-17), ('ni', math.inf),
    ('big', 1e308), ('big', 1e308), ('sq', 1e200), ('sq', -1e200),
]
F8_OK = 29
# `vend`: the build side of the equi-join cases: duplicate Text, Int32 and
# Int64 keys, NULL keys of each type, and a key no trip row has.
VEND = [
    dict(vendor='a', code=1, id64=1001, label='v1'),
    dict(vendor='b', code=2, id64=1002, label='v2'),
    dict(vendor='b', code=3, id64=None, label='v3'),
    dict(vendor=None, code=4, id64=1003, label='v4'),
    dict(vendor='\u00e4', code=None, id64=1003, label='v5'),
    dict(vendor='zz', code=6, id64=999, label='v6'),
    dict(vendor='c', code=2, id64=1047, label='v7'),
]
# `hp`: hull members: a square with an interior point, collinear points,
# duplicates only, one point, NULL-only and EMPTY-only groups, a mix of NULL,
# EMPTY and an edge point, two distinct points, a NULL group key.
EMPTY = 'EMPTY'
HULL_POINTS = [
    ('square', (0, 0)), ('square', (4, 0)), ('collinear', (0, 0)), ('square', (4, 3)),
    ('square', (0, 3)), ('square', (2, 1)), ('collinear', (1, 1)), ('collinear', (2, 2)),
    ('collinear', (5, 5)), ('dup', (1, 1)), ('dup', (1, 1)), ('dup', (1, 1)),
    ('single', (3, 4)), ('nulls', None), ('nulls', None), ('empty', EMPTY),
    ('mixed', None), ('mixed', EMPTY), ('mixed', (0, 0)), ('mixed', (2, 0)),
    ('mixed', (1, 2)), ('mixed', (1, 0)), (None, (0, 0)), (None, (1, 0)), (None, (0, 1)),
    ('dup2', (2, 2)), ('dup2', (3, 3)), ('dup2', (2, 2)),
    ('tri', (0, 0)), ('tri', (3, 0)), ('tri', (0, 3)), ('tri', (0, 0)), ('tri', (1.5, 1.5)),
]

def hull_wkb(point):
    if point is None:
        return None
    return wkb_empty_point() if point == EMPTY else wkb_point(*point)

F8_ORDERED = 'SELECT grp, avg(v ORDER BY ord) FROM f8 WHERE ord < {ok} GROUP BY grp'
EJ_PAIRS = 'SELECT t.id, v.label FROM trip t JOIN vend v ON {on}'
EJ_LEFT = 'SELECT t.id, v.label FROM trip t LEFT JOIN vend v ON {on}'
SJ2_SELF_GROUP = ('WITH j AS (SELECT z.zone_id FROM trip t '
                  'JOIN zone z ON ST_Within(t.pickup, z.boundary))')
HULL_AREA = 'ST_Area(ST_ConvexHull(ST_Collect({0})))'
CASES += [
    ('f8_ordered', False, 'sf', F8_ORDERED.format(ok=F8_OK)),
    ('f8_ordered_keyless', True, 'f', "SELECT avg(v ORDER BY ord) FROM f8 WHERE grp = 'c'"),
    ('f8_tolerance_keyless', True, 'f', "SELECT avg(v) FROM f8 WHERE grp = 'k'"),
    ('f8_overflow_sum', True, 'f', "SELECT avg(v ORDER BY ord) FROM f8 WHERE grp = 'big'"),
    ('f8_overflow_squares', True, 'f', "SELECT avg(v ORDER BY ord) FROM f8 WHERE grp = 'sq'"),
    ('ej_text', False, 'is', EJ_PAIRS.format(on='t.vendor = v.vendor')),
    ('ej_int32', False, 'is', EJ_PAIRS.format(on='t.passengers = v.code')),
    ('ej_int64', False, 'is', EJ_PAIRS.format(on='t.id = v.id64')),
    ('ej_two_keys', False, 'is', EJ_PAIRS.format(on='t.vendor = v.vendor AND t.passengers = v.code')),
    ('ej_residual', False, 'is', EJ_PAIRS.format(on='t.vendor = v.vendor AND t.passengers > v.code')),
    # No equality key: every pair, kept where the residuals are TRUE.
    ('ej_keyless', False, 'is', EJ_PAIRS.format(on='t.passengers > v.code')),
    ('ej_cross', False, 'is', 'SELECT t.id, v.label FROM trip t CROSS JOIN vend v'),
    ('ej_left_keyless', False, 'is', EJ_LEFT.format(on='t.passengers > v.code')),
    ('ej_left_vend_keyless', False, 'is',
     'SELECT t.id, v.label FROM vend v LEFT JOIN trip t ON t.passengers > v.code'),
    # LEFT equi-joins null-extend unmatched preserved rows (a residual
    # that fails leaves the row unmatched); IS NOT DISTINCT FROM keys match
    # NULL to NULL, alone or mixed with `=` keys.
    ('ej_left_text', False, 'is', EJ_LEFT.format(on='t.vendor = v.vendor')),
    ('ej_left_vend', False, 'is',
     'SELECT t.id, v.label FROM vend v LEFT JOIN trip t ON t.vendor = v.vendor'),
    ('ej_left_residual', False, 'is',
     EJ_LEFT.format(on='t.vendor = v.vendor AND t.passengers > v.code')),
    ('ej_ndf_text', False, 'is', EJ_PAIRS.format(on='t.vendor IS NOT DISTINCT FROM v.vendor')),
    ('ej_ndf_mixed', False, 'is',
     EJ_PAIRS.format(on='t.vendor IS NOT DISTINCT FROM v.vendor AND t.passengers = v.code')),
    ('ej_left_ndf', False, 'is',
     EJ_LEFT.format(on='t.passengers IS NOT DISTINCT FROM v.code AND t.vendor = v.vendor')),
    ('ej_left_aggregate', False, 'si', """
        SELECT v.label, count(*) FROM trip t LEFT JOIN vend v
        ON t.vendor IS NOT DISTINCT FROM v.vendor GROUP BY v.label"""),
    ('ej_aggregate', False, 'siid', """
        SELECT v.label, count(*), sum(t.passengers), max(t.fare)
        FROM trip t JOIN vend v ON t.vendor = v.vendor GROUP BY v.label"""),
    ('ej_chain', False, 'sii', """
        SELECT v.label, z.zone_id, count(*)
        FROM trip t JOIN vend v ON t.vendor = v.vendor
        JOIN zone z ON ST_Within(t.pickup, z.boundary) GROUP BY v.label, z.zone_id"""),
    # Grouped by a build-side key that two matching build rows share
    # (vendor 'b' at codes 2 and 3; code 2 also matches vendor 'c'), and a
    # NULL vendor: equal key values are one group whichever row they come from.
    ('ej_aggregate_build_key', False, 'sii', """
        SELECT v.vendor, count(*), sum(t.passengers)
        FROM trip t JOIN vend v ON t.passengers = v.code GROUP BY v.vendor"""),
    ('ej_top_k', True, 'is', EJ_PAIRS.format(on='t.passengers = v.code') +
     ' ORDER BY t.id DESC, v.label COLLATE "C" LIMIT 5'),
    # A join's PAIRS joined to their own GROUP BY: the chained join's build
    # side is complete only after a whole pass of the root join.
    ('ej_self_group', False, 'sin', """
        WITH p AS (SELECT v.label FROM trip t JOIN vend v ON t.vendor = v.vendor)
        SELECT p.label, count(*), sum(g.c) FROM p
        JOIN (SELECT label, count(*) AS c FROM p GROUP BY label) g ON p.label = g.label
        GROUP BY p.label"""),
    ('sj2_self_group', False, 'iin', SJ2_SELF_GROUP + """
        SELECT j.zone_id, count(*), sum(g.c) FROM j
        JOIN (SELECT zone_id, count(*) AS c FROM j GROUP BY zone_id) g ON j.zone_id = g.zone_id
        GROUP BY j.zone_id"""),
    # Twice: the second chained join waits for the first one's GROUP BY.
    ('sj2_self_group_twice', False, 'iin', SJ2_SELF_GROUP + """,
        k AS (SELECT j.zone_id FROM j
              JOIN (SELECT zone_id, count(*) AS c FROM j GROUP BY zone_id) g
              ON j.zone_id = g.zone_id)
        SELECT k.zone_id, count(*), sum(h.c) FROM k
        JOIN (SELECT zone_id, count(*) AS c FROM k GROUP BY zone_id) h ON k.zone_id = h.zone_id
        GROUP BY k.zone_id"""),
    ('hull_groups', True, 'sfii', f"""
        SELECT grp, {HULL_AREA.format('pt')}, count(*), count(pt) FROM hp
        GROUP BY grp ORDER BY grp COLLATE "C" NULLS FIRST"""),
    ('hull_having', True, 'sfi', f"""
        SELECT grp, {HULL_AREA.format('pt')}, count(*) FROM hp
        GROUP BY grp HAVING count(*) > 2 AND grp IS NOT NULL
        ORDER BY grp COLLATE "C" NULLS FIRST"""),
    ('hull_keyless', True, 'f', f"SELECT {HULL_AREA.format('pt')} FROM hp WHERE grp = 'square'"),
    ('hull_keyless_empty', True, 'f', f"SELECT {HULL_AREA.format('pt')} FROM hp WHERE grp = 'none'"),
    ('hull_keyless_having_none', True, 'f', f"""
        SELECT {HULL_AREA.format('pt')} FROM hp WHERE grp = 'square' HAVING count(*) > 100"""),
    ('hull_keyless_having_one', True, 'f', f"""
        SELECT {HULL_AREA.format('pt')} FROM hp WHERE grp = 'square' HAVING count(*) > 2"""),
    ('hull_trip', True, 'sfi', f"""
        SELECT t.vendor, {HULL_AREA.format('t.pickup')}, count(*) FROM trip t
        GROUP BY t.vendor ORDER BY t.vendor COLLATE "C" NULLS FIRST"""),
    ('hull_q5', True, 'sifi', f"""
        SELECT v.label, {LJ_MONTH}, {HULL_AREA.format('t.dropoff')}, count(*)
        FROM trip t JOIN vend v ON t.vendor = v.vendor
        GROUP BY v.label, date_trunc('month', t.pickup_ts)
        ORDER BY v.label COLLATE "C", date_trunc('month', t.pickup_ts)"""),
    # ej_aggregate_build_key's grouping, with the hull of the dropoffs.
    ('hull_build_key', True, 'sfi', f"""
        SELECT v.vendor, {HULL_AREA.format('t.dropoff')}, count(*)
        FROM trip t JOIN vend v ON t.passengers = v.code
        GROUP BY v.vendor ORDER BY v.vendor COLLATE "C" NULLS FIRST"""),
    # A TopK over a grouped aggregate (and over a grouped hull) of many small
    # groups (`rkey`: one row each but for keys 1, 2 and NULL), so a
    # partitioned finish hands the TopK many parts; the second key orders the
    # count and area ties.
    ('top_k_parts_aggregate', True, 'iii', """
        SELECT t.rkey, count(*), sum(t.passengers) FROM trip t GROUP BY t.rkey
        ORDER BY 2 DESC, 1 NULLS FIRST LIMIT 4"""),
    ('top_k_parts_hull', True, 'ifi', f"""
        SELECT t.rkey, {HULL_AREA.format('t.pickup')}, count(*) FROM trip t GROUP BY t.rkey
        ORDER BY 2 DESC NULLS LAST, 1 NULLS FIRST LIMIT 3"""),
]

HC_CUSTOMERS = [(1, 'ann'), (2, 'bob'), (3, 'bob'), (4, 'cy'), (2, 'bob'), (5, 'dee'),
                (6, None), (7, 'eve'), (None, 'nokey')]

def hq_trips():
    state = [20260929]

    def draw(n):
        state[0] = (state[0] * 1103515245 + 12345) % (1 << 31)
        return (state[0] >> 8) % n
    keys = [1, 2, 3, 4, 5, 6, None, 8]
    rows = []
    for _ in range(160):
        key = keys[draw(len(keys))]
        month, day = draw(6), draw(28)
        stamp = None if draw(17) == 0 else BASE_US + (month * 31 + day) * DAY_US
        kind = draw(23)
        point = None if kind == 0 else EMPTY if kind == 1 else (draw(80) / 4, draw(80) / 4)
        rows.append((key, stamp, point))
    return rows

HQ_TRIPS = hq_trips()
HQ_MONTH = "(extract(epoch FROM date_trunc('{}', t.pickup_ts)) * 1000000)::bigint"
HQ_HULL = HULL_AREA.format('t.dropoff')
HQ_JOIN = 'FROM hq t JOIN hc c ON t.custkey = c.custkey'

def hull_top_k(keys, group, having, order, limit, frm=HQ_JOIN):
    return (f'SELECT {keys}, {HQ_HULL}, count(*) {frm} GROUP BY {group} {having} '
            f'ORDER BY {order} LIMIT {limit}')

HQ5_KEYS = f"c.custkey, c.name, {HQ_MONTH.format('month')}"
HQ5_GROUP = "c.custkey, c.name, date_trunc('month', t.pickup_ts)"
CASES += [
    ('hq5', True, 'isifi', hull_top_k(HQ5_KEYS, HQ5_GROUP, 'HAVING count(*) > 2', '4 DESC, 1, 3', 8)),
    ('hq5_asc', True, 'isifi', hull_top_k(HQ5_KEYS, HQ5_GROUP, 'HAVING count(*) > 2',
                                          '4 ASC, 1, 3', 8)),
    ('hq5_no_month', True, 'isfi', hull_top_k('c.custkey, c.name', 'c.custkey, c.name',
                                              'HAVING count(*) > 2', '3 DESC, 1', 5)),
    ('hq5_having0', True, 'isifi', hull_top_k(HQ5_KEYS, HQ5_GROUP, 'HAVING count(*) > 0',
                                              '4 DESC, 1, 3', 10)),
    ('hq5_no_having', True, 'isifi', hull_top_k(HQ5_KEYS, HQ5_GROUP, '',
                                                '4 DESC NULLS LAST, 1, 3', 1000)),
    ('hq5_quarter_count', True, 'isifi', hull_top_k(
        f"c.custkey, c.name, {HQ_MONTH.format('quarter')}",
        "c.custkey, c.name, date_trunc('quarter', t.pickup_ts)", 'HAVING count(*) > 1',
        '5 DESC, 4 DESC, 1, 3', 6)),
    ('hq5_keyless', True, 'fi', f'SELECT {HQ_HULL}, count(*) {HQ_JOIN} HAVING count(*) > 2 '
                                'ORDER BY 1 LIMIT 1'),
    ('hq5_limit0', True, 'isifi', hull_top_k(HQ5_KEYS, HQ5_GROUP, 'HAVING count(*) > 2',
                                             '4 DESC, 1, 3', 0)),
    # The small trip/vend tables: an Int64 key computed from Int32 columns,
    # and a Text key (the generic EQUI_JOIN pages).
    ('hq_cast_key', True, 'sifi', hull_top_k(
        'v.label, v.code', 'v.label, v.code', 'HAVING count(*) > 1', '3 DESC, v.code, v.label COLLATE "C"',
        5, frm='FROM trip t JOIN vend v ON t.passengers::bigint = v.code::bigint')),
    ('hq_text_key', True, 'sifi', hull_top_k(
        f"v.label, {HQ_MONTH.format('year')}", "v.label, date_trunc('year', t.pickup_ts)",
        'HAVING count(*) > 1', '3 DESC, v.label COLLATE "C", 2', 4,
        frm='FROM trip t JOIN vend v ON t.vendor = v.vendor')),
    # No join: a Float64 and a year bucket as keys, COUNT(*) first.
    ('hq_tip_year', True, 'fifi', hull_top_k(
        f"t.tip, {HQ_MONTH.format('year')}", "t.tip, date_trunc('year', t.pickup_ts)",
        'HAVING count(*) >= 1', '4 DESC, 3 ASC NULLS FIRST, 1 NULLS FIRST, 2 NULLS FIRST', 6,
        frm='FROM trip t')),
]

# ORDER BY inside AVG must match query-row then distance delivery order;
# changing that order changes the accumulated bits.
KNN_ORDERED_TARGET = 'n.zone_id, avg(n.d ORDER BY t.id{desc}, n.d{desc})'
CASES += [
    ('knn_ordered_avg_query', True, 'if', knn(
        't.id, avg(n.d ORDER BY n.d)', 3, z='zone_g', tail=' GROUP BY t.id ORDER BY 1')),
    ('knn_ordered_avg_query_ties', True, 'if', knn(
        't.id, avg(n.d ORDER BY n.d)', 3, tail=' GROUP BY t.id ORDER BY 1')),
    ('knn_ordered_avg_target', True, 'if', knn(
        KNN_ORDERED_TARGET.format(desc=''), 3, z='zone_g', tail=' GROUP BY 1 ORDER BY 1')),
]

# Order-dependent ORDERED cases (the fold order is the only difference
# between each pair of SQL texts below, and verify_order_sensitive checks
# that it changes the bits):
# - tied targets: every eligible zone_d target per query row (k above the
#   five eligible, so no k-th place tie), averaging `w`, which differs
#   between tied targets; native breaks distance ties by target geometry row,
#   which is zone_id order whether or not the target frame is sorted;
# - chained KNN: the query side is an upstream KNN_JOIN's pairs (each trip's
#   dropoff once per pickup neighbour); grouped by the upstream target, so a
#   group folds across query rows, upstream pairs and downstream pairs;
# - SORT, TOP_K and LIMIT outputs, whose order is their keys' (or a prefix
#   of the source order).
# A non-unique query key (the vendor) keeps the TOLERANCE contract: grouped
# by it, PostgreSQL's plan (Sort + GroupAggregate) folds in no fixed order.
KNN_W = KNN.replace('SELECT z.zone_id, z.name,', 'SELECT z.zone_id, z.name, z.w,')
KNN_TIE_WEIGHTS = KNN_W.format(cols='t.id, avg(n.w ORDER BY n.d, n.zone_id{desc})', k=10,
                               z='zone_d', t='trip t', q='t.pickup', where='',
                               tail=' GROUP BY t.id ORDER BY 1')
KNN_CHAIN = """
        SELECT n1.zone_id, avg(n2.d ORDER BY t.id{desc}, n1.d{desc}, n2.d{desc})
        FROM trip t CROSS JOIN LATERAL (
          SELECT z.zone_id, ST_Distance(t.pickup, z.boundary) AS d FROM zone_g z
          ORDER BY d LIMIT 2) n1 CROSS JOIN LATERAL (
          SELECT z.zone_id, ST_Distance(t.dropoff, z.boundary) AS d FROM zone_g z
          ORDER BY d LIMIT 2) n2
        WHERE t.pickup IS NOT NULL AND NOT ST_IsEmpty(t.pickup)
          AND t.dropoff IS NOT NULL AND NOT ST_IsEmpty(t.dropoff)
        GROUP BY 1 ORDER BY 1"""
F8_SORTED = ('SELECT grp, avg(v ORDER BY ord{desc}) FROM f8 WHERE ord < {ok} GROUP BY grp')
F8_TOP = ('SELECT grp, avg(v ORDER BY ord{desc}) FROM (SELECT * FROM f8 WHERE ord < {ok} '
          'ORDER BY ord{desc} LIMIT 20) s GROUP BY grp')
ORDER_SENSITIVE = [
    ('knn_ordered_avg_tie_weights', KNN_TIE_WEIGHTS.format(desc=''),
     KNN_TIE_WEIGHTS.format(desc=' DESC')),
    ('knn_ordered_avg_chained', KNN_CHAIN.format(desc=''), KNN_CHAIN.format(desc=' DESC')),
    ('f8_ordered_sorted', F8_SORTED.format(desc=' DESC', ok=F8_OK),
     F8_SORTED.format(desc='', ok=F8_OK)),
    ('f8_ordered_top_k', F8_TOP.format(desc=' DESC', ok=F8_OK), F8_TOP.format(desc='', ok=F8_OK)),
]
CASES += [
    ('knn_ordered_avg_tie_weights', True, 'if', ORDER_SENSITIVE[0][1]),
    ('knn_ordered_avg_chained', True, 'if', ORDER_SENSITIVE[1][1]),
    ('f8_ordered_sorted', False, 'sf', ORDER_SENSITIVE[2][1]),
    ('f8_ordered_top_k', False, 'sf', ORDER_SENSITIVE[3][1]),
    ('f8_ordered_limit', False, 'sf', F8_TOP.format(desc='', ok=F8_OK)),
    ('knn_tolerance_avg_vendor', True, 'sf', knn(
        't.vendor, avg(n.d)', 3, z='zone_g',
        tail=' GROUP BY t.vendor ORDER BY t.vendor COLLATE "C" NULLS FIRST')),
]

# KNN_JOIN under CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST: PostgreSQL's LATERAL
# `ORDER BY query <-> target LIMIT k` without the eligibility filter. A
# distance with a NULL or EMPTY operand, or not below the binary32 maximum,
# is NULL and ranks after every distance, so a query with fewer than k
# eligible zone_r targets also takes NULL or EMPTY ones and then the two
# beyond FLT_MAX, and a NULL or EMPTY query takes any k targets; which NULL-distance
# targets fill the places is unspecified, so only (query, distance) and
# query-side values are kept. The trip rows are in id order: (t.id, n.d) is
# the emission order. The fill average groups across query rows and folds
# coalesce(d, 0.1), a value of every pair, so it depends on each query's
# NULL-distance pairs following its own (verify_order_sensitive checks
# that the fold with every query's eligible pairs first changes the bits).
KNN_RANKED = """
        SELECT {cols} FROM trip t CROSS JOIN LATERAL (
          SELECT z.zone_id, ST_Distance(t.pickup, z.boundary) AS d FROM zone_r z
          ORDER BY t.pickup <-> z.boundary LIMIT {k}) n{tail}"""
KNN_RANKED_FILL = KNN_RANKED.format(
    cols='t.passengers, avg(coalesce(n.d, 0.1) ORDER BY {order})', k=6,
    tail=' GROUP BY 1 ORDER BY 1 NULLS FIRST')
ORDER_SENSITIVE += [
    ('knn_ranked_avg_fill', KNN_RANKED_FILL.format(order='t.id, n.d'),
     KNN_RANKED_FILL.format(order='n.d IS NULL, t.id, n.d')),
]
CASES += [
    (f'knn_ranked_ties_k{k}', True, 'if',
     KNN_RANKED.format(cols='t.id, n.d', k=k, tail=' ORDER BY t.id, n.d'))
    for k in (3, 6, 10)
] + [
    ('knn_ranked_avg_query', True, 'if', KNN_RANKED.format(
        cols='t.id, avg(n.d ORDER BY n.d)', k=6, tail=' GROUP BY t.id ORDER BY 1')),
    ('knn_ranked_avg_fill', True, 'if', ORDER_SENSITIVE[-1][1]),
]

# ORDERED Float8 AVG of values that cancel: -1e16, 1 or 1e16 by the
# passengers (NULL: 1e16) plus d, so a group's sum swings across 1e16 in
# magnitude and keeps only part of each distance (verify_order_sensitive checks that the reversed fold changes the
# bits). Over zone_g (no distance ties) the emission order is (t.id, n.d).
# Grouped by the vendor (NULL keys; groups recur across pages and chunks),
# by the target (groups recur across query rows) and by the query row (each
# page's groups are new).
KNN_CANCEL = ('CASE WHEN t.passengers::bigint < 3 THEN -1e16::float8 ELSE CASE WHEN '
              't.passengers::bigint < 5 THEN 1::float8 ELSE 1e16::float8 END END + n.d')
KNN_CANCEL_VENDOR = knn(
    f't.vendor, avg({KNN_CANCEL} ORDER BY t.id{{desc}}, n.d{{desc}})', 3, z='zone_g',
    tail=' GROUP BY t.vendor ORDER BY t.vendor COLLATE "C" NULLS FIRST')
KNN_CANCEL_TARGET = knn(
    f'n.zone_id, avg({KNN_CANCEL} ORDER BY t.id{{desc}}, n.d{{desc}})', 3, z='zone_g',
    tail=' GROUP BY 1 ORDER BY 1')
ORDER_SENSITIVE += [
    ('knn_ordered_avg_cancel_vendor', KNN_CANCEL_VENDOR.format(desc=''),
     KNN_CANCEL_VENDOR.format(desc=' DESC')),
    ('knn_ordered_avg_cancel_target', KNN_CANCEL_TARGET.format(desc=''),
     KNN_CANCEL_TARGET.format(desc=' DESC')),
]
CASES += [
    ('knn_ordered_avg_cancel_vendor', True, 'sf', KNN_CANCEL_VENDOR.format(desc='')),
    ('knn_ordered_avg_cancel_target', True, 'if', KNN_CANCEL_TARGET.format(desc='')),
    ('knn_ordered_avg_cancel_query', True, 'if', knn(
        f't.id, avg({KNN_CANCEL} ORDER BY n.d)', 3, z='zone_g',
        tail=' GROUP BY t.id ORDER BY 1')),
]

# Ranked KNN over a left table with long runs of query rows that have no
# cursor pairs (NULL and EMPTY pickups) between rows that do, so a ranked
# batch's NULL-distance pairs span many empty queries: kn_gap (trip schema: id,
# pickup, passengers). Runs of 3 to 6 NULL or EMPTY rows lie inside the
# batches' fill ranges at page capacities 1, 3 and 11, a far Point (50, 50)
# sits between two lattice Points, and the table ends in a NULL run.
_GAP_RUNS = [('V', 3), ('N', 5), ('E', 4), ('N', 3), ('V', 3), ('E', 4), ('N', 3), ('E', 2),
             ('N', 3), ('V', 2), ('F', 1), ('V', 1), ('N', 2), ('E', 6), ('V', 1), ('N', 3)]
_GAP_ROWS = []
for _kind, _count in _GAP_RUNS:
    for _ in range(_count):
        _i = len(_GAP_ROWS)
        _point = {'V': pt(((_i * 7) % 21) * 0.5, ((_i * 5) % 19) * 0.5), 'F': pt(50.0, 50.0),
                  'N': None, 'E': EMPTY_PT}[_kind]
        _GAP_ROWS.append((3000 + _i, _point, None if _i % 7 == 5 else _i % 6 + 1))
KNN_GAP_TABLES = [
    ('kn_gap', [('id', 'bigint NOT NULL', 'i'), ('pickup', 'geometry', 'g'),
                ('passengers', 'integer', 'i')], _GAP_ROWS),
]
KNN_GAP = """
        SELECT t.id, n.d FROM kn_gap t CROSS JOIN LATERAL (
          SELECT ST_Distance(t.pickup, z.boundary) AS d FROM zone_r z
          ORDER BY t.pickup <-> z.boundary LIMIT {k}) n ORDER BY t.id, n.d"""
CASES += [(f'knn_ranked_gap_k{k}', True, 'if', KNN_GAP.format(k=k)) for k in (3, 6)]

# KNN_JOIN group bound: the Q12 shape (AVG of each query's k nearest distances,
# folded in distance order, grouped by the query row, top LIMIT by the AVG in
# either direction with the query id breaking ties) over tie-free zone_g and
# tied zone_d targets, k above and below the eligible targets, a LIMIT below
# and above the group count; then the variants: tie key descending, a text,
# a composite and a Float8 key, the dropoff Point as the query, and shapes
# outside the fused kernel (AVG of a target column, MAX of the distance).
# The trip rows are in id order, so a group spanning query rows folds in
# (t.id, n.d) order, as the KNN pairs arrive.
KNN_TOP_K_ORDER = {'desc': ' ORDER BY 2 DESC, 1', 'asc': ' ORDER BY 2, 1',
                   'tiedesc': ' ORDER BY 2 DESC, 1 DESC'}

def knn_top_k_name(z, k, limit, order):
    return f'knn_top_k_{z[-1]}_k{k}_l{limit}_{order}'

KNN_TOP_K_CASES = [(z, k, limit, order)
                   for z in ('zone_g', 'zone_d') for k in (1, 5, 10, 40)
                   for limit in (1, 7, 100, 1000) for order in ('desc', 'asc')]
KNN_TOP_K_CASES += [(z, k, 7, 'tiedesc') for z in ('zone_g', 'zone_d') for k in (1, 5, 10, 40)]
CASES += [
    (knn_top_k_name(z, k, limit, order), True, 'if', knn(
        't.id, avg(n.d ORDER BY n.d)', k, z=z,
        tail=f' GROUP BY t.id{KNN_TOP_K_ORDER[order]} LIMIT {limit}'))
    for (z, k, limit, order) in KNN_TOP_K_CASES
]
CASES += [
    ('knn_top_k_vendor', True, 'sf', knn(
        't.vendor, avg(n.d ORDER BY t.id, n.d)', 5, z='zone_g',
        tail=' GROUP BY t.vendor ORDER BY 2 DESC, t.vendor COLLATE "C" LIMIT 7')),
    ('knn_top_k_composite', True, 'iif', knn(
        't.id, t.passengers, avg(n.d ORDER BY n.d)', 5, z='zone_g',
        tail=' GROUP BY t.id, t.passengers ORDER BY 3 DESC, 2 DESC, 1 LIMIT 7')),
    ('knn_top_k_tip', True, 'ff', knn(
        't.tip, avg(n.d ORDER BY t.id, n.d)', 5, z='zone_g',
        tail=' GROUP BY t.tip ORDER BY 2 DESC, 1 LIMIT 7')),
    ('knn_top_k_dropoff', True, 'if', knn(
        't.id, avg(n.d ORDER BY n.d)', 5, z='zone_g', q='t.dropoff',
        tail=' GROUP BY t.id ORDER BY 2 DESC, 1 LIMIT 7')),
    ('knn_top_k_avg_w', True, 'if', KNN_W.format(
        cols='t.id, avg(n.w ORDER BY n.d)', k=5, z='zone_g', t='trip t', q='t.pickup', where='',
        tail=' GROUP BY t.id ORDER BY 2 DESC, 1 LIMIT 7')),
    ('knn_top_k_max', True, 'if', knn(
        't.id, max(n.d)', 5, z='zone_g', tail=' GROUP BY t.id ORDER BY 2 DESC, 1 LIMIT 7')),
]
# MAX and MIN of the distance (the fused kernel's other aggregates): both
# directions, k above the eligible targets, the tied targets, and a text key
# whose groups span query rows and trip chunks.
CASES += [
    (f'knn_top_k_{fn}_{z[-1]}_k{k}_{order}', True, 'if', knn(
        f't.id, {fn}(n.d)', k, z=z,
        tail=f' GROUP BY t.id{KNN_TOP_K_ORDER[order]} LIMIT 7'))
    for fn in ('max', 'min') for z in ('zone_g', 'zone_d') for k in (5, 40)
    for order in ('desc', 'asc')
]
CASES += [
    (f'knn_top_k_{fn}_vendor_{order}', True, 'sf', knn(
        f't.vendor, {fn}(n.d)', 5, z='zone_g',
        tail=f' GROUP BY t.vendor ORDER BY 2{" DESC" if order == "desc" else ""},'
             ' t.vendor COLLATE "C" LIMIT 7'))
    for fn in ('max', 'min') for order in ('desc', 'asc')
]
# The Q12 shape over `rkey`, whose keys (and NULL) repeat across trip chunks:
# a streamed run must replay the stream (or keep every group) to be exact.
CASES += [
    (f'knn_top_k_rkey_l{limit}_{order}', True, 'if', knn(
        't.rkey, avg(n.d ORDER BY t.id, n.d)', 5, z='zone_g',
        tail=f' GROUP BY t.rkey{KNN_TOP_K_ORDER[order]} LIMIT {limit}'))
    for order in ('desc', 'asc') for limit in (1, 7, 1000)
]
CASES += [
    (f'knn_top_k_max_rkey_l{limit}_{order}', True, 'if', knn(
        't.rkey, max(n.d)', 5, z='zone_g',
        tail=f' GROUP BY t.rkey{KNN_TOP_K_ORDER[order]} LIMIT {limit}'))
    for order in ('desc', 'asc') for limit in (1, 7)
]

CASES += [
    ('sj3_intra_dwithin', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_Within(t.pickup, z.boundary) AND ST_DWithin(t.dropoff, z.boundary, 0.75)
        GROUP BY z.zone_id"""),
    ('sj3_intra_covers', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_Intersects(t.pickup, z.boundary) AND ST_Covers(z.boundary, t.dropoff)
           AND ST_CoveredBy(t.pickup, z.boundary)
        GROUP BY z.zone_id"""),
    ('sj3_intra_left', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t LEFT JOIN zone z
        ON ST_Within(t.pickup, z.boundary) AND ST_Within(t.dropoff, z.boundary)
        GROUP BY z.zone_id"""),
    ('sj3_intra_chain', False, 'ii', """
        SELECT z2.zone_id, count(*) FROM zone z JOIN trip t ON ST_Within(t.pickup, z.boundary)
        JOIN zone z2 ON ST_Intersects(t.pickup, z2.boundary) AND ST_Within(t.dropoff, z2.boundary)
        GROUP BY z2.zone_id"""),
    ('sj3_intra_value', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_Within(t.pickup, z.boundary) AND z.zone_id <> 1
           AND ST_Within(t.dropoff, z.boundary)
        GROUP BY z.zone_id"""),
]

# Point consumers over region-layout operands
# (live_stage_point_consumers_test.cpp): the trips' pickups under a declared
# mask holding region families, streamed (a NULL-only chunk then decodes in
# the region layout) and sorted by id descending (the SORT merges them into
# the region layout), read by the consumers that take a Point operand: the point-pair
# metric, the grouped hull area, the fused ST_DWithin TopK and region count,
# the region reduction, the Point x Point ST_DWithin join (also over
# an upstream join's pages, and over EMPTY rows with a negative radius) and a
# join's indexed residual. KNN's AVG TopK compares with knn_top_k_g_k5_l7_desc.
CASES += [
    ('pc_metric', True, 'iff', """
        SELECT id, ST_Distance(pickup, dropoff), ST_Length(ST_MakeLine(pickup, dropoff))
        FROM trip ORDER BY id"""),
    ('pc_metric_desc', True, 'iff', """
        SELECT id, ST_Distance(pickup, dropoff), ST_Length(ST_MakeLine(pickup, dropoff))
        FROM trip ORDER BY id DESC"""),
    ('pc_hull', False, 'sf',
     f"SELECT vendor, {HULL_AREA.format('pickup')} FROM trip GROUP BY vendor"),
    ('pc_metric_top_k', True, 'if', """
        SELECT id, ST_Distance(pickup, ST_GeomFromText('POINT (5 5)')) FROM trip
        WHERE ST_DWithin(pickup, ST_GeomFromText('POINT (5 5)'), 3) ORDER BY 2, id LIMIT 5"""),
    ('pc_region_count', True, 'i', f"""
        SELECT count(*) FROM trip WHERE ST_Intersects(pickup, ST_GeomFromText('{Q3_POLYGON_WKT}'))"""),
    ('pc_region_count_selected', True, 'i', f"""
        SELECT count(*) FROM trip WHERE ST_Intersects(pickup, ST_GeomFromText('{Q3_POLYGON_WKT}'))
        AND (id IN (1003, 1014) OR id >= 1024)"""),
    ('pc_grouped_region', False, 'iii', """
        SELECT z.zone_id, count(*), sum(t.passengers) FROM trip t
        JOIN zone z ON ST_Intersects(t.pickup, z.boundary) GROUP BY z.zone_id"""),
    ('pc_point_join', False, 'ii', """
        SELECT a.id, b.id FROM trip a JOIN trip b ON ST_DWithin(a.pickup, b.dropoff, 0.75)"""),
    ('pc_point_join_pages', False, 'iii', """
        SELECT a.id, b.id, c.id FROM trip a JOIN trip b ON ST_DWithin(a.pickup, b.dropoff, 0.75)
        JOIN trip c ON ST_DWithin(a.pickup, c.pickup, 0.5)"""),
    ('pc_point_join_pages_left', False, 'iii', """
        SELECT c.id, p.a_id, p.b_id FROM trip c LEFT JOIN (
            SELECT a.id AS a_id, b.id AS b_id, a.pickup FROM trip a JOIN trip b
            ON ST_DWithin(a.pickup, b.dropoff, 0.75)) p
        ON ST_DWithin(c.pickup, p.pickup, 0.5)"""),
    # A NULL and two EMPTY pickups on the left: ST_DWithin is still called on
    # the EMPTY x Point pairs, so the negative radius raises.
    ('pc_point_join_negative_empty', False, 'ii', """
        SELECT a.id, b.id FROM trip a JOIN trip b ON ST_DWithin(a.pickup, b.dropoff, (-1)::float8)
        WHERE a.id IN (1003, 1005, 1018)"""),
    ('pc_residual', False, 'ii', """
        SELECT t.id, z.zone_id FROM trip t JOIN zone z
        ON ST_Within(t.dropoff, z.boundary) AND ST_Intersects(t.pickup, z.boundary)"""),
]

# The readers that choose their Point path per call, over the same pickups:
# ST_Distance of two per-row operands and against a constant, a topology
# predicate of two per-row operands (over a join's pairs; _region_first: the
# zone's boundary the left operand), a two-join count
# (both Point operands the pickup; _mixed: the pickup and the dropoff;
# _selected: the trips the sorted forms keep) and a keyed self-join. The _polygon cases read the pickups
# with trip 1001's replaced by zone 1's Polygon (import_polygon_pickups in
# live_stage_point_consumers_test.cpp), a pickup column whose families hold
# Polygon beside Point. pc_distance_to_polygon reads the pickups against a
# constant Polygon, which no Point path takes.
PC_DISTANCE = """
        SELECT t.id, ST_Distance(t.pickup, t.dropoff),
               ST_Distance(t.pickup, ST_GeomFromText('POINT (5 5)'))
        FROM {trip} ORDER BY t.id{order}"""
PC_PAIR_PREDICATE = """
        SELECT t.id, z.zone_id, ST_Intersects({operands}) FROM {trip}
        JOIN zone z ON ST_Within(t.dropoff, z.boundary)"""
PC_DUAL_COUNT = """
        SELECT count(*) FROM {trip}
        JOIN zone zp ON ST_Within(t.pickup, zp.boundary)
        JOIN zone zd ON ST_Within(t.{second}, zd.boundary) WHERE zp.zone_id <> zd.zone_id{where}"""
PC_DUAL_SELECTED = '\n        AND (t.id IN (1003, 1014) OR t.id >= 1024)'
PC_REGION_PAIRS = """
        SELECT a.id, b.id FROM {a} JOIN {b} ON a.id < b.id AND ST_Intersects(a.pickup, b.pickup)"""
PC_POLYGON_TRIP = """(SELECT id, dropoff,
            CASE WHEN id = 1001 THEN (SELECT boundary FROM zone WHERE zone_id = 1)
                 ELSE pickup END AS pickup
        FROM trip) {alias}"""
CASES += [
    ('pc_distance', True, 'iff', PC_DISTANCE.format(trip='trip t', order='')),
    ('pc_distance_desc', True, 'iff', PC_DISTANCE.format(trip='trip t', order=' DESC')),
    ('pc_distance_polygon', True, 'iff',
     PC_DISTANCE.format(trip=PC_POLYGON_TRIP.format(alias='t'), order='')),
    ('pc_distance_to_polygon', False, 'if', """
        SELECT t.id, ST_Distance(t.pickup,
                                 ST_GeomFromText('POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))'))
        FROM trip t"""),
    ('pc_pair_predicate', False, 'iib',
     PC_PAIR_PREDICATE.format(operands='t.pickup, z.boundary', trip='trip t')),
    ('pc_pair_predicate_polygon', False, 'iib', PC_PAIR_PREDICATE.format(
        operands='t.pickup, z.boundary', trip=PC_POLYGON_TRIP.format(alias='t'))),
    ('pc_pair_predicate_region_first', False, 'iib',
     PC_PAIR_PREDICATE.format(operands='z.boundary, t.pickup', trip='trip t')),
    ('pc_pair_predicate_region_first_polygon', False, 'iib', PC_PAIR_PREDICATE.format(
        operands='z.boundary, t.pickup', trip=PC_POLYGON_TRIP.format(alias='t'))),
    ('pc_dual_count', False, 'i', PC_DUAL_COUNT.format(trip='trip t', second='pickup', where='')),
    ('pc_dual_count_selected', False, 'i',
     PC_DUAL_COUNT.format(trip='trip t', second='pickup', where=PC_DUAL_SELECTED)),
    ('pc_dual_count_polygon', False, 'i', PC_DUAL_COUNT.format(
        trip=PC_POLYGON_TRIP.format(alias='t'), second='pickup', where='')),
    ('pc_dual_count_mixed', False, 'i',
     PC_DUAL_COUNT.format(trip='trip t', second='dropoff', where='')),
    ('pc_dual_count_mixed_selected', False, 'i',
     PC_DUAL_COUNT.format(trip='trip t', second='dropoff', where=PC_DUAL_SELECTED)),
    ('pc_dual_count_mixed_polygon', False, 'i', PC_DUAL_COUNT.format(
        trip=PC_POLYGON_TRIP.format(alias='t'), second='dropoff', where='')),
    ('pc_region_pairs', False, 'ii', PC_REGION_PAIRS.format(a='trip a', b='trip b')),
    ('pc_region_pairs_polygon', False, 'ii', PC_REGION_PAIRS.format(
        a=PC_POLYGON_TRIP.format(alias='a'), b=PC_POLYGON_TRIP.format(alias='b'))),
]

CASES.append(('sj_region_intersects', False, 'ii', """
    SELECT a.zone_id, b.zone_id FROM zone a JOIN zone_n b
    ON ST_Intersects(a.boundary, b.boundary)"""))
