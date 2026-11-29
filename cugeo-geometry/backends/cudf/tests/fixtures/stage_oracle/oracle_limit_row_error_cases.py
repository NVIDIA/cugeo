# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Without ORDER BY, compare kept row counts and demanded errors.

WINNER_ROWS records the reference's differing projection evaluation order.
"""
from __future__ import annotations

import struct

from oracle_cases import CASES, EPOCH, FAR_EARLIEST, P

_point = struct.pack('<BIdd', 1, 1, 0.5, 0.5)
_empty_point = struct.pack('<BIdd', 1, 1, float('nan'), float('nan'))
_damaged = "WITH damaged(id,wkb) AS (VALUES " + ','.join(
    f"({i}," + ("NULL::bytea" if value is None else f"decode('{value.hex()}','hex')") + ")"
    for i, value in enumerate((_point, _point[:13], None, _empty_point), 1)) + ") "
_damaged_select = "SELECT id, ST_IsEmpty(ST_GeomFromWKB(wkb)) FROM damaged"
for _name, _suffix in (('unlimited', ''), ('prefix', ' LIMIT 1'),
                       ('three', ' LIMIT 3'), ('all', ' LIMIT 4')):
    CASES.append((f're_damaged_{_name}', True, 'ib', _damaged + _damaged_select + _suffix))
CASES.append(('re_damaged_guard', True, 'i', _damaged +
              "SELECT id FROM damaged WHERE NOT ST_IsEmpty(ST_GeomFromWKB(wkb)) AND id <> 2"))

_RE = {
    'f8_div_filter': ('i', "SELECT id FROM trip WHERE 1.0::float8 / tip > 0 LIMIT {n}"),
    'int8_div_filter': ('i', "SELECT id FROM trip WHERE 10::bigint / big >= 0 LIMIT {n}"),
    'nested_f8_div_filter': ('i', "SELECT id FROM (SELECT id FROM trip "
                                  "WHERE 1.0::float8 / tip > 0 LIMIT 49) s LIMIT {n}"),
    'date_project': ('ii', "SELECT id, (DATE '5874897-12-28' + passengers) - DATE '2000-01-01' "
                           "FROM trip LIMIT {n}"),
}

for _name, (_types, _sql) in _RE.items():
    for _suffix, _limit in (('enough', 3), ('few', 49)):
        CASES.append((f're_{_name}_{_suffix}', False, _types, _sql.format(n=_limit)))

# re_ordered_f8_div_{filter,project}_*: the float8 division by the zero tips
# in a Filter or a Project item above ORDER BY id LIMIT 49. PostgreSQL's
# outer LIMIT 3 pulls rows in id order and stops before row 12; its outer
# LIMIT 49 pulls them all and raises.
_ORDERED = '(SELECT id, tip FROM trip ORDER BY id LIMIT 49) s'
for _name, _types, _sql in (
        ('filter', 'i', f'SELECT id FROM {_ORDERED} WHERE 1.0::float8 / tip > 0 LIMIT {{n}}'),
        ('project', 'if', f'SELECT id, 1.0::float8 / tip FROM {_ORDERED} LIMIT {{n}}')):
    for _suffix, _limit in (('enough', 3), ('few', 49)):
        CASES.append((f're_ordered_f8_div_{_name}_{_suffix}', False, _types,
                      _sql.format(n=_limit)))

# trip rows 1001 (vendor 'a', 2 passengers) and 1003 ('c', 4) join vend on
# the vendor; 1.0 / (passengers - code - 2) < 0 holds on 1001's pair with v1
# (code 1) and divides by zero on 1003's with v7 (code 2). Every plan
# PostgreSQL can choose (hash, merge or nested loop, either side outer) meets
# 1001's pair first, so LIMIT 1 returns its row and LIMIT 2 raises. The ANTI
# join adds row 1000, whose NULL vendor matches nothing, and has no `_enough`
# case: PostgreSQL may hash the trip side and probe vend, which evaluates
# 1003's pair before it emits row 1000, and then raises under LIMIT 1.
_EJ_ON = 't.vendor = v.vendor AND 1.0::float8 / (t.passengers - v.code - 2) < 0'
# re_ej_wrapped_*: an int8 quotient read through IS NULL OR t.id = 1001, TRUE
# on 1001's pair (-10 is not NULL) and raising on 1003's, so the same rows; a
# pair the residual raised on is not kept although IS NULL holds over the
# NULL its division yields once marked.
_EJ_ON_WRAPPED = ('t.vendor = v.vendor AND '
                  '(10::bigint / (t.passengers::bigint - v.code - 2) IS NULL OR t.id = 1001)')
_EJ = {
    'inner': ('is', 'SELECT t.id, v.label FROM {t} JOIN vend v ON {on} LIMIT {n}'),
    'left': ('is', 'SELECT t.id, v.label FROM {t} LEFT JOIN vend v ON {on} LIMIT {n}'),
    'semi': ('i', 'SELECT t.id FROM {t} WHERE EXISTS (SELECT 1 FROM vend v WHERE {on}) '
                  'LIMIT {n}'),
    'anti': ('i', 'SELECT t.id FROM {t} WHERE NOT EXISTS (SELECT 1 FROM vend v WHERE {on}) '
                  'LIMIT {n}'),
}
for _prefix, _on in (('re_ej_', _EJ_ON), ('re_ej_wrapped_', _EJ_ON_WRAPPED)):
    for _join, (_types, _sql) in _EJ.items():
        _ids = '1000, 1001, 1003' if _join == 'anti' else '1001, 1003'
        _trips = f'(SELECT * FROM trip WHERE id IN ({_ids})) t'
        for _suffix, _limit in (('enough', 1), ('few', 2))[_join == 'anti':]:
            CASES.append((f'{_prefix}{_join}_{_suffix}', False, _types,
                          _sql.format(t=_trips, on=_on, n=_limit)))

for _suffix, _limit in (('enough', 3), ('few', 49)):
    CASES.append((f're_topk_postponed_{_suffix}', True, 'if',
                  f"SELECT id, ST_Distance(pickup, {P}) / tip FROM trip ORDER BY id LIMIT {_limit}"))
CASES.append(('re_topk_cheap_lenient', True, 'if',
              "SELECT id, 1.0::float8 / tip FROM trip ORDER BY id LIMIT 3"))

_INVARIANT = ('SELECT t.id, 1.0::float8 / (SELECT tip FROM trip WHERE id = 1016) '
              'FROM trip t WHERE t.id < {below}{order} LIMIT 3')
for _infix, _order in (('', ''), ('topk_', ' ORDER BY t.id')):
    for _suffix, _below in (('no_rows', 0), ('rows', 1002)):
        CASES.append((f're_invariant_div_{_infix}{_suffix}', bool(_order), 'if',
                      _INVARIANT.format(below=_below, order=_order)))

# A spatial call's value error in an expression: trip rows 1003 (NULL
# pickup), 1005 (EMPTY pickup) and 1006 (both Points), the pickup at SRID 0
# against the dropoff at SRID 4326, in scan order. PostgreSQL returns NULL
# for the NULL operand and raises its mixed-SRID error on the first row it
# evaluates whose operands are present: 1005, whose EMPTY operand raises,
# except under ST_Covers, which answers FALSE for it. So LIMIT 1 (2 for
# ST_Covers) returns the rows before it (`_enough`) and LIMIT 2 (3) raises
# (`_few`). The overlays read ST_Buffer(g, 1) of each Point, which keeps its
# SRID and is EMPTY for the EMPTY Point. re_sc_dwithin_negative_filter
# keeps the rows where ST_DWithin at a negative radius is NULL, on operands
# of one SRID: the NULL pickup; the EMPTY one raises.
# re_sc_makeline_qual_order writes ST_MakeLine's conjunct first; PostgreSQL
# orders its quals by cost and evaluates pickup IS NULL first, which keeps
# only row 1003: it returns that row, and a Filter that evaluated
# ST_MakeLine on every row would raise.
_SC_ROWS = '(SELECT * FROM trip WHERE id IN (1003, 1005, 1006)) t'
_SC_D = 'ST_SetSRID(t.dropoff, 4326)'
_SC_BUFFERED = f'ST_Buffer(t.pickup, 1), ST_Buffer({_SC_D}, 1)'
_SC = {
    'distance': ('if', f'ST_Distance(t.pickup, {_SC_D})', 1),
    'intersects': ('ib', f'ST_Intersects(t.pickup, {_SC_D})', 1),
    'contains': ('ib', f'ST_Contains(t.pickup, {_SC_D})', 1),
    'within': ('ib', f'ST_Within(t.pickup, {_SC_D})', 1),
    'covers': ('ib', f'ST_Covers(t.pickup, {_SC_D})', 2),
    'coveredby': ('ib', f'ST_CoveredBy(t.pickup, {_SC_D})', 1),
    'touches': ('ib', f'ST_Touches(t.pickup, {_SC_D})', 1),
    'dwithin': ('ib', f'ST_DWithin(t.pickup, {_SC_D}, 1.0)', 1),
    'length_makeline': ('if', f'ST_Length(ST_MakeLine(t.pickup, {_SC_D}))', 1),
    'intersection': ('if', f'ST_Area(ST_Intersection({_SC_BUFFERED}))', 1),
    'difference': ('if', f'ST_Area(ST_Difference({_SC_BUFFERED}))', 1),
    'union': ('if', f'ST_Area(ST_Union({_SC_BUFFERED}))', 1),
    'symdifference': ('if', f'ST_Area(ST_SymDifference({_SC_BUFFERED}))', 1),
}
for _op, (_types, _item, _enough) in _SC.items():
    for _suffix, _limit in (('enough', _enough), ('few', _enough + 1)):
        CASES.append((f're_sc_{_op}_{_suffix}', False, _types,
                      f'SELECT t.id, {_item} FROM {_SC_ROWS} LIMIT {_limit}'))
for _suffix, _limit in (('enough', 1), ('few', 2)):
    CASES.append((f're_sc_dwithin_negative_filter_{_suffix}', False, 'i',
                  f'SELECT t.id FROM {_SC_ROWS} '
                  f'WHERE ST_DWithin(t.pickup, t.dropoff, -1.0) IS NULL LIMIT {_limit}'))
CASES.append(('re_sc_makeline_qual_order', False, 'i',
              f'SELECT t.id FROM {_SC_ROWS} '
              f'WHERE ST_Length(ST_MakeLine(t.pickup, {_SC_D})) IS NULL AND t.pickup IS NULL'))
# re_sc_{distance,length_makeline}_topk_*: the item under ORDER BY t.id,
# which PostgreSQL evaluates past its Limit on the rows kept only: LIMIT 1
# keeps trip 1003 and returns it, LIMIT 2 keeps 1005 and raises.
# re_sc_distance_key orders by the distance, NULLS FIRST so that trip 1003
# leads, which PostgreSQL evaluates on every row below its Sort, so LIMIT 1
# raises.
for _op in ('distance', 'length_makeline'):
    for _suffix, _limit in (('enough', 1), ('few', 2)):
        CASES.append((f're_sc_{_op}_topk_{_suffix}', True, _SC[_op][0],
                      f'SELECT t.id, {_SC[_op][1]} FROM {_SC_ROWS} ORDER BY t.id LIMIT {_limit}'))
# re_sc_distance_nested_*: the same item under an inner ORDER BY t.id
# LIMIT 3, read by an outer LIMIT, which pulls through the inner Limit only
# the rows it keeps: LIMIT 1 returns trip 1003, LIMIT 2 raises. Through a
# Filter that only trip 1003 passes (_filter_*), PostgreSQL evaluates the
# item on each row it pulls before the Filter reads it: LIMIT 2 pulls trip
# 1005 and raises.
for _where in ('', ' WHERE s.id < 1005'):
    for _suffix, _limit in (('enough', 1), ('few', 2)):
        CASES.append((f're_sc_distance_nested_{"filter_" if _where else ""}{_suffix}', False,
                      'if',
                      f'SELECT * FROM (SELECT t.id, {_SC["distance"][1]} AS d FROM {_SC_ROWS} '
                      f'ORDER BY t.id LIMIT 3) s{_where} LIMIT {_limit}'))
# re_sc_first_item_*: two items no sort key reads, under ORDER BY t.id.
# ST_Distance(t.pickup, t.dropoff) / (t.id - 1006) divides by zero on trip
# 1006 only; ST_Distance(t.pickup, <dropoff at 4326>) raises mixed SRID on
# 1005 and 1006. PostgreSQL evaluates them in order on each row it keeps:
# LIMIT 1 keeps 1003 and returns it, LIMIT 2 reaches 1005, where only the
# second item raises, and DESC LIMIT 1 keeps 1006, where the first does.
_FIRST_ITEM = (f'SELECT t.id, ST_Distance(t.pickup, t.dropoff) / (t.id - 1006) AS q, '
               f'{_SC["distance"][1]} AS d FROM {_SC_ROWS} ORDER BY t.id')
for _suffix, _order in (('enough', ' LIMIT 1'), ('few', ' LIMIT 2'), ('desc', ' DESC LIMIT 1')):
    CASES.append((f're_sc_first_item_{_suffix}', True, 'iff', _FIRST_ITEM + _order))
CASES.append(('re_sc_distance_key', True, 'if',
              f'SELECT t.id, {_SC["distance"][1]} AS d FROM {_SC_ROWS} '
              'ORDER BY d NULLS FIRST, t.id LIMIT 1'))
# re_sc_case_geometry_*: the overlay is a geometry CASE's THEN arm, which
# only row 1006 selects; rows 1003 and 1005 take the ELSE arm's buffer of the
# pickup (NULL and EMPTY). PostgreSQL evaluates the overlay on row 1006 only,
# so LIMIT 2 returns rows 1003 and 1005 and LIMIT 3 raises.
for _suffix, _limit in (('enough', 2), ('few', 3)):
    CASES.append((f're_sc_case_geometry_{_suffix}', False, 'if',
                  f'SELECT t.id, ST_Area(CASE WHEN t.id = 1006 '
                  f'THEN ST_Intersection({_SC_BUFFERED}) ELSE ST_Buffer(t.pickup, 1) END) '
                  f'FROM {_SC_ROWS} LIMIT {_limit}'))

# re_sc_case_kept_*: one item no sort key reads, a CASE whose THEN arm
# divides by zero on trip 1006 and whose ELSE arm raises on 1005: ST_DWithin
# at a negative radius over the EMPTY pickup, or (_f8_) 1e308 / 0.5, a
# float8 overflow. PostgreSQL evaluates the item past its Limit on the rows
# kept only: ORDER BY t.id LIMIT 1 keeps 1003 and returns it, LIMIT 2 keeps
# 1005 and raises the ELSE arm's error, DESC LIMIT 1 keeps 1006 and raises
# the division by zero.
_CASE_KEPT = {
    '': ('ib', 'CASE WHEN t.id = 1006 THEN 1.0::float8 / (t.id - 1006) > 0 '
               'ELSE ST_DWithin(t.pickup, t.pickup, -1.0) END'),
    'f8_': ('if', 'CASE WHEN t.id = 1006 THEN ST_Distance(t.pickup, t.dropoff) / (t.id - 1006) '
                  'ELSE 1e308::float8 / (t.id::float8 - 1004.5) END'),
}
for _infix, (_types, _item) in _CASE_KEPT.items():
    for _suffix, _order in (('enough', ' LIMIT 1'), ('few', ' LIMIT 2'), ('desc', ' DESC LIMIT 1')):
        _name = f're_sc_case_kept_{_infix}{_suffix}'
        CASES.append((_name, True, _types,
                      f'SELECT t.id, {_item} AS v FROM {_SC_ROWS} ORDER BY t.id{_order}'))

# The allowed leniency of contracts/limit.md: under ORDER BY ... LIMIT, an
# item no sort key reads raises only on a row the Limit keeps, where
# PostgreSQL evaluates a cheap item on every row below its Sort and raises.
# Each case maps to a statement that evaluates the item on the kept rows
# only; cuGeo returns its rows, and generate.py records PostgreSQL's error
# beside them.
WINNER_ROWS = {
    're_sc_distance_nested_filter_few':
        f'SELECT t.id, {_SC["distance"][1]} AS d FROM {_SC_ROWS} '
        'WHERE t.id < 1005 ORDER BY t.id LIMIT 2',
    're_topk_cheap_lenient':
        "SELECT id, 1.0::float8 / tip FROM (SELECT id, tip FROM trip ORDER BY id LIMIT 3) s "
        "ORDER BY id",
    'metric_raise_nonwinner':
        f"SELECT id, d, {EPOCH.format(f'far_ts - {FAR_EARLIEST}')} FROM ("
        f"SELECT id, ST_Distance(pickup, {P}) AS d, far_ts FROM trip "
        f"WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d, id LIMIT 5) s ORDER BY d, id",
}
