# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit oracle cases using generate.py's native cell tags.

Literal/NULL projections and constant joins retain the one-row Unit identity.
A zero-row join demands no projected division; the reference planning error
is recorded beside that input-based empty result model.
"""
from __future__ import annotations

from oracle_cases import CASES, EPOCH

# Zero-length C++ arrays are ill-formed; consumers can import zone_k's
# arrays with zero rows for zone_k0.
UNIT_TABLES = [
    ('zone_k0', [('zone_id', 'bigint', 'i'), ('name', 'text', 's'),
                 ('boundary', 'geometry', 'g')], []),
]

# The stored zone_k0 input has no rows, so its Cartesian product is empty.
UNIT_RESULT_ROWS = {'unit_join_empty_div_zero': []}

PARAMETERS = 'WITH parameters AS (SELECT 0.2::double precision AS inset_fraction)'
SHIFT = 'WITH parameters AS (SELECT {}::bigint AS shift)'
ZERO = 'WITH parameters AS (SELECT 0.0::double precision AS d)'

CASES += [
    ('unit_literals', True, 'biifsntu', f"""
        SELECT true AS b, 7::int4 AS i4, 9000000000::int8 AS i8, 1.5::float8 AS f,
               'ä'::text AS s, 12.34::numeric AS n,
               {EPOCH.format("TIMESTAMP '2024-01-02 03:04:05.000006'")} AS ts,
               {EPOCH.format("INTERVAL '1 day 02:00:00.000003'")} AS iv"""),
    ('unit_typed_nulls', True, 'biifsntu', f"""
        SELECT NULL::boolean AS b, NULL::int4 AS i4, NULL::int8 AS i8, NULL::float8 AS f,
               NULL::text AS s, NULL::numeric AS n, {EPOCH.format('NULL::timestamp')} AS ts,
               {EPOCH.format('NULL::interval')} AS iv"""),
    ('unit_parameters', True, 'f', f"""
        {PARAMETERS} SELECT inset_fraction FROM parameters"""),
    ('unit_parameters_aliases', True, 'ffs', f"""
        {PARAMETERS} SELECT inset_fraction AS k, inset_fraction AS k2, 'p'::text AS tag
        FROM parameters"""),
    ('unit_false_filter', True, 'i', """
        SELECT 1::int8 AS v WHERE false"""),
    ('unit_parameters_false_filter', True, 'f', f"""
        {PARAMETERS} SELECT inset_fraction FROM parameters WHERE inset_fraction > 1"""),
    ('unit_join_unit_left', False, 'isf', f"""
        {PARAMETERS} SELECT z.zone_id, z.name, p.inset_fraction
        FROM parameters p CROSS JOIN zone_k z"""),
    ('unit_join_unit_right', False, 'isf', f"""
        {PARAMETERS} SELECT z.zone_id, z.name, p.inset_fraction
        FROM zone_k z CROSS JOIN parameters p"""),
    ('unit_join_empty_unit_left', False, 'isf', f"""
        {PARAMETERS} SELECT z.zone_id, z.name, p.inset_fraction
        FROM parameters p CROSS JOIN zone_k0 z"""),
    ('unit_join_empty_unit_right', False, 'isf', f"""
        {PARAMETERS} SELECT z.zone_id, z.name, p.inset_fraction
        FROM zone_k0 z CROSS JOIN parameters p"""),
    ('unit_join_add', False, 'isi', f"""
        {SHIFT.format(10)} SELECT z.zone_id, z.name, z.zone_id + p.shift AS shifted
        FROM zone_k z CROSS JOIN parameters p"""),
    ('unit_join_add_null', False, 'isi', f"""
        {SHIFT.format('NULL')} SELECT z.zone_id, z.name, z.zone_id + p.shift AS shifted
        FROM parameters p CROSS JOIN zone_k z"""),
    ('unit_join_unit_unit', True, 'is', """
        WITH a AS (SELECT 1::int8 AS x), b AS (SELECT 'y'::text AS y)
        SELECT a.x, b.y FROM a CROSS JOIN b"""),
    ('unit_join_div_zero', False, 'if', f"""
        {ZERO} SELECT z.zone_id, 1.0::float8 / p.d FROM zone_k z CROSS JOIN parameters p"""),
    ('unit_join_empty_div_zero', False, 'if', f"""
        {ZERO} SELECT z.zone_id, 1.0::float8 / p.d FROM zone_k0 z CROSS JOIN parameters p"""),
]
