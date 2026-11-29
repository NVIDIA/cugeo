# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage-oracle cases: single-input, fused-vs-generic and SPATIAL_JOIN (see generate.py)."""
from __future__ import annotations

from oracle_data import *  # noqa: F401,F403

P = f"ST_GeomFromText('POINT ({POINT_P[0]:g} {POINT_P[1]:g})')"
EPOCH = "(EXTRACT(EPOCH FROM {0}) * 1000000)::bigint"

CASES = [
    # name, ordered, column types, SQL
    ('q1_generic', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d ASC NULLS LAST, id LIMIT 5"""),
    ('q1_generic_desc', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d DESC NULLS FIRST, id LIMIT 4"""),
    ('q1_generic_limit0', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d LIMIT 0"""),
    ('q2_generic', True, 'i', """
        SELECT count(*) FROM trip
        WHERE ST_Intersects(pickup, (SELECT boundary FROM zone WHERE name = 'Z1'))"""),
    ('q2_generic_hole', True, 'i', """
        SELECT count(*) FROM trip
        WHERE ST_Intersects(pickup, (SELECT boundary FROM zone WHERE name = 'hole'))"""),
    # The test imports a one-row zone 'line' holding LINESTRING_WKT.
    ('q2_generic_line', True, 'i', f"""
        SELECT count(*) FROM trip
        WHERE ST_Intersects(pickup, ST_GeomFromText('{LINESTRING_WKT}'))"""),
    ('q3_generic', True, 'tinufdf', f"""
        SELECT {EPOCH.format("date_trunc('month', pickup_ts)")} AS m, count(*),
               avg(fare), {EPOCH.format('avg(dropoff_ts - pickup_ts)')}, sum(tip),
               min(fare), max(tip)
        FROM trip WHERE ST_DWithin(pickup, ST_GeomFromText('{Q3_POLYGON_WKT}'), 1.0)
        GROUP BY 1 ORDER BY 1"""),
    ('null_order_desc_first', True, 'if', """
        SELECT id, tip FROM trip ORDER BY tip DESC NULLS FIRST, id LIMIT 12"""),
    ('null_order_asc_last', True, 'if', """
        SELECT id, tip FROM trip ORDER BY tip ASC NULLS LAST, id"""),
    # Computed non-Float64 keys (Float64 keys are re-materialized by the
    # ordering, which would mask a dangling evaluated key column).
    ('sort_computed_int_key', True, 'ii', """
        SELECT id, passengers FROM trip ORDER BY passengers::bigint DESC NULLS FIRST, id"""),
    ('top_k_computed_key', True, 'ii', """
        SELECT id, passengers FROM trip
        ORDER BY date_trunc('month', pickup_ts) DESC NULLS FIRST, id LIMIT 7"""),
    ('spatial_null_empty', True, 'ibffffb', f"""
        SELECT id,
               ST_Intersects(pickup, (SELECT boundary FROM zone WHERE name = 'Z1')),
               ST_Distance(pickup, {P}), ST_X(pickup), ST_Y(pickup),
               ST_Distance(dropoff, {P}), ST_DWithin(pickup, {P}, 3.0)
        FROM trip ORDER BY id"""),
    ('scalarize_many', True, 'i', """
        SELECT count(*) FROM trip
        WHERE ST_Intersects(pickup, (SELECT boundary FROM zone WHERE name = 'dup'))"""),
    ('scalarize_empty_count', True, 'i', """
        SELECT count(*) FROM trip
        WHERE ST_Intersects(pickup, (SELECT boundary FROM zone WHERE name = 'none'))"""),
    ('scalarize_empty_value', True, 'i', """
        SELECT (SELECT zone_id FROM zone WHERE name = 'none')"""),
    ('join_empty', True, 'ii', """
        SELECT t.id, z.zone_id FROM trip t,
               (SELECT zone_id FROM zone WHERE name = 'none' LIMIT 1) z"""),
    ('keyless_empty', True, 'iinsf', """
        SELECT count(*), sum(passengers), avg(fare), min(vendor COLLATE "C"), max(tip)
        FROM trip t, (SELECT zone_id FROM zone WHERE name = 'none' LIMIT 1) z"""),
    ('grouped_empty', False, 'si', """
        SELECT vendor, count(*)
        FROM trip t, (SELECT zone_id FROM zone WHERE name = 'none' LIMIT 1) z
        GROUP BY vendor"""),
    ('avg_scale', False, 'snnnui', f"""
        SELECT vendor, avg(passengers), avg(id), avg(fare),
               {EPOCH.format('avg(dropoff_ts - pickup_ts)')}, count(fare)
        FROM trip GROUP BY vendor"""),
    ('sum_types', False, 'sinnu', f"""
        SELECT vendor, sum(passengers), sum(id), sum(fare),
               {EPOCH.format('sum(dropoff_ts - pickup_ts)')}
        FROM trip GROUP BY vendor"""),
    # Only the two finite huge tips (1e308, 1.5e308): NaN sorts above every
    # float8 in PostgreSQL, so `tip > 1e307` alone would add the NaN and
    # +Infinity rows and the sum would be NaN, not an overflow (22003).
    ('sum_float_overflow', True, 'f', """
        SELECT sum(tip) FROM trip WHERE tip > 1e307 AND tip < 'Infinity'::float8"""),
    ('nan_less_than', True, 'i', """
        SELECT id FROM trip WHERE tip < 'NaN'::float8 ORDER BY id"""),
    ('nan_equal', True, 'i', """
        SELECT id FROM trip WHERE tip = 'NaN'::float8 ORDER BY id"""),
    ('zero_signs_equal', True, 'i', """
        SELECT id FROM trip WHERE tip = '-0'::float8 AND tip >= 0.0 ORDER BY id"""),
    ('float_group', False, 'fi', """
        SELECT tip, count(*) FROM trip GROUP BY tip"""),
    ('float_min_max', True, 'ff', """
        SELECT min(tip), max(tip) FROM trip"""),
    ('mixed_units_less', True, 'i', """
        SELECT id FROM trip WHERE event_ms < pickup_ts ORDER BY id"""),
    ('mixed_units_equal', True, 'i', """
        SELECT id FROM trip WHERE event_ms = pickup_ts ORDER BY id"""),
    ('in_list_null', True, 'i', """
        SELECT id FROM trip WHERE vendor IN ('a', NULL) ORDER BY id"""),
    ('not_in_list', True, 'i', """
        SELECT id FROM trip WHERE NOT (vendor IN ('a', 'b')) ORDER BY id"""),
    # IN as a value: TRUE on a match, FALSE on a miss, NULL on a miss with a
    # NULL item and whenever the left operand is NULL.
    ('in_list_values', True, 'ibbb', """
        SELECT id, vendor IN ('a', 'b'), vendor IN ('a', NULL),
               NOT (vendor IN ('a', 'b'))
        FROM trip ORDER BY id"""),
    ('decimal_int_filters', True, 'i', """
        SELECT id FROM trip
        WHERE fare <= 20.00 AND passengers IN (1, 3) AND NOT (tip IS NULL) ORDER BY id"""),
    ('text_min_max', True, 'ss', """
        SELECT min(vendor COLLATE "C"), max(vendor COLLATE "C") FROM trip"""),
    ('shared_zone_counts', True, 'ii', """
        WITH z AS (SELECT boundary FROM zone WHERE name = 'Z1')
        SELECT (SELECT count(*) FROM trip WHERE ST_Intersects(pickup, (SELECT boundary FROM z))),
               (SELECT count(*) FROM trip WHERE ST_Intersects(dropoff, (SELECT boundary FROM z)))"""),
    ('renumbered_pickup_x', True, 'if', """
        SELECT id, ST_X(pickup) FROM trip ORDER BY id"""),
    # MIN/MAX keep the input type (int4 stays int4), non-empty and empty.
    ('minmax_int', True, 'iiii', """
        SELECT min(passengers), max(passengers), min(id), max(id) FROM trip"""),
    ('minmax_int_empty', True, 'iiii', """
        SELECT min(passengers), max(passengers), min(id), max(id) FROM trip WHERE id < 0"""),
    ('minmax_int_grouped', False, 'siiii', """
        SELECT vendor, min(passengers), max(passengers), min(id), max(id)
        FROM trip GROUP BY vendor"""),
    ('minmax_int_grouped_empty', False, 'siiii', """
        SELECT vendor, min(passengers), max(passengers), min(id), max(id)
        FROM trip WHERE id < 0 GROUP BY vendor"""),
    # An empty zero-or-one side that carries a geometry: 0 rows / COUNT 0.
    ('empty_region_count', True, 'i', """
        SELECT count(*) FROM trip t,
               (SELECT boundary FROM zone WHERE name = 'none' LIMIT 1) z
        WHERE ST_Intersects(t.pickup, z.boundary)"""),
    ('empty_region_rows', True, 'ibb', """
        SELECT t.id, ST_Contains(z.boundary, t.pickup), ST_Within(t.pickup, z.boundary)
        FROM trip t, (SELECT boundary FROM zone WHERE name = 'none' LIMIT 1) z
        ORDER BY t.id"""),
    ('empty_point_rows', True, 'ifbf', f"""
        SELECT t.id, ST_Distance(t.pickup, p.g), ST_DWithin(t.pickup, p.g, 3.0), ST_X(p.g)
        FROM trip t, (SELECT pickup AS g FROM trip WHERE id < 0 LIMIT 1) p
        ORDER BY t.id"""),
    # A zero-or-one row whose geometry is NULL (trip 1003) or EMPTY (trip 1005).
    ('null_constant_row', True, 'ifbb', """
        SELECT t.id, ST_Distance(t.pickup, p.g), ST_DWithin(t.pickup, p.g, 3.0),
               ST_Intersects(t.pickup, p.g)
        FROM trip t, (SELECT pickup AS g FROM trip WHERE id = 1003 LIMIT 1) p
        ORDER BY t.id"""),
    ('empty_constant_row', True, 'ifb', """
        SELECT t.id, ST_Distance(t.pickup, p.g), ST_DWithin(t.pickup, p.g, 3.0)
        FROM trip t, (SELECT pickup AS g FROM trip WHERE id = 1005 LIMIT 1) p
        ORDER BY t.id"""),
    # IN with a NULL item under NOT, and OR over the NULL it yields.
    ('not_in_list_null', True, 'i', """
        SELECT id FROM trip WHERE NOT (vendor IN ('a', NULL)) ORDER BY id"""),
    ('in_list_null_or', True, 'i', """
        SELECT id FROM trip WHERE NOT (vendor IN ('a', NULL)) OR passengers = 1
        ORDER BY id"""),
    # Stream-order LIMIT (the trip rows are in id order, so ORDER BY id is the
    # stream order); 20 and 30 carry over into the second and third chunks.
    ('stream_limit', True, 'if', """
        SELECT id, tip FROM trip WHERE tip IS NOT NULL ORDER BY id LIMIT 7"""),
    ('stream_limit0', True, 'if', """
        SELECT id, tip FROM trip WHERE tip IS NOT NULL ORDER BY id LIMIT 0"""),
    ('stream_limit_span', True, 'if', """
        SELECT id, tip FROM trip WHERE tip IS NOT NULL ORDER BY id LIMIT 20"""),
    ('stream_limit_span3', True, 'if', """
        SELECT id, tip FROM trip WHERE tip IS NOT NULL ORDER BY id LIMIT 30"""),
    # Every topology predicate in both orientations against a Polygon (Z1,
    # boundary points included) and a MultiPolygon (Z2) constant.
    ('topology_orientations', True, 'ibbbbbbbb', """
        SELECT t.id, ST_Contains(z.g, t.pickup), ST_Contains(t.pickup, z.g),
               ST_Within(t.pickup, z.g), ST_Within(z.g, t.pickup),
               ST_Covers(z.g, t.pickup), ST_Covers(t.pickup, z.g),
               ST_CoveredBy(t.pickup, z.g), ST_CoveredBy(z.g, t.pickup)
        FROM trip t, (SELECT boundary AS g FROM zone WHERE name = 'Z1') z ORDER BY t.id"""),
    ('topology_orientations_multi', True, 'ibbbbbbbb', """
        SELECT t.id, ST_Contains(z.g, t.pickup), ST_Contains(t.pickup, z.g),
               ST_Within(t.pickup, z.g), ST_Within(z.g, t.pickup),
               ST_Covers(z.g, t.pickup), ST_Covers(t.pickup, z.g),
               ST_CoveredBy(t.pickup, z.g), ST_CoveredBy(z.g, t.pickup)
        FROM trip t, (SELECT boundary AS g FROM zone WHERE name = 'Z2') z ORDER BY t.id"""),
    # Zero-row exact results (AVG NUMERIC text and a Decimal(38,0) SUM).
    ('zero_row_numeric', False, 'snn', """
        SELECT vendor, avg(fare), sum(id) FROM trip WHERE id < 0 GROUP BY vendor"""),
    # Decimal comparison at the common scale: in range the answer is exact;
    # 48 * 9e18 * 10^18 leaves Decimal128, where native raises
    # CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE instead of wrapping (PostgreSQL's numeric is
    # unbounded and answers t).
    ('decimal_rescale', True, 'b', """
        SELECT 0.500000000000000000 < sum(v)
        FROM (SELECT 1000000000000000000::int8 AS v FROM trip) q"""),
    ('decimal_rescale_scalar', True, 'ib', """
        SELECT z.zone_id, 0.500000000000000000 < s.total
        FROM zone z, (SELECT sum(1000000000000000000::int8) AS total FROM trip) s
        ORDER BY z.zone_id"""),
    ('decimal_rescale_wide', True, 'b', """
        SELECT 0.500000000000000000 < sum(v)
        FROM (SELECT 9000000000000000000::int8 AS v FROM trip) q"""),
    ('decimal_rescale_wide_scalar', True, 'ib', """
        SELECT z.zone_id, 0.500000000000000000 < s.total
        FROM zone z, (SELECT sum(9000000000000000000::int8) AS total FROM trip) s
        ORDER BY z.zone_id"""),
    # Oracle anchors for programs first checked only against themselves.
    ('stream_keyless_aggregate', True, 'fffi', """
        SELECT min(tip), max(tip), sum(tip), count(*) FROM trip"""),
    ('p7_zero_or_one', True, 'iff', """
        SELECT a.c, a.s, f.tip
        FROM (SELECT count(*) AS c, sum(t.tip) AS s
              FROM trip t, (SELECT zone_id FROM zone LIMIT 0) z) a,
             (SELECT tip FROM trip ORDER BY id LIMIT 1) f"""),
    # 9e18 us after the epoch is inside PostgreSQL's timestamp range; the 43
    # non-NULL differences sum past the interval range (22008).
    ('sum_overflow', True, 'u', """
        SELECT (EXTRACT(EPOCH FROM sum((TIMESTAMP 'epoch' + 9000000000000000000
                * INTERVAL '1 microsecond') - pickup_ts)) * 1000000)::bigint
        FROM trip"""),
    # Rows with one passenger divide a non-NULL, non-NaN tip by zero (22012).
    ('div_float_zero', True, 'if', """
        SELECT id, tip / (passengers - 1) FROM trip ORDER BY id"""),
]


TOPOLOGY = {'intersects': 'ST_Intersects', 'contains': 'ST_Contains', 'within': 'ST_Within',
            'covers': 'ST_Covers', 'covered_by': 'ST_CoveredBy'}
RIDE = EPOCH.format('sum(ride)')
POLY = f"ST_GeomFromText('{Q3_POLYGON_WKT}')"
FAR_EARLIEST = "TIMESTAMP '4713-11-24 00:00:00 BC'"

# A FILTER counted by a keyless COUNT (the region point count): every
# topology predicate in both SQL orientations, against a Polygon, a
# MultiPolygon, a holed Polygon, a missing zone (NULL scalar) and a literal
# Polygon.
for _zone in ('Z1', 'Z2', 'hole', 'none', 'literal'):
    for _name, _function in TOPOLOGY.items():
        for _left in (False, True):
            _region = POLY if _zone == 'literal' else \
                f"(SELECT boundary FROM zone WHERE name = '{_zone}')"
            _args = f"{_region}, pickup" if _left else f"pickup, {_region}"
            CASES.append((f"count_{_zone}_{_name}{'_rp' if _left else ''}", True, 'i',
                          f"SELECT count(*) FROM trip WHERE {_function}({_args})"))

CASES += [
    # FILTER[ST_DWithin] -> PROJECT[ST_Distance] -> TOP_K variants
    # (q1_generic, q1_generic_desc and q1_generic_limit0 above are the base
    # shapes).
    ('metric_coords', True, 'iffftf', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d, ST_X(pickup), ST_Y(pickup),
               {EPOCH.format('pickup_ts')}, tip
        FROM trip WHERE ST_DWithin(pickup, {P}, 4.0)
        ORDER BY d DESC NULLS LAST, tip ASC NULLS FIRST, id LIMIT 7"""),
    ('metric_all', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d, id LIMIT 100"""),
    ('metric_zero_radius', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE ST_DWithin(pickup, {P}, 0.0) ORDER BY d, id LIMIT 5"""),
    ('metric_prefiltered', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE NOT (tip IS NULL) AND ST_DWithin(pickup, {P}, 3.0) ORDER BY d, id LIMIT 5"""),
    ('metric_prefiltered_empty', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE id < 0 AND ST_DWithin(pickup, {P}, 3.0) ORDER BY d, id LIMIT 5"""),
    ('metric_trip_constant', True, 'if', """
        SELECT t.id, ST_Distance(t.pickup, q.g) AS d
        FROM trip t, (SELECT pickup AS g FROM trip WHERE id = 1010 LIMIT 1) q
        WHERE ST_DWithin(t.pickup, q.g, 2.0) ORDER BY d, t.id LIMIT 6"""),
    ('metric_missing_constant', True, 'if', """
        SELECT t.id, ST_Distance(t.pickup, q.g) AS d
        FROM trip t, (SELECT pickup AS g FROM trip WHERE id < 0 LIMIT 1) q
        WHERE ST_DWithin(t.pickup, q.g, 2.0) ORDER BY d, t.id LIMIT 6"""),
    # ST_DWithin(Point rows, Point constant) per row, either operand order,
    # with radii the fused point metric cursor does not take (NaN, at or
    # above FLT_MAX) beside the largest one it takes (just below FLT_MAX);
    # PostgreSQL answers each. A negative infinite radius is its error.
    ('dwithin_unbounded_radius', True, 'ibbbbb', f"""
        SELECT id, ST_DWithin(pickup, {P}, 'Infinity'::float8),
               ST_DWithin({P}, pickup, 'NaN'::float8), ST_DWithin(pickup, {P}, 1e39),
               ST_DWithin(pickup, {P}, 3.4028234663852886e38),
               ST_DWithin(pickup, {P}, 3.4028234663852882e38)
        FROM trip ORDER BY id"""),
    ('dwithin_negative_infinite_radius', False, 'b', f"""
        SELECT ST_DWithin(pickup, {P}, '-Infinity'::float8) FROM trip"""),
    # FILTER[spatial predicate vs a constant] -> AGGREGATE variants (q3_generic
    # above is the base shape).
    ('sel_zone_vendor', False, 'siidfsn', """
        SELECT vendor, count(*), sum(passengers), min(fare), max(tip),
               max(vendor COLLATE "C"), avg(passengers)
        FROM trip WHERE ST_Intersects(pickup, (SELECT boundary FROM zone WHERE name = 'Z2'))
        GROUP BY vendor"""),
    ('sel_point_keyless', True, 'iidtfu', f"""
        SELECT count(*), sum(passengers), min(fare), {EPOCH.format('max(pickup_ts)')},
               avg(tip), {RIDE}
        FROM trip WHERE ST_DWithin(pickup, {P}, 2.5)"""),
    ('sel_covers_hole_rp', False, 'iidf', """
        SELECT passengers, count(*), max(fare), min(tip)
        FROM trip WHERE ST_Covers((SELECT boundary FROM zone WHERE name = 'hole'), pickup)
        GROUP BY passengers"""),
    ('sel_within_z1_month', True, 'tii', f"""
        SELECT {EPOCH.format("date_trunc('month', pickup_ts)")} AS m, count(*), sum(passengers)
        FROM trip WHERE ST_Within(pickup, (SELECT boundary FROM zone WHERE name = 'Z1'))
        GROUP BY 1 ORDER BY 1"""),
    ('sel_empty_grouped', False, 'si', """
        SELECT vendor, count(*) FROM trip
        WHERE ST_DWithin(pickup, ST_GeomFromText('POINT (100 100)'), 1.0) GROUP BY vendor"""),
    ('sel_empty_keyless', True, 'iif', """
        SELECT count(*), sum(passengers), max(tip) FROM trip
        WHERE ST_DWithin(pickup, ST_GeomFromText('POINT (100 100)'), 1.0)"""),
    # SUM over a millisecond Duration: exact in milliseconds, and an error
    # once the sum leaves the (microsecond) interval range (22008).
    ('sum_ride_ms', False, 'siu', f"""
        SELECT vendor, count(ride), {RIDE} FROM trip WHERE id < 1044 GROUP BY vendor"""),
    ('sum_ride_ms_overflow', True, 'u', f"""
        SELECT {RIDE} FROM trip WHERE id >= 1044"""),
    # Exactly at the interval range bounds (+-9223372036854775 ms) and one
    # millisecond past them.
    ('sum_ride_ms_max', True, 'u', f"""
        SELECT {RIDE} FROM trip WHERE id IN (1044, 1046)"""),
    ('sum_ride_ms_max_over', True, 'u', f"""
        SELECT {RIDE} FROM trip WHERE id IN (1044, 1046, 1047)"""),
    ('sum_ride_ms_min', True, 'u', f"""
        SELECT {RIDE} FROM trip WHERE id IN (1039, 1042)"""),
    ('sum_ride_ms_min_over', True, 'u', f"""
        SELECT {RIDE} FROM trip WHERE id IN (1036, 1039, 1042)"""),
    # FILTER -> PROJECT -> TOP_K with a Project item that raises on one row (1022,
    # inside the radius, not a winner): PostgreSQL computes this cheap item
    # below its top-N sort, for every row passing the filter, and raises;
    # cuGeo evaluates it on the winners only (recorded as lenient:
    # oracle_limit_row_error_cases.WINNER_ROWS).
    ('metric_raise_nonwinner', True, 'ifu', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d,
               {EPOCH.format(f"far_ts - {FAR_EARLIEST}")}
        FROM trip WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d, id LIMIT 5"""),
    ('metric_raise_winner', True, 'ifu', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d,
               {EPOCH.format(f"far_ts - {FAR_EARLIEST}")}
        FROM trip WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d, id LIMIT 11"""),
    # In descending distance order, then tip, trip 1022 is the second winner.
    ('metric_raise_winner_coords', True, 'iffftfu', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d, ST_X(pickup), ST_Y(pickup),
               {EPOCH.format('pickup_ts')}, tip,
               {EPOCH.format(f"far_ts - {FAR_EARLIEST}")}
        FROM trip WHERE ST_DWithin(pickup, {P}, 3.0)
        ORDER BY d DESC NULLS LAST, tip ASC NULLS FIRST, id LIMIT 5"""),
    ('metric_raise_outside', True, 'ifu', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d,
               {EPOCH.format(f"far_ts - {FAR_EARLIEST}")}
        FROM trip WHERE ST_DWithin(pickup, {P}, 2.5) ORDER BY d, id LIMIT 5"""),
    # LIMIT 0 does not pull its input in PostgreSQL (0 rows, no error), and
    # neither does the native TOP_K (see the executor test).
    ('metric_raise_limit0', True, 'ifu', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d,
               {EPOCH.format(f"far_ts - {FAR_EARLIEST}")}
        FROM trip WHERE ST_DWithin(pickup, {P}, 3.0) ORDER BY d, id LIMIT 0"""),
    # ST_Distance(pickup, P) / tip costs more than 10 x cpu_operator_cost
    # (ST_Distance's COST is 5000), so PostgreSQL evaluates it past its
    # Limit, on the winners only: trip 1020 (tip 0, the 12th nearest) raises
    # under LIMIT 12 and not under LIMIT 5.
    ('metric_postponed_enough', True, 'iff', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d, ST_Distance(pickup, {P}) / tip
        FROM trip WHERE ST_DWithin(pickup, {P}, 3.5) ORDER BY d, id LIMIT 5"""),
    ('metric_postponed_few', True, 'iff', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d, ST_Distance(pickup, {P}) / tip
        FROM trip WHERE ST_DWithin(pickup, {P}, 3.5) ORDER BY d, id LIMIT 12"""),
    # The region point count on a pre-filtered (unaligned) relation, and
    # COUNT of a nullable value.
    ('count_prefiltered_id', True, 'i', """
        SELECT count(id) FROM trip
        WHERE id < 1030
          AND ST_Intersects(pickup, (SELECT boundary FROM zone WHERE name = 'Z1'))"""),
    # COUNT of a value declared NOT NULL that is NULL on one row: ST_X of
    # trip 1005's EMPTY pickup (trips 1004-1013 have no NULL pickup).
    ('count_x_empty_pickup', True, 'i', """
        SELECT count(ST_X(pickup)) FROM trip
        WHERE id BETWEEN 1004 AND 1013
          AND ST_Intersects(dropoff, (SELECT boundary FROM zone WHERE name = 'Z1'))"""),
]

SQLSTATE_TO_STATUS = {
    '21000': 'CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION',  # more than one row in a scalar subquery
    '22003': 'CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE',   # value out of range: overflow
    '22008': 'CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE',  # interval/timestamp out of range
    '22012': 'CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO',             # division by zero
}

# SQLSTATE XX000 is ambiguous: only the recorded message classes select a
# native status. Unknown XX000 messages must fail generation.
XX000_STATUS = (
    ('WKB structure does not match expected size', 'CUGEO_GEOMETRY_CUDF_INVALID_WKB'),
    ('Tolerance cannot be less than zero', 'CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS'),
    ('Operation on mixed SRID geometries', 'CUGEO_GEOMETRY_CUDF_MIXED_SRID'),
    ('TopologyException', 'CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH'),
)

def error_status(sqlstate, message):
    """The native status of a case on which PostgreSQL raised `sqlstate`
    with `message`; SystemExit for an XX000 no XX000_STATUS entry names."""
    if sqlstate != 'XX000':
        return SQLSTATE_TO_STATUS[sqlstate]
    for fragment, status in XX000_STATUS:
        if fragment in message:
            return status
    raise SystemExit(f'PostgreSQL XX000 with no native status: {message!r}')

for _zone in ('Z1', 'Z2', 'hole', 'dup'):
    CASES.append((f'dwithin_rows_{_zone}', True, 'ibbbbb', f"""
        SELECT t.id, ST_DWithin(t.pickup, z.g, 0.0), ST_DWithin(z.g, t.pickup, 0.5),
               ST_DWithin(t.pickup, z.g, 1.25), ST_DWithin(z.g, t.pickup, 1e300),
               ST_DWithin(t.pickup, z.g, NULL::float8)
        FROM trip t, (SELECT boundary AS g FROM zone WHERE name = '{_zone}' LIMIT 1) z
        ORDER BY t.id"""))
CASES += [
    ('sel_dwithin_hole_rp', False, 'iid', """
        SELECT passengers, count(*), max(fare) FROM trip
        WHERE ST_DWithin((SELECT boundary FROM zone WHERE name = 'hole'), pickup, 0.5)
        GROUP BY passengers"""),
    ('sel_dwithin_z2_zero', True, 'ii', """
        SELECT count(*), sum(passengers) FROM trip
        WHERE ST_DWithin(pickup, (SELECT boundary FROM zone WHERE name = 'Z2'), 0.0)"""),
    ('sel_dwithin_none', True, 'i', """
        SELECT count(*) FROM trip
        WHERE ST_DWithin(pickup, (SELECT boundary FROM zone WHERE name = 'none'), 1.0)"""),
    ('sel_dwithin_negative', True, 'i', """
        SELECT count(*) FROM trip
        WHERE ST_DWithin(pickup, (SELECT boundary FROM zone WHERE name = 'Z1'), -1.0)"""),
]

FAR_SPAN = f"(SELECT vendor, pickup, far_ts - {FAR_EARLIEST} AS far_span FROM trip) s"
for _limit, _name in ((0, 'limit0'), (1, 'limit1')):
    CASES += [
        # PROJECT(far_span) -> AGGREGATE (keyless) -> LIMIT.
        (f'breaker_agg_{_name}', True, 'iu', f"""
            SELECT count(*), {EPOCH.format('sum(far_span)')} FROM {FAR_SPAN} LIMIT {_limit}"""),
        # PROJECT(vendor, far_span) -> AGGREGATE by vendor -> TOP_K by vendor.
        (f'breaker_agg_vendor_{_name}', True, 'siu', f"""
            SELECT vendor, count(*), {EPOCH.format('sum(far_span)')} FROM {FAR_SPAN}
            GROUP BY vendor ORDER BY vendor COLLATE "C" LIMIT {_limit}"""),
        # FILTER dwithin(P, 3) -> AGGREGATE by vendor -> TOP_K by vendor.
        (f'breaker_sel_vendor_{_name}', True, 'siu', f"""
            SELECT vendor, count(*), {EPOCH.format(f"sum(far_ts - {FAR_EARLIEST})")} FROM trip
            WHERE ST_DWithin(pickup, {P}, 3.0)
            GROUP BY vendor ORDER BY vendor COLLATE "C" LIMIT {_limit}"""),
        # FILTER dwithin(P, 3) -> keyless AGGREGATE -> LIMIT.
        (f'breaker_sel_{_name}', True, 'iu', f"""
            SELECT count(*), {EPOCH.format(f"sum(far_ts - {FAR_EARLIEST})")} FROM trip
            WHERE ST_DWithin(pickup, {P}, 3.0) LIMIT {_limit}"""),
    ]
# FILTER -> PROJECT -> TOP_K over a FILTER stage that raises (trip 1022):
# LIMIT 0 evaluates neither FILTER; LIMIT 5 raises.
for _limit, _name in ((0, 'limit0'), (5, 'limit5')):
    CASES.append((f'metric_raise_input_{_name}', True, 'if', f"""
        SELECT id, ST_Distance(pickup, {P}) AS d FROM trip
        WHERE (far_ts - {FAR_EARLIEST}) IS NOT NULL AND ST_DWithin(pickup, {P}, 3.0)
        ORDER BY d, id LIMIT {_limit}"""))

# Unordered pair results are bags. Ordered cases use left then right lineage
# ids to break ties independently of native pair delivery order.
SJ_TRIPS = '(1001, 1002, 1007, 1010, 1013, 1016, 1017, 1020, 1022, 1028, 1029, 1033, 1037, 1043)'
SJ_ZONES = '(2, 4, 5)'
SJ_TRIP_SPARSE = f'(SELECT * FROM trip WHERE id IN {SJ_TRIPS}) t'
SJ_ZONE_SPARSE = f'(SELECT * FROM zone WHERE zone_id IN {SJ_ZONES}) z'
# The Q4 shape (GROUP BY zone key, COUNT(*)) in both join-input orders and
# both SQL operand orders of each predicate.
for _name, _from, _on in (
        ('within', 'trip t JOIN zone z', 'ST_Within(t.pickup, z.boundary)'),
        ('contains', 'zone z JOIN trip t', 'ST_Contains(z.boundary, t.pickup)'),
        ('intersects', 'trip t JOIN zone z', 'ST_Intersects(t.pickup, z.boundary)'),
        ('intersects_rp', 'zone z JOIN trip t', 'ST_Intersects(z.boundary, t.pickup)'),
        ('covered_by', 'trip t JOIN zone z', 'ST_CoveredBy(t.pickup, z.boundary)'),
        ('covers', 'zone z JOIN trip t', 'ST_Covers(z.boundary, t.pickup)')):
    CASES.append((f'sj_q4_{_name}', False, 'ii', f"""
        SELECT z.zone_id, count(*) FROM {_from} ON {_on} GROUP BY z.zone_id"""))
CASES += [
    # Point-side values through the pair frame (lazy gather), with NULLs.
    ('sj_q4_values', False, 'iiid', """
        SELECT z.zone_id, count(*), sum(t.passengers), max(t.fare)
        FROM trip t JOIN zone z ON ST_Within(t.pickup, z.boundary) GROUP BY z.zone_id"""),
    # DWithin joins (FLOAT64 radius): 0 (= intersects), 0.5 (exact boundary
    # distances), 1.25 region-first, NULL (no pair), negative (XX000).
    ('sj_dwithin_zero', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_DWithin(t.pickup, z.boundary, 0.0) GROUP BY z.zone_id"""),
    ('sj_dwithin_count', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_DWithin(t.pickup, z.boundary, 0.5) GROUP BY z.zone_id"""),
    ('sj_dwithin_count_rp', False, 'ii', """
        SELECT z.zone_id, count(*) FROM zone z JOIN trip t
        ON ST_DWithin(z.boundary, t.pickup, 1.25) GROUP BY z.zone_id"""),
    ('sj_dwithin_null', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_DWithin(t.pickup, z.boundary, NULL::float8) GROUP BY z.zone_id"""),
    ('sj_dwithin_negative', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_DWithin(t.pickup, z.boundary, -1.0) GROUP BY z.zone_id"""),
    # PROJECT over PAIRS: a bag of pairs with values of both sides.
    ('sj_pairs_project', False, 'iisfi', """
        SELECT t.id, z.zone_id, z.name, ST_X(t.pickup), t.passengers
        FROM trip t JOIN zone z ON ST_CoveredBy(t.pickup, z.boundary)"""),
    ('sj_pairs_dwithin', False, 'ii', """
        SELECT t.id, z.zone_id FROM zone z JOIN trip t
        ON ST_DWithin(z.boundary, t.pickup, 0.75)"""),
    ('sj_pairs_intersects', False, 'ii', """
        SELECT t.id, z.zone_id FROM trip t JOIN zone z ON ST_Intersects(t.pickup, z.boundary)"""),
    # Sparse selections before the join: a Point-side FILTER (compacted
    # Point domain) and a region-side FILTER (selected index).
    ('sj_sparse_points', False, 'ii', f"""
        SELECT z.zone_id, count(*) FROM {SJ_TRIP_SPARSE} JOIN zone z
        ON ST_Within(t.pickup, z.boundary) GROUP BY z.zone_id"""),
    ('sj_sparse_points_pairs', False, 'ii', f"""
        SELECT t.id, z.zone_id FROM zone z JOIN {SJ_TRIP_SPARSE}
        ON ST_Contains(z.boundary, t.pickup)"""),
    ('sj_sparse_zones', False, 'ii', f"""
        SELECT z.zone_id, count(*) FROM trip t JOIN {SJ_ZONE_SPARSE}
        ON ST_Intersects(t.pickup, z.boundary) GROUP BY z.zone_id"""),
    ('sj_sparse_both_pairs', False, 'ii', f"""
        SELECT t.id, z.zone_id FROM {SJ_ZONE_SPARSE} JOIN {SJ_TRIP_SPARSE}
        ON ST_Covers(z.boundary, t.pickup)"""),
    ('sj_empty_zones', True, 'i', """
        SELECT count(*) FROM trip t JOIN (SELECT * FROM zone WHERE zone_id IN (99)) z
        ON ST_Intersects(t.pickup, z.boundary)"""),
    # SORT / TOP_K over PAIRS: the native key is only zone_id (resp. t.id);
    # ties break by the left input's row id (trip row = id - 1000, resp.
    # zone row = zone_id - 1), which the SQL spells out.
    ('sj_topk_zone_desc', True, 'ii', """
        SELECT t.id, z.zone_id FROM trip t JOIN zone z ON ST_Intersects(t.pickup, z.boundary)
        ORDER BY z.zone_id DESC, t.id LIMIT 7"""),
    ('sj_sort_trip', True, 'ii', """
        SELECT t.id, z.zone_id FROM zone z JOIN trip t ON ST_Covers(z.boundary, t.pickup)
        ORDER BY t.id, z.zone_id"""),
    # One join feeding two consumers (grouped and keyless counts).
    ('sj_two_consumers', False, 'iii', """
        WITH j AS (SELECT z.zone_id FROM trip t JOIN zone z
                   ON ST_Intersects(t.pickup, z.boundary))
        SELECT g.zone_id, g.n, s.total
        FROM (SELECT zone_id, count(*) AS n FROM j GROUP BY zone_id) g,
             (SELECT count(*) AS total FROM j) s"""),
    # A generic FILTER over PAIRS comparing both sides, then grouped values.
    ('sj_filter_cross', False, 'iii', """
        SELECT z.zone_id, count(*), sum(t.passengers) FROM trip t JOIN zone z
        ON ST_Intersects(t.pickup, z.boundary) WHERE z.zone_id < t.passengers
        GROUP BY z.zone_id"""),
    # A Text grouping key over PAIRS ('dup' is two zones).
    ('sj_text_key', False, 'si', """
        SELECT z.name COLLATE "C", count(*) FROM trip t JOIN zone z
        ON ST_Intersects(t.pickup, z.boundary) GROUP BY 1"""),
]

SJ2_LITERAL = 'POLYGON ((8.5 8.5, 9.5 8.5, 9.5 9.5, 8.5 9.5, 8.5 8.5))'
SJ2_JOIN_COUNT = """
        SELECT z.zone_id, count(*) FROM {t} JOIN {z}
        ON ST_Within(t.pickup, z.boundary) GROUP BY z.zone_id"""
CASES += [
    ('sj2_intra_zone', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_Within(t.pickup, z.boundary) AND ST_Within(t.dropoff, z.boundary)
        GROUP BY z.zone_id"""),
    ('sj2_intra_zone_pairs', False, 'ii', """
        SELECT t.id, z.zone_id FROM zone z JOIN trip t
        ON ST_Contains(z.boundary, t.pickup) AND ST_Intersects(z.boundary, t.dropoff)"""),
    ('sj2_residual_dwithin', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_Within(t.pickup, z.boundary) AND ST_DWithin(t.pickup, t.dropoff, 2.0)
        GROUP BY z.zone_id"""),
    ('sj2_od_matrix', False, 'iii', """
        SELECT zp.zone_id, zd.zone_id, count(*) FROM trip t
        JOIN zone zp ON ST_Within(t.pickup, zp.boundary)
        JOIN zone zd ON ST_Within(t.dropoff, zd.boundary) GROUP BY 1, 2"""),
    ('sj2_q11_core', False, 'i', """
        SELECT count(*) FROM trip t
        JOIN zone zp ON ST_Within(t.pickup, zp.boundary)
        JOIN zone zd ON ST_Within(t.dropoff, zd.boundary) WHERE zp.zone_id <> zd.zone_id"""),
    ('sj2_chain_point', False, 'i', """
        SELECT count(*) FROM zone z JOIN trip t ON ST_Within(t.pickup, z.boundary)
        JOIN zone z2 ON ST_Intersects(t.pickup, z2.boundary)"""),
    ('sj2_chain_region', False, 'i', """
        SELECT count(*) FROM zone z JOIN trip t ON ST_Within(t.pickup, z.boundary)
        JOIN trip t2 ON ST_Intersects(t2.pickup, z.boundary)"""),
    ('sj2_constant_cycle', False, 'ii', """
        WITH j AS (SELECT z.zone_id FROM trip t JOIN zone z ON ST_Within(t.pickup, z.boundary))
        SELECT j.zone_id, count(*) FROM j, (SELECT count(*) AS total FROM j) s
        WHERE j.zone_id < s.total GROUP BY j.zone_id"""),
    ('sj2_name_filter', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z="(SELECT * FROM zone WHERE name IN ('dup', 'hole')) z")),
    ('sj2_literal_prefilter', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z=f"(SELECT * FROM zone WHERE ST_Intersects("
                      f"ST_GeomFromText('{SJ2_LITERAL}'), boundary)) z")),
    ('sj2_literal_q3', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z=f"(SELECT * FROM zone WHERE ST_Intersects("
                      f"boundary, ST_GeomFromText('{Q3_POLYGON_WKT}'))) z")),
    ('sj2_topk_join', False, 'ii', SJ2_JOIN_COUNT.format(
        t='(SELECT * FROM trip ORDER BY tip DESC NULLS LAST, id LIMIT 12) t', z='zone z')),
    ('sj2_bottom_join', False, 'ii', SJ2_JOIN_COUNT.format(
        t='(SELECT * FROM trip ORDER BY tip ASC NULLS LAST, id LIMIT 9) t', z='zone z')),
    ('sj2_limit_join', False, 'ii', SJ2_JOIN_COUNT.format(
        t='(SELECT * FROM trip ORDER BY id LIMIT 20) t', z='zone z')),
    ('sj2_topk_x', True, 'if', """
        SELECT id, ST_X(pickup) FROM trip ORDER BY tip DESC NULLS LAST, id LIMIT 5"""),
]

SJ2_NULL_PREFILTER = "(SELECT * FROM zone_n WHERE {not_}ST_Intersects({a}, {b})) z"
CASES += [
    ('sj2_not_intra_zone', False, 'ii', """
        SELECT z.zone_id, count(*) FROM trip t JOIN zone z
        ON ST_Within(t.pickup, z.boundary) AND NOT ST_Within(t.dropoff, z.boundary)
        GROUP BY z.zone_id"""),
    ('sj2_null_region_join', False, 'ii', SJ2_JOIN_COUNT.format(t='trip t', z='zone_n z')),
    ('sj2_null_literal_prefilter', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z=SJ2_NULL_PREFILTER.format(
            not_='', a=f"ST_GeomFromText('{SJ2_LITERAL}')", b='boundary'))),
    ('sj2_null_literal_q3', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z=SJ2_NULL_PREFILTER.format(
            not_='', a='boundary', b=f"ST_GeomFromText('{Q3_POLYGON_WKT}')"))),
    ('sj2_null_literal_not', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z=SJ2_NULL_PREFILTER.format(
            not_='NOT ', a='boundary', b=f"ST_GeomFromText('{SJ2_LITERAL}')"))),
    ('sj2_null_literal_values', True, 'ib', f"""
        SELECT zone_id, ST_Intersects(boundary, ST_GeomFromText('{SJ2_LITERAL}'))
        FROM zone_n ORDER BY zone_id"""),
]

# Geometry merged by a breaker: zone_m's boundaries, as ISO WKB, kept by a
# SORT and a TOP_K (rows of the Point and region layouts in one result), and
# the trips' pickups kept by a SORT (every chunk in the Point layout).
ZONE_MIXED_WKB = "SELECT zone_id, encode(ST_AsBinary(boundary, 'NDR'), 'hex') FROM zone_m"
CASES += [
    ('bm_mixed_sort_wkb', True, 'is', ZONE_MIXED_WKB + ' ORDER BY zone_id DESC'),
    ('bm_mixed_top_k_wkb', True, 'is', ZONE_MIXED_WKB + ' ORDER BY zone_id DESC LIMIT 5'),
    ('bm_point_sort_xy', True, 'iff', """
        SELECT id, ST_X(pickup), ST_Y(pickup) FROM trip ORDER BY tip DESC NULLS LAST, id"""),
]

# Point consumers over a region-layout operand: zone_m merged by a breaker
# and filtered to its Point, EMPTY Point and NULL rows (zone_id 1, 3, 4, 6),
# then over every row (the predicates; ST_X refuses a Polygon row); and the
# trips' pickups, whose NULL-only streamed chunks decode in the region layout
# under a declared mask holding region families.
ZONE_MIXED_POINT_ROWS = ' WHERE zone_id IN (1, 3, 4, 6)'
ZONE_MIXED_PREDICATES = """
    SELECT zone_id,
           ST_DWithin(boundary, ST_GeomFromText('POINT (2 3)'), 1.5),
           ST_Within(boundary, ST_GeomFromText('POLYGON ((0 0, 5 0, 5 5, 0 5, 0 0))')),
           ST_Contains(ST_GeomFromText('POLYGON ((0 0, 5 0, 5 5, 0 5, 0 0))'), boundary)
    FROM zone_m"""
CASES += [
    ('bm_mixed_point_xy', True, 'iff',
     'SELECT zone_id, ST_X(boundary), ST_Y(boundary) FROM zone_m' + ZONE_MIXED_POINT_ROWS +
     ' ORDER BY zone_id'),
    ('bm_mixed_point_predicates', True, 'ibbb',
     ZONE_MIXED_PREDICATES + ZONE_MIXED_POINT_ROWS + ' ORDER BY zone_id'),
    ('bm_mixed_predicates', True, 'ibbb', ZONE_MIXED_PREDICATES + ' ORDER BY zone_id'),
    ('null_chunk_point_xy', True, 'iff', """
        SELECT id, ST_X(pickup), ST_Y(pickup) FROM trip ORDER BY id"""),
]

# The trips' pickups kept by a SORT, which merges streamed NULL-only chunks
# in the region layout into a region-layout column of the Point family
# alone: ST_DWithin's Point path and the Point/region predicates (a square
# with pickups on its edge x = 0).
REGION_POINT_SQUARE = "ST_GeomFromText('POLYGON ((0 0, 4 0, 4 5, 0 5, 0 0))')"
REGION_POINT_DWITHIN = "ST_DWithin(pickup, ST_GeomFromText('POINT (3.5 4)'), 2)"
CASES += [
    ('region_point_predicates', True, 'ibbb', f"""
        SELECT id, {REGION_POINT_DWITHIN}, ST_Within(pickup, {REGION_POINT_SQUARE}),
               ST_Contains({REGION_POINT_SQUARE}, pickup)
        FROM trip ORDER BY id"""),
    ('region_point_dwithin', True, 'ib',
     f'SELECT id, {REGION_POINT_DWITHIN} FROM trip ORDER BY id'),
]

# Per-row region x constant region topology predicates over zone_n (a NULL
# row included), region first; the native test also runs each with the
# constant first under the converse predicate. The constants: the hole's
# inner square (touches 'hole' along its ring and a 'dup' at a corner, lies
# in Z1) and a square holding every zone.
REGION_CONSTANTS = {
    'hole': 'POLYGON ((4 4, 6 4, 6 6, 4 6, 4 4))',
    'big': 'POLYGON ((-1 -1, 11 -1, 11 11, -1 11, -1 -1))',
}
REGION_CONSTANT_PREDICATES = ('Intersects', 'Contains', 'Within', 'Covers', 'CoveredBy',
                              'Touches')
CASES += [
    (f'rc_{p.lower()}_{name}', True, 'ib', f"""
        SELECT zone_id, ST_{p}(boundary, ST_GeomFromText('{wkt}'))
        FROM zone_n ORDER BY zone_id""")
    for p in REGION_CONSTANT_PREDICATES for name, wkt in REGION_CONSTANTS.items()
]
# The same constants as region-side prefilters of a SPATIAL_JOIN.
CASES += [
    ('sj2_big_covered_by', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z=f"(SELECT * FROM zone WHERE ST_CoveredBy("
                      f"boundary, ST_GeomFromText('{REGION_CONSTANTS['big']}'))) z")),
    ('sj2_hole_touches', False, 'ii', SJ2_JOIN_COUNT.format(
        t='trip t', z=f"(SELECT * FROM zone WHERE ST_Touches("
                      f"ST_GeomFromText('{REGION_CONSTANTS['hole']}'), boundary)) z")),
]

def _srid_dwithin(p, p_srid, q, q_srid, radius):
    return f'ST_DWithin(ST_SetSRID({p},{p_srid}),ST_SetSRID({q},{q_srid}),{radius}::float8)'

SRID_FILTER = 'SELECT id, passengers AS payload FROM (SELECT * FROM trip{only}) t WHERE {on}'
for _name, _only, _on in (
        ('4326', '', _srid_dwithin('pickup', 4326, 'dropoff', 4326, 5)),
        ('3857', '', _srid_dwithin('pickup', 3857, 'dropoff', 3857, 5)),
        ('mixed', '', _srid_dwithin('pickup', 4326, 'dropoff', 3857, 5)),
        ('zero_mixed', '', _srid_dwithin('pickup', 0, 'dropoff', 4326, 5)),
        ('negative', '', _srid_dwithin('pickup', 4326, 'dropoff', 3857, -1)),
        ('null', '', _srid_dwithin('pickup', 4326, 'dropoff', 3857, 'NULL')),
        ('guard', '', 'CASE WHEN TRUE THEN TRUE ELSE '
                      f"{_srid_dwithin('pickup', 4326, 'dropoff', 3857, 5)} END"),
        ('null_operand', ' WHERE id=1003', _srid_dwithin('pickup', 4326, 'dropoff', 3857, -1)),
        ('empty_operand', ' WHERE id=1005', _srid_dwithin('pickup', 4326, 'dropoff', 3857, 5)),
        ('empty_negative', ' WHERE id=1005', _srid_dwithin('pickup', 4326, 'dropoff', 3857, -1)),
        ('empty_covers', ' WHERE id=1005',
         'ST_Covers(ST_SetSRID(pickup,4326),ST_SetSRID(dropoff,3857))')):
    CASES.append((f'srid_filter_{_name}', False, 'ii', SRID_FILTER.format(only=_only, on=_on)))
SRID_JOIN = ('SELECT a.id AS a_id,b.id AS b_id,b.passengers AS payload FROM {a} a JOIN trip b '
             'ON {on}')
for _name, _a, _on in (
        ('4326', 'trip', _srid_dwithin('a.pickup', 4326, 'b.dropoff', 4326, 5)),
        ('3857', 'trip', _srid_dwithin('a.pickup', 3857, 'b.dropoff', 3857, 5)),
        ('mixed', 'trip', _srid_dwithin('a.pickup', 4326, 'b.dropoff', 3857, 5)),
        ('swapped', 'trip', _srid_dwithin('b.dropoff', 3857, 'a.pickup', 4326, 5)),
        ('zero_mixed', 'trip', _srid_dwithin('a.pickup', 0, 'b.dropoff', 4326, 5)),
        ('negative', 'trip', _srid_dwithin('a.pickup', 4326, 'b.dropoff', 3857, -1)),
        ('null', 'trip', _srid_dwithin('a.pickup', 4326, 'b.dropoff', 3857, 'NULL')),
        ('null_operand', '(SELECT * FROM trip WHERE id=1003)',
         _srid_dwithin('a.pickup', 4326, 'b.dropoff', 3857, -1)),
        ('empty_operand', '(SELECT * FROM trip WHERE id=1005)',
         _srid_dwithin('a.pickup', 4326, 'b.dropoff', 3857, 5)),
        ('empty_negative', '(SELECT * FROM trip WHERE id=1005)',
         _srid_dwithin('a.pickup', 4326, 'b.dropoff', 3857, -1))):
    CASES.append((f'srid_join_{_name}', False, 'iii', SRID_JOIN.format(a=_a, on=_on)))

CASES += [
    (f'top_k_rank_{int(desc)}_{int(first)}_{limit}', True, 'ifds',
     f'SELECT id, tip, fare, vendor FROM trip ORDER BY tip '
     f'{"DESC" if desc else "ASC"} NULLS {"FIRST" if first else "LAST"}, '
     f'fare {"ASC" if desc else "DESC"} NULLS {"LAST" if first else "FIRST"}, id '
     f'LIMIT {limit}')
    for desc in (False, True) for first in (False, True)
    for limit in (0, 1, 7, 48, 60)
]
