# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pair_case_compare as check  # noqa: E402
import oracle_pair_cases as pairs  # noqa: E402
import pair_oracle_model as m  # noqa: E402

def pg_text(value):
    """An expected cell rendered as psql would print it."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 't' if value else 'f'
    if isinstance(value, float):
        if math.isnan(value):
            return 'NaN'
        if math.isinf(value):
            return 'Infinity' if value > 0 else '-Infinity'
        return repr(value)
    return str(value)

def as_result(case):
    if isinstance(case.expect, pairs.PairError):
        return dict(error=case.expect.sqlstate, message='prefix: ' + case.expect.contains)
    return dict(rows=[[pg_text(v) for v in row] for row in case.expect])

def by_name(name):
    return next(c for c in pairs.PAIR_CASES if c.name == name)


def metric_controls():
    """Independent reference perturbations, shared by Python/native grader probes."""
    controls = []
    def add(label, case, rows, accepted):
        controls.append((label, case, {'rows': [[pg_text(v) for v in r] for r in rows]}, accepted))
    def sorted_rows(case, rows):
        return m.order_by(rows, *case.grading.keys)
    c = by_name('pp_q7_big')
    for column, value, accepted, label in ((2, 9e-15, True, 'raw-floor propagation'),
                                         (2, 5e-10, True, 'within scaled budget'),
                                         (2, 2e-9, False, 'outside scaled budget'),
                                         (3, 5e-15, False, 'gross tiny ratio')):
        rows = [list(r) for r in c.expect]
        index = next(i for i,r in enumerate(rows) if r[0] == (1 if column == 3 else 2))
        rows[index][column] = value
        add(label, c, sorted_rows(c, rows), accepted)
    rows = [list(r) for r in c.expect]
    i = next(i for i,r in enumerate(rows) if r[0] == 1)
    error = next(e[3] for r,e in zip(c.grading.rows,c.grading.errors) if r[0] == 1)
    rows[i][3] += error / 2
    add('within tiny ratio budget', c, sorted_rows(c, rows), True)
    c = by_name('pp_q7_slack')
    empty = [list(r) for r in c.expect]
    next(r for r in empty if r[0] == 27)[1] = 1e-300
    add('EMPTY cancellation remains exact', c, empty, False)
    # Independent 3-4-5 segment, plus 1.5 minus exact 6.5: a genuine cancellation.
    error = m.slack_error(5.0, 6.5)
    c = c._replace(expect=[(1, 0.0)], grading=pairs.MetricGrading([(1, 0.0)], [(-1.0,error)],
                   ((1,True,False),(0,False,False))))
    for factor, accepted in ((0.5, True), (2.0, False)):
        add(f'cancellation {factor}', c, [[1,factor*error]], accepted)
    c = by_name('pp_q7')
    rows = [list(r) for r in c.expect]
    i = next(i for i,r in enumerate(rows) if r[0] == 54)
    previous = next(r[3] for r in rows if r[0] == 53)
    rows[i][3] = math.nextafter(previous, math.inf)
    add('one-ulp key crossing', c, sorted_rows(c,rows), True)
    add('actual keys unsorted', c, rows, False)
    c = by_name('pp_q7')
    rows = [list(r) for r in c.expect]
    a = next(i for i,r in enumerate(rows) if r[0] == 9)
    b = next(i for i,r in enumerate(rows) if r[0] == 17)
    rows[a], rows[b] = rows[b], rows[a]
    add('exact secondary tie-breaker', c, rows, False)
    c = by_name('pp_q7_limit7')._replace(expect=by_name('pp_q7_limit7').expect[:4])
    rows = [list(r) for r in c.expect]
    rows[-1] = list(next(r for r in c.grading.rows if r[0] == 17))
    add('possible omitted-key boundary tie', c, rows, True)
    rows[-1][3] = math.nextafter(rows[-1][3], math.inf)
    add('permitted boundary crossing', c, sorted_rows(c, rows), True)
    rows = [list(r) for r in c.expect]
    rows[-1] = list(next(r for r in c.grading.rows if r[0] == 90))
    add('missing required prefix row', c, sorted_rows(c, rows), False)
    rows = [list(r) for r in c.expect]
    rows[-1] = rows[-2]
    add('duplicate occurrence', c, rows, False)
    return controls


def quotient_controls():
    """Contract-derived half-line and required-prefix controls over retained inputs."""
    controls = []
    def add(label, c, rows, accepted):
        rows = m.order_by(rows, *c.grading.keys)
        controls.append((label, c, dict(rows=[[pg_text(v) for v in row] for row in rows]), accepted))
    for name, identity, inside in (('pp_q7_distance', 15, 1e14),
                                  ('pp_q7_big', 2, 2e9), ('pp_q7_big_distance', 2, 2e9)):
        c = by_name(name)
        index = next(i for i,r in enumerate(c.grading.rows) if r[0] == identity)
        floor = c.grading.minimum_magnitudes[index][3]
        for value, accepted in ((1e-300, False), (inside, True), (floor, True),
                                (math.nextafter(floor, 0.0), False),
                                (0.0, False), (-inside, False),
                                (math.inf, False), (math.nan, False), (None, False)):
            rows = [list(row) for row in c.expect]
            next(row for row in rows if row[0] == identity)[3] = value
            add(f'{name} ratio {value}', c, rows, accepted)
    c = by_name('pp_q7_distance')
    runner_up = next(row for row in c.expect if row[0] == 70)
    limited = c._replace(expect=c.expect[:1])
    add('omitted required tiny-distance row', limited, [list(runner_up)], False)
    # Negating exact numerators mirrors the same independent population under ASC.
    g = c.grading
    indices = [i for i,r in enumerate(g.rows) if r[0] in (15,70)]
    rows = [(g.rows[i][0], -g.rows[i][1], g.rows[i][2], -g.rows[i][3]) for i in indices]
    keys = ((3, False, False), (1, True, True), (0, False, False))
    g = pairs.MetricGrading(rows, [g.errors[i] for i in indices], keys, g.signed,
                           [g.minimum_magnitudes[i] for i in indices])
    c = c._replace(expect=m.order_by(rows, *keys), grading=g)
    for value, accepted in ((-1e-300, False), (-1e14, True), (1e14, False)):
        changed = [list(row) for row in c.expect]
        next(row for row in changed if row[0] == 15)[3] = value
        add(f'negative ASC quotient {value}', c, changed, accepted)
    add('negative ASC required prefix', c._replace(expect=c.expect[:1]),
        [list(next(row for row in c.expect if row[0] == 70))], False)
    return controls


class Structure(unittest.TestCase):
    def test_names_unique_and_prefixed(self):
        names = [c.name for c in pairs.PAIR_CASES]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(n.startswith('pp_') for n in names))

    def test_names_do_not_collide_with_registered_cases(self):
        import oracle_join_cases
        registered = {c[0] for c in oracle_join_cases.CASES}
        self.assertFalse(registered & {c.name for c in pairs.PAIR_CASES})

    def test_types_tolerance_and_widths(self):
        for c in pairs.PAIR_CASES:
            with self.subTest(c.name):
                self.assertTrue(set(c.types) <= set('idfbs'))
                self.assertTrue(all(c.types[i] == 'f' for i in c.tolerance + c.metrics))
                if not c.ordered:
                    self.assertEqual(c.tolerance, ())
                if isinstance(c.expect, list):
                    self.assertTrue(all(len(r) == len(c.types) for r in c.expect))
                else:
                    self.assertIn(c.expect.sqlstate, {'22003', '22012', 'XX000'})
                self.assertEqual(len(c.generator_tuple()), 4)

    def test_generated_metric_grading_matches_model(self):
        import generate
        generate.metric_grading_file(check=True)
        for c in pairs.PAIR_CASES:
            if c.grading is not None:
                self.assertEqual(len(c.grading.rows),len(c.grading.errors))
                self.assertEqual(len({r[0] for r in c.grading.rows}),len(c.grading.rows))

    def test_generator_runs_only_its_explicit_arguments(self):
        import generate
        for arguments, checked in ((["metric-grading"], False), (["metric-grading", "--check"], True)):
            with self.subTest(arguments), mock.patch.object(generate, "metric_grading_file") as grading:
                generate.main(arguments)
                grading.assert_called_once_with(check=checked)
        for arguments in ([], ["unknown"], ["--check"], ["metric-grading", "--unknown"],
                          ["metric-grading", "--check", "extra"]):
            with self.subTest(arguments), mock.patch.object(generate, "metric_grading_file") as grading:
                with self.assertRaises(SystemExit):
                    generate.main(arguments)
                grading.assert_not_called()
        completed = subprocess.run([sys.executable, generate.__file__, "unknown"],
                                   text=True, capture_output=True, check=False)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("usage:", completed.stderr)

    def test_tables_are_prefixed_and_loadable(self):
        statements = pairs.load_statements(pairs.PAIR_TABLES)
        self.assertTrue(all(name.startswith('pp_') for name, _, _ in pairs.PAIR_TABLES))
        names = {name for name, _, _ in pairs.PAIR_TABLES}
        for statement in statements:
            target = statement.replace('IF EXISTS ', '').split()[2].split('(')[0].rstrip(';')
            self.assertIn(target, names, statement)

    def test_every_error_kind_is_covered(self):
        errors = {(c.expect.sqlstate, c.expect.contains.split(':')[-1].strip())
                  for c in pairs.PAIR_CASES if isinstance(c.expect, pairs.PairError)}
        self.assertIn(('22003', 'overflow'), errors)
        self.assertIn(('22003', 'underflow'), errors)

    def test_non_dyadic_shapes_are_convex(self):
        for _, _, geom in pairs.PP_BLDG_ND:
            ring = geom[1][0][0]
            turns = [(b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
                     for a, b, c in zip(ring, ring[1:], ring[2:] + ring[1:2])]
            self.assertTrue(all(t > 0 for t in turns) or all(t < 0 for t in turns))

class Compare(unittest.TestCase):
    """compare() accepts the expectation itself and rejects each kind of error."""

    def test_every_expectation_matches_itself(self):
        for c in pairs.PAIR_CASES:
            with self.subTest(c.name):
                self.assertEqual(check.compare(c, as_result(c)), [])

    def test_documented_differences_differ_from_postgis(self):
        differences = [c for c in pairs.PAIR_CASES if c.postgis is not None]
        for c in differences:
            with self.subTest(c.name):
                self.assertNotIsInstance(c.expect, pairs.PairError)
                postgis = c._replace(expect=c.postgis)
                self.assertEqual(check.compare_postgis(c, as_result(postgis)), [])
                self.assertTrue(check.compare_postgis(c, as_result(c)))

    def mutated(self, name, row, column, value):
        c = by_name(name)
        result = as_result(c)
        result['rows'][row][column] = value
        return check.compare(c, result)

    def test_rejects_zero_sign(self):
        c = by_name('pp_q7')
        row = next(i for i, r in enumerate(c.expect) if r[3] == 0 and math.copysign(1, r[3]) < 0)
        self.assertTrue(self.mutated('pp_q7', row, 3, '0'))

    def test_metric_tolerance_preserves_exact_columns(self):
        c = by_name('pp_q7')
        row = next(i for i, r in enumerate(c.expect) if r[2] is not None and math.isfinite(r[2]))
        self.assertEqual(self.mutated('pp_q7', row, 2,
                                      repr(math.nextafter(c.expect[row][2], 0))), [])
        self.assertTrue(self.mutated('pp_q7', row, 2, repr(c.expect[row][2] * 1.0000000001)))
        self.assertTrue(self.mutated('pp_q7', row, 0, '-999'))
        self.assertTrue(self.mutated('pp_q7', 0, 2, None))  # NaN row: NULL is not NaN

    def test_tolerance_accepts_ulps_only_where_tagged(self):
        c = by_name('pp_q9_non_dyadic')
        near = repr(math.nextafter(c.expect[0][4], math.inf))
        self.assertEqual(self.mutated('pp_q9_non_dyadic', 0, 4, near), [])
        self.assertTrue(self.mutated('pp_q9_non_dyadic', 0, 4, repr(c.expect[0][4] * 1.001)))
        self.assertTrue(self.mutated('pp_q9_non_dyadic', 0, 0, '0'))

    def test_rejects_one_ulp_in_untagged_float(self):
        c = by_name('pp_f8_add_sub')
        self.assertNotIn(1, c.metrics + c.tolerance)
        c = c._replace(types='if', expect=[c.expect[0][:2]])
        result = as_result(c)
        result['rows'][0][1] = repr(math.nextafter(c.expect[0][1], math.inf))
        self.assertTrue(check.compare(c, result))

    def test_rejects_nan_null_and_decimal_scale(self):
        self.assertTrue(self.mutated('pp_f8_add_sub', 0, 1, 'NaN'))
        self.assertTrue(self.mutated('pp_f8_add_sub', 0, 1, None))
        self.assertTrue(self.mutated('pp_q7', 0, 1, '9999999999.9999'))

    def test_rejects_row_order_and_bag_content(self):
        c = by_name('pp_q9_limit10')
        result = as_result(c)
        result['rows'][8], result['rows'][9] = result['rows'][9], result['rows'][8]
        self.assertTrue(check.compare(c, result))
        c = by_name('pp_q9_overlap_only')
        result = as_result(c)
        result['rows'][0][2] = '99'
        self.assertTrue(check.compare(c, result))
        result = as_result(c)
        result['rows'].reverse()
        self.assertEqual(check.compare(c, result), [])

    def test_metric_bag_tolerance_preserves_identity_and_classifications(self):
        c = by_name('pp_metric_bag')
        result = as_result(c)
        row = next(i for i, r in enumerate(c.expect) if r[1] and math.isfinite(r[1]))
        result['rows'][row][1] = repr(math.nextafter(c.expect[row][1], math.inf))
        result['rows'].reverse()
        self.assertEqual(check.compare(c, result), [])
        self.assertTrue(self.mutated(c.name, row, 1, repr(c.expect[row][1] * 1.001)))
        self.assertTrue(self.mutated(c.name, row, 0, '-999'))
        self.assertTrue(self.mutated(c.name, row, 1, 'Infinity'))
        tiny = next(i for i,r in enumerate(c.expect) if r[0] == 15)
        self.assertTrue(self.mutated(c.name, tiny, 2, '-1e-200'))
        zero = next(i for i, r in enumerate(c.expect) if r[1] == 0)
        self.assertTrue(self.mutated(c.name, zero, 1, '-0'))
        self.assertTrue(self.mutated(c.name, zero, 1, '1e-300'))
        self.assertTrue(self.mutated(c.name, zero, 1, None))

    def test_quotient_one_sided_controls(self):
        for label, case, result, accepted in quotient_controls():
            with self.subTest(label):
                problems = check.compare(case, result)
                self.assertEqual(not problems, accepted, problems)

    def test_propagation_order_and_limit_controls(self):
        for label, case, result, accepted in metric_controls():
            with self.subTest(label):
                problems = check.compare(case, result)
                self.assertEqual(not problems, accepted, problems)

    def test_changed_reference_row_fails_comparison(self):
        case = pairs.PairCase("reference", True, "i", (), "SELECT 1", [(1,)])
        self.assertEqual(check.compare_postgis(case, {"rows": [["1"]]}), [])
        self.assertTrue(check.compare_postgis(case, {"rows": [["2"]]}))

    def test_reference_metric_comparison_stays_exact(self):
        case = pairs.PairCase("reference_metric", True, "if", (), "SELECT 1, 5::float8", [(1, 5.)])
        grading = pairs.MetricGrading(case.expect, [(-1., 5e-14)], ((0, False, False),), (1,))
        changed = {"rows": [["1", repr(math.nextafter(5., 6.))]]}
        for metric_case in (case._replace(metrics=(1,)), case._replace(grading=grading)):
            with self.subTest(metric_case):
                self.assertEqual(check.compare(metric_case, changed), [])
                self.assertEqual(check.compare_postgis(metric_case, {"rows": [["1", "5"]]}), [])
                self.assertTrue(check.compare_postgis(metric_case, changed))

    def test_rejects_wrong_error(self):
        c = by_name('pp_f8_e_div_unf')
        self.assertTrue(check.compare(c, dict(error='22003', message='value out of range: '
                                                                      'overflow')))
        self.assertTrue(check.compare(c, dict(rows=[['33', '0']])))
        self.assertTrue(check.compare(by_name('pp_f8_add_sub'),
                                      dict(error='22003', message='overflow')))

class Model(unittest.TestCase):
    def test_quotient_floor_is_outward(self):
        from decimal import localcontext
        with localcontext() as ctx:
            ctx.prec = 400
            for numerator, denominator, error in ((2., 1e-25, 1e-9),
                    (-2., 1e-25, 1e-9), (2., -1e-25, 1e-9),
                    (99999.99999, 1e-195, 1.1111111111111117e-9),
                    (2., 1., 1.)):
                bound = abs(Decimal(numerator)) / (abs(Decimal(denominator)) + Decimal(error))
                floor = m.ratio_minimum_magnitude(numerator, denominator, error)
                self.assertGreater(floor, 0)
                self.assertLessEqual(Decimal(floor), bound)
                self.assertLess(bound - Decimal(floor), 4 * Decimal(math.ulp(float(bound))))
        for operands in ((0.,1.,2.), (2.,0.,1.), (2.,1.,0.5), (None,1.,2.),
                         (2.,None,2.), (math.inf,1.,2.), (2.,math.inf,2.)):
            self.assertEqual(m.ratio_minimum_magnitude(*operands), 0.)

    def test_filtering_conjunction_absorbs_either_operand_error(self):
        def error(a, b):
            raise m.PgError('22012', 'division by zero')
        for guard in (lambda a, b: False, lambda a, b: None):
            for terms in ((guard, error), (error, guard)):
                self.assertFalse(pairs.conjunction(*terms)(None, None))

    def test_existence_witness_absorbs_other_pairs_errors(self):
        def condition(a, b):
            if b[0] == 2:
                raise m.PgError('22012', 'division by zero')
            return True
        for right in ([(1, None), (2, None)], [(2, None), (1, None)]):
            for join, expected in (('semi', [(7,)]), ('anti', [])):
                self.assertEqual(list(pairs.nested_loop([(7, None)], right, join, condition)),
                                 expected)
                self.assertEqual(pairs.unordered_delivery_errors(
                    [(7, None)], right, join, condition, 1), ())

    def test_left_limit_delivery_error_keeps_full_clean_result(self):
        c = by_name('pp_limit_intersects_srid_left_enough')
        self.assertEqual(c.expect, [(31, None)])
        self.assertEqual(len(c.delivery_errors), 1)
        self.assertEqual(c.delivery_errors[0].sqlstate, 'XX000')
        self.assertIn('mixed SRID', c.delivery_errors[0].contains)
        few = by_name('pp_limit_intersects_srid_left_few')
        self.assertIsInstance(few.expect, pairs.PairError)
        self.assertEqual(few.delivery_errors, ())

    def test_float8_rules(self):
        self.assertTrue(math.isnan(m.div(math.nan, 0.0)))
        self.assertRaises(m.PgError, m.div, 1.0, -0.0)
        self.assertEqual(m.div(5.0, math.inf), 0.0)
        self.assertEqual(m.div(math.inf, 9e-6), math.inf)
        self.assertIsNone(m.nullif(-0.0, 0.0))
        self.assertIsNone(m.nullif(math.nan, math.nan))
        self.assertTrue(math.isnan(m.nullif(math.nan, 0.0)))
        self.assertTrue(math.isnan(m.add(-math.inf, math.inf)))

    def test_point_pair_metric(self):
        self.assertEqual(m.makeline_length((0.0, 0.0), (1e-200, 1e-200)), 0.0)
        self.assertEqual(m.makeline_length((0.0, 0.0), (1e200, 0.0)), math.inf)
        self.assertEqual(m.makeline_length((1.0, 2.0), m.EMPTY), 0.0)
        self.assertIsNone(m.point_distance((1.0, 2.0), m.EMPTY))
        self.assertIsNone(m.point_distance((0.0, 0.0), (m.FLT_MAX, 0.0)))
        below = math.nextafter(m.FLT_MAX, 0)
        self.assertEqual(m.point_distance((0.0, 0.0), (below, 0.0)), below)
        # NULL unless strictly below FLT_MAX, so a NaN distance is NULL too.
        self.assertIsNone(m.point_distance((0.0, 0.0), (math.nan, 1.0)))
        self.assertTrue(math.isnan(m.makeline_length((0.0, 0.0), (math.nan, 1.0))))

    def test_boundary_rows_are_pinned(self):
        keys = {k for k, _, _, _ in pairs.PP_TRIP}
        self.assertTrue({53, 54} <= keys)
        self.assertIn(45, {k for k, _, _, _ in pairs.PP_TRIP_NONFINITE})
        # Only pp_trip_nonfinite holds non-finite XY.
        for table in (pairs.PP_TRIP, pairs.PP_TRIP_BIG):
            for _, _, a, b in table:
                for geom in (a, b):
                    if geom is not None and geom[0] == 'POINT':
                        self.assertTrue(math.isfinite(geom[1]) and math.isfinite(geom[2]))
        self.assertIn((16, 'ok'), {(r[0], r[1]) for r in pairs.PP_F8
                                   if math.isnan(r[2] or 0) and math.isnan(r[3] or 0)})

    def test_ewkb(self):
        self.assertEqual(pairs.wkb(pairs.empty_pt(4326))[:18], '0101000020e6100000')
        self.assertEqual(pairs.wkb(pairs.poly(pairs.sq(0, 0, 1, 1), srid=4326))[:18],
                         '0103000020e6100000')
        self.assertEqual(pairs.wkb(pairs.EMPTY_POLY), '010300000000000000')

    def test_negative_radius_is_data_dependent(self):
        self.assertEqual(pairs.dwithin_counts(-1.0, []), [])
        self.assertEqual(pairs.dwithin_counts(-1.0, [(1, '1', None, None)]), [])
        with self.assertRaises(m.PgError):
            pairs.dwithin_counts(-1.0, [(1, '1', pairs.EMPTY_PT, None)])

    def test_order(self):
        rows = [(1, 0.0), (2, None), (3, math.nan), (4, -0.0), (5, math.inf)]
        self.assertEqual([r[0] for r in m.order_by(rows, (1, True, None), (0, False, None))],
                         [2, 3, 5, 1, 4])
        self.assertEqual([r[0] for r in m.order_by(rows, (1, False, None), (0, True, None))],
                         [4, 1, 5, 3, 2])
        self.assertEqual(m.sort_key(Decimal('1'), True) < m.sort_key(Decimal('0'), True), True)

if __name__ == '__main__':
    unittest.main()
