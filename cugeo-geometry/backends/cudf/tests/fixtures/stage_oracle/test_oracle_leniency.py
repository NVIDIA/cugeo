# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate  # noqa: E402

INC = Path(__file__).resolve().parent / 'stage_oracle.inc'

class OneWayInvariant(unittest.TestCase):
    def setUp(self):
        self.header = INC.read_text()
        self.outcomes = generate.recorded_outcomes(self.header)
        self.names = [name for name, *_ in generate.CASES]

    def test_every_recorded_case_is_read(self):
        self.assertGreater(len(self.outcomes), 0)
        self.assertEqual([o.name for o in self.outcomes], [name for name, *_ in generate.CASES])

    def test_every_recorded_case_holds_the_invariant(self):
        self.assertEqual(generate.leniency_violations(self.outcomes), [])

    def test_the_header_records_every_case(self):
        self.assertEqual(generate.header_violations(self.header, self.names), [])

    def test_a_header_without_cases_is_refused(self):
        self.assertEqual(generate.header_violations('inline Case const kCases[] = {\n\n};', []),
                         ['no case to record'])

    def test_a_header_without_its_closing_line_is_refused(self):
        end = self.header.index('\n};', self.header.index('inline Case const kCases[] = {\n'))
        self.assertEqual(generate.header_violations(self.header[:end + 1], self.names),
                         ['the kCases block is not closed'])

    def test_a_block_line_that_is_no_case_is_refused(self):
        start = self.header.index('inline Case const kCases[] = {\n')
        stray = self.header.replace('inline Case const kCases[] = {\n',
                                    'inline Case const kCases[] = {\n  // stray\n', 1)
        self.assertNotEqual(stray, self.header)
        self.assertGreater(stray.index('  // stray'), start)
        self.assertEqual(generate.header_violations(stray, self.names),
                         ['1 kCases block lines are not case entries'])

    def test_a_truncated_header_is_refused(self):
        last = self.header.rindex('\n  {"' + self.names[-1] + '", ')
        truncated = self.header[:last] + self.header[self.header.index('\n', last + 1):]
        self.assertNotEqual(truncated, self.header)
        self.assertTrue(generate.header_violations(truncated, self.names))

    def test_an_entry_without_its_reference_fields_is_refused(self):
        entry = re.search(r'^  \{"' + re.escape(self.names[0]) + r'", .*$', self.header, re.M)
        stripped = re.sub(r', "CUGEO_GEOMETRY_CUDF_\w+", (?:nullptr|".*")\},$', '},', entry[0])
        self.assertNotEqual(stripped, entry[0])
        missing = self.header.replace(entry[0], stripped)
        problems = generate.header_violations(missing, self.names)
        self.assertTrue(any('lack a recorded reference status' in p for p in problems), problems)

    def test_the_leniency_class_is_the_marked_cases(self):
        recorded = {o.name for o in self.outcomes if o.lenient}
        self.assertEqual(recorded, generate.LENIENT)
        self.assertGreater(len(recorded), 0)

    def test_delivery_models_cannot_be_missing_or_changed(self):
        start = self.header.index(generate.DELIVERY_OPEN)
        end = self.header.index('\n};', start) + len('\n};')
        missing = self.header[:start] + self.header[end:]
        self.assertTrue(generate.header_violations(missing, self.names))
        block = self.header[start:end]
        self.assertIn('CUGEO_GEOMETRY_CUDF_MIXED_SRID', block)
        changed = self.header[:start] + block.replace('CUGEO_GEOMETRY_CUDF_MIXED_SRID',
            'CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE', 1) + self.header[end:]
        self.assertTrue(generate.header_violations(changed, self.names))

    def test_raising_where_postgresql_returns_rows_fails(self):
        planted = generate.Outcome('planted', 'CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO', 'CUGEO_GEOMETRY_CUDF_SUCCESS', False)
        problems = generate.leniency_violations(self.outcomes + [planted])
        self.assertEqual(len(problems), 1)
        self.assertIn('planted', problems[0])

    def test_answering_where_postgresql_raises_outside_the_class_fails(self):
        planted = generate.Outcome('planted', 'CUGEO_GEOMETRY_CUDF_SUCCESS', 'CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO', False)
        problems = generate.leniency_violations(self.outcomes + [planted])
        self.assertEqual(len(problems), 1)
        self.assertIn('planted', problems[0])

    def test_a_marked_case_that_is_not_a_leniency_fails(self):
        for status, reference in (('CUGEO_GEOMETRY_CUDF_SUCCESS', 'CUGEO_GEOMETRY_CUDF_SUCCESS'),
                                  ('CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO', 'CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO')):
            planted = generate.Outcome('planted', status, reference, True)
            self.assertEqual(len(generate.leniency_violations([planted])), 1, (status, reference))

    def test_a_marked_leniency_passes(self):
        planted = generate.Outcome('planted', 'CUGEO_GEOMETRY_CUDF_SUCCESS', 'CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO', True)
        self.assertEqual(generate.leniency_violations([planted]), [])

if __name__ == '__main__':
    unittest.main()
