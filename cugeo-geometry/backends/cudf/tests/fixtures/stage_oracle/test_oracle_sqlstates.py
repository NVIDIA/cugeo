# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate  # noqa: E402

INC = Path(__file__).resolve().parent / 'stage_oracle.inc'
VALUE_DOMAIN = (
    ('22003', 'CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE'),
    ('22008', 'CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE'),
    ('22012', 'CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO'),
)
WINDOW_ARGUMENTS = (
    ('22014', 'CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT'),
    ('22013', 'CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE'),
)

def recorded_errors() -> dict[str, tuple[str, str]]:
    """Each error case of the checked-in oracle: its name to (SQLSTATE, native status)."""
    text = INC.read_text()
    sqlstates = dict(re.findall(r'^// (\w+): SQLSTATE (\w{5})$', text, re.MULTILINE))
    statuses = {o.name: o.status for o in generate.recorded_outcomes(text)}
    return {name: (sqlstate, statuses[name]) for name, sqlstate in sqlstates.items()}

class SqlstateStatus(unittest.TestCase):
    def test_value_domain_sqlstates_map_to_the_exact_conditions(self):
        for sqlstate, status in VALUE_DOMAIN:
            with self.subTest(sqlstate=sqlstate):
                self.assertEqual(generate.error_status(sqlstate, ''), status)

    def test_an_unmapped_sqlstate_is_refused(self):
        with self.assertRaises(KeyError):
            generate.error_status('22P02', 'invalid input syntax')

    def test_window_argument_sqlstates_map_to_the_exact_conditions(self):
        for sqlstate, status in WINDOW_ARGUMENTS:
            with self.subTest(sqlstate=sqlstate):
                self.assertEqual(generate.error_status(sqlstate, ''), status)

    def test_the_oracle_records_the_exact_window_argument_conditions(self):
        errors = recorded_errors()
        for sqlstate, status in WINDOW_ARGUMENTS:
            with self.subTest(sqlstate=sqlstate):
                statuses = {code for state, code in errors.values() if state == sqlstate}
                self.assertEqual(statuses, {status})

    def test_file_window_native_conditions_match_the_recorded_postgresql_errors(self):
        statuses = dict(WINDOW_ARGUMENTS)
        fixtures = generate.ROOT / 'crates/execution/tests/fixtures'
        for fixture in ('window-functions', 'window-ranges'):
            manifest = json.loads((fixtures / fixture / 'manifest.json').read_text())
            checked = set()
            for error in manifest['errors']:
                name = error['name']
                sqlstate = error['postgresql']['sqlstate']
                if sqlstate not in statuses or not error['code'].startswith('CUGEO_GEOMETRY_CUDF_'):
                    continue
                checked.add(name)
                with self.subTest(fixture=fixture, case=name):
                    status = statuses[sqlstate]
                    self.assertEqual(error['code'], status)
                    self.assertEqual(error['sqlstate'], sqlstate)
                    self.assertIsNone(error['divergence'])
            self.assertTrue(checked, f'{fixture}: no native window condition checked')

    def test_the_oracle_holds_an_error_case_of_each_value_domain_sqlstate(self):
        errors = recorded_errors()
        self.assertTrue(errors, 'the oracle records no error case')
        for sqlstate, status in VALUE_DOMAIN:
            with self.subTest(sqlstate=sqlstate):
                statuses = {code for state, code in errors.values() if state == sqlstate}
                self.assertEqual(statuses, {status})

if __name__ == '__main__':
    unittest.main()
