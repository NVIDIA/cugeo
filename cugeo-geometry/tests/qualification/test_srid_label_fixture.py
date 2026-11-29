# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for captured scalar and table SRID/WKB reference corpora. Tier: merge."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import srid_label_fixture as fixture  # noqa: E402
import srid_label_rows as rows  # noqa: E402
from geometry_makevalid_oracle import decode  # noqa: E402


class SridLabelFixtureTests(unittest.TestCase):
    def test_sdk_check_uses_retained_answers(self) -> None:
        with mock.patch("sys.argv", ["srid_label_fixture.py", "sdk-check"]):
            fixture.main()

    def test_check_modes_need_no_reference(self) -> None:
        for mode in ("check", "rows-check"):
            with self.subTest(mode=mode), mock.patch("sys.argv", ["srid_label_fixture.py", mode]):
                fixture.main()

    def test_checked_in_manifest_has_complete_reference_answers(self) -> None:
        saved = fixture.inspect()
        self.assertEqual(fixture.SDK_HEADER.read_text(), fixture.sdk_header())
        fixture.oracle_manifest.check_identity(saved["reference"])
        for key in ("cases", "invalid"):
            for case in saved[key]:
                with self.subTest(name=case["name"]):
                    answer = case["answer"]
                    self.assertEqual(set(answer), {"sqlstate"} if "sqlstate" in answer else
                                     {"ewkb", "srid", "ewkt"})
                    if "sqlstate" not in answer and answer["ewkb"] is not None:
                        self.assertTrue(answer["ewkb"])
                        self.assertIsInstance(answer["srid"], int)
                        self.assertTrue(answer["ewkt"])
        self.assertTrue(all("sqlstate" in case["answer"] for case in saved["invalid"]))

    def test_absent_empty_and_missing_case_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            with self.assertRaisesRegex(ValueError, "absent or empty"):
                fixture.inspect(path)
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "absent or empty"):
                fixture.inspect(path)
            saved = fixture.inspect()
            saved["cases"].pop()
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(SystemExit, "manifest lacks"):
                fixture.inspect(path)

    def test_changed_input_or_pin_identity_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            with self.subTest(field="inputs_sha256"):
                saved = fixture.inspect()
                saved["inputs_sha256"] = "0" * 64
                path.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "input hash"):
                    fixture.inspect(path)
            with self.subTest(field="reference"):
                saved = fixture.inspect()
                saved["reference"]["postgis"] = "3.6.3 other"
                path.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "reference identity"):
                    fixture.inspect(path)
            for field, value in (("sql", "ST_GeomFromText('POINT(9 9)')"), ("answer", [])):
                with self.subTest(field=field):
                    saved = fixture.inspect()
                    original_hash = saved["inputs_sha256"]
                    saved["cases"][0][field] = value
                    self.assertEqual(saved["inputs_sha256"], original_hash)
                    path.write_bytes(fixture.oracle_manifest.encode(saved))
                    with self.assertRaisesRegex(ValueError, "missing or changed input/answer"):
                        fixture.inspect(path)


class SridLabelRowInputTests(unittest.TestCase):
    def test_ordinary_columns_keep_nulls_duplicates_families_and_axes(self):
        tables = rows.tables()
        for name in ('t', 't_zm', 't_bad'):
            self.assertEqual([(f.name, str(f.type), f.nullable) for f in tables[name].schema],
                             [('id', 'int64', True), ('payload', 'string', True),
                              ('g', 'binary', True), ('s', 'int32', True)])
            self.assertIsNone(tables[name].schema.metadata)
        records = tables['t'].to_pylist()
        self.assertTrue(any(r['g'] is None for r in records))
        self.assertTrue(any(r['g'] is not None and r['s'] is None for r in records))
        self.assertTrue(any(records.count(r) > 1 for r in records))
        self.assertEqual({decode(r['g'].hex())[0] for r in records if r['g'] is not None}, set(range(1, 8)))
        self.assertEqual({decode(r['g'].hex())[1] for r in tables['t_zm'].to_pylist()
                          if r['g'] is not None}, {1, 2, 3})

    def test_limit_boundaries_reject_partial_tie_groups(self):
        from dataclasses import replace
        from unittest.mock import patch
        baseline = rows.queries()
        for limit in (-1, 1.5):
            with self.subTest(invalid_limit=limit), self.assertRaises(ValueError):
                rows.LimitedQuery(limit).entry('sort_asc_limit8')
        self.assertTrue(rows.limit_boundaries())
        for sql, order in (
            (f'SELECT id, {rows.SETSRID} AS geom FROM t ORDER BY id LIMIT 7',
             {'kind': 'ordered_groups', 'key': 0, 'limit': 8}),
            (f'SELECT id, {rows.SETSRID} AS geom FROM t WHERE id > 4 ORDER BY id LIMIT 3',
             {'kind': 'ordered_groups', 'key': 0, 'limit': 8}),
            (next(q[1] for q in baseline if q[0] == 'sort_asc_limit8'),
             {'kind': 'ordered_groups', 'key': 0, 'limit': 7}),
        ):
            changed = [(n, sql, order) if n == 'sort_asc_limit8' else (n, original, o)
                       for n, original, o in baseline]
            with self.subTest(sql=sql, order=order), patch.object(rows, 'queries', return_value=changed):
                with self.assertRaises(ValueError):
                    rows.limit_boundaries()
        for spec in (replace(rows.LIMITED_QUERIES['sort_asc_limit8'], limit=7),
                     rows.LimitedQuery(3, minimum_id=4, minimum_inclusive=False)):
            with self.subTest(spec=spec), patch.dict(rows.LIMITED_QUERIES, {'sort_asc_limit8': spec}):
                with self.assertRaises(ValueError):
                    rows.limit_boundaries()
        records = [(i, None, None, None, None) for i in (None, 1, 2, None)]
        with patch.object(rows, 'T_ROWS', records):
            self.assertEqual(rows.LimitedQuery(8).keys(), [1, 2, None, None])
            self.assertEqual(rows.LimitedQuery(8, descending=True).keys(), [None, None, 2, 1])
            self.assertEqual(rows.LimitedQuery(8, minimum_id=1).keys(), [1, 2])
            self.assertEqual(rows.LimitedQuery(8, minimum_id=1, minimum_inclusive=False).keys(), [2])
            for spec in (rows.LimitedQuery(3), rows.LimitedQuery(1, descending=True)):
                with self.subTest(spec=spec), patch.dict(rows.LIMITED_QUERIES, {'sort_asc_limit8': spec}):
                    with self.assertRaises(ValueError):
                        rows.limit_boundaries()
            with patch.dict(rows.LIMITED_QUERIES, {'sort_asc_limit8': rows.LimitedQuery(0)}):
                self.assertEqual(rows.limit_boundaries()['sort_asc_limit8'], (None, 1))
        self.assertTrue(rows.limit_boundaries())

    def test_captured_limit_keys_match_sql_prefix(self):
        from dataclasses import replace
        from unittest.mock import patch
        saved = json.loads((fixture.ROW_FIXTURE / 'manifest.json').read_bytes())
        fixture.validate_row_answers(saved)
        for name in rows.LIMITED_QUERIES:
            for fault in ('missing', 'extra', 'key', 'order'):
                with self.subTest(case=name, fault=fault):
                    changed = copy.deepcopy(saved)
                    case = next(c for c in changed['cases'] if c['name'] == name)
                    if fault == 'missing':
                        case['answer']['rows'].pop()
                    elif fault == 'extra':
                        case['answer']['rows'].append(case['answer']['rows'][-1].copy())
                    elif fault == 'key':
                        case['answer']['rows'][0][0] += 1
                    else:
                        case['answer']['rows'].reverse()
                    case['answer'] = rows.canonical_answer(case['answer'], case['ordering'])
                    with self.assertRaises(ValueError):
                        fixture.validate_row_answers(changed)
        name = 'sort_asc_limit8'
        for spec in (rows.LimitedQuery(7), rows.LimitedQuery(3, minimum_id=4, minimum_inclusive=False)):
            with self.subTest(split_tie_spec=spec), patch.dict(rows.LIMITED_QUERIES, {name: spec}):
                changed = copy.deepcopy(saved)
                case = next(c for c in changed['cases'] if c['name'] == name)
                case['sql'], case['ordering'] = spec.entry(name)[1:]
                base = next(c for c in changed['cases'] if c['name'] == 'base')
                answer = copy.deepcopy(base['answer'])
                answer['rows'] = sorted((r for r in answer['rows'] if spec.minimum_id is None or r[0] > 4),
                                        key=lambda row: row[0])[:spec.limit]
                case['answer'] = rows.canonical_answer(answer, case['ordering'])
                with self.assertRaises(ValueError):
                    fixture.validate_row_answers(changed)
        spec = replace(rows.LIMITED_QUERIES[name], limit=len(rows.T_ROWS) + 1)
        with patch.dict(rows.LIMITED_QUERIES, {name: spec}):
            changed = copy.deepcopy(saved)
            case = next(c for c in changed['cases'] if c['name'] == name)
            case['sql'], case['ordering'] = spec.entry(name)[1:]
            base = next(c for c in changed['cases'] if c['name'] == 'base')
            answer = copy.deepcopy(base['answer'])
            answer['rows'].sort(key=lambda row: row[0])
            case['answer'] = rows.canonical_answer(answer, case['ordering'])
            fixture.validate_row_answers(changed)
        fixture.validate_row_answers(saved)

    def test_actual_comparator_uses_independent_scalar_ewkb_answers(self):
        saved = fixture.inspect()
        captured = {c['name']: c['answer'] for c in saved['cases']}
        a, b = (captured[n]['ewkb'] for n in ('set_point_zero', 'set_point_epsg_4326'))
        expected = dict(ordering={'kind': 'multiset'}, answer=dict(
            columns=[dict(name='id', type='int8', typmod=-1), dict(name='geom', type='geometry', typmod=-1)],
            rows=[[1, a], [2, b], [2, b], [3, None]], error=None))
        self.assertTrue(rows.compare(expected, expected['answer']))
        for fault in ('constant', 'association', 'duplicate', 'ewkb', 'null', 'type', 'width', 'empty', 'error'):
            with self.subTest(fault=fault):
                candidate = copy.deepcopy(expected['answer'])
                if fault == 'constant':
                    candidate['rows'][0][1] = b
                elif fault == 'association':
                    candidate['rows'][0][1], candidate['rows'][1][1] = b, a
                elif fault == 'duplicate':
                    candidate['rows'].pop(1)
                elif fault == 'ewkb':
                    candidate['rows'][0][1] = a[:-2] + 'ff'
                elif fault == 'null':
                    candidate['rows'][-1][1] = a
                elif fault == 'type':
                    candidate['columns'][1]['type'] = 'text'
                elif fault == 'width':
                    candidate['rows'][0].append('extra')
                elif fault == 'empty':
                    candidate['rows'] = []
                else:
                    candidate['error'] = dict(sqlstate='XX000', message='statement failed')
                self.assertFalse(rows.compare(expected, candidate))
        self.assertTrue(rows.compare(expected, expected['answer']))


class SridLabelRowFixtureTests(unittest.TestCase):
    def setUp(self):
        self.saved = fixture.inspect_rows()
        self.cases = {c['name']: c for group in rows.corpus() for c in self.saved[group]}

    def test_complete_retained_rows(self):
        for group in rows.corpus():
            for case in self.saved[group]:
                with self.subTest(case=case['name']):
                    self.assertTrue(rows.compare(case, case['answer']))
                    self.assertEqual(case['tier'], 'merge')
        self.assertEqual(self.saved['capability'], 'not_assessed')

    def test_offline_cli_needs_no_reference_service(self):
        ran = subprocess.run([sys.executable, str(ROOT / 'tools/srid_label_fixture.py'),
                              'rows-check'], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)

    def test_missing_empty_and_changed_payloads_fail_and_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'fixture'
            shutil.copytree(fixture.ROW_FIXTURE, root)
            for file in root.iterdir():
                original = file.read_bytes()
                for fault in ('missing', 'empty', 'altered'):
                    with self.subTest(file=file.name, fault=fault):
                        if fault == 'missing':
                            file.unlink()
                        else:
                            file.write_bytes(b'' if fault == 'empty' else original[:-1] + b'x')
                        with self.assertRaises((ValueError, SystemExit, KeyError)):
                            fixture.inspect_rows(root)
                        file.write_bytes(original)
                        fixture.inspect_rows(root)

    def test_stale_sources_pin_inputs_queries_and_answers_fail_and_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'fixture'
            shutil.copytree(fixture.ROW_FIXTURE, root)
            path = root / 'manifest.json'
            original = path.read_bytes()
            for field in ('inputs_sha256', 'queries_sha256'):
                with self.subTest(field=field):
                    changed = copy.deepcopy(self.saved)
                    changed[field] = '0' * 64
                    path.write_bytes(fixture.oracle_manifest.encode(changed))
                    with self.assertRaisesRegex(ValueError, 'identity differs'):
                        fixture.inspect_rows(root)
                    path.write_bytes(original)
                    fixture.inspect_rows(root)
            for fault in ('ordering', 'sql', 'success_error', 'invalid_rows', 'capability',
                          'producer_missing', 'producer_python', 'producer_pyarrow', 'reference_pin'):
                with self.subTest(fault=fault):
                    changed = copy.deepcopy(self.saved)
                    case = next(c for c in changed['cases'] if c['name'] == 'sort_desc')
                    if fault == 'ordering':
                        case['ordering'] = {'kind': 'multiset'}
                        case['answer'] = rows.canonical_answer(case['answer'], case['ordering'])
                    elif fault == 'sql':
                        case['sql'] += ' OFFSET 0'
                    elif fault == 'success_error':
                        case = next(c for c in changed['cases'] if c['name'] == 'base')
                        case['answer']['rows'] = []
                        case['answer']['error'] = {'sqlstate': 'XX000', 'message': 'reference error'}
                    elif fault == 'invalid_rows':
                        case = changed['invalid'][0]
                        base = next(c for c in changed['cases'] if c['name'] == 'base')
                        case['answer']['error'] = None
                        case['answer']['rows'] = [[900, next(r[1] for r in base['answer']['rows'] if r[1])]]
                    elif fault == 'capability':
                        changed['capability'] = 'gpu_supported'
                    elif fault == 'producer_missing':
                        changed['producer'] = {}
                    elif fault.startswith('producer_'):
                        changed['producer'][fault.removeprefix('producer_')] = ''
                    else:
                        changed['reference']['postgis'] += ' changed'
                    path.write_bytes(fixture.oracle_manifest.encode(changed))
                    try:
                        with self.assertRaises(ValueError):
                            fixture.inspect_rows(root)
                    finally:
                        path.write_bytes(original)
                        self.assertEqual(path.read_bytes(), original)
                        fixture.inspect_rows(root)

    def test_manifest_authority_detects_each_missing_empty_reordered_list(self):
        names = fixture.manifest_sets()[fixture.ROW_FIXTURE]
        for key in names:
            for fault in ('missing', 'empty', 'reordered'):
                with self.subTest(key=key, fault=fault):
                    changed = copy.deepcopy(self.saved)
                    if fault == 'missing':
                        changed[key].pop()
                    elif fault == 'empty':
                        changed[key] = []
                    else:
                        entries = changed[key]
                        changed[key] = entries[1:] + entries[:1] if len(entries) > 1 else entries * 2
                    self.assertTrue(fixture.manifest_cases.problems(changed, names))
        self.assertEqual(fixture.manifest_cases.problems(self.saved, names), [])

    def test_full_rows_discriminate_label_association_duplicate_and_join_faults(self):
        for name in ('base', 'base_payload', 'left_join_subquery', 'self_join_next_id'):
            case = self.cases[name]
            with self.subTest(name=name):
                candidate = copy.deepcopy(case['answer'])
                candidate['rows'].pop()
                self.assertFalse(rows.compare(case, candidate))
                self.assertTrue(rows.compare(case, case['answer']))
        base = self.cases['base']
        for fault in ('label', 'association', 'duplicate', 'ewkb', 'null'):
            with self.subTest(fault=fault):
                candidate = copy.deepcopy(base['answer'])
                r = candidate['rows']
                if fault in ('label', 'association'):
                    i = next(i for i, row in enumerate(r) if row[0] == 1)
                    j = next(i for i, row in enumerate(r) if row[0] == 2)
                    if fault == 'label':
                        r[i][1] = r[j][1]
                    else:
                        r[i][1], r[j][1] = r[j][1], r[i][1]
                elif fault == 'duplicate':
                    r.remove(next(row for row in r if r.count(row) > 1))
                elif fault == 'null':
                    next(row for row in r if row[1] is None)[1] = next(row[1] for row in r if row[1])
                else:
                    row = next(row for row in r if row[1])
                    raw = bytearray.fromhex(row[1])
                    raw[-1] ^= 1
                    row[1] = raw.hex()
                self.assertFalse(rows.compare(base, candidate))

    def test_comparator_accepts_documented_cell_forms(self):
        for name, forms in (('base', ('geometry_bytes', 'uppercase_hex', 'decimal_integers')),
                            ('row_facts', ('decimal_integers', 'text_booleans'))):
            case = self.cases[name]
            for form in forms:
                with self.subTest(case=name, form=form):
                    candidate = copy.deepcopy(case['answer'])
                    for row in candidate['rows']:
                        for index, column in enumerate(candidate['columns']):
                            value = row[index]
                            if value is None:
                                continue
                            kind = column['type']
                            if kind == 'geometry' and form == 'geometry_bytes':
                                row[index] = bytes.fromhex(value)
                            elif kind == 'geometry' and form == 'uppercase_hex':
                                row[index] = value.upper()
                            elif kind.startswith('int') and form == 'decimal_integers':
                                row[index] = str(value)
                            elif kind == 'bool' and form == 'text_booleans':
                                row[index] = 't' if value else 'f'
                    self.assertTrue(rows.compare(case, candidate))
                    self.assertTrue(rows.compare(case, case['answer']))

    def test_schema_order_ties_and_error_codes_compare_by_contract(self):
        for case in self.cases.values():
            for field, value in (('type', 'text'), ('name', 'wrong'), ('typmod', 123)):
                candidate = copy.deepcopy(case['answer'])
                candidate['columns'][0][field] = value
                self.assertFalse(rows.compare(case, candidate), (case['name'], field))
        case = self.cases['sort_desc']
        candidate = copy.deepcopy(case['answer'])
        candidate['rows'].reverse()
        self.assertFalse(rows.compare(case, candidate))
        candidate = copy.deepcopy(case['answer'])
        i = next(i for i in range(len(candidate['rows']) - 1)
                 if candidate['rows'][i][0] == candidate['rows'][i + 1][0]
                 and candidate['rows'][i] != candidate['rows'][i + 1])
        candidate['rows'][i], candidate['rows'][i + 1] = candidate['rows'][i + 1], candidate['rows'][i]
        self.assertTrue(rows.compare(case, candidate))
        base = self.cases['base']
        candidate = copy.deepcopy(base['answer'])
        candidate['rows'].reverse()
        self.assertTrue(rows.compare(base, candidate))
        invalid = self.cases['invalid_wkb_statement']
        candidate = copy.deepcopy(invalid['answer'])
        candidate['error']['sqlstate'] = '22023'
        self.assertFalse(rows.compare(invalid, candidate))
        self.assertTrue(rows.compare(invalid, invalid['answer']))


if __name__ == "__main__":
    unittest.main()
