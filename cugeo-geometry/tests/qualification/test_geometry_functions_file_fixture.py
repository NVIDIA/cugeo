# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of tools/geometry_functions_file_fixture.py, which reads stored answers only."""
import copy
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import geometry_functions_file_fixture as fixture
from wkb_collection_reader import empty


class GeometryVerdictTests(unittest.TestCase):
    def test_envelope_retained_answers_and_authored_markers_fail_closed(self):
        original = json.loads(fixture.EAGER_ENVELOPE.read_bytes())
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'eager-envelope.json'
            with mock.patch.object(fixture, 'EAGER_ENVELOPE', target):
                for defect in ('missing', 'marker', 'rows', 'srid', 'container'):
                    changed = copy.deepcopy(original)
                    if defect == 'missing':
                        with self.assertRaises(FileNotFoundError):
                            fixture.eager_envelope_fixture()
                        continue
                    if defect == 'marker':
                        changed['inputs']['points'][0]['payload'] += 1
                    elif defect == 'rows':
                        changed['geometry']['points']['0']['rows'].pop()
                    elif defect == 'srid':
                        del changed['geometry']['points']['4326']
                    else:
                        changed['containers']['cases'].pop()
                    target.write_bytes(fixture.oracle_manifest.seal(target.parent, changed, names=(),
                                       capture=fixture.eager_envelope_capture_sql()))
                    with self.subTest(defect=defect), self.assertRaises(ValueError):
                        fixture.eager_envelope_fixture()
                    target.write_bytes(json.dumps(original).encode())
                    self.assertEqual(fixture.eager_envelope_fixture(), original)


    def test_literal_buffer_error_metadata_matches_native_body(self):
        recorded = json.loads((fixture.FIXTURE / 'manifest.json').read_text())
        name = 'buffer-non-finite-distance-of-a-literal'
        case = next(case for case in recorded['cases'] if case['name'] == name)
        sql, _, _, error, _ = fixture.CASES[name]
        actual = fixture.generate.error_case(name, case['error']['postgresql'], *error)
        self.assertEqual(actual['postgresql'], case['error']['postgresql'])
        self.assertEqual((actual['code'], actual['sqlstate']), ('CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE', 'XX000'))
        self.assertIsNone(actual['divergence'])

    def test_capture_sql_holds_statement_queries_only_for_verdicts_that_succeeded(self):
        expression = fixture.CASE_VERDICTS['geometry-int4']
        table, query = fixture._typmod_sql(expression)
        succeeded = [{'name': name} for name in fixture.CASE_VERDICTS]
        failed = [{'name': name, **({'error': {}} if name == 'geometry-int4' else {})}
                  for name in fixture.CASE_VERDICTS]
        self.assertIn(f'{fixture._verdict_type_sql(expression)}\n{table}\n{query}\n',
                      fixture.capture_sql(succeeded))
        self.assertNotIn(f'\n{table}\n{query}\n', fixture.capture_sql(failed))
        self.assertIn(fixture._verdict_type_sql(expression), fixture.capture_sql(failed))

    def test_retained_rows_preserve_association_and_reject_changed_premises(self):
        record = next(item['original'] for item in fixture.retained_records()
                      if item['original']['name'] == 'and_active_empty')
        predicate = fixture.RETAINED_PREDICATES[record['name']]
        _, expected = fixture.retained_projection(record, predicate)
        rows = json.loads(record['stdout'])
        malformed = [None, {}, rows[:2], [rows[0], rows[0], rows[2]], list(reversed(rows)),
                     [{**row, 'extra': 0} for row in rows]]
        malformed += [[{**row, 'value': value} for row in rows] for value in [None, 1, 'false']]
        malformed += [[{**row, 'id': True} for row in rows], [{k: v for k, v in row.items() if k != 'value'} for row in rows]]
        for changed in malformed:
            with self.assertRaises(ValueError):
                fixture.retained_projection({**record, 'stdout': json.dumps(changed)}, predicate)
        for changed in [{'sql': record['sql'].replace('4326', '0')}, {'exit_code': 1},
                        {'sqlstate': 'XX000'}, {'stderr': 'error'}]:
            with self.assertRaises(ValueError):
                fixture.retained_projection({**record, **changed}, predicate)
        rows[0]['value'], rows[1]['value'] = rows[1]['value'], rows[0]['value']
        self.assertNotEqual(expected, fixture.retained_projection({**record, 'stdout': json.dumps(rows)}, predicate)[1])

    def test_retained_case_projections_keep_capture_rows_or_error(self):
        records = {item['original']['name']: item['original'] for item in fixture.retained_records()}
        conditions = fixture.RETAINED_CASE_CONDITIONS
        sql, tsv, error = fixture.retained_case_projection(records['case_active_empty'], conditions['case_active_empty'])
        self.assertIn(b"CASE WHEN i=2 THEN ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8') ELSE ST_GeomFromWKB(g) END", sql)
        self.assertEqual(tsv, b'1\tSRID=4326;POINT(0 0)\n2\tSRID=4326;POLYGON EMPTY\n3\t\\N\n')
        self.assertIsNone(error)
        _, tsv, error = fixture.retained_case_projection(records['case_active_point'], conditions['case_active_point'])
        self.assertIsNone(tsv)
        self.assertEqual((error['postgresql']['sqlstate'], error['code'], error['sqlstate']),
                         ('XX000', 'CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE', 'XX000'))
        self.assertTrue(error['postgresql']['message'].startswith('Invalid buffer parameter: unknown'))
        record = records['case_active_empty']
        rows = json.loads(record['stdout'])
        malformed = [None, {}, rows[:2], list(reversed(rows)), [{**row, 'extra': 0} for row in rows],
                     [{**row, 'ewkt': 1} for row in rows], [{**row, 'id': True} for row in rows]]
        for changed in malformed:
            with self.assertRaises(ValueError):
                fixture.retained_case_projection({**record, 'stdout': json.dumps(changed)}, conditions['case_active_empty'])
        for changed in [{'sql': record['sql'].replace('i=2', 'i=1')}, {'sqlstate': 'XX000'}, {'stderr': 'error'},
                        {'exit_code': 1}]:
            with self.assertRaises(ValueError):
                fixture.retained_case_projection({**record, **changed}, conditions['case_active_empty'])
        failed = records['case_active_point']
        for changed in [{'stdout': '[]'}, {'sqlstate': '22023'}, {'stderr': 'ERROR:  XX000: other'}, {'stderr': ''}]:
            with self.assertRaises(ValueError):
                fixture.retained_case_projection({**failed, **changed}, conditions['case_active_point'])

    def test_retained_pure_outputs_and_inputs_fail_closed_without_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'retained'
            shutil.copytree(fixture.RETAINED, target)
            with mock.patch.object(fixture, 'RETAINED', target):
                fixture.retained_fixture()
                data = json.loads((target / 'manifest.json').read_text())['input']
                self.assertEqual([row[0] for row in data['rows']], [1, 2, 3])
                trees = [row[1] for row in data['rows']]
                self.assertEqual([tree[:3] for tree in trees[:2]], [[1, 0, 4326], [1, 0, 4326]])
                self.assertFalse(empty(trees[0]))
                self.assertTrue(empty(trees[1]))
                self.assertIsNone(trees[2])
                self.assertEqual(json.loads(data['metadata']['ARROW:extension:metadata']),
                                 {'crs': '4326', 'crs_type': 'srid'})
                for name in ['and_inactive.sql', 'and_active_empty.tsv', 'case_active_empty.tsv',
                             'case_active_point.sql', 'manifest.json', 'retained_line.sql', 'retained_schema.tsv',
                             'retained_wkb.parquet', 'retained_none.parquet']:
                    path = target / name
                    saved = path.read_bytes()
                    for changed in [None, saved + b'changed']:
                        path.unlink() if changed is None else path.write_bytes(changed)
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            fixture.retained_fixture()
                        path.write_bytes(saved)
                path = target / next(iter(fixture.RETAINED_CAPTURES))
                path.write_bytes(path.read_bytes() + b' ')
                with self.assertRaises(ValueError):
                    fixture.retained_fixture()

    def test_retained_buffer_projections_cover_every_record_with_three_hold_reasons(self):
        recorded = json.loads((fixture.RETAINED / 'manifest.json').read_text())
        names = [item['original']['name'] for item in fixture.retained_records()]
        self.assertEqual([case['name'] for case in recorded['cases']] + [hold['name'] for hold in recorded['holds']],
                         [name for name in names if name in {case['name'] for case in recorded['cases']}]
                         + [name for name in names if name in {hold['name'] for hold in recorded['holds']}])
        self.assertEqual((len(recorded['cases']), len(recorded['holds'])), (60, 12))
        reasons = {}
        for hold in recorded['holds']:
            reasons.setdefault(hold['capability'], []).append(hold['name'])
        self.assertEqual({reason: len(held) for reason, held in reasons.items()},
                         {'non-round or single-sided Buffer style': 8, 'constant-folded statement': 3,
                          'PostgreSQL catalog introspection': 1})

    def test_retained_buffer_projections_keep_capture_cells_and_errors(self):
        records = {item['original']['name']: item['original'] for item in fixture.retained_records()}
        sql, tsv, fields = fixture.retained_buffer_projection(records['retained_polygon'])
        self.assertEqual(sql, b"SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g,4326),1.0::float8,'quad_segs=8') AS ewkb "
                              b"FROM retained_wkb WHERE i=2 ORDER BY i\n")
        self.assertEqual(tsv, ('2\t' + json.loads(records['retained_polygon']['stdout'])[0]['ewkb'] + '\n').encode())
        self.assertEqual((fields['kinds'], fields['input'], fields['buffer']),
                         ('it', 'retained_wkb', {'column': 1, 'distance': 1.0}))
        _, tsv, fields = fixture.retained_buffer_projection(records['invalid_null_geom'])
        self.assertEqual((tsv, fields['input']), (b'3\t\\N\n', 'retained'))
        _, tsv, fields = fixture.retained_buffer_projection(records['uppercase_key'])
        self.assertIsNone(tsv)
        self.assertEqual((fields['error']['postgresql']['sqlstate'], fields['error']['code'], 'buffer' in fields),
                         ('XX000', 'CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE', False))
        _, tsv, fields = fixture.retained_buffer_projection(records['retained_schema'])
        self.assertEqual([row.split('\t')[:5] for row in tsv.decode().splitlines()],
                         [['1', 'geometry', 'double precision', 'geometry', '4326'],
                          ['2', 'geometry', 'double precision', 'geometry', '4326'],
                          ['3', 'geometry', 'double precision', 'geometry', '\\N']])
        self.assertEqual(fields['buffer']['column'], 5)
        _, tsv, _ = fixture.retained_buffer_projection(records['invalid_empty_schema'])
        self.assertEqual(tsv, b'2\tgeometry\tSRID=4326;POLYGON EMPTY\n3\tgeometry\t\\N\n')
        for name in ['filtered_out', 'invalid_where_false_unfolded', 'invalid_zero_rows_unfolded']:
            self.assertEqual(fixture.retained_buffer_projection(records[name])[1], b'')

    def test_retained_buffer_projections_reject_changed_premises(self):
        records = {item['original']['name']: item['original'] for item in fixture.retained_records()}
        for name, changes in {
            'two_arg': [{'sql': records['two_arg']['sql'].replace('1.0::float8', '2.0::float8')},
                        {'sql': records['two_arg']['sql'].replace('POINT(0 0)', 'POINT(1 0)')},
                        {'stdout': records['two_arg']['stdout'].replace('"id":1', '"id":2')},
                        {'stdout': records['two_arg']['stdout'].replace('"ewkt":"', '"ewkt":null,"x":"')},
                        {'stdout': '[]'}, {'exit_code': 1}, {'sqlstate': 'XX000'}, {'stderr': 'warning'}],
            'uppercase_key': [{'stdout': '[]'}, {'sqlstate': '22023'}, {'stderr': 'ERROR:  XX000: other'},
                              {'exit_code': 0}],
            'mixed_default_rows': [{'sql': records['mixed_default_rows']['sql'].replace('quad_segs=8', 'quad_segs=4')},
                                   {'stdout': json.dumps(json.loads(records['mixed_default_rows']['stdout'])[:2])}],
            'or_active_point': [{'exit_code': 0, 'sqlstate': None, 'stderr': '', 'stdout': '[]'}],
            'retained_schema': [{'stdout': records['retained_schema']['stdout'].replace('(3 rows)', '(2 rows)')},
                                {'stdout': records['retained_schema']['stdout'].replace('\n2|', '\n3|')}],
            'quad_suffix': [{'stdout': 'ewkb\n(0 rows)\n'}],
            'invalid_zero_rows_unfolded': [{'sql': records['invalid_zero_rows_unfolded']['sql'].replace(' WHERE false', '')}],
            'schema_overloads': [{}],
        }.items():
            for change in changes:
                with self.subTest(name=name, change=list(change)), self.assertRaises(ValueError):
                    fixture.retained_buffer_projection({**records[name], **change})


if __name__ == '__main__':
    unittest.main()


class GeometryCheckTests(unittest.TestCase):
    """`check` against a scratch copy of the fixture whose manifest is resealed after each change,
    so each refusal comes from the check named, not from a stored file's sha256."""

    def check_changed(self, change):
        with tempfile.TemporaryDirectory() as directory:
            copy_root = Path(directory) / "fixture"
            shutil.copytree(fixture.FIXTURE, copy_root)
            path = copy_root / "manifest.json"
            manifest = json.loads(path.read_text())
            change(copy_root, manifest)
            path.write_bytes(fixture.oracle_manifest.seal(copy_root, manifest))
            with mock.patch.object(fixture, "FIXTURE", copy_root):
                fixture.check_fixture()

    def test_the_unchanged_copy_passes(self):
        self.check_changed(lambda root, manifest: None)

    def test_a_stored_error_that_differs_from_its_case_is_refused(self):
        def change(root, manifest):
            case = next(case for case in manifest["cases"] if case["error"] is not None)
            case["error"]["sqlstate"] = "00000"
        with self.assertRaisesRegex(SystemExit, "stored error differs"):
            self.check_changed(change)

    def test_stored_rows_that_differ_from_the_row_count_are_refused(self):
        empty = next(name for name, spec in fixture.CASES.items() if spec[3] is None and spec[5:] == ("none",))
        some = next(name for name, spec in fixture.CASES.items() if spec[3] is None and not spec[5:])
        for name, content in ((empty, "1\n"), (some, "")):
            with self.subTest(case=name), self.assertRaisesRegex(SystemExit, "row count"):
                self.check_changed(lambda root, manifest: (root / f"{name}.tsv").write_text(content))

    def test_a_path_length_outside_the_exact_model_is_refused(self):
        infinity = struct.pack(">d", math.inf).hex()

        def change(cell):
            def apply(root, manifest):
                path = root / "path-lengths.tsv"
                lines = path.read_text().splitlines()
                at = next(i for i, line in enumerate(lines) if line.split("\t")[1] not in ("\\N", infinity))
                cells = lines[at].split("\t")
                cells[1] = cell(cells[1])
                lines[at] = "\t".join(cells)
                path.write_text("".join(line + "\n" for line in lines))
            return apply
        wider = lambda bits: struct.pack(">d", struct.unpack(">d", bytes.fromhex(bits))[0] * (1 + 1e-9)).hex()
        for name, cell in (("infinite", lambda bits: infinity), ("off by 1e-9", wider)):
            with self.subTest(change=name), self.assertRaises(SystemExit):
                self.check_changed(change(cell))

    def test_a_reference_defect_or_registered_record_that_differs_is_refused(self):
        for key in ("reference_defect", "registered"):
            def change(root, manifest, key=key):
                next(case for case in manifest["cases"] if key in case)[key] = "changed"
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, "differ from the generator"):
                self.check_changed(change)


class GeometryGradingTests(unittest.TestCase):
    def test_grading_preserves_sealed_answers_and_rejects_payload_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            retained = Path(directory) / "fixture"
            shutil.copytree(fixture.FIXTURE, retained)
            path = retained / "manifest.json"
            original = json.loads(path.read_text())
            manifest = copy.deepcopy(original)
            for case in manifest["cases"]:
                case["kinds"] = case["kinds"].replace("m", "d").replace("k", "d")
            path.write_bytes(fixture.oracle_manifest.seal(retained, manifest))
            with mock.patch.object(fixture, "FIXTURE", retained):
                fixture.grading_fixture()
                regenerated = json.loads(path.read_text())
                self.assertEqual(regenerated, original)
                payload = retained / "one-row-key-filter.tsv"
                payload.write_text(payload.read_text() + "wrong row\n")
                with self.assertRaises(fixture.oracle_manifest.StoredOracleError):
                    fixture.grading_fixture()
