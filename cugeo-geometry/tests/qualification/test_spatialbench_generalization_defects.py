# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier analytic controls and offline checks of captured SF1 defect evidence.

Analytic controls inject one wrong count at the SQL-engine boundary and establish
no actual engine defect. Registered witness artifacts retain real engine answers;
their original WKB diagnostics are checked with independent geometry oracle computations.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import shapely

from test_spatialbench_generalization_run import run, started_scope

D = run.defects


class WitnessTests(unittest.TestCase):
    """Merge-tier offline checks of captured full rows and original witness geometries."""

    def records(self):
        cases = [case for case in run.load_cases(None) if case.get('reference_defect')]
        self.assertTrue(cases, 'no registered reference-defect evidence')
        for case in cases:
            path = D.relative(D.ROOT, case['reference_defect'])
            record = D.read(path)
            yield case, D.load(path, case, record['scale'], run.declared_versions(run.SEDONA_ENV),
                               D.sql_digest(run.REF_WORKER))

    def test_captured_pairs_disagree_with_independent_original_wkb(self):
        for case, (record, expected, raw) in self.records():
            with self.subTest(case=case['id']):
                witness = D.read(case['dir'] / 'witness.json')
                self.assertEqual(witness['model_versions'], record['model_versions'])
                _, geometries = D.checked_artifact(witness['geometries'], D.ROOT)
                _, pairs = D.checked_artifact(witness['pairs'], D.ROOT)
                for capture in (geometries, pairs):
                    D.raw_identity(capture, record, {'ref_sql': capture['reference']['sql']},
                                   record['scale'], run.declared_versions(run.SEDONA_ENV))
                affected = {row['key'] for row in record['affected']}
                original = {row[0][1]: shapely.from_wkb(bytes.fromhex(row[3][1][2:]))
                            for row in geometries['rows']}
                self.assertEqual(set(original), affected)
                self.assertEqual(len(original), len(geometries['rows']))
                for geometry in original.values():
                    self.assertTrue(geometry.is_valid)
                    self.assertFalse(shapely.has_z(geometry) or shapely.has_m(geometry))
                model = {tuple(pair['keys']): pair for pair in witness['model_pairs']}
                captured = {(row[0][1], row[1][1]): row for row in pairs['rows']}
                complete_pairs = {(a, b) for a in affected for b in affected if a != b}
                self.assertEqual(set(model), complete_pairs)
                self.assertEqual(set(captured), complete_pairs)
                self.assertEqual(len(captured), len(pairs['rows']))
                false_positives = []
                for keys, row in captured.items():
                    left, right = (original[key] for key in keys)
                    distance = shapely.distance(left, right)
                    near = bool(shapely.dwithin(left, right, witness['radius']))
                    self.assertAlmostEqual(distance, model[keys]['distance'], delta=1e-12)
                    self.assertEqual(near, model[keys]['dwithin'])
                    self.assertEqual(near, distance <= witness['radius'])
                    self.assertEqual(bool(shapely.intersects(left, right)), model[keys]['intersects'])
                    if row[3] == ['bool', True] and not near:
                        false_positives.append(list(keys))
                        self.assertEqual(row[2], ['float', 0.0])
                        self.assertEqual(row[4:], [['bool', False], ['bool', True], ['bool', True]])
                self.assertEqual(false_positives, witness['false_positive_pairs'])
                self.assertEqual({a for a, _ in false_positives}, affected)
                for difference in D.differences(expected, raw):
                    extras = sum(a == difference['key'] for a, _ in false_positives)
                    self.assertEqual(difference['observed'][1][1] - difference['expected'][1][1], extras)

    def test_captured_expected_row_corruption_fails_offline(self):
        for case, (record, expected, raw) in self.records():
            with self.subTest(case=case['id']), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                changed = copy.deepcopy(expected)
                changed['rows'][0][1][1] += 1
                expected_path, raw_path, record_path = (root / name for name in ('expected.json', 'raw.json', 'record.json'))
                expected_path.write_text(json.dumps(expected))
                raw_path.write_text(json.dumps(raw))
                record = record | {'expected': D.artifact(expected_path, root), 'raw': D.artifact(raw_path, root)}
                record_path.write_text(json.dumps(record))
                def load():
                    return D.load(record_path, case, record['scale'], run.declared_versions(run.SEDONA_ENV),
                                  D.sql_digest(run.REF_WORKER), root)
                load()
                expected_path.write_text(json.dumps(changed))
                with self.assertRaises(D.Invalid) as caught:
                    load()
                self.assertEqual(caught.exception.code, 'artifact')
                record['expected'] = D.artifact(expected_path, root)
                record_path.write_text(json.dumps(record))
                with self.assertRaises(D.Invalid) as caught:
                    load()
                self.assertEqual(caught.exception.code, 'discrepancies')


class DefectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'
        self.zone = self.data / 'sf1/zone'
        self.zone.mkdir(parents=True)
        self.controls = D.read(Path(D.__file__).with_name('model-controls.json'))
        pq.write_table(pa.table({
            'z_zonekey': [i['key'] for i in self.controls['inputs']],
            'z_subtype': [i['subtype'] for i in self.controls['inputs']],
            'z_boundary': pa.array([None if i['wkb'] is None else bytes.fromhex(i['wkb'])
                                    for i in self.controls['inputs']], type=pa.binary()),
        }), self.zone / 'zone.1.parquet')
        sql = D.model_sql(self.controls['radius'])
        self.case = {'id': 'control', 'family': 'controls', 'parent': 'none', 'class': 'novel',
                     'expect': 'reference', 'sql': sql, 'ref_sql': sql, 'tables': {'zone': 'zone'},
                     'ref_engine': 'duckdb,sedonadb', 'ordered': True, 'exact': True, 'rtol': 0,
                     'atol': 0, 'columns': None, 'ties': 'none', 'tie_columns': None, 'tie_atol': 0,
                     'pg_types': None, 'skip': {}, 'admission': 'admit', 'generic_tier': 'merge'}
        self.versions = run.declared_versions(run.SEDONA_ENV)
        self.raw = {'engine': 'duckdb', 'elapsed_s': 0.0, **copy.deepcopy(self.controls['expected'])}
        self.raw['rows'][0][1][1] += 1
        self.raw['reference'] = run.reference_identity(self.case, 'sf1', sql, ['duckdb'])
        self.record = self.root / 'defect.json'
        self.r = D.generate(self.case, 'sf1', self.raw, self.data, self.record, 1.0,
                            self.versions, D.sql_digest(run.REF_WORKER), self.root)

    def load(self):
        return D.load(self.record, self.case, 'sf1', self.versions, D.sql_digest(run.REF_WORKER), self.root)

    def invalid(self, code, action):
        with self.assertRaises(D.Invalid) as caught:
            action()
        self.assertEqual(caught.exception.code, code)

    def save(self):
        self.record.write_text(json.dumps(self.r))

    def computed(self):
        return D.compute(self.r, self.data)

    def test_generate_worker_refuses_model_pin_drift_before_computation_or_output(self):
        from spatialbench_generalization import run as cli_run

        case = self.root / 'cases/controls/county-count'
        case.mkdir(parents=True)
        (case / 'query.sql').write_text(self.case['sql'])
        (case / 'case.toml').write_text('parent = "none"\nclass = "novel"\n'
                                      '[compare]\noracle = "duckdb,sedonadb"\norder = "ordered"\nvalues = "exact"\n')
        raw = self.root / 'raw.json'
        raw.write_text(json.dumps(self.raw))
        target = self.root / 'output/record.json'
        argv = ['reference_defects', 'generate', '--case', str(case), '--record', str(target),
                '--raw', str(raw), '--data', str(self.data), '--scale', 'sf1', '--radius', '1.0', '--held']
        before = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        with mock.patch.object(cli_run, 'CASES', self.root / 'cases'), \
                mock.patch.object(sys, 'argv', argv), \
                mock.patch('importlib.metadata.version', return_value='0.0.0'), \
                mock.patch.object(D, 'compute', side_effect=AssertionError('model ran after pin drift')), \
                self.assertRaises(SystemExit) as stopped:
            D.main()
        self.assertIsInstance(stopped.exception.__context__, D.Invalid)
        self.assertEqual(stopped.exception.__context__.code, 'identity')
        self.assertEqual({path.relative_to(self.root): path.read_bytes()
                          for path in self.root.rglob('*') if path.is_file()}, before)
        self.assertFalse(target.parent.exists())

    def cli(self, *arguments):
        import importlib.metadata
        import tomllib

        lock = tomllib.loads((run.SEDONA_ENV / 'uv.lock').read_text())
        pinned = next(p['version'] for p in lock['package'] if p['name'] == 'shapely')
        version = importlib.metadata.version

        def lookup(name):
            # The pinned-environment guard compares the installed Shapely with the lock; the guard has its own test.
            return pinned if name == 'shapely' else version(name)

        with mock.patch.object(sys, 'argv', ['reference_defects', *arguments]), \
                mock.patch('importlib.metadata.version', side_effect=lookup), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(D.main())

    def test_cli_generate_writes_the_artifacts_and_check_reads_them_without_a_write(self):
        from spatialbench_generalization import run as cli_run

        with tempfile.TemporaryDirectory(prefix='independent-defect-', dir=D.ROOT) as directory:
            root = Path(directory)
            case = root / 'cases/controls/counts'
            case.mkdir(parents=True)
            (case / 'query.sql').write_text(D.model_sql(self.controls['radius']))
            record = root / 'output/record.json'
            (case / 'case.toml').write_text(
                'parent = "none"\nclass = "novel"\ntables = { zone = "zone" }\n'
                '[compare]\noracle = "duckdb,sedonadb"\norder = "ordered"\nvalues = "exact"\n'
                f'reference_defect = "{record.relative_to(D.ROOT).as_posix()}"\n')
            with mock.patch.object(cli_run, 'CASES', root / 'cases'):
                source = cli_run.load_cases(None)[0]
                raw = {'engine': 'duckdb', **copy.deepcopy(self.controls['expected']),
                       'reference': cli_run.reference_identity(source | {'reference_defect': None}, 'sf1',
                                                               source['ref_sql'], ['duckdb'])}
                raw['rows'][0][1][1] += 1
                raw_path = root / 'raw.json'
                raw_path.write_text(json.dumps(raw))
                self.cli('generate', '--case', str(case), '--record', str(record), '--held', '--raw', str(raw_path),
                         '--data', str(self.data), '--scale', 'sf1', '--radius', '1.0')
                self.assertEqual(D.read(record.with_suffix('.expected.json')), self.controls['expected'])
                self.assertEqual(D.read(record.with_suffix('.raw.json')), raw)
                self.assertEqual(D.read(record)['model_versions'],
                                 {'shapely': shapely.__version__, 'geos': shapely.geos_version_string})
                before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
                self.cli('check', '--case', str(case), '--record', str(record))
                self.assertEqual({p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}, before)
                expected = record.with_suffix('.expected.json')
                expected.write_bytes(expected.read_bytes() + b' ')
                with self.assertRaises(SystemExit):
                    self.cli('check', '--case', str(case), '--record', str(record))

    def test_real_model_equals_rational_rectangle_counts(self):
        computed = self.computed()
        self.assertEqual(computed['table'], self.controls['expected'])
        self.assertEqual(computed['pairs'], [[1, [1, 2, 3]], [2, [1, 2, 3]], [4, [4]]])
        r, expected, raw = self.load()
        answer = D.resolve(r, expected, raw | {'status': 'ok'}, computed)
        self.assertEqual(answer['rows'], self.controls['expected']['rows'])
        self.assertEqual(answer['engine'], 'independent:zone-dwithin-counts')
        self.assertEqual(answer['raw_reference']['engine'], 'duckdb')
        self.assertEqual(answer['raw_reference']['rows'], self.raw['rows'])
        self.assertEqual(D.read(self.root / self.r['raw']['path']), self.raw)

    def test_generator_offline_check_and_wrong_row(self):
        command = [sys.executable, str(Path(D.__file__)), 'check']
        subprocess.run(command, check=True, capture_output=True)
        corrupt = self.root / 'controls.json'
        value = copy.deepcopy(self.controls)
        value['expected']['rows'][0][1][1] += 1
        corrupt.write_text(json.dumps(value, indent=1) + '\n')
        done = subprocess.run([*command, '--controls', str(corrupt)], capture_output=True)
        self.assertEqual(done.returncode, 1)

    def test_offline_check_needs_no_external_inputs_or_model(self):
        (self.zone / 'zone.1.parquet').unlink()
        with mock.patch.object(D, 'compute', side_effect=AssertionError('offline check ran model')):
            self.load()

    def test_wrong_expected_row_fails_hash_then_rehashed_row_fails_model(self):
        path = self.root / self.r['expected']['path']
        bad = D.read(path)
        bad['rows'][0][1][1] += 10
        path.write_text(json.dumps(bad))
        self.invalid('artifact', self.load)
        self.r['expected'] = D.artifact(path, self.root)
        self.r['affected'] = D.differences(bad, self.raw)
        self.save()
        r, expected, raw = self.load()
        self.invalid('model', lambda: D.resolve(r, expected, raw, self.computed()))

    def test_repaired_changed_additional_and_missing_reference_rows_fail(self):
        r, expected, raw = self.load()
        computed = self.computed()
        mutations = [('repaired', copy.deepcopy(expected)), ('changed', copy.deepcopy(raw)),
                     ('additional discrepancy', copy.deepcopy(raw)), ('missing key', copy.deepcopy(raw)),
                     ('duplicate key', copy.deepcopy(raw)), ('additional key', copy.deepcopy(raw))]
        mutations[0][1]['engine'] = 'duckdb'
        mutations[1][1]['rows'][0][1][1] += 1
        mutations[2][1]['rows'][1][1][1] += 1
        mutations[3][1]['rows'].pop()
        mutations[4][1]['rows'].insert(0, copy.deepcopy(raw['rows'][0]))
        mutations[5][1]['rows'].append([['int', 99], ['int', 1]])
        for name, observed in mutations:
            with self.subTest(name=name):
                self.invalid('keys' if 'key' in name else 'discrepancies',
                             lambda: D.resolve(r, expected, observed, computed))

    def test_duplicate_missing_and_changed_affected_records_fail(self):
        original = copy.deepcopy(self.r)
        for affected in [[], self.r['affected'] * 2, [self.r['affected'][0] | {'key': 99}],
                         [self.r['affected'][0] | {'observed': [['int', 1], ['int', 42]]}]]:
            with self.subTest(affected=affected):
                self.r = original | {'affected': affected}
                self.save()
                self.invalid('discrepancies', self.load)

    def test_missing_or_stale_identities_fail(self):
        original = copy.deepcopy(self.r)
        for field in ['format', 'scale', 'engine', 'versions', 'sql_sha256', 'ref_sql_sha256',
                      'source', 'reference_worker_sha256', 'model', 'model_versions', 'inputs', 'expected', 'raw']:
            for value in [None, {}]:
                with self.subTest(field=field, value=value):
                    self.r = original | {field: value}
                    self.save()
                    with self.assertRaises(D.Invalid):
                        self.load()

        self.r = copy.deepcopy(original)
        stale_raw = copy.deepcopy(self.raw)
        stale_raw['reference']['worker'] = '0' * 64
        raw_path = self.root / self.r['raw']['path']
        raw_path.write_text(json.dumps(stale_raw))
        self.r['raw'] = D.artifact(raw_path, self.root)
        self.r['reference_worker_sha256'] = '0' * 64
        self.save()
        self.invalid('identity', self.load)

    def test_sql_and_model_are_bound(self):
        self.case['sql'] += ' LIMIT 1'
        self.invalid('identity', self.load)
        self.r['sql_sha256'] = D.sql_digest(self.case['sql'])
        self.save()
        self.invalid('model', self.load)

    def rewrite_raw(self, raw):
        """Rehash the actual raw artifact; all other record identities retain their values."""
        path = self.root / self.r['raw']['path']
        path.write_text(json.dumps(raw))
        self.r['raw'] = D.artifact(path, self.root)
        self.save()

    def test_raw_provenance_missing_and_stale_identities_fail_after_rehash(self):
        original = copy.deepcopy(self.r)
        changes = [('engine', None), ('engine', 'sedonadb'), ('reference', None), ('reference', {})]
        reference = self.raw['reference']
        for field, stale in [('sql', 'SELECT 1'), ('dataset', 'v0.1.0/sf10'), ('worker', '0' * 64),
                             ('engines', 'sedonadb')]:
            changes += [(f'reference.{field}', None), (f'reference.{field}', stale)]
        changes += [('reference.versions', None), ('reference.versions', {}),
                    ('reference.versions', {'duckdb': {}})]
        for part in reference['versions']['duckdb']:
            for missing in (False, True):
                versions = copy.deepcopy(reference['versions'])
                if missing:
                    versions['duckdb'].pop(part)
                else:
                    versions['duckdb'][part] = '0.0.0' if part == 'duckdb' else '0000000'
                changes.append(('reference.versions', versions))
        self.load()
        for field, value in changes:
            with self.subTest(field=field, value=value):
                self.r = copy.deepcopy(original)
                raw = copy.deepcopy(self.raw)
                target = raw['reference'] if field.startswith('reference.') else raw
                key = field.removeprefix('reference.')
                if value is None:
                    target.pop(key)
                else:
                    target[key] = value
                self.rewrite_raw(raw)
                D.context(self.r, self.case, 'sf1', self.versions, D.sql_digest(run.REF_WORKER))
                self.invalid('identity', self.load)
        self.r = original
        self.rewrite_raw(self.raw)
        self.load()

    def test_reference_sql_and_its_hash_cannot_rebind_the_model(self):
        self.case['ref_sql'] += ' LIMIT 1'
        self.r['ref_sql_sha256'] = D.sql_digest(self.case['ref_sql'])
        raw = copy.deepcopy(self.raw)
        raw['reference']['sql'] = self.case['ref_sql']
        self.rewrite_raw(raw)
        D.raw_identity(raw, self.r, self.case, 'sf1', self.versions)
        self.invalid('model', self.load)

    def test_missing_or_changed_table_mapping_cannot_rebind_the_model(self):
        self.load()
        for tables in [{}, {'zone': 'other'}, {'other': 'zone'}]:
            with self.subTest(tables=tables):
                self.case['tables'] = tables
                D.raw_identity(self.raw, self.r, self.case, 'sf1', self.versions)
                self.invalid('model', self.load)
        self.case['tables'] = {'zone': 'zone'}
        self.load()

    def test_missing_changed_duplicate_and_additional_input_fail(self):
        source = self.zone / 'zone.1.parquet'
        original = source.read_bytes()
        for content in [b'bad', None]:
            with self.subTest(content=content):
                if content is None:
                    source.unlink()
                else:
                    source.write_bytes(content)
                self.invalid('identity', lambda: D.input_identity(self.r, self.data))
                source.write_bytes(original)
        extra = self.zone / 'zone.2.parquet'
        extra.write_bytes(original)
        self.invalid('identity', lambda: D.input_identity(self.r, self.data))
        extra.unlink()
        self.r['inputs'] *= 2
        self.save()
        self.invalid('identity', self.load)

    def test_missing_raw_and_expected_artifacts_fail(self):
        for name in ['raw', 'expected']:
            path = self.root / self.r[name]['path']
            original = path.read_bytes()
            path.unlink()
            self.invalid('artifact', self.load)
            path.write_bytes(original)

    def test_other_answering_engine_keeps_its_own_rows(self):
        r, expected, raw = self.load()
        other = raw | {'engine': 'sedonadb'}
        self.assertEqual(D.resolve(r, expected, other, {}), other)

    def test_wrong_model_versions_and_result_fail(self):
        r, expected, raw = self.load()
        computed = self.computed()
        self.invalid('identity', lambda: D.resolve(r, expected, raw, computed | {'versions': {}}))
        self.invalid('model', lambda: D.resolve(r, expected, raw, computed | {'table': {}}))

    def test_invalid_geometry_is_not_repaired(self):
        source = pq.read_table(self.zone / 'zone.1.parquet').to_pydict()
        source['z_boundary'][0] = shapely.to_wkb(shapely.from_wkt('POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))'))
        pq.write_table(pa.table(source), self.zone / 'zone.1.parquet')
        self.r['inputs'][0]['sha256'] = D.digest(self.zone / 'zone.1.parquet')
        self.invalid('model', self.computed)

    def test_multipolygon_hole_and_boundary_threshold(self):
        shapes = [
            'POLYGON ((0 0,4 0,4 4,0 4,0 0),(1 1,1 3,3 3,3 1,1 1))',
            'POLYGON ((1.5 1.5,2.5 1.5,2.5 2.5,1.5 2.5,1.5 1.5))',
            'MULTIPOLYGON (((10 0,11 0,11 1,10 1,10 0)),((20 0,21 0,21 1,20 1,20 0)))',
        ]
        pq.write_table(pa.table({'z_zonekey': [1, 2, 3], 'z_subtype': ['county', 'region', 'county'],
                                'z_boundary': [shapely.to_wkb(shapely.from_wkt(wkt)) for wkt in shapes]}),
                       self.zone / 'zone.1.parquet')
        self.r['inputs'][0]['sha256'] = D.digest(self.zone / 'zone.1.parquet')
        for radius, count in [(0.5, 2), (0.49, 1)]:
            with self.subTest(radius=radius):
                self.r['model']['radius'] = radius
                self.assertEqual(self.computed()['table']['rows'],
                                 [[['int', 1], ['int', count]], [['int', 3], ['int', 1]]])

    def test_generator_refuses_repaired_raw_without_writing_a_record(self):
        target = self.root / 'repaired.json'
        repaired = self.raw | copy.deepcopy(self.controls['expected'])
        self.invalid('discrepancies', lambda: D.generate(self.case, 'sf1', repaired, self.data, target,
                                                       1.0, self.versions, D.sql_digest(run.REF_WORKER), self.root))
        self.assertFalse(target.exists())
        self.assertFalse(target.with_suffix('.expected.json').exists())

    def test_empty_absolute_and_escaping_sidecar_paths_are_rejected(self):
        cases = self.root / 'cases'
        directory = cases / 'controls/control'
        directory.mkdir(parents=True)
        (directory / 'query.sql').write_text(self.case['sql'])
        for name in ['', '/tmp/defect.json', '../../defect.json']:
            with self.subTest(name=name), mock.patch.object(run, 'CASES', cases):
                (directory / 'case.toml').write_text('[compare]\nreference_defect=' + json.dumps(name))
                with self.assertRaises(SystemExit):
                    run.load_cases(None)

    def runner(self):
        """Real raw cache and subprocess model; inject only SQL-engine availability and the tiny-input cap."""
        for attr, value in [('DATA', self.data), ('REPO', self.root / 'cugeo-geometry')]:
            patcher = mock.patch.object(run, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        original_load = D.load
        patcher = mock.patch.object(D, 'load', side_effect=lambda *a, **kw: original_load(*a, root=self.root, **kw))
        patcher.start()
        self.addCleanup(patcher.stop)
        sedona = self.root / 'sedona'
        sedona.mkdir()
        (sedona / 'pyproject.toml').write_text('[project]\nname="model-test"\nversion="0.0.0"\n')
        (sedona / '.venv').symlink_to(sys.prefix, target_is_directory=True)
        for attr, kwargs in [('SEDONA', {'new': sedona}), ('check_environment', {'return_value': None}),
                             ('scoped', {'side_effect': started_scope})]:
            patcher = mock.patch.object(run, attr, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        run.MODEL_ANSWERS.clear()
        self.addCleanup(run.MODEL_ANSWERS.clear)
        self.case['reference_defect'] = 'defect.json'
        refs = self.root / 'refs'
        (refs / 'sf1').mkdir(parents=True)
        entry = self.raw | {'reference': run.reference_identity(self.case, 'sf1', self.case['sql'], ['duckdb'])}
        (refs / 'sf1/control.json').write_text(json.dumps(entry))
        return refs

    def test_cached_runner_recomputes_and_retains_raw(self):
        refs = self.runner()
        path = refs / 'sf1/control.json'
        original = path.read_bytes()
        answer = run.reference(self.case, 'sf1', refs, 30, False)
        self.assertEqual(answer['status'], 'ok', answer)
        self.assertEqual(answer['rows'], self.controls['expected']['rows'])
        self.assertEqual(answer['engine'], 'independent:zone-dwithin-counts')
        self.assertEqual(answer['raw_reference']['engine'], 'duckdb')
        self.assertEqual(answer['raw_reference']['rows'], self.raw['rows'])
        self.assertEqual(path.read_bytes(), original)
        changed = D.read(path)
        changed['rows'] = copy.deepcopy(self.controls['expected']['rows'])
        path.write_text(json.dumps(changed))
        self.assertEqual(run.reference(self.case, 'sf1', refs, 30, False)['status'], 'ref-unavailable')

    def test_stale_cached_defect_identity_is_never_reused(self):
        refs = self.runner()
        path = refs / 'sf1/control.json'
        original = D.read(path)
        for field in original['reference']['defect']:
            with self.subTest(field=field):
                stale = copy.deepcopy(original)
                stale['reference']['defect'].pop(field)
                path.write_text(json.dumps(stale))
                answer = run.reference(self.case, 'sf1', refs, 30, False)
                self.assertEqual(answer['status'], 'ref-unavailable')
                self.assertEqual(D.read(path), stale)

    def test_other_answering_engine_does_not_get_the_override_in_runner(self):
        refs = self.runner()
        path = refs / 'sf1/control.json'
        other = self.raw | {'engine': 'sedonadb',
                            'reference': run.reference_identity(self.case, 'sf1', self.case['sql'], ['sedonadb'])}
        path.write_text(json.dumps(other))
        answer = run.reference(self.case, 'sf1', refs, 30, False)
        self.assertEqual(answer['status'], 'ok', answer)
        self.assertEqual(answer['rows'], other['rows'])
        self.assertNotIn('raw_reference', answer)

    def report_runs(self, out, refs, *, generic=None, status='ok'):
        for route in run.ROUTES:
            base = run.route_root(out, route) / 'runs/sf1'
            base.mkdir(parents=True, exist_ok=True)
            tsv, err = base / 'control.tsv', base / 'control.err'
            answer = generic if route == 'generic' and generic is not None else self.controls['expected']
            tsv.write_text('\t'.join(answer['columns']) + '\n' + ''.join(
                '\t'.join(str(cell[1]) for cell in row) + '\n' for row in answer['rows']))
            err.write_text(json.dumps({'cugeo_geometry_cudf_query_profile': 1, 'stage': 'result_schema',
                                       'columns': [{'type': 'bigint'}, {'type': 'bigint'}]},
                                      separators=(',', ':')))
            meta = {'case': self.case, 'scale': 'sf1', 'status': status, 'detail': '', 'started': '1',
                    'attempt': '', 'engine': {'rc': 0, 'tsv': str(tsv), 'err': str(err), 'e2e_ms': 1, 'wall_ms': 1},
                    'layer': '', 'rows': len(answer['rows']), 'ref_rows': len(answer['rows']),
                    'reference_cache': str(refs), 'ref_status': 'ok', 'ref_ms': 0,
                    'ref_engine': 'duckdb' if route == 'generic' else 'independent:zone-dwithin-counts',
                    'plans': [{'fused': ['test'] if route == 'default' else [], 'selection': 'test'}],
                    'strategies': []}
            (base / 'control.meta.json').write_text(json.dumps(meta))

    def test_gated_report_rejects_stale_generic_success_without_compare(self):
        refs = self.runner()
        out = self.root / 'out'
        pins = self.root / 'pins.tsv'
        pins.write_text('sf1\tcontrol\tfused-compared\n')
        self.assertNotEqual(self.raw['rows'], self.controls['expected']['rows'])
        for generic, expected_failures, expected_status in [(self.raw, 1, 'FAIL'),
                                                           (self.controls['expected'], 0, 'fused-compared')]:
            with self.subTest(generic_rows=generic['rows']):
                self.report_runs(out, refs, generic=generic)
                with mock.patch.object(run, 'DIFFERENTIAL_PINS', pins), contextlib.redirect_stdout(io.StringIO()):
                    failures = run.report(out, ['sf1'], {'control': self.case}, gate=True, differential=True,
                                          complete=False, selected=True)
                with (out / 'results.tsv').open() as stream:
                    default = next(csv.DictReader(stream, delimiter='\t'))
                self.assertIn(default['outcome'], ('ok-fast', 'ok-slow'))
                self.assertEqual(default['ref_engine'], 'independent:zone-dwithin-counts')
                self.assertIsNone(run.gate_failure(default, self.case))
                with (out / 'differential.tsv').open() as stream:
                    differential = next(csv.DictReader(stream, delimiter='\t'))
                self.assertEqual(differential['status'], expected_status)
                self.assertEqual(failures, expected_failures)

    def test_both_routes_regrade_and_report_revalidate(self):
        refs = self.runner()
        out = self.root / 'out'
        self.report_runs(out, refs, status='wrong')
        args = argparse.Namespace(out=str(out), refs=str(refs), cases=None, scale=['sf1'], ref_timeout=30)
        with mock.patch.object(run, 'load_cases', return_value=[self.case]), contextlib.redirect_stdout(io.StringIO()):
            run.cmd_compare(args)
        for route in run.ROUTES:
            meta = D.read(run.route_root(out, route) / 'runs/sf1/control.meta.json')
            self.assertEqual(meta['status'], 'ok', meta)
        self.assertTrue(run.report_rows(out, ['sf1'], {'control': self.case})[0]['compared'])
        pins = self.root / 'pins.tsv'
        pins.write_text('sf1\tcontrol\tfused-compared\n')
        with mock.patch.object(run, 'DIFFERENTIAL_PINS', pins), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.report(out, ['sf1'], {'control': self.case}, gate=True, differential=True,
                                        complete=False, selected=True), 0)
        default_path = out / 'runs/sf1/control.meta.json'
        original = D.read(default_path)
        default_path.write_text(json.dumps(original | {'status': 'invalid', 'detail': 'guard ended run'}))
        self.assertEqual(run.report_rows(out, ['sf1'], {'control': self.case})[0]['outcome'], 'invalid')
        default_path.write_text(json.dumps(original))
        self.record.unlink()
        row = run.report_rows(out, ['sf1'], {'control': self.case})[0]
        self.assertEqual(row['outcome'], 'ref-unavailable')
        self.assertEqual(run.gate_failure(row, self.case), 'missing reference')
        with mock.patch.object(run, 'DIFFERENTIAL_PINS', pins), contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(run.report(out, ['sf1'], {'control': self.case}, gate=True, differential=True,
                                          complete=False, selected=True), 0)


if __name__ == '__main__':
    unittest.main()
