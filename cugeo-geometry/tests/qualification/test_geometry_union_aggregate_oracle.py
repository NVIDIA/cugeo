# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier aggregate corpus, independent semantic and fail-closed controls."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import geometry_union_aggregate_oracle as tool


class UnionAggregateOracle(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / 'corpus'
        shutil.copytree(tool.FIXTURE, self.directory)
        self.original = {name: (self.directory / name).read_bytes()
                         for name in ('cases.json', 'manifest.json')}
        self.records = json.loads(self.original['cases.json'])
        self.manifest = json.loads(self.original['manifest.json'])

    def restore(self):
        for name, value in self.original.items():
            (self.directory / name).write_bytes(value)
        self.records = json.loads(self.original['cases.json'])
        self.manifest = json.loads(self.original['manifest.json'])
        return tool.check_offline(self.directory)

    def case(self, name):
        return next(r for r in self.records if r['spec']['name'] == name)

    def write(self, reply=True):
        if reply:
            for record in self.records:
                if record['outcome'] == 'rows':
                    record['raw_reply'] = json.dumps({'inputs': record['inputs'], 'rows': record['rows']}) + '\n'
        payload = tool.render(self.records).encode()
        self.manifest['sha256'] = tool.oracle_manifest.digests({'cases.json': payload})
        (self.directory / 'cases.json').write_bytes(payload)
        (self.directory / 'manifest.json').write_text(tool.render(self.manifest))

    def rejected(self, reason, reply=True):
        self.write(reply)
        with self.assertRaisesRegex(ValueError, reason):
            tool.check_offline(self.directory)
        self.assertEqual(self.restore(), json.loads(self.original['cases.json']))

    def test_all_captured_records_and_zero_domains(self):
        records = tool.check_offline(self.directory)
        self.assertEqual(records, self.records)
        self.assertEqual(self.case('zero_keyed')['rows'], [])
        row, = self.case('zero_global')['rows']
        self.assertEqual((row['count_star'], row['count_geometry'], row['members']), (0, 0, None))
        self.assertIsNone(row['geometry']['ewkb'])
        self.assertEqual([r['key'] for r in self.case('null_keyed')['rows']], [None, 7, 11])
        for record in records:
            if record['outcome'] == 'rows':
                for row in record['rows']:
                    tree = tool.model.decode(row['geometry']['ewkb'])
                    if tree is not None:
                        self.assertEqual(tree[:3][1:], [0, record['spec']['srid']])

        rows = self.case('heterogeneous_validity_keyed')['rows']
        self.assertEqual([row['geometry']['empty'] for row in rows], [None, True, False])
        self.assertEqual([row['geometry']['type'] for row in
                          self.case('heterogeneous_families_keyed')['rows']],
                         ['ST_Point', 'ST_LineString', 'ST_Polygon'])

    def test_completeness_and_file_set(self):
        for filename in self.original:
            with self.subTest(filename=filename):
                (self.directory / filename).unlink()
                expected = FileNotFoundError if filename == 'manifest.json' else ValueError
                with self.assertRaises(expected):
                    tool.check_offline(self.directory)
                self.restore()
        for change in ('missing', 'duplicate', 'empty', 'extra'):
            with self.subTest(change=change):
                self.manifest = json.loads(self.original['manifest.json'])
                if change == 'missing':
                    self.manifest['cases'].pop()
                elif change == 'duplicate':
                    self.manifest['cases'].append(self.manifest['cases'][0])
                elif change == 'empty':
                    self.manifest['cases'] = []
                else:
                    self.manifest['cases'].append('unknown')
                (self.directory / 'manifest.json').write_text(tool.render(self.manifest))
                with self.assertRaises(SystemExit):
                    tool.check_offline(self.directory)
                self.restore()
        (self.directory / 'unexpected.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'fixture file set'):
            tool.check_offline(self.directory)
        (self.directory / 'unexpected.json').unlink()
        self.restore()
        self.records.pop()
        self.rejected('record case cardinality')

    def test_coherent_rehashed_semantic_corruption(self):
        for fault, reason in [('coordinate', 'model coordinate bits'), ('answer', 'model geometry'),
                              ('type', 'model output type'), ('null', 'model NULL domain'),
                              ('group', 'model group domain'), ('swap', 'model geometry'),
                              ('members', 'model group member association'),
                              ('count', 'model counts/multiplicity'), ('boundary', 'model geometry'),
                              ('row_type', 'result row types')]:
            with self.subTest(fault=fault):
                self.records = json.loads(self.original['cases.json'])
                self.manifest = json.loads(self.original['manifest.json'])
                row = self.case('1_singleton_global')['rows'][0]
                if fault == 'coordinate':
                    blob = bytearray.fromhex(row['geometry']['ewkb'])
                    struct.pack_into('<d', blob, 9, 0.125)
                    row['geometry']['ewkb'] = blob.hex()
                elif fault == 'answer':
                    row['geometry'] = copy.deepcopy(self.case('1_singleton_keyed')['rows'][1]['geometry'])
                elif fault == 'type':
                    row['geometry'] = copy.deepcopy(self.case('4_singleton_global')['rows'][0]['geometry'])
                elif fault == 'null':
                    self.case('null_global')['rows'][0]['geometry'] = copy.deepcopy(row['geometry'])
                elif fault == 'group':
                    self.case('1_singleton_keyed')['rows'][1]['key'] = 8
                elif fault == 'swap':
                    rows = self.case('1_singleton_keyed')['rows']
                    rows[0]['geometry'], rows[1]['geometry'] = rows[1]['geometry'], rows[0]['geometry']
                elif fault == 'members':
                    self.case('1_repeat_keyed')['rows'][0]['members'][0] = 999
                elif fault == 'count':
                    self.case('1_repeat_keyed')['rows'][0]['count_geometry'] = 1
                elif fault == 'row_type':
                    row['count_star'] = True
                else:
                    geometry = self.case('5_singleton_global')['rows'][0]['geometry']
                    a, b = struct.pack('<dd', 42, 0), struct.pack('<dd', 42, 2)
                    blob = bytes.fromhex(geometry['ewkb'])
                    geometry['ewkb'] = blob.replace(a, b'\xff' * 16, 1).replace(b, a, 1).replace(b'\xff' * 16, b, 1).hex()
                self.rejected(reason)

    def test_nested_and_typed_empty_structure(self):
        record = self.case('nested_global')
        geometry = record['rows'][0]['geometry']
        point = tool.model.wkb.point((1, 2))
        line = tool.model.wkb.line([])
        raw = tool.model.wkb.multi(7, [tool.model.wkb.multi(7, [point]), line])
        raw = raw[:1] + struct.pack('<I', 7 | 0x20000000) + struct.pack('<I', 4326) + raw[5:]
        geometry['ewkb'] = raw.hex()
        self.rejected('model collection member boundary')
        self.records = json.loads(self.original['cases.json'])
        self.case('2_empty_global')['rows'][0]['geometry'] = copy.deepcopy(
            self.case('3_empty_global')['rows'][0]['geometry'])
        self.rejected('model output type')

    def test_source_input_and_query_cannot_be_rehashed_away(self):
        for fault, reason in [('input', 'source input inventory'), ('query', 'query provenance'),
                              ('input_row', 'input row association'), ('input_bits', 'input coordinate/member evidence'),
                              ('input_missing', 'input row cardinality')]:
            with self.subTest(fault=fault):
                self.records = json.loads(self.original['cases.json'])
                record = self.case('1_singleton_global')
                if fault == 'input':
                    record['spec']['inputs'][0]['key'] = 123
                elif fault == 'query':
                    record['queries']['sql'] = record['queries']['sql'].replace('ST_Union', 'ST_Collect')
                elif fault == 'input_row':
                    record['inputs'][0]['id'] = 123
                elif fault == 'input_bits':
                    record['inputs'][0]['ewkb'] = self.case('1_singleton_keyed')['inputs'][1]['ewkb']
                else:
                    record['inputs'].clear()
                self.rejected(reason)

    def test_unknown_outcomes_errors_and_schema(self):
        for fault, reason in [('outcome', 'unknown/missing outcome'), ('schema', 'result schema'),
                              ('error_state', 'reference SQLSTATE'), ('error_message', 'reference SQLSTATE'),
                              ('error_data', 'error has result data'), ('invalid_success', 'reference-invalid outcome'),
                              ('metadata', 'geometry metadata differs'), ('null_metadata', 'NULL geometry metadata')]:
            with self.subTest(fault=fault):
                self.records = json.loads(self.original['cases.json'])
                normal = self.case('1_singleton_global')
                error = self.case('invalid_line')
                if fault == 'outcome':
                    normal['outcome'] = 'unknown'
                elif fault == 'schema':
                    normal['schema'][1][1] = 'integer'
                elif fault == 'error_state':
                    error['error']['sqlstate'] = '00000'
                elif fault == 'error_message':
                    error['error']['message'] = '  '
                elif fault == 'error_data':
                    error['rows'] = normal['rows']
                elif fault == 'invalid_success':
                    error['outcome'] = 'rows'
                elif fault == 'metadata':
                    normal['rows'][0]['geometry']['type'] = 'ST_Polygon'
                else:
                    self.case('null_global')['rows'][0]['geometry']['empty'] = True
                self.rejected(reason)

    def test_malformed_native_replies_and_wkb(self):
        valid = self.case('1_singleton_global')['raw_reply']
        for reply in ('', '{}', '{}\n{}\n', 'null\n', '{}\x1f{}\n', valid + '{}\n'):
            with self.subTest(reply=reply):
                self.records = json.loads(self.original['cases.json'])
                self.case('1_singleton_global')['raw_reply'] = reply
                self.write(reply=False)
                with self.assertRaises((ValueError, TypeError, SystemExit)):
                    tool.check_offline(self.directory)
                self.restore()
        for blob in ('01', 'ff01000000', '0108000000', '010100000000000000000000000000000000000000ff'):
            self.records = json.loads(self.original['cases.json'])
            self.case('1_singleton_global')['rows'][0]['geometry']['ewkb'] = blob
            self.write()
            with self.assertRaises((ValueError, struct.error)):
                tool.check_offline(self.directory)
            self.restore()

    def test_identity_and_hashes(self):
        for field in ('reference', 'sha256', 'generator'):
            with self.subTest(field=field):
                manifest = json.loads(self.original['manifest.json'])
                manifest[field] = {} if isinstance(manifest[field], dict) else 'wrong'
                (self.directory / 'manifest.json').write_text(tool.render(manifest))
                with self.assertRaises(ValueError):
                    tool.check_offline(self.directory)
                self.restore()
        manifest = json.loads(self.original['manifest.json'])
        manifest['reference']['postgis'] = 'wrong'
        (self.directory / 'manifest.json').write_text(tool.render(manifest))
        with self.assertRaisesRegex(tool.oracle_manifest.StoredOracleError, 'reference identity'):
            tool.check_offline(self.directory)
        self.restore()
        for extra, refusal in (('sources', 'rendered files: manifest.json fields differ'), ('input_sha256', 'stored files: input_sha256')):
            with self.subTest(extra=extra):
                manifest = json.loads(self.original['manifest.json'])
                manifest[extra] = {'tools/geometry_union_aggregate_oracle.py': '0' * 64}
                (self.directory / 'manifest.json').write_text(tool.render(manifest))
                with self.assertRaisesRegex(ValueError, refusal):
                    tool.check_offline(self.directory)
                self.restore()

    def test_check_runs_offline_and_empty_source_fails(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(sys, 'argv', ['tool', 'check', '--directory', str(self.directory)]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(tool.main(), 0)
        with mock.patch.object(tool.model, 'cases', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'empty source corpus'):
                tool.check_records([])


    def geometry(self, raw, family, srid=4326, axes=0, dimensions=2, empty=False):
        code, = struct.unpack_from('<I', raw, 1)
        raw = raw[:1] + struct.pack('<II', code | 0x20000000, srid) + raw[5:]
        return dict(ewkb=raw.hex(), type='ST_' + family, srid=srid, axes=axes,
                    dimensions=dimensions, empty=empty)

    def deep_faults(self):
        w = tool.model.wkb
        payload = json.loads(self.case('1_singleton_global')['raw_reply'])
        payload['inputs'][0]['id'] = 999
        row_payload = json.loads(self.case('1_singleton_global')['raw_reply'])
        row_payload['rows'][0]['count_star'] = 9
        square = w.square(20, 0, 22, 2)
        a, b = w.point((30, 0)), w.point((32, 0))
        return [
            ('1_singleton_keyed', ('inputs', 1, 'key'), 11, 'input row association'),
            ('1_singleton_keyed', ('inputs', 1, 'key'), None, 'input row association'),
            ('1_present_null_global', ('inputs', 1, 'ewkb'),
             self.case('1_singleton_global')['inputs'][0]['ewkb'], 'input NULL'),
            ('1_singleton_global', ('inputs', 0, 'id'), 0.0, 'input row association'),
            ('1_singleton_global', ('inputs', 0, 'id'), False, 'input row association'),
            ('1_repeat_keyed', ('rows', 0, 'members'), [0.0, 1], 'model group member association'),
            ('1_repeat_keyed', ('rows', 0, 'members'), [False, 1], 'model group member association'),
            ('1_repeat_keyed', ('rows', 0, 'count_star'), 3, 'model counts/multiplicity'),
            ('1_singleton_global', ('rows', 0, 'count_geometry'), True, 'result row types'),
            ('1_singleton_global', ('rows', 0, 'extra'), 1, 'result row types'),
            ('1_singleton_global', ('input_schema', 0, 1), 'integer', 'result schema'),
            ('invalid_line', ('inputs',), [self.case('1_singleton_global')['inputs'][0]], 'error has result data'),
            ('invalid_line', ('raw_reply',), '{}\n', 'error has result data'),
            ('invalid_line', ('schema',), tool.SCHEMA, 'error has result data'),
            ('invalid_line', ('input_schema',), tool.INPUT_SCHEMA, 'error has result data'),
            ('1_singleton_global', ('raw_reply',), json.dumps(payload) + '\n', 'native reply differs'),
            ('1_singleton_global', ('raw_reply',), json.dumps(row_payload) + '\n', 'native reply differs'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'empty'), True, 'geometry metadata differs'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'dimensions'), 3, 'geometry metadata differs'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'srid'), 3857, 'geometry metadata differs'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'axes'), 2, 'geometry metadata differs'),
            ('1_singleton_global', ('rows', 0, 'geometry'),
             self.geometry(w.point((0, 0)), 'Point', srid=3857), 'model axes/SRID'),
            ('3_empty_global', ('rows', 0, 'geometry'),
             self.geometry(w.polygon([], 'z'), 'Polygon', axes=2, dimensions=3, empty=True), 'model axes/SRID'),
            ('1_singleton_global', ('rows', 0, 'geometry'),
             self.geometry(w.point((-0.0, 0)), 'Point'), 'model coordinate bits'),
            ('2_singleton_global', ('rows', 0, 'geometry'),
             self.geometry(w.line([(10, 0), (11, 0), (12, 0)]), 'LineString'), 'model line member boundary'),
            ('4_singleton_global', ('rows', 0, 'geometry'),
             self.geometry(w.multi(4, [w.multi(4, [a]), b]), 'MultiPoint'), 'model Multi member boundary'),
            ('4_singleton_global', ('rows', 0, 'geometry'),
             self.geometry(w.multi(4, [a, b, w.point(w.EMPTY_POINT)]), 'MultiPoint'), 'model Multi member boundary'),
            ('4_singleton_global', ('rows', 0, 'geometry'),
             self.geometry(w.multi(4, [a, b, a]), 'MultiPoint'), 'model geometry members/coordinates'),
            ('3_singleton_global', ('rows', 0, 'geometry'),
             self.geometry(w.polygon([[square[0], *square]]), 'Polygon'), 'model boundary direction'),
            ('1_singleton_global', ('extra',), 1, 'record fields'),
            ('1_singleton_global', ('inputs', 0, 'extra'), 1, 'input row types'),
            ('invalid_line', ('error', 'extra'), 1, 'error fields'),
            ('1_singleton_keyed', ('inputs', 1, 'key'), 7.0, 'input row types'),
            ('1_singleton_keyed', ('rows', 1, 'key'), 7.0, 'result key type'),
            ('heterogeneous_validity_keyed', ('inputs', 2, 'key'), False, 'input row types'),
            ('heterogeneous_validity_keyed', ('rows', 1, 'key'), False, 'result key type'),
            ('null_global', ('rows', 0, 'geometry', 'extra'), None, 'geometry fields'),
            ('heterogeneous_validity_keyed', ('rows', 0, 'geometry'),
             self.case('1_singleton_global')['rows'][0]['geometry'], 'model NULL domain'),
            ('heterogeneous_validity_keyed', ('rows', 1, 'geometry'),
             self.case('1_singleton_global')['rows'][0]['geometry'], 'model output type'),
            ('heterogeneous_families_keyed', ('rows', 0, 'geometry'),
             self.case('2_singleton_global')['rows'][0]['geometry'], 'model output type'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'dimensions'), 2.0, 'geometry metadata differs'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'srid'), 4326.0, 'geometry metadata differs'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'axes'), False, 'geometry metadata differs'),
            ('1_singleton_global', ('rows', 0, 'geometry', 'empty'), 0, 'geometry metadata differs'),
        ]

    def test_deep_record_guards(self):
        for name, path, value, reason in self.deep_faults():
            with self.subTest(case=name, path=path, reason=reason, value=value):
                target = self.case(name)
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = copy.deepcopy(value)
                self.rejected(reason, reply=path != ('raw_reply',))

    def test_native_numeric_types(self):
        for name, paths in {
            '1_singleton_keyed': [('inputs', 1, 'key'), ('rows', 1, 'key')],
            'heterogeneous_validity_keyed': [('inputs', 2, 'key'), ('rows', 1, 'key')],
            '1_singleton_global': [
                ('inputs', 0, 'id'), ('rows', 0, 'members', 0), ('rows', 0, 'count_star'),
                ('rows', 0, 'count_geometry'), ('rows', 0, 'geometry', 'dimensions'),
                ('rows', 0, 'geometry', 'axes'), ('rows', 0, 'geometry', 'srid'),
                ('rows', 0, 'geometry', 'empty')],
            '3_empty_global': [('rows', 0, 'geometry', 'empty')],
        }.items():
            for path in paths:
                for kind in (int, float, bool):
                    payload = json.loads(self.case(name)['raw_reply'])
                    target = payload
                    for key in path[:-1]:
                        target = target[key]
                    value = target[path[-1]]
                    if type(value) is kind or kind(value) != value:
                        continue
                    with self.subTest(case=name, path=path, kind=kind):
                        target[path[-1]] = kind(value)
                        self.case(name)['raw_reply'] = json.dumps(payload) + '\n'
                        self.rejected('native reply differs', reply=False)

    def test_tooling_edits_need_no_recapture(self):
        """The check reads the stored files and the pin, never the tooling: a copy of every repository
        module the generator imports, each edited, still passes; the stored SQL the generator renders
        and the pin still decide."""
        with tempfile.TemporaryDirectory() as scratch:
            shadow = Path(scratch)
            modules = {Path(module.__file__).resolve() for module in list(sys.modules.values())
                       if getattr(module, '__file__', None)}
            names = {path.relative_to(ROOT).as_posix() for path in modules if path.is_relative_to(ROOT)}
            names |= {'tests/fixtures/reference-environment.json'}
            for name in names:
                target = shadow / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
                if name.endswith('.py'):
                    target.write_bytes(target.read_bytes() + b'\n# a no-op tooling edit\n')
            self.assertIn('tools/geometry_union_aggregate_model.py', names)
            self.assertIn('tools/oracle_manifest.py', names)
            command = [sys.executable, str(shadow / 'tools/geometry_union_aggregate_oracle.py'),
                       'check', '--directory', str(self.directory)]
            passed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            pin = shadow / 'tests/fixtures/reference-environment.json'
            pin.write_text(pin.read_text().replace(tool.oracle_manifest.PIN['postgis'], '0.0.0 drifted'))
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertRegex(rejected.stderr, 'reference identity')


if __name__ == '__main__':
    unittest.main()
