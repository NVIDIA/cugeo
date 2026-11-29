# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier source-derived collection semantics and causal corruption controls."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import wkb_collection_reader as reader

capture = reader.capture


class CollectionReader(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'capture'
        shutil.copytree(capture.FIXTURE, self.path)
        self.original = {p.name: p.read_bytes() for p in self.path.iterdir()}
        self.enterContext(mock.patch.object(capture, 'FIXTURE', self.path))
        self.baseline()

    def baseline(self):
        capture.check_capture()
        return reader.check()

    def fault(self, edit, reason, stage='semantic', rehash=True):
        self.baseline()
        try:
            records = json.loads(self.original['transport-records.json'])
            edit(records)
            payload = (json.dumps(records) + '\n').encode()
            (self.path / 'transport-records.json').write_bytes(payload)
            if rehash:
                manifest = json.loads((self.path / 'manifest.json').read_bytes())
                manifest['sha256']['transport-records.json'] = hashlib.sha256(payload).hexdigest()
                (self.path / 'manifest.json').write_text(json.dumps(manifest))
            if stage in ('semantic', 'parse'):
                capture.check_capture()
            elif stage == 'dispatch':
                with self.assertRaises((SystemExit, KeyError)):
                    capture.check_capture()
            else:
                with self.assertRaisesRegex((SystemExit, ValueError), reason):
                    capture.check_capture()
            with self.assertRaisesRegex(ValueError if stage != 'owner' else (SystemExit, ValueError), reason):
                reader.check()
        finally:
            for path in self.path.iterdir():
                path.unlink()
            for name, data in self.original.items():
                (self.path / name).write_bytes(data)
            self.baseline()
        print(f'CONTROL {stage}: {reason}; baseline, rejection and restored replay')

    @staticmethod
    def geometries(records, i, edit, columns=(9, 10, 11, 12)):
        for record in records:
            for row in record['rows']:
                if row[1] == str(i):
                    for column in columns:
                        tree = reader.decode(row[column])
                        edit(tree)
                        row[column] = reader.expected_bytes(tree, column in (9, 11), column < 11).hex()

    @staticmethod
    def cell(records, name, column, value):
        next(r for r in records if r['name'] == name)['rows'][0][column] = value

    def test_complete_source_domains(self):
        records = self.baseline()
        self.assertEqual([r['name'] for r in records], list(capture.transport_cases()))
        self.assertEqual({r['name']: r['ids'] for r in records}, capture.transport_cases())

    def test_reference_projections(self):
        for i, columns, edit in (
            (5, (9, 10, 11, 12), lambda t: t[3].__setitem__(2, '4014000000000000')),
            (10, (9, 10, 11, 12), lambda t: t[3].__setitem__(1, '7ff8000000000000')),
        ):
            self.fault(lambda r: self.geometries(r, i, edit, columns), 'semantic tree')
        for column, other in ((9, 10), (10, 9), (11, 12), (12, 11), (11, 9)):
            def swap(records):
                row = next(r for r in records if r['name'] == 'original-3')['rows'][0]
                row[column] = row[other]
            self.fault(swap, 'reference encoding')
        for column in (9, 10):
            self.fault(lambda r: self.cell(r, 'embedded-srid', column,
                       capture.transport_inputs()['embedded-srid'][1].hex()), 'semantic tree')
        self.fault(lambda r: self.cell(r, 'trailing-byte', 9,
                   capture.transport_inputs()['trailing-byte'][1].hex()), 'trailing WKB bytes', stage='parse')

    def test_rehashed_semantic_corruption(self):
        changes = (
            (39, (9, 10), lambda t: t[3][0][3].pop()),
            (101, (9, 10, 11, 12), lambda t: t[3][1][3].pop()),
            (101, (9, 10, 11, 12), lambda t: t[3][1][3].reverse()),
            (101, (9, 10, 11, 12), lambda t: t[3].append(copy.deepcopy(t[3][0]))),
            (101, (9, 10, 11, 12), lambda t: t.__setitem__(3, t[3][:1] + t[3][1][3])),
            (1, (9, 10, 11, 12), lambda t: t[3].__setitem__(0, '3ff0000000000001')),
            (31, (9, 10, 11, 12), lambda t: t.__setitem__(0, 4)),
            (1, (9, 10, 11, 12), lambda t: (t.__setitem__(1, 1), t[3].append('4008000000000000'))),
            (102, (9, 10), lambda t: t.__setitem__(2, 3857)),
            (12, (9, 10, 11, 12), lambda t: t[3].reverse()),
            (15, (9, 10, 11, 12), lambda t: t[3][0].reverse()),
            (15, (9, 10, 11, 12), lambda t: t[3].__setitem__(0, t[3][0][1:-1] + t[3][0][:2])),
            (2, (9, 10, 11, 12), lambda t: (t.__setitem__(0, 2), t.__setitem__(3, []))),
        )
        for i, columns, edit in changes:
            for selected in (*[(c,) for c in columns], columns):
                with self.subTest(input=i, columns=selected):
                    self.fault(lambda r: self.geometries(r, i, edit, selected), 'semantic tree')
        for column, value in ((4, 't'), (5, 'ST_LineString'), (6, '1'), (7, '4326'), (13, '2'), (14, '[]')):
            self.fault(lambda r: self.cell(r, 'original-1', column, value),
                       'source dump leaves' if column == 14 else 'source reference facts')

    def test_occurrence_corruption(self):
        for edit in (lambda rows: rows.pop(), lambda rows: rows.reverse(), lambda rows: rows.append(rows[0])):
            for name in ('selected-reordered-duplicates', 'all-null'):
                self.fault(lambda r: edit(next(x for x in r if x['name'] == name)['rows']),
                           'outcome/domain|association', stage='owner')
        for column, value in ((0, '9'), (1, '99'), (2, '00')):
            self.fault(lambda r: self.cell(r, 'selected-reordered-duplicates', column, value),
                       'association', stage='owner')
        def geometry_swap(records):
            row = next(r for r in records if r['name'] == 'exactly-one-collection')['rows'][0]
            other = next(r for r in records if r['name'] == 'original-12')['rows'][0]
            row[4:] = other[4:]
        self.fault(geometry_swap, 'semantic tree')
        for name, target, donor in (('selected-reordered-duplicates', 2, 3), ('typed-nested-empty', 5, 1)):
            with self.subTest(domain=name, occurrence=target):
                def later_payload(records):
                    rows = next(r for r in records if r['name'] == name)['rows']
                    rows[target][4:] = copy.deepcopy(rows[donor][4:])
                self.fault(later_payload, f'{name}: column 9 semantic tree')

    def test_typed_completeness(self):
        for tag in (None, 'unknown'):
            self.fault(lambda r: r[0].update(outcome=tag), 'outcome tag', stage='dispatch')
        self.fault(lambda r: r[0].pop('outcome'), 'outcome tag', stage='dispatch')
        self.fault(lambda r: r[0].update(outcome='reference_error'), 'typed outcome', stage='owner')
        self.fault(lambda r: r.pop(), 'source inventory', stage='owner')
        self.fault(lambda r: r.append(dict(r[0], name='unknown')), 'source inventory', stage='owner')
        for name in sorted(capture.TRANSPORT_ERRORS):
            self.fault(lambda r: next(x for x in r if x['name'] == name).update(sqlstate='22000'),
                       'reference error SQLSTATE')
        for fields in ({'sqlstate': '00000'}, {'message': ''}, {'rows': [['bad']]}):
            self.fault(lambda r: next(x for x in r if x['name'] in capture.TRANSPORT_ERRORS).update(fields),
                       'incomplete reference error', stage='owner')

    def test_integrity_propagation(self):
        self.fault(lambda r: r.pop(), 'differs from its recorded sha256', stage='owner', rehash=False)
        self.fault(lambda r: (self.path / 'transport.sql').unlink(), 'transport.sql is unreadable', stage='owner')
        def manifest_field(key, value):
            manifest = json.loads((self.path / 'manifest.json').read_bytes())
            manifest[key] = value
            (self.path / 'manifest.json').write_text(json.dumps(manifest))
        self.fault(lambda r: manifest_field('transport_cases', []), 'manifest lacks', stage='owner')
        self.fault(lambda r: manifest_field('associations', {}), 'associations', stage='owner')

    def test_zero_null_empty(self):
        for fields in ({'schema': []}, {'ids': [1]}, {'rows': [['bad']]}):
            self.fault(lambda r: next(x for x in r if x['name'] == 'zero-result').update(fields),
                       'schema|domain', stage='owner')
        self.fault(lambda r: self.cell(r, 'all-null', 9, capture.point(capture.EMPTY_POINT).hex()),
                   'NULL geometry carries', stage='owner')
        self.fault(lambda r: self.cell(r, 'original-2', 9, None), 'missing canonical geometry', stage='owner')

    def test_offline_entry(self):
        env = {k: v for k, v in os.environ.items() if k != 'USER'}
        ran = subprocess.run([sys.executable, '-B', 'tools/wkb_collection_reader.py'], cwd=ROOT, env=env,
                             capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertRegex(ran.stdout, r'^PASS [1-9][0-9]* collection binary/fact records '
                         r'\(offline; EWKT/error text hash-checked only\)\n$')


if __name__ == '__main__':
    unittest.main()
