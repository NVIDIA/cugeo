# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier host checks of complete ZIP answers and source-row associations."""
from __future__ import annotations

import collections
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import zip_stop_counts_file_fixture as fixture

SQL = ('complete.sql', 'staged.sql')
INPUTS = ('states.parquet', 'stops.parquet', 'zips.parquet')


def bag(rows):
    return collections.Counter(json.dumps(row, sort_keys=True) for row in rows)


class ZipStopCounts(unittest.TestCase):
    def assert_answers(self, root, stages=fixture.STAGES):
        manifest = fixture.check_assets(root)
        zips = {r['zcta5ce10']: r for r in pq.read_table(root / 'zips.parquet').to_pylist()}
        compared = set()
        for case in manifest['cases']:
            state = case['name']
            keys = {'CA': ['00101', '00102', '00103', '00104', '00106', '00107'],
                    'NV': ['00105'], 'ZZ': []}[state]
            pairs = {'CA': [(91, '00101'), (12, '00101'), (91, '00102'), (12, '00102'),
                            (44, '00103'), (33, '00103')], 'NV': [(19, '00105')], 'ZZ': []}[state]
            counts = collections.Counter(key for _, key in pairs)
            selected = [{**zips[key], 'stusps': state, 'geometry': None if zips[key]['geometry'] is None
                         else '\\x' + zips[key]['geometry'].hex()} for key in keys]
            expected = {'selected': selected,
                        'memberships': [{'stop_id': i, 'zcta5ce10': k} for i, k in pairs],
                        'grouped': [{'zcta5ce10': k, 'stop_count': n} for k, n in counts.items()],
                        'final': [{**r, 'stop_count': counts[r['zcta5ce10']]} for r in selected]}
            for stage in stages:
                rows = expected[stage]
                actual = json.loads((root / f'{state}-{stage}.json').read_text())
                self.assertEqual(actual['schema'], fixture.SCHEMAS[stage])
                self.assertEqual(bag(actual['rows']), bag(rows), (state, stage))
                compared.add((state, stage))
        self.assertEqual(compared, {(case['name'], stage) for case in manifest['cases']
                                    for stage in fixture.STAGES})

    def test_full_rows_and_portable_reader(self):
        with mock.patch.object(fixture, 'environment', return_value={'python': '0.0.0', 'pyarrow': '0.0.0'}):
            self.assert_answers(fixture.FIXTURE)

    def test_changed_sql_cannot_reuse_retained_answers(self):
        point = 'ST_SetSRID(ST_MakePoint(z.intptlon10, z.intptlat10), 4326)'
        for name in SQL:
            with self.subTest(source=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / 'fixture'
                shutil.copytree(fixture.FIXTURE, root)
                path = root / name
                path.write_text(path.read_text().replace(point, 'ST_Centroid(ST_GeomFromWKB(z.geometry, 4326))'))
                with self.assertRaisesRegex(ValueError, f'{name} differs from its recorded sha256'):
                    fixture.check_assets(root)

    def test_changed_inputs_cannot_reuse_retained_answers(self):
        """An input that differs from the generator's rendering fails the check, with the manifest rehashed or not;
        a coherent rehash of the zips the answers are modelled from (every input rewritten by the current writer,
        its environment and the capture SQL recorded) fails the answer model."""
        for name in INPUTS:
            for rehash in (False, True):
                with self.subTest(source=name, rehash=rehash), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory) / 'fixture'
                    shutil.copytree(fixture.FIXTURE, root)
                    path = root / name
                    rows = fixture.tiny_rows()
                    layer = path.stem
                    rows[layer][0]['geometry'] = None
                    pq.write_table(pa.Table.from_pylist(rows[layer], schema=fixture.schema(layer)), path,
                                   compression='NONE')
                    if rehash:
                        manifest = json.loads((root / 'manifest.json').read_text())
                        manifest['sha256'][name] = fixture.digest(path.read_bytes())
                        (root / 'manifest.json').write_bytes(fixture.oracle_manifest.encode(manifest))
                    with self.assertRaises(ValueError):
                        fixture.check_assets(root)
                    if name == 'zips.parquet' and rehash:
                        for other, values in rows.items():
                            source = root / f'{other}.parquet'
                            pq.write_table(pa.Table.from_pylist(values, schema=fixture.schema(other)), source,
                                           compression='NONE')
                            manifest['sha256'][source.name] = fixture.digest(source.read_bytes())
                        manifest['environment'] = fixture.environment()
                        with mock.patch.object(fixture, 'tiny_rows', return_value=rows):
                            manifest['capture_sha256'] = fixture.digest(fixture.capture_sql(root).encode())
                            (root / 'manifest.json').write_bytes(fixture.oracle_manifest.encode(manifest))
                            fixture.check_assets(root)
                            with self.assertRaises(AssertionError):
                                self.assert_answers(root)

    def test_reference_identity_keeps_every_server_field(self):
        with mock.patch.dict(fixture.oracle_manifest.PIN, {'gpu': 'unrelated machine'}):
            self.assert_answers(fixture.FIXTURE)
        with mock.patch.dict(fixture.oracle_manifest.PIN, {'postgis': '3.6.3 94d984b'}):
            with self.assertRaises(ValueError):
                fixture.check_assets()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'fixture'
            shutil.copytree(fixture.FIXTURE, root)
            manifest = json.loads((root / 'manifest.json').read_text())
            manifest['reference']['postgis'] = '3.6.3 94d984b'
            (root / 'manifest.json').write_bytes(fixture.oracle_manifest.encode(manifest))
            with self.assertRaisesRegex(ValueError, 'reference identity: the capture differs from the pin'):
                fixture.check_assets(root)

    def test_rehashed_wrong_answers_fail_ordinary_comparison(self):
        mutations = [('CA-final.json', lambda r: r[0].update(zcta5ce10=r[1]['zcta5ce10'])),
                     ('CA-final.json', lambda r: r[0].update(stop_count=999)),
                     ('CA-final.json', lambda r: r[0].update(geometry=r[1]['geometry'])),
                     ('CA-memberships.json', lambda r: r.pop()),
                     ('CA-memberships.json', lambda r: r.__setitem__(0, dict(r[1]))),
                     ('CA-grouped.json', lambda r: r[0].update(stop_count=1))]
        for name, mutate in mutations:
            with self.subTest(asset=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / 'fixture'
                shutil.copytree(fixture.FIXTURE, root)
                original_answer = (root / name).read_bytes()
                original_manifest = (root / 'manifest.json').read_bytes()
                value = json.loads(original_answer)
                mutate(value['rows'])
                (root / name).write_bytes(fixture.encoded(value))
                manifest = json.loads((root / 'manifest.json').read_text())
                state, stage = name[:-5].split('-')
                manifest['cases'][0]['rows'][stage] = len(value['rows'])
                manifest['sha256'][name] = fixture.digest((root / name).read_bytes())
                (root / 'manifest.json').write_bytes(fixture.oracle_manifest.encode(manifest))
                fixture.check_assets(root)
                with self.assertRaises(AssertionError):
                    self.assert_answers(root)
                (root / name).write_bytes(original_answer)
                (root / 'manifest.json').write_bytes(original_manifest)
                self.assert_answers(root)

    def test_payload_association_and_null_empty_controls_restore(self):
        def swap_payload(rows):
            rows[0]['geometry'], rows[1]['geometry'] = rows[1]['geometry'], rows[0]['geometry']

        def swap_representative_points(rows):
            rows[0]['intptlon10'], rows[1]['intptlon10'] = rows[1]['intptlon10'], rows[0]['intptlon10']

        def null_becomes_empty(rows):
            null = next(row for row in rows if row['geometry'] is None)
            empty = next(row for row in rows if row['zcta5ce10'] == '00107')
            null['geometry'] = empty['geometry']

        for mutate in (swap_payload, swap_representative_points, null_becomes_empty):
            with self.subTest(control=mutate.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / 'fixture'
                shutil.copytree(fixture.FIXTURE, root)
                path = root / 'CA-final.json'
                original = path.read_bytes()
                original_manifest = (root / 'manifest.json').read_bytes()
                answer = json.loads(original)
                mutate(answer['rows'])
                path.write_bytes(fixture.encoded(answer))
                manifest = json.loads(original_manifest)
                manifest['sha256'][path.name] = fixture.digest(path.read_bytes())
                (root / 'manifest.json').write_bytes(fixture.encoded(manifest))
                fixture.check_assets(root)
                with self.assertRaises(AssertionError):
                    self.assert_answers(root)
                path.write_bytes(original)
                (root / 'manifest.json').write_bytes(original_manifest)
                self.assert_answers(root)

    def test_missing_empty_oracle_and_omitted_comparison_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'fixture'
            shutil.copytree(fixture.FIXTURE, root)
            path = root / 'ZZ-final.json'
            original = path.read_bytes()
            path.unlink()
            with self.assertRaises(ValueError):
                self.assert_answers(root)
            path.write_bytes(original)
            self.assert_answers(root)
            manifest_path = root / 'manifest.json'
            original_manifest = manifest_path.read_bytes()
            manifest = json.loads(original_manifest)
            manifest['cases'].pop()
            manifest_path.write_bytes(fixture.encoded(manifest))
            with self.assertRaises(SystemExit):
                self.assert_answers(root)
            manifest_path.write_bytes(original_manifest)
            self.assert_answers(root)
            with self.assertRaises(AssertionError):
                self.assert_answers(root, stages=('selected', 'grouped', 'final'))
            self.assert_answers(root)

    def test_missing_extra_and_zero_compared_fail(self):
        for mutation in ('missing', 'extra', 'unexamined', 'zero', 'input', 'provenance'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / 'fixture'
                shutil.copytree(fixture.FIXTURE, root)
                manifest = json.loads((root / 'manifest.json').read_text())
                if mutation == 'missing':
                    manifest['cases'].pop()
                elif mutation == 'extra':
                    manifest['cases'].append({'name': 'XX'})
                elif mutation == 'unexamined':
                    manifest['cases'][0]['rows'].pop('memberships')
                elif mutation == 'zero':
                    (root / 'CA-final.json').write_bytes(fixture.encoded({'schema': fixture.SCHEMAS['final'], 'rows': []}))
                    manifest['cases'][0]['rows']['final'] = 0
                    manifest['sha256']['CA-final.json'] = fixture.digest((root / 'CA-final.json').read_bytes())
                elif mutation == 'provenance':
                    manifest['environment']['pyarrow'] = '0.0.0'
                else:
                    path = root / 'stops.parquet'
                    table = pq.read_table(path)
                    rows = table.to_pylist()
                    rows[2]['stop_id'] = rows[0]['stop_id']
                    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
                    manifest['sha256'][path.name] = fixture.digest(path.read_bytes())
                (root / 'manifest.json').write_bytes(fixture.oracle_manifest.encode(manifest))
                with self.assertRaises((ValueError, SystemExit)):
                    fixture.check_assets(root)


if __name__ == '__main__':
    unittest.main()
