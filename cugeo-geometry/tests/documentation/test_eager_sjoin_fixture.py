# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier stored eager join answers and comparator corruption controls; no spatial evaluator."""

from collections import Counter
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tests'))
from geometry_maps import sjoin
from geometry_maps.oracle import checked
import oracle_manifest


class StoredEagerSjoin(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch('geopandas.sjoin', side_effect=AssertionError('live sjoin oracle')))
        for name in ('intersects', 'contains', 'within', 'covers', 'covered_by', 'touches',
                     'disjoint', 'overlaps', 'crosses', 'dwithin', 'equals', 'equals_exact'):
            self.enterContext(mock.patch('shapely.' + name, side_effect=AssertionError('live geometry oracle')))

    def inputs(self, family, name):
        import geopandas as gpd
        import pandas as pd
        import pyarrow.parquet as pq

        table = pq.read_table(sjoin.PAIRS / f'eager-{family}.parquet').drop(['bin'])
        frame = gpd.GeoDataFrame({
            n: (gpd.GeoSeries.from_wkb(table[n].to_pylist()).array if n in ('geom', 'secondary') else
                pd.array(table[n], dtype=pd.ArrowDtype(table[n].type))) for n in table.column_names},
            geometry='geom', index=pd.Index([2**53 + 1 + i % 3 for i in range(len(table))], name=name))
        frame.attrs.update(sjoin_family=family, sjoin_position='position')
        return frame

    def test_capture_provenance_and_finite_coverage(self):
        self.assertGreater(sjoin.check(), 0)
        count, problems = oracle_manifest.verify(paths=['tests/fixtures/eager-sjoin/manifest.json'])
        self.assertEqual(problems, [])
        self.assertGreater(count, 0)
        wrong = copy.deepcopy(sjoin.observations())
        del wrong['cases'][next(iter(wrong['cases']))]
        with mock.patch.object(sjoin, 'observations', return_value=wrong), self.assertRaises(ValueError):
            sjoin.check()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            (target / 'manifest.json').write_bytes((sjoin.DIRECTORY / 'manifest.json').read_bytes())
            with mock.patch.object(sjoin, 'DIRECTORY', target):
                with self.assertRaises(FileNotFoundError):
                    sjoin.observations()
                (target / 'containers.json').write_text('{}')
                with self.assertRaises(ValueError):
                    sjoin.observations()

    def test_full_postgis_rows_index_and_corruption_controls(self):
        import pandas as pd

        manifest = json.loads((sjoin.PAIRS / 'manifest.json').read_text())
        self.assertTrue(manifest['eager_joins'])
        for case in manifest['eager_joins']:
            a, b = self.inputs(case['left'], 'L'), self.inputs(case['right'], 'R')
            lines = checked(sjoin.PAIRS, case['expected'], manifest).decode().splitlines()
            self.assertTrue(lines)
            wanted = Counter('\t'.join(r.split('\t')[:6] + r.split('\t')[8:]) for r in lines)
            with self.subTest(case=case['name']):
                expected = sjoin.expected(a, b, how=case['how'])
                self.assertEqual(sjoin.captured_rows(expected), wanted)
                labels = pd.Index([a.index[i] for i in expected.position_left], name='L')
                pd.testing.assert_index_equal(expected.index, labels)
                for name in ('position_right', 'wide_left'):
                    wrong = expected.copy()
                    values = wrong[name].tolist()
                    values[0] = -1
                    wrong[name] = pd.array(values, dtype=wrong[name].dtype)
                    with self.subTest(corruption=name), self.assertRaises(AssertionError):
                        self.assertEqual(sjoin.captured_rows(wrong), wanted)
                wrong = expected.copy()
                wrong.index = wrong.index.rename('wrong')
                with self.assertRaises(AssertionError):
                    pd.testing.assert_index_equal(wrong.index, labels)
                with self.assertRaises(AssertionError):
                    self.assertEqual(sjoin.captured_rows(expected.iloc[1:]), wanted)

    def test_peer_order_preserves_occurrence_associations(self):
        import pandas as pd

        a, b = self.inputs('point', 'L')[['geom']], self.inputs('polygon', 'R')[['geom']]
        positions = (list(range(len(a))), list(range(len(b))))
        for how in ('inner', 'left'):
            expected = sjoin.expected(a, b, how=how, positions=positions)
            occurrences = [i for i, _ in sjoin.pairs(a, b, how, positions=positions)]
            peers = [i for i, occurrence in enumerate(occurrences) if occurrence == occurrences[0]]
            self.assertGreater(len(peers), 1)
            permutation = list(range(len(expected)))
            permutation[peers[0]], permutation[peers[1]] = permutation[peers[1]], permutation[peers[0]]
            reordered = expected.take(permutation)

            def values(frame):
                return pd.DataFrame({n: frame[n].to_wkb() if str(frame[n].dtype) == 'geometry' else frame[n]
                                     for n in frame.columns}, index=frame.index)

            def compare(actual):
                pd.testing.assert_frame_equal(
                    values(actual.take(sjoin.peer_order(actual, occurrences))),
                    values(expected.take(sjoin.peer_order(expected, occurrences))), check_exact=True)

            with self.subTest(how=how):
                with self.assertRaises(AssertionError):
                    pd.testing.assert_frame_equal(values(reordered), values(expected), check_exact=True)
                compare(reordered)
                other = next(i for i, occurrence in enumerate(occurrences) if occurrence != occurrences[0])
                cross = list(range(len(expected)))
                cross[0], cross[other] = cross[other], cross[0]
                duplicate = list(range(len(expected)))
                duplicate[peers[1]] = peers[0]
                wrong_index = expected.copy()
                labels = wrong_index.index.tolist()
                labels[0] += 1
                wrong_index.index = pd.Index(labels, name=expected.index.name)
                wrong_geometry = expected.copy()
                wkb = expected.geom.to_wkb().tolist()
                distinct = next(i for i, value in enumerate(wkb) if value is not None and value != wkb[0])
                wrong_geometry.iloc[0, wrong_geometry.columns.get_loc('geom')] = expected.geom.iloc[distinct]
                for corruption in (expected.take(cross), expected.take(duplicate), wrong_index, wrong_geometry,
                                   expected.iloc[1:], expected.take([*range(len(expected)), 0])):
                    with self.assertRaises(AssertionError):
                        compare(corruption)
