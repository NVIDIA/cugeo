# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier installed eager nearest replay over sealed container and metric captures."""

import gc
import os
import unittest
from unittest import mock

import cugeo.geometry as cg
from geometry_maps import nearest as oracle


@unittest.skipUnless(os.environ.get('CUGEO_RUN_GPU_TESTS') == '1', 'needs CUGEO_RUN_GPU_TESTS=1')
class EagerNearest(unittest.TestCase):
    def setUp(self):
        self.session = cg.Session()
        self.addCleanup(self.session.close)
        self.containers, self.numeric, self.metrics = oracle.captures()
        self.enterContext(mock.patch('geopandas.sjoin_nearest', side_effect=AssertionError('live reference')))
        for name in ('distance', 'dwithin', 'intersects'):
            self.enterContext(mock.patch('shapely.' + name, side_effect=AssertionError('host spatial evaluation')))

    def ingress(self, captured):
        import cudf
        import pyarrow as pa

        source = oracle.frame(captured)
        table = pa.table(source.to_arrow(index=False, geometry_encoding='WKB'))
        return cg.GeoDataFrame.from_arrow(table, geometry={n: 'wkb' for n in captured['geometry_crs']},
            active_geometry=captured['active'], index=cudf.Index(source.index), session=self.session)

    def compare(self, result, expected, **options):
        oracle.compare_full(oracle.snapshot(result.to_geopandas()), expected, **options)

    def test_stored_container_matrix_complete_rows(self):
        for case in self.containers['matrix']:
            parts = case['id'].split('/')
            how = parts[-2]
            special = parts[0] in ('empty_left', 'empty_right', 'ineligible_right', 'identical')
            exclusive = special and parts[-1] == 'True'
            cutoff = None if special or parts[-1] == 'None' else float(parts[-1])
            with self.subTest(case=case['id']):
                left, right = self.ingress(case['left']), self.ingress(case['right'])
                if exclusive:
                    with self.assertRaises(cg.QueryError) as caught:
                        left.sjoin_nearest(right, how=how, exclusive=True)
                    self.assertEqual(caught.exception.refusal_class, 'missing_capability')
                    continue
                result = left.sjoin_nearest(right, how=how, max_distance=cutoff, distance_col='distance')
                self.compare(result, case['output'])
                no_distance = cg.sjoin_nearest(left, right, how=how, max_distance=cutoff)
                expected = dict(case['output'])
                at = expected['columns'].index('distance')
                expected['columns'] = [n for n in expected['columns'] if n != 'distance']
                expected['rows'] = [r[:at] + r[at+1:] for r in expected['rows']]
                self.compare(no_distance, expected)

    def test_stored_postgis_complete_rows(self):
        import copy
        import geopandas as gp
        import shapely
        from pathlib import Path

        source = Path(__file__).resolve().parents[1] / 'backends/cuda/tests/sdk/nearest_postgis.tsv'
        queries, targets, distances = {}, {}, {}
        for line in source.read_text().splitlines():
            parts = line.split('\t')
            value = None if parts[2] == 'NULL' else shapely.from_wkt(parts[2])
            (targets if parts[0] == 'target' else queries)[int(parts[1])] = value
            if parts[0] == 'query' and parts[3] == '20':
                distances[int(parts[1])] = [(int(t), None if d == 'NULL' else float.fromhex(d))
                    for t, d in (pair.split(':') for pair in parts[4].split('|'))]
        for case in self.containers['postgis_comparisons']:
            originals = []
            for name, positions, shapes in [('qid', case['query_positions'], queries),
                                            ('tid', case['target_positions'], targets)]:
                frame = gp.GeoDataFrame({name: positions, 'geometry': [shapes[i] for i in positions]}, crs=3857)
                if name == 'tid':
                    frame.index.name = 'right_label'
                originals.append(frame)
            for query_point in (True, False):
                for target_point in (True, False):
                    selected = []
                    for original, point in zip(originals, (query_point, target_point)):
                        keep = [i for i, v in enumerate(original.geometry)
                                if v is None or (v.geom_type == 'Point') == point]
                        selected.append(original.take(keep))
                    a, b = selected
                    records = [oracle.snapshot(frame) | {'dtypes': list(map(str, frame.dtypes))} for frame in selected]
                    left, right = map(self.ingress, records)
                    expected = copy.deepcopy(case['output'])
                    expected['rows'], expected['index'] = [], []
                    for index, (qid, geometry) in zip(a.index, a[['qid', 'geometry']].itertuples(index=False, name=None)):
                        eligible = [(t, d) for t, d in distances[qid] if t in set(b.tid) and d is not None]
                        minimum = min((d for _, d in eligible), default=None)
                        matches = [(t, d) for t, d in eligible if d == minimum and
                                   (case['max_distance'] is None or d <= case['max_distance'])]
                        for t, d in matches or ([(None, None)] if case['how'] == 'left' else []):
                            partner = None if t is None else b.index[b.tid == t][0]
                            expected['rows'].append([qid, None if geometry is None else {'wkb': geometry.wkb_hex}, partner, t, d])
                            expected['index'].append(index)
                    with self.subTest(domain=case['target_positions'], how=case['how'], cutoff=case['max_distance'],
                                      query_point=query_point, target_point=target_point):
                        result = left.sjoin_nearest(right, how=case['how'], max_distance=case['max_distance'], distance_col='distance')
                        self.compare(result, expected, occurrence='qid')

    def numeric_inputs(self, case):
        import cudf
        import pyarrow as pa
        import shapely

        frames = []
        for side, key in [('left', 'q'), ('right', 't')]:
            values = case['geometries'][key]
            table = pa.table({key: pa.array(range(len(values)), type=pa.int64()),
                              'wide_' + side: pa.array([None if i % 3 == 1 else 2**53 + 11 + i for i in range(len(values))], type=pa.int64()),
                              'geometry': pa.array([None if v is None else bytes.fromhex(v) for v in values], type=pa.large_binary())})
            frames.append(cg.GeoDataFrame.from_arrow(table, geometry='geometry',
                index=cudf.Index([9 + i % 2 for i in range(len(values))], name=side + '_label'), session=self.session))
        return frames

    def test_exact_native_membership_cutoff_and_demanded_refusals(self):
        for case in self.numeric:
            left, right = self.numeric_inputs(case)
            for cutoff in [None, *(float.fromhex(r) for r in case['radii'])]:
                for how in ('inner', 'left'):
                    with self.subTest(case=case['name'], cutoff=cutoff, how=how):
                        expected = oracle.native_expected(case, self.metrics[case['name']], cutoff)
                        if expected is None:
                            with self.assertRaises(cg.QueryError) as caught:
                                left.sjoin_nearest(right, how=how, max_distance=cutoff)
                            self.assertEqual((caught.exception.native_status, caught.exception.refusal_class,
                                              caught.exception.sqlstate),
                                             (cg.NATIVE_STATUS['BACKEND_MISMATCH'], 'missing_capability', '0A000'))
                            continue
                        result = left.sjoin_nearest(right, how=how, max_distance=cutoff, distance_col='distance')
                        rows = result.to_arrow().to_pylist()
                        observed = [(r['q'], r['t'], r['distance']) for r in rows]
                        oracle.compare_native(case, self.metrics[case['name']], observed, cutoff, how)
                        self.assertEqual([r['q'] for r in rows], sorted(r['q'] for r in rows))
                        for r in rows:
                            self.assertEqual(r['wide_left'], None if r['q'] % 3 == 1 else 2**53 + 11 + r['q'])
                            self.assertEqual(r['wide_right'], None if r['t'] is None or r['t'] % 3 == 1 else 2**53 + 11 + r['t'])
                        self.assertEqual([None if not isinstance(v, str) else v.upper() for v in result.geometry.to_geopandas().to_wkb(hex=True)],
                                         [case['geometries']['q'][r['q']] for r in rows])

    def test_selected_demand_and_terminal_refusal(self):
        import copy

        huge = next(c for c in self.numeric if c['name'] == 'huge_pp')
        case = copy.deepcopy(huge)
        case['geometries']['q'] = [huge['geometries']['t'][0], huge['geometries']['q'][0]]
        case['geometries']['t'] = [huge['geometries']['t'][0]]
        left, right = self.numeric_inputs(case)
        for how in ('inner', 'left'):
            with self.assertRaises(cg.QueryError) as caught:
                left.sjoin_nearest(right, how=how, distance_col='distance')
            self.assertEqual(caught.exception.refusal_class, 'missing_capability')
            selected = left.take([0]).sjoin_nearest(right, how=how, distance_col='distance')
            self.assertEqual([(r['q'], r['t'], r['distance']) for r in selected.to_arrow().to_pylist()], [(0, 0, 0.0)])
            cutoff = left.sjoin_nearest(right, how=how, max_distance=1, distance_col='distance')
            expected = [(0, 0, 0.0)] + ([(1, None, None)] if how == 'left' else [])
            self.assertEqual([(r['q'], r['t'], r['distance']) for r in cutoff.to_arrow().to_pylist()], expected)

    def test_aliases_repeated_occurrences_lifetime_and_controls(self):
        case = self.containers['matrix'][0]
        # A stored point/point inner profile supplies all exact tied partners.
        case = next(c for c in self.containers['matrix'] if c['id'] == 'point/point/left/None')
        left, right = self.ingress(case['left']), self.ingress(case['right'])
        result = left.sjoin_nearest(right, how='left', distance_col='distance')
        self.compare(result, case['output'])
        wrong = oracle.snapshot(result.to_geopandas())
        for column in ('lp', 'rp', 'large_left'):
            import copy
            broken = copy.deepcopy(wrong)
            broken['rows'][0][broken['columns'].index(column)] = -1
            with self.assertRaises(AssertionError):
                oracle.compare_full(broken, case['output'])
        broken = dict(wrong, rows=wrong['rows'][1:], index=wrong['index'][1:])
        with self.assertRaises(AssertionError):
            oracle.compare_full(broken, case['output'])
        repeated = left.take([4, 0, 4, 2]).sjoin_nearest(right.take([2, 0, 2, 1]), how='left', distance_col='distance')
        import copy
        expected = copy.deepcopy(case['output'])
        expected['rows'], expected['index'] = [], []
        lp, rp = (case['output']['columns'].index(n) for n in ('lp', 'rp'))
        positions = [2, 0, 2, 1]
        for selected in [4, 0, 4, 2]:
            for label, row in zip(case['output']['index'], case['output']['rows']):
                if row[lp] == selected:
                    copies = 1 if row[rp] is None else positions.count(row[rp])
                    expected['rows'].extend([row.copy() for _ in range(copies)])
                    expected['index'].extend([label] * copies)
        self.compare(repeated, expected)
        del left, right
        gc.collect()
        self.session.close()
        self.compare(result, case['output'])
        with self.assertRaises(ValueError):
            result.sjoin_nearest(result)

    def test_captured_suffixes_distance_columns_and_precedence(self):
        import json
        from geometry_maps.oracle import checked

        manifest = json.loads((oracle.DIRECTORY / 'manifest.json').read_text())
        captured = json.loads(checked(oracle.DIRECTORY, 'options.json', manifest))
        case = next(c for c in self.containers['matrix'] if c['id'] == captured['input_case'])
        left, right = self.ingress(case['left']), self.ingress(case['right'])
        for record in captured['cases']:
            options = record['options']
            with self.subTest(options=options):
                unsupported = (options.get('exclusive') == 1 or options.get('lsuffix', 'left') is False
                    or options.get('distance_col') == 'geometry'
                    or options.get('distance_col') is not None and not isinstance(options['distance_col'], (str, list)))
                if unsupported:
                    with self.assertRaises(cg.QueryError) as caught:
                        left.sjoin_nearest(right, **options)
                    self.assertEqual(caught.exception.refusal_class, 'missing_capability')
                elif 'error' in record:
                    with self.assertRaises({'ValueError': ValueError, 'TypeError': TypeError}[record['error']]):
                        left.sjoin_nearest(right, **options)
                else:
                    self.compare(left.sjoin_nearest(right, **options), record['output'],
                                 distance=options.get('distance_col'),
                                 occurrence='lp' if options.get('distance_col') != 'lp' else 'geometry')

    def test_captured_empty_domain_argument_classification(self):
        import json
        from geometry_maps.oracle import checked

        manifest = json.loads((oracle.DIRECTORY / 'manifest.json').read_text())
        captured = json.loads(checked(oracle.DIRECTORY, 'empty-arguments.json', manifest))
        case = next(c for c in self.containers['matrix'] if c['id'] == captured['input_case'])
        left, right = self.ingress(case['left']), self.ingress(case['right'])
        for record in captured['cases']:
            with self.subTest(domain=record['domain'], options=record['options']):
                a, b = left.take(record['left']), right.take(record['right'])
                if 'error' in record:
                    with self.assertRaises({'ValueError': ValueError, 'TypeError': TypeError}[record['error']]):
                        a.sjoin_nearest(b, **record['options'])
                else:
                    with self.assertRaises(cg.QueryError) as caught:
                        a.sjoin_nearest(b, **record['options'])
                    self.assertEqual(caught.exception.refusal_class, 'missing_capability')

    def test_session_and_geographic_capabilities(self):
        case = self.containers['matrix'][0]
        left = self.ingress(case['left'])
        other = cg.Session()
        try:
            original = self.session
            self.session = other
            right = self.ingress(case['right'])
            self.session = original
            with self.assertRaises(cg.QueryError) as caught:
                left.sjoin_nearest(right)
            self.assertEqual(caught.exception.native_status, cg.NATIVE_STATUS['CONTEXT_MISMATCH'])
        finally:
            self.session = original
            other.close()
        for code in (4326, 32631):
            right = self.ingress(case['right']).set_crs(code, allow_override=True)
            left_crs = left.set_crs(code, allow_override=True)
            if code == 4326:
                with self.assertRaises(cg.QueryError) as caught:
                    left_crs.sjoin_nearest(right)
                self.assertEqual(caught.exception.refusal_class, 'missing_capability')
            else:
                result = left_crs.sjoin_nearest(right, distance_col='distance')
                self.assertEqual(result.crs, left_crs.crs)
                self.assertEqual(len(result.geometry.to_arrow()), len(result))

    def test_invalid_arguments_and_capability_gaps(self):
        case = self.containers['matrix'][0]
        left, right = self.ingress(case['left']), self.ingress(case['right'])
        for options, error in [({'max_distance': 0}, ValueError), ({'max_distance': -1}, ValueError),
                               ({'max_distance': [1, 2]}, ValueError), ({'max_distance': 'a'}, TypeError),
                               ({'how': 'outer'}, ValueError), ({'exclusive': 'yes'}, ValueError)]:
            with self.subTest(options=options), self.assertRaises(error):
                left.sjoin_nearest(right, **options)
        for options in ({'max_distance': float('nan')}, {'max_distance': float('inf')},
                        {'how': 'right'}, {'exclusive': True}):
            with self.subTest(options=options), self.assertRaises(cg.QueryError) as caught:
                left.sjoin_nearest(right, **options)
            self.assertEqual(caught.exception.refusal_class, 'missing_capability')
