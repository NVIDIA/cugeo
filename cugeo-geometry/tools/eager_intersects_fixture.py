#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture/check eager Intersects containers against stored PostGIS pair graphs.

Generate runs only the explicitly selected reference Python; check/load read
stored answers and independently expand occurrence pairs without spatial work.
Owns tests/fixtures/eager-intersects/{answers,manifest}.json.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'tests/fixtures/eager-intersects'
PAIRS = ROOT / 'crates/execution/tests/fixtures/materialized-joins'
FAMILIES = (('point', 'point'), ('point', 'mixed'), ('mixed', 'point'), ('mixed', 'mixed'))
ALIGNS = (None, True, False)


def profiles():
    result = [dict(name=name, left=a, right=b, dtype=dtype, names=names)
            for name, a, b, dtype, names in (
                ('equal-unique', [4, 1, 9], [4, 1, 9], 'int64', ['key', 'key']),
                ('equal-duplicates', [8, 8, 2], [8, 8, 2], 'int64', ['key', 'key']),
                ('reordered-duplicates', [8, 8, 2], [8, 2, 8], 'int64', ['key', 'key']),
                ('unequal-duplicates', [8, 8, 2, 5], [8, 2, 2], 'int64', ['key', 'key']),
                ('disjoint', ['b', 'a'], ['d', 'c'], 'object', ['key', 'key']),
                ('left-empty', [], ['b', 'a'], 'object', ['key', 'key']),
                ('right-empty', [8, 2, 8], [], 'int64', ['key', 'key']),
                ('both-empty', [], [], 'object', ['key', 'key']),
                ('different-names', ['z', 'a', 'z'], ['a', 'z', 'z'], 'object', ['L', 'R']),
                ('wide-signed', [-(2**63) + 1, 2**53 + 1, 2**63 - 1],
                 [2**63 - 1, 2**53 + 2, -(2**63) + 1], 'int64', ['key', 'key']))]

    for name, a, b, ranges in (
            ('range-default-lengths', [0, 1, 2], [0, 1], [[0, 3, 1], [0, 2, 1]]),
            ('range-plain', [0, 1, 2], [0, 1], [[0, 3, 1], None]),
            ('range-step', [0, 2, 4], [0, 1, 2, 3], [[0, 6, 2], [0, 4, 1]]),
            ('range-empty', [], [0, 1], [[0, 0, 1], [0, 2, 1]]),
            ('range-empty-plain', [], [3, 1], [[0, 0, 1], None]),
            ('range-plain-reversed', [0, 1, 2], [1, 0], [[0, 3, 1], None]),
            ('range-duplicates', [0, 1, 2], [0, 1, 1], [[0, 3, 1], None]),
            ('range-irregular', [0, 1, 2], [0, 1, 4], [[0, 3, 1], None]),
            ('range-descending', [3, 2, 1], [0, 1, 2, 3], [[3, 0, -1], [0, 4, 1]]),
            ('range-equal-plain', [0, 1, 2], [0, 1, 2], [[0, 3, 1], None]),
            ('plain-range', [0, 1, 2], [0, 1], [None, [0, 2, 1]]),
            ('range-irregular-union', [0, 2, 4], [1, 4], [[0, 6, 2], [1, 7, 3]]),
            ('range-empty-both', [], [], [[0, 0, 1], [0, 0, 1]])):
        result.append(dict(name=name, left=a, right=b, dtype='int64', names=['L', 'R'], ranges=ranges))
    for left, right in itertools.product(('int8', 'int16', 'int32', 'int64'),
                                          ('uint8', 'uint16', 'uint32', 'uint64')):
        for ad, bd in ((left, right), (right, left)):
            result.append(dict(name=f'{ad}-{bd}', left=[1, 2], right=[2, 3],
                               dtype=ad, right_dtype=bd, names=['L', 'R']))
    for name, a, b, ad, bd in (
            ('empty-left-integer', [], [3, 1], 'int8', 'uint64'),
            ('empty-left-unsigned', [], [3, 1], 'uint8', 'int64'),
            ('empty-left-uint64', [], [3, 1], 'uint64', 'int64'),
            ('empty-left-unsigned-negative', [], [-1, 2], 'uint8', 'int64'),
            ('empty-right-integer', [3, 1], [], 'int8', 'uint64'),
            ('empty-both-cross-width', [], [], 'uint8', 'int64'),
            ('empty-both-string-integer', [], [], 'object', 'int64'),
            ('empty-left-string-name', [], ['b', 'a'], 'object', 'object'),
            ('integer-equal-cross-width', [1, 2], [1, 2], 'uint8', 'int64'),
            ('integer-signed-cross-width', [-1, 2], [2, 300], 'int8', 'int64'),
            ('integer-negative', [-1, 2], [2, 300], 'int8', 'uint16'),
            ('integer-unsigned-left-negative', [1, 2], [-1, 2], 'uint8', 'int64'),
            ('integer-int64-boundary', [2**63 - 1], [2**63 - 2], 'uint64', 'int64'),
            ('integer-uint64-extreme', [2**64 - 1, 1], [1, 2**63 - 1], 'uint64', 'int64'),
            ('integer-uint64-right-extreme', [1, 2**63 - 1], [2**64 - 1, 1], 'int64', 'uint64'),
            ('integer-negative-small-uint64', [-1, 2], [2, 2**63 - 1], 'int64', 'uint64'),
            ('integer-negative-large-uint64', [-1, 2], [2, 2**64 - 1], 'int64', 'uint64'),
            ('integer-large-uint64-negative', [2**64 - 1, 2], [-1, 2], 'uint64', 'int64'),
            ('integer-uint64-same', [2**64 - 1, 1], [2**64 - 2, 1], 'uint64', 'uint64'),
            ('integer-object-left-retained', [1, 2], [2], 'int64', 'uint64'),
            ('integer-object-right-retained', [1], [1, 2], 'int64', 'uint64'),
            ('integer-object-unsorted', [2, 1], [2, 3], 'int64', 'uint64'),
            ('integer-object-one-duplicate', [1, 1, 2], [2, 3], 'int64', 'uint64'),
            ('integer-object-both-duplicates', [1, 1, 2], [2, 2, 3], 'int64', 'uint64'),
            ('integer-uint64-right-extreme-sorted', [1, 2**63 - 1], [1, 2**64 - 1], 'int64', 'uint64'),
            ('range-uint8', [0, 1, 2], [3, 4], 'int64', 'uint8'),
            ('range-uint64', [0, 1, 2], [3, 4], 'int64', 'uint64')):
        profile = dict(name=name, left=a, right=b, dtype=ad, right_dtype=bd, names=['L', 'R'])
        if name == 'integer-object-right-retained':
            profile['names'] = ['L', 'L']
        if name.startswith('range-'):
            profile['ranges'] = [[0, 3, 1], None]
        result.append(profile)
    for name, a, b in (('integer-narrowing-empty', [], [300]),
                        ('integer-narrowing', [1, 2], [2, 300]),
                        ('integer-narrowing-alias', [44, 2], [300, 3]),
                        ('integer-narrowing-equal', [44], [300]),
                        ('integer-narrowing-duplicates', [44, 44, 1], [300, 1, 300])):
        result.append(dict(name=name, left=a, right=b, dtype='uint8', right_dtype='int64', names=['L', 'R'],
                           reference_defect='pandas narrows nonnegative signed labels to the unsigned left dtype without checking fit',
                           lossless_reference_dtype='int64'))
    for profile in result:
        if profile['name'] in {
                'equal-unique', 'equal-duplicates', 'reordered-duplicates', 'unequal-duplicates',
                'disjoint', 'left-empty', 'right-empty', 'both-empty', 'different-names', 'wide-signed'}:
            profile['occurrence_release'] = True
        else:
            profile['families'] = [['point', 'point']]
        if profile['name'] == 'range-default-lengths':
            profile['names'] = [None, None]
    for name, a, b, dtype, right_dtype, names, ranges in (
            ('empty-plain-range', [], [0, 1], 'int64', 'int64', ['L', 'R'], [None, [0, 2, 1]]),
            ('empty-plain-range-step', [], [0, 2, 4], 'int64', 'int64', ['key', 'key'], [None, [0, 6, 2]]),
            ('empty-object-range', [], [0, 1], 'object', 'int64', ['L', 'R'], [None, [0, 2, 1]]),
            ('empty-object-range-descending', [], [6, 4, 2], 'object', 'int64', [None, None], [None, [6, 0, -2]]),
            ('empty-plain-range-singleton', [], [4], 'int64', 'int64', ['L', None], [None, [4, 6, 2]]),
            ('range-empty-right-plain', [0, 2, 4], [], 'int64', 'object', ['L', 'R'], [[0, 6, 2], None]),
            ('plain-empty-right-range', [0, 2, 4], [], 'int64', 'int64', ['L', 'R'], [None, [0, 0, 1]]),
            ('empty-plain-range-both', [], [], 'int64', 'int64', ['L', 'R'], [None, [0, 0, 1]]),
            ('empty-object-range-both', [], [], 'object', 'int64', ['L', 'R'], [None, [0, 0, 1]]),
            ('plain-equal-right-range', [0, 2, 4], [0, 2, 4], 'int64', 'int64', ['L', 'R'], [None, [0, 6, 2]]),
            ('empty-unsigned-range', [], [0, 1], 'uint8', 'int64', ['L', 'R'], [None, [0, 2, 1]])):
        result.append(dict(name=name, left=a, right=b, dtype=dtype, right_dtype=right_dtype,
                           names=names, ranges=ranges, families=[['point', 'point']]))
    for width, label in ((16, 70000), (32, 5000000000), (32, 2**32 + 1)):
        result.append(dict(name=f'integer-narrowing-uint{width}-{label}',
                           left=[label % 2**width, 2], right=[label, 2],
                           dtype=f'uint{width}', right_dtype='int64', names=['L', 'R'],
                           families=[['point', 'point']], positions=[[0, 2], [1, 2]],
                           reference_defect='pandas narrows nonnegative signed labels to the unsigned left dtype without checking fit',
                           lossless_reference_dtype='int64'))
    result.extend([
        dict(name='named-subset-defect', left=[1], right=[1, 2], dtype='int64', names=['L', 'R'],
             families=[['point', 'point']], positions=[[0], [1, 2]], reference_defect='pinned intersects raises TypeError on this named subset',
             exact_index_type='Index'),
        dict(name='range-endpoints-defect', left=[-2**63], right=[2**63 - 1], dtype='int64',
             names=[None, None], ranges=[[-2**63, -2**63 + 1, 1], [2**63 - 1, 2**63, 1]],
             families=[['point', 'point']], positions=[[0], [1]],
             reference_defect='pinned intersects raises IndexError on these endpoint ranges',
             exact_index_type='RangeIndex'),
    ])
    for name, labels, dtype, names, right_range in (
            ('ordered-subset-multi', [0, 2], 'int64', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-single', [2], 'int64', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-int32', [0, 4], 'int32', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-unnamed', [2], 'int64', [None, None], [0, 6, 2]),
            ('ordered-subset-unsigned', [0, 2], 'uint8', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-uint64', [2], 'uint64', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-reversed', [2, 0], 'int64', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-duplicate', [0, 0], 'int64', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-descending', [0, 2], 'int64', ['k', 'k'], [4, -2, -2]),
            ('ordered-subset-outside', [0, 6], 'int64', ['k', 'k'], [0, 6, 2]),
            ('ordered-subset-names', [0, 2], 'int64', ['L', 'R'], [0, 6, 2])):
        profile = dict(name=name, left=labels, right=list(range(*right_range)), dtype=dtype,
                       names=names, ranges=[None, right_range], families=[['point', 'point']])
        if name == 'ordered-subset-names':
            profile.update(reference_defect='pandas Series alignment passes a missing indexer to take when renaming the retained right index',
                           reference_join_names=True)
        result.append(profile)
    for name, base, names in (
            ('ordered-subset-shared-nan', 'ordered-subset-multi', [{'nan': 'shared'}, {'nan': 'shared'}]),
            ('ordered-subset-shared-nan-int32', 'ordered-subset-int32', [{'nan': 'shared'}, {'nan': 'shared'}]),
            ('ordered-subset-distinct-nan', 'ordered-subset-names', [{'nan': 'distinct'}, {'nan': 'distinct'}]),
            ('ordered-subset-numeric-names', 'ordered-subset-multi', [1, 1.0])):
        profile = next(p for p in result if p['name'] == base)
        result.append(profile | dict(name=name, names=names, name_identity=True, positions=[[0, 2], [1, 2, 3]]))
    result.extend([
        dict(name='ordered-subset-unsigned-negative', left=[0, 2], right=[-2, 0, 2, 4], dtype='uint8',
             names=['k', 'k'], ranges=[None, [-2, 6, 2]], families=[['point', 'point']]),
        dict(name='ordered-subset-unsigned-narrowing', left=[0, 200], right=[0, 200, 400], dtype='uint8',
             names=['k', 'k'], ranges=[None, [0, 600, 200]], families=[['point', 'point']],
             positions=[[0, 2], [1, 2, 3]],
             reference_defect='pandas narrows nonnegative signed labels to the unsigned left dtype without checking fit',
             lossless_reference_dtype='int64'),
    ])
    for name, a, b, names, ranges, selected in (
            ('plain-range-right-superset', [0, 2], [0, 2, 4], ['key', 'key'], [None, [0, 6, 2]], [[5, 6], [6, 0, 1]]),
            ('plain-range-right-superset-names', [0, 2], [0, 2, 4], ['L', 'R'], [None, [0, 6, 2]], [[6, 0], [0, 1, 2]]),
            ('plain-range-right-superset-unsorted', [2, 0], [0, 2, 4], ['L', 'R'], [None, [0, 6, 2]], [[0, 1], [1, 2, 3]]),
            ('plain-range-right-superset-descending', [0, 2], [4, 2, 0], ['key', 'key'], [None, [4, -2, -2]], [[1, 2], [2, 3, 4]]),
            ('plain-right-superset', [0, 2], [0, 2, 4], ['key', 'key'], [None, None], [[2, 3], [3, 4, 5]]),
            ('plain-range-noncoverage', [-2, 0], [0, 2, 4], ['key', 'key'], [None, [0, 6, 2]], [[3, 4], [4, 5, 6]]),
            ('plain-range-duplicate-subset', [0, 0], [0, 2, 4], ['key', 'key'], [None, [0, 6, 2]], [[4, 5], [5, 6, 0]]),
            ('plain-range-duplicate-coverage', [0, 0, 2, 4], [0, 2, 4], ['L', 'R'], [None, [0, 6, 2]], [[5, 6, 0, 1], [6, 0, 1]]),
            ('plain-range-equal', [0, 2, 4], [0, 2, 4], ['key', 'key'], [None, [0, 6, 2]], [[6, 0, 1], [0, 1, 2]]),
            ('plain-range-singleton-subset', [2], [0, 2, 4], ['key', 'key'], [None, [0, 6, 2]], [[0], [1, 2, 3]])):
        profile = dict(name=name, left=a, right=b, dtype='int64', names=names, ranges=ranges,
                       families=[['point', 'point']], positions=selected)
        if name == 'plain-range-right-superset-names':
            profile.update(reference_defect='pandas Series alignment passes a missing indexer to take when renaming the retained right index',
                           reference_join_names=True)
        result.append(profile)
    for name, labels, dtype, right_range, names in (
            ('ordered-subset-int8', [0, 2], 'int8', [0, 6, 2], ['k', 'k']),
            ('ordered-subset-int16', [0, 2], 'int16', [0, 6, 2], ['k', 'k']),
            ('ordered-subset-uint16', [0, 2], 'uint16', [0, 6, 2], ['k', 'k']),
            ('ordered-subset-uint32', [0, 2], 'uint32', [0, 6, 2], ['k', 'k']),
            ('ordered-subset-int16-names', [0, 2], 'int16', [0, 6, 2], ['L', 'R']),
            ('ordered-subset-uint16-negative', [0, 2], 'uint16', [-2, 4, 2], ['k', 'k']),
            ('ordered-subset-signed-lower', [-2**63, -2**63 + 2], 'int64', [-2**63, -2**63 + 6, 2], ['k', 'k']),
            ('ordered-subset-signed-upper', [2**63 - 4, 2**63 - 2], 'int64', [2**63 - 4, 2**63, 1], ['k', 'k']),
            ('ordered-subset-unsigned-upper', [2**63 - 4, 2**63 - 2], 'uint64', [2**63 - 4, 2**63, 1], ['k', 'k']),
            ('ordered-subset-unsigned-outside-boundary', [2**63 - 3, 2**63 + 1], 'uint64', [2**63 - 4, 2**63, 1], ['k', 'k']),
            ('ordered-subset-equal-length', [0, 2], 'int8', [0, 4, 2], ['k', 'k']),
            ('ordered-subset-equal-length-outside', [0, 4], 'int16', [0, 4, 2], ['k', 'k']),
            ('ordered-subset-right-shorter', [0, 2, 4], 'int64', [0, 4, 2], ['k', 'k']),
            ('ordered-subset-right-singleton', [0, 2], 'int64', [0, 1, 1], ['k', 'k'])):
        right = list(range(*right_range))
        profile = dict(name=name, left=labels, right=right, dtype=dtype, names=names,
                       ranges=[None, right_range], families=[['point', 'point']],
                       positions=[[0, 2, 4][:len(labels)], [1, 3, 4, 5][:len(right)]])
        if name == 'ordered-subset-int16-names':
            profile.update(reference_defect='pandas Series alignment passes a missing indexer to take when renaming the retained right index',
                           reference_join_names=True)
        result.append(profile)
    for name, labels, dtype, right_range, names in (
            ('left-superset-int8', [0, 2, 4], 'int8', [0, 4, 2], ['k', 'k']),
            ('left-superset-int16', [-2, 0, 2], 'int16', [-2, 2, 2], ['L', 'R']),
            ('left-superset-int32', [0, 2, 4], 'int32', [0, 1, 1], [1, 1.0]),
            ('left-superset-duplicates', [0, 0, 2, 4], 'int8', [0, 4, 2], ['k', 'k']),
            ('left-superset-unsorted', [4, 2, 0], 'int8', [0, 4, 2], ['k', 'k']),
            ('left-superset-descending-right', [0, 2, 4], 'int8', [2, -2, -2], ['k', 'k']),
            ('left-superset-widen', [0, 2, 4], 'int8', [0, 260, 130], ['k', 'k']),
            ('left-superset-singleton-descending', [0, 2, 4], 'int8', [4, 3, -1], ['k', 'k'])):
        right = list(range(*right_range))
        result.append(dict(name=name, left=labels, right=right, dtype=dtype, names=names,
                           ranges=[None, right_range], families=[['point', 'point']],
                           positions=[[0, 2, 4, 5][:len(labels)], [1, 3][:len(right)]],
                           name_identity=True))
    return result


def observations(profile):
    return itertools.product(map(tuple, profile.get('families', FAMILIES)), ALIGNS)


def index(module, profile, side):
    name = profile['names'][side]
    if isinstance(name, dict):
        if name == {'nan': 'shared'}:
            import numpy as np

            name = np.nan
        elif name == {'nan': 'distinct'}:
            name = float('nan')
        else:
            raise ValueError('unknown index-name marker')
    ranges = profile.get('ranges', [None, None])[side]
    if ranges is not None:
        return module.RangeIndex(*ranges, name=name)
    dtype = profile.get('right_dtype', profile['dtype']) if side else profile['dtype']
    return module.Index(profile['right' if side else 'left'], dtype=dtype, name=name)


def name_metadata(value, profile, names):
    if not profile.get('name_identity'):
        return dict(index_name=value)
    identity = [value is name for name in names]
    for marker, same in zip(profile['names'], identity):
        if isinstance(marker, dict) and same:
            value = marker
            break
    return dict(index_name=value, index_name_identity=identity)


def manifest_sets():
    return {DIRECTORY: {'cases': [p['name'] for p in profiles()]}}


def source_files():
    return ['manifest.json', 'eager-point.parquet', 'eager-mixed.parquet',
            *(f'eager-{a}-{b}-inner.tsv' for a, b in FAMILIES)]


def inputs():
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT / 'tests'))
    from geometry_maps.oracle import checked

    manifest = json.loads((PAIRS / 'manifest.json').read_text())
    oracle_manifest.check_identity(manifest['reference'])
    for name in source_files()[1:]:
        checked(PAIRS, name, manifest)
    return {family: pq.read_table(PAIRS / f'eager-{family}.parquet').to_pydict()
            for family in ('point', 'mixed')}


def occurrence_pairs(profile, align):
    a, b = profile['left'], profile['right']
    if align is False or a == b:
        if len(a) != len(b):
            raise ValueError('positional length mismatch')
        return [[i, i] for i in range(len(a))]
    pairs = []
    for key in sorted(set(a) | set(b)):
        left = [i for i, label in enumerate(a) if label == key] or [None]
        right = [i for i, label in enumerate(b) if label == key] or [None]
        pairs.extend(map(list, itertools.product(left, right)))
    return pairs


def positions(profile, side, rows):
    if 'positions' in profile:
        return profile['positions'][side]
    offset = next(i for i, p in enumerate(profiles()) if p['name'] == profile['name'])
    return [(i + offset + side) % len(rows['geom']) for i in range(len(profile['left' if side == 0 else 'right']))]


def expected_values(profile, families, align, source):
    sys.path.insert(0, str(ROOT / 'tests'))
    from geometry_maps.sjoin import captured_graph

    graph = captured_graph(families)
    a, b = [positions(profile, side, source[family]) for side, family in enumerate(families)]
    return [False if i is None or j is None else (a[i], b[j]) in graph
            for i, j in occurrence_pairs(profile, align)]


def capture():
    import warnings
    import geopandas as gpd
    import pandas as pd
    import shapely
    import shapely.lib

    if (gpd.__version__, pd.__version__, shapely.__version__) != ('1.1.4', '3.0.3', '2.1.2'):
        raise ValueError('capture requires pinned GeoPandas/pandas/Shapely')
    source = inputs()
    cases = []
    for profile in profiles():
        captured = []
        for families, align in observations(profile):
            series = []
            joined = None
            for side, family in enumerate(families):
                selected = positions(profile, side, source[family])
                labels = index(pd, profile, side)
                values = [source[family]['geom'][i] for i in selected]
                series.append(gpd.GeoSeries.from_wkb(values, index=labels))
            names = [s.index.name for s in series]
            reference_outcome = None
            if 'reference_defect' in profile and align is not False:
                with warnings.catch_warnings(record=True) as raw_warnings:
                    warnings.simplefilter('always')
                    try:
                        actual = series[0].intersects(series[1], align=align)
                    except (TypeError, ValueError, IndexError) as error:
                        reference_outcome = dict(error=type(error).__name__, message=str(error))
                    else:
                        reference_outcome = dict(index=actual.index.tolist(), index_dtype=str(actual.index.dtype),
                                                 **name_metadata(actual.index.name, profile, names), index_type=type(actual.index).__name__,
                                                 name=actual.name, dtype=str(actual.dtype), values=actual.tolist())
                    try:
                        maps = [pd.Series(range(len(value)), index=value.index, dtype='Int64') for value in series]
                        maps = maps[0].align(maps[1])
                        reference_outcome['pairs'] = [[None if pd.isna(i) else int(i), None if pd.isna(j) else int(j)]
                                                      for i, j in zip(*maps)]
                    except (TypeError, ValueError, IndexError) as error:
                        reference_outcome['pair_error'] = dict(error=type(error).__name__, message=str(error))
                if profile.get('reference_join_names'):
                    joined = series[0].index.join(series[1].index, how='outer')
                    reference_outcome['index_join'] = dict(index=joined.tolist(), index_dtype=str(joined.dtype),
                                                          **name_metadata(joined.name, profile, names), index_type=type(joined).__name__)
                    series[1].index = series[1].index.rename(series[0].index.name)
                elif 'lossless_reference_dtype' in profile:
                    for value in series:
                        value.index = value.index.astype(profile['lossless_reference_dtype'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    if 'exact_index_type' in profile and align is not False:
                        pairs = occurrence_pairs(profile, align)
                        labels = [profile['left'][i] if i is not None else profile['right'][j] for i, j in pairs]
                        outcome = dict(pairs=pairs, values=expected_values(profile, families, align, source),
                                       name=None, dtype='bool', index=labels, index_dtype='int64',
                                       **name_metadata(names[0], profile, names), index_type=profile['exact_index_type'])
                        result = None
                    else:
                        result = series[0].intersects(series[1], align=align)
                except (ValueError, TypeError, IndexError) as error:
                    outcome = dict(error=type(error).__name__, message=str(error))
                else:
                    if result is None:
                        captured.append(dict(families=list(families), align=align, outcome=outcome,
                                             reference_outcome=reference_outcome,
                                             warnings=[dict(category=type(w.message).__name__, message=str(w.message))
                                                       for w in raw_warnings]))
                        continue
                    if joined is not None:
                        pd.testing.assert_index_equal(result.index, joined, exact=True)
                    pairs = occurrence_pairs(profile, align)
                    a, b = (pd.Series(range(len(s)), index=s.index, dtype='Int64') for s in series)
                    if align is not False and not a.index.equals(b.index):
                        a, b = a.align(b)
                    observed = [[None if pd.isna(i) else int(i), None if pd.isna(j) else int(j)]
                                for i, j in zip(a, b)]
                    if pairs != observed or result.tolist() != expected_values(profile, families, align, source):
                        raise ValueError('container differs from independent pair/PostGIS answers')
                    outcome = dict(pairs=pairs, values=result.tolist(), name=result.name, dtype=str(result.dtype),
                                   index=result.index.tolist(), index_dtype=str(result.index.dtype),
                                   **name_metadata(result.index.name, profile, names), index_type=type(result.index).__name__)
            captured.append(dict(families=list(families), align=align, outcome=outcome,
                                     **({'reference_outcome': reference_outcome} if reference_outcome is not None else {}),
                                     warnings=[dict(category=type(w.message).__name__, message=str(w.message))
                                               for w in caught]))
        cases.append(dict(name=profile['name'], profile=profile, observations=captured))
    artifacts = {}
    for name, module in tuple(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if name.split('.')[0] in ('geopandas', 'pandas', 'shapely') and path and Path(path).is_file():
            artifacts[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for line in Path('/proc/self/maps').read_text().splitlines():
        path = Path(line.split()[-1])
        if path.is_absolute() and 'libgeos' in path.name and path.is_file():
            artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(reference=dict(geopandas=gpd.__version__, pandas=pd.__version__, shapely=shapely.__version__,
                               geos=shapely.geos_version_string, artifacts=artifacts), cases=cases)


def load(directory=None):
    directory = DIRECTORY if directory is None else directory
    manifest = json.loads((directory / 'manifest.json').read_text(), parse_constant=reject_constant)
    def identity(value):
        if (oracle_manifest._identity(value) or value.get('geopandas') != '1.1.4'
                or value.get('pandas') != '3.0.3'):
            raise ValueError('unrecognized container reference')
    files = tuple(str((PAIRS / name).relative_to(ROOT)) for name in source_files())
    oracle_manifest.check(directory, manifest, identity=identity, inputs=files)
    problems = manifest_cases.problems(manifest, manifest_sets()[DIRECTORY])
    saved = json.loads((directory / 'answers.json').read_text(), parse_constant=reject_constant)
    if problems:
        raise ValueError('incomplete alignment profiles')
    return check_cases(saved)


def check_cases(saved):
    if [c['profile'] for c in saved] != profiles():
        raise ValueError('incomplete alignment profiles')
    source = inputs()
    for case, profile in zip(saved, profiles()):
        captured = case['observations']
        if [(o['families'], o['align']) for o in captured] != [
                (list(f), a) for f, a in observations(profile)]:
            raise ValueError('incomplete alignment observations')
        for observation in captured:
            align, outcome = observation['align'], observation['outcome']
            if 'reference_defect' in profile and align is not False and not observation.get('reference_outcome'):
                raise ValueError('missing reference-defect observation')
            if profile.get('reference_join_names') and align is not False:
                joined = observation['reference_outcome'].get('index_join')
                if (observation['reference_outcome'].get('error') != 'TypeError' or not joined
                        or joined != {key: outcome.get(key) for key in joined}):
                    raise ValueError('missing or inconsistent direct index-join metadata')
            if profile.get('name_identity'):
                if align is not False and 'reference_defect' in profile:
                    if observation['reference_outcome'].get('error') != 'TypeError':
                        raise ValueError('missing captured name-identity exception')
                if 'error' not in outcome:
                    identity = outcome.get('index_name_identity')
                    if (not isinstance(identity, list) or len(identity) != 2
                            or any(type(value) is not bool for value in identity)
                            or not {'index_name', 'index_type', 'index_dtype', 'dtype', 'name'} <= outcome.keys()):
                        raise ValueError('incomplete index-name metadata')
                    if isinstance(outcome['index_name'], dict) and outcome['index_name'] not in profile['names']:
                        raise ValueError('unknown index-name marker')
            if align is False and len(profile['left']) != len(profile['right']):
                if outcome != dict(error='ValueError', message=f"Lengths of inputs do not match. Left: {len(profile['left'])}, Right: {len(profile['right'])}"):
                    raise ValueError('missing positional length error')
            elif (outcome['index'] != [profile['left'][i] if i is not None else profile['right'][j]
                                      for i, j in occurrence_pairs(profile, align)]
                  or outcome['pairs'] != occurrence_pairs(profile, align)
                  or outcome['values'] != expected_values(profile, tuple(observation['families']), align, source)):
                raise ValueError('stored alignment pairs or PostGIS answers differ')
    return saved


def reject_constant(value):
    raise ValueError(f'non-JSON constant: {value}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generate', 'capture', 'check'))
    parser.add_argument('--python', help='separate pinned reference interpreter for generate')
    args = parser.parse_args()
    if args.mode == 'capture':
        print(json.dumps(capture(), allow_nan=False))
    elif args.mode == 'generate':
        if not args.python:
            parser.error('generate requires --python')
        result = subprocess.run(['uv', 'run', '--no-project', '--python', args.python, 'python',
                                 __file__, 'capture'], capture_output=True, text=True, check=True)
        captured = json.loads(result.stdout, parse_constant=reject_constant)
        cases = check_cases(captured['cases'])
        answers = json.dumps(cases, indent=2, allow_nan=False) + '\n'
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        (DIRECTORY / 'answers.json').write_text(answers)
        manifest = dict(generator='tools/eager_intersects_fixture.py', reference=captured['reference'],
                        cases=[p['name'] for p in profiles()], input_sha256={
                            str((PAIRS / name).relative_to(ROOT)): oracle_manifest.digest((PAIRS / name).read_bytes())
                            for name in source_files()})
        (DIRECTORY / 'manifest.json').write_bytes(oracle_manifest.seal(DIRECTORY, manifest))
        print(f'captured {len(load())} profiles')
    else:
        import eager_intersects_linestring_fixture

        print(f'checked {len(load())} stored profiles')
        print(f'checked {len(eager_intersects_linestring_fixture.load())} LineString pairs')


if __name__ == '__main__':
    main()
